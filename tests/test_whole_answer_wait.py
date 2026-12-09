"""How long the router waits for a whole answer, per model and per host (D321).

Found live: a picture edit through an app was cut at `pool.upstream_read_timeout_s` (300 s) — an
answer that comes back whole sends nothing until it is done, so the longest an engine may stay silent
capped the whole run. The owner: "the default should be per model / per host … how can one number
fix that?" Set on a host's entry for a model, or on the model (D314's `max_run_s`), that is the wait;
unset, the supervisor learns it from the request log — 3× the slowest recent whole answer of the
build on the host, never under the old floor; on another host, its slowest anywhere; never run, an
hour (`pool.first_run_wait_s`) — and publishes it for the router, which only reads the number. A
stream already begun is still bounded by how long it may stay silent, never by a learned total.
Fake engines only.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_client import AsyncPoolClient, PoolClient, async_pool_transport, pool_transport
from gpm_client.client import _whole_answer_waits, _wider_for
from gpm_server import whole_answer
from gpm_server.config import PoolConfig
from gpm_server.configplan import plan_changes
from gpm_server.db import RequestLog, RequestRecord
from gpm_server.supervisor.control import create_control_app

MODEL, OTHER = "m1", "m2"
ADMIN = "gpmx_wait_admin"


def chat(model=MODEL, stream=False):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}


def ran(pool, seconds, host="local-1", tag=MODEL, whole=True, outcome="ok", status=200):
    """A run of `tag` on `host` the request log has, as the router writes one."""
    RequestLog(pool.database)._insert(RequestRecord(
        request_id=f"seeded-{time.monotonic_ns()}", outcome=outcome, host_id=host, model_requested=tag, model_served=tag,
        latency_ms=seconds * 1000.0, queue_wait_ms=1.0, status_code=status, whole=whole))


def answered(pool, timeout=5.0):
    """The rows the router wrote — not the runs a test seeded."""
    deadline = time.monotonic() + timeout
    while True:
        rows = [r for r in pool.request_log() if not r["request_id"].startswith("seeded-")]
        if rows or time.monotonic() > deadline:
            return rows
        time.sleep(0.02)


def learned(pool):
    """One learning by the supervisor, then the router's next read of what it published."""
    pool.supervisor.learn_whole_answer_waits()
    pool.loop.run(pool.state.registry.refresh())


def wait_on(pool, host="local-1", tag=MODEL, workload=None, model=MODEL):
    host_seen = next(h for h in pool.state.hosts if h.host_id == host)
    return pool.state.limits_on(workload, model, host_seen, tag)


def one_engine(delay=0.0, chunks=3, floor=0.5, first_run=3600.0, pool_settings=None, **kwargs):
    return pool_harness(
        [EngineSpec(id="local-1", resident={MODEL, OTHER}, workers=2, chunk_delay_s=delay, chunks=chunks)],
        model_set=[MODEL, OTHER], upstream_read_timeout_s=floor,
        pool_settings={"first_run_wait_s": first_run, **(pool_settings or {})}, **kwargs)


def declared(host_entry_models, limits=None, delay=1.0, **kwargs):
    """A pool whose host names its models, each entry as given."""
    return pool_harness(
        [EngineSpec(id="local-1", resident={MODEL, OTHER}, workers=2, chunk_delay_s=delay)],
        model_set=[MODEL, OTHER],
        pool_settings={"models_per_host": "declared", **({"max_run_s": limits} if limits else {})},
        host_overrides={"local-1": {"models": host_entry_models}}, **kwargs)


# --- the rule, as a function ---


def test_the_order_is_host_then_model_then_learned_here_then_elsewhere_then_first_run():
    here, there = whole_answer.Runs(200.0, 12), whole_answer.Runs(50.0, 3)
    common = dict(model_source=whole_answer.SET_IN_POOL_FILE, floor_s=300.0, first_run_s=3600.0)
    assert whole_answer.choose(host_limit=900.0, model_limit=60.0, here=here, elsewhere=there, **common) \
        == whole_answer.Wait(900.0, "host")
    assert whole_answer.choose(host_limit=None, model_limit=60.0, here=here, elsewhere=there, **common) \
        == whole_answer.Wait(60.0, "pool")
    assert whole_answer.choose(host_limit=None, model_limit=None, here=here, elsewhere=there, **common) \
        == whole_answer.Wait(600.0, "learned", 12, 200.0), "3x the slowest here"
    assert whole_answer.choose(host_limit=None, model_limit=None, here=None, elsewhere=there, **common) \
        == whole_answer.Wait(300.0, "learned_elsewhere", 3, 50.0), "3x 50 s is under the floor: the floor"
    assert whole_answer.choose(host_limit=None, model_limit=None, here=None, elsewhere=None, **common) \
        == whole_answer.Wait(3600.0, "first_run")
    # `unlimited` on the host lifts the model's limit there, and leaves the wait to what is learned.
    assert whole_answer.choose(host_limit="unlimited", model_limit=60.0, here=here, elsewhere=None, **common).source \
        == "learned"
    # A first run is never waited for less than a stream may stay silent.
    assert whole_answer.choose(host_limit=None, model_limit=None, here=None, elsewhere=None,
                               model_source="pool", floor_s=300.0, first_run_s=100.0).seconds == 300.0


# --- set on the host, set on the model ---


def test_a_limit_set_on_the_host_beats_the_models():
    entry = [{"name": MODEL, "max_run_s": 5}, OTHER]
    with declared(entry, limits={MODEL: 0.3, OTHER: 0.3}) as pool, pool.client() as client:
        run_limit, wait = wait_on(pool)
        assert (run_limit, wait.seconds, wait.source) == (5.0, 5.0, "host")
        assert client.post("/api/chat", json=chat()).status_code == 200, "1 s, within the host's 5 s"
        cut = client.post("/api/chat", json=chat(OTHER))
        assert cut.json()["reason"] == "run_limit_exceeded", "no entry of its own: the model's 0.3 s"


def test_a_run_past_the_hosts_limit_is_ended_and_says_it_was_the_hosts():
    with declared([{"name": MODEL, "max_run_s": 0.3}, OTHER], limits={MODEL: 60}) as pool, pool.client() as client:
        engine = pool.engines["local-1"].fake
        engine.notice_gone = True
        answer = client.post("/api/chat", json=chat())
        assert answer.status_code == 504 and answer.json()["reason"] == "run_limit_exceeded"
        assert "host 'local-1'" in answer.json()["detail"] and "hosts[].models[].max_run_s" in answer.json()["detail"]
        (row,) = answered(pool)
        assert (row["outcome"], row["reason"], row["whole"]) == ("failed", "run_limit_exceeded", 1)


def test_a_host_limit_ends_a_stream_too():
    with declared([{"name": MODEL, "max_run_s": 0.5}, OTHER], delay=0.3) as pool:
        pool.engines["local-1"].fake.chunks = 12
        with pool.client() as client, client.stream("POST", "/api/chat", json=chat(stream=True)) as answer:
            assert answer.status_code == 200
            with pytest.raises(httpx.RemoteProtocolError):
                for _ in answer.iter_raw():
                    pass
        (row,) = answered(pool)
        assert (row["reason"], row["whole"]) == ("run_limit_exceeded", 0)


def test_a_hosts_entry_is_read_written_back_and_planned():
    config = PoolConfig.model_validate({
        "pool": {"name": "p", "model_set": [MODEL, OTHER], "models_per_host": "declared"},
        "auth": {"app_keys": [APP_KEY]},
        "hosts": [{"id": "box", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:1"},
                   "models": [{"name": MODEL, "max_run_s": 900, "residency": "on_demand"}, OTHER]}],
    })
    (host,) = config.hosts
    assert host.models == [MODEL, OTHER] and host.run_limit_of(MODEL) == 900.0 and host.run_limit_of(OTHER) is None
    assert host.models_as_written([MODEL, OTHER]) == [{"name": MODEL, "residency": "on_demand", "max_run_s": 900.0},
                                                       OTHER]
    assert PoolConfig.model_validate(config.model_dump()).hosts[0].model_max_run_s == {MODEL: 900.0}, \
        "the pool's own dump reads back"
    raw = config.model_dump(mode="json")
    raw["hosts"][0] = {**raw["hosts"][0], "models": [{"name": MODEL, "max_run_s": "unlimited"}, OTHER],
                       "model_residency": {}, "model_max_run_s": {}}
    lifted = PoolConfig.model_validate(raw)
    (change,) = [c for c in plan_changes(config, lifted) if c.kind == "model_max_run_s"]
    assert "'m1'" in change.detail and "learned" in change.detail
    raw["hosts"][0]["models"] = [{"name": MODEL, "max_run_s": 120}, OTHER]
    (change,) = [c for c in plan_changes(config, PoolConfig.model_validate(raw)) if c.kind == "model_max_run_s"]
    assert "120 s" in change.detail
    for bad in (0, -1, "soon", 10 * 86400):
        raw["hosts"][0]["models"] = [{"name": MODEL, "max_run_s": bad}]
        with pytest.raises(ValueError, match="max_run_s"):
            PoolConfig.model_validate(raw)


# --- learned by the supervisor, read by the router ---


def test_learned_is_three_times_the_slowest_recent_whole_answer_never_under_the_floor():
    with one_engine(floor=2.0) as pool:
        for seconds in (0.2, 1.0, 0.4):
            ran(pool, seconds)
        ran(pool, 50.0, whole=False)  # a stream: not a whole answer
        ran(pool, 40.0, outcome="failed", status=504)  # not one that ended well
        ran(pool, 30.0, status=400)  # a refusal
        learned(pool)
        run_limit, wait = wait_on(pool)
        assert run_limit is None
        assert (wait.seconds, wait.source, wait.runs, wait.slowest_s) == (3.0, "learned", 3, 1.0)
        ran(pool, 0.1, tag=OTHER)
        learned(pool)
        assert wait_on(pool, tag=OTHER, model=OTHER)[1].seconds == 2.0, "3x 0.1 s is under the floor"


def test_only_the_newest_runs_and_the_last_month_count(monkeypatch):
    monkeypatch.setattr(whole_answer, "RECENT_RUNS", 3)
    with one_engine(floor=0.1) as pool:
        ran(pool, 9.0)  # the slowest, and the oldest
        for _ in range(3):
            ran(pool, 1.0)
        learned(pool)
        assert wait_on(pool)[1].slowest_s == 1.0, "older than the newest three"
        pool.database.execute("UPDATE request_log SET ts = ts - ?", (31 * 86400.0,))
        learned(pool)
        assert wait_on(pool)[1].source == "first_run", "every run older than the month"


def test_a_build_never_run_on_this_host_takes_its_slowest_on_any_host():
    with one_engine(floor=0.5) as pool:
        ran(pool, 2.0, host="elsewhere-1")
        ran(pool, 3.0, host="elsewhere-2")
        learned(pool)
        _, wait = wait_on(pool)
        assert (wait.seconds, wait.source, wait.runs) == (9.0, "learned_elsewhere", 2)
        assert "learned on other hosts" in wait.words(MODEL, "local-1")


def test_a_build_never_run_anywhere_waits_its_first_run():
    with one_engine(first_run=42.0) as pool:
        learned(pool)
        _, wait = wait_on(pool)
        assert (wait.seconds, wait.source) == (42.0, "first_run")


def test_the_supervisor_publishes_and_the_router_reads_without_the_request_log(monkeypatch):
    with one_engine(floor=0.1) as pool:
        ran(pool, 2.0)
        learned(pool)
        assert wait_on(pool)[1].seconds == 6.0
        rows = pool.database.query("SELECT tag, host_id, slowest_ms, runs FROM whole_answer_runs")
        assert [tuple(r) for r in rows] == [(MODEL, "local-1", 2000.0, 1)]

        # The router reads only what was published: a slower run the supervisor has not learned
        # changes nothing, nor does the log emptied, nor a learning that would fail if asked.
        def never(*args, **kwargs):
            raise AssertionError("the router read the request log for the wait")

        monkeypatch.setattr(whole_answer, "learn", never)
        ran(pool, 20.0)
        pool.database.execute("DELETE FROM request_log")
        pool.loop.run(pool.state.registry.refresh())
        assert wait_on(pool)[1].seconds == 6.0
        with pool.client() as client:
            assert client.post("/api/chat", json=chat()).status_code == 200


def test_a_whole_answer_past_the_floor_but_within_its_learned_wait_is_not_cut():
    with one_engine(delay=1.2, floor=0.5) as pool, pool.client() as client:
        ran(pool, 1.0)
        learned(pool)  # waits 3.0 s
        answer = client.post("/api/chat", json=chat())
        assert answer.status_code == 200, answer.text
        (row,) = answered(pool)
        assert (row["outcome"], row["whole"]) == ("ok", 1) and row["latency_ms"] >= 1150


def test_a_whole_answer_past_its_learned_wait_is_cut_saying_which_wait_and_why():
    with one_engine(delay=2.5, floor=0.2) as pool, pool.client() as client:
        ran(pool, 0.3)
        learned(pool)  # waits 0.9 s
        answer = client.post("/api/chat", json=chat())
        assert answer.status_code == 504 and answer.json()["reason"] == "generation_timeout"
        detail = answer.json()["detail"]
        assert "within 0.9 s" in detail and "'local-1'" in detail
        assert "learned: 3× the slowest of its 1 recent whole answer(s)" in detail, detail
        (row,) = answered(pool)
        assert (row["outcome"], row["reason"], row["whole"]) == ("failed", "generation_timeout", 1)
        assert row["detail"].startswith("waited 0.9 s: learned")
        assert pool.state.hosts[0].failures == 0, "long work, not the host's failure"


def test_a_first_run_past_its_wait_says_so():
    with one_engine(delay=2.0, floor=0.2, first_run=0.6) as pool, pool.client() as client:
        answer = client.post("/api/chat", json=chat())
        assert answer.json()["reason"] == "generation_timeout"
        assert "its first run" in answer.json()["detail"] and "pool.first_run_wait_s" in answer.json()["detail"]


def test_a_stream_gone_silent_past_the_silence_limit_is_still_cut():
    """However long its whole answer would be waited for, a stream may stay silent only so long."""
    with one_engine(delay=1.5, floor=0.5) as pool:
        ran(pool, 100.0)
        learned(pool)  # a whole answer would wait 300 s
        with pool.client() as client, client.stream("POST", "/api/chat", json=chat(stream=True)) as answer:
            with pytest.raises(httpx.HTTPError):
                for _ in answer.iter_raw():
                    pass
        (row,) = answered(pool)
        assert (row["outcome"], row["whole"]) == ("stream_error", 0)


def test_a_long_chatty_stream_is_not_cut_by_the_learned_number():
    with one_engine(delay=0.3, chunks=6, floor=0.5, first_run=0.5) as pool:
        ran(pool, 0.1)
        learned(pool)  # a whole answer would wait 0.5 s; the stream runs 1.8 s, never silent 0.5 s
        with pool.client() as client:
            answer = client.post("/api/chat", json=chat(stream=True))
        assert answer.status_code == 200 and b'"done": true' in answer.content, "all of it, to its last frame"
        (row,) = answered(pool)
        assert row["outcome"] == "ok" and row["latency_ms"] >= 1500


# --- said: to apps, to the operator ---


def test_the_status_says_each_models_wait_the_longest_over_its_hosts():
    with pool_harness(
        [EngineSpec(id="a", resident={MODEL}), EngineSpec(id="b", resident={MODEL, OTHER})],
        model_set=[MODEL, OTHER], upstream_read_timeout_s=1.0,
        pool_settings={"first_run_wait_s": 50.0},
    ) as pool, pool.client() as client:
        ran(pool, 4.0, host="a")
        ran(pool, 2.0, host="b")
        learned(pool)
        limits = client.get("/pool/status").json()["limits"]
        assert limits["whole_answer_wait_s"] == {MODEL: 12.0, OTHER: 50.0}
        assert limits["client_time_to_first_byte_s"] == 300.0, "beside it, unchanged"


def test_the_control_api_says_each_models_wait_per_host_and_where_it_came_from():
    with declared([{"name": MODEL, "max_run_s": 700}, OTHER], delay=0.0,
                  extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]}}) as pool:
        served = ServerHandle(create_control_app(pool.supervisor, pool.config), pool.loop)
        try:
            ran(pool, 2.0, tag=OTHER)
            learned(pool)
            with httpx.Client(base_url=served.base_url, headers={"Authorization": f"Bearer {ADMIN}"},
                              timeout=30) as api:
                (host,) = [h for h in api.get("/pool/status").json()["hosts"] if h["host_id"] == "local-1"]
                assert host["whole_answer_waits"] == {
                    MODEL: {"seconds": 700.0, "source": "host"},
                    OTHER: {"seconds": 300.0, "source": "learned", "runs": 1, "slowest_s": 2.0},
                }
        finally:
            served.stop()


def test_a_machines_models_view_says_each_wait_and_its_edits_keep_the_hosts_limit(tmp_path, monkeypatch):
    import test_host_models as host_models

    monkeypatch.setenv("GPM_TEST_HOSTED_KEY", "not-a-real-key")
    text = host_models.pool_file().replace("models: [chat-small]   # what it holds",
                                           "models: [{name: chat-small, max_run_s: 900}]")
    supervisor, server, loop, database, path = host_models.serve(tmp_path, text)
    try:
        with host_models.admin(server.base_url) as http:
            (held,) = http.get("/pool/config/hosts/laptop/models").json()["models"]
            assert held["whole_answer_wait"] == {"seconds": 900.0, "source": "host"}
            assert http.put("/pool/config/hosts/laptop/models",
                            json={"model_residency": {"chat-small": "on_demand"}}).status_code == 200
            assert host_models.hosts_in(path)["laptop"]["models"] == [
                {"name": "chat-small", "residency": "on_demand", "max_run_s": 900}]
            assert http.put("/pool/config/hosts/laptop/models",
                            json={"models": ["chat-small", "big-chat"]}).status_code == 200
            assert host_models.hosts_in(path)["laptop"]["models"] == [
                {"name": "chat-small", "residency": "on_demand", "max_run_s": 900}, "big-chat"]
            held = {m["name"]: m for m in http.get("/pool/config/hosts/laptop/models").json()["models"]}
            assert held["big-chat"]["whole_answer_wait"] == {"seconds": 3600.0, "source": "first_run"}
    finally:
        server.stop()
        loop.stop()
        database.close()


# --- the SDK waits as long ---


def test_the_sdk_reads_each_models_wait_as_its_read_time():
    said = {"limits": {"queue_timeout_s": 20, "client_time_to_first_byte_s": 300,
                       "whole_answer_wait_s": {MODEL: 900, OTHER: 60}}}
    assert _whole_answer_waits(said) == {MODEL: 950.0, OTHER: 110.0}, "its wait, the queue, and 30 s"
    assert _whole_answer_waits({"limits": {"client_time_to_first_byte_s": 300}}) is None, "an older pool"
    current = httpx.Timeout(connect=5.0, read=300.0, write=300.0, pool=300.0)
    waits = _whole_answer_waits(said)
    assert _wider_for(current, waits, MODEL).read == 950.0
    assert _wider_for(current, waits, OTHER) is None, "never shorter than its first-byte wait"
    assert _wider_for(current, waits, "m1:q4").read == 950.0, "a name it does not list: the longest it lists"
    assert _wider_for(current, None, MODEL) is None
    assert _wider_for(httpx.Timeout(None), waits, MODEL) is None, "a client that waits for ever"


class Pool:
    """A pool that says (or not) how long it waits for whole answers, and records each answer asked."""

    def __init__(self, status):
        self.status, self.asked, self.looked = status, [], 0

    def __call__(self, request):
        if request.url.path == "/pool/status":
            self.looked += 1
            return self.status if isinstance(self.status, httpx.Response) else httpx.Response(200, json=self.status)
        self.asked.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}], "model": MODEL})


def read_time(request):
    return request.extensions["timeout"]["read"]


@pytest.mark.parametrize("status, read", [
    ({"limits": {"queue_timeout_s": 20, "whole_answer_wait_s": {MODEL: 900}}}, 950.0),
    ({"limits": {"queue_timeout_s": 20, "client_time_to_first_byte_s": 300}}, 300.0),  # an older pool: as before
    (httpx.Response(503, json={"error": "no_capacity", "reason": "queue_timeout"}), 300.0),  # never waited out
])
def test_the_sdk_waits_as_long_as_the_pool_says_and_as_before_where_it_says_nothing(status, read):
    pool = Pool(status)
    with PoolClient("http://pool.test", api_key=APP_KEY, transport=pool_transport(transport=httpx.MockTransport(pool))) as sdk:
        started = time.monotonic()
        sdk.chat(MODEL, [{"role": "user", "content": "hi"}])
        sdk.chat(MODEL, [{"role": "user", "content": "again"}])
        assert time.monotonic() - started < 2.0, "a refused look is not retried"
    assert [read_time(r) for r in pool.asked] == [read, read]
    assert pool.looked == 1, "looked once, then kept"


async def test_the_async_sdk_waits_as_long():
    pool = Pool({"limits": {"queue_timeout_s": 20, "whole_answer_wait_s": {MODEL: 900}}})
    transport = async_pool_transport(transport=httpx.MockTransport(pool))
    async with AsyncPoolClient("http://pool.test", api_key=APP_KEY, transport=transport) as sdk:
        await sdk.chat(MODEL, [{"role": "user", "content": "hi"}])
    assert [read_time(r) for r in pool.asked] == [950.0]


async def test_calls_made_while_the_first_look_is_out_wait_for_it():
    """A new client's first calls, at once: each is widened, not only the one that looked."""
    pool = Pool({"limits": {"queue_timeout_s": 20, "whole_answer_wait_s": {MODEL: 900}}})

    async def slowly(request):
        if request.url.path == "/pool/status":
            await asyncio.sleep(0.1)
        return pool(request)

    transport = async_pool_transport(transport=httpx.MockTransport(slowly))
    async with AsyncPoolClient("http://pool.test", api_key=APP_KEY, transport=transport) as sdk:
        await asyncio.gather(*(sdk.chat(MODEL, [{"role": "user", "content": "hi"}]) for _ in range(4)))
    assert [read_time(r) for r in pool.asked] == [950.0] * 4 and pool.looked == 1


def test_threads_calling_while_the_first_look_is_out_wait_for_it():
    pool = Pool({"limits": {"queue_timeout_s": 20, "whole_answer_wait_s": {MODEL: 900}}})

    def slowly(request):
        if request.url.path == "/pool/status":
            time.sleep(0.1)
        return pool(request)

    with PoolClient("http://pool.test", api_key=APP_KEY,
                    transport=pool_transport(transport=httpx.MockTransport(slowly))) as sdk:
        with ThreadPoolExecutor(4) as threads:
            list(threads.map(lambda _: sdk.chat(MODEL, [{"role": "user", "content": "hi"}]), range(4)))
    assert [read_time(r) for r in pool.asked] == [950.0] * 4 and pool.looked == 1


def test_the_sdk_against_a_pool_waits_its_models_learned_wait():
    with one_engine(floor=0.5) as pool:
        ran(pool, 200.0)
        learned(pool)  # 600 s
        seen = []
        with PoolClient(pool.url, api_key=APP_KEY, transport=pool_transport(transport=httpx.HTTPTransport()),
                        timeout=httpx.Timeout(10.0)) as sdk:
            sdk._client.event_hooks["request"].append(seen.append)
            assert sdk.chat(MODEL, [{"role": "user", "content": "hi"}]).content
        (asked,) = [r for r in seen if r.method == "POST"]
        assert read_time(asked) == 600.0 + 30.0 + 30.0, "its wait, the pool's 30 s queue, and the margin"
