"""How long a model may run (D314): each workload's own limit for each of its models.

`X-GPM-Deadline` bounds the wait and nothing more: refused on arrival if already past, dropped
while queued, not run again past it — once sent to an engine a request runs on. How long a run may
take is the workload's word, by model (`max_run_s`; the shared workload's in the pool's file):
past it the router ends its request to the engine — the engine sees its connection close and
stops, as for a caller that goes (D312) — and answers `504 run_limit_exceeded`, or cuts a stream
already begun. Unset is no limit. Clips under the shared workload keep their defaults
(`videos.max_run_s`, the task's own deadline) unless its limit for the model raises or lifts them.
Fake engines only.
"""

from __future__ import annotations

import concurrent.futures
import json
import time

import httpx
import pytest
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_client import WorkloadProvisioner
from gpm_server import run_limits
from gpm_server.config import PoolSettings, VideoJobsConfig
from gpm_server.providers import default_offer
from gpm_server.router import videos
from gpm_server.serving_plan import compile_policy, parse_serve
from gpm_server.supervisor.control import create_control_app
from gpm_server.workload_store import ModelTarget, Workload, WorkloadStore
from test_video_jobs import CLIPPER, ClipAgent, fake, ready, start, wait_for

MODEL, OTHER = "m1", "m2"
ADMIN = "gpmx_run_limit_admin"


def chat(model=MODEL, stream=False):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}


def until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("never happened")
        time.sleep(0.02)


def one_engine(delay, limits=None, chunks=3, workers=2, **kwargs):
    return pool_harness(
        [EngineSpec(id="local-1", resident={MODEL, OTHER}, workers=workers, chunk_delay_s=delay, chunks=chunks)],
        model_set=[MODEL, OTHER],
        pool_settings={"max_run_s": limits} if limits is not None else None,
        **kwargs,
    )


def engine(pool, engine_id="local-1"):
    return pool.engines[engine_id].fake


# --- X-GPM-Deadline: as it was, no more ---


def test_a_deadline_that_passes_while_the_engine_works_does_not_end_the_run():
    """The header bounds the wait for a worker; once its request is sent, the run is the workload's
    to bound. Before D314 the contract said otherwise; the router never did."""
    with one_engine(delay=2.5) as pool, pool.client() as client:
        answer = client.post("/api/chat", json=chat(), headers={"X-GPM-Deadline": str(time.time() + 1.0)})
        assert answer.status_code == 200, answer.text
        assert engine(pool).completed == 1
        assert pool.wait_for_log(1)[0]["outcome"] == "ok"


def test_a_deadline_passed_when_its_host_is_lost_is_not_run_again():
    with pool_harness(
        [EngineSpec(id="h1", resident={MODEL}, kind="local", workers=1, chunk_delay_s=2.0),
         EngineSpec(id="h2", resident={MODEL}, kind="fixed-remote", workers=1)],
        model_set=[MODEL], delivery={"local": "buffered", "fixed_remote": "buffered"},
    ) as pool:
        engine(pool, "h1").cut_stream_times = 1  # lost after its first piece, at 2 s
        with pool.client() as client:
            answer = client.post("/api/chat", json=chat(stream=True),
                                 headers={"X-GPM-Deadline": str(time.time() + 1.0)})
        assert answer.status_code == 503 and answer.json()["reason"] == "host_lost"
        assert inference_seen(engine(pool, "h2")) == [], "past its deadline: not run again elsewhere"


# --- the shared workload's limit, from the pool's file ---


def test_a_whole_answer_past_its_models_limit_is_stopped_and_answered_504():
    with one_engine(delay=5.0, limits={MODEL: 0.5}) as pool:
        engine(pool).notice_gone = True
        started = time.monotonic()
        with pool.client() as client:
            answer = client.post("/api/chat", json=chat())
        assert answer.status_code == 504, answer.text
        said = answer.json()
        assert said["error"] == said["reason"] == "run_limit_exceeded"
        assert "0.5 s" in said["detail"] and "pool.max_run_s" in said["detail"]
        assert time.monotonic() - started < 3.0, "ended at its limit, not when the engine was done"
        until(lambda: engine(pool).cancelled == 1)  # the engine saw its connection close
        assert engine(pool).completed == 0
        (row,) = pool.wait_for_log(1)
        assert (row["outcome"], row["reason"], row["status_code"]) == ("failed", "run_limit_exceeded", 504)
        assert row["host_id"] == "local-1" and row["latency_ms"] >= 500
        (host,) = pool.state.hosts
        assert host.busy == 0, "its worker given back"
        assert host.failures == 0, "the run's length, not the host's failure"


def test_a_stream_past_its_limit_is_cut_before_its_end_and_its_engine_stopped():
    """A stream already begun cannot be answered 504: the app's connection is closed before the
    stream's own end, as a host lost mid-stream leaves it — an error to every client."""
    with one_engine(delay=0.3, limits={MODEL: 0.5}, chunks=12) as pool:
        got = bytearray()
        with pool.client() as client, client.stream("POST", "/api/chat", json=chat(stream=True)) as answer:
            assert answer.status_code == 200
            with pytest.raises(httpx.RemoteProtocolError):
                for piece in answer.iter_raw():
                    got.extend(piece)
        frames = [json.loads(line) for line in bytes(got).splitlines() if line.strip()]
        assert frames and not any(f.get("done") for f in frames), "some of it, never its last frame"
        until(lambda: engine(pool).cancelled == 1)
        assert engine(pool).completed == 0
        (row,) = pool.wait_for_log(1)
        assert (row["outcome"], row["reason"], row["status_code"]) == ("failed", "run_limit_exceeded", 200)
        assert pool.state.hosts[0].failures == 0 and pool.state.hosts[0].busy == 0


def test_a_held_answer_past_its_limit_is_answered_504_and_not_run_again():
    with pool_harness(
        [EngineSpec(id="h1", resident={MODEL}, kind="local", workers=1, chunk_delay_s=0.3, chunks=12),
         EngineSpec(id="h2", resident={MODEL}, kind="fixed-remote", workers=1)],
        model_set=[MODEL], delivery={"local": "buffered", "fixed_remote": "buffered"},
        pool_settings={"max_run_s": {MODEL: 0.5}},
    ) as pool:
        with pool.client() as client:
            answer = client.post("/api/chat", json=chat(stream=True))
        assert answer.status_code == 504 and answer.json()["reason"] == "run_limit_exceeded"
        until(lambda: engine(pool, "h1").cancelled == 1)
        assert inference_seen(engine(pool, "h2")) == [], "it would take as long again"
        (row,) = pool.wait_for_log(1)
        assert (row["outcome"], row["reason"], row["status_code"]) == ("failed", "run_limit_exceeded", 504)


@pytest.mark.parametrize("unlimited", [{OTHER: 0.3}, {MODEL: "unlimited", OTHER: 0.3}])
def test_a_model_with_no_limit_runs_on_while_its_neighbour_is_held_to_its_own(unlimited):
    with one_engine(delay=1.0, limits=unlimited) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat(MODEL)).status_code == 200
        assert client.post("/api/chat", json=chat(OTHER)).json()["reason"] == "run_limit_exceeded"


def test_naming_a_models_build_by_its_tag_is_held_to_the_models_limit():
    """A request may name a build by its tag (hosts-routing-capacity.md §4.1): the limit is the
    model's whoever names it — naming the build is no way around it."""
    with pool_harness(
        [EngineSpec(id="local-1", resident={"m1:q4"}, workers=2, chunk_delay_s=1.0)],
        model_set=[MODEL], catalog={MODEL: {"variants": [{"tag": "m1:q4"}]}},
        pool_settings={"max_run_s": {MODEL: 0.3}},
    ) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat(MODEL)).json()["reason"] == "run_limit_exceeded"
        assert client.post("/api/chat", json=chat("m1:q4")).json()["reason"] == "run_limit_exceeded"
        assert pool.state.run_limit_for(None, "elsewhere") is None


def test_no_limit_anywhere_is_todays_pool():
    with one_engine(delay=1.0) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat(MODEL)).status_code == 200
        assert pool.state.run_limit_for(None, MODEL) is None


def test_a_models_limit_is_how_long_its_whole_answer_is_waited_for():
    """Amended by D321: a whole answer is waited for as long as its model's limit, never cut at
    `upstream_read_timeout_s` — the longest a stream may stay silent — as D314 had it."""
    with one_engine(delay=1.5, limits={MODEL: 60}, upstream_read_timeout_s=0.5) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat()).status_code == 200


# --- a workload's own, by model ---


@pytest.fixture
def borrowed():
    with pool_harness(
        [EngineSpec(id="laptop", resident={MODEL, OTHER}, workers=2, chunk_delay_s=1.0)],
        model_set=[MODEL, OTHER],
    ) as pool:
        pool.reprobe()
        pool.stop_supervisor()
        yield pool


def add_workload(pool, targets, name="night", builds=None):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(
        name=name, model=targets[0].model, builds=builds or {t.model: t.model for t in targets}, latency_s=20, parallel=2,
        kind="roi", lease_id=f"lease-{name}", state="serving", workers_per_host=0, hosts_at_start=0,
        plan={"may_borrow": True}, created_at=now, updated_at=now, targets=tuple(targets),
        policy=compile_policy(parse_serve({"steady": "local", "reserve": {"local": 1}})),
    ))
    _, key = store.mint_key(name)
    pool.loop.run(pool.state.registry.refresh())
    return key


def test_each_model_of_a_workload_runs_to_its_own_limit(borrowed):
    key = add_workload(borrowed, [ModelTarget(MODEL, 20, 1, max_run_s=0.3), ModelTarget(OTHER, 20, 1)])
    assert borrowed.state.run_limit_for("night", MODEL) == 0.3
    assert borrowed.state.run_limit_for("night", OTHER) is None
    with borrowed.client(key=key) as app:
        held = app.post("/api/chat", json=chat(MODEL))
        assert held.status_code == 504 and held.json()["reason"] == "run_limit_exceeded"
        assert "workload 'night'" in held.json()["detail"]
        assert app.post("/api/chat", json=chat(OTHER)).status_code == 200, "no limit of its own"
    with borrowed.client() as shared:
        assert shared.post("/api/chat", json=chat(MODEL)).status_code == 200, "a workload's limit is its own"


def test_a_workloads_build_named_by_its_tag_is_held_to_its_models_limit(borrowed):
    add_workload(borrowed, [ModelTarget(MODEL, 20, 1, max_run_s=0.3), ModelTarget(OTHER, 20, 1)],
                 builds={MODEL: "m1-build", OTHER: OTHER})
    assert borrowed.state.run_limit_for("night", "m1-build") == 0.3
    assert borrowed.state.run_limit_for("night", OTHER) is None


def test_a_workloads_limits_are_kept_where_an_older_version_never_reads_them(borrowed):
    """A version before D314 builds each target from every key of `targets`: the limits have a
    column of their own, and a row with none reads as it always did."""
    add_workload(borrowed, [ModelTarget(MODEL, 20, 1, max_run_s=90.0), ModelTarget(OTHER, 20, 1)])
    add_workload(borrowed, [ModelTarget(MODEL, 20, 1)], name="plain")
    rows = {r["name"]: r for r in borrowed.database.query("SELECT name, targets, run_limits FROM workloads")}
    for row in rows.values():
        for t in json.loads(row["targets"]):
            assert set(t) == {"model", "latency_s", "parallel"}, "what an older version's ModelTarget(**t) takes"
    assert json.loads(rows["night"]["run_limits"]) == {MODEL: 90.0} and rows["plain"]["run_limits"] is None
    read = WorkloadStore(borrowed.database).get("night")
    assert read.target(MODEL).max_run_s == 90.0 and read.target(OTHER).max_run_s is None
    assert read.as_dict()["targets"][0]["max_run_s"] == 90.0 and "max_run_s" not in read.as_dict()["targets"][1]


def test_a_model_leaving_the_set_takes_its_limit_with_it(tmp_path, monkeypatch):
    """Off its last machine, a model leaves the shared set — and its `pool.max_run_s` entry goes in
    the same write: a limit for a model the set does not hold does not load."""
    import test_host_models as host_models

    monkeypatch.setenv("GPM_TEST_HOSTED_KEY", "not-a-real-key")
    text = host_models.pool_file().replace("  models_per_host: declared",
                                           "  models_per_host: declared\n  max_run_s: { embedder: 60 }")
    supervisor, server, loop, database, _ = host_models.serve(tmp_path, text)
    try:
        assert supervisor.config.pool.max_run_s == {"embedder": 60.0}
        with host_models.admin(server.base_url) as http:
            assert http.put("/pool/config/hosts/desk/models", json={"models": ["embedder", "big-chat"]}).status_code == 200
            answer = http.put("/pool/config/hosts/desk/models", json={"models": ["big-chat"]})
        assert answer.status_code == 200, answer.text
        assert "embedder" not in supervisor.config.pool.model_set and supervisor.config.pool.max_run_s == {}
    finally:
        server.stop()
        loop.stop()
        database.close()


# --- clips under the shared workload ---


@pytest.fixture(autouse=False)
def quick_clips(monkeypatch):
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")


def clips(limits=None, on_host=None, **video_settings):
    """`on_host`: the clip model's `max_run_s` on its machine's entry (D321)."""
    entry = "clips" if on_host is None else {"name": "clips", "max_run_s": on_host}
    return pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch")],
        model_set=["clips"], catalog={"clips": {"variants": [CLIPPER]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, **video_settings},
                       **({"max_run_s": limits} if limits is not None else {})},
        host_overrides={"mac": {"models": [entry],
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}}},
    )


def clip_asked(pool):
    """What the runner sent the engine for the last clip: its body and its headers."""
    done = wait_for(pool, start(pool).json()["id"])
    assert done["status"] == "completed", done
    (_, body), headers = fake(pool).received[-1], fake(pool).headers_seen[-1]
    return body, headers


def test_a_clip_runs_to_the_pools_defaults_unless_its_model_has_a_limit(quick_clips):
    with clips(max_run_s=8 * 3600) as pool:
        ready(pool, agent=ClipAgent())
        body, headers = clip_asked(pool)
        assert body["deadline_s"] == 8 * 3600, "videos.max_run_s, shorter than its task's 24 h"
        assert "x-gpm-run-limit-s" not in headers, "no word of the pool's own: the engine keeps its task's"


@pytest.mark.parametrize("limit, said, sent", [(172800, "172800", 172800), ("unlimited", "none", None)])
def test_the_shared_workloads_limit_raises_or_lifts_a_clips(quick_clips, limit, said, sent):
    with clips({"clips": limit}) as pool:
        ready(pool, agent=ClipAgent())
        body, headers = clip_asked(pool)
        assert headers["x-gpm-run-limit-s"] == said, "past its task's 24 h: the pool's own word to the engine"
        assert body.get("deadline_s") == sent, "an older engine still stops no later than this"


def test_a_clip_past_its_models_limit_fails_as_past_its_longest_run(quick_clips):
    with clips({"clips": 0.5}) as pool:
        ready(pool, agent=ClipAgent())
        fake(pool).video_gate.clear()  # alive, and never done
        try:
            failed = wait_for(pool, start(pool).json()["id"])
        finally:
            fake(pool).video_gate.set()
        assert failed["error"]["code"] == "deadline" and "max_run_s in the pool's file" in failed["error"]["message"]
        assert fake(pool).video_asked == 1


@pytest.mark.parametrize("on_host, said, sent", [(172800, "172800", 172800), ("unlimited", "none", None)])
def test_a_clips_limit_on_its_machines_entry_wins_there(quick_clips, on_host, said, sent):
    """D321: the machine's entry for the model over the pool's file, for a clip as for a request."""
    with clips({"clips": 60}, on_host=on_host) as pool:
        ready(pool, agent=ClipAgent())
        body, headers = clip_asked(pool)
        assert headers["x-gpm-run-limit-s"] == said and body.get("deadline_s") == sent


def test_a_clip_past_its_machines_limit_says_whose_it_was(quick_clips):
    with clips({"clips": 600}, on_host=0.5) as pool:
        ready(pool, agent=ClipAgent())
        fake(pool).video_gate.clear()  # alive, and never done
        try:
            failed = wait_for(pool, start(pool).json()["id"])
        finally:
            fake(pool).video_gate.set()
        assert failed["error"]["code"] == "deadline", failed
        assert "host 'mac'" in failed["error"]["message"] and "hosts[].models[].max_run_s" in failed["error"]["message"]


def test_what_a_clip_runs_to():
    clip = type("Variant", (), {"engine": "pytorch", "task": "text-to-video"})()
    settings = VideoJobsConfig()
    assert videos.run_seconds(clip, settings) == 4 * 3600, "the defaults, unchanged"
    assert videos.run_seconds(clip, settings, 3 * 86400.0) == 3 * 86400, "raised past its task's"
    assert videos.run_seconds(clip, settings, "unlimited") is None
    assert videos.run_seconds(clip, settings, 60.0) == 60


# --- what is refused ---


@pytest.mark.parametrize("bad", [0, -1, 604801, "soon", True, float("nan"), float("inf"), 10**400, "1e400", [], None])
def test_a_limit_is_seconds_above_zero_to_a_week_or_unlimited(bad):
    if bad is None:
        assert run_limits.parse(None, "x") is None
        return
    with pytest.raises(ValueError, match="above 0, at most 604800, or 'unlimited'"):
        run_limits.parse(bad, "x")


def test_what_a_limit_may_be():
    assert run_limits.parse("Unlimited", "x") == "unlimited" and run_limits.parse("90", "x") == 90.0
    assert run_limits.parse(604800, "x") == 604800.0
    assert run_limits.seconds("unlimited") is None and run_limits.seconds(30.0) == 30.0


@pytest.mark.parametrize("limits, said", [
    ({"elsewhere": 60}, "not in pool.model_set"),
    ({MODEL: None}, "leave the model out for its default"),
    ({MODEL: 0}, "above 0"),
    ([60], "maps each model"),
])
def test_the_pools_file_refuses_a_limit_it_cannot_keep(limits, said):
    with pytest.raises(ValueError, match=said):
        PoolSettings.model_validate({"name": "t", "model_set": [MODEL], "max_run_s": limits})


# --- given and shown: the control API, the command line, the SDK ---


@pytest.fixture
def control():
    with pool_harness(
        [EngineSpec(id="laptop", resident={MODEL}, workers=4)],
        model_set=[MODEL], catalog={"big": {"variants": [{"tag": "big", "size_gb": 4}], "workloads_only": True},
                                    "small": {"variants": [{"tag": "small", "size_gb": 2}], "workloads_only": True}},
        rentable=[EngineSpec(id="market-1", resident={"big", "small"}, workers=4)],
        rented={"provider": "fake", "workers": 2, "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 1.0},
                "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 30}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]}, "limits": {"max_rented_hosts": 2},
                      "workloads": {"min_reliability": 0.0, "borrow_share": 0.5},
                      "provisioning": {"enabled": True, "max_spend_per_day": 10.0, "request_poll_s": 0.05}},
    ) as pool:
        pool.supervisor.fleet.provider.offers = [default_offer("o-1", "m-1", min_bid_hourly=0.20)]
        served = ServerHandle(create_control_app(pool.supervisor, pool.config), pool.loop)
        pool.control_url = served.base_url
        try:
            yield pool
        finally:
            served.stop()


def admin(pool):
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN}"}, timeout=30)


ONE = {"name": "research", "model": "big", "latency_s": 30, "parallel": 2, "hours": 2}


def test_the_control_api_takes_each_models_limit_and_shows_it(control):
    with admin(control) as api:
        plan = api.post("/pool/workloads/plan", json={**ONE, "max_run_s": 120}).json()["plan"]
        assert plan["models"] == [{"model": "big", "latency_s": 30.0, "parallel": 2, "max_run_s": 120.0}]
        made = api.post("/pool/workloads", json={**ONE, "max_run_s": 120, "confirm_max_spend": plan["max_spend"]})
        assert made.status_code == 201, made.text
        shown = api.get("/pool/workloads/research").json()["workload"]
        assert shown["targets"][0]["max_run_s"] == 120.0
        several = {"name": "both", "hours": 2, "models": [
            {"model": "big", "latency_s": 30, "parallel": 2, "max_run_s": "unlimited"},
            {"model": "small", "latency_s": 10, "parallel": 2, "max_run_s": 30}]}
        planned = api.post("/pool/workloads/plan", json=several).json()["plan"]
        assert [t.get("max_run_s") for t in planned["models"]] == [None, 30.0], "unlimited is no limit"
    assert control.supervisor.workloads.get("research").target("big").max_run_s == 120.0


@pytest.mark.parametrize("bad", [0, -5, "soon", 10 * 86400, True])
def test_the_control_api_refuses_a_limit_in_words(control, bad):
    with admin(control) as api:
        refused = api.post("/pool/workloads/plan", json={**ONE, "max_run_s": bad})
    assert refused.status_code == 400 and "big: max_run_s is a number of seconds above 0" in refused.json()["detail"]


def test_the_control_api_refuses_one_limit_for_several_models(control):
    with admin(control) as api:
        refused = api.post("/pool/workloads/plan", json={"name": "both", "hours": 2, "max_run_s": 60, "models": [
            {"model": "big", "latency_s": 30, "parallel": 2}, {"model": "small", "latency_s": 10, "parallel": 2}]})
    assert refused.status_code == 400 and "each model its own max_run_s" in refused.json()["detail"]


def cli(pool, capsys, monkeypatch, *argv):
    from gpm_server.cli import main

    monkeypatch.setenv("GPM_ADMIN_KEY", ADMIN)
    monkeypatch.setenv("GPM_CONTROL_URL", pool.control_url)
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_the_command_line_gives_and_shows_each_models_limit(control, capsys, monkeypatch):
    code, out, err = cli(control, capsys, monkeypatch, "workload", "plan", "research", "--model", "big",
                         "--latency", "30", "--parallel", "2", "--max-run", "120", "--hours", "2")
    assert code == 0, err
    assert "2 at once, 30s p95, a run ended past 120s" in out
    code, out, err = cli(control, capsys, monkeypatch, "workload", "plan", "both", "--hours", "2",
                         "--model", "big", "--latency", "30", "--parallel", "2", "--max-run", "unlimited",
                         "--model", "small", "--latency", "10", "--parallel", "2", "--max-run", "45")
    assert code == 0, err
    assert "big (big): 2 at once, 30s p95\n" in out and "small (small): 2 at once, 10s p95, a run ended past 45s" in out


@pytest.mark.parametrize("argv, said", [
    (["--max-run", "120", "--max-run", "60"], "give --max-run once for each --model"),
    (["--max-run", "soon"], "--max-run for big is a number of seconds above 0"),
])
def test_the_command_line_refuses_a_limit_it_cannot_send(control, capsys, monkeypatch, argv, said):
    code, _, err = cli(control, capsys, monkeypatch, "workload", "plan", "research", "--model", "big",
                       "--latency", "30", "--parallel", "2", "--hours", "2", *argv)
    assert code == 2 and said in err


def test_the_sdk_sends_each_models_limit(control):
    with admin(control) as api:
        granted = api.post("/pool/provisioners", json={"name": "evals", "models": ["big", "small"], "max_open": 2,
                                                       "max_spend": 5.0, "max_spend_per_day": 8.0, "max_hours": 4})
    assert granted.status_code == 201, granted.text
    control.loop.run(control.state.registry.refresh())
    with WorkloadProvisioner(control.url, granted.json()["key"], poll_s=0.05) as sdk:
        plan = sdk.plan_workload("big", latency_s=30, parallel=2, hours=1, max_spend=2.0, max_run_s=120)
        assert plan["models"][0]["max_run_s"] == 120.0
        several = sdk.plan_workload(models={"big": {"latency_s": 30, "parallel": 2, "max_run_s": 60},
                                            "small": {"latency_s": 10, "parallel": 2}}, hours=1, max_spend=2.0)
        assert [t.get("max_run_s") for t in several["models"]] == [60.0, None]
        with pytest.raises(ValueError, match="each model its own max_run_s"):
            sdk.plan_workload(models={"big": {"latency_s": 30, "parallel": 2}}, hours=1, max_run_s=60)


def test_a_run_is_counted_from_its_send_not_from_its_wait_for_a_worker():
    """One worker, two requests: the second waits out the first (0.6 s), then runs its own 0.6 s —
    1.2 s after it arrived, within its 1 s limit all the same."""
    with one_engine(delay=0.6, limits={MODEL: 1.0}, workers=1) as pool:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as threads:
            def call():
                with pool.client() as client:
                    started = time.monotonic()
                    return client.post("/api/chat", json=chat()).status_code, time.monotonic() - started

            first = threads.submit(call)
            time.sleep(0.1)
            second = threads.submit(call)
            assert first.result()[0] == 200
            status, took = second.result()
        assert status == 200 and took > 1.0, "it waited, and its run was its own"
