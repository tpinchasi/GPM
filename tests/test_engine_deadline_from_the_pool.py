"""An engine's own deadline follows the pool's wait for the model on that machine (D324).

Found by D322's sweep: the `pytorch` engine ends a request at its own deadline — a picture at 600 s,
speech at 300 s — unless the pool's router tells it otherwise (`X-GPM-Run-Limit-S`), which it did for
clips alone (D314 (7)). So a picture the router waited for as long as its model on that machine
needed (D321) was ended sooner at the engine. The owner: "didnt we say the model/host combination
should drive deadline? we should rely on the history runs even locally". The router now tells every
engine the pool runs how long a request may run there — its own end by the rule its wait is read by,
and 5 s more, so its answer is the one given — and never tells a provider anything.

Fake engines, a fake provider, and the agent's real PyTorch server with a stand-in pipeline whose
steps take a tenth of a second; the server's own deadline scaled down from 600 s to half a second.
No model, no GPU, no network.
"""

from __future__ import annotations

import json
import threading
import time
import types

import httpx
import pytest
from fakes.fake_hosted_api import KEY as PROVIDER_KEY
from fakes.fake_hosted_api import FakeHostedApi
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_agent import pytorch_server
from gpm_server import run_limits
from gpm_server.router import videos
from test_pytorch_server import Runtime
from test_pytorch_server import entry as picture_entry
from test_whole_answer_wait import answered, learned, ran

MODEL, OTHER = "m1", "m2"
HEADER = videos.RUN_LIMIT_HEADER
GB = 10**9


def chat(model=MODEL, stream=False):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}


def one_engine(floor=0.5, first_run=3600.0, limits=None, **kwargs):
    settings = {"first_run_wait_s": first_run, **({"max_run_s": limits} if limits is not None else {})}
    return pool_harness(
        [EngineSpec(id="local-1", resident={MODEL, OTHER}, workers=2)],
        model_set=[MODEL, OTHER], upstream_read_timeout_s=floor, pool_settings=settings, **kwargs)


def told(pool, host="local-1"):
    """What the engine was told of the last request it was sent: how long it may run."""
    (_, _, headers) = inference_seen(pool.engines[host].fake)[-1]
    return headers.get(HEADER)


def asked(pool, stream=False, model=MODEL):
    with pool.client() as client:
        answer = client.post("/api/chat", json=chat(model, stream))
    assert answer.status_code == 200, answer.text
    return told(pool)


# --- what the engine is told, case by case ---


def test_a_whole_answer_with_no_limit_set_tells_the_engine_its_learned_wait_and_a_little_more():
    with one_engine(floor=0.5) as pool:
        ran(pool, 2.0)
        learned(pool)  # the router waits 6 s
        assert asked(pool) == "11", "6 s and 5 s more"


def test_a_build_never_run_here_tells_the_engine_its_wait_learned_elsewhere():
    with one_engine(floor=0.5) as pool:
        ran(pool, 3.0, host="elsewhere-1")
        learned(pool)  # 9 s, learned on another host
        assert asked(pool) == "14"


def test_a_build_never_run_anywhere_tells_the_engine_its_first_run_wait():
    with one_engine(first_run=42.0) as pool:
        learned(pool)
        assert asked(pool) == "47"


def test_a_wait_in_part_of_a_second_is_told_in_whole_seconds_rounded_up():
    with one_engine(floor=0.2) as pool:
        ran(pool, 0.31)
        learned(pool)  # 0.93 s
        assert asked(pool) == "6"


@pytest.mark.parametrize("stream", [False, True])
def test_a_limit_set_on_the_model_is_told_whole_answer_or_stream(stream):
    with one_engine(limits={MODEL: 30}) as pool:
        assert asked(pool, stream) == "35"


@pytest.mark.parametrize("stream", [False, True])
def test_a_limit_set_on_the_hosts_entry_wins_and_is_told(stream):
    with pool_harness(
        [EngineSpec(id="local-1", resident={MODEL, OTHER}, workers=2)], model_set=[MODEL, OTHER],
        pool_settings={"models_per_host": "declared", "max_run_s": {MODEL: 30}},
        host_overrides={"local-1": {"models": [{"name": MODEL, "max_run_s": 20}, OTHER]}},
    ) as pool:
        assert asked(pool, stream) == "25"


def test_a_stream_with_no_limit_set_is_told_none_however_long_a_whole_answer_would_wait():
    """The router bounds a stream by how long it may stay silent and never by a total (D321): an
    engine is told it has no deadline of the pool's, so its own longest (7 days) — never its own
    10 minutes, which would cut a long stream the router still reads."""
    with one_engine(floor=0.5) as pool:
        ran(pool, 2.0)
        learned(pool)
        assert asked(pool, stream=True) == "none"


def test_a_model_left_unlimited_is_told_its_wait_whole_and_none_streamed():
    with one_engine(floor=0.5, first_run=60.0, limits={MODEL: "unlimited"}) as pool:
        assert asked(pool) == "65", "no limit: a whole answer's wait is its first run's, as D321 says"
        assert asked(pool, stream=True) == "none"


@pytest.mark.parametrize("limit, said", [(run_limits.MOST_S - 6, "604799"), (run_limits.MOST_S - 5, "none"),
                                         (run_limits.MOST_S, "none")])
def test_what_is_told_is_never_past_what_an_engine_takes(limit, said):
    with one_engine(limits={MODEL: limit}) as pool:
        assert asked(pool) == said
        assert pytorch_server.run_limit_of(told(pool)) <= pytorch_server.MOST_DEADLINE_S, "the engine takes it"


def test_a_wait_with_no_end_is_told_none_and_the_request_still_answered():
    """`upstream_read_timeout_s` has no bound of its own: a floor of `.inf` makes every learned or
    first-run wait unending, which the engine is told as its longest — never a failed request."""
    with one_engine(floor=float("inf")) as pool:
        assert asked(pool) == "none"


def test_an_apps_own_header_never_reaches_the_engine_the_pools_does():
    with one_engine(first_run=42.0) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat(), headers={"X-GPM-Run-Limit-S": "1"}).status_code == 200
        assert told(pool) == "47"


# --- never to a provider ---


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi()
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_is_never_told_how_long_a_request_may_run(monkeypatch, provider, stream):
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", PROVIDER_KEY)
    catalog = {"llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
               "claude": {"variants": [{"tag": "provider-claude", "engine": "openai-api",
                                        "price": {"input": 3.0, "output": 15.0}}]}}
    with pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=["llama", "claude"], catalog=catalog,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"max_run_s": {"claude": 60, "llama": 60},
                       "bursts": {"hosted": {"after_s": 30, "budget": {"per_day": 1.0}}}},
    ) as pool, pool.client() as client:
        pool.reprobe()
        for model in ("claude", "llama"):
            answer = client.post("/v1/chat/completions", json=chat(model, stream))
            assert answer.status_code == 200, answer.text
        sent = [seen for seen in fake.seen if seen.get("path") == "/v1/chat/completions"][-1]
        assert sent["body"]["model"] == "provider-claude"
        assert not any(name.startswith("x-gpm") for name in sent["headers"]), sent["headers"]
        assert told(pool, "box") == "65", "the pool's own machine is told, in the same pool"


# --- the agent's real PyTorch server, its own deadline scaled down ---

DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
          "weights": {"hub": "owner/drawing-model", "revision": "0123456789abcdef0123456789abcdef01234567"}}
#: The server's own deadline for a picture, 600 s, scaled down.
OWN_DEADLINE_S = 0.5
STEP_S = 0.1


class Picture:
    width, height = 64, 64

    def save(self, out, format):  # noqa: A002 — Pillow's own name
        out.write(b"\x89PNG not a real picture")


class SlowDrawing:
    """A text-to-image pipeline whose every step takes `STEP_S`, called back after each as diffusers'
    pipelines are — where the server checks its deadline and its caller."""

    def __init__(self):
        self.steps_done = 0

    def __call__(self, prompt, num_inference_steps=4, width=64, height=64, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None):
        for index in range(num_inference_steps):
            time.sleep(STEP_S)
            self.steps_done += 1
            if callback_on_step_end is not None:
                callback_on_step_end(self, index, index, {})
        return types.SimpleNamespace(images=[Picture()])


class Machine:
    """The agent's own PyTorch server on loopback, holding one picture build, its own deadline short."""

    def __init__(self):
        self.drawing = SlowDrawing()
        runtime = Runtime()

        def loader(entry, runtime):
            runtime.allocated_now += entry["size"]
            self.drawing.size = entry["size"]
            return self.drawing

        self.server = pytorch_server.Server(None, runtime=runtime, loader=loader, available=lambda: 40 * GB,
                                            total=lambda: 48 * GB, settle_s=0.0, deadline_s=OWN_DEADLINE_S)
        self.server.apply_plan(json.dumps({"reserve_bytes": GB, "builds": {
            "drawer": picture_entry("drawer", GB, pinned=True)}}).encode())
        self.http = pytorch_server.serve(self.server, 0)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def idle(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while self.server.builds["drawer"].busy and time.monotonic() < deadline:
            time.sleep(0.02)
        return not self.server.builds["drawer"].busy

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


class DrawingAgent:
    """The machine's agent, as the supervisor reads it: a PyTorch server holding the build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "drawer", "on_disk": True, "loaded": True}]})


@pytest.fixture
def drawing(monkeypatch):
    monkeypatch.setenv("DRAW_AGENT_KEY", "test-agent-key")
    machine = Machine()
    try:
        with pool_harness(
            [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch")],
            model_set=["drawing"], catalog={"drawing": {"variants": [DRAWER]}}, upstream_read_timeout_s=0.2,
            pool_settings={"models_per_host": "declared"},
            host_overrides={"mac": {"models": ["drawing"],
                                    "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "DRAW_AGENT_KEY"},
                                    "transport": {"type": "http", "base_url": machine.url}}},
        ) as pool:
            pool.supervisor._agent_transport = DrawingAgent().transport
            deadline = time.monotonic() + 20
            while not any(h.host_id == "mac" and h.state.value == "ready" for h in pool.state.hosts):
                assert time.monotonic() < deadline, "mac never ready"
                pool.reprobe()
                time.sleep(0.05)
            pool.machine = machine
            yield pool
    finally:
        machine.stop()


def draw(url, steps, model="drawing", key=APP_KEY):
    body = {"model": model, "inputs": {"prompt": "a kite over the sea", "steps": steps, "width": 64, "height": 64}}
    return httpx.post(f"{url}/v1/predict", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {key}"} if key else {})


def test_a_picture_past_the_engines_own_deadline_but_within_its_learned_wait_is_not_ended(drawing):
    ran(drawing, 1.0, host="mac", tag="drawer")
    learned(drawing)  # the router waits 3 s for it on this machine
    # Behind a pool that says nothing, the engine's own deadline ends it: what it did before.
    alone = draw(drawing.machine.url, steps=10, model="drawer", key=None)
    assert alone.status_code == 504 and alone.json()["error"]["type"] == "deadline", alone.text
    assert drawing.machine.idle()
    # Through the pool, it is told the wait and runs to its end.
    answer = draw(drawing.url, steps=10)
    assert answer.status_code == 200, answer.text
    assert answer.json()["outputs"]["image"]
    (row,) = answered(drawing)
    assert row["outcome"] == "ok" and row["latency_ms"] >= 10 * STEP_S * 1000 > OWN_DEADLINE_S * 1000


def test_a_predict_asking_its_steps_is_never_learned_as_a_whole_answer(drawing):
    """`progress` is the job runner's field (D262), outside the app's contract but passed on: the engine
    answers line by line once it has a line to say — a keep-alive every 15 s — so the router's read never
    runs out and the engine's end, the wait it was told, ends one that runs too long. Learned as a run,
    that end would triple the next wait each time (D324)."""
    body = {"model": "drawing", "progress": True,
            "inputs": {"prompt": "a kite over the sea", "steps": 3, "width": 64, "height": 64}}
    answer = httpx.post(f"{drawing.url}/v1/predict", json=body, timeout=30,
                        headers={"Authorization": f"Bearer {APP_KEY}"})
    assert answer.status_code == 200, answer.text
    assert json.loads(answer.text.strip().splitlines()[-1])["outputs"]["image"], "plain, as it began no line"
    (row,) = answered(drawing)
    assert (row["outcome"], row["whole"]) == ("ok", 0)
    learned(drawing)
    assert drawing.state.registry.learned.pairs == {}, "nothing learned from it"


def test_a_picture_past_its_learned_wait_is_ended_by_the_router_naming_the_wait(drawing):
    ran(drawing, 0.3, host="mac", tag="drawer")
    learned(drawing)  # the router waits 0.9 s; the engine is told 6 s
    started = time.monotonic()
    answer = draw(drawing.url, steps=40)
    assert time.monotonic() - started < 3.0, "the router's own end, not the engine's"
    assert answer.status_code == 504 and answer.json()["reason"] == "generation_timeout", answer.text
    detail = answer.json()["detail"]
    assert "within 0.9 s" in detail and "'mac'" in detail
    assert "learned: 3× the slowest of its 1 recent whole answer(s)" in detail, detail
    # Its close ends the engine's run between two steps (D312).
    assert drawing.machine.idle()
    assert drawing.machine.drawing.steps_done < 40
