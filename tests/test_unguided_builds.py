"""Builds that draw without guidance, and a build's own steps (D-UNGUIDED, D-STEPS-DEFAULT).

A distilled build — drawn at a guidance of 1 — refuses a `guidance` over 1 and a `negative_prompt`
(D297). The pool is told which builds those are, by their agent (from the plan its server applied)
or by the operator's catalog, and treats guidance as something a request or job carries, by D143's
rule: refused `400 input_not_accepted` where no ready build of the model takes it, sent to a build
that does otherwise, and taken by any build nothing is said of. And a picture or clip build's entry
may say the steps it draws at where a request names none.

Through a running pool, against the fake predict server standing in for the `pytorch` engine and an
agent answered in-process. No model, no download, no network, no cloud account.
"""

from __future__ import annotations

import base64
import struct
import time
import zlib

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import translate, video_jobs
from gpm_server.catalog import takes
from gpm_server.config import PoolConfig
from gpm_server.engines import GUIDANCE, UNGUIDED, AmbiguousField, openai_api
from gpm_server.router import videos
from gpm_server.supervisor import agents

COMMIT = "0123456789abcdef0123456789abcdef01234567"
GUIDED = {"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
          "weights": {"hub": "owner/clip-model", "revision": COMMIT}}
DISTILLED = {"tag": "clipper-fast", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
             "weights": {"hub": "owner/clip-model-distilled", "revision": COMMIT}}
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
          "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}
PICTURE_PRICE = {"input": 5.0, "image_input": 10.0, "image_output": 40.0, "per_image": 0.25}


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)


class Agent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding `said`'s builds, each
    with what its agent says of it — `inputs`, and `unguided` beside them, or nothing."""

    def __init__(self, said):
        self.said = said
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [], "models": [
            {"tag": tag, "on_disk": True, "loaded": True, **extra} for tag, extra in self.said.items()]})


def clip_pool(monkeypatch, builds, **videos_settings):
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={b["tag"] for b in builds}, engine="pytorch"),
         EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["clips", "llama"], catalog={"clips": {"variants": builds}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, **videos_settings}},
        host_overrides={"mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
    )


def ready(pool, agent, host_id="mac"):
    pool.supervisor._agent_transport = agent.transport
    deadline = time.monotonic() + 20
    rows: dict = {}
    while time.monotonic() < deadline:
        pool.reprobe()
        rows = {r["host_id"]: dict(r) for r in pool.database.query("SELECT host_id, state FROM hosts")}
        if rows.get(host_id, {}).get("state") == "ready" and any(
                h.host_id == host_id and h.state.value == "ready" for h in pool.state.hosts):
            return
        time.sleep(0.05)
    raise AssertionError(f"{host_id} never ready: {rows}")


def start(pool, **fields):
    body = {"model": "clips", "prompt": "a red kite over the sea", "seconds": "1", "size": "480x832", **fields}
    with pool.client() as client:
        return client.post("/v1/videos", json=body)


def finished(pool, job_id, timeout=15.0):
    deadline = time.monotonic() + timeout
    with pool.client() as client:
        while True:
            said = client.get(f"/v1/videos/{job_id}").json()
            if said.get("status") in ("completed", "failed") or time.monotonic() > deadline:
                return said
            time.sleep(0.05)


def sent(pool):
    """The model and inputs the engine was last asked."""
    _, body = pool.engines["mac"].fake.received[-1]
    return body["model"], body["inputs"]


def jobs_written(pool) -> int:
    return pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"]


# --- guidance, by D143's rule ---


def test_guidance_is_taken_by_every_build_but_one_said_to_draw_without_it():
    media = frozenset({"image"})
    guided = media | {GUIDANCE}
    assert takes(frozenset({GUIDANCE}), None) is True, "nothing said: taken"
    assert takes(frozenset({GUIDANCE}), frozenset()) is True, "a list of media says nothing of guidance"
    assert takes(frozenset({GUIDANCE}), None, unguided=True) is False, "the catalog's word"
    assert takes(frozenset({GUIDANCE}), None, seen=frozenset({UNGUIDED})) is False, "the engine's word"
    assert takes(frozenset({GUIDANCE}), None, seen=frozenset({"image"})) is True, "an engine silent on it: taken"
    assert takes(guided, None) is None, "a picture nobody said of: still usable, after those said to take it"
    assert takes(guided, None, seen=frozenset({"image"})) is True
    assert takes(guided, None, seen=frozenset({"image", UNGUIDED})) is False
    assert takes(media, None, seen=frozenset({"image", UNGUIDED})) is True, "unguided, and asked none"
    assert takes(media, None, seen=frozenset({UNGUIDED})) is False, "the word is not a picture"
    assert takes(frozenset(), None, unguided=True) is True


def test_a_job_carries_guidance_where_it_asks_more_than_one_or_a_negative_prompt():
    assert video_jobs.carried({"guidance": 5.0}) == {GUIDANCE}
    assert video_jobs.carried({"negative_prompt": "fog"}) == {GUIDANCE}
    assert video_jobs.carried({"negative_prompt": ""}) == {GUIDANCE}, "the engine refuses any it is sent"
    assert video_jobs.carried({"guidance": 1.0}) == frozenset(), "a guidance of 1 is drawing without it"
    assert video_jobs.carried({"guidance": 0.5}) == frozenset()
    assert video_jobs.carried({"guidance": True}) == frozenset()
    assert video_jobs.carried({"image": "x", "guidance": 3}) == {"image", GUIDANCE}


def test_a_picture_request_carries_guidance_where_it_sends_a_negative_prompt():
    def facts(**fields):
        return openai_api.facts(openai_api.GENERATE_PATH, "application/json",
                                httpx.Request("POST", "/", json={"model": "m", "prompt": "p", **fields}).read())

    assert facts(negative_prompt="blur").inputs == {GUIDANCE}
    assert facts().inputs == frozenset()
    assert facts(negative_prompt=None).inputs == frozenset()
    # Never carried to a build on this path (D228): refused by name there, or dropped.
    assert facts(guidance=7).inputs == frozenset()
    with pytest.raises(AmbiguousField):
        openai_api.facts(openai_api.GENERATE_PATH, "application/json",
                         b'{"model": "m", "prompt": "p", "negative_prompt": "a", "Negative_Prompt": "b"}')


def test_the_agent_says_a_build_draws_without_guidance_only_beside_what_it_takes():
    report = {"models": [
        {"tag": "fast", "inputs": [], "unguided": True},
        {"tag": "picture-fast", "inputs": ["image"], "unguided": True},
        {"tag": "guided", "inputs": ["image"]},
        {"tag": "alone", "unguided": True},
        {"tag": "odd", "inputs": [], "unguided": "yes"},
    ]}
    said = agents.inputs_said(report, ["fast", "picture-fast", "guided", "alone", "odd"])
    assert said == {"fast": {UNGUIDED}, "picture-fast": {"image", UNGUIDED}, "guided": {"image"},
                    "odd": frozenset()}, "alone, it says nothing: a build is read as taking guidance"


def test_an_unguided_job_is_refused_when_created_where_every_ready_build_draws_without_guidance(monkeypatch):
    """The agent says the only build draws without guidance: a job asking a guidance over 1 or a
    negative prompt is refused at once — waiting cannot help — and nothing is written; one asking
    none, or a guidance of 1, runs there."""
    with clip_pool(monkeypatch, [GUIDED]) as pool:
        ready(pool, Agent({"clipper": {"inputs": [], "unguided": True}}))
        assert pool.supervisor.hosts["mac"].observed == {"clipper": {UNGUIDED}}
        for asked in ({"guidance": 5}, {"negative_prompt": "fog"}, {"guidance": "4.5"}):
            refused = start(pool, **asked)
            assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
            assert "guidance (a `guidance` over 1, or a `negative_prompt`" in refused.json()["detail"]
        assert jobs_written(pool) == 0, "nothing written"
        for asked in ({}, {"guidance": 1}):
            job = start(pool, **asked)
            assert job.status_code == 202, job.text
            assert finished(pool, job.json()["id"])["status"] == "completed"


def test_an_agent_that_says_nothing_of_guidance_has_its_builds_sent_guided_jobs_as_before(monkeypatch):
    """An agent before D-UNGUIDED says what a clip's build takes and nothing of guidance; one before
    gpm-agent 0.47.0 says nothing at all. Either way the build is read as taking guidance: the job is
    accepted and sent (its engine refuses it where the build is distilled, as before)."""
    for said in ({"inputs": []}, {}):
        with clip_pool(monkeypatch, [GUIDED]) as pool:
            ready(pool, Agent({"clipper": said}))
            job = start(pool, guidance=5, negative_prompt="fog")
            assert job.status_code == 202, job.text
            assert finished(pool, job.json()["id"])["status"] == "completed"
            assert sent(pool)[1]["guidance"] == 5 and sent(pool)[1]["negative_prompt"] == "fog"


def test_a_guided_job_is_steered_to_the_build_that_takes_guidance(monkeypatch):
    """One model, a distilled build listed first and a guided one: a job asking guidance goes to the
    guided build, one asking none to the first, as ever."""
    with clip_pool(monkeypatch, [DISTILLED, GUIDED]) as pool:
        ready(pool, Agent({"clipper-fast": {"inputs": [], "unguided": True}, "clipper": {"inputs": []}}))
        guided = start(pool, negative_prompt="fog", guidance=6)
        assert guided.status_code == 202, guided.text
        assert finished(pool, guided.json()["id"])["status"] == "completed"
        assert sent(pool)[0] == "clipper", "the build that takes guidance"
        plain = start(pool)
        assert finished(pool, plain.json()["id"])["status"] == "completed"
        assert sent(pool)[0] == "clipper-fast", "the first build, where nothing asks for guidance"


def test_the_operators_word_that_a_build_draws_without_guidance_refuses_and_steers_as_its_agents_does(monkeypatch):
    """`unguided: true` in a build's entry: where every build of the model says so, a job asking
    guidance is refused at once, before any machine is asked; beside a guided build, steered to it —
    though the agent says nothing."""
    with clip_pool(monkeypatch, [{**GUIDED, "unguided": True}]) as pool:
        ready(pool, Agent({"clipper": {}}))
        refused = start(pool, guidance=3)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert "could hold accepts guidance" in refused.json()["detail"]
        assert start(pool).status_code == 202
    with clip_pool(monkeypatch, [{**DISTILLED, "unguided": True}, GUIDED]) as pool:
        ready(pool, Agent({"clipper-fast": {}, "clipper": {}}))
        job = start(pool, guidance=3)
        assert finished(pool, job.json()["id"])["status"] == "completed"
        assert sent(pool)[0] == "clipper"


def png_header(width=64, height=64) -> bytes:
    """A PNG's signature, its header chunk saying its size, and its end: all the router reads of a
    picture (D284) — no pixel, since the engine here is a fake."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b""))


def test_a_job_with_a_picture_and_guidance_is_refused_naming_both(monkeypatch):
    with clip_pool(monkeypatch, [GUIDED]) as pool:
        ready(pool, Agent({"clipper": {"inputs": [], "unguided": True}}))
        refused = start(pool, input_reference="data:image/png;base64," + base64.b64encode(png_header()).decode(),
                        negative_prompt="fog")
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        detail = refused.json()["detail"]
        assert "both a picture to start a clip from and guidance" in detail, detail


# --- a build's own steps (D-STEPS-DEFAULT) ---


def test_a_job_naming_no_steps_is_drawn_at_its_builds_own(monkeypatch):
    """The distilled build's entry says 10 steps, the guided one's none: a job naming none is drawn
    at the build it lands on's own — 10, or its pipeline's default where its entry says none — and a
    job's own steps win."""
    with clip_pool(monkeypatch, [{**DISTILLED, "steps": 10}, GUIDED]) as pool:
        ready(pool, Agent({"clipper-fast": {"inputs": [], "unguided": True}, "clipper": {"inputs": []}}))
        job = start(pool)
        assert finished(pool, job.json()["id"])["status"] == "completed"
        assert sent(pool)[0] == "clipper-fast" and sent(pool)[1]["steps"] == 10
        own = start(pool, steps=4)
        assert finished(pool, own.json()["id"])["status"] == "completed"
        assert sent(pool)[1]["steps"] == 4, "the job's own"
        guided = start(pool, guidance=5)
        assert finished(pool, guided.json()["id"])["status"] == "completed"
        assert sent(pool)[0] == "clipper" and "steps" not in sent(pool)[1], "its pipeline's own default"
        row = dict(pool.database.query("SELECT * FROM video_jobs WHERE id = ?", (job.json()["id"],))[0])
        assert row["status"] == "completed", "what the app sees of its job is unchanged"


# --- pictures ---


def drawing_pool(monkeypatch, drawer, url=None):
    monkeypatch.setenv("DRAW_AGENT_KEY", "test-agent-key")
    catalog = {"drawing": {"variants": [drawer]}, "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]}}
    if url is not None:
        monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
        catalog["drawing"]["variants"] = [drawer, {"tag": "provider-picture", "engine": "openai-api",
                                                   "serves": ["image"], "price": PICTURE_PRICE}]
    return pool_harness(
        [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["drawing", "llama"], catalog=catalog,
        pool_settings={"models_per_host": "declared",
                       **({"bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}} if url else {})},
        host_overrides={"mac": {"models": ["drawing"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "DRAW_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}] if url else [],
    )


def picture(pool, **extra):
    return httpx.post(f"{pool.url}/v1/images/generations", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"},
                      json={"model": "drawing", "prompt": "a lighthouse at dusk", **extra})


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-picture",))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def test_a_picture_with_a_negative_prompt_is_refused_where_every_build_draws_without_guidance(monkeypatch):
    with drawing_pool(monkeypatch, {**DRAWER, "unguided": True, "steps": 4}) as pool:
        ready(pool, Agent({"drawer": {}}), "mac")
        refused = picture(pool, negative_prompt="blur")
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        drawn = picture(pool, size="512x512")
        assert drawn.status_code == 200, drawn.text
        assert sent(pool) == ("drawer", {"prompt": "a lighthouse at dusk", "width": 512, "height": 512, "steps": 4}), \
            "a picture naming no steps is drawn at its build's own"
        own = picture(pool, steps=12)
        assert own.status_code == 200 and sent(pool)[1]["steps"] == 12, "a request's own steps win"


def test_a_picture_with_a_negative_prompt_goes_to_a_build_that_takes_guidance(monkeypatch, provider):
    """The pool's own build draws without guidance (its entry says), a hosted API's takes it: a
    picture with a negative prompt goes to the hosted API, one without to the pool's machine."""
    fake, url = provider
    with drawing_pool(monkeypatch, {**DRAWER, "unguided": True}, url) as pool:
        ready(pool, Agent({"drawer": {}}), "mac")
        mine = picture(pool)
        assert mine.status_code == 200 and mine.headers["x-gpm-host"] == "mac" and fake.seen == []
        theirs = picture(pool, negative_prompt="blur")
        assert theirs.status_code == 200, theirs.text
        assert theirs.headers["x-gpm-host"] == "provider" and fake.seen[-1]["body"]["model"] == "provider-picture"


def test_a_pictures_translation_asks_its_builds_steps_only_where_the_request_names_none():
    body = b'{"model": "m", "prompt": "p"}'
    assert translate.images_to_predict_request(body, steps=9)[0] == b'{"model":"m","inputs":{"prompt":"p","steps":9}}'
    own = translate.images_to_predict_request(b'{"model": "m", "prompt": "p", "steps": 30}', steps=9)[0]
    assert b'"steps":30' in own and b'"steps":9' not in own
    assert b"steps" not in translate.images_to_predict_request(body)[0], "no entry's steps: the pipeline's own"


# --- the catalog ---


def catalog_config(*variants, other=None):
    """A pool whose catalog holds these builds of a model only workloads serve — and, with `other`,
    a second such model — beside the one model its host serves."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"]},
        "catalog": {"m": {"variants": list(variants), "workloads_only": True},
                    **({"n": {"variants": other, "workloads_only": True}} if other else {}),
                    "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        "auth": {"app_keys": [APP_KEY]},
    })


def test_a_picture_or_clip_build_may_say_its_steps_and_that_it_draws_without_guidance():
    pool = catalog_config({**DISTILLED, "steps": 10, "unguided": True}, {**DRAWER, "steps": 4})
    assert pool.build_traits()["clipper-fast"][2] is True and pool.build_traits()["drawer"][2] is False
    built = {v.tag: v for v in pool.catalog["m"].variants}
    assert (built["clipper-fast"].steps, built["drawer"].steps) == (10, 4)
    assert "steps" not in pool.trained_build_specs(["clipper-fast"])["clipper-fast"], "not sent to the agent"
    assert "unguided" not in pool.trained_build_specs(["clipper-fast"])["clipper-fast"]


@pytest.mark.parametrize("extra, words", [
    ({"unguided": False}, "only as true"),
    ({"unguided": "true"}, "only as true"),
    ({"steps": True}, "whole number of steps"),
    ({"steps": 10.5}, "whole number of steps"),
    ({"steps": "10"}, "whole number of steps"),
    ({"steps": 0}, "greater than or equal to 1"),
    ({"steps": 101}, "less than or equal to 100"),
])
def test_what_a_build_says_of_its_steps_and_guidance_is_held_to_its_form(extra, words):
    with pytest.raises(ValueError, match=words):
        catalog_config({**DISTILLED, **extra})


@pytest.mark.parametrize("variant", [
    {"tag": "voice", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
     "weights": {"hub": "owner/voice", "revision": COMMIT}},
    {"tag": "llama:7b", "engine": "ollama"},
    {"tag": "provider-picture", "engine": "openai-api", "serves": ["image"], "price": PICTURE_PRICE},
])
@pytest.mark.parametrize("key", [{"steps": 10}, {"unguided": True}])
def test_only_a_pytorch_picture_or_clip_build_says_its_steps_or_that_it_draws_without_guidance(variant, key):
    with pytest.raises(ValueError, match="steps|unguided"):
        catalog_config({**variant, **key})


def test_two_entries_naming_one_build_say_the_same_of_its_steps_and_guidance():
    for one, other in (({"steps": 10}, {"steps": 20}), ({"unguided": True}, {})):
        with pytest.raises(ValueError, match="declare it differently"):
            catalog_config({**DISTILLED, **one}, other=[{**DISTILLED, **other}])
    assert catalog_config({**DISTILLED, "steps": 10}, other=[{**DISTILLED, "steps": 10}])
