"""Sound from words on the pool's own machines (S29 stage 1: D-SOUND-KIND, D-SOUND-TASK).

Against the real router, control API and the agent's real PyTorch server, run here on loopback with
a sound build loaded as a stand-in pipeline named as Stable Audio Open's is (`test_sound_engine`).
No PyTorch, no model, no download.
"""

from __future__ import annotations

import io
import json
import threading
import time
import wave

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from fakes.speech import stand_in_soundfile
from gpm_agent import pytorch_server
from gpm_server.supervisor.control import create_control_app
from gpm_server.workload_store import Workload, WorkloadStore
from test_sound_engine import RATE, SoundRuntime, StableAudioPipeline, sound_entry

GB = 10**9
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ADMIN_KEY = "gpmx_sound_admin"
SOUNDER = {"tag": "sounder", "engine": "pytorch", "task": "text-to-audio", "dtype": "float32",
           "weights": {"hub": "owner/sound-model", "revision": COMMIT}}


class SoundingAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the sound build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "sounder", "on_disk": True, "loaded": True}]})


class Machine:
    """The agent's own PyTorch server, serving one sound build on loopback."""

    def __init__(self):
        self.loaded = []

        def load(entry, runtime):
            pipeline = StableAudioPipeline()
            self.loaded.append(pipeline)
            return pipeline

        self.server = pytorch_server.Server(None, runtime=SoundRuntime(), loader=load, available=lambda: 40 * GB,
                                            total=lambda: 48 * GB, settle_s=0.0)
        self.server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"sounder": sound_entry()}}).encode())
        self.http = pytorch_server.serve(self.server, 0)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    @property
    def pipeline(self):
        return self.loaded[-1]

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


def a_pool(machine, sounds=None, steps=None, delivery=None):
    variant = {**SOUNDER, **({"steps": steps} if steps else {})}
    speaker = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
               "weights": {"hub": "owner/speech-model", "revision": COMMIT}}
    return pool_harness(
        [EngineSpec(id="mac", resident={"sounder"}, engine="pytorch")],
        model_set=["noise", "voice"], catalog={"noise": {"variants": [variant]}, "voice": {"variants": [speaker]}},
        pool_settings={"models_per_host": "declared", **({"sounds": sounds} if sounds else {}),
                       **({"delivery": delivery} if delivery else {})},
        host_overrides={"mac": {"models": ["noise", "voice"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "SOUND_AGENT_KEY"},
                                "transport": {"type": "http", "base_url": machine.url}}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}},
    )


@pytest.fixture
def written(monkeypatch):
    return stand_in_soundfile(monkeypatch)


@pytest.fixture
def pool(request, monkeypatch, written):
    monkeypatch.setenv("SOUND_AGENT_KEY", "test-agent-key")
    settings = getattr(request, "param", {})
    machine = Machine()
    with a_pool(machine, **settings) as harness:
        harness.machine = machine
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        harness.supervisor._agent_transport = SoundingAgent().transport
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            harness.reprobe()
            rows = {r["host_id"]: dict(r) for r in harness.database.query("SELECT host_id, state FROM hosts")}
            if rows.get("mac", {}).get("state") == "ready":
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"mac never ready: {rows}")
        try:
            yield harness
        finally:
            server.stop()
            machine.stop()


def sound(pool, key=APP_KEY, prefix="", headers=None, **fields):
    body = {"model": "noise", "prompt": "rain on a tin roof", **fields}
    return httpx.post(f"{pool.url}{prefix}/v1/audio/generations", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {key}", **(headers or {})})


def facts_of(answer):
    with wave.open(io.BytesIO(answer.content)) as made:
        return made.getnchannels(), made.getframerate(), made.getnframes()


# --- the pool's sound request, answered by translation (D-SOUND-KIND) ---


def test_a_sound_is_made_by_the_pools_own_build_and_said_in_headers(pool):
    answered = sound(pool, seconds=2.0)
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == "audio/wav", "wav where the request names no format"
    assert answered.headers["x-gpm-translated"] == "/v1/sound -> /v1/audio/generations"
    assert answered.headers["x-gpm-host"] == "mac" and "x-gpm-cost-usd" not in answered.headers
    assert facts_of(answered) == (2, RATE, 2 * RATE), "two channels, at the model's own rate"
    assert answered.headers["x-gpm-seconds"] == "2" and answered.headers["x-gpm-sample-rate"] == str(RATE)
    assert answered.headers["x-gpm-channels"] == "2"
    call = pool.machine.pipeline.calls[-1]
    assert call["prompt"] == "rain on a tin roof" and call["seconds"] == 2.0
    assert answered.headers["x-gpm-seed"] == str(call["generator"][1]), "the seed it was drawn from, said back"


def test_a_sound_naming_no_length_is_made_at_the_pools_default_and_a_seed_asked_is_not_said_again(pool):
    answered = sound(pool, seed=5)
    assert answered.status_code == 200, answered.text
    assert pool.machine.pipeline.calls[-1]["seconds"] == 10.0 and answered.headers["x-gpm-seconds"] == "10"
    assert pool.machine.pipeline.calls[-1]["generator"] == ("generator", 5) and "x-gpm-seed" not in answered.headers


@pytest.mark.parametrize("pool", [{"sounds": {"max_seconds": 20, "default_seconds": 4}, "steps": 25}], indirect=True)
def test_the_pools_settings_and_the_builds_steps_hold_where_the_request_names_none(pool):
    assert sound(pool).status_code == 200
    call = pool.machine.pipeline.calls[-1]
    assert call["seconds"] == 4.0 and call["steps"] == 25, "the catalog's steps (D327), the pool's default length"
    assert sound(pool, steps=8).status_code == 200 and pool.machine.pipeline.calls[-1]["steps"] == 8
    longer = sound(pool, seconds=21)
    assert longer.status_code == 400 and longer.json()["reason"] == "invalid_field"
    assert "at most 20 on this pool" in longer.json()["detail"]


@pytest.mark.parametrize(("kind", "media", "written_as"), [
    ("flac", "audio/flac", ("FLAC", "PCM_16", RATE)), ("mp3", "audio/mpeg", ("MP3", "MPEG_LAYER_III", RATE)),
    ("opus", "audio/ogg", ("OGG", "OPUS", 48_000)),
])
def test_each_format_is_written_by_the_engine_and_answered_as_its_type(pool, written, monkeypatch, kind, media,
                                                                        written_as):
    import numpy

    monkeypatch.setattr(pytorch_server, "resample",
                        lambda samples, rate, to: numpy.zeros((len(samples) * to // rate, 2), dtype="float32"))
    answered = sound(pool, seconds=1.0, response_format=kind)
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == media and written[-1][:3] == written_as
    assert answered.headers["x-gpm-sample-rate"] == str(written_as[2])


@pytest.mark.parametrize(("fields", "field"), [
    ({"prompt": ""}, "prompt"), ({"prompt": "x" * 2001}, "prompt"), ({"prompt": 7}, "prompt"),
    ({"seconds": 0.2}, "seconds"), ({"seconds": "5"}, "seconds"), ({"seconds": 31}, "seconds"),
    ({"response_format": "aac"}, "response_format"), ({"response_format": "pcm"}, "response_format"),
    ({"n": 2}, "n"), ({"seed": -1}, "seed"), ({"seed": 2**31}, "seed"), ({"steps": 0}, "steps"),
    ({"steps": 101}, "steps"), ({"guidance": 51}, "guidance"), ({"guidance": True}, "guidance"),
    ({"negative_prompt": "x" * 2001}, "negative_prompt"),
])
def test_a_request_past_its_bounds_is_refused_by_name_before_any_host(pool, fields, field):
    before = len(pool.machine.pipeline.calls)
    refused = sound(pool, **fields)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    assert f"`{field}`" in refused.json()["detail"]
    assert len(pool.machine.pipeline.calls) == before


def test_a_field_the_build_cannot_take_is_refused_by_name_or_dropped_when_asked(pool):
    refused = sound(pool, loudness=3)
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
    assert "loudness" in refused.json()["detail"]
    dropped = sound(pool, loudness=3, seconds=1.0, headers={"X-GPM-Unsupported": "drop"})
    assert dropped.status_code == 200, dropped.text
    assert "loudness" in dropped.headers["x-gpm-dropped"]


def test_a_stream_is_never_dropped_into_a_whole_sound(pool):
    refused = sound(pool, stream=True, headers={"X-GPM-Unsupported": "drop"})
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"


def test_a_length_past_the_pools_most_is_refused_before_the_models_own_is_read(pool):
    refused = sound(pool, seconds=48.0)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", "past the pool's 30 first"
    assert "at most 30 on this pool" in refused.json()["detail"]


@pytest.mark.parametrize("pool", [{"sounds": {"max_seconds": 60}}], indirect=True)
def test_a_length_the_pool_allows_and_the_model_does_not_is_refused_in_openais_shape(pool):
    refused = sound(pool, seconds=48.0)
    assert refused.status_code == 400, refused.text
    assert "seconds is at most 47.5" in refused.json()["error"]["message"]


# --- the sound kind: its path alone (D-SOUND-KIND, D-SOUND-TASK) ---


def test_a_sound_build_is_never_asked_on_predict_nor_on_speech(pool):
    predict = httpx.post(f"{pool.url}/v1/predict", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=30,
                         json={"model": "noise", "inputs": {"prompt": "rain"}})
    assert predict.status_code == 400 and predict.json()["reason"] == "kind_not_served", predict.text
    speech = httpx.post(f"{pool.url}/v1/audio/speech", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=30,
                        json={"model": "noise", "input": "Hello"})
    assert speech.status_code == 400 and speech.json()["reason"] == "kind_not_served", speech.text
    direct = httpx.post(f"{pool.machine.url}/v1/predict", timeout=30,
                        json={"model": "sounder", "inputs": {"prompt": "rain"}})
    assert direct.status_code == 400 and "refused for it" in direct.json()["error"]["message"]


def test_a_workloads_sound_is_asked_on_its_own_prefix(pool):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name="effects", model="noise", builds={"noise": "sounder"}, latency_s=20, parallel=1,
                          kind="roi", lease_id="lease-e", state="serving", workers_per_host=1, hosts_at_start=1,
                          plan={"may_borrow": True}, created_at=now, updated_at=now))
    _, key = store.mint_key("effects")
    pool.loop.run(pool.state.registry.refresh())
    said = sound(pool, key=key, prefix="/w/effects", seconds=1.0)
    # Past the sound's checks and on to the workload's own hosts, of which this pool has none.
    assert said.status_code == 503 and said.json()["reason"] == "workload_preparing", said.text
    refused = sound(pool, key=key, prefix="/w/effects", seconds=0.1)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"


def test_the_engine_takes_sound_by_translation_to_its_own_path_and_says_its_kind():
    from gpm_server import translate
    from gpm_server.engines.trained import PytorchEngine

    engine = PytorchEngine()
    assert engine.translates("/v1/audio/generations") and "/v1/audio/generations" not in engine.inference_paths()
    assert engine.kind_of("/v1/audio/generations") == "sound"
    made = engine.translation("/v1/audio/generations", "sounder", lenient=False, default_max_tokens=1, stream=False)
    assert isinstance(made, translate.SoundTranslation) and made.target_path == "/v1/sound"
    assert json.loads(made.request(b'{"model": "sounder", "prompt": "rain"}')) == \
        {"model": "sounder", "inputs": {"prompt": "rain", "seconds": 10.0, "format": "wav"}}
    assert made.media_type == "audio/wav"
    with pytest.raises(ValueError, match="another format"):
        made.response(b'{"outputs": {"audio": "AAAA", "format": "flac"}}')
    assert made.response(b'{"outputs": {"audio": "AAAA", "format": "wav", "audio_seconds": 1.5, "sample_rate": '
                         b'44100, "channels": 2, "seed": 9}}') == b"\0\0\0"
    assert made.headers == {"X-GPM-Seconds": "1.5", "X-GPM-Sample-Rate": "44100", "X-GPM-Channels": "2",
                            "X-GPM-Seed": "9"}
    assert translate.sound_unsupported(b'{"model": "m", "prompt": "x", "loudness": 1}') == ["loudness"]
    assert translate.sound_unsupported(b'{"model": "m", "prompt": "x", "n": 1, "stream": false, "user": "u"}') == []


def test_a_pool_with_no_sound_build_refuses_the_path_as_a_kind_it_does_not_serve():
    with pool_harness([EngineSpec(id="h1", resident={"chatter:7b"})], model_set=["chatter"],
                      catalog={"chatter": {"variants": [{"tag": "chatter:7b"}]}}) as harness:
        refused = httpx.post(f"{harness.url}/v1/audio/generations", headers={"Authorization": f"Bearer {APP_KEY}"},
                             json={"model": "chatter", "prompt": "rain"}, timeout=30)
        assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


# --- the SDK (both clients) ---


def test_the_sdk_makes_a_sound_and_says_what_the_pool_said_of_it(pool):
    import asyncio

    from gpm_client import AsyncPoolClient, PoolClient, Sound

    with PoolClient(pool.url, api_key=APP_KEY) as client:
        made = client.sound("noise", "a door creaks", seconds=1.5, format="wav", steps=6, negative_prompt="music")
    assert isinstance(made, Sound) and made.audio[:4] == b"RIFF" and made.content_type == "audio/wav"
    assert (made.seconds, made.sample_rate, made.channels) == (1.5, RATE, 2) and made.host == "mac"
    call = pool.machine.pipeline.calls[-1]
    assert (call["prompt"], call["seconds"], call["steps"], call["negative_prompt"]) == ("a door creaks", 1.5, 6, "music")
    assert made.seed == call["generator"][1], "the seed drawn, read from the pool's header"

    async def asked():
        async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
            return await client.sound("noise", "a bell", seconds=1.0, seed=3, guidance=2.0)

    again = asyncio.run(asked())
    assert again.seed == 3 and again.seconds == 1.0 and pool.machine.pipeline.calls[-1]["guidance"] == 2.0


# --- found by review ---


def test_a_speech_model_named_on_the_sound_path_is_a_kind_it_does_not_serve(pool):
    refused = sound(pool, model="voice")
    assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


def test_a_field_the_pool_reads_sent_as_null_is_unsaid(pool):
    answered = sound(pool, seconds=None, seed=None, steps=None, guidance=None, negative_prompt=None, n=None,
                     response_format=None, stream=None)
    assert answered.status_code == 200, answered.text
    assert "x-gpm-dropped" not in answered.headers and answered.headers["content-type"] == "audio/wav"
    assert pool.machine.pipeline.calls[-1]["seconds"] == 10.0 and "x-gpm-seed" in answered.headers


def test_a_stream_said_as_anything_but_false_is_refused(pool):
    for stream in (0, 1, "yes"):
        refused = sound(pool, stream=stream)
        assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature", (stream, refused.text)


def test_a_negative_prompt_the_pipeline_would_not_read_is_refused_by_its_build(pool):
    refused = sound(pool, negative_prompt="music", guidance=1)
    assert refused.status_code == 400 and "guidance above 1" in refused.json()["error"]["message"], refused.text


@pytest.mark.parametrize("pool", [{"delivery": {"max_picture_mb": 0.01, "max_buffer_mb": 0.01}}], indirect=True)
def test_a_sound_larger_than_the_pool_holds_whole_is_refused_never_streamed_without_its_headers(pool):
    refused = sound(pool, seconds=1.0)
    assert refused.status_code == 502 and refused.json()["reason"] == "answer_too_large", refused.text
    assert "max_picture_mb" in refused.json()["detail"]


@pytest.mark.parametrize("pool", [{"delivery": {"max_buffer_mb": 0.01}}], indirect=True)
def test_a_sound_is_held_whole_to_the_picture_limit_not_the_buffer(pool):
    answered = sound(pool, seconds=1.0)
    assert answered.status_code == 200 and answered.headers["x-gpm-seconds"] == "1", answered.text


def test_a_sound_is_kept_only_when_the_app_says_use_and_given_again_with_what_was_said_of_it(pool, tmp_path):
    pool.state.config.pool.answer_cache.enabled = True
    pool.state.config.pool.answer_cache.directory = str(tmp_path / "kept")
    session = {"X-GPM-Session": "effects-a"}
    first = sound(pool, seconds=1.0, headers=session)
    again = sound(pool, seconds=1.0, headers=session)
    assert "x-gpm-cache" not in again.headers and first.headers["x-gpm-seed"] != "", "drawn afresh: not kept unsaid"
    used = {**session, "X-GPM-Cache": "use"}
    kept = sound(pool, seconds=1.5, headers=used)
    calls = len(pool.machine.pipeline.calls)
    given = sound(pool, seconds=1.5, headers=used)
    assert given.headers.get("x-gpm-cache") == "hit" and len(pool.machine.pipeline.calls) == calls
    assert given.content == kept.content
    for name in ("x-gpm-seconds", "x-gpm-sample-rate", "x-gpm-channels", "x-gpm-seed", "content-type"):
        assert given.headers[name] == kept.headers[name], name
