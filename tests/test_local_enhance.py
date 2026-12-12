"""A recording made better on the pool's own machines (S29 (c): D358, D359).

Against the real router, control API and the agent's real PyTorch server, run here on loopback with
an enhancement build loaded as `test_enhance_engine`'s stand-in network. No PyTorch, no model, no
download.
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
from test_enhance_engine import Network, enhance_entry, wav
from test_sound_engine import SoundRuntime

GB = 10**9
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ADMIN_KEY = "gpmx_enhance_admin"
CLEANER = {"tag": "cleaner", "engine": "pytorch", "task": "enhance-audio", "dtype": "float32",
           "weights": {"hub": "owner/enhance-model", "revision": COMMIT}}
ON = {"enabled": True, "shared": True}


class CleaningAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the enhancement build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "cleaner", "on_disk": True, "loaded": True}]})


class Machine:
    """The agent's own PyTorch server, serving one enhancement build on loopback."""

    def __init__(self):
        self.loaded = []

        def load(entry, runtime):
            network = Network()
            self.loaded.append(network)
            return network

        self.server = pytorch_server.Server(None, runtime=SoundRuntime(), loader=load, available=lambda: 40 * GB,
                                            total=lambda: 48 * GB, settle_s=0.0)
        self.server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"cleaner": enhance_entry()}}).encode())
        self.http = pytorch_server.serve(self.server, 0)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    @property
    def network(self):
        return self.loaded[-1]

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


def a_pool(machine, enhancements=None, delivery=None, answer_cache=None):
    speaker = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
               "weights": {"hub": "owner/speech-model", "revision": COMMIT}}
    return pool_harness(
        [EngineSpec(id="mac", resident={"cleaner"}, engine="pytorch")],
        model_set=["clean", "voice"], catalog={"clean": {"variants": [CLEANER]}, "voice": {"variants": [speaker]}},
        pool_settings={"models_per_host": "declared", **({"enhancements": enhancements} if enhancements else {}),
                       **({"delivery": delivery} if delivery else {}),
                       **({"answer_cache": answer_cache} if answer_cache else {})},
        host_overrides={"mac": {"models": ["clean", "voice"],
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "ENHANCE_AGENT_KEY"},
                                "transport": {"type": "http", "base_url": machine.url}}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}},
    )


@pytest.fixture
def written(monkeypatch):
    return stand_in_soundfile(monkeypatch)


@pytest.fixture
def pool(request, monkeypatch, written):
    monkeypatch.setenv("ENHANCE_AGENT_KEY", "test-agent-key")
    settings = getattr(request, "param", {"enhancements": ON})
    machine = Machine()
    with a_pool(machine, **settings) as harness:
        harness.machine = machine
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        harness.supervisor._agent_transport = CleaningAgent().transport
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


def enhance(pool, recording=None, key=APP_KEY, prefix="", headers=None, files=None, **fields):
    data = {"model": "clean", **fields}
    sent = files if files is not None else {"file": ("note.wav", recording if recording is not None else wav(2.0))}
    return httpx.post(f"{pool.url}{prefix}/v1/audio/enhancements", data=data, files=sent, timeout=30,
                      headers={"Authorization": f"Bearer {key}", **(headers or {})})


def facts_of(answer):
    with wave.open(io.BytesIO(answer.content)) as made:
        return made.getnchannels(), made.getframerate(), made.getnframes()


# --- the pool's enhancement form, answered by translation (D358) ---


def test_a_recording_is_cleaned_by_the_pools_own_build_and_said_in_headers(pool):
    answered = enhance(pool, wav(2.0, 22_050, 2))
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == "audio/wav", "wav where the form names no format"
    assert answered.headers["x-gpm-translated"] == "/v1/enhance -> /v1/audio/enhancements"
    assert answered.headers["x-gpm-host"] == "mac" and "x-gpm-cost-usd" not in answered.headers
    assert facts_of(answered) == (1, 22_050, 2 * 22_050), "one channel, at the recording's own rate and length"
    assert answered.headers["x-gpm-channels"] == "1" and answered.headers["x-gpm-sample-rate"] == "22050"
    assert answered.headers["x-gpm-seconds"] == "2" and "x-gpm-seed" not in answered.headers
    assert pool.machine.network.calls[-1]["rate"] == 22_050


@pytest.mark.parametrize(("kind", "media"), [("flac", "audio/flac"), ("mp3", "audio/mpeg"), ("opus", "audio/ogg")])
def test_each_format_is_answered_as_its_type(pool, written, monkeypatch, kind, media):
    import numpy

    monkeypatch.setattr(pytorch_server, "resample",
                        lambda samples, rate, to: numpy.zeros(len(samples) * to // rate, dtype="float32"))
    answered = enhance(pool, wav(1.0), response_format=kind)
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == media and answered.headers["x-gpm-channels"] == "1"


@pytest.mark.parametrize(("recording", "fields", "field"), [
    (b"OggS" + b"\0" * 200, {}, "file"),
    (b"not a recording at all", {}, "file"),
    ("short", {}, "file"),
    ("ok", {"response_format": "pcm"}, "response_format"),
    ("ok", {"response_format": "aac"}, "response_format"),
    ("ok", {"prompt": "make it louder"}, "prompt"),
    ("ok", {"stream": "true"}, "stream"),
])
def test_a_form_past_its_bounds_is_refused_by_name_before_any_host(pool, recording, fields, field):
    sent = {"ok": wav(1.0), "short": wav(0.25)}.get(recording, recording)
    before = len(pool.machine.network.calls)
    refused = enhance(pool, sent, **fields)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    assert f"`{field}`" in refused.json()["detail"]
    assert len(pool.machine.network.calls) == before


def test_a_recording_sent_as_text_not_as_a_file_is_refused(pool):
    refused = httpx.post(f"{pool.url}/v1/audio/enhancements", headers={"Authorization": f"Bearer {APP_KEY}"},
                         data={"model": "clean", "file": "https://example.com/note.wav"},
                         files={"other": ("x", b"x")}, timeout=30)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    linked = httpx.post(f"{pool.url}/v1/audio/enhancements", headers={"Authorization": f"Bearer {APP_KEY}"},
                        files={"model": (None, "clean"), "file": (None, "https://example.com/note.wav")}, timeout=30)
    assert linked.status_code == 400 and "`file`" in linked.json()["detail"], linked.text


def test_a_json_body_is_not_an_enhancement(pool):
    refused = httpx.post(f"{pool.url}/v1/audio/enhancements", headers={"Authorization": f"Bearer {APP_KEY}"},
                         json={"model": "clean", "file": "UklGRg=="}, timeout=30)
    assert refused.status_code == 400, refused.text


@pytest.mark.parametrize("pool", [{"enhancements": {**ON, "max_seconds": 3}}], indirect=True)
def test_a_recording_past_the_pools_longest_is_refused_by_name(pool):
    refused = enhance(pool, wav(4.0))
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    assert "at most 3 s on this pool" in refused.json()["detail"]
    assert enhance(pool, wav(2.5)).status_code == 200


# --- the switch: off unless the operator turns it on (D358) ---


@pytest.mark.parametrize("pool", [{}], indirect=True)
def test_the_path_is_off_by_default_and_said_so_by_name(pool):
    refused = enhance(pool, wav(1.0))
    assert refused.status_code == 403 and refused.json()["reason"] == "enhancements_off", refused.text
    assert "pool.enhancements.enabled is off" in refused.json()["detail"]
    assert pool.machine.network.calls[-1]["rate"] == 16_000 and len(pool.machine.network.calls) == 1, \
        "only the warm-up: nothing reached the build"
    from gpm_client import PoolClient, PoolRequestError

    with PoolClient(pool.url, api_key=APP_KEY) as client, pytest.raises(PoolRequestError) as refused_sdk:
        client.enhance("clean", wav(1.0))
    assert refused_sdk.value.reason == "enhancements_off"


@pytest.mark.parametrize("pool", [{"enhancements": {"enabled": True}}], indirect=True)
def test_on_but_not_for_the_shared_keys_is_refused_for_them(pool):
    refused = enhance(pool, wav(1.0))
    assert refused.status_code == 403 and "pool.enhancements.shared" in refused.json()["detail"], refused.text


def workload(pool, name):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name=name, model="clean", builds={"clean": "cleaner"}, latency_s=20, parallel=1,
                          kind="roi", lease_id=f"lease-{name}", state="serving", workers_per_host=1, hosts_at_start=1,
                          plan={"may_borrow": True}, created_at=now, updated_at=now))
    _, key = store.mint_key(name)
    pool.loop.run(pool.state.registry.refresh())
    return key


@pytest.mark.parametrize("pool", [{"enhancements": {"enabled": True, "workloads": ["notes"]}}], indirect=True)
def test_a_workload_named_may_and_another_may_not(pool):
    named = enhance(pool, wav(1.0), key=workload(pool, "notes"), prefix="/w/notes")
    # Past the switch and the recording's checks, on to the workload's own hosts, of which this pool has none.
    assert named.status_code == 503 and named.json()["reason"] == "workload_preparing", named.text
    other = enhance(pool, wav(1.0), key=workload(pool, "others"), prefix="/w/others")
    assert other.status_code == 403 and "pool.enhancements.workloads" in other.json()["detail"], other.text


# --- the enhancement kind: its path alone ---


def test_an_enhancement_build_is_never_asked_on_predict_nor_on_transcription(pool):
    predict = httpx.post(f"{pool.url}/v1/predict", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=30,
                         json={"model": "clean", "inputs": {"audio": "UklGRg=="}})
    assert predict.status_code == 400 and predict.json()["reason"] == "kind_not_served", predict.text
    heard = httpx.post(f"{pool.url}/v1/audio/transcriptions", headers={"Authorization": f"Bearer {APP_KEY}"},
                       data={"model": "clean"}, files={"file": ("a.wav", wav(1.0))}, timeout=30)
    assert heard.status_code == 400 and heard.json()["reason"] == "kind_not_served", heard.text


def test_a_speech_model_named_on_the_enhancement_path_is_a_kind_it_does_not_serve(pool):
    refused = enhance(pool, wav(1.0), model="voice")
    assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


def test_a_pool_with_no_enhancement_build_refuses_the_path_as_a_kind_it_does_not_serve():
    with pool_harness([EngineSpec(id="h1", resident={"chatter:7b"})], model_set=["chatter"],
                      catalog={"chatter": {"variants": [{"tag": "chatter:7b"}]}},
                      pool_settings={"enhancements": ON}) as harness:
        refused = httpx.post(f"{harness.url}/v1/audio/enhancements", headers={"Authorization": f"Bearer {APP_KEY}"},
                             data={"model": "chatter"}, files={"file": ("a.wav", wav(1.0))}, timeout=30)
        assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


def test_the_engine_takes_an_enhancement_by_translation_to_its_own_path_and_says_its_kind():
    from gpm_server import translate
    from gpm_server.engines.trained import PytorchEngine

    engine = PytorchEngine()
    assert engine.translates("/v1/audio/enhancements") and "/v1/audio/enhancements" not in engine.inference_paths()
    assert engine.kind_of("/v1/audio/enhancements") == "enhance"
    made = engine.translation("/v1/audio/enhancements", "cleaner", lenient=False, default_max_tokens=1, stream=False)
    assert isinstance(made, translate.EnhanceTranslation) and made.target_path == "/v1/enhance"
    body = httpx.Request("POST", "http://x", data={"model": "cleaner", "response_format": "flac"},
                         files={"file": ("a.wav", b"RIFFdata")})
    content_type, sent = body.headers["content-type"], body.read()
    with pytest.raises(ValueError, match="Content-Type"):
        made.request(sent)
    made.content_type = content_type
    assert json.loads(made.request(sent)) == {"model": "cleaner", "inputs": {"audio": "UklGRmRhdGE=", "format": "flac"}}
    assert made.media_type == "audio/flac"
    with pytest.raises(ValueError, match="one channel"):
        made.response(b'{"outputs": {"audio": "AAAA", "format": "flac", "channels": 2}}')
    assert made.response(b'{"outputs": {"audio": "AAAA", "format": "flac", "audio_seconds": 1.5, "sample_rate": '
                         b'16000, "channels": 1}}') == b"\0\0\0"
    assert made.headers == {"X-GPM-Seconds": "1.5", "X-GPM-Sample-Rate": "16000", "X-GPM-Channels": "1"}
    made.response(b'{"outputs": {"audio": "AAAA", "format": "flac", "channels": 1, "watermarked": true}}')
    assert made.headers["X-GPM-Watermarked"] == "true", "a re-synthesising network's mark, said"


# --- nothing kept ---


@pytest.mark.parametrize("pool", [{"enhancements": ON, "answer_cache": {"enabled": True}}], indirect=True)
def test_a_cleaned_recording_is_never_kept_even_when_the_app_says_use(pool, tmp_path):
    pool.state.config.pool.answer_cache.directory = str(tmp_path / "kept")
    used = {"X-GPM-Session": "notes-a", "X-GPM-Cache": "use"}
    recording = wav(1.0)
    first = enhance(pool, recording, headers=used)
    calls = len(pool.machine.network.calls)
    again = enhance(pool, recording, headers=used)
    assert first.status_code == again.status_code == 200, again.text
    assert "x-gpm-cache" not in again.headers and len(pool.machine.network.calls) == calls + 1, "cleaned again"
    kept = tmp_path / "kept"
    assert not kept.exists() or not [p for p in kept.rglob("*") if p.is_file()], "nothing of it written"


@pytest.mark.parametrize("pool", [{"enhancements": ON, "delivery": {"max_picture_mb": 0.01, "max_buffer_mb": 0.01}}],
                         indirect=True)
def test_a_cleaned_recording_larger_than_the_pool_holds_whole_is_refused(pool):
    refused = enhance(pool, wav(2.0))
    assert refused.status_code == 502 and refused.json()["reason"] == "answer_too_large", refused.text
    assert "the cleaned recording" in refused.json()["detail"]


# --- the SDK (both clients) ---


def test_the_sdk_cleans_a_recording_and_chains_a_transcription(pool, monkeypatch):
    import asyncio

    from gpm_client import AsyncPoolClient, Enhanced, PoolClient, Transcript

    with PoolClient(pool.url, api_key=APP_KEY) as client:
        cleaned = client.enhance("clean", wav(1.5, 16_000, 2), format="wav")
    assert isinstance(cleaned, Enhanced) and cleaned.audio[:4] == b"RIFF" and cleaned.content_type == "audio/wav"
    assert (cleaned.seconds, cleaned.sample_rate, cleaned.channels, cleaned.host) == (1.5, 16_000, 1, "mac")

    async def asked():
        async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
            return await client.enhance("clean", wav(1.0))

    assert asyncio.run(asked()).seconds == 1.0

    sent = []

    def transcribe(self, model, file, **options):
        sent.append((model, file.name, file.read(), options))
        return Transcript(text="cleaned words")

    async def transcribe_async(self, model, file, **options):
        return transcribe(self, model, file, **options)

    monkeypatch.setattr(PoolClient, "transcribe", transcribe)
    monkeypatch.setattr(AsyncPoolClient, "transcribe", transcribe_async)
    with PoolClient(pool.url, api_key=APP_KEY) as client:
        said = client.transcribe_cleaned("whisper", io.BytesIO(wav(1.0)), enhance_model="clean", language="he")
    assert said.text == "cleaned words"
    model, name, audio, options = sent[-1]
    assert model == "whisper" and name == "audio.wav" and audio[:4] == b"RIFF" and options["language"] == "he"

    async def chained():
        async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
            note = io.BytesIO(wav(1.0))
            note.name = "/recordings/note.mp3"
            return await client.transcribe_cleaned("whisper", note, enhance_model="clean", cache="off")

    assert asyncio.run(chained()).text == "cleaned words"
    assert sent[-1][1] == "note.wav" and sent[-1][3]["cache"] == "off"
