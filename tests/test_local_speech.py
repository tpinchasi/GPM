"""Speech on the pool's own machines, asked in OpenAI's format (S24 stage 4, D268, D269).

Against the real router, control API and the agent's real PyTorch server, run here on loopback with
a speech build loaded as stand-ins: a model that says silence, a watermark that marks it and a
Hebrew step that writes a vowel (`fakes.speech`). No PyTorch, no model, no download.
"""

from __future__ import annotations

import io
import json
import threading
import time
import wave

import httpx
import numpy
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from fakes.speech import MARK, RATE, VOWEL, Runtime, speech_entry, speech_loader, stand_in_soundfile
from gpm_agent import pytorch_server
from gpm_server.supervisor.control import create_control_app
from gpm_server.workload_store import Workload, WorkloadStore

GB = 10**9
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ADMIN_KEY = "gpmx_speech_admin"
SPEAKER = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
           "weights": {"hub": "owner/speech-model", "revision": COMMIT}}


def wav(seconds=8.0, rate=16_000):
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(b"\x10\x00" * int(seconds * rate))
    return out.getvalue()


class SpeakingAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the speech build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "speaker", "on_disk": True, "loaded": True}]})


class Machine:
    """The agent's own PyTorch server, serving one speech build on loopback."""

    def __init__(self, **entry):
        self.loaded = []
        self.server = pytorch_server.Server(None, runtime=Runtime(), loader=speech_loader(self.loaded),
                                            available=lambda: 40 * GB, total=lambda: 48 * GB, settle_s=0.0)
        self.server.apply_plan(json.dumps({"reserve_bytes": 8 * GB,
                                           "builds": {"speaker": speech_entry(**entry)}}).encode())
        self.http = pytorch_server.serve(self.server, 0)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    @property
    def speaking(self):
        return self.loaded[-1]

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def written(monkeypatch):
    return stand_in_soundfile(monkeypatch)


def a_pool(machine, voices=None, cache=None, hosted=False, both=False, workers=1):
    catalog = {"voice": {"variants": [SPEAKER]}}
    if both:  # the same model from a hosted API too
        catalog["voice"]["variants"].append({"tag": "provider-voice-too", "engine": "openai-api", "serves": ["speech"],
                                             "price": {"per_million_characters": 15.0}})
    if hosted:
        catalog["far-voice"] = {"variants": [{"tag": "provider-voice", "engine": "openai-api", "serves": ["speech"],
                                              "price": {"per_million_characters": 15.0}}]}
    return pool_harness(
        [EngineSpec(id="mac", resident={"speaker"}, engine="pytorch", workers=workers)],
        model_set=["voice", *(["far-voice"] if hosted else [])], catalog=catalog,
        pool_settings={"models_per_host": "declared", "voices": voices or {"enabled": True, "shared": True},
                       **({"answer_cache": cache} if cache else {})},
        host_overrides={"mac": {"models": ["voice"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "SPEECH_AGENT_KEY"},
                                "transport": {"type": "http", "base_url": machine.url}}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 2, "capabilities": [],
                      "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1", "bearer_env": "SPEECH_HOSTED_KEY"}}]
        if hosted else [],
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}},
    )


@pytest.fixture
def pool(request, monkeypatch, written):
    monkeypatch.setenv("SPEECH_AGENT_KEY", "test-agent-key")
    monkeypatch.setenv("SPEECH_HOSTED_KEY", "test-hosted-key")
    settings = getattr(request, "param", {})
    machine = Machine(**settings.pop("entry", {}))
    with a_pool(machine, **settings) as harness:
        harness.machine = machine
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        harness.supervisor._agent_transport = SpeakingAgent().transport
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


def speak(pool, key=APP_KEY, prefix="", headers=None, **fields):
    body = {"model": "voice", "input": "Hello there", **fields}
    return httpx.post(f"{pool.url}{prefix}/v1/audio/speech", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {key}", **(headers or {})})


def register(pool, key=APP_KEY, prefix="", transcript=None):
    data = {"name": "Narrator", "consent": "true", **({"transcript": transcript} if transcript else {})}
    answered = httpx.post(f"{pool.url}{prefix}/v1/audio/voices", headers={"Authorization": f"Bearer {key}"},
                          files={"audio_sample": ("sample.wav", wav(), "audio/wav")}, data=data, timeout=30)
    assert answered.status_code == 200, answered.text
    return answered.json()["id"]


def named_key(pool, app):
    with httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}) as admin:
        key = admin.post("/pool/apps", json={"app": app}).json()["connection"]["api_key"]
    pool.loop.run(pool.state.registry.refresh())
    return key


def samples_of(answer):
    with wave.open(io.BytesIO(answer.content)) as said:
        return said.getframerate(), numpy.frombuffer(said.readframes(said.getnframes()), dtype="<i2")


# --- OpenAI's request, unchanged, answered by translation (D269) ---


def test_speech_asked_in_openais_format_is_spoken_by_the_pools_own_build_and_costs_nothing(pool):
    answered = speak(pool, voice="default", response_format="wav")
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == "audio/wav"
    assert answered.headers["x-gpm-translated"] == "/v1/speech -> /v1/audio/speech"
    assert answered.headers["x-gpm-host"] == "mac" and "x-gpm-cost-usd" not in answered.headers
    rate, samples = samples_of(answered)
    assert rate == RATE and (samples == int(MARK * 32767)).all(), "silence spoken, the watermark heard in it"
    assert pool.machine.speaking.model.calls[-1]["text"] == "Hello there"


@pytest.mark.parametrize(("kind", "media", "written_as"), [
    (None, "audio/mpeg", ("MP3", "MPEG_LAYER_III")), ("mp3", "audio/mpeg", ("MP3", "MPEG_LAYER_III")),
    ("opus", "audio/ogg", ("OGG", "OPUS")), ("flac", "audio/flac", ("FLAC", "PCM_16")), ("wav", "audio/wav", None),
    ("pcm", "audio/pcm", None),
])
def test_each_format_is_written_by_the_engine_and_answered_as_its_type(pool, written, monkeypatch, kind, media,
                                                                        written_as):
    monkeypatch.setattr(pytorch_server, "resample", lambda samples, rate, to: numpy.zeros(len(samples) * to // rate))
    answered = speak(pool, **({"response_format": kind} if kind else {}))
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == media
    if written_as is not None:
        assert written[-1][:2] == written_as and answered.content.startswith(written_as[0].encode())
    if kind == "pcm":
        assert len(answered.content) == 2 * 2400, "24 kHz, 16 bits, no header"


def test_speed_and_seed_are_carried_and_the_answer_is_still_marked(pool, monkeypatch):
    stretched = []
    monkeypatch.setattr(pytorch_server, "stretch", lambda samples, speed: stretched.append(speed) or samples[::2])
    answered = speak(pool, response_format="wav", speed=2.0, seed=11)
    assert answered.status_code == 200, answered.text
    assert stretched == [2.0] and pool.machine.speaking.model.calls[-1]["seed"] == 11
    assert (samples_of(answered)[1] == int(MARK * 32767)).all()


@pytest.mark.parametrize(("fields", "named"), [
    ({"response_format": "aac"}, "response_format 'aac'"),
    ({"voice": "alloy"}, "voice 'alloy' (one of OpenAI's"),
    ({"instructions": "whisper it"}, "instructions"),
    ({"temperature": 0.5}, "temperature"),
])
def test_what_a_speech_build_cannot_do_is_refused_by_name_or_dropped_when_asked(pool, fields, named):
    refused = speak(pool, **fields)
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
    assert named in refused.json()["detail"]
    dropped = speak(pool, headers={"X-GPM-Unsupported": "drop"}, **fields)
    assert dropped.status_code == 200, dropped.text
    assert named.split(" (")[0] in dropped.headers["x-gpm-dropped"]
    assert dropped.headers["content-type"] == "audio/mpeg", "dropped, it answers in OpenAI's own default"


def test_a_stream_of_events_is_never_dropped_into_whole_speech(pool):
    refused = speak(pool, stream_format="sse", headers={"X-GPM-Unsupported": "drop"})
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"


def test_text_past_the_builds_bound_and_a_voice_it_lacks_are_refused_in_openais_shape(pool):
    long = speak(pool, input="x" * 501)
    assert long.status_code == 400 and "at most 500 characters" in long.json()["detail"]
    unknown = speak(pool, voice="calm")
    assert unknown.status_code == 400 and "own voices are default" in unknown.json()["error"]["message"]


def test_hebrew_is_given_its_vowels_where_the_build_has_its_step(pool):
    assert speak(pool, input="שלום עולם").status_code == 200
    assert pool.machine.speaking.hebrew.calls[-1] == "שלום עולם"
    pointed = "ש" + VOWEL + "ל" + VOWEL + "ו" + VOWEL + "ם" + VOWEL + " ע" + VOWEL + "ו" + VOWEL + "ל" + VOWEL + "ם" + VOWEL
    assert pool.machine.speaking.model.calls[-1]["text"] == "Shalavama avalama", \
        "the step's pointing, handed to the model in Latin letters (D275) with no stress mark (D291)"
    assert pytorch_server.hebrew_in_latin(pointed, True) == "Shalavamá avalamá"
    assert speak(pool, input="שָׁלוֹם").status_code == 200
    assert pool.machine.speaking.hebrew.calls[-1] == "שלום עולם", "the step's model is not run on it"
    assert pool.machine.speaking.model.calls[-1]["text"] == "Shalom", "the app's own marks, read in Latin letters"
    assert speak(pool, input="עולם לָךְ").status_code == 200
    assert pool.machine.speaking.hebrew.calls[-1] == "עולם לך", "the whole text, the app's marks taken out (D279)"
    assert pool.machine.speaking.model.calls[-1]["text"] == "Avalama lakh", "the step's word, then the app's"


@pytest.mark.parametrize("pool", [{"entry": {"parts": ["watermark"]}}], indirect=True)
def test_a_build_without_its_hebrew_step_speaks_hebrew_as_written(pool):
    assert speak(pool, input="שלום").status_code == 200
    assert pool.machine.speaking.hebrew is None and pool.machine.speaking.model.calls[-1]["text"] == "שלום"


# --- a registered voice (D253 to D255), opened with the request's own key (D269) ---


def test_a_registered_voice_is_spoken_in_with_its_sample_and_transcript(pool):
    voice = register(pool, transcript="Good evening, everyone.")
    answered = speak(pool, voice={"id": voice}, response_format="wav")
    assert answered.status_code == 200, answered.text
    call = pool.machine.speaking.model.calls[-1]
    assert call["sample"][:4] == b"RIFF" and call["sample_text"] == "Good evening, everyone."
    with wave.open(io.BytesIO(call["sample"])) as sample:
        assert sample.getframerate() == 16_000 and sample.getnframes() == 8 * 16_000
    assert (samples_of(answered)[1] == int(MARK * 32767)).all(), "a cloned voice is marked as every answer is"


def test_a_built_in_voice_and_a_registered_one_are_told_apart(pool):
    voice = register(pool)
    speak(pool, voice="default")
    assert pool.machine.speaking.model.calls[-1]["sample"] is None
    speak(pool, voice={"id": voice})
    assert pool.machine.speaking.model.calls[-1]["sample"] is not None
    named_as_text = speak(pool, voice=voice)
    assert named_as_text.status_code == 400 and '{"id": "' in named_as_text.json()["detail"]


@pytest.mark.parametrize("voice", [{"id": "voice_short"}, {"id": "voice_" + "0" * 32, "sample": "x"}, {"name": "x"}, 7])
def test_a_voice_that_is_neither_a_name_nor_one_id_is_refused(pool, voice):
    refused = speak(pool, voice=voice)
    assert refused.status_code == 400 and refused.json()["reason"] in ("invalid_voice", "unsupported_feature")


@pytest.mark.parametrize("pool", [{"voices": {"enabled": False}}], indirect=True)
def test_voices_are_off_unless_the_operator_turns_them_on(pool):
    refused = speak(pool, voice={"id": "voice_" + "a" * 32})
    assert refused.status_code == 403 and refused.json()["reason"] == "voices_off"
    assert pool.machine.speaking.model.calls[-1]["text"].startswith("Hello,"), "only the warm-up ran"
    assert speak(pool, voice="default").status_code == 200, "a built-in voice needs no registry"


@pytest.mark.parametrize("pool", [{"voices": {"enabled": True, "shared": False, "workloads": ["narration"]}}],
                         indirect=True)
def test_voices_are_turned_on_per_workload(pool):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name="narration", model="voice", builds={"voice": "speaker"}, latency_s=20, parallel=1,
                          kind="roi", lease_id="lease-n", state="serving", workers_per_host=1, hosts_at_start=1,
                          plan={"may_borrow": True}, created_at=now, updated_at=now))
    _, key = store.mint_key("narration")
    pool.loop.run(pool.state.registry.refresh())
    voice = register(pool, key=key, prefix="/w/narration")
    said = speak(pool, key=key, prefix="/w/narration", voice={"id": voice})
    # Past the voice's checks — on for this workload, opened with its key — and on to the workload's
    # own hosts, of which this pool has none.
    assert said.status_code == 503 and said.json()["reason"] == "workload_preparing", said.text
    refused = speak(pool, voice={"id": voice})
    assert refused.status_code == 403 and refused.json()["reason"] == "voices_off", "the shared app keys are not on"


def test_another_apps_voice_is_never_opened(pool):
    shop = named_key(pool, "shop")
    theirs = register(pool, key=shop)
    refused = speak(pool, voice={"id": theirs})
    assert refused.status_code == 404 and refused.json()["reason"] == "no_such_voice"
    assert "only with the key that registered it" in refused.json()["detail"]
    assert speak(pool, key=shop, voice={"id": theirs}).status_code == 200


def test_a_revoked_key_reaches_nothing_and_a_rotated_one_finds_no_voice_of_the_old(pool):
    old = named_key(pool, "shop")
    voice = register(pool, key=old)
    new = named_key(pool, "shop")
    rotated = speak(pool, key=new, voice={"id": voice})
    assert rotated.status_code == 404 and "rotated or revoked key's voices are gone" in rotated.json()["detail"]
    with httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}) as admin:
        assert admin.delete("/pool/apps/shop").status_code == 200
    pool.loop.run(pool.state.registry.refresh())
    revoked = speak(pool, key=old, voice={"id": voice})
    assert revoked.status_code == 401 and "missing or invalid app key" in revoked.text


@pytest.mark.parametrize("pool", [{"hosted": True}], indirect=True)
def test_a_registered_voice_is_never_sent_to_a_hosted_api(pool):
    voice = register(pool)
    refused = speak(pool, model="far-voice", voice={"id": voice})
    assert refused.status_code == 400 and refused.json()["reason"] == "voice_local_only"


@pytest.mark.parametrize("pool", [{"hosted": True, "both": True}], indirect=True)
def test_a_registered_voice_with_a_field_the_local_build_cannot_take_is_told_so(pool):
    """The model is served by a hosted API too, which a registered voice never reaches: the app is
    told what its request carries, not that the model has no build here."""
    voice = register(pool)
    refused = speak(pool, voice={"id": voice}, instructions="whisper it")
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
    assert "instructions" in refused.json()["detail"] and "build on the pool's own machines" in refused.json()["detail"]
    dropped = speak(pool, voice={"id": voice}, instructions="whisper it", headers={"X-GPM-Unsupported": "drop"})
    assert dropped.status_code == 200 and "instructions" in dropped.headers["x-gpm-dropped"]


def test_speech_in_a_registered_voice_is_never_kept_in_the_answer_cache(pool, tmp_path):
    pool.state.config.pool.answer_cache.enabled = True
    pool.state.config.pool.answer_cache.directory = str(tmp_path / "kept")
    session = {"X-GPM-Session": "talk-a"}
    voice = register(pool)
    first = speak(pool, voice={"id": voice}, headers=session)
    assert first.status_code == 200 and "x-gpm-cache" not in first.headers
    again = speak(pool, voice={"id": voice}, headers=session)
    assert "x-gpm-cache" not in again.headers and len(pool.machine.speaking.model.calls) == 3
    built_in = speak(pool, voice="default", headers=session)
    assert built_in.headers.get("x-gpm-cache") == "miss", "a built-in voice is the same speech every time (D245)"


# --- predict is refused for a speech build, whatever the route (D268) ---


def test_predict_is_refused_for_a_speech_build_at_the_router_and_at_the_engine(pool, monkeypatch):
    sample = __import__("base64").b64encode(wav()).decode()
    asked = httpx.post(f"{pool.url}/v1/predict", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=30,
                       json={"model": "voice", "inputs": {"text": "Hello", "voice_sample": sample}})
    assert asked.status_code == 400, "the catalog says it serves speech alone"
    direct = httpx.post(f"{pool.machine.url}/v1/predict", timeout=30,
                        json={"model": "speaker", "inputs": {"text": "Hello", "voice_sample": sample}})
    assert direct.status_code == 400 and "refused for it" in direct.json()["error"]["message"]
    assert all(call["sample"] is None for call in pool.machine.speaking.model.calls)


# --- the catalog: a speech build serves speech alone (D268) ---


@pytest.mark.parametrize("serves", [["predict"], ["speech", "predict"], ["speech", "chat"], ["image"]])
def test_a_speech_build_never_says_it_serves_predict_or_anything_but_speech(serves):
    from gpm_server.config import Variant

    assert Variant(**SPEAKER).kinds() == frozenset({"speech"})
    assert Variant(**{**SPEAKER, "serves": ["speech"]}).kinds() == frozenset({"speech"})
    with pytest.raises(ValueError, match="serves `\\[speech\\]` alone"):
        Variant(**{**SPEAKER, "serves": serves})


@pytest.mark.parametrize("change", [{"dtype": "float16"}, {"dtype": "bfloat16"}, {"variant": "fp16"}])
def test_a_speech_build_loads_in_float32_alone(change):
    from gpm_server.config import Variant

    with pytest.raises(ValueError, match="loads in float32 and takes no `variant`"):
        Variant(**{**SPEAKER, **change})


def test_the_engine_takes_speech_by_translation_to_its_own_path_and_says_its_kind():
    from gpm_server import translate
    from gpm_server.engines.trained import PytorchEngine

    engine = PytorchEngine()
    assert engine.translates("/v1/audio/speech") and "/v1/audio/speech" not in engine.inference_paths()
    assert engine.kind_of("/v1/audio/speech") == "speech" and engine.speaks_registered_voices
    made = engine.translation("/v1/audio/speech", "speaker", lenient=False, default_max_tokens=1, stream=False)
    assert isinstance(made, translate.SpeechTranslation) and made.target_path == "/v1/speech"
    assert made.request(b'{"model": "speaker", "input": "Hi"}') == \
        b'{"model":"speaker","inputs":{"text":"Hi","format":"mp3"}}' and made.media_type == "audio/mpeg"
    with pytest.raises(ValueError, match="another format"):
        made.response(b'{"outputs": {"audio": "AAAA", "format": "wav"}}')
    with pytest.raises(ValueError, match="only once the pool has opened it"):
        made.request(b'{"model": "speaker", "input": "Hi", "voice": {"id": "voice_' + b"0" * 32 + b'"}}')


# --- how a text is read aloud, asked with `"read_as": true` (D280) ---


def read_as(pool, key=APP_KEY, headers=None, **fields):
    return speak(pool, key=key, headers=headers, read_as=True, **fields)


def test_read_as_answers_the_latin_the_model_would_read_without_speaking(pool):
    spoken, marked = len(pool.machine.speaking.model.calls), pool.machine.speaking.watermark.marked
    answered = read_as(pool, input="שלום   עולם")
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == "application/json"
    assert answered.headers["x-gpm-host"] == "mac" and "x-gpm-cost-usd" not in answered.headers
    pointed = "ש" + VOWEL + "ל" + VOWEL + "ו" + VOWEL + "ם" + VOWEL + " ע" + VOWEL + "ו" + VOWEL + "ל" + VOWEL + "ם" + VOWEL
    assert answered.json() == {"object": "speech.read_as", "model": "voice", "input": "שלום   עולם",
                               "read_as": "Shalavama avalama", "hebrew": True}
    assert pytorch_server.hebrew_in_latin(pointed, True) == "Shalavamá avalamá", \
        "the reading has its stress; the answer, as the model is handed it, has no mark (D291)"
    assert pool.machine.speaking.hebrew.calls[-1] == "שלום עולם"
    assert len(pool.machine.speaking.model.calls) == spoken, "the speech model is never run"
    assert pool.machine.speaking.watermark.marked == marked, "no audio, nothing marked"
    # The very text speech hands its model.
    assert speak(pool, input="שלום   עולם").status_code == 200
    assert pool.machine.speaking.model.calls[-1]["text"] == answered.json()["read_as"]


def test_read_as_of_text_without_hebrew_and_of_an_apps_own_pointing(pool):
    english = read_as(pool, input="  Hello\n there ")
    assert english.json()["read_as"] == "Hello there" and english.json()["hebrew"] is False
    steps = len(pool.machine.speaking.hebrew.calls)
    pointed = read_as(pool, input="שָׁלוֹם")
    assert pointed.json()["read_as"] == "Shalom" and pointed.json()["hebrew"] is True
    assert len(pool.machine.speaking.hebrew.calls) == steps, "the app's own marks: the step's model is not run"
    # One word the app pointed, the rest the step's (D279): as speech reads it.
    mixed = read_as(pool, input="עולם לָךְ")
    assert mixed.json()["read_as"] == "Avalama lakh" and pool.machine.speaking.hebrew.calls[-1] == "עולם לך"


def test_read_as_answers_the_reading_with_no_stress_mark_and_the_apps_latin_as_sent(pool):
    """D291: the answer is the text the model is handed — its Hebrew read with no stress mark, an
    app's ole included — and Latin the app wrote keeps its accents; speech hands the model the same."""
    text = "Café \u05e2\u05b6\u05ab\u05e8\u05b6\u05d1, \u05e2\u05d5\u05dc\u05dd"  # Café עֶ֫רֶב, עולם
    answered = read_as(pool, input=text)
    assert answered.status_code == 200, answered.text
    assert answered.json()["read_as"] == "Café erev, avalama" and answered.json()["hebrew"] is True
    assert speak(pool, input=text).status_code == 200
    assert pool.machine.speaking.model.calls[-1]["text"] == answered.json()["read_as"]


@pytest.mark.parametrize("pool", [{"entry": {"parts": ["watermark"]}}], indirect=True)
def test_read_as_on_a_build_without_its_hebrew_step_is_the_text_as_written(pool):
    answered = read_as(pool, input="שלום")
    assert answered.status_code == 200, answered.text
    assert answered.json()["read_as"] == "שלום" and answered.json()["hebrew"] is False


@pytest.mark.parametrize(("fields", "status", "said"), [
    ({"read_as": "yes"}, 400, "`read_as` is true or false"),
    ({"read_as": None}, 400, "`read_as` is true or false"),
    ({"read_as": True, "stream_format": "sse"}, 400, "stream_format"),
    ({"read_as": True, "voice": "alloy"}, 400, "voice 'alloy'"),
    ({"read_as": True, "instructions": "whisper it"}, 400, "instructions"),
    ({"read_as": True, "input": "x" * 501}, 400, "at most 500 characters"),
    ({"read_as": True, "voice": "calm"}, 400, "own voices are default"),
])
def test_read_as_is_held_to_the_rules_speech_is(pool, fields, status, said):
    refused = speak(pool, **fields)
    assert refused.status_code == status, refused.text
    assert said in refused.text


def test_read_as_false_is_speech(pool):
    answered = speak(pool, read_as=False, response_format="wav")
    assert answered.status_code == 200 and answered.headers["content-type"] == "audio/wav"


def test_read_as_with_a_registered_voice_is_opened_as_speech_is_and_sends_no_sample(pool):
    voice = register(pool)
    answered = read_as(pool, voice={"id": voice})
    assert answered.status_code == 200 and answered.json()["read_as"] == "Hello there"
    other = named_key(pool, "other-app")
    assert read_as(pool, key=other, voice={"id": voice}).status_code == 404


def test_read_as_is_never_kept_in_the_answer_cache_nor_given_for_speech(pool, tmp_path):
    pool.state.config.pool.answer_cache.enabled = True
    pool.state.config.pool.answer_cache.directory = str(tmp_path / "kept")
    session = {"X-GPM-Session": "talk-b"}
    first = read_as(pool, headers=session)
    again = read_as(pool, headers=session)
    assert first.status_code == again.status_code == 200
    assert "x-gpm-cache" not in first.headers and "x-gpm-cache" not in again.headers
    spoken = speak(pool, headers=session)
    assert spoken.headers.get("x-gpm-cache") == "miss" and spoken.headers["content-type"] == "audio/mpeg"


@pytest.mark.parametrize("pool", [{"hosted": True}], indirect=True)
def test_read_as_for_a_model_only_a_hosted_api_speaks_is_answered_by_the_pool_unchanged(pool):
    answered = read_as(pool, model="far-voice", input="שלום  עולם")
    assert answered.status_code == 200, answered.text
    assert answered.json() == {"object": "speech.read_as", "model": "far-voice", "input": "שלום  עולם",
                               "read_as": "שלום  עולם", "hebrew": False}
    assert "x-gpm-host" not in answered.headers and "x-gpm-cost-usd" not in answered.headers
    refused = read_as(pool, model="far-voice", stream_format="sse")
    assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
    voice = register(pool)
    assert read_as(pool, model="far-voice", voice={"id": voice}).json()["reason"] == "voice_local_only"


@pytest.mark.parametrize("pool", [{"hosted": True, "both": True}], indirect=True)
def test_read_as_for_a_model_served_here_and_by_a_hosted_api_asks_the_build_here(pool):
    for _ in range(3):
        answered = read_as(pool, input="שלום")
        assert answered.status_code == 200 and answered.headers["x-gpm-host"] == "mac"
        assert answered.json()["hebrew"] is True
    refused = read_as(pool, instructions="whisper it")
    assert refused.status_code == 400 and "build on the pool's own machines" in refused.json()["detail"]


@pytest.mark.parametrize("pool", [{"workers": 2}], indirect=True)
def test_read_as_does_not_wait_for_the_builds_speech_running(pool):
    """A speech generation holds the build's worker for the whole of its speech: a request asking
    how a text is read runs the Hebrew step beside it (D280)."""
    speaking, release = threading.Event(), threading.Event()
    pool.machine.speaking.model.delay = lambda: (speaking.set(), release.wait(20))
    long = threading.Thread(target=speak, args=(pool,), daemon=True)
    long.start()
    try:
        assert speaking.wait(10), "the speech is under way"
        started = time.monotonic()
        answered = read_as(pool, input="שלום")
        assert answered.status_code == 200 and answered.json()["hebrew"] is True
        assert time.monotonic() - started < 5 and long.is_alive()
    finally:
        release.set()
        long.join(20)


# --- the engine's server: how a text is read, from the Hebrew step alone (D280) ---


def read_as_directly(machine, inputs, **body):
    return httpx.post(f"{machine.url}/v1/speech", timeout=30,
                      json={"model": "speaker", "inputs": {**inputs, "read_as": body.pop("read_as", True)}, **body})


@pytest.mark.parametrize("pool", [{"entry": {"pinned": False}}], indirect=True)
def test_the_build_is_loaded_only_for_text_its_hebrew_steps_model_must_read(pool):
    machine = pool.machine
    assert not machine.server.builds["speaker"].loaded
    count = len(machine.loaded)
    english = read_as_directly(machine, {"text": "Hello"})
    assert english.status_code == 200 and english.json()["outputs"] == {"read_as": "Hello", "hebrew": False}
    pointed = read_as_directly(machine, {"text": "שָׁלוֹם"})
    assert pointed.json()["outputs"] == {"read_as": "Shalom", "hebrew": True}
    assert len(machine.loaded) == count and not machine.server.builds["speaker"].loaded
    hebrew = read_as_directly(machine, {"text": "שלום"})
    assert hebrew.status_code == 200 and hebrew.json()["outputs"]["hebrew"] is True
    assert len(machine.loaded) == count + 1 and machine.server.builds["speaker"].loaded


def test_the_engines_server_refuses_read_as_off_the_speech_path_or_not_a_boolean(pool):
    machine = pool.machine
    spoken = len(machine.speaking.model.calls)
    off_path = httpx.post(f"{machine.url}/v1/predict", timeout=30,
                          json={"model": "speaker", "inputs": {"text": "Hi", "read_as": True}})
    assert off_path.status_code == 400
    # A server before it (gpm-agent 0.44.0) reads the inputs without taking `read_as` out: refused,
    # never spoken.
    with pytest.raises(pytorch_server.BadInput, match="does not take: read_as"):
        machine.server.predict("speaker", {"text": "Hi", "read_as": True}, lambda: False, speech=True)
    assert len(machine.speaking.model.calls) == spoken
    for bad in ("yes", 1, None):
        refused = read_as_directly(machine, {"text": "Hi"}, read_as=bad)
        assert refused.status_code == 400, bad
    with_ask = read_as_directly(machine, {"text": "Hi"}, ask="answer")
    assert with_ask.status_code == 400
    unknown = read_as_directly(machine, {"text": "Hi", "volume": 3})
    assert unknown.status_code == 400 and "does not take" in unknown.json()["error"]["message"]


def test_the_engines_server_answers_read_as_while_the_builds_worker_is_held(pool):
    machine = pool.machine
    build = machine.server.builds["speaker"]
    assert build.worker.acquire(timeout=5), "held, as a speech generation holds it"
    try:
        started = time.monotonic()
        answered = read_as_directly(machine, {"text": "שלום", "voice": "default", "format": "wav"})
        assert answered.status_code == 200 and answered.json()["outputs"]["hebrew"] is True
        assert time.monotonic() - started < 5
    finally:
        build.worker.release()


def test_a_pass_of_the_hebrew_step_counts_as_a_request_and_yields_to_a_clip_running_alone(pool):
    machine = pool.machine
    server = machine.server
    before = server._starts
    assert read_as_directly(machine, {"text": "שלום"}).status_code == 200
    assert server._starts == before + 1 and server._active == 0, "begun and ended as a request (D220)"
    assert read_as_directly(machine, {"text": "Hello"}).status_code == 200
    assert server._starts == before + 1, "no model run, nothing counted"

    class Clip:
        tag = "video"

    with server._state:
        server._alone = Clip()
    try:
        refused = read_as_directly(machine, {"text": "שלום"})
        assert refused.status_code == 503 and refused.json()["error"]["type"] == "does_not_fit"
        assert read_as_directly(machine, {"text": "שָׁלוֹם"}).json()["outputs"]["read_as"] == "Shalom", \
            "an app's own pointing needs no model, and runs beside it"
    finally:
        with server._state:
            server._alone = None


def test_a_speech_translation_asked_read_as_carries_no_sample_and_answers_json():
    from gpm_server import translate

    made = translate.SpeechTranslation(lenient=False)
    made.speaks_in(wav(), "Good evening")
    sent = json.loads(made.request(json.dumps({"model": "voice", "input": "Hi", "read_as": True,
                                               "voice": {"id": "voice_" + "0" * 32}}).encode()))
    assert sent == {"model": "voice", "inputs": {"text": "Hi", "format": "mp3", "read_as": True}}
    assert made.media_type == "application/json"
    assert json.loads(made.response(b'{"model": "speaker", "outputs": {"read_as": "Hi", "hebrew": false}}')) == \
        {"object": "speech.read_as", "model": "voice", "input": "Hi", "read_as": "Hi", "hebrew": False}
    with pytest.raises(ValueError, match="says nothing"):
        made.response(b'{"outputs": {"audio": "AAAA", "format": "mp3"}}')


def test_the_sdk_asks_read_as_and_never_keeps_it_on_the_apps_machine(pool, tmp_path):
    import asyncio

    from gpm_client import AsyncPoolClient, PoolClient, ReadAs

    with PoolClient(base_url=pool.url, api_key=APP_KEY, cache_dir=tmp_path / "local") as client:
        first = client.read_as("voice", "שָׁלוֹם", voice="default")
        again = client.read_as("voice", "שָׁלוֹם", voice="default")
    assert isinstance(first, ReadAs) and first.text == "Shalom" and first.hebrew is True
    assert first.input == "שָׁלוֹם" and first.host == "mac"
    assert not again.cached_locally and not again.cached, "never kept on the app's machine"

    async def asked() -> ReadAs:
        async with AsyncPoolClient(base_url=pool.url, api_key=APP_KEY) as client:
            return await client.read_as("voice", "Hello")

    answered = asyncio.run(asked())
    assert answered.text == "Hello" and answered.hebrew is False
