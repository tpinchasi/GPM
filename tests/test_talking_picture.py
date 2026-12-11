"""A talking picture (S27 stage 1, D-TALK-AUDIO): a video job that carries a speech track.

The track is read from its header and never decoded in the router; the clip is the track's length,
under the track's own bound; a job carrying one needs the operator's switch and an attestation, is
counted against its app's day, and goes only to a build whose engine says it follows a speech track.
Through the job reader, the job table and a running pool against the fake predict server and an
agent answered in-process. No model, no download, no network, no cloud account.
"""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import time
import wave
import zlib

import httpx
import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_server import audio_header, sealing, video_jobs
from gpm_server.catalog import takes
from gpm_server.config import PoolSettings, SpeechDrivenConfig, VideoJobsConfig
from gpm_server.db import Database
from gpm_server.engines import INPUTS, SPEECH_TRACK
from gpm_server.router import videos
from gpm_server.video_jobs import ATTESTED, FAILED, QUEUED, JobsFull, VideoJobs, VideoRefused

COMMIT = "0123456789abcdef0123456789abcdef01234567"
KEY = "gpma_talking_test_key"
TALKER = {"tag": "talker", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "fps": 25,
          "weights": {"hub": "owner/talking-model", "revision": COMMIT}}
ON = {"enabled": True, "shared": True}


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)


# --- tracks and pictures, as an app sends them ---


def wav(seconds=3.0, rate=16_000, channels=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(b"\x10\x00" * int(seconds * rate) * channels)
    return out.getvalue()


def flac(seconds=2.5, rate=24_000, channels=1, bits=16):
    total = int(seconds * rate)
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | total
    info = (4096).to_bytes(2, "big") * 2 + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(info).to_bytes(3, "big") + info + b"\xff\xf8frames"


def mp3(seconds=2.0):
    """MPEG-1 layer III frames at 128 kbit/s and 44.1 kHz, mono: 417 bytes and 1152 samples each."""
    frame = bytes([0xFF, 0xFB, 0x90, 0xC0]) + bytes(413)
    return frame * int(seconds * 44_100 / 1152)


def png_header(width=64, height=64) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b""))


PNG = png_header()


def audio_url(data: bytes, kind="wav") -> str:
    return f"data:audio/{kind};base64," + base64.b64encode(data).decode()


def picture_url(data: bytes = PNG) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def settings(speech=None, **changes):
    return VideoJobsConfig(speech_driven=SpeechDrivenConfig(**(ON if speech is None else speech)), **changes)


def body(**fields) -> bytes:
    asked = {"model": "talk", "input_reference": picture_url(), "input_audio": audio_url(wav()), "consent": True,
             **fields}
    return json.dumps({k: v for k, v in asked.items() if v is not None}).encode()


def read(raw: bytes = None, fps=25, settings_=None, **fields):
    return video_jobs.read_request("application/json", raw if raw is not None else body(**fields),
                                   settings_ or settings(), fps_of=lambda model: fps)


def form(*parts):
    boundary = "b0undary"
    out = b""
    for name, value, filename in parts:
        disposition = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
        out += f"--{boundary}\r\nContent-Disposition: {disposition}\r\n".encode() + b"\r\n" + value + b"\r\n"
    return f"multipart/form-data; boundary={boundary}", out + f"--{boundary}--\r\n".encode()


# --- the request (stage 1) ---


@pytest.mark.parametrize("track,kind", [(wav(3.0), "wav"), (wav(2.2, 48_000, 2), "wav"), (flac(2.5), "flac"),
                                        (mp3(2.0), "mp3")])
@pytest.mark.parametrize("fps", [24, 25])
def test_a_tracks_header_sets_the_clips_length_and_its_frames_at_the_models_rate(track, kind, fps):
    """WAV, FLAC and MP3, read from their headers: the clip is the track's length, its frames the
    track's seconds at the model's rate, rounded up; the job's seconds the track's, rounded up. The
    track goes to the engine as it was sent, its bytes untouched."""
    seconds = audio_header.read(track).seconds
    asked = read(fps=fps, input_audio=audio_url(track, kind))
    assert asked.inputs["frames"] == math.ceil(seconds * fps - 1e-9) and asked.inputs["fps"] == fps
    assert asked.seconds == math.ceil(seconds - 1e-9) and asked.track_seconds == pytest.approx(seconds)
    assert base64.b64decode(asked.inputs["audio"]) == track
    assert asked.consent == ATTESTED and "prompt" not in asked.inputs, "the pipeline's own prompt"
    assert asked.carries == frozenset({"image", SPEECH_TRACK})


def test_a_speech_driven_clip_has_its_own_bound_and_max_frames_still_bounds_every_other():
    """A 20 s track at 25 frames a second is 500 frames — accepted while `videos.max_frames` stays
    241, which still refuses a plain clip of as many. The operator's bound has no ceiling of GPM's."""
    asked = read(input_audio=audio_url(wav(20.0)))
    assert asked.inputs["frames"] == 500 and asked.seconds == 20
    assert settings().max_frames == 241
    with pytest.raises(VideoRefused, match="at most 241"):
        read(json.dumps({"model": "talk", "prompt": "waves", "seconds": 10}).encode())
    long = settings({**ON, "max_seconds": 3600, "max_audio_mb": 12.0})
    assert read(settings_=long, input_audio=audio_url(wav(300.0, 8_000))).inputs["frames"] == 7500


def test_seconds_shorter_than_the_track_is_refused_and_longer_is_cut_to_the_track():
    assert read(seconds="10").seconds == 3, "cut to the track"
    with pytest.raises(VideoRefused, match="shorter than the speech track") as short:
        read(seconds=2)
    assert short.value.reason == "invalid_field"


def test_a_prompt_with_a_track_replaces_the_pipelines_own_and_a_blank_one_is_refused():
    assert read(prompt="a calm speaker").inputs["prompt"] == "a calm speaker"
    with pytest.raises(VideoRefused) as blank:
        read(prompt="  ")
    assert blank.value.reason == "invalid_field"
    with pytest.raises(VideoRefused) as none:
        read(json.dumps({"model": "talk"}).encode())
    assert none.value.reason == "invalid_field" and "prompt" in none.value.detail, "no track: a prompt, as ever"


@pytest.mark.parametrize("fields,status,reason,words", [
    ({"input_audio": audio_url(wav(0.5))}, 400, "invalid_field", "1 to 20 s"),
    ({"input_audio": audio_url(wav(21.0))}, 400, "invalid_field", "videos.speech_driven.max_seconds"),
    ({"input_audio": audio_url(b"OggS" + bytes(100))}, 400, "invalid_field", "not WAV, FLAC or MP3"),
    ({"input_audio": audio_url(wav(3.0, 96_000))}, 400, "invalid_field", "the track"),
    ({"input_audio": "https://example.com/line.wav"}, 400, "media_not_inline", "never a link"),
    ({"input_audio": 7}, 400, "invalid_field", "speech track"),
    ({"input_audio": "data:audio/wav;base64,@@@@"}, 400, "invalid_field", "not base64"),
    ({"input_reference": None}, 400, "invalid_field", "send the picture as `input_reference`"),
    ({"consent": None}, 400, "consent_required", "consent: true"),
    ({"consent": "true"}, 400, "consent_required", "consent: true"),
    ({"consent": False}, 400, "consent_required", "consent: true"),
    ({"input_audio": None}, 400, "invalid_field", "`consent` goes with `input_audio`"),
])
def test_what_a_speech_driven_job_may_not_be_is_refused_by_name(fields, status, reason, words):
    with pytest.raises(VideoRefused) as refused:
        read(**fields)
    assert (refused.value.status, refused.value.reason) == (status, reason)
    assert words in refused.value.detail


def test_a_track_larger_than_the_operator_allows_is_refused_before_it_is_decoded_from_base64():
    small = settings({**ON, "max_audio_mb": 0.05})
    with pytest.raises(VideoRefused, match=r"at most 0\.05 MB") as refused:
        read(settings_=small, input_audio=audio_url(wav(3.0)))
    assert refused.value.reason == "invalid_field"


def test_the_switch_is_held_before_the_attestation_and_the_track():
    """Off, a track is refused `403 speech_driven_off` whatever else is sent — and turning voices on
    does not turn it on. On but not for the shared keys, the same."""
    for speech in ({}, {"enabled": True}, {"shared": True}):
        with pytest.raises(VideoRefused) as off:
            read(settings_=settings(speech), consent=None, input_audio=audio_url(b"junk"))
        assert (off.value.status, off.value.reason) == (403, "speech_driven_off")
    asked = read(json.dumps({"model": "talk", "prompt": "waves"}).encode(), settings_=settings({}))
    assert "audio" not in asked.inputs, "a job without a track is untouched by the switch"


def test_a_form_and_json_carry_a_track_alike():
    content_type, raw = form(("model", b"talk", None), ("consent", b"true", None),
                             ("input_reference", PNG, "face.png"), ("input_audio", wav(3.0), "line.wav"))
    from_form = video_jobs.read_request(content_type, raw, settings(), fps_of=lambda model: 25)
    from_json = read()
    assert from_form.inputs == from_json.inputs and from_form.consent == from_json.consent == ATTESTED
    content_type, raw = form(("model", b"talk", None), ("consent", b"true", None),
                             ("input_reference", PNG, "face.png"), ("input_audio", audio_url(wav(3.0)).encode(), None))
    assert video_jobs.read_request(content_type, raw, settings(), fps_of=lambda model: 25).inputs == from_json.inputs
    content_type, raw = form(("model", b"talk", None), ("consent", b"yes", None),
                             ("input_reference", PNG, "face.png"), ("input_audio", wav(3.0), "line.wav"))
    with pytest.raises(VideoRefused) as unattested:
        video_jobs.read_request(content_type, raw, settings())
    assert unattested.value.reason == "consent_required"


def test_a_track_and_a_picture_must_fit_one_request_when_the_switch_is_on():
    """Nothing caps a track below what the operator set without saying so: a bound no request could
    carry is refused when the file is read."""
    def pool(**more):
        return PoolSettings.model_validate({"model_set": ["talk"], **more})

    pool(videos={"speech_driven": {**ON, "max_audio_mb": 12}})
    with pytest.raises(ValueError, match="max_request_mb"):
        pool(videos={"speech_driven": {**ON, "max_audio_mb": 20}})
    pool(max_request_mb=40, videos={"speech_driven": {**ON, "max_audio_mb": 20}})
    pool(videos={"speech_driven": {"max_audio_mb": 20}})  # off: not held
    assert SpeechDrivenConfig(max_seconds=86_400).max_seconds == 86_400, "no ceiling of GPM's own"
    assert SpeechDrivenConfig().max_seconds == 20 and SpeechDrivenConfig().enabled is False


# --- what takes a track (D143's rule) ---


def test_only_a_builds_engine_says_it_takes_a_speech_track():
    track = frozenset({SPEECH_TRACK, "image"})
    assert SPEECH_TRACK in INPUTS
    assert takes(track, None) is None and takes(track, frozenset({"image"})) is None, "nothing the catalog says"
    assert takes(track, frozenset(), seen=None) is False, "the rest refused by the catalog: refused"
    assert takes(track, None, seen=None, engine_read=True) is False, "an engine that says nothing: not sent"
    assert takes(track, None, seen=frozenset({"image"}), engine_read=True) is False
    assert takes(track, None, seen=frozenset({"image", SPEECH_TRACK}), engine_read=True) is True
    assert takes(frozenset({SPEECH_TRACK}), None, seen=frozenset({SPEECH_TRACK}), engine_read=True) is True


# --- the job's row: the count, the track kept only while the job may run ---


@pytest.fixture
def jobs(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        yield VideoJobs(database)
    finally:
        database.close()


def create(jobs, app=None, settings_=None, now=None):
    job_id = video_jobs.new_id()
    jobs.create(job_id, video_jobs.owner_of(KEY), app, read(), sealing.public_key(KEY, job_id), settings_ or settings(),
                now=now)
    return job_id


def counted(jobs, app=""):
    rows = jobs.db.query("SELECT jobs FROM speech_clip_days WHERE app = ?", (app,))
    return sum(r["jobs"] for r in rows)


def request_of(jobs, job_id):
    row = jobs.db.query("SELECT request, consent FROM video_jobs WHERE id = ?", (job_id,))[0]
    return (json.loads(row["request"]) if row["request"] else None), row["consent"]


def test_each_app_is_capped_a_day_and_a_job_never_sent_gives_its_count_back(jobs):
    capped = settings({**ON, "max_per_day": 2})
    first, second = create(jobs, settings_=capped), create(jobs, settings_=capped)
    other = create(jobs, app="other", settings_=capped)
    assert counted(jobs) == 2 and counted(jobs, "other") == 1, "each app its own count"
    with pytest.raises(JobsFull) as full:
        create(jobs, settings_=capped)
    assert full.value.limit == "speech_driven_per_day" and "videos.speech_driven.max_per_day" in full.value.detail
    assert jobs.delete_for(video_jobs.owner_of(KEY), first)
    assert counted(jobs) == 1, "removed while queued: never sent, given back"
    create(jobs, settings_=capped)
    # One an engine was sent is counted for good, whatever became of it.
    assert jobs.claim("r")["id"] == second
    assert jobs.dispatched(second, "r", "mac", "talker")
    assert jobs.fail(second, "r", "engine_failed", "x", capped)
    assert counted(jobs) == 2
    # One that waited out its queue time, never sent, gives it back — once.
    expired = jobs.expire(settings(max_queued_s=1.0), now=time.time() + 5)
    assert expired == [] and counted(jobs) == 1 and counted(jobs, "other") == 0
    assert jobs.delete(other) and counted(jobs, "other") == 0
    assert jobs.speech_today() == [{"app": None, "jobs": 1}]


def test_days_past_those_kept_are_pruned_as_a_job_is_counted(jobs):
    long_ago = time.time() - 30 * 86_400
    create(jobs, now=long_ago)
    assert jobs.db.query("SELECT COUNT(*) AS n FROM speech_clip_days")[0]["n"] == 1
    create(jobs)
    days = [r["day"] for r in jobs.db.query("SELECT day FROM speech_clip_days")]
    assert days == [video_jobs._utc_day(time.time())]


def test_a_job_lost_with_its_host_keeps_its_track_and_its_end_lets_it_go(jobs):
    job = create(jobs)
    kept, consent = request_of(jobs, job)
    assert consent == ATTESTED and base64.b64decode(kept["audio"]) == wav(3.0)
    assert jobs.claim("r")["id"] == job and jobs.dispatched(job, "r", "mac", "talker")
    assert jobs.lost(job, "r", "the connection was cut", settings(), not_before=0) == QUEUED
    assert request_of(jobs, job)[0]["audio"] == kept["audio"], "queued again with its track"
    assert jobs.claim("r")["id"] == job and jobs.dispatched(job, "r", "mac", "talker")
    assert jobs.fail(job, "r", "engine_failed", "x", settings())
    assert request_of(jobs, job) == (None, ATTESTED), "the track let go; the attestation kept with the row"
    assert jobs.get_for(video_jobs.owner_of(KEY), job)["status"] == FAILED


# --- through the pool ---


class Agent:
    """The host's agent, as the supervisor reads it: the build, with what its engine says it takes."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [], "models": [
            {"tag": "talker", "on_disk": True, "loaded": True, "inputs": self.inputs, "unguided": True}]})


def talking_pool(monkeypatch, speech=None, rented=None, **videos_settings):
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"talker"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["talk", "llama"], catalog={"talk": {"variants": [TALKER]}},
        pool_settings={"models_per_host": "declared",
                       "videos": {"poll_s": 0.05, "speech_driven": ON if speech is None else speech, **videos_settings}},
        host_overrides={"mac": {"models": ["talk"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        **({"rented": rented} if rented else {}),
    )


def ready(pool, agent):
    pool.supervisor._agent_transport = agent.transport
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        pool.reprobe()
        if any(h.host_id == "mac" and h.state.value == "ready" for h in pool.state.hosts):
            return
        time.sleep(0.05)
    raise AssertionError("mac never ready")


def post(pool, **fields):
    asked = {"model": "talk", "input_reference": picture_url(), "input_audio": audio_url(wav(3.0)), "consent": True,
             **fields}
    with pool.client() as client:
        return client.post("/v1/videos", json={k: v for k, v in asked.items() if v is not None})


def finished(pool, job_id, timeout=15.0):
    deadline = time.monotonic() + timeout
    with pool.client() as client:
        while True:
            said = client.get(f"/v1/videos/{job_id}").json()
            if said.get("status") in ("completed", "failed") or time.monotonic() > deadline:
                return said
            time.sleep(0.05)


def jobs_written(pool) -> int:
    return pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"]


def test_a_job_with_a_track_goes_to_a_build_whose_engine_says_it_follows_one(monkeypatch):
    with talking_pool(monkeypatch) as pool:
        ready(pool, Agent(["image", "speech_track"]))
        job = post(pool, seconds=None)
        assert job.status_code == 202, job.text
        assert job.json()["seconds"] == "3"
        assert finished(pool, job.json()["id"])["status"] == "completed"
        _, sent = pool.engines["mac"].fake.received[-1]
        inputs = sent["inputs"]
        assert base64.b64decode(inputs["audio"]) == wav(3.0) and inputs["frames"] == 75 and inputs["fps"] == 25
        assert "prompt" not in inputs and inputs["image"] == base64.b64encode(PNG).decode()
        row = pool.database.query("SELECT request, consent, counted_day FROM video_jobs")[0]
        assert row["request"] is None and row["consent"] == ATTESTED and row["counted_day"]


def test_a_job_with_a_track_is_refused_where_no_ready_build_follows_one_and_nothing_is_written(monkeypatch):
    with talking_pool(monkeypatch) as pool:
        ready(pool, Agent(["image"]))
        refused = post(pool)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert "a speech track for its clip to follow" in refused.json()["detail"]
        assert jobs_written(pool) == 0


def test_the_switch_off_refuses_403_and_the_days_cap_429(monkeypatch):
    with talking_pool(monkeypatch, speech={}) as pool:
        ready(pool, Agent(["image", "speech_track"]))
        off = post(pool)
        assert (off.status_code, off.json()["error"], off.json()["reason"]) == (403, "forbidden", "speech_driven_off")
        assert jobs_written(pool) == 0
    with talking_pool(monkeypatch, speech={**ON, "max_per_day": 1}) as pool:
        ready(pool, Agent(["image", "speech_track"]))
        assert post(pool).status_code == 202
        capped = post(pool)
        assert capped.status_code == 429 and capped.json()["limit"] == "speech_driven_per_day", capped.text


RENTS_TALK = {"provider": "fake", "engine": "pytorch", "workers": 1, "models": ["talk"],
              "bidding": {"premium": 0.02}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}}


def test_a_machine_the_pool_could_rent_is_never_counted_for_a_track(monkeypatch):
    """Whether a build follows a speech track is read from its files by its engine, never from the
    catalog (D-TALK-AUDIO), and no machine to be rented has said it: a machine the pool could rent for
    the model does not count for a job carrying one — so a job no ready machine takes is refused now
    rather than renting a machine for it (from review). Nothing opens a lease here."""
    with talking_pool(monkeypatch, rented=RENTS_TALK) as pool:
        assert any(holder.host_id is None for holder in pool.state._holders_of("talk"))
        ready(pool, Agent(["image"]))
        refused = post(pool)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert jobs_written(pool) == 0


def test_a_queued_job_carrying_a_track_asks_for_no_rented_machine(tmp_path):
    """From review: the supervisor counted every queued job a rented build's entry would not refuse as
    asking the shared lease for a machine (D315) — a job carrying a track among them, since the
    catalog says nothing of tracks — so a machine would be rented for a job its engine then refuses.
    A job whose row records an attestation asks for none."""
    from types import SimpleNamespace

    from gpm_server.config import PoolConfig
    from gpm_server.supervisor.service import Supervisor

    config = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["talk"], "models_per_host": "declared",
                 "videos": {"speech_driven": ON}},
        "auth": {"app_keys": ["gpma_t"]}, "catalog": {"talk": {"variants": [TALKER]}}, "hosts": [],
        "rented": RENTS_TALK,
    })
    database = Database(tmp_path / "jobs.sqlite3")
    now = time.time()
    for n, consent in enumerate((ATTESTED, ATTESTED, None)):
        database.execute(
            "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
            "queued_at, consent) VALUES (?, ?, 'talk', 'queued', 1, '512x768', ?, ?, ?, ?, ?)",
            (f"video_{n:032d}", "owner", json.dumps({"prompt": "a kite"}), b"\0" * 32, now, now, consent))
    try:
        supervisor = SimpleNamespace(config=config, db=database,
                                     MACHINE_ASKED_WINDOW_S=Supervisor.MACHINE_ASKED_WINDOW_S)
        assert Supervisor._asked_unserved(supervisor, frozenset({"talk"})) == {"talk": (0, 1)}
    finally:
        database.close()
