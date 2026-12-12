"""A finished clip given sound (S29 (b), stage 5): a video job naming its source, `source_video`
(D-SOURCE-VIDEO), run by a container build of `task: video-to-audio` (D-CONTAINER-CLIP).

The source is a clip the pool made — the fake predict server standing in for a `pytorch` text-to-video
build — and the operator's image is the same fake answering a clip given sound: what it was sent
with a fake sound after it. No model, no image, no GPU, no network, no cloud account.
"""

from __future__ import annotations

import base64
import time
import types

import httpx
import pytest
from fakes.fake_predict_server import FAKE_CLIP, FAKE_SOUND
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server import sealing, video_jobs
from gpm_server.catalog import takes
from gpm_server.config import PoolConfig
from gpm_server.engines import SOURCE_VIDEO, VIDEO
from gpm_server.router import videos

OTHER_KEY = "test-other-app-key"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CLIPPER = {"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
           "weights": {"hub": "owner/clip-model", "revision": COMMIT}}
#: A placeholder image: GPM names no model's image (S29 question 18).
FOLEY_IMAGE = "registry.example/owner/video-to-audio@sha256:" + "f" * 64
FOLEY = {"tag": FOLEY_IMAGE, "engine": "container", "task": "video-to-audio", "serves": ["video"], "port": 8080,
         "needs": {"memory_gb": 24, "card": True}}
#: The first bytes of a WebM (an EBML header naming its document type) and of a MOV.
WEBM = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\xf2\x81\x04\x42\xf3\x81\x08\x42\x82\x84webm" + b"x" * 64
MOV = b"\x00\x00\x00\x14ftypqt  " + b"y" * 64


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)


class Agents:
    """Both machines' agents, as the supervisor reads them: the Mac's PyTorch server holding the clip
    build, and the card's container holding the operator's image — told apart by their port."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)
        self.foley_ready = True

    def answer(self, request):
        container = request.url.port == 8098
        engine = "container" if container else "pytorch"
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Linux", "arch": "x86_64",
                                             "capabilities": [], "engine": {"name": engine, "answers": True}})
        tag = FOLEY_IMAGE if container else "clipper"
        loaded = self.foley_ready or not container
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": tag, "on_disk": loaded, "loaded": loaded}]})


def foley_pool(monkeypatch, build=FOLEY, **videos_settings):
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"),
         EngineSpec(id="gpu", resident={FOLEY_IMAGE}, engine="container")],
        model_set=["clips", "sounds"],
        catalog={"clips": {"variants": [CLIPPER]}, "sounds": {"variants": [build]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, **videos_settings}},
        host_overrides={
            "mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
            "gpu": {"models": ["sounds"], "agent": {"url": "http://127.0.0.1:8098", "bearer_env": "CLIP_AGENT_KEY"}}},
        extra_config={"auth": {"app_keys": [APP_KEY, OTHER_KEY]}, "containers": {"enabled": True}},
    )


def ready(pool, agents, hosts=("mac", "gpu")):
    pool.supervisor._agent_transport = agents.transport
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        pool.reprobe()
        states = {h.host_id: h.state.value for h in pool.state.hosts}
        if all(states.get(h) == "ready" for h in hosts):
            return
        time.sleep(0.05)
    raise AssertionError(f"never ready: {states}")


def post(pool, key=APP_KEY, **body):
    with pool.client(key=key) as client:
        return client.post("/v1/videos", json=body)


def wait_for(pool, job_id, key=APP_KEY, timeout=15.0):
    deadline = time.monotonic() + timeout
    with pool.client(key=key) as client:
        while True:
            said = client.get(f"/v1/videos/{job_id}").json()
            if said.get("status") in ("completed", "failed") or time.monotonic() > deadline:
                return said
            time.sleep(0.05)


def made_clip(pool, key=APP_KEY, seconds="1"):
    """A clip the pool made from words, for the key: the source a job gives sound to."""
    job = post(pool, key=key, model="clips", prompt="waves on a beach", seconds=seconds, size="480x832").json()
    assert wait_for(pool, job["id"], key=key)["status"] == "completed"
    return job["id"]


def gpu(pool):
    return pool.engines["gpu"].fake


# --- the whole path ---


def test_a_finished_clip_is_given_sound_by_a_container_build(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        started = post(pool, model="sounds", source_video=source, prompt="surf and gulls", seed=5)
        assert started.status_code == 202, started.text
        job = started.json()
        assert (job["model"], job["seconds"], job["size"], job["status"]) == ("sounds", "1", "480x832", "queued"), \
            "its length and size are its source's"
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed", done
        with pool.client() as client:
            clip = client.get(f"/v1/videos/{job['id']}/content")
        assert clip.status_code == 200 and clip.content == FAKE_CLIP + FAKE_SOUND
        assert clip.headers["content-type"] == "video/mp4" and clip.headers["x-gpm-host"] == "gpu"
        path, sent = gpu(pool).received[-1]
        assert path == "/v1/predict" and sent["model"] == FOLEY_IMAGE
        assert sent["inputs"] == {"video": base64.b64encode(FAKE_CLIP).decode(), "format": "mp4",
                                  "prompt": "surf and gulls", "seed": 5}
        assert "progress" not in sent and "deadline_s" not in sent, "the predict contract's body: model and inputs"
        row = dict(pool.database.query("SELECT request FROM video_jobs WHERE id = ?", (job["id"],))[0])
        assert row["request"] is None, "the source clip is let go when the job ends"
        log = [r for r in pool.request_log() if r["kind"] == "video" and r["host_id"] == "gpu"]
        assert log and log[0]["outcome"] == "ok" and log[0]["model_served"] == FOLEY_IMAGE
        assert all(h.busy == 0 for h in pool.state.hosts), "its worker is given back"
        # The source is untouched: still the key's own clip.
        with pool.client() as client:
            assert client.get(f"/v1/videos/{source}/content").content == FAKE_CLIP


def test_the_source_clip_is_kept_in_the_jobs_row_only_while_it_may_run(monkeypatch):
    agents = Agents()
    with foley_pool(monkeypatch) as pool:
        ready(pool, agents)
        source = made_clip(pool)
        agents.foley_ready = False
        pool.reprobe()
        job = post(pool, model="sounds", source_video=source).json()
        row = dict(pool.database.query("SELECT request, status FROM video_jobs WHERE id = ?", (job["id"],))[0])
        assert row["status"] == "queued" and base64.b64encode(FAKE_CLIP).decode() in row["request"], \
            "opened with the key presented and kept, as a job's picture is (D257)"
        assert '"prompt"' not in row["request"], "a prompt left out is the model's own"
        agents.foley_ready = True
        ready(pool, agents)
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert pool.database.query("SELECT request FROM video_jobs WHERE id = ?", (job["id"],))[0]["request"] is None
        assert gpu(pool).received[-1][1]["inputs"] == {"video": base64.b64encode(FAKE_CLIP).decode(), "format": "mp4"}


def test_removing_a_job_giving_sound_lets_its_source_clip_go(monkeypatch):
    agents = Agents()
    with foley_pool(monkeypatch) as pool:
        ready(pool, agents)
        source = made_clip(pool)
        agents.foley_ready = False
        pool.reprobe()
        job = post(pool, model="sounds", source_video=source).json()
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        assert not pool.database.query("SELECT 1 FROM video_jobs WHERE id = ?", (job["id"],))


# --- refusals, by name ---


def test_a_source_of_another_key_or_none_is_not_found(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        theirs = post(pool, key=OTHER_KEY, model="sounds", source_video=source)
        assert theirs.status_code == 404 and theirs.json()["reason"] == "source_video_not_found"
        none = post(pool, model="sounds", source_video="video_" + "0" * 32)
        assert none.status_code == 404 and none.json()["reason"] == "source_video_not_found"
        wrong = post(pool, model="sounds", source_video="../../etc/passwd")
        assert wrong.status_code == 400 and wrong.json()["reason"] == "invalid_field"
        assert "source_video" in wrong.json()["detail"]


def test_a_source_not_finished_or_failed_is_not_ready(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        pool.engines["mac"].fake.video_gate.clear()
        running = post(pool, model="clips", prompt="p", seconds="1").json()
        refused = post(pool, model="sounds", source_video=running["id"])
        assert refused.status_code == 409 and refused.json()["reason"] == "source_video_not_ready"
        pool.engines["mac"].fake.video_gate.set()
        wait_for(pool, running["id"])
        pool.engines["mac"].fake.video_mode = "error"
        failed = post(pool, model="clips", prompt="p", seconds="1").json()
        assert wait_for(pool, failed["id"])["status"] == "failed"
        refused = post(pool, model="sounds", source_video=failed["id"])
        assert refused.status_code == 409 and "failed" in refused.json()["detail"]


def test_a_source_past_its_time_or_no_longer_kept_is_gone(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        pool.database.execute("UPDATE video_jobs SET expires_at = ? WHERE id = ?", (time.time() - 1, source))
        expired = post(pool, model="sounds", source_video=source)
        assert expired.status_code == 410 and expired.json()["reason"] == "source_video_expired"
        kept = made_clip(pool)
        (pool.database.path.parent / "video-clips" / "v1" / f"{kept}.sealed").unlink()
        gone = post(pool, model="sounds", source_video=kept)
        assert gone.status_code == 410 and gone.json()["reason"] == "source_video_gone"
        assert not pool.database.query("SELECT 1 FROM video_jobs WHERE model = 'sounds'"), "nothing written"


def test_a_source_too_long_or_too_large_is_refused(monkeypatch):
    with foley_pool(monkeypatch, foley={"max_seconds": 1}) as pool:
        ready(pool, Agents())
        long = made_clip(pool, seconds="2")
        refused = post(pool, model="sounds", source_video=long)
        assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"
        assert "videos.foley.max_seconds" in refused.json()["detail"]
    with foley_pool(monkeypatch, foley={"max_mb": 0.0005}) as pool:
        ready(pool, Agents())
        refused = post(pool, model="sounds", source_video=made_clip(pool))
        assert refused.status_code == 400 and "videos.foley.max_mb" in refused.json()["detail"]


def test_a_source_goes_only_to_a_model_that_gives_sound_and_such_a_model_needs_one(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        drawn = post(pool, model="clips", source_video=source)
        assert drawn.status_code == 400 and drawn.json()["reason"] == "input_not_accepted"
        unnamed = post(pool, model="sounds", prompt="surf")
        assert unnamed.status_code == 400 and unnamed.json()["reason"] == "invalid_field"
        assert "source_video" in unnamed.json()["detail"]
        by_tag = post(pool, model=FOLEY_IMAGE, source_video=source)
        assert by_tag.status_code == 202, "named by its build's tag, as any model"


@pytest.mark.parametrize("field", [
    {"seconds": 1}, {"size": "480x832"}, {"input_audio": "data:audio/wav;base64,AAAA"}, {"consent": True},
    {"input_reference": "data:image/png;base64,AAAA"}, {"negative_prompt": "music"}, {"guidance": 4},
])
def test_what_a_job_giving_sound_draws_from_is_its_source_alone(monkeypatch, field):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        refused = post(pool, model="sounds", source_video="video_" + "1" * 32, **field)
        assert refused.status_code == 400, refused.text
        assert refused.json()["reason"] in ("invalid_field", "media_not_inline")
        if refused.json()["reason"] == "invalid_field":
            assert f"`{next(iter(field))}`" in refused.json()["detail"]


# --- what comes back ---


@pytest.mark.parametrize(("mode", "clip", "code"), [
    ("ok", WEBM, "bad_output"),             # another container than its source's
    ("ok", b"not a clip at all" * 4, "bad_output"),
    ("ok", FAKE_CLIP * 20, "clip_too_large"),
    ("none", None, "bad_output"),
    ("refuse", None, "engine_refused"),
])
def test_a_wrong_clip_back_fails_the_job_by_name(monkeypatch, mode, clip, code):
    with foley_pool(monkeypatch, foley={"max_mb": 0.005}) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        gpu(pool).foley_mode, gpu(pool).foley_clip = mode, clip
        job = post(pool, model="sounds", source_video=source).json()
        done = wait_for(pool, job["id"])
        assert done["status"] == "failed" and done["error"]["code"] == code, done
        if code == "clip_too_large":
            assert "videos.foley.max_mb" in done["error"]["message"]


def test_a_mov_back_for_an_mp4_is_served_as_quicktime(monkeypatch):
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        source = made_clip(pool)
        gpu(pool).foley_clip = MOV
        job = post(pool, model="sounds", source_video=source).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        with pool.client() as client:
            clip = client.get(f"/v1/videos/{job['id']}/content")
        assert clip.content == MOV and clip.headers["content-type"] == "video/quicktime"


def test_a_webm_source_comes_back_a_webm():
    assert videos.given_sound_type(WEBM, "webm") == "video/webm"
    assert videos.given_sound_type(FAKE_CLIP, "mp4") == "video/mp4"
    with pytest.raises(videos._Failed):
        videos.given_sound_type(FAKE_CLIP, "webm")
    with pytest.raises(videos._Failed):
        videos.given_sound_type(b"\x1a\x45\xdf\xa3" + b"matroska" + b"z" * 64, "webm")


# --- the SDK ---


def test_both_clients_give_a_finished_clip_sound(monkeypatch):
    import asyncio

    from gpm_client import AsyncPoolClient, PoolClient

    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        with PoolClient(base_url=pool.url + "/v1", api_key=APP_KEY) as sdk:
            source = sdk.wait_for_video(sdk.create_video("clips", "waves", seconds=1, size="480x832"), timeout_s=15)
            job = sdk.create_video("sounds", source_video=source, prompt="surf")
            assert sdk.wait_for_video(job, timeout_s=15).status == "completed"
            assert sdk.video_content(job).content == FAKE_CLIP + FAKE_SOUND
            with pytest.raises(TypeError):
                sdk.create_video("clips")

        async def run():
            async with AsyncPoolClient(base_url=pool.url + "/v1", api_key=APP_KEY) as sdk:
                job = await sdk.create_video("sounds", source_video=source.id)
                return (await sdk.wait_for_video(job, timeout_s=15)).status

        assert asyncio.run(run()) == "completed"
        assert gpu(pool).received[-1][1]["inputs"] == {"video": base64.b64encode(FAKE_CLIP).decode(), "format": "mp4"}


# --- the configuration ---


def config(catalog, **pool):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": list(catalog), "models_per_host": "declared", **pool}, "auth": {"app_keys": ["k"]},
        "containers": {"enabled": True}, "catalog": catalog,
        "hosts": [{"id": "gpu", "kind": "local", "engine": "container", "models": list(catalog),
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"},
                   "agent": {"url": "http://127.0.0.1:2", "bearer_env": "X"}}],
    })


def test_a_container_build_of_video_to_audio_serves_video_and_takes_a_source_clip():
    cfg = config({"sounds": {"variants": [FOLEY]}})
    build = cfg.catalog["sounds"].variants[0]
    assert build.kinds() == frozenset({"video"}) and build.accepts() == frozenset({SOURCE_VIDEO})
    assert cfg.video_to_audio("sounds") and cfg.video_to_audio(FOLEY_IMAGE)
    unsaid = config({"sounds": {"variants": [{k: v for k, v in FOLEY.items() if k != "serves"}]}})
    assert unsaid.catalog["sounds"].variants[0].kinds() == frozenset({"video"}), "its task says what it serves"
    assert cfg.trained_build_specs([FOLEY_IMAGE])[FOLEY_IMAGE] == {
        "engine": "container", "port": 8080, "needs": {"memory_gb": 24, "card": True}}, \
        "its agent runs it as any container build: its task is the pool's word, never sent"
    assert cfg.pool.videos.foley.max_seconds == 15 and cfg.pool.videos.foley.max_mb == 32


@pytest.mark.parametrize(("build", "said"), [
    ({**FOLEY, "serves": ["predict"]}, "serves `\\[video\\]` alone"),
    ({**FOLEY, "serves": ["video", "predict"]}, "serves `\\[video\\]` alone"),
    ({**FOLEY, "task": "text-to-video"}, "`serves: \\[video\\]` is a hosted API's build"),
    ({**{k: v for k, v in FOLEY.items() if k != "serves"}, "task": "text-to-video"}, "`video-to-audio` alone"),
    ({k: v for k, v in FOLEY.items() if k != "task"}, "`serves: \\[video\\]` is a hosted API's build"),
    ({**FOLEY, "engine": "onnx"}, "are a pytorch build's|`serves: \\[video\\]`"),
])
def test_what_a_video_to_audio_build_cannot_be_is_refused_in_words(build, said):
    with pytest.raises(ValueError, match=said):
        config({"sounds": {"variants": [build]}})


def test_a_model_that_gives_clips_sound_has_no_other_build():
    with pytest.raises(ValueError, match="no other build"):
        config({"sounds": {"variants": [FOLEY, {**FOLEY, "tag": FOLEY_IMAGE.replace("f" * 64, "e" * 64),
                                                "task": None, "serves": ["predict"]}]}})


def test_a_source_clip_is_taken_only_by_a_build_whose_entry_says_it():
    assert takes(frozenset({SOURCE_VIDEO}), frozenset({SOURCE_VIDEO})) is True
    assert takes(frozenset({SOURCE_VIDEO}), None) is False, "nothing said is no word"
    assert takes(frozenset({SOURCE_VIDEO}), frozenset({"image"})) is False
    assert takes(frozenset({SOURCE_VIDEO}), frozenset({SOURCE_VIDEO}), seen=frozenset(), engine_read=True) is True, \
        "its engine's word does not narrow it"
    assert takes(frozenset({SOURCE_VIDEO, "image"}), frozenset({SOURCE_VIDEO})) is False
    assert video_jobs.carried({"video": "AAAA", "format": "mp4"}) == frozenset({SOURCE_VIDEO})


def test_a_queued_job_giving_sound_asks_the_shared_lease_for_a_rented_container(tmp_path):
    """D315, as D326 matches it: a queued job carrying a source clip asks for a machine where every
    machine the lease could rent for its model takes one — its row's clip never read for it."""
    from gpm_server.db import Database
    from gpm_server.supervisor.service import Supervisor

    rented_build = {**FOLEY, "start": ["python", "-m", "serve", "--port", "8080"]}
    cfg = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["sounds"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "containers": {"enabled": True},
        "catalog": {"sounds": {"variants": [rented_build]}}, "hosts": [],
        "rented": {"provider": "fake", "engine": "container", "workers": 1, "models": ["sounds"],
                   "offer_policy": {"min_disk_gb": 40, "max_all_in_hourly": 1.00}, "bidding": {"premium": 0.02}},
    })
    assert cfg.every_rented_machine_does("sounds", VIDEO, None, frozenset({SOURCE_VIDEO}))
    assert not cfg.every_rented_machine_does("sounds", VIDEO, None, frozenset({"image"}))
    database = Database(tmp_path / "jobs.sqlite3")
    now = time.time()
    database.execute(
        "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
        "queued_at) VALUES (?, ?, ?, 'queued', 1, '640x480', 'not JSON: never read', ?, ?, ?)",
        ("video_" + "0" * 32, "owner", "sounds", b"\0" * 32, now, now))
    try:
        supervisor = types.SimpleNamespace(config=cfg, db=database,
                                           MACHINE_ASKED_WINDOW_S=Supervisor.MACHINE_ASKED_WINDOW_S)
        assert Supervisor._asked_unserved(supervisor, frozenset({"sounds"})) == {"sounds": (0, 1)}
    finally:
        database.close()


def test_a_key_at_its_limit_is_refused_before_its_source_is_opened(monkeypatch):
    """From review: the key's limits were counted only as the job was written, after the source clip
    had been read, opened and encoded."""
    opened = []
    real = videos._with_source_clip

    async def counted(*args, **kwargs):
        opened.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(videos, "_with_source_clip", counted)
    agents = Agents()
    with foley_pool(monkeypatch, max_jobs_per_key=1) as pool:
        ready(pool, agents)
        source = made_clip(pool)
        agents.foley_ready = False
        pool.reprobe()
        assert post(pool, model="sounds", source_video=source).status_code == 202
        assert opened == [1]
        full = post(pool, model="sounds", source_video=source)
        assert full.status_code == 429 and full.json()["limit"] == "jobs_per_key"
        assert opened == [1], "refused without opening the clip"


def test_a_job_whose_model_changed_kind_while_queued_fails_by_name(monkeypatch):
    """From review: a job queued for a model later given only video-to-audio builds would have been
    sent to one as a clip from words; each is sent only to a build of its own kind."""
    with foley_pool(monkeypatch) as pool:
        ready(pool, Agents())
        now = time.time()
        pool.database.execute(
            "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
            "queued_at) VALUES (?, ?, 'sounds', 'queued', 1, '480x832', ?, ?, ?, ?)",
            ("video_" + "2" * 32, video_jobs.owner_of(APP_KEY), '{"prompt": "p", "width": 480, "height": 832, '
             '"frames": 24, "fps": 24}', sealing.public_key(APP_KEY, "video_" + "2" * 32), now, now))
        done = wait_for(pool, "video_" + "2" * 32)
        assert done["status"] == "failed" and done["error"]["code"] == "input_not_accepted", done
        assert not [r for r in gpu(pool).received if "frames" in r[1].get("inputs", {})]
