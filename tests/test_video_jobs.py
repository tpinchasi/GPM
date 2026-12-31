"""Video as a job, through a running pool (S25 stage 1; D256 to D259): `POST /v1/videos` on
OpenAI's paths, the router's job runner, step events, requeue on a lost host, per-key limits, and the
clip sealed to the key that asked, in its own store.

The engine is the fake predict server standing in for the `pytorch` server's `text-to-video` task
(the real server's own stream through this runner is in test_text_to_video.py). No model, no
download, no network, no cloud account.
"""

from __future__ import annotations

import base64
import struct
import time
import zlib

import httpx
import pytest
from fakes.fake_predict_server import FAKE_CLIP
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server import video_jobs
from gpm_server.router import videos

OTHER_KEY = "test-other-app-key"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CLIPPER = {"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
           "weights": {"hub": "owner/clip-model", "revision": COMMIT}}


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    # A lost job is tried again within a test's patience.
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    # The runner's minute beyond the deadline it sends an engine; the fake has no deadline of its own.
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)


def png_header(width=64, height=64) -> bytes:
    """A PNG's signature and header chunk saying its size, and its end: all the router reads of a
    picture (D284) — no pixel, since the engine here is a fake."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b""))


def data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


class ClipAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the build — and, where
    a test says, what the build takes besides text, as an agent from gpm-agent 0.47.0 says (D282)."""

    def __init__(self, inputs=None):
        self.transport = httpx.MockTransport(self.answer)
        self.inputs = inputs

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        said = {} if self.inputs is None else {"inputs": self.inputs}
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "clipper", "on_disk": True, "loaded": True, **said}]})


def clip_pool(monkeypatch, clipper=CLIPPER, **videos_settings):
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["clips", "llama"], catalog={"clips": {"variants": [clipper]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, **videos_settings}},
        host_overrides={"mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_config={"auth": {"app_keys": [APP_KEY, OTHER_KEY]}},
    )


def ready(pool, host_id="mac", agent=None):
    pool.supervisor._agent_transport = (agent or ClipAgent()).transport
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


def fake(pool):
    return pool.engines["mac"].fake


def start(pool, key=APP_KEY, **fields):
    body = {"model": "clips", "prompt": "a red kite over the sea", "seconds": "1", "size": "480x832", **fields}
    with pool.client(key=key) as client:
        return client.post("/v1/videos", json=body)


def wait_for(pool, job_id, statuses=("completed", "failed"), key=APP_KEY, timeout=15.0):
    deadline = time.monotonic() + timeout
    with pool.client(key=key) as client:
        while True:
            said = client.get(f"/v1/videos/{job_id}").json()
            if said.get("status") in statuses or time.monotonic() > deadline:
                return said
            time.sleep(0.05)


def until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("never happened")
        time.sleep(0.02)


def test_a_clip_is_started_followed_and_fetched_on_openais_video_paths(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        started = start(pool, seed=3)
        assert started.status_code == 202, started.text
        job = started.json()
        assert job["object"] == "video" and job["status"] == "queued" and job["id"].startswith("video_")
        assert (job["model"], job["seconds"], job["size"], job["progress"]) == ("clips", "1", "480x832", 0)
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed" and done["progress"] == 100 and done["error"] is None
        assert done["expires_at"] - done["completed_at"] == 86400, "kept 24 hours from when it finished"
        with pool.client() as client:
            clip = client.get(f"/v1/videos/{job['id']}/content")
            assert clip.status_code == 200 and clip.content == FAKE_CLIP
            assert clip.headers["content-type"] == "video/mp4" and clip.headers["x-gpm-host"] == "mac"
            again = client.get(f"/v1/videos/{job['id']}/content", params={"variant": "video"})
            assert again.content == FAKE_CLIP, "fetched as often as the app likes, within its time"
            assert client.get(f"/v1/videos/{job['id']}/content", params={"variant": "thumbnail"}).status_code == 400
            listed = client.get("/v1/videos").json()
            assert listed["object"] == "list" and [v["id"] for v in listed["data"]] == [job["id"]]
        path, sent = fake(pool).received[-1]
        assert path == "/v1/predict" and sent["model"] == "clipper" and sent["progress"] is True
        assert sent["inputs"] == {"prompt": "a red kite over the sea", "width": 480, "height": 832, "frames": 24,
                                  "fps": 24, "seed": 3}
        assert sent["deadline_s"] == 4 * 3600
        log = [r for r in pool.request_log() if r["kind"] == "video"]
        assert log and log[0]["outcome"] == "ok" and log[0]["host_id"] == "mac" and log[0]["model_served"] == "clipper"
        assert pool.state.hosts and all(h.busy == 0 for h in pool.state.hosts), "its worker is given back"


def test_a_job_for_a_model_that_states_its_frame_rate_asks_its_frames_at_it(monkeypatch):
    """D296: the pool's `videos.fps` is 16 (a 16 fps model's); this model's entry says 24."""
    with clip_pool(monkeypatch, clipper={**CLIPPER, "fps": 24}, fps=16, max_frames=200) as pool:
        ready(pool)
        job = start(pool, seconds="2").json()
        assert job["seconds"] == "2", "what the app sees of its job is what it asked"
        assert wait_for(pool, job["id"])["status"] == "completed"
        _, sent = fake(pool).received[-1]
        assert (sent["inputs"]["frames"], sent["inputs"]["fps"]) == (48, 24), "2 s at its own 24, not the pool's 16"
        with pool.client() as client:
            refused = client.post("/v1/videos", json={"model": "clips", "prompt": "p", "seconds": 10})
        assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"
        assert "10 s at 24 frames a second" in refused.json()["detail"], \
            "held to the most at its own rate: 240 frames, where the pool's 16 would ask 160"


def test_a_job_naming_a_build_by_its_tag_asks_its_frames_at_that_builds_frame_rate(monkeypatch):
    """A job may name the build's tag, which dispatch serves by that build: its rate, not the pool's."""
    with clip_pool(monkeypatch, clipper={**CLIPPER, "fps": 24}, fps=16, max_frames=200) as pool:
        ready(pool)
        job = start(pool, model="clipper", seconds="2").json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        path, sent = fake(pool).received[-1]
        assert path == "/v1/predict" and sent["model"] == "clipper"
        assert (sent["inputs"]["frames"], sent["inputs"]["fps"]) == (48, 24), "2 s at the build's 24, not the pool's 16"


def test_what_is_kept_is_sealed_and_what_the_app_sent_is_let_go(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        wait_for(pool, job["id"])
        stored = (pool.database.path.parent / "video-clips" / "v1" / f"{job['id']}.sealed").read_bytes()
        assert FAKE_CLIP not in stored and b"a fake clip" not in stored
        row = dict(pool.database.query("SELECT * FROM video_jobs WHERE id = ?", (job["id"],))[0])
        assert row["request"] is None and len(row["public_key"]) == 32 and row["clip_bytes"] == len(stored)
        assert APP_KEY not in str(row), "the app key is never written"


def test_a_job_is_found_by_no_other_key(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        wait_for(pool, job["id"])
        with pool.client(key=OTHER_KEY) as other:
            assert other.get(f"/v1/videos/{job['id']}").status_code == 404
            assert other.get(f"/v1/videos/{job['id']}/content").status_code == 404
            assert other.delete(f"/v1/videos/{job['id']}").status_code == 404
            assert other.get("/v1/videos").json()["data"] == []
        with pool.client(key=None) as nobody:
            assert nobody.get(f"/v1/videos/{job['id']}").status_code == 401
            assert nobody.post("/v1/videos", json={"model": "clips", "prompt": "p"}).status_code == 401
        with pool.client(key="not-a-key") as wrong:
            assert wrong.get(f"/v1/videos/{job['id']}").status_code == 401
        with pool.client() as client:
            assert client.get(f"/v1/videos/{job['id']}/content").content == FAKE_CLIP


def test_a_form_with_a_picture_to_bring_to_life_reaches_the_engine_inside_its_request(monkeypatch):
    png = png_header()
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        with pool.client() as client:
            started = client.post("/v1/videos", data={"model": "clips", "prompt": "the kite flies", "seconds": "2"},
                                  files={"input_reference": ("kite.png", png, "image/png")})
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        sent = fake(pool).received[-1][1]["inputs"]
        assert sent["image"] == base64.b64encode(png).decode() and sent["frames"] == 48
        assert (sent["width"], sent["height"]) == (832, 480), "the pool's default size"


def test_a_picture_job_goes_only_to_a_build_its_agent_says_takes_a_picture(monkeypatch):
    """D282, by D143's rule: the agent says from a clip's build's files whether it takes a picture to
    start from. Where every ready machine holding the model says its build takes none, a job with a
    picture is refused at once — waiting cannot help — and one from words still runs; once the build
    says it takes one, the picture reaches it. What it takes is in the host's view too."""
    picture = data_url(png_header())
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=[]))
        assert pool.supervisor.hosts["mac"].observed == {"clipper": frozenset()}
        refused = start(pool, input_reference=picture)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert "takes a picture to start a clip from" in refused.json()["detail"]
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 0, "nothing written"
        words = start(pool)
        assert words.status_code == 202 and wait_for(pool, words.json()["id"])["status"] == "completed"
        ready(pool, agent=ClipAgent(inputs=["image", "a-word-the-pool-does-not-know"]))
        assert pool.supervisor.hosts["mac"].observed == {"clipper": frozenset({"image"})}, "only inputs the pool knows"
        started = start(pool, input_reference=picture)
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        assert fake(pool).received[-1][1]["inputs"]["image"] == picture.split(",", 1)[1]


def test_a_picture_job_for_a_build_whose_agent_says_nothing_of_it_is_taken_as_before(monkeypatch):
    """An older agent says nothing of what a clip's build takes: nothing is inferred from that, and a
    job with a picture is queued as before (the engine refuses it where its build takes none)."""
    picture = data_url(png_header())
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        assert pool.supervisor.hosts["mac"].observed == {}
        assert start(pool, input_reference=picture).status_code == 202


def test_reference_pictures_go_only_to_a_build_its_agent_says_draws_from_them(monkeypatch):
    """D284, by D143's rule as D282's picture: a job with reference pictures is refused at once where
    every ready machine holding the model says its build takes none — one that starts from a picture
    does not take them either — and reaches the engine, as the task's `images`, once one says it
    does. A build that takes references but no picture to start from refuses a job with both."""
    references = [data_url(png_header()), data_url(png_header(48, 80))]
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=["image"]))
        refused = start(pool, reference_images=references)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert "takes reference pictures to draw from" in refused.json()["detail"]
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 0, "nothing written"
        ready(pool, agent=ClipAgent(inputs=["reference_images"]))
        assert pool.supervisor.hosts["mac"].observed == {"clipper": frozenset({"reference_images"})}
        started = start(pool, reference_images=references)
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        sent = fake(pool).received[-1][1]["inputs"]
        assert sent["images"] == [r.split(",", 1)[1] for r in references] and "image" not in sent
        both = start(pool, reference_images=references, input_reference=references[0])
        assert (both.status_code, both.json()["reason"]) == (400, "input_not_accepted"), both.text
        assert "takes both a picture to start a clip from and reference pictures to draw from" in both.json()["detail"]
        picture = start(pool, input_reference=references[0])
        assert "takes a picture to start a clip from" in picture.json()["detail"]


def test_a_reference_job_for_a_build_whose_agent_says_nothing_of_it_is_taken_as_before(monkeypatch):
    """An agent older than gpm-agent 0.49.0 says nothing of reference pictures (or nothing at all):
    nothing is inferred, and the job is queued and sent; the engine refuses it where its build takes
    none."""
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        started = start(pool, reference_images=[data_url(png_header())])
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        assert fake(pool).received[-1][1]["inputs"]["images"] == [base64.b64encode(png_header()).decode()]


def test_a_form_with_reference_pictures_reaches_the_engine_as_files_were_sent(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=["reference_images"]))
        with pool.client() as client:
            started = client.post("/v1/videos", data={"model": "clips", "prompt": "two friends on a beach"},
                                  files=[("reference_images", ("a.png", png_header(), "image/png")),
                                         ("reference_images", ("b.png", png_header(32, 32), "image/png"))])
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        sent = fake(pool).received[-1][1]["inputs"]
        assert sent["images"] == [base64.b64encode(png_header()).decode(), base64.b64encode(png_header(32, 32)).decode()]


def test_what_a_job_cannot_be_is_refused_before_anything_is_written(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        cases = [
            ({"input_reference": "https://pictures.example/kite.png"}, 400, "media_not_inline"),
            ({"style": "vivid"}, 400, "unsupported_feature"),
            ({"seconds": 60}, 400, "invalid_field"),
            ({"size": "481x832"}, 400, "invalid_field"),
            ({"model": "elsewhere"}, 404, "model_not_in_pool"),
            ({"model": "llama"}, 400, "kind_not_served"),
        ]
        for fields, status, reason in cases:
            refused = start(pool, **fields)
            assert (refused.status_code, refused.json()["reason"]) == (status, reason), (fields, refused.text)
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 0
        with pool.client() as client:
            lenient = client.post("/v1/videos", json={"model": "clips", "prompt": "p", "style": "vivid"},
                                  headers={"X-GPM-Unsupported": "drop"})
        assert lenient.status_code == 202 and lenient.headers["x-gpm-dropped"] == "style"
        with pool.client() as client:
            odd = client.post("/v1/videos", json={"model": "clips", "prompt": "p", "style": "vivid", "stylé": "x",
                                                  "סגנון": "y", "line\n": "z"},
                              headers={"X-GPM-Unsupported": "drop"})
        assert odd.status_code == 202 and odd.headers["x-gpm-dropped"] == "style; 3 other fields", \
            "a name no header can carry is counted, and the job still answered"


def test_a_key_past_its_jobs_is_told_which_limit_and_another_key_is_not(monkeypatch):
    with clip_pool(monkeypatch, max_jobs_per_key=2) as pool:
        ready(pool)
        fake(pool).video_gate.clear()  # the first job holds the machine's one worker
        try:
            assert start(pool).status_code == 202 and start(pool).status_code == 202
            third = start(pool)
            assert third.status_code == 429 and third.json()["reason"] == "video_limit"
            assert third.json()["limit"] == "jobs_per_key"
            assert start(pool, key=OTHER_KEY).status_code == 202
        finally:
            fake(pool).video_gate.set()


def test_kept_clips_count_against_their_key_until_removed(monkeypatch):
    with clip_pool(monkeypatch, max_clips_per_key=1) as pool:
        ready(pool)
        job = start(pool).json()
        wait_for(pool, job["id"])
        refused = start(pool)
        assert refused.status_code == 429 and refused.json()["limit"] == "clips_per_key"
        with pool.client() as client:
            removed = client.delete(f"/v1/videos/{job['id']}")
            assert removed.json() == {"id": job["id"], "object": "video.deleted", "deleted": True}
            assert client.get(f"/v1/videos/{job['id']}").status_code == 404
        assert not (pool.database.path.parent / "video-clips" / "v1" / f"{job['id']}.sealed").exists()
        assert start(pool).status_code == 202


def test_a_full_store_refuses_new_jobs_and_a_clip_past_it_fails_the_job(monkeypatch):
    sealed = len(FAKE_CLIP) + 65  # format, ephemeral key, nonce, tag
    with clip_pool(monkeypatch, store_max_mb=sealed / 1e6) as pool:
        ready(pool)
        assert wait_for(pool, start(pool).json()["id"])["status"] == "completed"
        full = start(pool)
        assert full.status_code == 507 and full.json()["reason"] == "store_full"
    with clip_pool(monkeypatch, store_max_mb=(sealed - 1) / 1e6) as pool:
        ready(pool)
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "store_full"
        assert list((pool.database.path.parent / "video-clips" / "v1").iterdir()) == [], "nothing kept"


def test_a_host_lost_mid_job_queues_it_again_and_the_next_run_finishes_it(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_mode = "drop"
        job = start(pool).json()
        until(lambda: fake(pool).video_asked >= 1)
        fake(pool).video_mode = "ok"
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed", done
        row = dict(pool.database.query("SELECT attempts FROM video_jobs WHERE id = ?", (job["id"],))[0])
        assert row["attempts"] == 2
        outcomes = [r["outcome"] for r in pool.request_log() if r["kind"] == "video"]
        assert sorted(outcomes) == ["ok", "redispatched"]


def test_a_job_lost_every_time_fails_naming_why_after_its_attempts(monkeypatch):
    with clip_pool(monkeypatch, max_attempts=3) as pool:
        ready(pool)
        fake(pool).video_mode = "drop"
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "host_lost"
        assert "3 times" in failed["error"]["message"]
        assert fake(pool).video_asked == 3


def test_an_engine_with_no_room_once_its_stream_began_runs_the_job_again_as_for_its_503(monkeypatch):
    """The engine's stream begins at its first keep-alive, so a refusal for memory after a long wait
    comes as an error line rather than a `503`; it is taken the same way (D262)."""
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_mode = "no_room"
        job = start(pool).json()
        until(lambda: fake(pool).video_asked >= 1)
        fake(pool).video_mode = "ok"
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed", done
        row = dict(pool.database.query("SELECT attempts FROM video_jobs WHERE id = ?", (job["id"],))[0])
        assert row["attempts"] == 2


def test_an_engine_silent_past_its_time_is_a_lost_host(monkeypatch):
    with clip_pool(monkeypatch, event_timeout_s=0.3, max_attempts=1) as pool:
        ready(pool)
        fake(pool).video_mode = "silent"
        fake(pool).video_gate.clear()
        try:
            failed = wait_for(pool, start(pool).json()["id"])
        finally:
            fake(pool).video_gate.set()
        assert failed["error"]["code"] == "host_lost" and "said nothing for 0.3 s" in failed["error"]["message"]


@pytest.mark.parametrize("mode, code, asked", [("refuse", "engine_refused", 1), ("error", "engine_failed", 1),
                                               ("junk", "bad_output", 1)])
def test_a_job_its_engine_cannot_make_fails_at_once_and_is_not_run_again(monkeypatch, mode, code, asked):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_mode = mode
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == code, failed
        assert fake(pool).video_asked == asked


def test_an_engine_that_answers_whole_with_no_steps_still_gives_its_clip(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_mode = "whole"
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        with pool.client() as client:
            assert client.get(f"/v1/videos/{job['id']}/content").content == FAKE_CLIP


def test_a_job_past_its_longest_run_fails_and_is_not_run_again(monkeypatch):
    with clip_pool(monkeypatch, max_run_s=0.5) as pool:
        ready(pool)
        fake(pool).video_gate.clear()  # it keeps saying it is alive, and never finishes
        try:
            failed = wait_for(pool, start(pool).json()["id"])
        finally:
            fake(pool).video_gate.set()
        assert failed["error"]["code"] == "deadline" and fake(pool).video_asked == 1


def test_progress_follows_the_engines_steps(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_gate.clear()  # held after its first step of four
        try:
            job = start(pool).json()
            running = wait_for(pool, job["id"], statuses=("in_progress",))
            assert running["status"] == "in_progress"
            until(lambda: wait_for(pool, job["id"], statuses=("in_progress",))["progress"] == 25)
        finally:
            fake(pool).video_gate.set()
        assert wait_for(pool, job["id"])["status"] == "completed"


def test_removing_a_running_job_stops_its_engine_and_frees_its_worker(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_gate.clear()
        try:
            job = start(pool).json()
            wait_for(pool, job["id"], statuses=("in_progress",))
            assert any(h.busy for h in pool.state.hosts if h.host_id == "mac")
            with pool.client() as client:
                assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
            until(lambda: fake(pool).video_cancelled == 1)
            until(lambda: all(h.busy == 0 for h in pool.state.hosts))
            assert fake(pool).video_made == 0
        finally:
            fake(pool).video_gate.set()
        # Waited for: a cancelled task may still be finishing its cancellation as the gate opens.
        until(lambda: not pool.app.state.videos.running
              or all(t.done() for t in pool.app.state.videos.running.values()))


def test_a_job_waits_queued_while_the_machine_is_busy_with_another(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_gate.clear()
        try:
            first = start(pool).json()
            wait_for(pool, first["id"], statuses=("in_progress",))
            second = start(pool).json()
            time.sleep(0.3)
            assert wait_for(pool, second["id"], statuses=("never",), timeout=0)["status"] == "queued"
        finally:
            fake(pool).video_gate.set()
        assert wait_for(pool, first["id"])["status"] == "completed"
        assert wait_for(pool, second["id"])["status"] == "completed"


def test_a_router_that_stops_gives_its_running_job_back_for_the_next(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_gate.clear()
        try:
            job = start(pool).json()
            wait_for(pool, job["id"], statuses=("in_progress",))
            runner = pool.app.state.videos
            pool.loop.run(runner.aclose())  # what the router's shutdown does
            row = dict(pool.database.query("SELECT status, attempts, claimed_by FROM video_jobs WHERE id = ?",
                                           (job["id"],))[0])
            assert row["claimed_by"] is None and row["attempts"] == 1
        finally:
            fake(pool).video_gate.set()
        # The same router's runner, still looking, takes it again — as the next router would.
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert video_jobs.VideoJobs(pool.database).get_for(video_jobs.owner_of(APP_KEY), job["id"])["attempts"] == 2


def test_the_operator_sees_jobs_and_storage_and_removes_them(monkeypatch):
    from fakes.harness import ServerHandle
    from gpm_server.supervisor.control import create_control_app

    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        wait_for(pool, job["id"])
        admin = "gpmx_video_test_admin"
        config = pool.config.model_copy(update={"auth": pool.config.auth.model_copy(update={"admin_keys": [admin]})})
        server = ServerHandle(create_control_app(pool.supervisor, config), pool.loop)
        try:
            with httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {admin}"}) as control:
                seen = control.get("/pool/videos").json()
                assert [j["id"] for j in seen["jobs"]] == [job["id"]] and seen["store"]["bytes"] > 0
                assert "a red kite" not in str(seen) and "request" not in seen["jobs"][0]
                assert control.delete(f"/pool/videos/{job['id']}").json() == {"id": job["id"], "removed": True}
                assert control.delete(f"/pool/videos/{job['id']}").status_code == 404
            with httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {APP_KEY}"}) as app:
                assert app.get("/pool/videos").status_code in (401, 403), "never with an app key"
        finally:
            server.stop()
        with pool.client() as client:
            assert client.get(f"/v1/videos/{job['id']}").status_code == 404


def test_who_reaches_the_job_paths():
    from gpm_server.router.app import Identity, _video_caller_refused

    assert _video_caller_refused(Identity(workload="w"), None) is None  # its own jobs (D394)
    assert _video_caller_refused(Identity(workload="w"), "w") is None
    assert _video_caller_refused(Identity(workload="w"), "another").status_code == 403
    assert _video_caller_refused(Identity(provisioner="p"), None).status_code == 403
    assert _video_caller_refused(Identity(), "w").status_code == 403, "nor an app key at a workload's address"
    assert _video_caller_refused(Identity(app="an-app"), None) is None
    assert _video_caller_refused(Identity(), None) is None


def test_a_large_clip_comes_in_many_pieces_and_is_kept_whole(monkeypatch):
    import os

    clip = os.urandom(3_000_000)  # a line of 4 MB, read off the loop as it comes in pieces
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        fake(pool).video_clip = clip
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        with pool.client() as client:
            for _ in range(videos.MOST_FETCHES + 2):  # each fetch gives its place back once sent
                assert client.get(f"/v1/videos/{job['id']}/content").content == clip
        assert pool.app.state.videos.fetching._value == videos.MOST_FETCHES


def test_a_clip_over_the_pools_largest_fails_its_job(monkeypatch):
    with clip_pool(monkeypatch, max_clip_mb=0.5) as pool:
        ready(pool)
        fake(pool).video_clip = b"\x00" * 1_000_000
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "clip_too_large"
        assert fake(pool).video_asked == 1, "not run again: it would be as large again"


def test_a_run_that_breaks_off_unexpectedly_gives_its_job_back(monkeypatch):
    import sqlite3

    real = video_jobs.VideoJobs.dispatched
    broke: list = []

    def dispatched(self, *args, **kwargs):
        if not broke:
            broke.append(1)
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(video_jobs.VideoJobs, "dispatched", dispatched)
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed", "given back, and run again"
        assert broke and all(h.busy == 0 for h in pool.state.hosts), "its worker given back too"


def test_a_job_held_with_no_task_running_it_is_given_back(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        runner = pool.app.state.videos
        real = runner.jobs.claim
        dropped: list = []

        def claim(router, now=None, **kwargs):
            row = real(router, now, **kwargs)
            if row is not None and not dropped:
                dropped.append(row["id"])  # claimed, but no task ever runs it
                return None
            return row

        monkeypatch.setattr(runner.jobs, "claim", claim)
        job = start(pool).json()
        until(lambda: dropped)
        assert wait_for(pool, job["id"])["status"] == "completed", "the runner's own beat finds it, and gives it back"


def test_a_job_removed_while_its_clip_is_kept_is_not_cut_off_midway(monkeypatch):
    import threading

    from gpm_server import sealing

    sealing_now, go_on = threading.Event(), threading.Event()
    real = sealing.seal

    def seal(*args):
        sealing_now.set()
        go_on.wait(10)
        return real(*args)

    monkeypatch.setattr(sealing, "seal", seal)
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        until(lambda: sealing_now.is_set())
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        time.sleep(0.3)  # several of the runner's looks: it sees the job gone, and leaves its task be
        go_on.set()
        until(lambda: any(r["kind"] == "video" for r in pool.request_log()))
        row = [r for r in pool.request_log() if r["kind"] == "video"][0]
        assert (row["outcome"], row["reason"]) == ("cancelled", "job_removed"), "it settled, not cut off"
        until(lambda: all(h.busy == 0 for h in pool.state.hosts))
        assert videos.store_for(pool.state).read(job["id"]) is None, "nothing kept for a job removed"


def test_a_job_on_the_pools_own_machines_says_it_costs_its_app_nothing(monkeypatch):
    """D371: the pool's own machines charge an app nothing — its bound and its charge are 0."""
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job = start(pool).json()
        assert (job["cost_usd"], job["cost_max_usd"]) == (None, 0.0)
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed" and (done["cost_usd"], done["cost_max_usd"]) == (0.0, None)


def test_a_failed_job_on_the_pools_own_machines_says_it_cost_nothing(monkeypatch):
    with clip_pool(monkeypatch, max_attempts=1) as pool:
        ready(pool)
        fake(pool).video_mode = "drop"
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["status"] == "failed" and (failed["cost_usd"], failed["cost_max_usd"]) == (0.0, None)
