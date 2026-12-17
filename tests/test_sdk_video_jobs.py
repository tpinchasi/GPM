"""The SDK's video calls (S25 stage 7; D325): a clip started, waited for politely,
fetched with the key it is sealed to, and removed — sync and async, against a running pool whose
engine is the fake predict server standing in for the `pytorch` server's `text-to-video` task, and
the waiting itself against a scripted pool. No model, no network, no cloud account.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time

import httpx
import pytest
from fakes.fake_predict_server import FAKE_CLIP
from fakes.harness import APP_KEY
from gpm_client import (
    AsyncPoolClient,
    PoolClient,
    PoolOptionNotHonoured,
    PoolRequestError,
    PoolUnavailable,
    RetryPolicy,
    VideoClip,
    VideoFailed,
    VideoJob,
    VideoWaitTimedOut,
)
from gpm_client.transport import ATTEMPT_FLOOR_S, async_pool_transport, pool_transport
from test_video_jobs import OTHER_KEY, clip_pool, fake, png_header, quick_retries, ready  # noqa: F401 - the fixture

QUICK = {"poll_s": 0.05, "max_poll_s": 0.2}


def sdk(pool, key=APP_KEY, **kwargs) -> PoolClient:
    return PoolClient(base_url=pool.url, api_key=key, **kwargs)


# --- through a running pool ---

def test_a_clip_is_started_waited_for_fetched_and_removed(monkeypatch, tmp_path):
    with clip_pool(monkeypatch) as pool, sdk(pool) as client:
        ready(pool)
        fake(pool).video_step_delay_s = 0.15  # its steps seen as they go
        job = client.create_video("clips", "a red kite over the sea", seconds=1, size="480x832", seed=3, steps=4,
                                  guidance=5.0, negative_prompt="blurry")
        assert isinstance(job, VideoJob) and job.id.startswith("video_") and job.status == "queued"
        assert (job.model, job.seconds, job.size, job.progress, job.done) == ("clips", 1, "480x832", 0, False)
        seen: list[VideoJob] = []
        done = client.wait_for_video(job, on_progress=seen.append, **QUICK)
        assert done.status == "completed" and done.progress == 100 and done.done and done.error is None
        assert done.expires_at - done.completed_at == 86400
        assert (job.cost_usd, job.cost_max_usd) == (None, 0.0), "the pool's own machines charge nothing"
        assert (done.cost_usd, done.cost_max_usd) == (0.0, None)
        assert client.video_status(job).cost_usd == 0.0
        assert seen[-1].status == "completed" and len({(j.status, j.progress) for j in seen}) == len(seen), \
            "told of each change once"
        assert any(j.status == "in_progress" and 0 < j.progress < 100 for j in seen), [(j.status, j.progress) for j in seen]
        _, sent = fake(pool).received[-1]
        assert sent["inputs"] == {"prompt": "a red kite over the sea", "width": 480, "height": 832, "frames": 24,
                                  "fps": 24, "seed": 3, "steps": 4, "guidance": 5.0, "negative_prompt": "blurry"}

        clip = client.video_content(job.id)
        assert isinstance(clip, VideoClip) and clip.content == FAKE_CLIP and clip.content_type == "video/mp4"
        assert (clip.host, clip.served_model, clip.suffix) == ("mac", "clipper", "mp4")
        saved = clip.save(tmp_path)
        assert saved == tmp_path / f"{job.id}.mp4" and saved.read_bytes() == FAKE_CLIP
        assert clip.save(tmp_path / "kite.mp4").read_bytes() == FAKE_CLIP

        assert [j.id for j in client.list_videos()] == [job.id]
        assert client.delete_video(job) is True
        with pytest.raises(PoolRequestError) as gone:
            client.video_status(job)
        assert (gone.value.status_code, gone.value.reason) == (404, "video_not_found")
        assert client.list_videos() == []


def test_the_async_client_does_the_same_with_a_picture_to_start_from(monkeypatch):
    picture = png_header(48, 80)

    async def run(pool):
        async with AsyncPoolClient(base_url=pool.url, api_key=APP_KEY) as client:
            job = await client.create_video("clips", "the kite flies", input_reference=picture)
            told = []

            async def progress(seen):  # a coroutine function is awaited
                told.append(seen.status)

            done = await client.wait_for_video(job.id, on_progress=progress, **QUICK)
            clip = await client.video_content(done)
            listed = await client.list_videos()
            removed = await client.delete_video(done)
            return job, done, told, clip, listed, removed

    with clip_pool(monkeypatch) as pool:
        ready(pool)
        job, done, told, clip, listed, removed = asyncio.run(run(pool))
    assert job.status == "queued" and job.seconds == 4 and job.size == "832x480", "the pool's defaults"
    assert done.status == "completed" and told[-1] == "completed"
    assert clip.content == FAKE_CLIP and [j.id for j in listed] == [job.id] and removed is True
    assert fake(pool).received[-1][1]["inputs"]["image"] == base64.b64encode(picture).decode(), \
        "the picture inside the request, as the pool takes it"


def test_a_failed_job_raises_with_its_code_and_nothing_is_run_again(monkeypatch):
    with clip_pool(monkeypatch) as pool, sdk(pool) as client:
        ready(pool)
        fake(pool).video_mode = "error"
        job = client.create_video("clips", "a red kite")
        with pytest.raises(VideoFailed) as failed:
            client.wait_for_video(job, **QUICK)
        assert failed.value.code == "engine_failed" and failed.value.job.status == "failed"
        assert job.id in str(failed.value) and "engine_failed" in str(failed.value)
        assert fake(pool).video_asked == 1


def test_a_wait_that_runs_out_leaves_the_job_running_and_its_clip_is_not_ready(monkeypatch):
    with clip_pool(monkeypatch) as pool, sdk(pool) as client:
        ready(pool)
        fake(pool).video_gate.clear()  # held after its first step
        try:
            job = client.create_video("clips", "a red kite")
            with pytest.raises(VideoWaitTimedOut) as out:
                client.wait_for_video(job, timeout_s=0.5, **QUICK)
            assert out.value.job.id == job.id and out.value.job.status in ("queued", "in_progress")
            assert out.value.timeout_s == 0.5
            assert client.video_status(job).status in ("queued", "in_progress"), "it goes on"
            with pytest.raises(PoolRequestError) as early:
                client.video_content(job)
            assert (early.value.status_code, early.value.reason) == (409, "video_not_ready")
            assert client.delete_video(job) is True, "removed while it runs"
        finally:
            fake(pool).video_gate.set()


def test_a_clip_opens_only_for_the_key_that_started_it(monkeypatch):
    with clip_pool(monkeypatch) as pool, sdk(pool) as mine, sdk(pool, key=OTHER_KEY) as theirs:
        ready(pool)
        job = mine.wait_for_video(mine.create_video("clips", "a red kite"), **QUICK)
        for call in (theirs.video_status, theirs.video_content, theirs.delete_video):
            with pytest.raises(PoolRequestError) as refused:
                call(job)
            assert refused.value.status_code == 404, call
        assert theirs.list_videos() == []
        assert mine.video_content(job).content == FAKE_CLIP


def test_a_client_kept_off_some_machines_starts_no_job(monkeypatch):
    """The job runner reads no request option: a client made with `keep_on` must not have a job travel
    as if it had not asked."""
    with clip_pool(monkeypatch) as pool, sdk(pool, keep_on="owned") as client:
        ready(pool)
        with pytest.raises(PoolOptionNotHonoured, match="keep_on='owned'"):
            client.create_video("clips", "a red kite")
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 0, "nothing sent"
    with clip_pool(monkeypatch) as pool, sdk(pool, keep_on="any", priority="batch") as client:
        ready(pool)
        assert client.create_video("clips", "a red kite").status == "queued"


# --- the waiting itself, against a scripted pool ---

class Clock:
    """Time as the SDK's waiting reads it: moved only by its own sleeps."""

    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 3))
        self.now += seconds


def scripted(answers, seen=None):
    """A pool answering each look at the job with the next of `answers`: (status, progress[, headers])."""
    left = list(answers)

    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        status, progress, *headers = left.pop(0) if len(left) > 1 else left[0]
        body = {"id": "video_1", "object": "video", "model": "clips", "status": status, "progress": progress,
                "created_at": 1, "completed_at": None, "expires_at": None, "seconds": "4", "size": "832x480",
                "error": {"code": "deadline", "message": "past its time"} if status == "failed" else None}
        return httpx.Response(200, json=body, headers=headers[0] if headers else {})

    return httpx.MockTransport(answer)


@pytest.fixture
def clock(monkeypatch):
    import gpm_client.client
    import gpm_client.video_jobs

    ticking = Clock()
    monkeypatch.setattr(gpm_client.client, "time", ticking)
    monkeypatch.setattr(gpm_client.video_jobs, "time", ticking)
    return ticking


def test_looks_come_less_often_while_nothing_changes_and_never_sooner_than_asked(clock):
    looks = [("queued", 0), ("queued", 0), ("queued", 0), ("in_progress", 10), ("in_progress", 10, {"Retry-After": "9"}),
             ("in_progress", 10), ("completed", 100)]
    told = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted(looks)) as client:
        done = client.wait_for_video("video_1", poll_s=2, max_poll_s=4, on_progress=lambda job: told.append(job.status))
    assert done.status == "completed"
    # 2 s after a change, half as long again while nothing changes, up to 4 s; a Retry-After of 9 s
    # waited out whole; then on growing from where it was.
    assert clock.slept == [2, 3, 4, 2, 9, 4]
    assert told == ["queued", "in_progress", "completed"], "told of each change, once"


def test_a_wait_ends_at_its_deadline_after_one_last_look(clock):
    seen: list = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("queued", 0)], seen)) as client:
        with pytest.raises(VideoWaitTimedOut) as out:
            client.wait_for_video("video_1", timeout_s=5, poll_s=2, max_poll_s=30)
    assert clock.slept == [2, 3], "the second wait cut to the deadline"
    assert len(seen) == 3 and out.value.job.status == "queued" and "goes on" in str(out.value)


def test_a_state_this_sdk_does_not_know_ends_the_wait_as_a_failure(clock):
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("expired", 0)])) as client:
        with pytest.raises(VideoFailed) as failed:
            client.wait_for_video("video_1")
    assert failed.value.job.status == "expired" and clock.slept == []


def test_a_job_id_is_one_path_segment_whatever_it_says():
    seen: list = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("completed", 100)], seen)) as client:
        client.video_status("../../pool/status")
    assert seen[0].url.raw_path == b"/v1/videos/..%2F..%2Fpool%2Fstatus"


@pytest.mark.parametrize("bad", [b"GIF89a" + b"\x00" * 32, b"not a picture"])
def test_a_picture_the_pool_would_refuse_is_refused_before_anything_is_sent(bad):
    sent: list = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("queued", 0)], sent)) as client:
        with pytest.raises(ValueError, match="input_reference is a PNG, JPEG or WebP picture"):
            client.create_video("clips", "p", input_reference=bad)
        with pytest.raises(ValueError, match=r"reference_images\[1\] is a PNG"):
            client.create_video("clips", "p", reference_images=[png_header(), bad])
    assert sent == []


def test_pictures_go_inside_the_request_by_their_own_kind(tmp_path):
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32
    (tmp_path / "start.png").write_bytes(jpeg)  # named .png, but a JPEG by its bytes
    sent: list = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("queued", 0)], sent)) as client:
        with open(tmp_path / "start.png", "rb") as opened:
            client.create_video("clips", "p", input_reference=tmp_path / "start.png", reference_images=opened)
            assert opened.tell() == 0, "an open file is put back where it was"
    body = json.loads(sent[0].content)
    assert body["input_reference"].startswith("data:image/jpeg;base64,")
    assert len(body["reference_images"]) == 1 and body["reference_images"][0].startswith("data:image/jpeg;base64,")
    assert set(body) == {"model", "prompt", "input_reference", "reference_images"}, "nothing not given is sent"


def test_a_picture_may_be_given_as_a_data_address_and_is_named_by_its_own_bytes():
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32
    said_png = "data:image/png;base64," + base64.b64encode(jpeg).decode()  # says PNG; a JPEG by its bytes
    png = "data:image/png;base64,\n" + base64.b64encode(png_header()).decode()
    sent: list = []
    with PoolClient(base_url="http://pool.test", api_key="k", transport=scripted([("queued", 0)], sent)) as client:
        client.create_video("clips", "p", input_reference=said_png, reference_images=[png])
        with pytest.raises(ValueError, match="data: address is base64"):
            client.create_video("clips", "p", input_reference="data:image/png,%89PNG")
        with pytest.raises(ValueError, match=r"reference_images\[0\]: its data: address is not base64"):
            client.create_video("clips", "p", reference_images="data:image/png;base64,***")
        with pytest.raises(ValueError, match="input_reference is a PNG, JPEG or WebP picture"):
            client.create_video("clips", "p", input_reference="data:image/gif;base64,"
                                + base64.b64encode(b"GIF89a" + b"\x00" * 32).decode())
    assert len(sent) == 1, "nothing sent for a picture refused"
    body = json.loads(sent[0].content)
    assert body["input_reference"] == "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    assert body["reference_images"] == ["data:image/png;base64," + base64.b64encode(png_header()).decode()]


def test_a_refused_start_says_which_limit_it_met(monkeypatch):
    with clip_pool(monkeypatch, max_jobs_per_key=1) as pool, sdk(pool) as client:
        ready(pool)
        fake(pool).video_gate.clear()  # the first job holds the machine
        try:
            client.create_video("clips", "a red kite")
            with pytest.raises(PoolRequestError) as refused:
                client.create_video("clips", "a blue kite")
            assert (refused.value.status_code, refused.value.reason) == (429, "video_limit")
            assert refused.value.body["limit"] == "jobs_per_key"
        finally:
            fake(pool).video_gate.set()


# --- a deadline the transport's own waiting cannot outlast; a start never sent twice ---

#: A transport patient for longer than any wait below: what bounds them is the wait's own deadline.
PATIENT = RetryPolicy(max_wait_s=30.0, backoff_initial_s=0.05, backoff_max_s=0.1)


def job_body(status="in_progress", progress=5) -> dict:
    return {"id": "video_1", "object": "video", "model": "clips", "status": status, "progress": progress,
            "seconds": "4", "size": "832x480", "created_at": 1}


def unreachable_after(answered: int, seen: list) -> httpx.MockTransport:
    """A pool answering the first `answered` looks, then not reachable at all."""

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) <= answered:
            return httpx.Response(200, json=job_body())
        raise httpx.ConnectError("the router is restarting")

    return httpx.MockTransport(answer)


@pytest.mark.parametrize("answered", [1, 0], ids=["after-a-look", "from-the-first-look"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_wait_ends_at_its_deadline_though_the_pool_cannot_be_reached(answered, asynchronous):
    seen: list = []
    began = time.monotonic()
    if asynchronous:
        async def wait():
            async with AsyncPoolClient(base_url="http://pool.test", api_key="k",
                                       transport=async_pool_transport(PATIENT, unreachable_after(answered, seen))) as client:
                await client.wait_for_video("video_1", timeout_s=0.5, poll_s=0.1, max_poll_s=0.1)

        with pytest.raises(VideoWaitTimedOut) as out:
            asyncio.run(wait())
    else:
        with PoolClient(base_url="http://pool.test", api_key="k",
                        transport=pool_transport(PATIENT, unreachable_after(answered, seen))) as client:
            with pytest.raises(VideoWaitTimedOut) as out:
                client.wait_for_video("video_1", timeout_s=0.5, poll_s=0.1, max_poll_s=0.1)
    took = time.monotonic() - began
    assert 0.5 <= took < 2.0, f"the transport's 30 s of retries cut to the wait's deadline: {took:.1f} s"
    assert len(seen) > answered + 1, "retried until then"
    assert isinstance(out.value.__cause__, PoolUnavailable)
    assert out.value.video_id == "video_1" and out.value.timeout_s == 0.5
    if answered:
        assert out.value.job.progress == 5 and "goes on" in str(out.value)
    else:
        assert out.value.job is None and "did not answer in time" in str(out.value)
    # Each attempt given the time left, at least the floor — never the client's 300 s read time.
    assert all(request.extensions["timeout"]["read"] <= ATTEMPT_FLOOR_S for request in seen[answered:])


def test_a_look_the_pool_does_not_answer_by_the_deadline_ends_the_wait():
    seen: list = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(200, json=job_body())
        time.sleep(0.4)  # as a read timeout at the deadline would come
        raise httpx.ReadTimeout("no answer")

    with PoolClient(base_url="http://pool.test", api_key="k",
                    transport=pool_transport(PATIENT, httpx.MockTransport(answer))) as client:
        with pytest.raises(VideoWaitTimedOut) as out:
            client.wait_for_video("video_1", timeout_s=0.3, poll_s=0.1, max_poll_s=0.1)
        assert isinstance(out.value.__cause__, PoolRequestError) and out.value.__cause__.reason == "read_timeout"
        # Before its deadline a read timeout is the call's own error, as on every call.
        seen.clear()
        with pytest.raises(PoolRequestError) as early:
            client.wait_for_video("video_1", timeout_s=30, poll_s=0.1, max_poll_s=0.1)
        assert early.value.reason == "read_timeout"


def first_fails(first, seen: list) -> httpx.MockTransport:
    """A pool whose first answer to a job's start is `first` — an error raised, or a response — and
    which takes it after."""

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            if isinstance(first, httpx.Response):
                return first
            raise first("the connection failed")
        return httpx.Response(202, json=job_body("queued", 0))

    return httpx.MockTransport(answer)


STARTS = [
    pytest.param(httpx.ConnectError, 2, id="connection-refused: sent again"),
    pytest.param(httpx.ConnectTimeout, 2, id="connection-never-made: sent again"),
    pytest.param(httpx.Response(503, json={"reason": "router_draining"}, headers={"Retry-After": "0"}), 2,
                 id="503: sent again"),
    pytest.param(httpx.ReadError, 1, id="lost-after-sent: not sent again"),
    pytest.param(httpx.RemoteProtocolError, 1, id="cut-mid-answer: not sent again"),
    pytest.param(httpx.WriteError, 1, id="cut-while-sending: not sent again"),
]


@pytest.mark.parametrize("first, sends", STARTS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_start_is_sent_again_only_where_it_never_reached_the_pool(first, sends, asynchronous):
    seen: list = []
    if asynchronous:
        async def start():
            async with AsyncPoolClient(base_url="http://pool.test", api_key="k",
                                       transport=async_pool_transport(PATIENT, first_fails(first, seen))) as client:
                return await client.create_video("clips", "a red kite")

        started = lambda: asyncio.run(start())  # noqa: E731
    else:
        def started():
            with PoolClient(base_url="http://pool.test", api_key="k",
                            transport=pool_transport(PATIENT, first_fails(first, seen))) as client:
                return client.create_video("clips", "a red kite")

    if sends == 2:
        assert started().status == "queued"
    else:
        with pytest.raises(PoolRequestError) as lost:
            started()
        assert (lost.value.status_code, lost.value.reason) == (502, "connection_lost")
        assert "list_videos()" in lost.value.detail
    assert len(seen) == sends


def test_a_look_at_a_job_is_still_sent_again_after_a_lost_connection():
    seen: list = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            raise httpx.ReadError("the connection failed")
        return httpx.Response(200, json=job_body("completed", 100))

    with PoolClient(base_url="http://pool.test", api_key="k",
                    transport=pool_transport(PATIENT, httpx.MockTransport(answer))) as client:
        assert client.video_status("video_1").status == "completed" and len(seen) == 2, "a look leaves nothing behind"


def test_a_jobs_cost_is_read_as_dollars_or_none():
    from gpm_client.video_jobs import job_from
    running = job_from({"id": "video_1", "status": "in_progress", "cost_usd": None, "cost_max_usd": 0.31})
    assert (running.cost_usd, running.cost_max_usd) == (None, 0.31)
    done = job_from({"id": "video_1", "status": "completed", "cost_usd": 0.28, "cost_max_usd": None})
    assert (done.cost_usd, done.cost_max_usd) == (0.28, None)
    for odd in ("0.28", True, -1, float("nan")):
        assert job_from({"id": "video_1", "status": "completed", "cost_usd": odd}).cost_usd is None
    assert job_from({"id": "video_1", "status": "queued"}).cost_max_usd is None, "a pool before says nothing"
