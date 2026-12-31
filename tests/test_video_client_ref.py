"""A video job's own reference, `client_ref` (D387): an app that lost the answer to its
`POST /v1/videos` finds the job it started by a reference of its own, and a start sent again with
it starts nothing. Opaque to the pool, one per key among the jobs kept, freed when its job goes.

The job table alone, then through a running pool whose engine is the fake predict server, then the
SDK, sync and async. No model, no network, no cloud account.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

import httpx
import pytest
from fakes.harness import APP_KEY
from gpm_client import AsyncPoolClient, ClientRefInUse, PoolClient, PoolRequestError
from gpm_server import hosted_video, sealing, video_jobs
from gpm_server.config import VideoJobsConfig
from gpm_server.db import Database
from gpm_server.video_jobs import ClientRefInUse as TableRefInUse
from gpm_server.video_jobs import JobsFull, VideoJobs, VideoRefused
from test_video_job_table import form
from test_video_jobs import OTHER_KEY, clip_pool, fake, quick_retries, ready, start, wait_for  # noqa: F401 - the fixture

KEY = "gpma_video_test_key"
SECOND_KEY = "gpma_other_test_key"
BAD_REFS = ["", "x" * 65, "has space", "slash/no", "naïve", "a\nb", 42, True, ["a"]]


def settings(**changes):
    return VideoJobsConfig(**changes)


def asked(ref=None, **fields):
    import json

    body = {"model": "clips", "prompt": "a kite", **fields}
    if ref is not None:
        body["client_ref"] = ref
    return video_jobs.read_request("application/json", json.dumps(body).encode(), settings())


# --- read with the request ---


def test_a_reference_is_read_held_to_the_tags_rule_and_never_sent_to_an_engine():
    request = asked("order:42=a.b_c@d-e")
    assert request.client_ref == "order:42=a.b_c@d-e" and "client_ref" not in request.inputs
    assert asked().client_ref is None and asked(None).client_ref is None
    assert video_jobs.read_request("application/json", b'{"model": "clips", "prompt": "a", "client_ref": null}',
                                   settings()).client_ref is None, "null is left out"
    content_type, body = form(("model", b"clips", None), ("prompt", b"a kite", None), ("client_ref", b"r-1", None))
    assert video_jobs.read_request(content_type, body, settings()).client_ref == "r-1", "a form's too"


@pytest.mark.parametrize("bad", BAD_REFS)
def test_a_reference_outside_the_rule_is_refused_naming_it(bad):
    with pytest.raises(VideoRefused) as refused:
        asked(bad)
    assert (refused.value.status, refused.value.reason) == (400, "invalid_field")
    assert "`client_ref`" in refused.value.detail


def test_a_hosted_apis_clip_takes_a_reference_too():
    limits = hosted_video.Limits(sizes=frozenset({"1280x720"}), default_size="1280x720", least_seconds=4,
                                 most_seconds=8, fps=24, takes=frozenset())
    request = video_jobs.read_request("application/json", b'{"model": "h", "prompt": "a", "client_ref": "r"}',
                                      settings(), limits_of=lambda _: limits)
    assert request.client_ref == "r" and request.dropped == ()


def test_a_finished_clip_given_sound_carries_its_reference():
    source = video_jobs.SourceClip(status=video_jobs.COMPLETED, expires_at=None, seconds=2, size="480x832",
                                   media_type="video/mp4", clip_bytes=1000)
    request = video_jobs.read_request(
        "application/json", b'{"model": "foley", "source_video": "video_' + b"0" * 32 + b'", "client_ref": "s"}',
        settings(), source_of=lambda _: source)
    assert request.source_video and request.client_ref == "s"


# --- the job table ---


@pytest.fixture
def jobs(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        yield VideoJobs(database)
    finally:
        database.close()


def make(jobs, key=KEY, ref=None, now=None, settings_=None):
    job_id = video_jobs.new_id()
    jobs.create(job_id, video_jobs.owner_of(key), None, asked(ref), sealing.public_key(key, job_id),
                settings_ or settings(), now=now)
    return job_id


def count(jobs):
    return jobs.db.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"]


def test_a_reference_is_kept_and_said_on_the_job(jobs):
    job = make(jobs, ref="r1")
    owner = video_jobs.owner_of(KEY)
    assert video_jobs.video_object(jobs.get_for(owner, job))["client_ref"] == "r1"
    assert video_jobs.video_object(jobs.get_for(owner, make(jobs)))["client_ref"] is None
    assert [r["id"] for r in jobs.list_for(owner, 10, client_ref="r1")] == [job]
    assert jobs.list_for(owner, 10, client_ref="r2") == []
    assert len(jobs.list_for(owner, 10)) == 2


def test_a_reference_in_use_starts_nothing_and_names_the_job_holding_it(jobs):
    first = make(jobs, ref="r1")
    with pytest.raises(TableRefInUse) as in_use:
        make(jobs, ref="r1")
    assert (in_use.value.video_id, in_use.value.client_ref) == (first, "r1")
    assert count(jobs) == 1
    assert jobs.holding(video_jobs.owner_of(KEY), "r1") == first


def test_a_reference_in_use_is_said_before_the_keys_limits(jobs):
    make(jobs, ref="r1", settings_=settings(max_jobs_per_key=1))
    with pytest.raises(TableRefInUse):
        make(jobs, ref="r1", settings_=settings(max_jobs_per_key=1))
    with pytest.raises(JobsFull):
        make(jobs, ref="r2", settings_=settings(max_jobs_per_key=1))


def test_another_keys_reference_never_collides_nor_is_seen(jobs):
    mine = make(jobs, ref="shared")
    theirs = make(jobs, key=SECOND_KEY, ref="shared")
    assert mine != theirs
    assert [r["id"] for r in jobs.list_for(video_jobs.owner_of(SECOND_KEY), 10, client_ref="shared")] == [theirs]
    assert jobs.holding(video_jobs.owner_of(SECOND_KEY), "shared") == theirs


def test_a_removed_job_frees_its_reference(jobs):
    first = make(jobs, ref="r1")
    assert jobs.delete_for(video_jobs.owner_of(KEY), first)
    assert make(jobs, ref="r1") != first
    second = jobs.holding(video_jobs.owner_of(KEY), "r1")
    assert jobs.delete(second), "the operator's removal frees it too"
    make(jobs, ref="r1")


def test_a_job_past_its_time_frees_its_reference_before_the_sweep_removes_it(jobs):
    first = make(jobs, ref="r1")
    jobs.db.execute("UPDATE video_jobs SET status = 'failed', expires_at = ? WHERE id = ?", (time.time() - 1, first))
    assert jobs.holding(video_jobs.owner_of(KEY), "r1") is None, "the app no longer sees it"
    second = make(jobs, ref="r1")
    assert jobs.holding(video_jobs.owner_of(KEY), "r1") == second
    assert count(jobs) == 2, "the old one waits for the sweep, its reference let go"


def test_two_starts_at_once_with_one_reference_make_one_job(jobs):
    barrier = threading.Barrier(8)
    made: list = []
    refused: list = []

    def one():
        barrier.wait()
        try:
            made.append(make(jobs, ref="race"))
        except TableRefInUse as in_use:
            refused.append(in_use.video_id)

    threads = [threading.Thread(target=one) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(made) == 1 and refused == made * 7 and count(jobs) == 1


def test_the_table_itself_holds_one_reference_per_key(jobs):
    make(jobs, ref="r1")
    with pytest.raises(sqlite3.IntegrityError):
        jobs.db.execute("INSERT INTO video_jobs (id, owner, model, status, seconds, size, public_key, created_at, "
                        "queued_at, client_ref) VALUES ('video_x', ?, 'm', 'queued', 1, '64x64', x'00', 0, 0, 'r1')",
                        (video_jobs.owner_of(KEY),))


# --- through a running pool ---


def test_a_reference_is_echoed_everywhere_and_a_start_sent_again_starts_nothing(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool)
        started = start(pool, client_ref="order-7")
        assert started.status_code == 202, started.text
        job = started.json()
        assert job["client_ref"] == "order-7"
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed" and done["client_ref"] == "order-7"
        runs = len(fake(pool).received)

        again = start(pool, client_ref="order-7")
        assert again.status_code == 409, again.text
        said = again.json()
        assert (said["error"], said["reason"], said["video_id"], said["client_ref"]) == \
            ("conflict", "client_ref_in_use", job["id"], "order-7")
        with pool.client() as client:
            listed = client.get("/v1/videos").json()["data"]
            assert [j["id"] for j in listed] == [job["id"]] and listed[0]["client_ref"] == "order-7"
            only = client.get("/v1/videos", params={"client_ref": "order-7"}).json()
            assert [j["id"] for j in only["data"]] == [job["id"]]
            assert client.get("/v1/videos", params={"client_ref": "order-8"}).json()["data"] == []
            bad = client.get("/v1/videos", params={"client_ref": "no spaces"})
            assert (bad.status_code, bad.json()["reason"]) == (400, "invalid_field")
            twice = client.get("/v1/videos?client_ref=a&client_ref=b")
            assert (twice.status_code, twice.json()["reason"]) == (400, "invalid_field")
        time.sleep(0.2)
        assert len(fake(pool).received) == runs, "nothing ran again"
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 1

        # Another key's same reference is its own, and never shows this key's job.
        theirs = start(pool, key=OTHER_KEY, client_ref="order-7")
        assert theirs.status_code == 202 and theirs.json()["id"] != job["id"]
        with pool.client(key=OTHER_KEY) as client:
            found = client.get("/v1/videos", params={"client_ref": "order-7"}).json()["data"]
            assert [j["id"] for j in found] == [theirs.json()["id"]]

        # Removed, the job frees its reference.
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        assert start(pool, client_ref="order-7").status_code == 202


def test_a_bad_reference_is_refused_before_anything_is_written(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        refused = start(pool, client_ref="not/allowed")
        assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"
        assert "client_ref" in refused.json()["detail"]
        with pool.client() as client:
            no_ref = client.post("/v1/videos", json={"model": "clips", "prompt": "a", "client_ref": None})
            assert no_ref.status_code == 202 and no_ref.json()["client_ref"] is None
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 1


def test_a_workloads_path_refuses_a_job_with_a_reference_as_without(monkeypatch):
    with clip_pool(monkeypatch) as pool, pool.client() as client:
        refused = client.post("/w/team/v1/videos", json={"model": "clips", "prompt": "a", "client_ref": "r"})
        assert (refused.status_code, refused.json()["reason"]) == (403, "wrong_workload")
        assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"] == 0


# --- the SDK ---


def test_the_sdk_starts_with_a_reference_finds_it_and_raises_on_one_in_use(monkeypatch):
    with clip_pool(monkeypatch) as pool, PoolClient(base_url=pool.url, api_key=APP_KEY) as client:
        job = client.create_video("clips", "a kite", seconds=1, size="480x832", client_ref="job:1")
        assert job.client_ref == "job:1"
        with pytest.raises(ClientRefInUse) as in_use:
            client.create_video("clips", "a kite", seconds=1, size="480x832", client_ref="job:1")
        assert isinstance(in_use.value, PoolRequestError)
        assert (in_use.value.status_code, in_use.value.video_id, in_use.value.client_ref) == (409, job.id, "job:1")
        assert [j.id for j in client.list_videos(client_ref="job:1")] == [job.id]
        assert client.list_videos(client_ref="job:2") == []
        assert client.video_status(job).client_ref == "job:1"
        assert client.create_video("clips", "a kite", seconds=1, size="480x832").client_ref is None


def test_the_async_sdk_does_the_same(monkeypatch):
    async def run(pool):
        async with AsyncPoolClient(base_url=pool.url, api_key=APP_KEY) as client:
            job = await client.create_video("clips", "a kite", seconds=1, size="480x832", client_ref="a-1")
            assert job.client_ref == "a-1"
            with pytest.raises(ClientRefInUse) as in_use:
                await client.create_video("clips", "a kite", seconds=1, size="480x832", client_ref="a-1")
            assert in_use.value.video_id == job.id
            assert [j.id for j in await client.list_videos(client_ref="a-1")] == [job.id]
            with pytest.raises(ValueError):
                await client.create_video("clips", "a kite", client_ref="a 1")

    with clip_pool(monkeypatch) as pool:
        asyncio.run(run(pool))


@pytest.mark.parametrize("bad", BAD_REFS)
def test_the_sdk_refuses_a_bad_reference_before_anything_is_sent(bad):
    sent: list = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(500))
    with PoolClient(base_url="http://pool.test", api_key="k", transport=transport) as client:
        with pytest.raises(ValueError):
            client.create_video("clips", "a kite", client_ref=bad)
        with pytest.raises(ValueError):
            client.list_videos(client_ref=bad)
    assert sent == []


def test_the_sdk_sends_the_reference_in_the_body_and_the_filter_as_a_query():
    sent: list = []

    def answer(request):
        sent.append(request)
        if request.method == "POST":
            return httpx.Response(202, json={"id": "video_1", "status": "queued", "client_ref": "r"})
        return httpx.Response(200, json={"object": "list", "data": []})

    with PoolClient(base_url="http://pool.test", api_key="k", transport=httpx.MockTransport(answer)) as client:
        assert client.create_video("clips", "a kite", client_ref="r").client_ref == "r"
        client.list_videos(client_ref="r")
        client.list_videos()
    import json

    assert json.loads(sent[0].content)["client_ref"] == "r"
    assert sent[1].url.params["client_ref"] == "r" and "client_ref" not in sent[2].url.params


def test_a_database_from_before_the_reference_is_given_it_and_keeps_its_jobs(tmp_path):
    path = tmp_path / "gpm.sqlite3"
    database = Database(path)
    before = [make(VideoJobs(database)) for _ in range(2)]
    database.close()
    # The file as a pool older than 0.163.0 left it: no column, no index, jobs in the table.
    with sqlite3.connect(path) as raw:
        raw.execute("DROP INDEX video_jobs_client_ref")
        raw.execute("ALTER TABLE video_jobs DROP COLUMN client_ref")
    for _ in range(2):  # opened again, and again: the second changes nothing
        database = Database(path)
        try:
            with sqlite3.connect(path) as raw:
                assert "client_ref" in {r[1] for r in raw.execute("PRAGMA table_info(video_jobs)")}
                index = raw.execute("SELECT sql FROM sqlite_master WHERE name = 'video_jobs_client_ref'").fetchone()
            assert "UNIQUE" in index[0] and "client_ref IS NOT NULL" in index[0]
            jobs_ = VideoJobs(database)
            owner = video_jobs.owner_of(KEY)
            assert {r["id"] for r in jobs_.list_for(owner, 10)} >= set(before)
            assert all(r["client_ref"] is None for r in jobs_.list_for(owner, 10) if r["id"] in before)
            make(jobs_, ref=f"after-{len(jobs_.list_for(owner, 10))}")
        finally:
            database.close()


def test_the_sdk_keeps_to_the_reference_against_a_pool_that_reads_no_filter():
    every = [{"id": "video_1", "status": "queued", "client_ref": None},
             {"id": "video_2", "status": "queued", "client_ref": "r"},
             {"id": "video_3", "status": "queued"}]

    def answer(request):  # a pool older than 0.163.0: the query string is not read
        return httpx.Response(200, json={"object": "list", "data": every})

    with PoolClient(base_url="http://pool.test", api_key="k", transport=httpx.MockTransport(answer)) as client:
        assert [j.id for j in client.list_videos(client_ref="r")] == ["video_2"]
        assert client.list_videos(client_ref="other") == []
        assert len(client.list_videos()) == 3

    async def run():
        async with AsyncPoolClient(base_url="http://pool.test", api_key="k",
                                   transport=httpx.MockTransport(answer)) as client:
            return [j.id for j in await client.list_videos(client_ref="r")]

    assert asyncio.run(run()) == ["video_2"]
