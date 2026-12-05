"""Video as a job (S25 stage 1), its pieces alone: the sealing of a clip to the key that asked for it
(D258), the job table with its atomic claim and its requeue (D257), what a job's request may
carry, and the clip store (D259). A database of their own; no router, no engine."""

from __future__ import annotations

import os
import threading
import time
import types

import pytest
from gpm_server import clip_store, sealing, video_jobs
from gpm_server.config import PoolConfig, VideoJobsConfig
from gpm_server.db import Database
from gpm_server.video_jobs import (
    COMPLETED,
    FAILED,
    IN_PROGRESS,
    QUEUED,
    JobsFull,
    VideoJobs,
    VideoRefused,
)

KEY = "gpma_video_test_key"
OTHER_KEY = "gpma_other_test_key"


# --- sealing (D258) ---


def test_a_clip_sealed_to_a_jobs_public_key_opens_with_the_key_that_started_it_alone():
    job = video_jobs.new_id()
    public = sealing.public_key(KEY, job)
    assert len(public) == 32 and public == sealing.public_key(KEY, job), "derived again, the same"
    sealed = sealing.seal(public, b"the clip itself", job)
    assert b"the clip itself" not in sealed, "what is kept is not the clip"
    assert sealing.open_sealed(KEY, job, sealed) == b"the clip itself"
    with pytest.raises(sealing.Unsealable):
        sealing.open_sealed(OTHER_KEY, job, sealed)
    with pytest.raises(sealing.Unsealable):
        sealing.open_sealed(KEY, video_jobs.new_id(), sealed), "moved to another job's name, it does not open"
    tampered = bytearray(sealed)
    tampered[-1] ^= 1
    with pytest.raises(sealing.Unsealable):
        sealing.open_sealed(KEY, job, bytes(tampered))
    with pytest.raises(sealing.Unsealable):
        sealing.open_sealed(KEY, job, b"GPMS1short")


def test_each_job_has_its_own_key_pair_and_each_seal_its_own_ephemeral_key():
    first, second = video_jobs.new_id(), video_jobs.new_id()
    assert sealing.public_key(KEY, first) != sealing.public_key(KEY, second)
    assert sealing.public_key(KEY, first) != sealing.public_key(OTHER_KEY, first)
    public = sealing.public_key(KEY, first)
    assert sealing.seal(public, b"same", first) != sealing.seal(public, b"same", first)


# --- reading a job's request ---


def settings(**changes):
    return VideoJobsConfig(**changes)


def test_a_json_request_is_read_into_the_tasks_inputs():
    asked = video_jobs.read_request("application/json", b'{"model": "clips", "prompt": "a red kite", "seconds": "2", '
                                    b'"size": "480x832", "seed": 5, "steps": 20, "guidance": 5}', settings())
    assert asked.model == "clips" and asked.seconds == 2 and asked.size == "480x832"
    assert asked.inputs == {"prompt": "a red kite", "width": 480, "height": 832, "frames": 48, "fps": 24,
                            "seed": 5, "steps": 20, "guidance": 5.0}
    assert asked.carries == frozenset()


def test_what_a_request_names_neither_of_is_the_pools_default():
    asked = video_jobs.read_request("application/json", b'{"model": "clips", "prompt": "waves"}', settings())
    assert (asked.seconds, asked.size, asked.inputs["frames"]) == (4, "832x480", 96)


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def test_a_picture_to_bring_to_life_comes_inside_the_request_and_never_by_link():
    import base64

    url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    asked = video_jobs.read_request("application/json", ('{"model": "m", "prompt": "p", "input_reference": "%s"}'
                                                         % url).encode(), settings())
    assert asked.inputs["image"] == base64.b64encode(PNG).decode() and asked.carries == frozenset({"image"})
    with pytest.raises(VideoRefused) as link:
        video_jobs.read_request("application/json", b'{"model": "m", "prompt": "p", "input_reference": '
                                b'"https://pictures.example/a.png"}', settings())
    assert link.value.reason == "media_not_inline"
    with pytest.raises(VideoRefused) as not_a_picture:
        video_jobs.read_request("application/json", ('{"model": "m", "prompt": "p", "input_reference": "%s"}' % (
            "data:image/png;base64," + base64.b64encode(b"GIF89a....").decode())).encode(), settings())
    assert not_a_picture.value.reason == "invalid_field"


@pytest.mark.parametrize("body, reason", [
    (b'{"model": "m"}', "invalid_field"),                                         # no prompt
    (b'{"model": "m", "prompt": "  "}', "invalid_field"),
    (b'{"prompt": "p"}', "model_missing"),
    (b'[1, 2]', "model_missing"),
    (b'{"model": "m", "prompt": "p", "seconds": 11}', "invalid_field"),            # over max_seconds
    (b'{"model": "m", "prompt": "p", "seconds": 0}', "invalid_field"),
    (b'{"model": "m", "prompt": "p", "seconds": true}', "invalid_field"),
    ('{"model": "m", "prompt": "p", "seconds": "²"}'.encode(), "invalid_field"),  # a digit, not a number
    ('{"model": "m", "prompt": "p", "seconds": "٤"}'.encode(), "invalid_field"),  # a digit, not ASCII
    (('{"model": "m", "prompt": "p", "seed": "' + "1" * 5000 + '"}').encode(), "invalid_field"),  # past int's own
    (b'{"model": "m", "prompt": "p", "size": "500x480"}', "invalid_field"),        # not a multiple of 16
    (b'{"model": "m", "prompt": "p", "size": "4096x480"}', "invalid_field"),       # over max_side
    (b'{"model": "m", "prompt": "p", "size": "big"}', "invalid_field"),
    (b'{"model": "m", "prompt": "p", "seed": -1}', "invalid_field"),
    (b'{"model": "m", "prompt": "p", "steps": 1000}', "invalid_field"),
    (b'{"model": "m", "prompt": "p", "prompt": "q"}', "ambiguous_field"),
    (b'{"model": "m", "prompt": "p", "Prompt": "q"}', "ambiguous_field"),
    (b'{"model": "m", "prompt": "p", "style": "vivid"}', "unsupported_feature"),
])
def test_a_request_outside_the_pools_bounds_is_refused_by_name(body, reason):
    with pytest.raises(VideoRefused) as refused:
        video_jobs.read_request("application/json", body, settings())
    assert refused.value.reason == reason and refused.value.status == 400


def test_frames_past_the_pools_most_are_refused_and_drops_are_said():
    with pytest.raises(VideoRefused, match="frames"):
        video_jobs.read_request("application/json", b'{"model": "m", "prompt": "p", "seconds": 10}',
                                settings(max_frames=200))
    asked = video_jobs.read_request("application/json", b'{"model": "m", "prompt": "p", "style": "vivid"}', settings(),
                                    lenient=True)
    assert asked.dropped == ("style",) and "style" not in asked.inputs


def form(*parts):
    boundary = "b0undary"
    body = b""
    for name, value, filename in parts:
        disposition = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
        body += f"--{boundary}\r\nContent-Disposition: {disposition}\r\n".encode()
        body += (b"Content-Type: image/png\r\n" if filename else b"") + b"\r\n" + value + b"\r\n"
    return f"multipart/form-data; boundary={boundary}", body + f"--{boundary}--\r\n".encode()


def test_a_form_as_openais_own_client_sends_one_is_read_its_picture_a_file():
    import base64

    content_type, body = form(("model", b"clips", None), ("prompt", b"a kite", None), ("seconds", b"1", None),
                              ("input_reference", PNG, "kite.png"))
    asked = video_jobs.read_request(content_type, body, settings())
    assert asked.inputs["image"] == base64.b64encode(PNG).decode() and asked.inputs["frames"] == 24
    content_type, body = form(("model", b"clips", None), ("prompt", PNG, "p.png"))
    with pytest.raises(VideoRefused) as file_prompt:
        video_jobs.read_request(content_type, body, settings())
    assert file_prompt.value.reason == "bad_upload"


def test_the_pools_settings_hold_their_own_defaults_within_their_limits():
    with pytest.raises(ValueError):
        VideoJobsConfig(default_size="1000x480")
    with pytest.raises(ValueError):
        VideoJobsConfig(default_seconds=10, max_frames=100)
    with pytest.raises(ValueError):
        VideoJobsConfig(keep_s=2 * 86400), "kept 24 hours at most (owner)"


# --- the job table (D257) ---


@pytest.fixture
def jobs(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        yield VideoJobs(database)
    finally:
        database.close()


def start(jobs, key=KEY, settings_=None, **asked):
    job_id = video_jobs.new_id()
    request = video_jobs.read_request("application/json", b'{"model": "clips", "prompt": "a kite"}', settings())
    jobs.create(job_id, video_jobs.owner_of(key), None, request, sealing.public_key(key, job_id),
                settings_ or settings(), **asked)
    return job_id


def test_a_job_is_its_keys_alone(jobs):
    job = start(jobs)
    assert jobs.get_for(video_jobs.owner_of(KEY), job)["status"] == QUEUED
    assert jobs.get_for(video_jobs.owner_of(OTHER_KEY), job) is None
    assert jobs.list_for(video_jobs.owner_of(OTHER_KEY), 10) == []
    assert not jobs.delete_for(video_jobs.owner_of(OTHER_KEY), job)
    assert jobs.delete_for(video_jobs.owner_of(KEY), job)


def test_a_job_is_claimed_once_whichever_runner_asks_first(jobs):
    job = start(jobs)
    found: list = []
    barrier = threading.Barrier(8)

    def claim(router):
        barrier.wait()
        found.append(jobs.claim(router))

    threads = [threading.Thread(target=claim, args=(f"router-{n}",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    claimed = [row for row in found if row is not None]
    assert len(claimed) == 1 and claimed[0]["id"] == job
    assert jobs.claim("router-late") is None


def test_the_keys_limits_are_counted_and_written_in_one_step(jobs):
    limited = settings(max_jobs_per_key=2)
    start(jobs, settings_=limited)
    start(jobs, settings_=limited)
    with pytest.raises(JobsFull) as full:
        start(jobs, settings_=limited)
    assert full.value.limit == "jobs_per_key"
    start(jobs, key=OTHER_KEY, settings_=limited)  # another key's own


def finish(jobs, job, router="router-a", size=100):
    jobs.claim(router)
    assert jobs.dispatched(job, router, "mac", "clipper")
    assert jobs.complete(job, router, size, "video/mp4", settings(), lambda: None) == "kept"


def test_kept_clips_count_against_the_key_and_a_full_store_refuses_new_jobs(jobs):
    finish(jobs, start(jobs))
    with pytest.raises(JobsFull) as clips:
        start(jobs, settings_=settings(max_clips_per_key=1))
    assert clips.value.limit == "clips_per_key"
    with pytest.raises(JobsFull) as store:
        start(jobs, key=OTHER_KEY, settings_=settings(store_max_mb=0.0001))
    assert store.value.limit == "store"
    assert jobs.stored_bytes() == 100


def sent(jobs, job):
    """What the app sent, as the table keeps it: never in what an app's reads take."""
    return jobs.db.query("SELECT request FROM video_jobs WHERE id = ?", (job,))[0]["request"]


def test_an_apps_reads_never_carry_what_it_sent(jobs):
    job = start(jobs)
    assert "request" not in jobs.get_for(video_jobs.owner_of(KEY), job)
    assert all("request" not in row for row in jobs.list_for(video_jobs.owner_of(KEY), 10))
    assert "a kite" in sent(jobs, job), "kept for the runner that claims it"
    assert "a kite" in jobs.claim("r")["request"]


def test_a_finished_job_lets_go_of_what_the_app_sent_and_is_kept_its_time(jobs):
    job = start(jobs)
    before = time.time()
    finish(jobs, job)
    row = jobs.get_for(video_jobs.owner_of(KEY), job)
    assert row["status"] == COMPLETED and sent(jobs, job) is None and row["claimed_by"] is None
    assert before + 86400 - 1 <= row["expires_at"] <= time.time() + 86400
    assert jobs.get_for(video_jobs.owner_of(KEY), job, now=row["expires_at"] + 1) is None, "past its time, gone"
    assert jobs.expire(settings(), now=row["expires_at"] + 1) == [job]
    assert jobs.kept_ids() == set()


def test_a_job_whose_store_filled_meanwhile_fails_and_keeps_nothing(jobs):
    job = start(jobs)
    jobs.claim("r")
    jobs.dispatched(job, "r", "mac", "clipper")
    kept: list = []
    assert jobs.complete(job, "r", 10**9, "video/mp4", settings(store_max_mb=1), lambda: kept.append(1)) == "store_full"
    assert not kept and jobs.get_for(video_jobs.owner_of(KEY), job)["error_code"] == "store_full"


def test_a_job_lost_with_its_host_is_queued_again_then_failed_naming_why(jobs):
    job = start(jobs)
    limited = settings(max_attempts=2)
    for attempt in (1, 2):
        assert jobs.claim("r")["id"] == job
        assert jobs.dispatched(job, "r", "mac", "clipper")
        left = jobs.lost(job, "r", "the connection was cut", limited, not_before=0)
        assert left == (QUEUED if attempt == 1 else FAILED)
    row = jobs.get_for(video_jobs.owner_of(KEY), job)
    assert row["error_code"] == "host_lost" and "2 times" in row["error_message"] and "cut" in row["error_message"]
    assert row["attempts"] == 2 and sent(jobs, job) is None
    assert "router" in row["error_message"], "a router's restart is not blamed on the machine alone"


def test_a_job_taken_from_its_runner_is_never_written_over_by_it(jobs):
    job = start(jobs)
    jobs.claim("r")
    jobs.dispatched(job, "r", "mac", "clipper")
    jobs.delete_for(video_jobs.owner_of(KEY), job)
    assert not jobs.progressed(job, "r", 50)
    assert jobs.complete(job, "r", 1, "video/mp4", settings(), lambda: None) == "gone"
    assert jobs.lost(job, "r", "x", settings(), 0) is None
    assert jobs.beat("r") == set()


def test_a_quiet_runners_jobs_are_queued_again_and_one_only_claimed_goes_back_untried(jobs):
    running, claimed = start(jobs), start(jobs)
    jobs.claim("dead")
    jobs.dispatched(running, "dead", "mac", "clipper")
    jobs.claim("dead")
    now = time.time()
    assert jobs.recover(settings(), stale_s=30, now=now) == [], "alive within its time"
    assert sorted(jobs.recover(settings(), stale_s=30, now=now + 31)) == sorted([running, claimed])
    first = jobs.get_for(video_jobs.owner_of(KEY), running)
    second = jobs.get_for(video_jobs.owner_of(KEY), claimed)
    assert (first["status"], first["attempts"], first["claimed_by"]) == (QUEUED, 1, None)
    assert (second["status"], second["attempts"], second["claimed_by"]) == (QUEUED, 0, None)


def test_a_router_that_stops_gives_its_jobs_back_at_once(jobs):
    job = start(jobs)
    jobs.claim("r")
    jobs.dispatched(job, "r", "mac", "clipper")
    assert jobs.get_for(video_jobs.owner_of(KEY), job)["status"] == IN_PROGRESS
    assert jobs.abandon("r", settings()) == 1
    assert jobs.claim("next")["id"] == job


def test_a_job_that_waited_too_long_for_a_machine_fails_no_capacity(jobs):
    job = start(jobs)
    jobs.expire(settings(max_queued_s=60), now=time.time() + 61)
    row = jobs.get_for(video_jobs.owner_of(KEY), job)
    assert row["status"] == FAILED and row["error_code"] == "no_capacity"


def test_the_operator_sees_jobs_and_storage_never_content(jobs):
    finish(jobs, start(jobs))
    start(jobs)
    listed = jobs.all()
    assert len(listed) == 2
    for row in listed:
        assert not {"request", "public_key", "owner"} & set(row), "no prompt, picture, key or owner"


def test_the_operator_sees_an_engines_failure_by_its_code_not_its_words(jobs):
    said, lost = start(jobs), start(jobs)
    for job, code, words in ((said, "engine_failed", "could not draw: a kite over the sea"),
                             (lost, "deadline", "the clip was not made within 60 s")):
        jobs.claim("r")
        jobs.dispatched(job, "r", "mac", "clipper")
        jobs.fail(job, "r", code, words, settings())
    shown = {row["id"]: row for row in jobs.all()}
    assert shown[said]["error_code"] == "engine_failed" and shown[said]["error_message"] is None
    assert "60 s" in shown[lost]["error_message"], "the pool's own words are shown"
    assert "kite" in jobs.get_for(video_jobs.owner_of(KEY), said)["error_message"], "its app sees them"


def test_a_job_queued_again_waits_its_whole_time_again_before_it_fails_no_capacity(jobs):
    job = start(jobs, now=time.time() - 3600)
    jobs.claim("r")
    jobs.dispatched(job, "r", "mac", "clipper")
    jobs.lost(job, "r", "the connection was cut", settings(), not_before=0)
    jobs.expire(settings(max_queued_s=60))
    assert jobs.get_for(video_jobs.owner_of(KEY), job)["status"] == QUEUED, "an hour old, but queued again just now"
    jobs.expire(settings(max_queued_s=60), now=time.time() + 61)
    assert jobs.get_for(video_jobs.owner_of(KEY), job)["error_code"] == "no_capacity"


def test_jobs_whose_run_broke_off_are_given_back_and_only_where_still_held(jobs):
    running, claimed, elsewhere = start(jobs), start(jobs), start(jobs)
    jobs.claim("r")
    jobs.dispatched(running, "r", "mac", "clipper")
    jobs.claim("r")
    jobs.claim("other")
    assert jobs.give_back({running, claimed, elsewhere}, "r", settings(), not_before=0) == 2
    first = jobs.get_for(video_jobs.owner_of(KEY), running)
    second = jobs.get_for(video_jobs.owner_of(KEY), claimed)
    assert (first["status"], first["attempts"], first["claimed_by"]) == (QUEUED, 1, None)
    assert (second["status"], second["attempts"], second["claimed_by"]) == (QUEUED, 0, None)
    assert jobs.get_for(video_jobs.owner_of(KEY), elsewhere)["claimed_by"] == "other", "another router's, untouched"
    assert jobs.give_back({running}, "r", settings(), not_before=0) == 0, "no longer held"


# --- the clip store (D259) ---


def test_the_store_keeps_only_its_own_files_owner_only_and_sweeps_what_no_job_keeps(tmp_path):
    store = clip_store.ClipStore(tmp_path / "clips")
    kept, orphan = video_jobs.new_id(), video_jobs.new_id()
    for job in (kept, orphan):
        store.commit(store.stage(job, b"sealed bytes"), job)
    (store.own / "notes.txt").write_text("the operator's")
    if os.name != "nt":
        assert oct(store.own.stat().st_mode & 0o777) == "0o700"
        assert oct(store.path(kept).stat().st_mode & 0o777) == "0o600"
    assert store.sweep([kept, orphan]) == 0, "just written: given time"
    assert store.sweep([kept], now=time.time() + 601) == 1
    assert store.read(kept) == b"sealed bytes" and store.read(orphan) is None
    assert (store.own / "notes.txt").exists(), "nothing but its own files is removed"
    with pytest.raises(ValueError):
        store.path("../../etc/passwd")


def test_the_store_is_beside_the_database_unless_the_configuration_names_another(tmp_path):
    config = PoolConfig.model_validate({"pool": {"name": "t", "model_set": ["m"]}, "auth": {"app_keys": ["k"]},
                                        "hosts": [{"id": "h", "kind": "local",
                                                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}]})
    assert clip_store.of(config, tmp_path / "gpm.sqlite3").directory == tmp_path / "video-clips"
    named = types.SimpleNamespace(pool=types.SimpleNamespace(videos=types.SimpleNamespace(directory=str(tmp_path / "x"))))
    assert clip_store.of(named, tmp_path / "gpm.sqlite3").directory == tmp_path / "x"
