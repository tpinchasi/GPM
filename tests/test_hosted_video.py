"""A clip made by a hosted API (S25 stage 6, D340): a `/v1/videos` job for a model a
`gemini-api` host serves is started as a background operation of Google's Interactions API, read
by its name off the request path holding no worker, its clip sealed and kept as a machine's is —
held at its worst case and charged its clip's own seconds — and what the provider refuses, fails or
loses is said in words. Through the real router and supervisor, against a fake Gemini: no account,
no network.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import struct
import time
import types
import zlib
from typing import Any

import pytest
from fakes.fake_gemini_api import KEY, FakeGeminiApi, mp4
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import hosted_video, translate_gemini_video, video_jobs
from gpm_server.config import PoolConfig, Price
from gpm_server.router import budgets as budgets_module
from gpm_server.router import hosted_videos
from gpm_server.router import videos as videos_module

RATES = {360: 0.0232, 720: 0.0695, 1080: 0.1043}
PRICE = {"input": 1.5, "output": 9.0, "video_per_second": RATES}
CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "gem-clip": {"variants": [{"tag": "models/gemini-clip", "engine": "gemini-api", "serves": ["video"],
                               "price": PRICE}]},
}


def cost_of(seconds, rate=RATES[720]):
    """What the fake's clip is charged: its seconds at its size's rate, 50 tokens in, and 300 of
    thinking and 20 of words out."""
    return seconds * rate + (50 * 1.5 + 320 * 9.0) / 1e6


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(hosted_videos, "PROVIDER_POLL_S", 0.05)
    monkeypatch.setattr(hosted_videos, "RETRY_AFTER_BUSY_S", 0.1)
    monkeypatch.setattr(hosted_videos, "RETRY_AFTER_NO_HOST_S", 0.1)
    monkeypatch.setattr(hosted_videos, "RETRY_AFTER_FAULT_S", 0.05)


@pytest.fixture
def gemini():
    loop = BackgroundLoop()
    fake = FakeGeminiApi(models=("models/gemini-chat", "models/gemini-clip"))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def clip_pool(monkeypatch, url, budget=None, bursts=True, **videos):
    monkeypatch.setenv("TEST_GEMINI_KEY", KEY)
    settings = {"videos": {"poll_s": 0.05, "hosted_requests_per_minute": 6000, **videos}}
    if bursts:
        settings["bursts"] = {"hosted": {"after_s": 30, "budget": budget or {"per_day": 5.0}}}
    pool = pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=list(CATALOG), catalog=CATALOG,
        extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 2, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1beta", "bearer_env": "TEST_GEMINI_KEY"}}],
        pool_settings=settings,
    )
    return pool


def start(pool, headers=None, **fields):
    body = {"model": "gem-clip", "prompt": "a red kite over the sea", "seconds": "4", **fields}
    with pool.client() as client:
        return client.post("/v1/videos", json=body, headers=headers or {})


def wait_for(pool, job_id, statuses=("completed", "failed"), timeout=15.0):
    deadline = time.monotonic() + timeout
    with pool.client() as client:
        while True:
            said = client.get(f"/v1/videos/{job_id}").json()
            if said.get("status") in statuses or time.monotonic() > deadline:
                return said
            time.sleep(0.03)


def until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("never happened")
        time.sleep(0.02)


def row(pool, job_id):
    return dict(pool.database.query("SELECT * FROM video_jobs WHERE id = ?", (job_id,))[0])


def row_or_none(pool, job_id):
    rows = pool.database.query("SELECT * FROM video_jobs WHERE id = ?", (job_id,))
    return dict(rows[0]) if rows else None


def starts(fake):
    return [s for s in fake.video_seen if s["method"] == "POST" and s["path"].endswith("/interactions")]


def logged(pool, job_id):
    return [r for r in pool.request_log(50) if r["request_id"] == job_id]


def held(pool):
    day, _ = budgets_module.day_and_month()
    return pool.state.budgets._held.get((None, None, day), 0.0)


def png_header(width=64, height=64) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b""))


def data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


# --- the whole way ---


def test_a_clip_is_started_at_the_provider_read_by_its_name_kept_and_charged_its_own_seconds(monkeypatch, gemini):
    fake, url = gemini
    fake.reads_to_make = 3
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        started = start(pool)
        assert started.status_code == 202, started.text
        job = started.json()
        assert (job["model"], job["seconds"], job["size"]) == ("gem-clip", "4", "1280x720"), \
            "the provider's own default size where the job names none"
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed", done
        with pool.client() as client:
            clip = client.get(f"/v1/videos/{job['id']}/content")
        assert clip.status_code == 200 and clip.content == mp4(4)
        assert clip.headers["content-type"] == "video/mp4" and clip.headers["x-gpm-host"] == "gemini"
        sent = starts(fake)
        assert len(sent) == 1, "started once"
        assert sent[0]["headers"]["x-goog-api-key"] == KEY and "authorization" not in sent[0]["headers"]
        assert sent[0]["body"] == {
            "model": "gemini-clip", "input": "a red kite over the sea", "background": True, "store": True,
            "response_format": {"type": "video", "aspect_ratio": "16:9", "resolution": "720p", "duration": "4s"}}
        reads = [s for s in fake.video_seen if s["method"] == "GET"]
        assert len(reads) == 3 and all(s["path"] == "/v1beta/interactions/v1_op1" for s in reads)
        until(lambda: fake.operations["v1_op1"].get("deleted"))
        assert video_jobs.VideoJobs(pool.database).get_for(video_jobs.owner_of(APP_KEY), job["id"])["attempts"] == 1
        until(lambda: logged(pool, job["id"]))
        entry = logged(pool, job["id"])[0]
        assert (entry["outcome"], entry["kind"], entry["host_id"], entry["model_served"]) == \
            ("ok", "video", "gemini", "models/gemini-clip")
        assert entry["cost_usd"] == pytest.approx(cost_of(4))
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it
        assert pool.state.budgets.left(None, {"per_day": 5.0})["spent_today_usd"] == pytest.approx(cost_of(4), abs=1e-6)


def test_no_worker_is_held_while_the_provider_makes_it_and_the_worst_case_is(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool, size="1920x1080").json()
        wait_for(pool, job["id"], statuses=("in_progress",))
        until(lambda: any(s["method"] == "GET" for s in fake.video_seen))
        assert all(h.busy == 0 for h in pool.state.hosts), "the worker was held only to start it"
        price = Price.model_validate(PRICE)
        worst = hosted_video.worst_case(price, 4, "1920x1080", "a red kite over the sea", 0)
        assert worst.clip == pytest.approx(4 * RATES[1080])
        assert held(pool) == pytest.approx(worst.total)
        stored = row(pool, job["id"])
        assert stored["provider_job"] == "v1_op1" and stored["held_usd"] == pytest.approx(worst.total)
        assert starts(fake)[0]["body"]["response_format"]["resolution"] == "1080p"


def test_a_picture_to_start_from_and_reference_pictures_are_sent_as_the_provider_takes_them(monkeypatch, gemini):
    fake, url = gemini
    png = png_header()
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        with pool.client() as client:
            started = client.post("/v1/videos", data={"model": "gem-clip", "prompt": "the kite flies", "seconds": "3",
                                                      "size": "720x1280"},
                                  files={"input_reference": ("kite.png", png, "image/png")})
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        body = starts(fake)[-1]["body"]
        assert body["input"] == [{"type": "image", "data": base64.b64encode(png).decode(), "mime_type": "image/png"},
                                 {"type": "text", "text": "the kite flies"}]
        assert body["generation_config"] == {"video_config": {"task": "image_to_video"}}
        assert body["response_format"]["aspect_ratio"] == "9:16" and body["response_format"]["duration"] == "3s"
        references = start(pool, reference_images=[data_url(png), data_url(png_header(32, 32))])
        assert references.status_code == 202, references.text
        assert wait_for(pool, references.json()["id"])["status"] == "completed"
        body = starts(fake)[-1]["body"]
        assert [item["type"] for item in body["input"]] == ["image", "image", "text"]
        assert body["generation_config"] == {"video_config": {"task": "reference_to_video"}}


# --- refused before any call ---


@pytest.mark.parametrize("fields,reason,said", [
    ({"seed": 3}, "unsupported_feature", "`seed`"),
    ({"negative_prompt": "rain"}, "unsupported_feature", "`negative_prompt`"),
    ({"size": "832x480"}, "invalid_field", "640x360"),
    ({"size": "3840x2160"}, "invalid_field", "1920x1080"),
    ({"seconds": "2"}, "invalid_field", "from 3 to 10"),
    ({"seconds": "12"}, "invalid_field", "from 3 to 10"),
])
def test_what_the_provider_cannot_make_is_refused_before_any_call(monkeypatch, gemini, fields, reason, said):
    fake, url = gemini
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        refused = start(pool, **fields)
        assert refused.status_code == 400, refused.text
        assert refused.json()["reason"] == reason and said in refused.json()["detail"]
        assert fake.video_seen == [] and pool.database.query("SELECT id FROM video_jobs") == []


def test_a_field_the_provider_takes_none_of_is_dropped_where_the_app_says(monkeypatch, gemini):
    fake, url = gemini
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        started = start(pool, headers={"X-GPM-Unsupported": "drop"}, seed=3, negative_prompt="rain")
        assert started.status_code == 202, started.text
        assert started.headers["x-gpm-dropped"] == "negative_prompt; seed"
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        assert "generation_config" not in starts(fake)[-1]["body"]


def test_a_speech_track_is_refused_for_a_hosted_model_and_never_dropped(monkeypatch, gemini):
    """A hosted API takes no speech track (D337, D340): one sent is refused by name, even where the
    app allows drops — a talking clip is never quietly made silent."""
    fake, url = gemini
    track = "data:audio/wav;base64," + base64.b64encode(b"RIFF").decode()
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        for headers in ({}, {"X-GPM-Unsupported": "drop"}):
            refused = start(pool, headers=headers, input_audio=track, consent=True)
            assert refused.status_code == 400, refused.text
            assert refused.json()["reason"] == "input_not_accepted" and "speech track" in refused.json()["detail"]
        assert fake.video_seen == [] and pool.database.query("SELECT id FROM video_jobs") == []


def test_a_picture_with_reference_pictures_or_a_size_it_does_not_price_is_refused(monkeypatch, gemini):
    fake, url = gemini
    png = png_header()
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        both = start(pool, input_reference=data_url(png), reference_images=[data_url(png)])
        assert both.status_code == 400 and "not both" in both.json()["detail"]
        pool.state.config.catalog["gem-clip"].variants[0].price.video_per_second = {720: 0.0695}
        unpriced = start(pool, size="640x360")
        assert unpriced.status_code == 400 and "video_per_second" in unpriced.json()["detail"]
        assert fake.video_seen == []


def test_no_hosted_budget_or_a_clip_past_its_per_request_is_refused_as_no_allowed_source(monkeypatch, gemini):
    fake, url = gemini
    with clip_pool(monkeypatch, url, bursts=False) as pool:
        pool.reprobe()
        refused = start(pool)
        assert refused.status_code == 503 and refused.json()["reason"] == "no_allowed_source"
        assert "pool.bursts.hosted" in refused.json()["detail"]
    with clip_pool(monkeypatch, url, budget={"per_day": 5.0, "per_request": 0.2}) as pool:
        pool.reprobe()
        refused = start(pool, seconds="4")
        assert refused.status_code == 503 and "per_request" in refused.json()["detail"]
        assert start(pool, seconds="3", size="640x360").status_code == 202, "a clip within it is taken"
    assert len(starts(fake)) <= 1


# --- what the provider says ---


@pytest.mark.parametrize("behaviour", ["no_access", "free_tier", "later_free_tier"])
def test_a_key_that_may_not_use_the_model_fails_the_job_in_words_and_says_it_once(monkeypatch, gemini, behaviour):
    fake, url = gemini
    fake.video_behaviour = [behaviour]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        first, second = start(pool).json(), start(pool).json()
        for job in (first, second):
            failed = wait_for(pool, job["id"])
            assert failed["status"] == "failed" and failed["error"]["code"] == "no_access", failed
            assert "may not use 'models/gemini-clip'" in failed["error"]["message"]
        events = pool.database.query("SELECT * FROM events WHERE kind = ?", (hosted_videos.NO_ACCESS_EVENT,))
        assert len(events) == 1 and events[0]["host_id"] == "gemini", "said once, not per job"
        said = events[0]["summary"] + failed["error"]["message"]
        assert "may not use models/gemini-clip" in events[0]["summary"]
        assert "Quota exceeded" not in said and "does not have access" not in said, \
            "in the pool's words, with at most the provider's code (D259 (4))"
        assert ("permission_denied" if behaviour == "no_access" else "quota_exceeded" if behaviour == "free_tier"
                else "resource_exhausted") in said
        until(lambda: len(logged(pool, first["id"])) == 1)
        assert logged(pool, first["id"])[0]["cost_usd"] == 0.0, "nothing was made, nothing charged"
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


@pytest.mark.parametrize("behaviour", ["busy", "later_busy"])
def test_a_busy_provider_puts_the_job_back_untried_and_it_is_made_later(monkeypatch, gemini, behaviour):
    fake, url = gemini
    fake.video_behaviour = [behaviour, "ok"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert len(starts(fake)) == 2
        assert row(pool, job["id"])["attempts"] == 1, "the busy start was not an attempt"
        assert all(h.cooling_until == 0 for h in pool.state.hosts if h.host_id == "gemini"), \
            "a clip model's limit does not cool the host's chat"


def test_a_provider_out_of_money_takes_its_host_out_and_the_job_waits(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["out_of_funds"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: any(h.out_of_funds for h in pool.state.hosts if h.host_id == "gemini"))
        time.sleep(0.3)
        assert wait_for(pool, job["id"], statuses=("never",), timeout=0)["status"] == "queued"
        assert len(starts(fake)) == 1, "never started again while its host is out of money"


def test_a_start_the_provider_refuses_fails_the_job_in_its_words_at_no_charge(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["bad"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["error"]["code"] == "engine_refused" and "not one this model takes" in failed["error"]["message"]
        until(lambda: logged(pool, job["id"]))
        assert logged(pool, job["id"])[0]["cost_usd"] == 0.0


def test_a_clip_the_provider_blocks_fails_content_refused_and_is_charged_as_held_where_it_says_no_usage(
        monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["later_unsafe", "ok"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["error"]["code"] == "content_refused" and "blocked" in failed["error"]["message"]
        assert "content grounds" in failed["error"]["message"]
        time.sleep(0.3)
        assert len(starts(fake)) == 1 and row(pool, job["id"])["attempts"] == 1, "final: never started again (D383)"
        host = next(h for h in pool.state.hosts if h.host_id == "gemini")
        assert host.out_of_funds is None and host.cooling_until <= time.monotonic(), "nothing held against the host"
        until(lambda: logged(pool, job["id"]))
        worst = hosted_video.worst_case(Price.model_validate(PRICE), 4, "1280x720", "a red kite over the sea", 0)
        assert logged(pool, job["id"])[0]["cost_usd"] == pytest.approx(worst.total)
        until(lambda: fake.operations["v1_op1"].get("deleted"))


def test_a_start_the_provider_refuses_on_content_grounds_fails_content_refused_never_started_again(monkeypatch,
                                                                                                    gemini):
    fake, url = gemini
    fake.video_behaviour = ["unsafe", "ok"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "content_refused"
        assert "blocked by a content policy" in failed["error"]["message"] and failed["cost_usd"] == 0.0
        time.sleep(0.3)
        assert len(starts(fake)) == 1 and row(pool, job["id"])["attempts"] == 1, "final: never started again (D383)"
        assert "content_refused" in video_jobs.ENGINE_WORDS, "the operator sees its code, never the provider's words"


def test_the_interactions_apis_blocked_codes_that_name_a_policy_are_content_refusals():
    failure = translate_gemini_video.failure
    for code in ("safety", "content_blocked", "prohibited_content", "image_safety", "spii", "blocklist",
                 "recitation", "image_recitation", "image_prohibited_content"):
        assert failure(((code, "no"),)) == hosted_video.CONTENT_REFUSED, code
    for code in ("image_other", "language", "no_image", "invalid_request"):
        assert failure(((code, "no"),)) == hosted_video.REFUSED, code
    assert translate_gemini_video.refusal(400, b'{"error": {"code": "content_blocked", "message": "no"}}', "request") \
        == hosted_video.CONTENT_REFUSED


def test_a_hosted_clip_takes_up_to_its_apis_six_reference_pictures_and_seven_are_refused(monkeypatch, gemini):
    """D385: the pool's parse-time bound is the most any engine takes, so Gemini's 6 are carried."""
    fake, url = gemini
    png = png_header()
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        six = start(pool, reference_images=[data_url(png)] * 6)
        assert six.status_code == 202, six.text
        assert wait_for(pool, six.json()["id"])["status"] == "completed"
        assert [item["type"] for item in starts(fake)[-1]["body"]["input"]] == ["image"] * 6 + ["text"]
        seven = start(pool, reference_images=[data_url(png)] * 7)
        assert seven.status_code == 400 and seven.json()["reason"] == "invalid_field"
        assert len(starts(fake)) == 1


def test_an_operation_the_provider_failed_by_its_own_fault_is_made_again(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["later_server", "ok"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert row(pool, job["id"])["attempts"] == 2 and len(starts(fake)) == 2


@pytest.mark.parametrize("behaviour", ["server", "server_made", "gateway", "unavailable"])
def test_a_start_answered_5xx_is_never_sent_again_and_is_charged_as_held(monkeypatch, gemini, behaviour):
    fake, url = gemini
    fake.video_behaviour = [behaviour, "ok"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["error"]["code"] == "provider_lost", failed
        assert "not started again" in failed["error"]["message"]
        time.sleep(0.3)
        assert len(starts(fake)) == 1, "it may have been started: never sent again"
        assert len(fake.operations) == (1 if behaviour == "server_made" else 0)
        until(lambda: logged(pool, job["id"]))
        assert [r["cost_usd"] for r in logged(pool, job["id"])] == [pytest.approx(worst_total())]


def test_a_clip_named_only_by_an_address_is_not_fetched_from_it(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["addressed"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["error"]["code"] == "bad_output"
        assert not any("example.invalid" in s["path"] for s in fake.video_seen)


# --- removed, past its time, and taken over ---


def test_removing_a_job_cancels_and_removes_it_at_the_provider_and_charges_its_hold(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")  # named: the provider has it
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        until(lambda: fake.operations["v1_op1"].get("deleted"))
        assert fake.operations["v1_op1"]["status"] == "cancelled"
        until(lambda: logged(pool, job["id"]))
        entry = logged(pool, job["id"])[0]
        assert (entry["outcome"], entry["reason"]) == ("cancelled", "job_removed")
        assert entry["cost_usd"] == pytest.approx(worst_total())
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def worst_total():
    """What a 4 s 720p job of the test's prompt is held at."""
    return hosted_video.worst_case(Price.model_validate(PRICE), 4, "1280x720", "a red kite over the sea", 0).total


def test_a_clip_past_its_run_limit_is_stopped_at_the_provider_and_fails(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url, max_run_s=0.5) as pool:
        pool.reprobe()
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["error"]["code"] == "deadline"
        until(lambda: fake.operations["v1_op1"]["status"] == "cancelled")  # cancelled there after it failed here
        until(lambda: fake.operations["v1_op1"].get("deleted"))
        assert len(starts(fake)) == 1, "not started again"


def test_a_router_that_stops_leaves_the_clip_being_made_and_the_next_reads_it_by_its_name(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        runner = pool.app.state.videos
        pool.loop.run(runner.aclose())  # what the router's shutdown does
        left = row(pool, job["id"])
        assert (left["status"], left["claimed_by"], left["provider_job"], left["attempts"]) == \
            ("in_progress", None, "v1_op1", 1), "left being made, its name kept, not counted as lost"
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it
        stopped = [r for r in logged(pool, job["id"]) if r["reason"] == "router_stopped"]
        assert stopped and stopped[0]["cost_usd"] == 0.0
        fake.operations["v1_op1"]["what"] = "ok"
        # The same router's runner, still looking, takes it over — as the next router would.
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert len(starts(fake)) == 1, "read by its name, never started again"
        assert row(pool, job["id"])["attempts"] == 1
        until(lambda: any(r["outcome"] == "ok" for r in logged(pool, job["id"])))
        ok = [r for r in logged(pool, job["id"]) if r["outcome"] == "ok"][0]
        assert ok["cost_usd"] == pytest.approx(cost_of(4))
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def test_a_quiet_routers_hosted_job_is_taken_over_not_lost(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0)
    assert jobs.claim("router-a", now=100.0)["id"] == "video_a"
    assert jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    assert jobs.named("video_a", "router-a", "v1_x")
    assert jobs.recover(settings, stale_s=30.0, now=200.0) == ["video_a"]
    taken = jobs.claim("router-b", now=200.0)
    assert taken["id"] == "video_a" and taken["status"] == "in_progress" and taken["provider_job"] == "v1_x"
    assert taken["attempts"] == 1 and taken["held_usd"] == 0.5 and taken["provider_at"] == 101.0
    busy = video_jobs.Charge(0.0, "redispatched", "provider_busy")
    assert jobs.started_over("video_a", "router-b", "busy", not_before=300.0, charge=busy)
    again = dict(db.query("SELECT * FROM video_jobs WHERE id = 'video_a'")[0])
    assert (again["status"], again["attempts"], again["provider_job"], again["queued_at"]) == ("queued", 0, None, 100.0)
    assert busy.charged == 0.0, "its provider made nothing: charged nothing, once"
    # Started again and given back with no charge said: a started operation is never ended uncharged.
    assert jobs.claim("router-b", now=400.0)["id"] == "video_a"
    assert jobs.starting("video_a", "router-b", "gemini", "models/gemini-clip", 0.5, now=401.0)
    assert jobs.started_over("video_a", "router-b", "busy", not_before=500.0)
    rows = db.query("SELECT cost_usd, reason FROM request_log WHERE request_id = 'video_a' ORDER BY id")
    assert [(r["cost_usd"], r["reason"]) for r in rows] == [(0.0, "provider_busy"), (0.5, "started_over")]


# --- the translation, the clip's length, and the price ---


def test_the_start_request_carries_size_length_and_pictures_and_strips_the_models_prefix():
    path, body = translate_gemini_video.start("models/gemini-clip", {"prompt": "p", "images": ["/9j/4AAQ"]}, 15,
                                              "2160x3840")
    assert path == "interactions" and body["model"] == "gemini-clip"
    assert body["response_format"] == {"type": "video", "aspect_ratio": "9:16", "resolution": "4k", "duration": "15s"}
    assert body["input"][0] == {"type": "image", "data": "/9j/4AAQ", "mime_type": "image/jpeg"}
    assert translate_gemini_video.operation_path("v1_abc") == "interactions/v1_abc"
    assert translate_gemini_video.cancel_path("v1_abc") == "interactions/v1_abc/cancel"
    for bad in ("../models", "a/b", "..", "", "x" * 300):
        assert translate_gemini_video.operation_path(bad) is None


def test_an_answer_is_read_for_its_state_clip_usage_and_errors():
    read = translate_gemini_video.read
    assert read({"id": "v1_a", "status": "in_progress"}).state == hosted_video.RUNNING
    assert read({"id": "v1_a", "status": "requires_action"}).state == hosted_video.OTHER
    assert read({"id": "../x", "status": "completed"}).name is None
    done = read({"id": "v1_a", "status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "video", "data": "AAAA", "mime_type": "video/mp4"}]}],
        "usage": {"total_input_tokens": 10, "total_output_tokens": 1020, "total_thought_tokens": 5,
                  "output_tokens_by_modality": [{"modality": "video", "tokens": 1000}]}})
    assert (done.state, done.clip, done.media_type) == (hosted_video.DONE, "AAAA", "video/mp4")
    assert done.usage == hosted_video.Usage(input_tokens=10, thinking_tokens=25, clip_tokens=1000)
    failed = read({"id": "v1_a", "status": "failed", "errors": [{"code": "safety", "message": "no"}]})
    assert failed.errors == (("safety", "no"),)


@pytest.mark.parametrize("status,body,meaning", [
    (429, b'{"error": {"code": "rate_limit_exceeded", "message": "slow down"}}', hosted_video.BUSY),
    (429, b'{"error": {"code": "quota_exceeded", "message": "Quota exceeded, limit: 0, model: x"}}',
     hosted_video.NO_ACCESS),
    (429, b'{"error": {"code": 429, "message": "check your plan and billing", "status": "RESOURCE_EXHAUSTED"}}',
     hosted_video.BUSY),
    (400, b'{"error": {"code": "failed_precondition", "message": "billing is not enabled"}}', hosted_video.NO_ACCESS),
    (403, b'{"error": {"code": "permission_denied", "message": "no"}}', hosted_video.NO_ACCESS),
    (404, b'{"error": {"code": "model_not_found", "message": "no"}}', hosted_video.NO_ACCESS),
    (402, b'{"error": {"code": "payment_required", "message": "credit"}}', hosted_video.OUT_OF_FUNDS),
    (503, b'{"error": {"code": "service_unavailable", "message": "later"}}', hosted_video.BUSY),
    (500, b'{"error": {"code": "api_error", "message": "oops"}}', hosted_video.TRANSIENT),
    (400, b'{"error": {"code": "invalid_request", "message": "bad"}}', hosted_video.REFUSED),
    (502, b"<html>bad gateway</html>", hosted_video.BUSY),
])
def test_a_refusal_to_start_is_read_for_what_it_means_for_the_job(status, body, meaning):
    from gpm_server.engines.gemini import GeminiHostedEngine
    assert GeminiHostedEngine().video_refusal(status, body) == meaning


def test_a_failed_operations_errors_are_read_for_what_they_mean():
    failure = translate_gemini_video.failure
    assert failure((("RESOURCE_EXHAUSTED", "exhausted"),)) == hosted_video.BUSY
    assert failure((("type.googleapis.com/rate_limit_exceeded", "limit: 0"),)) == hosted_video.NO_ACCESS
    assert failure((("internal", "oops"),)) == hosted_video.TRANSIENT
    assert failure((("content_blocked", "blocked"),)) == hosted_video.CONTENT_REFUSED, "a policy block (D383)"
    assert failure((("invalid_request", "no"),)) == hosted_video.REFUSED
    assert failure(()) == hosted_video.REFUSED


def test_a_clip_is_charged_the_seconds_asked_and_what_the_provider_says_it_used():
    price = Price.model_validate(PRICE)
    held_parts = hosted_video.worst_case(price, 10, "1280x720", "x" * 30, 1)
    assert held_parts.clip == pytest.approx(10 * RATES[720])
    assert held_parts.input == pytest.approx((30 // 3 + 1 + 10_000) * 1.5 / 1e6)
    assert held_parts.thinking == pytest.approx(hosted_video.THINKING_PER_CLIP * 9.0 / 1e6)
    usage = hosted_video.Usage(input_tokens=100, thinking_tokens=200, clip_tokens=1)

    def cost(made, usage):
        return hosted_video.cost(price, held_parts, size="1280x720", seconds=10, made=made, usage=usage)

    # A clip made is charged the seconds asked — what the provider bills — whatever its file says.
    assert cost(True, usage) == pytest.approx(10 * RATES[720] + (100 * 1.5 + 200 * 9.0) / 1e6)
    assert cost(False, None) == pytest.approx(held_parts.total), "nothing known: the whole hold"
    no_clip = hosted_video.Usage(input_tokens=100, thinking_tokens=0, clip_tokens=0)
    assert cost(False, no_clip) == pytest.approx(100 * 1.5 / 1e6), "no clip made, none charged"
    unsplit = hosted_video.Usage(input_tokens=100, thinking_tokens=0, clip_tokens=0, by_kind=False)
    assert cost(False, unsplit) == pytest.approx(10 * RATES[720] + 100 * 1.5 / 1e6), \
        "no clip, and its output not said by kind: its seconds as held"
    assert cost(True, unsplit) == pytest.approx(10 * RATES[720] + 100 * 1.5 / 1e6)
    # No charge passes the hold, whatever the provider says it used.
    greedy = hosted_video.Usage(input_tokens=10**12, thinking_tokens=10**12, clip_tokens=1)
    assert cost(True, greedy) == pytest.approx(held_parts.total)
    assert cost(False, greedy) == pytest.approx(held_parts.total)
    assert hosted_video.worst_case(price, 4, "3840x2160", "p", 0) is None, "no rate for 4K in this price"


# --- the catalog ---


BASE = {"pool": {"name": "t", "model_set": ["clip"]}, "auth": {"app_keys": ["k"]},
        "hosts": [{"id": "h", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}]}
WEIGHTS = {"hub": "o/c", "revision": "0123456789abcdef0123456789abcdef01234567"}


def _config(variants):
    return {**BASE, "catalog": {"clip": {"variants": variants}}}


@pytest.mark.parametrize("variants,said", [
    ([{"tag": "c", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "weights": WEIGHTS,
       "serves": ["video"]}], "hosted API's build"),
    ([{"tag": "models/c", "engine": "gemini-api", "serves": ["video"], "price": {"input": 1, "output": 1}}],
     "video_per_second"),
    ([{"tag": "models/c", "engine": "gemini-api", "serves": ["video"], "price": {"video_per_second": {720: 0.07}}}],
     "video_per_second"),
    ([{"tag": "models/c", "engine": "openai-api", "serves": ["video"], "price": PRICE}], "cannot serve"),
    ([{"tag": "models/c", "engine": "gemini-api", "serves": ["video"], "price": PRICE},
      {"tag": "c", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "weights": WEIGHTS}],
     "one or the other"),
])
def test_a_catalog_with_a_clip_model_the_pool_could_not_run_or_price_is_refused(variants, said):
    with pytest.raises(ValueError, match=said):
        PoolConfig.model_validate(_config(variants))


def test_a_rate_a_second_names_a_shorter_side_and_dollars():
    with pytest.raises(ValueError, match="shorter side"):
        Price.model_validate({"input": 1, "output": 1, "video_per_second": {9: 0.1}})
    with pytest.raises(ValueError, match="not negative"):
        Price.model_validate({"input": 1, "output": 1, "video_per_second": {720: -1}})
    price = Price.model_validate({"input": 1, "output": 1, "video_per_second": {1080: 0.1, 720: 0.07}})
    assert list(price.video_per_second) == [720, 1080] and price.video_rate(1080) == 0.1 and price.video_rate(360) is None
    assert price.prices("video") and not Price.model_validate({"input": 1, "output": 1}).prices("video")


def test_the_engine_says_it_makes_clips_and_the_pool_reads_its_limits():
    from gpm_server.engines.gemini import GeminiHostedEngine
    assert "video" in GeminiHostedEngine.kinds
    limits = GeminiHostedEngine.video_limits()
    assert limits.default_size in limits.sizes and (limits.least_seconds, limits.most_seconds, limits.fps) == (3, 15, 24)


# --- the provider's pace ---


def _bare_run(answers):
    """A run reading an operation whose reads answer as `answers(n)` says for the nth, each
    `(operation, seconds asked to wait)`; the times of its reads in `run.reads`."""
    runner = types.SimpleNamespace(state=types.SimpleNamespace(), jobs=types.SimpleNamespace(fail=lambda *a, **k: True),
                                   settling=set(), router="r", pace=hosted_videos.ProviderPace(),
                                   settings=types.SimpleNamespace(hosted_requests_per_minute=6000.0))
    run = hosted_videos.HostedRun(runner, "j", {"provider_job": "op1", "served_model": "m", "model": "m", "seconds": 4,
                                                "size": "1280x720"}, {}, 0)
    run.host = types.SimpleNamespace(host_id="gemini")
    run.reads = []

    async def read():
        run.reads.append(time.monotonic())
        return answers(len(run.reads))

    async def nothing():
        return None

    run._read, run._cancel_there, run._remove_there = read, nothing, nothing
    run._deadline = lambda: time.time() + 1.0
    return run


def _follow_until_its_limit(run):
    async def follow():
        with pytest.raises(hosted_videos._Ended) as ended:
            await run._follow(hosted_video.Operation(name="op1", state=hosted_video.RUNNING))
        return ended.value.reason

    return asyncio.run(follow())


def test_reads_the_provider_does_not_answer_are_spaced_ever_longer_never_at_once():
    run = _bare_run(lambda n: (None, None))  # a 429 or a 5xx at once, every time
    assert _follow_until_its_limit(run) == "deadline"
    gaps = [b - a for a, b in zip(run.reads, run.reads[1:], strict=False)]
    assert 2 <= len(run.reads) <= 5, f"{len(run.reads)} reads in a second"
    # The last read is the one at its run limit, whatever the wait.
    assert all(later > earlier for earlier, later in zip(gaps[:-2], gaps[1:-1], strict=True)), "each wait longer than the last"
    assert gaps[0] >= 2 * hosted_videos.PROVIDER_POLL_S * 0.9


def test_a_read_waits_as_long_as_the_provider_asks():
    run = _bare_run(lambda n: (None, 0.4))
    _follow_until_its_limit(run)
    gaps = [b - a for a, b in zip(run.reads, run.reads[1:], strict=False)]
    assert len(run.reads) <= 4 and all(gap >= 0.38 for gap in gaps[1:-1]), "the last read is at its run limit"


def test_a_hosts_requests_are_paced_across_all_its_clips():
    pace = hosted_videos.ProviderPace()
    times = []

    async def reads(host):
        for _ in range(3):
            await pace.turn(host, 600.0)  # one every 0.1 s
            times.append((host, time.monotonic()))

    async def all_of_them():
        await asyncio.gather(reads("a"), reads("a"), reads("b"))

    began = time.monotonic()
    asyncio.run(all_of_them())
    on_a = sorted(t for host, t in times if host == "a")
    # Each read goes no sooner than its turn — one every 0.1 s from the first — however late the
    # event loop wakes the one before it.
    assert len(on_a) == 6 and all(t - began >= 0.1 * i - 0.005 for i, t in enumerate(on_a)), \
        "two clips on one host share its pace"
    on_b = sorted(t for host, t in times if host == "b")
    assert on_b[0] - on_a[0] < 0.05, "another host's turns are its own"
    assert pace.take_start("c", 600.0) == 0, "a start goes at once where none went this turn"
    assert pace.take_start("c", 600.0) > 0, "a second waits, and takes no turn"
    before = time.monotonic()
    asyncio.run(pace.turn("c", 600.0))
    assert time.monotonic() - before >= 0.09, "the start took the reads' turn"


def test_starts_and_reads_to_one_host_stay_within_its_requests_a_minute(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url, hosted_requests_per_minute=60) as pool:  # one a second
        pool.reprobe()
        jobs = [start(pool).json() for _ in range(2)]
        until(lambda: all(row(pool, j["id"])["provider_job"] for j in jobs), timeout=10)
        time.sleep(2.0)
        sent = sorted(s["at"] for s in fake.video_seen)
        assert len(starts(fake)) == 2 and len(sent) >= 3
        reads = sorted(s["at"] for s in fake.video_seen if s["method"] == "GET")
        assert all(b - a >= 0.95 for a, b in zip(reads, reads[1:], strict=False)), "reads a turn apart"
        assert all(sum(1 for u in sent if t <= u < t + 0.9) <= 2 for t in sent), "a read and a start at most"


# --- never started twice, never charged twice ---


def test_a_name_the_database_would_not_take_is_written_again_and_the_clip_started_once(monkeypatch, gemini):
    fake, url = gemini
    real, calls = video_jobs.VideoJobs.named, []

    def locked_once(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(video_jobs.VideoJobs, "named", locked_once)
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert len(starts(fake)) == 1 and len(calls) == 2


def test_a_name_never_written_is_cancelled_there_and_the_clip_never_started_again(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]

    def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(video_jobs.VideoJobs, "named", locked)
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    monkeypatch.setattr(videos_module, "RETRY_AFTER_LOST_S", 0.05)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["error"]["code"] == "provider_lost", failed
        assert fake.operations["v1_op1"]["status"] == "cancelled" and fake.operations["v1_op1"]["deleted"]
        time.sleep(0.3)
        assert len(starts(fake)) == 1
        until(lambda: logged(pool, job["id"]))
        assert [r["cost_usd"] for r in logged(pool, job["id"])] == [pytest.approx(worst_total())]
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def test_a_router_gone_between_its_start_and_the_name_leaves_the_job_failed_not_started_again(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]

    async def gone(self):
        # The router's process ends here: nothing more is written, nor charged, by this run.
        raise hosted_videos._Ended("redispatched", "router_gone")

    monkeypatch.setattr(hosted_videos.HostedRun, "_write_name", gone)
    monkeypatch.setattr(videos_module, "RETRY_AFTER_LOST_S", 0.05)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["error"]["code"] == "provider_lost" and "operation's name" in failed["error"]["message"]
        time.sleep(0.3)
        assert len(starts(fake)) == 1, "its start was sent: never sent again"
        until(lambda: any(r["reason"] == "provider_lost" for r in logged(pool, job["id"])))
        charged = {r["reason"]: r["cost_usd"] for r in logged(pool, job["id"])}
        assert charged == {"router_gone": 0.0, "provider_lost": pytest.approx(worst_total())}, "charged as held, once"
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def test_a_run_that_breaks_off_leaves_its_clip_to_the_next_and_it_is_charged_once(monkeypatch, gemini):
    fake, url = gemini
    real, broke = hosted_videos.HostedRun._follow, []

    async def breaks_once(self, operation):
        if not broke:
            broke.append(1)
            raise RuntimeError("a fault in the runner")
        return await real(self, operation)

    monkeypatch.setattr(hosted_videos.HostedRun, "_follow", breaks_once)
    monkeypatch.setattr(videos_module, "RETRY_AFTER_LOST_S", 0.05)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        assert len(starts(fake)) == 1
        until(lambda: any(r["outcome"] == "ok" for r in logged(pool, job["id"])))
        rows = {r["reason"] or r["outcome"]: (r["outcome"], r["cost_usd"]) for r in logged(pool, job["id"])}
        assert rows == {"runner_error": ("redispatched", 0.0), "ok": ("ok", pytest.approx(cost_of(4)))}
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def test_a_clip_saying_it_lasts_for_ever_is_charged_the_seconds_asked(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["long"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        until(lambda: logged(pool, job["id"]))
        assert logged(pool, job["id"])[0]["cost_usd"] == pytest.approx(cost_of(4))


def test_a_capped_hold_is_never_charged_past_it_and_others_as_their_usage_says():
    budgets = budgets_module.HostedBudgets()
    budget = types.SimpleNamespace(per_request=None, per_day=10.0, per_month=None)
    capped = budgets.hold(None, budget, 0.35, capped=True)
    assert budgets.settle(capped, 298_500_226.0) == pytest.approx(0.35)
    again = budgets.hold_again(None, 0.35, capped=True)
    assert budgets.settle(again, 1e9) == pytest.approx(0.35)
    plain = budgets.hold(None, budget, 0.10)
    assert budgets.settle(plain, 0.25) == pytest.approx(0.25), "a provider's own usage is charged as it says"


@pytest.mark.parametrize("budget", [{"per_day": 0.1}, {"per_month": 0.1}])
def test_a_clip_no_day_or_month_of_the_budget_could_hold_is_refused_when_asked(monkeypatch, gemini, budget):
    fake, url = gemini
    with clip_pool(monkeypatch, url, budget=budget) as pool:
        pool.reprobe()
        refused = start(pool)
        assert refused.status_code == 503 and refused.json()["reason"] == "no_allowed_source"
        assert next(iter(budget)) in refused.json()["detail"]
        assert fake.video_seen == [] and pool.database.query("SELECT id FROM video_jobs") == []


def test_hosted_clips_have_room_of_their_own_and_take_none_of_the_machines(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url, max_running=1, max_hosted_running=2) as pool:
        pool.reprobe()
        jobs = [start(pool).json() for _ in range(3)]
        until(lambda: len(starts(fake)) == 2)
        time.sleep(0.3)
        assert len(starts(fake)) == 2, "videos.max_hosted_running"
        assert [wait_for(pool, j["id"], statuses=("never",), timeout=0)["status"] for j in jobs].count("queued") == 1
        runner = pool.app.state.videos
        assert len(runner.hosted) == 2 and len(runner.running) == 2, "max_running (1) left to the machines"


# --- two routers, one job; removals; the end of a run ---


class _RouterB(videos_module.VideoRunner):
    """Another router's runner over the same database, its own name."""

    router = "router-b"


def _run_as_b(pool, row_b):
    runner_b = _RouterB(pool.state)
    row_b = dict(row_b)
    sent = row_b.pop("request", None) or "{}"
    pool.loop.run(hosted_videos.HostedRun(runner_b, row_b["id"], row_b, json.loads(sent), len(sent)).run())


def _take_to_b(jobs, job_id):
    """Router A went quiet: its claim let go, and router B claims the job."""
    with jobs.db.transaction() as conn:
        conn.execute("UPDATE video_jobs SET claimed_by = NULL, heartbeat_at = NULL WHERE id = ?", (job_id,))
    return jobs.claim("router-b")


def test_a_job_taken_over_while_its_start_is_sent_is_charged_once(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    real_named, taken = video_jobs.VideoJobs.named, {}

    def named_after_takeover(self, job_id, router, provider_job):
        if not taken:
            taken["row"] = _take_to_b(self, job_id)
        return real_named(self, job_id, router, provider_job)

    monkeypatch.setattr(video_jobs.VideoJobs, "named", named_after_takeover)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: taken.get("row") is not None)
        until(lambda: any(r["reason"] == "job_taken" for r in logged(pool, job["id"])))
        assert fake.operations["v1_op1"]["status"] == "cancelled", "A alone knew its name: A stopped it"
        _run_as_b(pool, taken["row"])
        assert wait_for(pool, job["id"])["error"]["code"] == "provider_lost"
        charged = {r["reason"]: r["cost_usd"] for r in logged(pool, job["id"])}
        assert charged == {"job_taken": 0.0, "provider_lost": pytest.approx(worst_total())}, "charged once"
        assert len(starts(fake)) == 1


def test_a_job_taken_over_while_its_clip_is_read_is_kept_by_the_next_and_charged_once(monkeypatch, gemini):
    fake, url = gemini
    real_read, taken = hosted_videos.HostedRun._read, {}

    async def read_then_lose_it(self):
        answer = await real_read(self)
        if self.router != "router-b" and not taken and answer[0] is not None and answer[0].state == "done":
            taken["row"] = _take_to_b(self.jobs, self.job_id)
        return answer

    monkeypatch.setattr(hosted_videos.HostedRun, "_read", read_then_lose_it)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: any(r["reason"] == "job_taken" for r in logged(pool, job["id"])))
        assert not fake.operations["v1_op1"].get("deleted"), "A leaves what B reads"
        _run_as_b(pool, taken["row"])
        assert wait_for(pool, job["id"])["status"] == "completed"
        charged = {r["reason"] or r["outcome"]: r["cost_usd"] for r in logged(pool, job["id"])}
        assert charged == {"job_taken": 0.0, "ok": pytest.approx(cost_of(4))}
        assert fake.operations["v1_op1"]["deleted"] and len(starts(fake)) == 1
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


def test_a_clip_whose_keeping_fails_is_left_for_the_next_runner_not_thrown_away(monkeypatch, gemini):
    fake, url = gemini
    real_keep, broke = videos_module.VideoRunner._keep, []

    async def keep_breaks_once(self, *args, **kwargs):
        if not broke:
            broke.append(1)
            raise OSError("the disk would not take it just now")
        return await real_keep(self, *args, **kwargs)

    monkeypatch.setattr(videos_module.VideoRunner, "_keep", keep_breaks_once)
    monkeypatch.setattr(videos_module, "RETRY_AFTER_LOST_S", 0.05)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"])["status"] == "completed"
        until(lambda: any(r["outcome"] == "ok" for r in logged(pool, job["id"])))
        charged = {r["reason"] or r["outcome"]: r["cost_usd"] for r in logged(pool, job["id"])}
        assert charged == {"runner_error": 0.0, "ok": pytest.approx(cost_of(4))}
        assert len(starts(fake)) == 1


def test_no_charge_passes_the_hold_where_it_was_held_nor_where_it_was_held_again(monkeypatch, gemini):
    fake, url = gemini
    monkeypatch.setattr(hosted_video, "cost", lambda *args, **kwargs: 1e6)  # a figure gone wrong
    fake.video_behaviour = ["ok", "never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        first = start(pool).json()
        assert wait_for(pool, first["id"])["status"] == "completed"
        until(lambda: logged(pool, first["id"]))
        assert logged(pool, first["id"])[0]["cost_usd"] == pytest.approx(worst_total()), "the start's hold"
        second = start(pool).json()
        until(lambda: row(pool, second["id"])["provider_job"] == "v1_op2")
        pool.loop.run(pool.app.state.videos.aclose())  # left being made; held again when taken over
        fake.operations["v1_op2"]["what"] = "ok"
        assert wait_for(pool, second["id"])["status"] == "completed"
        until(lambda: any(r["outcome"] == "ok" for r in logged(pool, second["id"])))
        ok = [r for r in logged(pool, second["id"]) if r["outcome"] == "ok"][0]
        assert ok["cost_usd"] == pytest.approx(worst_total()), "the hold held again"


def test_a_clip_removed_while_no_runner_holds_it_is_charged_its_hold(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        runner = pool.app.state.videos
        monkeypatch.setattr(runner.jobs, "claim", lambda *args, **kwargs: None)  # no runner takes it over
        pool.loop.run(runner.aclose())
        assert row(pool, job["id"])["claimed_by"] is None
        spent = pool.state.budgets.left(None, {"per_day": 5.0})["spent_today_usd"]
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        removed = [r for r in logged(pool, job["id"]) if r["reason"] == "job_removed"]
        assert len(removed) == 1 and removed[0]["cost_usd"] == pytest.approx(worst_total())
        assert pool.state.budgets.left(None, {"per_day": 5.0})["spent_today_usd"] == \
            pytest.approx(spent + worst_total(), abs=1e-6), "counted by the router at once"


def test_the_operators_removal_of_an_unheld_clip_charges_its_hold(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    for job_id in ("video_a", "video_b"):
        jobs.create(job_id, "owner", None, request, b"k" * 32, settings, now=100.0)
    assert jobs.claim("router-a", now=100.0)["id"] == "video_a"
    assert jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    assert jobs.abandon("router-a", settings, now=102.0) == 1
    assert jobs.delete("video_a") and jobs.delete("video_b")
    rows = db.query("SELECT request_id, cost_usd, reason FROM request_log")
    assert [(r["request_id"], r["cost_usd"], r["reason"]) for r in rows] == [("video_a", 0.5, "job_removed")], \
        "a queued job never started is charged nothing"


def test_a_hosted_clip_is_claimed_whatever_the_machines_have_queued_ahead_of_it(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=400, max_clips_per_key=400,
                                     store_max_mb=100.0)
    machine = video_jobs.VideoRequest(model="wan", seconds=4, size="832x480", inputs={"prompt": "kite"})
    hosted = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    for n in range(30):
        jobs.create(f"video_m{n:02d}", "owner", None, machine, b"k" * 32, settings, now=100.0 + n)
    jobs.create("video_h", "owner", None, hosted, b"k" * 32, settings, now=200.0)
    clips = frozenset({"gem-clip", "models/gemini-clip"})
    assert jobs.claim("r", now=300.0, hosted=True, hosted_models=clips)["id"] == "video_h"
    assert jobs.claim("r", now=300.0, hosted=True, hosted_models=clips) is None
    assert jobs.claim("r", now=300.0, hosted=False, hosted_models=clips)["id"] == "video_m00"
    assert jobs.claim("r", now=300.0)["id"] == "video_m01"


def test_an_operation_ending_as_no_clip_does_is_stopped_before_it_is_removed(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["odd"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["error"]["code"] == "bad_output"
        until(lambda: fake.operations["v1_op1"].get("deleted"))
        assert fake.operations["v1_op1"]["status"] == "cancelled"
        said = [s["path"] for s in fake.video_seen if s["method"] != "GET"]
        assert said[-2:] == ["/v1beta/interactions/v1_op1/cancel", "/v1beta/interactions/v1_op1"]


def test_a_turn_that_comes_past_the_run_limit_reads_nothing():
    run = _bare_run(lambda n: (None, None))
    run.runner.pace._next["gemini"] = time.monotonic() + 0.6  # the host's turns booked past its limit
    run._deadline = lambda: time.time() + 0.2
    assert _follow_until_its_limit(run) == "deadline"
    assert run.reads == []


def test_a_start_being_sent_when_its_job_is_removed_and_the_router_stops_is_stopped_there(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    fake.start_delay = 0.5
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: starts(fake))
        runner = pool.app.state.videos
        task = runner.running[job["id"]]
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        pool.loop.loop.call_soon_threadsafe(task.cancel)  # told to stop by its runner…
        pool.loop.loop.call_soon_threadsafe(task.cancel)  # …and again as the router stops
        until(lambda: fake.operations.get("v1_op1", {}).get("deleted"))
        assert fake.operations["v1_op1"]["status"] == "cancelled"
        until(lambda: logged(pool, job["id"]))
        entry = logged(pool, job["id"])[0]
        assert (entry["outcome"], entry["reason"], entry["cost_usd"]) == \
            ("cancelled", "job_removed", pytest.approx(worst_total()))
        until(lambda: held(pool) == pytest.approx(0.0))  # its run settles after the write that charged it


# --- charged once, by the transition that ends the job (D340): a run charges nothing itself ---


def _charged(pool, job_id):
    """What the job was charged, all told — every row of the request log of it."""
    return sum(r["cost_usd"] or 0.0 for r in logged(pool, job_id))


def test_a_job_its_router_lost_and_removed_meanwhile_is_charged_once_when_that_router_comes_back(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        runner = pool.app.state.videos
        real_beat, quiet = runner.jobs.beat, {"on": True}

        def beat(router, now=None):
            if quiet["on"]:
                raise sqlite3.OperationalError("database is locked")  # its beats fail: it looks quiet
            return real_beat(router, now)

        monkeypatch.setattr(runner.jobs, "beat", beat)
        monkeypatch.setattr(runner.jobs, "claim", lambda *args, **kwargs: None)  # no runner takes it over
        time.sleep(0.2)
        with pool.database.transaction() as conn:  # another router's `recover` lets its claim go
            found = conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job["id"],)).fetchone()
            video_jobs.VideoJobs._let_go(conn, found, "the router running it stopped", runner.settings, 0.0, time.time())
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        quiet["on"] = False  # its beats come back: its run finds the job gone
        until(lambda: fake.operations["v1_op1"].get("deleted"))
        assert fake.operations["v1_op1"]["status"] == "cancelled", "the run stopped it at the provider"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert [(r["reason"], r["cost_usd"]) for r in logged(pool, job["id"])] == \
            [("job_removed", pytest.approx(worst_total()))], "charged once, by the removal"


def test_a_name_never_written_while_the_job_is_taken_over_is_charged_once(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    taken = {}

    def named_busy(self, job_id, router, provider_job):
        if not taken:
            taken["row"] = _take_to_b(self, job_id)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(video_jobs.VideoJobs, "named", named_busy)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: any(r["reason"] == "job_taken" for r in logged(pool, job["id"])))
        assert fake.operations["v1_op1"]["status"] == "cancelled", "it alone knew the name: it stopped it"
        _run_as_b(pool, taken["row"])
        assert wait_for(pool, job["id"])["error"]["code"] == "provider_lost"
        assert {r["reason"]: r["cost_usd"] for r in logged(pool, job["id"])} == \
            {"job_taken": 0.0, "provider_lost": pytest.approx(worst_total())}, "charged once, by the run that failed it"


def test_a_router_stopping_while_a_run_writes_its_end_charges_it_once(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    real_fail, slow = video_jobs.VideoJobs.fail, {"on": False, "entered": False}

    def slow_fail(self, *args, **kwargs):
        done = real_fail(self, *args, **kwargs)
        if slow["on"]:
            slow["entered"] = True  # committed; its thread answers a moment later
            time.sleep(0.6)
        return done

    monkeypatch.setattr(video_jobs.VideoJobs, "fail", slow_fail)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        slow["on"] = True
        fake.operations["v1_op1"]["deleted"] = True  # the provider no longer has it: the next read is a 404
        until(lambda: slow["entered"])
        pool.loop.run(pool.app.state.videos.aclose())  # the router stops meanwhile
        ended = row(pool, job["id"])
        assert (ended["status"], ended["error_code"]) == ("failed", "provider_lost")
        assert _charged(pool, job["id"]) == pytest.approx(worst_total()), "charged as held, once"
        assert held(pool) == pytest.approx(0.0), "the run waited for its write, and counted what it charged"
        assert pool.state.budgets.left(None, {"per_day": 5.0})["spent_today_usd"] == pytest.approx(worst_total())


def test_a_job_removed_while_its_stopping_router_still_holds_it_is_charged_once(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        runner = pool.app.state.videos
        real_abandon, seen = runner.jobs.abandon, {}

        def abandon(router, settings, now=None):
            # The app's removal lands here: its run ended, its claim not yet let go.
            seen["claimed_by"] = row(pool, job["id"])["claimed_by"]
            seen["gone"] = runner.jobs.delete_for(video_jobs.owner_of(APP_KEY), job["id"])
            return real_abandon(router, settings, now)

        monkeypatch.setattr(runner.jobs, "abandon", abandon)
        pool.loop.run(runner.aclose())
        assert seen == {"claimed_by": pool.state.router_id, "gone": True}
        assert {r["reason"]: r["cost_usd"] for r in logged(pool, job["id"])} == \
            {"router_stopped": 0.0, "job_removed": pytest.approx(worst_total())}, \
            "charged as held by the removal, whoever held it; the run that left it charged nothing"


def test_a_job_removed_while_a_dead_router_still_holds_it_is_charged_its_hold(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0)
    assert jobs.claim("router-a", now=100.0)["id"] == "video_a"
    assert jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    assert jobs.named("video_a", "router-a", "v1_op1")
    # router-a's process ends here, its claim still on the job; the app removes it through another router.
    charged: list[float] = []
    assert jobs.delete_for("owner", "video_a", charged)
    assert charged == [0.5]
    rows = db.query("SELECT request_id, cost_usd, reason FROM request_log")
    assert [(r["request_id"], r["cost_usd"], r["reason"]) for r in rows] == [("video_a", 0.5, "job_removed")]


def test_a_job_is_charged_by_the_transition_that_ends_it_and_by_no_other(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0)
    jobs.claim("router-a", now=100.0)
    jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    jobs.named("video_a", "router-a", "v1_op1")
    failed = video_jobs.Charge(9.0, "failed", "engine_failed")
    assert jobs.fail("video_a", "router-a", "engine_failed", "no", settings, charge=failed)
    assert failed.charged == 0.5, "never more than its hold"
    again = video_jobs.Charge(None, "cancelled", "job_removed")
    assert not jobs.fail("video_a", "router-a", "engine_failed", "no", settings, charge=again)
    assert jobs.delete("video_a")
    assert again.charged is None
    rows = db.query("SELECT cost_usd, reason FROM request_log")
    assert [(r["cost_usd"], r["reason"]) for r in rows] == [(0.5, "engine_failed")], "once, whatever ends it after"


def test_a_job_removed_while_its_refused_start_is_in_flight_has_the_removals_row_alone(monkeypatch, gemini):
    """The removal charged it as held; the run that then learns the provider refused it writes no row
    of its own — the job's one row of the log is the removal's."""
    fake, url = gemini
    fake.video_behaviour = ["busy"]
    fake.start_delay = 0.5
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == video_jobs.STARTING)
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        until(lambda: held(pool) == pytest.approx(0.0))
        time.sleep(0.3)  # the run has ended: its own row, were it written, is there by now
        assert [(r["reason"], r["cost_usd"]) for r in logged(pool, job["id"])] == \
            [("job_removed", pytest.approx(worst_total()))]


def test_a_job_removed_while_its_start_is_in_flight_is_stopped_there_once_named(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    fake.start_delay = 0.5  # the start is in flight while the job is `STARTING`
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == video_jobs.STARTING)
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        # The run learns the name, finds the job gone, and stops it there.
        until(lambda: fake.operations.get("v1_op1", {}).get("deleted"))
        assert fake.operations["v1_op1"]["status"] == "cancelled"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert [(r["reason"], r["cost_usd"]) for r in logged(pool, job["id"])] == \
            [("job_removed", pytest.approx(worst_total()))], "charged once, by the removal"


def test_a_refused_start_whose_write_meets_a_busy_database_is_charged_nothing(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["busy", "ok"]
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    real, calls = video_jobs.VideoJobs.started_over, {"n": 0}

    def busy_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(video_jobs.VideoJobs, "started_over", busy_once)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"], timeout=20)["status"] == "completed"
        assert len(starts(fake)) == 2, "refused, then started again"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert sorted((r["reason"] or "ok", r["cost_usd"]) for r in logged(pool, job["id"])) == \
            [("ok", pytest.approx(cost_of(4))), ("provider_busy", 0.0)], "the 429 made nothing, and charged nothing"


def test_a_charge_whose_transaction_rolls_back_is_never_counted(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["never"]
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    real_end, state = video_jobs.VideoJobs._end, {"armed": False, "n": 0}

    def end_fails_once(conn, job_id, *args, **kwargs):
        if state["armed"] and state["n"] == 0:
            state["n"] += 1
            raise sqlite3.OperationalError("disk I/O error")  # after the charge, in the same transaction
        return real_end(conn, job_id, *args, **kwargs)

    monkeypatch.setattr(video_jobs.VideoJobs, "_end", staticmethod(end_fails_once))
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        until(lambda: row(pool, job["id"])["provider_job"] == "v1_op1")
        state["armed"] = True
        fake.operations["v1_op1"]["deleted"] = True  # the next read is a 404: failed, charged as held
        assert wait_for(pool, job["id"], timeout=20)["error"]["code"] == "provider_lost"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert state["n"] == 1
        assert _charged(pool, job["id"]) == pytest.approx(worst_total())
        assert pool.state.budgets.left(None, {"per_day": 5.0})["spent_today_usd"] == pytest.approx(worst_total()), \
            "the rolled-back charge is not counted"


def test_a_count_past_any_number_is_read_as_none_said():
    operation = translate_gemini_video.read({"id": "v1_x", "status": "in_progress", "usage": {
        "total_input_tokens": float("inf"), "total_thought_tokens": float("nan"), "total_output_tokens": 1e400}})
    assert (operation.usage.input_tokens, operation.usage.thinking_tokens) == (0, 0)


def test_a_malformed_answer_fails_the_job_at_once_charged_as_held(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["ok"]
    real_read = translate_gemini_video.read

    def read(answer):
        if isinstance(answer, dict) and answer.get("status") == "completed":
            answer = {**answer, "steps": 1}  # a shape no operation's is
        return real_read(answer)

    monkeypatch.setattr(translate_gemini_video, "read", read)
    with clip_pool(monkeypatch, url, max_run_s=30.0) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"], timeout=10)
        assert failed["error"]["code"] == "bad_output", failed
        until(lambda: logged(pool, job["id"]))
        assert _charged(pool, job["id"]) == pytest.approx(worst_total())


def test_a_start_its_closed_client_never_sent_is_charged_nothing_and_started_again(monkeypatch, gemini):
    import httpx

    fake, url = gemini
    fake.video_behaviour = ["ok"]
    real_send, done = hosted_videos.HostedRun._send_start, {"n": 0}

    async def send_on_closed_client(self):
        if done["n"]:
            return await real_send(self)
        done["n"] += 1
        # Its client closed — retired by the registry, or the router stopping — for this start alone.
        real_client, closed = self.host.client, httpx.AsyncClient()
        await closed.aclose()
        self.host.client = closed
        try:
            return await real_send(self)
        finally:
            self.host.client = real_client

    monkeypatch.setattr(hosted_videos.HostedRun, "_send_start", send_on_closed_client)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"], timeout=20)["status"] == "completed"
        assert len(starts(fake)) == 1, "the first was never sent"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert sorted((r["reason"] or "ok", r["cost_usd"]) for r in logged(pool, job["id"])) == \
            [("ok", pytest.approx(cost_of(4))), ("provider_unreachable", 0.0)]


@pytest.mark.parametrize("error", ["PoolTimeout", "UnsupportedProtocol"])
def test_a_start_that_never_left_its_client_is_charged_nothing_and_started_again(monkeypatch, gemini, error):
    """No connection free in its client's pool in time, or an address it cannot speak to: raised
    before anything is written to the wire — not sent, as a refused connection is."""
    import httpx

    fake, url = gemini
    fake.video_behaviour = ["ok"]
    real_send, done = hosted_videos.HostedRun._send_start, {"n": 0}

    async def send_without_leaving(self):
        if done["n"]:
            return await real_send(self)
        done["n"] += 1
        client = self.host.client

        async def refuse(request, **kwargs):
            raise getattr(httpx, error)("not sent", request=request)

        client.send = refuse
        try:
            return await real_send(self)
        finally:
            del client.send

    monkeypatch.setattr(hosted_videos.HostedRun, "_send_start", send_without_leaving)
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        assert wait_for(pool, job["id"], timeout=20)["status"] == "completed"
        assert len(starts(fake)) == 1, "the first never left"
        until(lambda: held(pool) == pytest.approx(0.0))
        assert sorted((r["reason"] or "ok", r["cost_usd"]) for r in logged(pool, job["id"])) == \
            [("ok", pytest.approx(cost_of(4))), ("provider_unreachable", 0.0)]


#: The rows a run writes of its own, charging nothing: every other row of a started job is a charge.
RUN_ROWS = frozenset({"job_taken", "router_stopped", "runner_error", "name_not_written"})
#: What the fake answers that makes nothing, and what each is charged: nothing.
MADE_NOTHING = frozenset({"busy", "no_access", "bad", "later_busy"})


@pytest.mark.parametrize("seed", list(range(1, 7)))
def test_every_clip_started_is_charged_once_whatever_two_routers_removals_and_the_database_do(monkeypatch, gemini, seed):
    """Two routers, removals, a quiet router's claims let go, routers stopping and the database busy —
    before a write, and inside its transaction after the charge — interleaved at random: every start
    the provider was sent is charged exactly once, what its answer says it costs (nothing where it
    made nothing), never past its hold, and the budget counts exactly what was charged."""
    import random
    import threading

    rng = random.Random(seed)
    fake, url = gemini
    behaviours = [rng.choice(["ok", "ok", "never", "busy", "server", "server_made", "bad", "later_server",
                              "later_unsafe", "later_busy", "no_access"]) for _ in range(40)] + ["ok"]
    fake.video_behaviour = list(behaviours)
    monkeypatch.setattr(hosted_videos, "NAME_RETRY_S", 0.01)
    monkeypatch.setattr(videos_module, "RETRY_AFTER_LOST_S", 0.05)

    holds: dict[str, float] = {}
    real_charge = video_jobs.VideoJobs._charge

    def charge(conn, job_id, what, now=None):
        found = conn.execute("SELECT held_usd FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
        if found is not None and found["held_usd"] is not None:
            holds[job_id] = max(holds.get(job_id, 0.0), float(found["held_usd"]))
        real_charge(conn, job_id, what, now)

    monkeypatch.setattr(video_jobs.VideoJobs, "_charge", staticmethod(charge))
    busy, lock, last = {"on": True}, threading.Lock(), {}
    seeded = random.Random(seed * 7919)

    def busy_now(name, key):
        """The database busy at random — never twice in a row for one write of one job, as a busy
        moment passes."""
        with lock:
            raised = busy["on"] and not last.get((name, key)) and seeded.random() < 0.15
            last[(name, key)] = raised
        if raised:
            raise sqlite3.OperationalError("database is locked")

    def sometimes_busy(name):
        real = getattr(video_jobs.VideoJobs, name)

        def write(self, *args, **kwargs):
            busy_now(name, args[0] if args and isinstance(args[0], str) else None)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(video_jobs.VideoJobs, name, write)

    for name in ("beat", "starting", "named", "fail", "complete", "started_over", "lost", "give_back", "abandon"):
        sometimes_busy(name)
    real_end = video_jobs.VideoJobs._end

    def end(conn, job_id, *args, **kwargs):
        busy_now("_end", job_id)  # inside the transaction, after its charge: all of it rolled back
        return real_end(conn, job_id, *args, **kwargs)

    monkeypatch.setattr(video_jobs.VideoJobs, "_end", staticmethod(end))

    with clip_pool(monkeypatch, url, budget={"per_day": 1000.0}, max_run_s=1.5) as pool:
        pool.reprobe()
        runner_a = pool.app.state.videos
        prompts: dict[str, str] = {}
        let_go_ids: set[str] = set()

        def start_b():
            async def spawn():
                return asyncio.ensure_future(_RouterB(pool.state).run_forever())

            return pool.loop.run(spawn())

        def stop_b(task):
            pool.loop.loop.call_soon_threadsafe(task.cancel)
            until(task.done, timeout=15)

        def let_go(job_id):
            with pool.database.transaction() as conn:
                found = conn.execute("SELECT * FROM video_jobs WHERE id = ? AND claimed_by IS NOT NULL",
                                     (job_id,)).fetchone()
                if found is not None:
                    let_go_ids.add(job_id)
                    video_jobs.VideoJobs._let_go(conn, found, "the router running it stopped", runner_a.settings,
                                                 time.time(), time.time())

        b = start_b()
        for step in range(30):
            action = rng.choice(["create", "create", "create", "remove", "let_go", "stop_a", "restart_b", "wait"])
            if action == "create" or not prompts:
                prompt = f"clip {step} of run {seed}"
                made = start(pool, prompt=prompt)
                if made.status_code == 202:
                    prompts[made.json()["id"]] = prompt
            elif action == "remove":
                with pool.client() as client:
                    client.delete(f"/v1/videos/{rng.choice(sorted(prompts))}")
            elif action == "let_go":
                let_go(rng.choice(sorted(prompts)))
            elif action == "stop_a":
                pool.loop.run(runner_a.aclose())
            elif action == "restart_b":
                stop_b(b)
                b = start_b()
            time.sleep(rng.uniform(0.02, 0.15))

        # The database answers again, and every job is brought to its end.
        busy["on"] = False
        stop_b(b)
        for job_id in prompts:
            if (row_or_none(pool, job_id) or {}).get("claimed_by") == "router-b":
                let_go(job_id)

        def all_ended():
            for job_id in prompts:
                found = row_or_none(pool, job_id)
                if found is not None and found["status"] not in ("completed", "failed"):
                    if found["claimed_by"] not in (None, pool.state.router_id):
                        let_go(job_id)
                    return False
            return True

        until(all_ended, timeout=60)
        until(lambda: held(pool) == pytest.approx(0.0), timeout=10)

        # Each start the provider was sent, in order, with what the fake answered it.
        by_prompt = {prompt: job_id for job_id, prompt in prompts.items()}
        sent: dict[str, list[str]] = {}
        for i, s in enumerate(starts(fake)):
            sent.setdefault(by_prompt[s["body"]["input"]], []).append(behaviours[min(i, len(behaviours) - 1)])
        # Each charge, in order: a row of the log a transition wrote — none of a run's own.
        rows = pool.database.query(
            f"SELECT * FROM request_log WHERE request_id IN ({', '.join('?' * len(prompts))}) ORDER BY id", tuple(prompts))
        charged: dict[str, list[Any]] = {}
        for r in rows:
            if r["reason"] in RUN_ROWS:
                assert r["cost_usd"] in (0.0, None), f"a run's own row charged: {dict(r)}"
                continue
            charged.setdefault(r["request_id"], []).append(r)

        def told(job_id):
            """What the job's starts and rows were, said where an expectation of it fails."""
            return {"let_go": job_id in let_go_ids, "sent": sent.get(job_id),
                    "rows": [(r["outcome"], r["reason"], r["cost_usd"]) for r in rows if r["request_id"] == job_id]}

        assert {k: len(v) for k, v in charged.items()} == {k: len(v) for k, v in sent.items()}, \
            ("every start the provider was sent charged exactly once",
             [told(j) for j in set(charged) | set(sent) if len(charged.get(j, [])) != len(sent.get(j, []))])
        for job_id, answers in sent.items():
            hold = holds[job_id]
            for answer, r in zip(answers, charged[job_id], strict=True):
                cost, said = r["cost_usd"], (answer, r["reason"], r["cost_usd"])
                assert cost <= hold + 1e-9, (f"{job_id} charged past its hold {hold}", said, told(job_id))
                if r["reason"] == "job_removed":
                    assert cost == pytest.approx(hold), (said, told(job_id))
                elif job_id in let_go_ids and r["reason"] == "provider_lost":
                    # Its claim let go while it was `STARTING` — sent, its name not yet written: the
                    # next runner fails it as held, whatever the provider answered (designed so: it
                    # may be making it, and is never started twice).
                    assert cost == pytest.approx(hold), (said, told(job_id))
                elif answer in MADE_NOTHING:
                    assert cost == 0.0, ("nothing made: nothing charged", said, told(job_id))
                elif answer == "ok":
                    assert (r["reason"], cost) == (None, pytest.approx(cost_of(4))) or \
                        (r["reason"] == "deadline" and cost == pytest.approx(hold)), (said, told(job_id))
                elif answer in ("server", "server_made", "never"):
                    assert cost == pytest.approx(hold), (said, told(job_id))
        total = sum(r["cost_usd"] for v in charged.values() for r in v)
        assert pool.state.budgets.left(None, {"per_day": 1000.0})["spent_today_usd"] == pytest.approx(total, abs=1e-9), \
            "the routers' budget counts exactly what was charged — no transaction rolled back among it"


# --- what a job says it costs (D371) ---


def test_a_hosted_job_says_the_most_it_may_cost_while_it_runs_and_what_it_was_charged_once_done(monkeypatch, gemini):
    fake, url = gemini
    fake.reads_to_make = 40
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        worst = hosted_video.worst_case(Price.model_validate(PRICE), 4, "1280x720", "a red kite over the sea", 0)
        job = start(pool).json()
        assert job["status"] == "queued"
        assert job["cost_max_usd"] == pytest.approx(worst.total, abs=1e-6) and job["cost_usd"] is None, \
            "the create answer says the most a run of it may hold"
        running = wait_for(pool, job["id"], statuses=("in_progress",))
        until(lambda: row(pool, job["id"])["provider_job"] not in (None, video_jobs.STARTING))
        with pool.client() as client:
            running = client.get(f"/v1/videos/{job['id']}").json()
        assert running["status"] == "in_progress"
        assert running["cost_max_usd"] == pytest.approx(row(pool, job["id"])["held_usd"], abs=1e-6)
        assert running["cost_usd"] is None
        done = wait_for(pool, job["id"])
        assert done["status"] == "completed"
        assert done["cost_usd"] == pytest.approx(cost_of(4), abs=1e-6) and done["cost_max_usd"] is None
        until(lambda: logged(pool, job["id"]))
        assert done["cost_usd"] == pytest.approx(_charged(pool, job["id"]), abs=1e-6), "what the request log says"
        with pool.client() as client:
            listed = client.get("/v1/videos").json()["data"]
        assert listed[0]["cost_usd"] == done["cost_usd"]


def test_a_failed_hosted_job_says_what_it_was_charged(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["later_unsafe"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        failed = wait_for(pool, job["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "content_refused"
        worst = hosted_video.worst_case(Price.model_validate(PRICE), 4, "1280x720", "a red kite over the sea", 0)
        assert failed["cost_usd"] == pytest.approx(worst.total, abs=1e-6), "charged as held, said so"
        assert failed["cost_max_usd"] is None


def test_a_hosted_job_refused_at_its_start_says_it_cost_nothing(monkeypatch, gemini):
    fake, url = gemini
    fake.video_behaviour = ["bad"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        failed = wait_for(pool, start(pool).json()["id"])
        assert failed["error"]["code"] == "engine_refused" and failed["cost_usd"] == 0.0


def test_a_jobs_cost_adds_every_runs_charge_and_its_bound_what_is_held_now(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    made = jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0, cost_max_usd=0.6)
    assert video_jobs.costs_of(made) == (None, 0.6)
    jobs.claim("router-a", now=100.0)
    jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    jobs.named("video_a", "router-a", "v1_op1")
    shown = jobs.get_for("owner", "video_a", now=102.0)
    assert video_jobs.costs_of(shown) == (None, 0.5), "the run in progress holds its own worst case"
    # Its provider failed it by its own fault: charged, and started again.
    assert jobs.started_over("video_a", "router-a", "provider_failed", 0.0,
                             charge=video_jobs.Charge(0.2, "redispatched", "provider_failed"))
    assert video_jobs.costs_of(jobs.get_for("owner", "video_a", now=103.0)) == (None, pytest.approx(0.8))
    jobs.claim("router-a", now=104.0)
    jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=104.0)
    jobs.named("video_a", "router-a", "v1_op2")
    assert video_jobs.costs_of(jobs.get_for("owner", "video_a", now=105.0)) == (None, pytest.approx(0.7))
    assert jobs.fail("video_a", "router-a", "engine_failed", "no", settings,
                     charge=video_jobs.Charge(0.3, "failed", "engine_failed"))
    ended = jobs.get_for("owner", "video_a", now=106.0)
    assert video_jobs.costs_of(ended) == (pytest.approx(0.5), None), "every run's charge, all told"
    assert ended["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in db.query("SELECT cost_usd FROM request_log")))


def test_a_job_written_before_the_pool_kept_its_cost_says_it_cannot_know(tmp_path):
    from gpm_server.db import Database
    db = Database(tmp_path / "pool.db")
    jobs = video_jobs.VideoJobs(db)
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0, cost_max_usd=0.6)
    db.execute("UPDATE video_jobs SET cost_usd = NULL, cost_max_usd = NULL")
    shown = video_jobs.video_object(jobs.get_for("owner", "video_a", now=101.0))
    assert (shown["cost_usd"], shown["cost_max_usd"]) == (None, None)
    jobs.claim("router-a", now=101.0)
    jobs.starting("video_a", "router-a", "gemini", "models/gemini-clip", 0.5, now=101.0)
    jobs.named("video_a", "router-a", "v1_op1")
    assert jobs.fail("video_a", "router-a", "engine_failed", "no", settings)
    assert video_jobs.costs_of(jobs.get_for("owner", "video_a", now=102.0)) == (None, None), \
        "a charge added to an unknown total is still unknown"


def test_a_queued_jobs_bound_is_the_worst_case_at_the_dearest_of_its_priced_builds(monkeypatch, gemini):
    fake, url = gemini
    dear = {**PRICE, "video_per_second": {k: v * 3 for k, v in RATES.items()}}
    catalog = {**CATALOG, "gem-clip": {"variants": [
        {"tag": "models/gemini-clip", "engine": "gemini-api", "serves": ["video"], "price": PRICE},
        {"tag": "models/gemini-clip-dear", "engine": "gemini-api", "serves": ["video"], "price": dear}]}}
    monkeypatch.setitem(globals(), "CATALOG", catalog)
    fake.video_behaviour = ["never"]
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job = start(pool).json()
        cheap = hosted_video.worst_case(Price.model_validate(PRICE), 4, "1280x720", "a red kite over the sea", 0)
        dearest = hosted_video.worst_case(Price.model_validate(dear), 4, "1280x720", "a red kite over the sea", 0)
        assert dearest.total > cheap.total
        assert job["cost_max_usd"] == pytest.approx(dearest.total, abs=1e-6)


def test_a_job_kept_by_a_pool_before_the_cost_columns_says_it_cannot_know(tmp_path):
    """A database written before the cost columns: opened again, they are added, NULL — and said null."""
    from gpm_server.db import Database
    path = tmp_path / "pool.db"
    jobs = video_jobs.VideoJobs(Database(path))
    settings = types.SimpleNamespace(keep_s=86400.0, max_attempts=3, max_jobs_per_key=4, max_clips_per_key=20,
                                     store_max_mb=100.0)
    request = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720", inputs={"prompt": "kite"})
    jobs.create("video_a", "owner", None, request, b"k" * 32, settings, now=100.0, cost_max_usd=0.6)
    jobs.db._conn.close()
    old = sqlite3.connect(path)
    old.execute("ALTER TABLE video_jobs DROP COLUMN cost_usd")
    old.execute("ALTER TABLE video_jobs DROP COLUMN cost_max_usd")
    old.commit()
    old.close()
    reopened = video_jobs.VideoJobs(Database(path))
    columns = {r[1] for r in reopened.db.query("PRAGMA table_info(video_jobs)")}
    assert {"cost_usd", "cost_max_usd"} <= columns, "added again as the pool opens it"
    shown = video_jobs.video_object(reopened.get_for("owner", "video_a", now=101.0))
    assert (shown["cost_usd"], shown["cost_max_usd"]) == (None, None)
