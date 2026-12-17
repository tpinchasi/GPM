"""What an app attributes a request to (`X-GPM-Tag`, DREQUEST-TAG).

An app serving several customers of its own names one on each request; the pool keeps it on the
request's log row — a video job's charges included — and groups stats and spending by it, and reads
it for nothing else. Against the real router, supervisor and control API, fake engines and fake
providers; nothing here rents or spends.
"""

import contextlib
import sqlite3
import time

import httpx
import pytest
from fakes.fake_gemini_api import KEY as GEMINI_KEY
from fakes.fake_gemini_api import FakeGeminiApi
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_client import AsyncPoolClient, PoolClient
from gpm_server import request_tag
from gpm_server.db import Database
from gpm_server.router import hosted_videos
from gpm_server.supervisor.control import create_control_app

MODEL = "m1"
ADMIN_KEY = "gpmx_tag_admin"


def chat_body(model=MODEL):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False}


def ask(client, tag=None, *, session=None, model=MODEL, headers=None):
    sent = dict(headers or {})
    if tag is not None:
        sent["X-GPM-Tag"] = tag
    if session is not None:
        sent["X-GPM-Session"] = session
    return client.post("/v1/chat/completions", json=chat_body(model), headers=sent)


def control(pool):
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30)


def with_control(harness):
    server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
    harness.control_url = server.base_url
    return server


def until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("never happened")
        time.sleep(0.02)


# --- the rule ---


@pytest.mark.parametrize("value", ["tenant=42", "org:acme", "user@example.com", "a", "A-b_c.d", "x" * 64])
def test_a_tag_within_the_rule_is_kept_as_sent(value):
    assert request_tag.read([value]) == value


@pytest.mark.parametrize("value", ["", "x" * 65, "two words", "a,b", "a/b", "tenant=42;", "ünï", "<b>", "a\tb"])
def test_a_tag_outside_the_rule_is_refused_naming_the_header(value):
    with pytest.raises(request_tag.BadTag, match="X-GPM-Tag"):
        request_tag.read([value])


def test_no_tag_is_none_and_two_are_refused():
    assert request_tag.read([]) is None
    with pytest.raises(request_tag.BadTag, match="more than once"):
        request_tag.read(["a", "b"])


# --- through the router ---


@pytest.fixture
def three():
    with pool_harness([EngineSpec(id=f"box-{n}", resident={MODEL}, kind="local", workers=2) for n in (1, 2, 3)],
                      model_set=[MODEL]) as pool:
        yield pool


def test_a_tag_is_kept_on_the_requests_log_row_and_none_is_null(three):
    with three.client() as client:
        assert ask(client, "tenant=42").status_code == 200
        assert ask(client).status_code == 200
    rows = three.wait_for_log(2)
    assert sorted((r["tag"] or "") for r in rows) == ["", "tenant=42"]


@pytest.mark.parametrize("headers", [
    [("X-GPM-Tag", "has space")],
    [("X-GPM-Tag", "x" * 65)],
    [("X-GPM-Tag", "tenant=1"), ("X-GPM-Tag", "tenant=2")],
])
def test_a_bad_tag_or_two_are_refused_invalid_field_before_any_host_and_logged(three, headers):
    with three.client() as client:
        refused = client.post("/v1/chat/completions", json=chat_body(), headers=headers)
    assert refused.status_code == 400, refused.text
    said = refused.json()
    assert said["reason"] == "invalid_field" and "X-GPM-Tag" in said["detail"]
    assert all(not inference_seen(engine.fake) for engine in three.engines.values()), "no host was asked"
    (row,) = three.wait_for_log(1)
    assert (row["outcome"], row["reason"], row["host_id"], row["tag"]) == ("rejected", "invalid_field", None, None)


def test_a_bad_tag_on_anthropics_path_is_refused_in_its_error_shape(three):
    with three.client() as client:
        refused = client.post("/v1/messages", json={"model": MODEL, "max_tokens": 8,
                                                    "messages": [{"role": "user", "content": "hi"}]},
                              headers={"X-GPM-Tag": "no spaces please"})
    assert refused.status_code == 400
    assert refused.json()["error"]["type"] and refused.json()["reason"] == "invalid_field"


def test_a_tag_never_changes_where_a_request_goes(three):
    with three.client() as client:
        plain = [ask(client).headers["X-GPM-Host"] for _ in range(3)]
        tagged = [ask(client, f"tenant={n}").headers["X-GPM-Host"] for n in range(3)]
        assert plain == tagged
        # Nor a session's machine: the tag is not part of what it is remembered by.
        first = ask(client, "tenant=1", session="talk-a")
        again = ask(client, "tenant=2", session="talk-a")
        assert again.headers["X-GPM-Host"] == first.headers["X-GPM-Host"]
        assert again.headers["X-GPM-Affinity"] == "kept"


def test_a_tag_is_not_part_of_what_makes_a_request_the_same_for_the_answer_cache(tmp_path):
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL],
                      pool_settings={"answer_cache": {"enabled": True, "directory": str(tmp_path / "kept")}}) as pool, \
            pool.client() as client:
        def embed(tag):
            return client.post("/v1/embeddings", json={"model": MODEL, "input": "hello"},
                               headers={"X-GPM-Session": "talk-a", "X-GPM-Tag": tag})

        assert embed("tenant=1").headers["X-GPM-Cache"] == "miss"
        until(lambda: any(f.is_file() and not f.name.startswith(".") for f in (tmp_path / "kept").rglob("*")))
        hit = embed("tenant=2")
        assert hit.headers["X-GPM-Cache"] == "hit"
        until(lambda: len(pool.request_log()) >= 2)
        assert {r["tag"] for r in pool.request_log()} == {"tenant=1", "tenant=2"}, "each kept with its own tag"


# --- stats and spending, each tag its own app's ---


@pytest.fixture
def apps():
    with pool_harness([EngineSpec(id="laptop", resident={MODEL}, workers=4)], model_set=[MODEL],
                      extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}}) as harness:
        server = with_control(harness)
        try:
            yield harness
        finally:
            server.stop()


def test_stats_by_tag_keep_each_apps_tags_apart(apps):
    with control(apps) as admin:
        shop = admin.post("/pool/apps", json={"app": "shop"}).json()["connection"]["api_key"]
        clinic = admin.post("/pool/apps", json={"app": "clinic"}).json()["connection"]["api_key"]
    apps.loop.run(apps.state.registry.refresh())
    with apps.client(key=shop) as client:
        for tag in ("tenant=42", "tenant=42", "tenant=7", None):
            assert ask(client, tag).status_code == 200
    with apps.client(key=clinic) as client:
        assert ask(client, "tenant=42").status_code == 200
    apps.wait_for_log(5)
    with control(apps) as admin:
        answer = admin.get("/pool/stats", params={"range": "24h", "by": "tag"})
        assert answer.status_code == 200, answer.text
        stats = answer.json()
        series = {(s["key"]["app"], s["key"]["tag"]): s["totals"]["requests"] for s in stats["series"]}
        assert series == {("shop", "tenant=42"): 2, ("shop", "tenant=7"): 1, ("shop", None): 1,
                          ("clinic", "tenant=42"): 1}, "the same tag of two apps is two customers"
        assert stats["totals"]["requests"] == 5
        narrowed = admin.get("/pool/stats", params={"range": "24h", "by": "tag", "app": "clinic"}).json()
        assert [(s["key"]["app"], s["key"]["tag"]) for s in narrowed["series"]] == [("clinic", "tenant=42")]
        assert admin.get("/pool/stats", params={"by": "tag", "host": "laptop"}).status_code == 400
        # The grouping by app is unchanged by tags.
        by_app = admin.get("/pool/stats", params={"range": "24h", "by": "app"}).json()
        assert {s["label"]: s["totals"]["requests"] for s in by_app["series"]} == {"shop": 4, "clinic": 1}


def test_an_app_key_reaches_no_tag_view(apps):
    with apps.client() as client:
        assert ask(client, "tenant=42").status_code == 200
        for path in ("/pool/stats?by=tag", "/pool/spending?by=tag"):
            assert client.get(path).status_code in (404, 405), "no app-facing view of the stats"
    with httpx.Client(base_url=apps.control_url, headers={"Authorization": f"Bearer {APP_KEY}"}) as as_app:
        for path in ("/pool/stats?by=tag", "/pool/spending?by=tag"):
            assert as_app.get(path).status_code in (401, 403), "the control API refuses an app key"


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi()
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


HOSTED_CATALOG = {"claude": {"variants": [
    {"tag": "provider-claude", "engine": "openai-api", "price": {"input": 3.0, "output": 15.0}}]}}
CLAUDE_COST = (800 * 3.0 + 200 * 3.0 + 500 * 15.0) / 1e6


def test_a_hosted_answer_carries_its_tag_with_its_cost_and_spending_groups_by_it(monkeypatch, provider):
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    with pool_harness(
        [EngineSpec(id="box", resident={MODEL})], model_set=[MODEL, "claude"],
        catalog={MODEL: {"variants": [{"tag": MODEL, "engine": "ollama"}]}, **HOSTED_CATALOG},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 30, "budget": {"per_day": 1.0}}}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}},
    ) as pool:
        server = with_control(pool)
        try:
            pool.reprobe()
            with pool.client() as client:
                for tag in ("tenant=42", "tenant=42", None):
                    answered = ask(client, tag, model="claude")
                    assert answered.status_code == 200 and answered.headers["X-GPM-Host"] == "provider"
            assert not any(name.startswith("x-gpm") for name in fake.seen[-1]["headers"]), "never sent on"
            until(lambda: len([r for r in pool.request_log() if r["cost_usd"]]) == 3)
            rows = [r for r in pool.request_log() if r["cost_usd"]]
            assert sorted((r["tag"] or "") for r in rows) == ["", "tenant=42", "tenant=42"]
            assert all(r["cost_usd"] == pytest.approx(CLAUDE_COST) for r in rows)
            with control(pool) as admin:
                spending = admin.get("/pool/spending", params={"by": "tag"}).json()
                assert spending["hosted"]["grouped_by"] == "tag"
                by = {(r["app"], r["tag"]): r for r in spending["hosted"]["by"]}
                assert set(by) == {(None, "tenant=42"), (None, None)}
                assert by[(None, "tenant=42")]["today"] == pytest.approx(2 * CLAUDE_COST)
                assert by[(None, "tenant=42")]["answers_today"] == 2
                assert spending["hosted"]["today"] == pytest.approx(3 * CLAUDE_COST)
                plain = admin.get("/pool/spending").json()
                assert plain["hosted"]["grouped_by"] == "provider"
                assert [(r["workload"], r["provider"]) for r in plain["hosted"]["by"]] == [(None, "provider")]
                assert admin.get("/pool/spending", params={"by": "colour"}).status_code == 400
                stats = admin.get("/pool/stats", params={"range": "24h", "by": "tag"}).json()
                hosted = {s["key"]["tag"]: s["totals"]["hosted_usd"] for s in stats["series"]}
                assert hosted["tenant=42"] == pytest.approx(2 * CLAUDE_COST, abs=1e-6)
        finally:
            server.stop()


# --- a video job keeps its tag, and its charge carries it ---


CLIP_CATALOG = {
    MODEL: {"variants": [{"tag": MODEL, "engine": "ollama"}]},
    "gem-clip": {"variants": [{"tag": "models/gemini-clip", "engine": "gemini-api", "serves": ["video"],
                               "price": {"input": 1.5, "output": 9.0,
                                         "video_per_second": {360: 0.0232, 720: 0.0695, 1080: 0.1043}}}]},
}


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setattr(hosted_videos, "PROVIDER_POLL_S", 0.05)
    loop = BackgroundLoop()
    fake = FakeGeminiApi(models=("models/gemini-chat", "models/gemini-clip"))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def clip_pool(monkeypatch, url):
    monkeypatch.setenv("TEST_GEMINI_KEY", GEMINI_KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={MODEL})], model_set=list(CLIP_CATALOG), catalog=CLIP_CATALOG,
        extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 2, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1beta", "bearer_env": "TEST_GEMINI_KEY"}}],
        pool_settings={"videos": {"poll_s": 0.05, "hosted_requests_per_minute": 6000},
                       "bursts": {"hosted": {"after_s": 30, "budget": {"per_day": 5.0}}}},
    )


def test_a_video_job_keeps_its_tag_and_its_per_second_charge_carries_it(monkeypatch, gemini):
    fake, url = gemini
    with clip_pool(monkeypatch, url) as pool:
        pool.reprobe()
        with pool.client() as client:
            started = client.post("/v1/videos", json={"model": "gem-clip", "prompt": "a kite", "seconds": "4"},
                                  headers={"X-GPM-Tag": "tenant=42"})
            assert started.status_code == 202, started.text
            job_id = started.json()["id"]
            refused = client.post("/v1/videos", json={"model": "gem-clip", "prompt": "a kite", "seconds": "4"},
                                  headers={"X-GPM-Tag": "tenant 42"})
            assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"
            assert "X-GPM-Tag" in refused.json()["detail"]
        assert pool.database.query("SELECT tag FROM video_jobs WHERE id = ?", (job_id,))[0]["tag"] == "tenant=42"
        assert len(pool.database.query("SELECT id FROM video_jobs")) == 1, "the refused job was never written"

        def charged():
            return [r for r in pool.request_log(50) if r["request_id"] == job_id and r["cost_usd"]]

        until(charged, timeout=15)
        (entry,) = charged()
        assert (entry["kind"], entry["outcome"], entry["tag"]) == ("video", "ok", "tenant=42")
        assert entry["cost_usd"] > 4 * 0.0695 * 0.99, "its seconds at its size's rate"
        assert all(r["tag"] == "tenant=42" for r in pool.request_log(50) if r["request_id"] == job_id)


# --- the database: an older file gains the column ---


def test_an_older_request_log_and_job_table_gain_the_tag_column(tmp_path):
    path = tmp_path / "pool.db"
    Database(path).close()
    # As a file written before tags: no column for them, no table of them.
    old = sqlite3.connect(path)
    old.execute("ALTER TABLE request_log DROP COLUMN tag")
    old.execute("ALTER TABLE video_jobs DROP COLUMN tag")
    old.execute("DROP TABLE stats_tags_hourly")
    old.execute("INSERT INTO request_log (ts, request_id, outcome) VALUES (1, 'r1', 'ok')")
    old.commit()
    old.close()
    database = Database(path)
    try:
        assert database.query("SELECT tag FROM request_log")[0]["tag"] is None
        assert "tag" in {row[1] for row in database.query("PRAGMA table_info(video_jobs)")}
        assert database.query("SELECT COUNT(*) AS n FROM stats_tags_hourly")[0]["n"] == 0
    finally:
        database.close()


# --- the SDK ---


class Seen:
    def __init__(self):
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pool/status":
            return httpx.Response(200, json={"limits": {}})
        self.requests.append(request)
        return httpx.Response(400, json={"error": "bad_request", "reason": "stop_here", "detail": "seen"})


SDK_CALLS = {
    "chat": lambda c, **t: c.chat(MODEL, [{"role": "user", "content": "hi"}], **t),
    "embed": lambda c, **t: c.embed(MODEL, ["hi"], **t),
    "transcribe": lambda c, **t: c.transcribe(MODEL, b"RIFF0000WAVE", **t),
    "rerank": lambda c, **t: c.rerank(MODEL, "q", ["a", "b"], **t),
    "predict": lambda c, **t: c.predict(MODEL, {"x": 1}, **t),
    "images": lambda c, **t: c.images(MODEL, "a kite", **t),
    "edit_image": lambda c, **t: c.edit_image(MODEL, "a kite", [b"\x89PNG\r\n\x1a\n" + b"\x00" * 24], **t),
    "speech": lambda c, **t: c.speech(MODEL, "hello", **t),
    "read_as": lambda c, **t: c.read_as(MODEL, "hello", **t),
    "sound": lambda c, **t: c.sound(MODEL, "rain", **t),
    "enhance": lambda c, **t: c.enhance(MODEL, b"RIFF0000WAVE", **t),
    "create_video": lambda c, **t: c.create_video(MODEL, "a kite", **t),
}


@pytest.mark.parametrize("method", sorted(SDK_CALLS))
def test_the_sdk_sends_the_tag_on_every_inference_method(method):
    seen = Seen()
    with PoolClient(base_url="http://pool", api_key=APP_KEY, transport=httpx.MockTransport(seen)) as client:
        # The stand-in refuses every call once it has seen it: what each method makes of that is not asked.
        with contextlib.suppress(Exception):
            SDK_CALLS[method](client, tag="tenant=42")
        with contextlib.suppress(Exception):
            SDK_CALLS[method](client)
    assert [r.headers.get("X-GPM-Tag") for r in seen.requests] == ["tenant=42", None]


@pytest.mark.parametrize("method", sorted(SDK_CALLS))
async def test_the_async_sdk_sends_the_tag_on_every_inference_method(method):
    seen = Seen()
    client = AsyncPoolClient(base_url="http://pool", api_key=APP_KEY, transport=httpx.MockTransport(seen))
    try:
        with contextlib.suppress(Exception):
            await SDK_CALLS[method](client, tag="tenant=42")
        with contextlib.suppress(Exception):
            await SDK_CALLS[method](client)
    finally:
        await client.aclose()
    assert [r.headers.get("X-GPM-Tag") for r in seen.requests] == ["tenant=42", None], "none sent: no header"


@pytest.mark.parametrize("bad", ["", "two words", "x" * 65, "a/b", 42])
def test_the_sdk_refuses_a_bad_tag_before_sending(bad):
    seen = Seen()
    with PoolClient(base_url="http://pool", api_key=APP_KEY, transport=httpx.MockTransport(seen)) as client:
        for method in ("chat", "create_video"):
            with pytest.raises(ValueError, match="tag"):
                SDK_CALLS[method](client, tag=bad)
    assert seen.requests == []


class Answers(Seen):
    """A pool that answers: a cleaned recording, then its transcription."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pool/status":
            return httpx.Response(200, json={"limits": {}})
        self.requests.append(request)
        if request.url.path == "/v1/audio/enhancements":
            return httpx.Response(200, content=b"RIFF0000WAVE", headers={"content-type": "audio/wav"})
        return httpx.Response(200, json={"text": "shalom"})


def test_the_sdk_passes_the_tag_through_a_chain_of_calls():
    """`transcribe_cleaned` is two requests: each carries the tag. (`ask_about_video`'s chains, which
    need the video decoder, are in test_sdk_video.)"""
    seen = Answers()
    with PoolClient(base_url="http://pool", api_key=APP_KEY, transport=httpx.MockTransport(seen)) as client:
        said = client.transcribe_cleaned(MODEL, b"RIFF0000WAVE", enhance_model=MODEL, tag="tenant=42")
        client.transcribe_cleaned(MODEL, b"RIFF0000WAVE", enhance_model=MODEL)
    assert said.text == "shalom"
    assert [(r.url.path, r.headers.get("X-GPM-Tag")) for r in seen.requests] == [
        ("/v1/audio/enhancements", "tenant=42"), ("/v1/audio/transcriptions", "tenant=42"),
        ("/v1/audio/enhancements", None), ("/v1/audio/transcriptions", None)]


async def test_the_async_sdk_passes_the_tag_through_a_chain_of_calls():
    seen = Answers()
    async with AsyncPoolClient(base_url="http://pool", api_key=APP_KEY, transport=httpx.MockTransport(seen)) as client:
        said = await client.transcribe_cleaned(MODEL, b"RIFF0000WAVE", enhance_model=MODEL, tag="tenant=42")
    assert said.text == "shalom"
    assert [r.headers.get("X-GPM-Tag") for r in seen.requests] == ["tenant=42", "tenant=42"]
