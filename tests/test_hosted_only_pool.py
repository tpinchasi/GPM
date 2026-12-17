"""A pool with no machines at all (DHOSTED-ONLY): the documented example file,
`server/examples/pool-hosted-only.yaml`, loaded as it is and run — the real router and supervisor —
against fake OpenAI-, Anthropic- and Gemini-format providers. It answers a chat and a picture
from the hosted budget, rents nothing, opens no lease, and its supervisor passes with no host of
its own.
"""

from pathlib import Path

import httpx
import pytest
import yaml
from fakes.fake_gemini_api import KEY as GEMINI_KEY
from fakes.fake_gemini_api import FakeGeminiApi
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import BackgroundLoop, ServerHandle, pool_harness
from gpm_server.config import load_config
from gpm_server.supervisor.control import create_control_app

EXAMPLE = Path(__file__).resolve().parents[1] / "server/examples/pool-hosted-only.yaml"
APP_KEY = "gpma_hosted_only_app"
ADMIN_KEY = "gpmx_hosted_only_admin"


@pytest.fixture
def providers():
    loop = BackgroundLoop()
    openai = FakeHostedApi(models=("your-openai-chat-model", "your-openai-picture-model",
                                   "your-openai-speech-model", "your-openai-transcription-model"))
    anthropic = FakeHostedApi(models=("your-anthropic-chat-model",))
    gemini = FakeGeminiApi(models=("models/your-gemini-chat-model", "models/your-gemini-video-model"))
    servers = {name: ServerHandle(fake.app, loop) for name, fake in
               (("openai", openai), ("anthropic", anthropic), ("gemini", gemini))}
    yield {"openai": openai, "anthropic": anthropic, "gemini": gemini}, {n: s.base_url for n, s in servers.items()}
    for server in servers.values():
        server.stop()
    loop.stop()


def the_example(urls: dict[str, str]) -> dict:
    """The example as written, but for where its providers are and the keys it is opened with:
    each provider is a fake on loopback, at the same path under its address as the real one."""
    raw = yaml.safe_load(EXAMPLE.read_text())
    for host in raw["hosts"]:
        path = httpx.URL(host["transport"]["base_url"]).path
        host["transport"] = {**host["transport"], "type": "http", "base_url": urls[host["id"]] + path}
    raw["auth"] = {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}
    return raw


@pytest.fixture
def pool(monkeypatch, providers):
    fakes, urls = providers
    # The variables the example names for its providers' keys: the fakes' keys, never real ones.
    for name, key in (("OPENAI_API_KEY", KEY), ("ANTHROPIC_API_KEY", KEY), ("GEMINI_API_KEY", GEMINI_KEY)):
        monkeypatch.setenv(name, key)
    with pool_harness([], model_set=[], raw_config=the_example(urls)) as harness:
        harness.reprobe()
        yield harness, fakes


def post(pool, path, **kwargs):
    return httpx.post(f"{pool.url}{path}", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"}, **kwargs)


def test_the_example_loads_with_no_host_of_its_own_and_no_way_to_rent():
    config = load_config(EXAMPLE)
    assert config.rented is None
    assert {h.kind for h in config.hosts} == {"hosted"}
    assert {h.engine for h in config.hosts} == {"openai-api", "anthropic-api", "gemini-api"}
    budget = config.pool.bursts.hosted.budget
    assert (budget.per_request, budget.per_day, budget.per_month) == (2.00, 5.00, 50.00)
    kinds = {kind for name in config.pool.model_set for v in config.catalog[name].variants for kind in v.kinds()}
    assert {"chat", "image", "speech", "transcribe", "video"} <= kinds
    assert all("image" in config.catalog[name].variants[0].inputs for name in ("chat", "chat-small", "chat-google"))
    assert set(config.pool.best) == {"chat", "image", "speech", "transcribe", "video"}
    for operation in ("chat", "speech", "transcribe"):
        assert config.pool.best[operation]["any_input"]["he"], operation
    for host in config.hosts:
        assert host.transport.bearer_env and host.transport.bearer_env.endswith("_API_KEY"), "keys from the environment"


def test_a_chat_and_a_picture_are_answered_from_the_hosted_budget_and_nothing_is_rented(pool):
    harness, fakes = pool
    chat = post(harness, "/v1/chat/completions",
                json={"model": "chat", "messages": [{"role": "user", "content": "Hello?"}]})
    assert chat.status_code == 200, chat.text
    assert chat.json()["choices"][0]["message"]["content"] == "hello from the provider"
    assert chat.headers["x-gpm-host"] == "anthropic" and float(chat.headers["x-gpm-cost-usd"]) > 0
    assert fakes["anthropic"].seen[-1]["path"] == "/v1/messages"

    small = post(harness, "/v1/chat/completions",
                 json={"model": "chat-small", "messages": [{"role": "user", "content": "Hello?"}]})
    assert small.status_code == 200 and small.headers["x-gpm-host"] == "openai"

    picture = post(harness, "/v1/images/generations", json={"model": "picture", "prompt": "a lighthouse at dusk"})
    assert picture.status_code == 200, picture.text
    assert picture.json()["data"] == [{"b64_json": "QUJD"}]
    assert fakes["openai"].seen[-1]["path"] == "/v1/images/generations"

    for _ in range(3):
        harness.reprobe()  # passes with no host of its own: nothing raises, nothing is rented
    supervisor = harness.supervisor
    assert supervisor.fleet is None, "no rented section: no provider, nothing that could rent"
    assert supervisor.leases.all() == [], "no lease is ever opened"
    assert harness.commands_on_hosts == []
    assert [h for h in supervisor.hosts.values() if h.config.kind != "hosted"] == []
    rows = harness.wait_for_log(3)
    assert {r["host_id"] for r in rows} == {"anthropic", "openai"}
    assert all(r["cost_usd"] and r["cost_usd"] > 0 for r in rows), "each paid from the hosted budget"
    spent = supervisor.db.query("SELECT COUNT(*) AS n FROM spend")[0]["n"]
    assert spent == 0, "no rented spending is recorded"
    kinds = [r["kind"] for r in supervisor.db.query("SELECT kind FROM events")]
    assert [k for k in kinds if "rent" in k or "lease" in k] == [], "no rent asked for, refused or set up"
    assert kinds == [], "three passes with nothing to rent, start or report"


def test_status_the_console_and_the_best_models_hold_with_no_machine(pool):
    harness, _ = pool
    told = httpx.get(f"{harness.url}/pool/status", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=10)
    assert told.status_code == 200, told.text
    status = told.json()
    models = status["models"]
    assert set(models) == set(harness.config.pool.model_set)
    assert models["chat"]["ready"] is True and models["picture"]["ready"] is True
    assert sorted(models["voice"]["best_for"]["speech"]) == ["default", "he"]
    assert sorted(models["listener"]["best_for"]["transcribe"]) == ["default", "he"]
    assert status["best"]["chat"]["default"]["ready"] is True
    for operation in ("chat", "speech", "transcribe"):
        hebrew = status["best"][operation]["by_language"]["he"]
        assert hebrew["ready"] is True and hebrew["choice"] == 1, (operation, hebrew)
    assert status["best"]["chat"]["by_language"]["he"]["choices"] == 2, "the file's list of two"
    assert sorted(models["chat"]["best_for"]["chat"]) == ["default", "he"]

    server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
    try:
        with httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=10) as admin:
            for path in ("/pool/status", "/pool/events", "/pool/leases", "/pool/spending", "/ui/"):
                answer = admin.get(path)
                assert answer.status_code == 200, (path, answer.text)
            hosts = admin.get("/pool/status").json()["hosts"]
            assert {h["host_id"] for h in hosts} == {"openai", "anthropic", "gemini"}
            assert admin.get("/pool/leases").json() == {"leases": []}
            assert admin.get("/pool/events").json() == {"events": []}, "nothing to say: no host is missing"
    finally:
        server.stop()
