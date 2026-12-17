"""A chat request to OpenAI's own API has its `max_tokens` sent as `max_completion_tokens`
(D381): OpenAI's newer and reasoning models refuse the older name, and every OpenAI chat model
takes the newer one. Any other provider is sent the field as the app wrote it.

Through the real router against a fake provider: the `openai` preset's base URL is pointed at the
fake for the test, as a host's provider is read back from its URL. Nothing spends money.
"""

import dataclasses
import json

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import hosted_presets
from gpm_server.engines.hosted import HostedOpenAIEngine, with_completion_limit

CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "claude": {"variants": [
        {"tag": "provider-claude", "engine": "openai-api", "price": {"input": 3.0, "output": 15.0}},
    ]},
}


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi()
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def as_preset(monkeypatch, preset_id, base_url):
    """The preset `preset_id` read back from `base_url`, as a host at the provider's own URL is."""
    monkeypatch.setattr(hosted_presets, "PRESETS", tuple(
        dataclasses.replace(p, base_url=base_url) if p.id == preset_id else p for p in hosted_presets.PRESETS))


def hosted_pool(monkeypatch, url, preset_id="openai"):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    as_preset(monkeypatch, preset_id, f"{url}/v1")
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["llama", "claude"], catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0, "budget": {"per_day": 50.0}}}},
    )


def ask(pool, **extra):
    body = {"model": "claude", "messages": [{"role": "user", "content": "hi"}], **extra}
    return httpx.post(f"{pool.url}/v1/chat/completions", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {APP_KEY}"})


# --- through the router ---


def test_openais_own_api_is_sent_max_completion_tokens(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = ask(pool, max_tokens=300, temperature=0.5)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["max_completion_tokens"] == 300 and "max_tokens" not in sent
        assert sent["temperature"] == 0.5 and sent["model"] == "provider-claude"


def test_where_both_are_named_max_completion_tokens_is_kept_and_max_tokens_dropped(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = ask(pool, max_tokens=300, max_completion_tokens=40)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["max_completion_tokens"] == 40 and "max_tokens" not in sent


def test_a_stream_to_openai_is_renamed_and_still_asked_for_its_usage(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = ask(pool, stream=True, max_tokens=300)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["stream_options"] == {"include_usage": True}
        assert sent["max_completion_tokens"] == 300 and "max_tokens" not in sent
        frames = [f for f in answered.text.split("\n\n") if f.startswith("data: {")]
        assert frames and all(json.loads(f[6:])["choices"] for f in frames), "no usage-only chunk for the app"


def test_a_body_too_large_for_the_loop_is_renamed_too(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        big = [{"role": "user", "content": "x" * 1_100_000}]
        answered = ask(pool, messages=big, max_tokens=7)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["max_completion_tokens"] == 7 and "max_tokens" not in sent


def test_another_openai_format_provider_is_sent_max_tokens_as_written(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, preset_id="groq") as pool:
        pool.reprobe()
        answered = ask(pool, max_tokens=300)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["max_tokens"] == 300 and "max_completion_tokens" not in sent


def test_a_custom_openai_format_provider_is_sent_max_tokens_as_written(monkeypatch, provider):
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    with pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=["llama", "claude"], catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0, "budget": {"per_day": 50.0}}}},
    ) as pool:
        pool.reprobe()
        answered = ask(pool, max_tokens=300)
        assert answered.status_code == 200, answered.text
        sent = fake.seen[-1]["body"]
        assert sent["max_tokens"] == 300 and "max_completion_tokens" not in sent


# --- the engine's hook ---


class _Transport:
    def __init__(self, base_url):
        self.base_url = base_url


class _Host:
    def __init__(self, base_url):
        self.transport = _Transport(base_url)


OPENAI = _Host("https://api.openai.com/v1/")
BODY = json.dumps({"model": "m", "prompt": "hi", "max_tokens": 5}).encode()


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/responses", "/v1/embeddings", "/v1/images/generations"])
def test_no_path_but_chat_is_touched(path):
    assert HostedOpenAIEngine.prepare(path, BODY, OPENAI) == BODY


@pytest.mark.parametrize("host", [_Host("https://api.groq.com/openai/v1"), _Host("https://gateway.example/v1"),
                                  None, object()])
def test_no_other_host_is_touched(host):
    assert HostedOpenAIEngine.prepare("/v1/chat/completions", BODY, host) == BODY


def test_a_gemini_host_inheriting_the_hook_is_not_touched():
    from gpm_server.engines.gemini import GeminiHostedEngine

    assert GeminiHostedEngine.prepare("/v1/chat/completions", BODY, OPENAI) == BODY


def test_the_rename_keeps_everything_else_and_passes_what_it_cannot_read():
    renamed = json.loads(HostedOpenAIEngine.prepare("/v1/chat/completions", BODY, OPENAI))
    assert renamed == {"model": "m", "prompt": "hi", "max_completion_tokens": 5}
    for body in (b"not json", b"[1, 2]", b'{"model": "m"}', b'{"note": "max_tokens"}'):
        assert with_completion_limit(body) == body
    assert json.loads(with_completion_limit(b'{"max_tokens": 1, "max_completion_tokens": 2}')) == \
        {"max_completion_tokens": 2}
