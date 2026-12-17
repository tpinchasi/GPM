"""A model served only by a hosted API its provider said is out of money is not `ready` in
`GET /pool/status`, and `best` moves to the next model on the operator's list (D382): ready means
the router would use it. It reads ready again once the mark is cleared; a machine holding the
model keeps it ready.

Through the real router, against a fake provider and a fake engine; nothing spends money.
"""

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness

CATALOG = {
    "llama": {"variants": [
        {"tag": "llama:7b", "engine": "ollama"},
        {"tag": "provider-llama", "engine": "openai-api", "price": {"input": 1.0, "output": 2.0}},
    ]},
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


def hosted_pool(monkeypatch, url):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["llama", "claude"], catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0, "budget": {"per_day": 1.0}}},
                       "best": {"chat": ["claude", "llama"]}},
    )


def status(pool):
    answer = httpx.get(f"{pool.url}/pool/status", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=10)
    assert answer.status_code == 200, answer.text
    return answer.json()


def provider_host(pool):
    (host,) = [h for h in pool.state.hosts if h.host_id == "provider"]
    return host


def test_a_provider_out_of_money_takes_its_model_out_of_ready_and_best_moves_on(monkeypatch, provider):
    fake, url = provider
    fake.behaviour = ["out_of_funds"]
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        before = status(pool)
        assert before["models"]["claude"]["ready"] is True
        assert before["best"]["chat"]["default"]["choice"] == 1 and "chat" in before["models"]["claude"]["best_for"]

        refused = httpx.post(f"{pool.url}/v1/chat/completions", timeout=30,
                             json={"model": "claude", "messages": [{"role": "user", "content": "hi"}]},
                             headers={"Authorization": f"Bearer {APP_KEY}"})
        assert refused.status_code == 503 and provider_host(pool).out_of_funds is not None

        after = status(pool)
        assert after["models"]["claude"]["ready"] is False, "the router would not send to it"
        assert after["models"]["llama"]["ready"] is True, "a machine holds it: still ready"
        assert after["best"]["chat"]["default"] == {"inputs": [], "input_languages": None, "ready": True,
                                                    "choice": 2, "choices": 2}
        assert "best_for" in after["models"]["llama"] and "best_for" not in after["models"]["claude"]
        said = str(after)
        assert "out of money" not in said and "insufficient_quota" not in said, "the provider's words stay off the status"

        # Money is back: the mark cleared as the operator's word clears it (D164).
        host = provider_host(pool)
        host.out_of_funds = host.out_of_funds_at = None
        again = status(pool)
        assert again["models"]["claude"]["ready"] is True and again["best"]["chat"]["default"]["choice"] == 1


def test_a_balance_read_at_nothing_does_the_same(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        host = provider_host(pool)
        host.out_of_funds, host.out_of_funds_at, host.out_of_funds_by_balance = "$0", 1.0, True
        assert status(pool)["models"]["claude"]["ready"] is False
        assert fake.seen == []
