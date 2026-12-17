"""A refusal because every hosted API that could serve a request is out of money says whether
waiting can help (DOOF-FINAL): `final` where nothing else could ever serve it — no machine of the
pool (D378's count), no hosted API with money — so the SDK raises at once rather than wait out its
`max_wait` for an account that does not fill while it waits. Where anything else could, the
answer is as before.

Through the real router, against a fake provider and a fake engine; nothing spends money.
"""

import time

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_client import PoolClient, PoolUnavailable, RetryPolicy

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


def hosted(host_id, url, priority=100):
    return {"id": host_id, "kind": "hosted", "workers": 4, "capabilities": [], "priority": priority,
            "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}


def hosted_pool(monkeypatch, *urls):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    names = ["provider"] if len(urls) == 1 else [f"p{i}" for i in range(len(urls))]
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["llama", "claude"], catalog=CATALOG,
        extra_hosts=[hosted(name, url, 100 + i) for i, (name, url) in enumerate(zip(names, urls, strict=True))],
        pool_settings={"bursts": {"hosted": {"after_s": 0, "budget": {"per_day": 1.0}}}},
    )


def ask(pool, model):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    return httpx.post(f"{pool.url}/v1/chat/completions", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {APP_KEY}"})


def take_down(pool, host_id, state="unreachable"):
    """A host not ready for a while — unreachable, or starting — listing nothing loaded, as the
    supervisor writes one whose health check failed: it could serve, but not now."""
    pool.stop_supervisor()
    pool.database.execute("UPDATE hosts SET state = ?, resident = '[]', available = '[]', updated_at = ? "
                          "WHERE host_id = ?", (state, time.time() + 1, host_id))
    pool.loop.run(pool.state.registry.refresh())


def logged_reasons(pool, model):
    return [r["reason"] for r in pool.request_log(50) if r["model_requested"] == model]


# --- the pool's answer ---


def test_a_model_only_a_provider_out_of_money_serves_is_final_when_it_says_so_and_after(monkeypatch, provider):
    fake, url = provider
    fake.behaviour = ["out_of_funds"]
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        said = ask(pool, "claude")  # the provider says it, in answer to this request
        body = said.json()
        assert said.status_code == 503 and body["reason"] == "no_eligible_host"
        assert body["final"] is True and body["provider"]["host"] == "provider"
        assert "waiting within the request cannot help" in body["detail"]
        assert body["retry_after_s"] == 30 and said.headers["retry-after"] == "30", \
            "no one knows when credit is added: the reason's own"
        later = ask(pool, "claude")  # known out of money now: nothing is sent to it
        body = later.json()
        assert later.status_code == 503 and body["final"] is True and body["retry_after_s"] == 30
        assert "out of money" in body["detail"] and "Money is back" in body["detail"]
        assert "waiting within the request cannot help" in body["detail"]
        assert len(fake.seen) == 1
        assert logged_reasons(pool, "claude").count("provider_out_of_funds") == 3, "sent once, refused twice"


def test_a_balance_read_at_nothing_is_final_too(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        (host,) = [h for h in pool.state.hosts if h.host_id == "provider"]
        host.out_of_funds, host.out_of_funds_at, host.out_of_funds_by_balance = "$0", time.time(), True
        refused = ask(pool, "claude")
        body = refused.json()
        assert refused.status_code == 503 and body["final"] is True
        assert "its balance was read at nothing" in body["detail"] and fake.seen == []


def test_where_a_machine_could_serve_it_the_answer_is_as_before(monkeypatch, provider):
    fake, url = provider
    fake.behaviour = ["out_of_funds"]
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        take_down(pool, "box")
        for _ in range(2):  # as the provider says it, and once it is known
            refused = ask(pool, "llama")
            body = refused.json()
            assert refused.status_code == 503 and body["provider"]["host"] == "provider"
            assert "final" not in body and body["retry_after_s"] == 30
            assert "waiting within the request cannot help" not in body["detail"]
        assert len(fake.seen) == 1
        assert logged_reasons(pool, "llama").count("provider_out_of_funds") == 3, "sent once, refused twice"


@pytest.mark.parametrize("state", ["unreachable", "preparing"])
def test_where_another_hosted_api_could_serve_it_the_answer_is_as_before(monkeypatch, state):
    """A hosted API with money, unreachable or starting, lists nothing loaded: it still counts,
    both on the request its provider first says it to and on the ones after."""
    loops = [BackgroundLoop(), BackgroundLoop()]
    fakes = [FakeHostedApi(), FakeHostedApi()]
    servers = [ServerHandle(fake.app, loop) for fake, loop in zip(fakes, loops, strict=True)]
    try:
        fakes[0].behaviour = ["out_of_funds"]
        with hosted_pool(monkeypatch, *(server.base_url for server in servers)) as pool:
            pool.reprobe()
            take_down(pool, "p1", state)  # with money, but not ready now: it may come back
            first = ask(pool, "claude")  # p0 says it is out of money in answer to this one
            body = first.json()
            assert first.status_code == 503 and body["provider"] == {
                "host": "p0", "status": 429, "message": body["provider"]["message"]}
            assert "answered 429" in body["detail"]
            assert "final" not in body and body["retry_after_s"] == 30
            later = ask(pool, "claude")  # known out of money now
            body = later.json()
            assert later.status_code == 503 and body["provider"]["host"] == "p0" and "since" in body["detail"]
            assert "final" not in body and body["retry_after_s"] == 30
            assert len(fakes[0].seen) == 1 and fakes[1].seen == []
    finally:
        for server, loop in zip(servers, loops, strict=True):
            server.stop()
            loop.stop()


# --- the SDK ---


def test_the_sdk_raises_a_final_out_of_money_refusal_at_once(monkeypatch, provider):
    fake, url = provider
    fake.behaviour = ["out_of_funds"]
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        client = PoolClient(base_url=pool.url, api_key=APP_KEY)  # waits up to 1800 s by default
        for _ in range(2):  # as the provider says it, and once it is known
            started = time.monotonic()
            with pytest.raises(PoolUnavailable) as caught:
                client.chat("claude", [{"role": "user", "content": "hi"}])
            assert time.monotonic() - started < 1.0
            assert caught.value.final is True and caught.value.reason == "no_eligible_host"
            assert "out of money" in caught.value.detail
        assert len(fake.seen) == 1


def test_the_sdk_still_waits_where_a_machine_could_serve_it(monkeypatch, provider):
    fake, url = provider
    fake.behaviour = ["out_of_funds"]
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        take_down(pool, "box")
        seen: list[str] = []
        client = PoolClient(base_url=pool.url, api_key=APP_KEY,
                            retry_policy=RetryPolicy(max_wait_s=0.6, backoff_initial_s=0.05, backoff_max_s=0.05,
                                                     on_wait=lambda reason, *_: seen.append(reason)))
        with pytest.raises(PoolUnavailable) as caught:
            client.chat("llama", [{"role": "user", "content": "hi"}])
        assert caught.value.final is False and seen, "waited for the machine to come back"
