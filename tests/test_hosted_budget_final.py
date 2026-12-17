"""`503 hosted_budget_spent` says whether waiting can help (DBUDGET-FINAL): `final` where no machine
of the pool could serve the request's model, with `Retry-After` at the start of the next UTC day or
month where a `per_day` or `per_month` limit refused it. Where a machine could serve it, the answer
is as before, whatever the limit, and the SDK waits for one.

Through the real router, against a fake provider and a fake engine; nothing spends money.
"""

import asyncio
import datetime
import time

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_client import AsyncPoolClient, PoolClient, PoolUnavailable, RetryPolicy
from gpm_server.router.budgets import seconds_until_reset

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


def hosted_pool(monkeypatch, url, budget):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["llama", "claude"], catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0, "budget": budget}}},
    )


def ask(pool, model):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    return httpx.post(f"{pool.url}/v1/chat/completions", json=body, timeout=30,
                      headers={"Authorization": f"Bearer {APP_KEY}"})


def take_box_down(pool):
    """The box unreachable for a while: a machine that could serve llama, but none ready now."""
    pool.stop_supervisor()
    pool.database.execute("UPDATE hosts SET state = 'unreachable', updated_at = ? WHERE host_id = 'box'",
                          (time.time() + 1,))
    pool.loop.run(pool.state.registry.refresh())


def until_midnight_utc() -> float:
    now = datetime.datetime.now(datetime.timezone.utc)
    following = now.replace(hour=0, minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)
    return (following - now).total_seconds()


# --- the pool's answer ---


def test_a_model_only_a_hosted_api_serves_is_final_and_says_when_the_day_starts_again(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.000001}) as pool:
        pool.reprobe()
        refused = ask(pool, "claude")
        body = refused.json()
        assert refused.status_code == 503 and body["reason"] == "hosted_budget_spent"
        assert body["final"] is True
        expected = until_midnight_utc()
        assert abs(body["retry_after_s"] - expected) < 5
        assert int(refused.headers["retry-after"]) == body["retry_after_s"]
        assert "per_day" in body["detail"] and fake.seen == []


def test_a_per_request_refusal_of_a_model_only_a_hosted_api_serves_is_final(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, {"per_request": 0.000001, "per_day": 1.0}) as pool:
        pool.reprobe()
        refused = ask(pool, "claude")
        body = refused.json()
        assert refused.status_code == 503 and body["reason"] == "hosted_budget_spent"
        assert body["final"] is True and "per_request" in body["detail"]
        assert body["retry_after_s"] == 30, "a per-request limit never starts again: no reset to say"
        assert fake.seen == []


def test_a_per_request_refusal_where_a_machine_could_serve_it_is_waited_out(monkeypatch, provider):
    """The budget stands in no machine's way: the box coming back serves it."""
    fake, url = provider
    with hosted_pool(monkeypatch, url, {"per_request": 0.000001, "per_day": 1.0}) as pool:
        pool.reprobe()
        take_box_down(pool)
        refused = ask(pool, "llama")
        body = refused.json()
        assert refused.status_code == 503 and body["reason"] == "hosted_budget_spent"
        assert "final" not in body and body["retry_after_s"] == 30
        assert fake.seen == []


def test_where_a_machine_could_serve_it_the_answer_is_as_before(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.000001}) as pool:
        pool.reprobe()
        take_box_down(pool)
        refused = ask(pool, "llama")
        body = refused.json()
        assert refused.status_code == 503 and body["reason"] == "hosted_budget_spent"
        assert "final" not in body and body["retry_after_s"] == 30
        assert refused.headers["retry-after"] == "30"


# --- the SDK ---


def test_the_sdk_raises_a_final_refusal_at_once_with_the_default_policy(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.000001}) as pool:
        pool.reprobe()
        client = PoolClient(base_url=pool.url, api_key=APP_KEY)  # waits up to 1800 s by default
        started = time.monotonic()
        with pytest.raises(PoolUnavailable) as caught:
            client.chat("claude", [{"role": "user", "content": "hi"}])
        assert time.monotonic() - started < 1.0
        assert caught.value.reason == "hosted_budget_spent" and "per_day" in caught.value.detail


def test_the_async_sdk_raises_a_final_refusal_at_once(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_request": 0.000001, "per_day": 1.0}) as pool:
        pool.reprobe()

        async def go():
            async with AsyncPoolClient(base_url=pool.url, api_key=APP_KEY) as client:
                return await client.chat("claude", [{"role": "user", "content": "hi"}])

        started = time.monotonic()
        with pytest.raises(PoolUnavailable) as caught:
            asyncio.run(go())
        assert time.monotonic() - started < 1.0
        assert caught.value.reason == "hosted_budget_spent"


def test_the_sdk_still_waits_where_a_machine_could_serve_it(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.000001}) as pool:
        pool.reprobe()
        take_box_down(pool)
        seen: list[str] = []
        client = PoolClient(base_url=pool.url, api_key=APP_KEY,
                            retry_policy=RetryPolicy(max_wait_s=0.6, backoff_initial_s=0.05, backoff_max_s=0.05,
                                              on_wait=lambda reason, *_: seen.append(reason)))
        # The pool asks for 30 s; the SDK waits no longer than max_wait, then looks once more.
        started = time.monotonic()
        with pytest.raises(PoolUnavailable) as caught:
            client.chat("llama", [{"role": "user", "content": "hi"}])
        assert caught.value.reason == "hosted_budget_spent"
        assert seen and seen[0] == "hosted_budget_spent", "waited, as before"
        assert time.monotonic() - started >= 0.5
        refusals = [r for r in pool.wait_for_log(2) if r["reason"] == "hosted_budget_spent"]
        assert len(refusals) >= 2, "asked again after waiting"


# --- when a period starts again ---


def at(text: str) -> float:
    return datetime.datetime.fromisoformat(text).replace(tzinfo=datetime.timezone.utc).timestamp()


def test_a_period_starts_again_at_the_next_utc_day_or_month():
    assert seconds_until_reset("per_day", at("2026-12-17T23:00:00")) == 3600
    assert seconds_until_reset("burst/per_day", at("2026-12-17T00:00:00")) == 86400
    assert seconds_until_reset("per_month", at("2026-12-31T12:00:00")) == 12 * 3600
    assert seconds_until_reset("per_month", at("2027-02-28T00:00:00")) == 86400
    assert seconds_until_reset("per_request", at("2026-12-17T23:00:00")) is None
