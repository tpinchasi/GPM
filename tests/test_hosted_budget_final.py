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
from gpm_server.config import Budget
from gpm_server.router.budgets import HostedBudgets, seconds_until_reset
from gpm_server.router.dispatch import Need
from gpm_server.serving_plan import compile_policy, parse_serve
from gpm_server.workload_store import Workload, WorkloadStore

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


def until_next(period: str) -> float:
    now = datetime.datetime.now(datetime.timezone.utc)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    following = day + datetime.timedelta(days=1) if period == "day" else \
        (day.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
    return (following - now).total_seconds()


def spend(pool, amount, **limits):
    """What the shared workload has in flight: held against its budget and never settled."""
    assert pool.state.budgets.hold(None, Budget(**limits), amount) is not None


# --- the pool's answer ---


def test_a_model_only_a_hosted_api_serves_is_final_and_says_when_the_day_starts_again(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 1.0, "per_month": 100.0}) as pool:
        pool.reprobe()
        spend(pool, 0.99, per_day=1.0)
        expected = until_next("day")  # before asking: the answer is at most this
        refused = ask(pool, "claude")
        body = refused.json()
        assert refused.status_code == 503 and body["reason"] == "hosted_budget_spent"
        assert body["final"] is True
        assert expected - 5 <= body["retry_after_s"] <= expected + 1
        assert int(refused.headers["retry-after"]) == body["retry_after_s"]
        assert "per_day" in body["detail"] and fake.seen == []


def test_a_day_refused_with_its_month_spent_too_says_when_the_month_starts_again(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.95, "per_month": 0.955}) as pool:
        pool.reprobe()
        spend(pool, 0.9, per_day=1.0)
        expected = until_next("month")
        refused = ask(pool, "claude")  # its worst case, about six cents, fits neither what is left
        body = refused.json()
        assert body["final"] is True and "per_day" in body["detail"], "the day refused it first"
        assert expected - 5 <= body["retry_after_s"] <= expected + 1, "but only the month's start fits it"


def test_a_worst_case_larger_than_a_whole_day_says_no_reset(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 0.01, "per_month": 100.0}) as pool:
        pool.reprobe()
        refused = ask(pool, "claude")  # about six cents, against a day of one
        body = refused.json()
        assert body["final"] is True and body["retry_after_s"] == 30 and "never fits" in body["detail"]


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


# --- when a refused request could fit, per budget ---


def test_a_refused_hold_says_when_it_could_first_fit():
    now = at("2026-12-17T12:00:00")
    budgets = HostedBudgets()
    assert budgets.hold("w", Budget(per_day=1.0, per_month=1.5), 0.9, now=now) is not None
    fits: dict = {}
    assert budgets.hold("w", Budget(per_day=1.0, per_month=1.5), 0.2, now=now, fits_at=fits) is None
    assert fits == {"": now + 12 * 3600}, "the day is spent, the month is not: tomorrow"
    assert budgets.hold("w", Budget(per_day=1.0, per_month=1.0), 0.2, now=now, fits_at=fits) is None
    assert fits == {"": at("2027-01-01T00:00:00")}, "the month is spent too: the month's start"
    assert budgets.hold("w", Budget(per_day=0.1, per_month=5.0), 0.2, now=now, fits_at=fits) is None
    assert fits == {"": None}, "over a whole day by itself: never"
    assert budgets.hold("w", Budget(per_request=0.1, per_day=5.0), 0.2, now=now, fits_at=fits) is None
    assert fits == {"": None}, "over per_request: never"


def test_each_refusing_source_says_its_own_and_the_total_counts():
    now = at("2026-12-17T12:00:00")
    budgets = HostedBudgets()
    total = {"per_day": 10.0, "per_month": 1.0}
    assert budgets.hold("w", Budget(per_day=1.0), 0.9, budget_id="a", total=total, now=now) is not None
    fits: dict = {}
    assert budgets.hold("w", Budget(per_day=1.0), 0.2, budget_id="a", total={"per_day": 10.0, "per_month": 5.0},
                        now=now, fits_at=fits) is None
    assert budgets.hold("w", Budget(per_day=5.0), 0.2, budget_id="b", total=total, now=now, fits_at=fits) is None
    assert fits == {"a": now + 12 * 3600, "b": at("2027-01-01T00:00:00")}, "b's own day is fine; the total's month is not"


# --- what counts as a machine that could serve it ---


def need(model, **more):
    return Need(model=model, **more)


@pytest.fixture
def box_down(monkeypatch, provider):
    _, url = provider
    with hosted_pool(monkeypatch, url, {"per_day": 1.0}) as pool:
        pool.reprobe()
        take_box_down(pool)
        yield pool


def test_a_machine_down_a_substitute_and_a_build_tag_count(box_down):
    state = box_down.state
    assert state.machine_could_serve(need("llama")), "a configured machine down may come back"
    assert state.machine_could_serve(need("llama:7b")), "named by its build's tag"
    assert not state.machine_could_serve(need("claude"))
    assert not state.machine_could_serve(need("provider-claude"))
    assert state.machine_could_serve(need("claude", substitutes=(("llama", 0.0),))), "a substitute a machine serves"


def test_a_model_the_pool_rents_for_counts_with_no_lease_open_but_not_kept_off_rented(box_down):
    state = box_down.state
    assert not state.registry.shared_lease_may_rent()
    state._rented_for_shared = frozenset({"claude"})
    assert state.machine_could_serve(need("claude")), "an operator may open a lease"
    assert state.machine_could_serve(need("provider-claude")), "its build's tag, too"
    assert not state.machine_could_serve(need("claude", kept_off=frozenset({"rented"})))


def add_workload(pool, name, *, parallel=0, serve=None, may_borrow=False):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(
        name=name, model="llama", builds={"llama": "llama:7b"}, latency_s=20, parallel=parallel, kind="roi",
        lease_id=f"lease-{name}", state="serving", workers_per_host=1, hosts_at_start=0,
        plan={"may_borrow": may_borrow}, created_at=now, updated_at=now,
        policy=compile_policy(parse_serve(serve)) if serve is not None else {},
    ))
    pool.loop.run(pool.state.registry.refresh())


def test_a_workloads_shared_machines_count_where_it_may_borrow_or_reserves_them(box_down):
    state = box_down.state
    add_workload(box_down, "w")  # parallel=0: nothing of its own on machines
    assert not state.machine_could_serve(need("llama", workload="w"))
    assert state.machine_could_serve(need("llama", workload="w", may_borrow=True))
    assert not state.machine_could_serve(need("llama", workload="w", may_borrow=True,
                                              borrow_kinds=frozenset({"fixed-remote"})))
    assert state.machine_could_serve(need("llama", workload="w", steady_kinds=frozenset({"local"})))
    add_workload(box_down, "own", parallel=1)
    assert state.machine_could_serve(need("llama", workload="own")), "its own rented machines"
    assert not state.machine_could_serve(need("llama", workload="own", kept_off=frozenset({"rented"})))


def test_a_plans_reserved_stop_gap_machine_counts_though_it_is_down_and_the_request_is_off_rented(box_down):
    """Steady on machines rented for it, kept off them; until_ready names the local machine it
    reserves, which is unreachable: `need.reserved` is scaled to what is ready, so says nothing."""
    state = box_down.state
    add_workload(box_down, "planned", parallel=1, serve={"until_ready": ["local"], "reserve": {"local": 1}})
    assert state.plan_for("planned") is not None
    assert state.machine_could_serve(need("llama", workload="planned", kept_off=frozenset({"rented"})))
    add_workload(box_down, "unplanned", parallel=1)
    assert not state.machine_could_serve(need("llama", workload="unplanned", kept_off=frozenset({"rented"})))
