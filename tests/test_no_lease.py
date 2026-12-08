"""`503 no_lease`: the one "not now" an app is told not to wait out (app contract §2, §4).

The contract and the SDK promised it for years and the router never sent it: a request for a model
no host held, on a pool with no lease open, was answered `preparing`, `hosts_unreachable` or
`no_eligible_host` — all retried — so an app waited its whole `max_wait_s` (30 minutes by default)
for a machine nothing would rent. It is sent exactly when waiting cannot help until an operator
acts; every case where something may still come is answered as before.

Against the real router and fake engines, with the supervisor stopped so the host and lease tables
say exactly what each test needs. Nothing here rents anything.
"""

import time

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_client import PoolClient, PoolUnavailable, RetryPolicy, pool_transport
from gpm_server.db import HostRow, HostTable
from gpm_server.ledger import LeaseStore
from gpm_server.router.registry import CATCH_UP_S
from gpm_server.workload_store import Workload, WorkloadStore

OWNED = "owned-model"
RENTED = "rented-model"
SPARE = "spare-model"

#: Renting set up (D172), against the fake provider: a disk and a most-per-hour.
RENTING = {
    "provider": "fake", "engine": "ollama", "workers": 2,
    "offer_policy": {"min_gpu_memory_gb": 24, "min_disk_gb": 10, "max_all_in_hourly": 0.60},
}
#: A machine of the operator's that is out of service (D99): its models' home, but it serves nothing.
OUT_OF_SERVICE = {"id": "old-box", "kind": "fixed-remote", "disabled": True, "models": [SPARE],
                  "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}


def pool_of(*, rented=RENTING, model_set=(OWNED, RENTED), extra_hosts=(), pool_settings=None, **kwargs):
    """`laptop` holds OWNED; every other model of the set is the rented machines' or nobody's."""
    return pool_harness(
        [EngineSpec(id="laptop", resident={OWNED}, workers=2)],
        model_set=list(model_set),
        pool_settings={"models_per_host": "declared", **(pool_settings or {})},
        host_overrides={"laptop": {"models": [OWNED]}},
        extra_hosts=list(extra_hosts),
        rented=rented,
        **kwargs,
    )


@pytest.fixture
def pool():
    with pool_of() as harness:
        harness.stop_supervisor()
        yield harness


def ask(pool, model, key=APP_KEY, path="/v1/chat/completions"):
    with pool.client(key=key) as client:
        return client.post(path, json={"model": model, "messages": [{"role": "user", "content": "hi"}]})


def open_lease(pool, **overrides):
    args = dict(workers=2, max_hours=2, max_spend=5.0, allow_rent=True)
    args.update(overrides)
    return LeaseStore(pool.database).open(**args)


def seen(pool):
    """The router reads the tables now, rather than at its next poll."""
    pool.loop.run(pool.state.registry.refresh())


def set_host(pool, host_id, state):
    pool.database.execute("UPDATE hosts SET state = ?, updated_at = ? WHERE host_id = ?",
                          (state, time.time() + 1, host_id))
    seen(pool)


def publish_rented(pool, state="preparing", lease_id=None, model=RENTED):
    """A machine the pool rented, holding `model`, as the supervisor publishes one — a parked one is
    published `preparing` too."""
    HostTable(pool.database).publish(HostRow(
        host_id="rented-1", kind="rented-interruptible", transport_type="http", priority=20,
        dial_url="http://127.0.0.1:1", state=state, workers=2, capabilities=(),
        variants={model: ((model, "default", None),)}, resident=frozenset(), lease_id=lease_id,
    ))
    seen(pool)


# --- the answer itself ---


def test_no_lease_for_a_model_only_a_rented_machine_could_hold(pool):
    answer = ask(pool, RENTED)
    assert answer.status_code == 503
    body = answer.json()
    assert body["error"] == "no_capacity" and body["reason"] == "no_lease"
    assert body["retry_after_s"] == 60 and answer.headers["Retry-After"] == "60"
    assert answer.headers["X-GPM-Contract"] == "1"
    assert RENTED in body["detail"] and "lease" in body["detail"]
    assert pool.wait_for_log(1)[0]["reason"] == "no_lease"


def test_no_lease_whether_or_not_any_host_is_ready(pool):
    # With `laptop` ready the request would have been `no_eligible_host`; with it gone, `hosts_unreachable`.
    set_host(pool, "laptop", "unreachable")
    assert ask(pool, RENTED).json()["reason"] == "no_lease"


def test_the_model_a_machine_of_the_operators_holds_is_waited_for_while_it_is_unreachable(pool):
    set_host(pool, "laptop", "unreachable")
    answer = ask(pool, OWNED)
    assert answer.status_code == 503 and answer.json()["reason"] == "hosts_unreachable", "it may come back"


# --- a lease that may rent: waiting helps ---


def test_a_lease_that_may_rent_is_waited_for_before_any_machine_exists(pool):
    open_lease(pool)
    seen(pool)
    answer = ask(pool, RENTED)
    # The lease rents a machine for it, this refusal asking for one (D315): waited out, not `no_lease`.
    assert answer.status_code == 503 and answer.json()["reason"] == "machine_starting"
    set_host(pool, "laptop", "unreachable")
    assert ask(pool, RENTED).json()["reason"] == "machine_starting", "whatever the operator's machines do"


def test_a_lease_opened_a_moment_ago_is_seen_before_the_next_poll():
    with pool_of(pool_settings={"host_table_poll_s": 3600}) as pool:
        pool.stop_supervisor()
        assert ask(pool, RENTED).json()["reason"] == "no_lease"
        open_lease(pool)
        # Within CATCH_UP_S of the router's last look: it waits out the rest and looks again.
        started = time.monotonic()
        assert ask(pool, RENTED).json()["reason"] == "machine_starting", "the lease table, looked at again"
        assert time.monotonic() - started < CATCH_UP_S + 2


def test_a_lease_that_may_not_rent_or_is_past_its_hours_rents_nothing(pool):
    open_lease(pool, allow_rent=False, max_spend=None)
    seen(pool)
    assert ask(pool, RENTED).json()["reason"] == "no_lease"
    lease = open_lease(pool)
    pool.database.execute("UPDATE leases SET opened_at = ? WHERE lease_id = ?", (time.time() - 3 * 3600, lease.lease_id))
    seen(pool)
    assert ask(pool, RENTED).json()["reason"] == "no_lease", "its hours are over; the supervisor closes it next"


def test_a_workloads_lease_is_not_the_shared_pools(pool):
    open_lease(pool, workload="research")
    seen(pool)
    assert ask(pool, RENTED).json()["reason"] == "no_lease"


def test_a_closed_lease_leaves_no_lease(pool):
    lease = open_lease(pool)
    seen(pool)
    assert ask(pool, RENTED).json()["reason"] == "machine_starting"
    LeaseStore(pool.database).close(lease.lease_id, "done")
    seen(pool)
    assert ask(pool, RENTED).json()["reason"] == "no_lease"


def test_a_rented_machine_counts_only_while_a_lease_is_open(pool):
    # Without a lease a rented machine is parked or leaving, and nothing restarts it.
    publish_rented(pool)
    assert ask(pool, RENTED).json()["reason"] == "no_lease"
    lease = open_lease(pool)
    seen(pool)
    answer = ask(pool, RENTED).json()
    assert answer["reason"] == "machine_starting" and "rented-1, rented for it, is starting" in answer["detail"]
    LeaseStore(pool.database).close(lease.lease_id, "done")
    set_host(pool, "laptop", "unreachable")
    assert ask(pool, RENTED).json()["reason"] == "no_lease"


def test_a_rented_machine_holding_what_the_pool_no_longer_rents_counts_while_a_lease_is_open():
    # Bought when a profile held SPARE; the profile has since dropped it, so only this machine does.
    renting = {**RENTING, "model_profiles": {"chat": {RENTED: RENTED}}, "rent_profiles": ["chat"]}
    with pool_of(rented=renting, model_set=(OWNED, RENTED, SPARE), extra_hosts=[OUT_OF_SERVICE]) as pool:
        pool.stop_supervisor()
        publish_rented(pool, model=SPARE)
        assert ask(pool, SPARE).json()["reason"] == "no_lease", "parked, and no lease restarts it"
        open_lease(pool)
        seen(pool)
        assert ask(pool, SPARE).json()["reason"] == "no_eligible_host", "its lease keeps it, and it is coming"


# --- what the pool could never rent ---


def test_a_lease_open_but_no_rented_profile_holds_the_model_is_no_lease():
    renting = {**RENTING, "model_profiles": {"chat": {RENTED: RENTED}}, "rent_profiles": ["chat"]}
    with pool_of(rented=renting, model_set=(OWNED, RENTED, SPARE), extra_hosts=[OUT_OF_SERVICE]) as pool:
        pool.stop_supervisor()
        open_lease(pool)
        seen(pool)
        answer = ask(pool, SPARE)
        assert answer.status_code == 503 and answer.json()["reason"] == "no_lease"
        assert "no machine this pool rents would hold it" in answer.json()["detail"]
        assert ask(pool, RENTED).json()["reason"] == "machine_starting", "the profile's own model is rented"


def test_a_pool_that_rents_nothing_says_no_lease_for_a_model_only_an_out_of_service_host_holds():
    with pool_of(rented=None, model_set=(OWNED, SPARE), extra_hosts=[OUT_OF_SERVICE]) as pool:
        pool.stop_supervisor()
        answer = ask(pool, SPARE)
        assert answer.json()["reason"] == "no_lease"
        assert "rents no machines" in answer.json()["detail"]
        set_host(pool, "laptop", "unreachable")
        assert ask(pool, OWNED).json()["reason"] == "hosts_unreachable"


def test_renting_not_set_up_rents_nothing_whatever_lease_is_open():
    unset = {k: v for k, v in RENTING.items() if k != "offer_policy"}
    with pool_of(rented=unset, model_set=(OWNED, SPARE), extra_hosts=[OUT_OF_SERVICE]) as pool:
        pool.stop_supervisor()
        open_lease(pool)  # opened before renting was taken back: the supervisor rents nothing (D172)
        seen(pool)
        answer = ask(pool, SPARE)
        assert answer.json()["reason"] == "no_lease" and "rents no machines" in answer.json()["detail"]


def test_no_fresh_look_at_the_leases_where_no_lease_could_change_the_answer(monkeypatch):
    """From review: the fresh read is for a lease that could help; where the pool rents no machine
    that would hold the model, `no_lease` is answered from the snapshot without it."""
    with pool_of(rented=None, model_set=(OWNED, SPARE), extra_hosts=[OUT_OF_SERVICE]) as pool:
        pool.stop_supervisor()
        looks = []
        real = pool.state.registry.catch_up

        async def counted(*args, **kwargs):
            looks.append(kwargs.get("fresh"))
            return await real(*args, **kwargs)

        monkeypatch.setattr(pool.state.registry, "catch_up", counted)
        assert ask(pool, SPARE).json()["reason"] == "no_lease"
        assert True not in looks


def test_a_fresh_look_is_taken_where_a_lease_could_help(monkeypatch, pool):
    looks = []
    real = pool.state.registry.catch_up

    async def counted(*args, **kwargs):
        looks.append(kwargs.get("fresh"))
        return await real(*args, **kwargs)

    monkeypatch.setattr(pool.state.registry, "catch_up", counted)
    assert ask(pool, RENTED).json()["reason"] == "no_lease"
    assert True in looks


# --- other sources ---


def test_a_model_a_hosted_burst_serves_is_not_no_lease(monkeypatch):
    monkeypatch.setenv("TEST_HOSTED_KEY", "test-hosted-key")
    catalog = {"hosted-model": {"variants": [
        {"tag": "provider-model", "engine": "openai-api", "price": {"input": 1.0, "output": 2.0}}]}}
    provider = {"id": "provider", "kind": "hosted", "workers": 2, "capabilities": [],
                "transport": {"type": "http", "base_url": "http://127.0.0.1:1/v1", "bearer_env": "TEST_HOSTED_KEY"}}
    burst = {"bursts": {"hosted": {"after_s": 0, "budget": {"per_day": 1.0}}}}
    with pool_of(rented=None, model_set=(OWNED, "hosted-model"), catalog=catalog,
                 extra_hosts=[provider], pool_settings=burst) as pool:
        pool.stop_supervisor()
        set_host(pool, "provider", "unreachable")
        assert ask(pool, "hosted-model").json()["reason"] == "no_eligible_host", "the provider may come back"
    with pool_of(rented=None, model_set=(OWNED, "hosted-model"), catalog=catalog, extra_hosts=[provider]) as pool:
        pool.stop_supervisor()
        # No hosted burst: an app key never reaches the provider, and nothing rents a machine for it.
        assert ask(pool, "hosted-model").json()["reason"] == "no_lease"


def test_a_workload_key_is_never_told_no_lease(pool):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(
        name="research", model=RENTED, builds={RENTED: RENTED}, latency_s=20, parallel=4, kind="roi",
        lease_id="lease-research", state="preparing", workers_per_host=4, hosts_at_start=1, plan={},
        created_at=now, updated_at=now,
    ))
    _, key = store.mint_key("research")
    seen(pool)
    answer = ask(pool, RENTED, key=key)
    assert answer.status_code == 503 and answer.json()["reason"] == "workload_preparing", "its own lease rents for it"


def test_a_request_kept_off_rented_machines_is_not_told_a_lease_is_missing(pool):
    with pool.client() as client:
        answer = client.post("/v1/chat/completions", headers={"X-GPM-Keep-On": "owned"},
                             json={"model": RENTED, "messages": [{"role": "user", "content": "hi"}]})
    assert answer.status_code == 503 and answer.json()["reason"] != "no_lease"


# --- the SDK ---


def test_the_sdk_stops_at_once_on_no_lease(pool):
    waits = []
    policy = RetryPolicy(max_wait_s=60, on_wait=lambda *args: waits.append(args))
    started = time.monotonic()
    with PoolClient(pool.url, api_key=APP_KEY, retry_policy=policy) as client:
        with pytest.raises(PoolUnavailable) as raised:
            client.chat(RENTED, [{"role": "user", "content": "hi"}])
    assert raised.value.reason == "no_lease" and RENTED in (raised.value.detail or "")
    assert waits == [] and time.monotonic() - started < 10


def test_the_sdk_waits_on_no_lease_when_told_to(pool):
    waits = []
    policy = RetryPolicy(max_wait_s=1.0, wait_without_lease=True, on_wait=lambda *args: waits.append(args))
    started = time.monotonic()
    with PoolClient(pool.url, api_key=APP_KEY, retry_policy=policy) as client:
        with pytest.raises(PoolUnavailable) as raised:
            client.chat(RENTED, [{"role": "user", "content": "hi"}])
    assert raised.value.reason == "no_lease"
    assert waits and waits[0][0] == "no_lease" and waits[0][2] <= 1.0, "Retry-After, within max_wait_s"
    assert time.monotonic() - started >= 0.9


def test_the_transport_under_any_client_library_stops_at_once_on_no_lease(pool):
    started = time.monotonic()
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {APP_KEY}"},
                      transport=pool_transport(RetryPolicy(max_wait_s=60))) as client:
        with pytest.raises(PoolUnavailable) as raised:
            client.post("/v1/chat/completions", json={"model": RENTED, "messages": [{"role": "user", "content": "hi"}]})
    assert raised.value.reason == "no_lease" and time.monotonic() - started < 10
