"""Where a rented machine may be (D392), and the offer policy a model profile states for itself
(D393), as the pool rents: what it asks its provider, what it refuses, what it checks again after the
strategy and after the machine exists, what it bids, and what a change of the file asks to confirm.

The real supervisor's fleet, workloads and control API over the fake provider: no network, no
account, nothing rented.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import textwrap
import time
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fakes.browser import a_browser, open_page
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.config import PoolConfig, load_config
from gpm_server.configplan import RentedNow, plan_changes
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseRefused, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.providers.base import LandedElsewhere, ProviderUnavailable
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.renting import Fleet
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest

ADMIN = "gpmx_multi_admin"
SMALL, LARGE = "small-model", "large-model"


def pool(limits=None, rent=("large",), rented=None, **offer_policy):
    """A pool renting `rent`'s profiles; an owned machine is named for both models, so either set is a valid one."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [SMALL, LARGE], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"], "admin_keys": [ADMIN]},
        "catalog": {SMALL: {"variants": [{"tag": SMALL, "engine": "ollama", "size_gb": 4}]},
                    LARGE: {"variants": [{"tag": LARGE, "engine": "ollama", "size_gb": 30}]}},
        "hosts": [{"id": "owned", "kind": "local", "models": [SMALL, LARGE],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        "limits": limits or {"max_rented_hosts": 3},
        "workloads": {"min_reliability": 0.0},
        "rented": {**({} if "providers" in (rented or {}) else {"provider": "fake"}), "engine": "ollama", "workers": 2, "bidding": {"premium": 0.02},
                   "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60, **offer_policy},
                   "model_profiles": {"small": {SMALL: SMALL}, "large": {LARGE: LARGE}},
                   "rent_profiles": list(rent), **(rented or {})},
    })


def own(**policies):
    return {"profile_offer_policy": policies}


def offer(name, country=None, price=0.20, **said):
    return default_offer(f"o-{name}", f"m-{name}", min_bid_hourly=price,
                         **{"country": country, "disk_gb": 500.0, **said})


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg, offers=()):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        return Fleet(cfg, cfg.rented, FakeProvider(offers=list(offers)), LeaseStore(database), EventLog(database),
                     SpendLedger(database))

    yield build
    for database in databases:
        database.close()


@pytest.fixture
def make_supervisor(tmp_path):
    databases = []

    def build(cfg, offers=()):
        database = Database(tmp_path / f"pool{len(databases)}.sqlite3")
        databases.append(database)
        made = Supervisor(cfg, database)
        made.fleet.provider.offers = list(offers)
        return made

    yield build
    for database in databases:
        database.close()


def lease_on(fleet, **said):
    return fleet.open_lease(**{"workers": 1, "max_hours": 4, "max_spend": 10.0, "allow_rent": True, **said})


def said_of(fleet, kind):
    return [e for e in fleet.events.recent(100) if e["kind"] == kind]


async def acquire_step(fleet):
    return next(s for s in await fleet.plan(0) if s["step"] == "acquire")


# --- where a machine may be ---


async def test_the_cheapest_machine_elsewhere_or_nowhere_said_is_passed_over(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["EU"]),
                       [offer("us", "US", 0.10), offer("unsaid", None, 0.11), offer("de", "DE", 0.30)])
    lease = lease_on(fleet)
    step = await acquire_step(fleet)
    assert step["would_bid"]["country"] == "DE"
    assert step["offers_rejected"]["o-us"] == ["country: US, and only EU is allowed"]
    assert "does not say which country" in step["offers_rejected"]["o-unsaid"][0]
    host = await fleet.rent_one(lease, [])
    assert host.offer.country == "DE"
    rented, = said_of(fleet, "rented")
    assert rented["numbers"]["country"] == "DE" and "in DE" in rented["summary"]


async def test_with_no_limit_a_machine_of_no_country_is_rented_as_before(make_fleet):
    fleet = make_fleet(pool(), [offer("unsaid")])
    assert await fleet.rent_one(lease_on(fleet), []) is not None


async def test_the_provider_is_asked_for_the_countries_with_the_union_as_its_members(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["EU", "US"]), [offer("de", "DE")])
    await acquire_step_with_lease(fleet)
    asked = fleet.provider.queries[-1]
    assert len(asked.allowed_countries) == 28 and {"US", "DE", "FR"} <= set(asked.allowed_countries)
    assert any(f.startswith("in AT, BE") and f.endswith("only") for f in fleet.last_query_filters)
    shut = make_fleet(pool(excluded_countries=["CN"]), [offer("de", "DE")])
    await acquire_step_with_lease(shut)
    assert shut.provider.queries[-1].excluded_countries == ("CN",) and "not in CN" in shut.last_query_filters


async def acquire_step_with_lease(fleet):
    lease_on(fleet)
    return await acquire_step(fleet)


async def test_a_strategy_that_returns_a_machine_elsewhere_is_refused_by_the_supervisor(make_fleet, monkeypatch):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("us", "US")])
    monkeypatch.setattr("gpm_server.supervisor.renting.rank_offers",
                        lambda offers, *a, **k: ([(o, 1.0) for o in offers], {}))
    assert await fleet.rent_one(lease_on(fleet), []) is None
    assert fleet.provider.instances == {} and "create" not in fleet.provider.calls
    assert fleet.last_refusal == "country: US, and only DE is allowed"


@pytest.mark.parametrize("landed", ["US", None])
async def test_a_machine_the_provider_places_elsewhere_or_nowhere_said_is_destroyed_at_once(make_fleet, landed):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    fleet.provider.capabilities = dataclasses.replace(fleet.provider.capabilities, machine_ids_are_machines=False)
    fleet.provider.lands_in = landed
    lease = lease_on(fleet)
    assert await fleet.rent_one(lease, []) is None
    assert fleet.provider.instances == {} and fleet.hosts == {}
    refused, = said_of(fleet, "country_refused")
    assert "it has been destroyed" in refused["summary"]
    # Not created again on the next pass, each one billed for the moment it lives.
    created = fleet.provider.calls.count("create")
    assert await fleet.rent_one(lease, []) is None
    assert fleet.provider.calls.count("create") == created


async def test_a_misplaced_machine_that_cannot_be_destroyed_at_once_is_ended_by_the_next_pass(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    fleet.provider.lands_in, fleet.provider.destroy_failures = "US", 1
    assert await fleet.rent_one(lease_on(fleet), []) is None
    assert len(fleet.provider.instances) == 1 and fleet.hosts == {}, "never a host of the pool's"
    assert "ended by the next pass" in said_of(fleet, "country_refused")[0]["summary"]
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert fleet.provider.instances == {}


async def test_an_avoidance_turned_off_still_keeps_a_misplaced_class_of_machine_from_being_created_again(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"], rented={"teardown": {"avoid_failed_machine_minutes": 0}}),
                       [offer("de", "DE")])
    fleet.provider.lands_in = "US"
    lease = lease_on(fleet)
    await fleet.rent_one(lease, [])
    await fleet.rent_one(lease, [])
    assert fleet.provider.calls.count("create") == 1


async def test_one_listed_machine_whose_create_says_no_country_is_where_its_listing_said(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    fleet.provider.lands_in = None
    assert await fleet.rent_one(lease_on(fleet), []) is not None


async def test_a_plug_in_that_gave_up_a_misplaced_machine_ends_the_round(make_fleet, monkeypatch):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE"), offer("de2", "DE", 0.25)])
    asked = []

    async def create(chosen, spec, bid, **_):
        asked.append(chosen.machine_id)
        raise LandedElsewhere("landed in US-KS-2: it has been destroyed")

    monkeypatch.setattr(fleet.provider, "create", create)
    assert await fleet.rent_one(lease_on(fleet), []) is None
    assert asked == ["m-de"] and "m-de" in fleet.avoided_now(limits_countries=True)


@pytest.mark.parametrize("unanswered", ["listing", "destroy", None])
async def test_a_plug_ins_misplaced_machine_is_made_once_whatever_becomes_of_it_and_charged(make_fleet, monkeypatch,
                                                                                           unanswered):
    """Still there or gone, listed or not: avoided first, ended by its label, its cost its lease's."""
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    provider, lease = fleet.provider, lease_on(fleet)
    made_by, listing = provider.create, provider.list_instances
    made = []

    async def create(*args, **kwargs):
        instance = await made_by(*args, **kwargs)
        made.append(instance)
        if unanswered is None:
            await provider.destroy(instance)
        raise LandedElsewhere("landed in US-KS-2", instance=instance, still_there=unanswered is not None)

    async def no_listing(*args):
        raise ProviderUnavailable("no answer")

    monkeypatch.setattr(provider, "create", create)
    if unanswered == "listing":
        monkeypatch.setattr(provider, "list_instances", no_listing)
    provider.destroy_failures = 1 if unanswered == "destroy" else 0
    for _ in range(4):
        assert await fleet.rent_one(lease, []) is None
    assert len(made) == 1 and fleet.hosts == {}
    held_back = fleet.unended_refusal(fleet.connection) is not None
    assert held_back == (unanswered is not None), "nothing is rented beside one that may still bill"
    assert [(row["instance_id"], row["lease_id"]) for row in fleet.spend.awaited()] == [
        (made[0].instance_id, lease.lease_id)], "asked for until its provider says what it cost"
    monkeypatch.setattr(provider, "list_instances", listing)
    await fleet.sweep_orphans()
    assert provider.instances == {}


async def test_a_misplaced_class_of_machine_is_barred_only_to_searches_that_limit_countries(make_fleet):
    values = own(large={"allowed_countries": ["DE"]})
    fleet = make_fleet(pool(rent=("large", "small"), rented=values), [offer("de", "DE")])
    fleet.provider.lands_in = "US"
    await fleet.rent_one(lease_on(fleet), [])
    limited, free = fleet.rented.policy_of("large"), fleet.rented.policy_of("small")
    assert "m-de" in fleet._policy_with_avoided(limited).avoid_machines
    assert "m-de" not in fleet._policy_with_avoided(free).avoid_machines and "m-de" not in fleet.avoided_now()
    again = Fleet(fleet.config, fleet.rented, fleet.provider, fleet.leases, fleet.events, fleet.spend)
    assert "m-de" in again.avoided_now(limits_countries=True), "kept through a restart, as what it is"
    assert "m-de" not in again.avoided_now()


async def test_a_machine_later_said_to_be_elsewhere_is_destroyed(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    lease = lease_on(fleet)
    host = await fleet.rent_one(lease, [])
    fleet.provider.instances[host.instance.instance_id].country = "US"
    fleet.provider.offers = []
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.released and fleet.provider.instances == {}
    refused, = said_of(fleet, "country_refused")
    assert "was rented in DE" in refused["summary"] and refused["numbers"]["country"] == "US"


def restarted(fleet):
    """The next supervisor's fleet, over the same provider and the hosts this one published."""
    rows = [SimpleNamespace(host_id=h.host_id, lease_id=h.lease_id, hourly_rate=h.bid_hourly,
                            provider_ref=json.loads(json.dumps(fleet.published_ref(h)))) for h in fleet.hosts.values()]
    return Fleet(fleet.config, fleet.rented, fleet.provider, fleet.leases, fleet.events, fleet.spend), rows


@pytest.mark.parametrize("after_a_restart", [False, True])
async def test_a_machine_found_elsewhere_is_out_of_service_and_destroyed_until_it_is_gone(make_fleet, after_a_restart):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    host = await fleet.rent_one(lease_on(fleet), [])
    host.state, provider = "ready", fleet.provider
    provider.instances[host.instance.instance_id].country = "US"
    provider.offers, provider.destroy_failures = [], 4
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.state == "draining" and not host.released, "the router sends it nothing more"
    if after_a_restart:
        fleet, rows = restarted(fleet)
        assert await fleet.adopt(rows) == [host.host_id]
        host = fleet.hosts[host.host_id]
        assert host.state == "draining", "never taken back into service"
    for _ in range(3):
        # A request still on it is not waited for.
        await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, busy={host.host_id: 1})
        assert host.state == "draining" and len(provider.instances) == 1
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, busy={host.host_id: 1})
    assert host.released and provider.instances == {} and provider.calls.count("destroy") == 5
    assert len(said_of(fleet, "country_refused")) == 1


async def test_a_parked_machine_that_must_go_is_never_restarted_and_bills_as_parked(make_fleet):
    fleet = make_fleet(pool(), [offer("us", "US")])
    lease = lease_on(fleet)
    host = await fleet.rent_one(lease, [])
    await fleet.provider.stop(host.instance)
    host.state, host.parked_at = "parked", time.time()
    fleet.rented.offer_policy.excluded_countries = ["US"]
    fleet.provider.destroy_failures = 1
    assert await fleet.restart_parked(lease) is None and host.state == "parked" and not host.released
    fleet.rented.offer_policy.excluded_countries = None
    assert await fleet.restart_parked(lease) is None and "start" not in fleet.provider.calls
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.released and len(said_of(fleet, "country_refused")) == 1


async def test_nothing_more_is_rented_where_a_given_up_machine_could_not_be_ended(make_fleet):
    offers = [offer(f"n{i}", "DE", 0.20 + i / 100) for i in range(5)]
    fleet = make_fleet(pool(limits={"max_rented_hosts": 1}, allowed_countries=["DE"]), offers)
    fleet.provider.lands_in, fleet.provider.destroy_failures = "US", 1000
    lease_on(fleet)
    for _ in range(7):
        await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert fleet.provider.calls.count("create") == 1 and len(fleet.provider.instances) == 1
    said = [e for e in said_of(fleet, "rent_refused") if "has not ended 1 machine(s)" in e["summary"]]
    assert len(said) == 1, "once, in words"
    assert "has not ended 1 machine(s)" in fleet.last_refusal
    assert "has not ended" in (await acquire_step(fleet))["refused_by_caps"]
    fleet.provider.destroy_failures, fleet.provider.lands_in = 0, "DE"
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert [h.offer.country for h in fleet.hosts.values()] == ["DE"], "lifted by itself"


async def test_each_lease_a_stray_holds_back_is_told_once(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE"), offer("de2", "DE", 0.3)])
    fleet.provider.lands_in, fleet.provider.destroy_failures = "US", 1000
    first, second = lease_on(fleet), lease_on(fleet)
    for _ in range(3):
        await fleet.rent_one(first, [])
        await fleet.rent_one(second, [])
    said = [e["lease_id"] for e in said_of(fleet, "rent_refused") if "has not ended" in e["summary"]]
    assert sorted(said) == sorted([first.lease_id, second.lease_id]) and first.lease_id != second.lease_id


async def test_a_stray_its_provider_no_longer_lists_holds_nothing_back(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE"), offer("de2", "DE", 0.3)])
    fleet.provider.lands_in, fleet.provider.destroy_failures = "US", 1
    await fleet.rent_one(lease_on(fleet), [])
    assert fleet.unended_refusal(fleet.connection) is not None
    fleet.provider.instances.clear()  # gone by another hand
    await fleet.sweep_orphans()
    assert fleet.unended_refusal(fleet.connection) is None


async def test_a_stray_at_one_provider_does_not_stop_renting_at_another(make_fleet):
    cfg = pool(rented={"providers": {"one": {"type": "fake"}, "two": {"type": "fake-two"}}},
               allowed_countries=["DE"])
    fleet = make_fleet(cfg, [])
    first, second = (FakeProvider(offers=[offer(name, "DE", price)]) for name, price in (("a", 0.10), ("b", 0.30)))
    fleet.providers.clear()
    fleet.providers.update(one=first, two=second)
    first.lands_in, first.destroy_failures = "US", 1000
    lease = lease_on(fleet)
    assert await fleet.rent_one(lease, []) is None and len(first.instances) == 1
    first.offers = [offer("c", "DE", 0.11)]
    host = await fleet.rent_one(lease, [])
    assert host is not None and host.offer.connection == "two" and first.calls.count("create") == 1


async def test_a_host_the_pool_keeps_is_no_stray_though_a_destroy_of_it_once_failed(make_fleet):
    fleet = make_fleet(pool(), [offer("n")])
    host = await fleet.rent_one(lease_on(fleet), [])
    fleet.provider.destroy_failures = 1
    await fleet.destroy(host, "idle")
    assert not host.released and fleet.unended_refusal(fleet.connection) is None


async def test_a_change_of_the_policy_alone_ends_no_machine_the_pool_holds(make_fleet):
    fleet = make_fleet(pool(), [offer("us", None)])
    host = await fleet.rent_one(lease_on(fleet), [])
    fleet.rented.offer_policy.allowed_countries = ["DE"]
    fleet.provider.instances[host.instance.instance_id].country = "US"  # said only now
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert not host.released and host.offer.country == "US", "learned, and kept with the machine"


async def test_a_parked_machine_its_search_no_longer_allows_is_released_not_restarted(make_fleet):
    fleet = make_fleet(pool(), [offer("us", "US")])
    lease = lease_on(fleet)
    host = await fleet.rent_one(lease, [])
    await fleet.provider.stop(host.instance)
    host.state, host.parked_at = "parked", time.time()
    fleet.rented.offer_policy.excluded_countries = ["US"]
    assert await fleet.restart_parked(lease) is None
    assert host.released and "start" not in fleet.provider.calls


async def a_parked_machine_of_no_country(make_fleet, monkeypatch, status):
    """One parked before its country was kept, whose search now limits countries."""
    fleet = make_fleet(pool(), [offer("us", None)])
    lease = lease_on(fleet)
    host = await fleet.rent_one(lease, [])
    await fleet.provider.stop(host.instance)
    host.state, host.parked_at = "parked", time.time()
    fleet.rented.offer_policy.allowed_countries = ["DE"]
    if status is None:
        async def silent(instance):
            raise ProviderUnavailable("no answer")
        monkeypatch.setattr(fleet.provider, "status", silent)
    else:
        fleet.provider.instances[host.instance.instance_id].country = status[0]
    fleet.provider.offers = [offer("us", "DE")]
    return fleet, host, await fleet.restart_parked(lease)


async def test_a_parked_machine_of_no_known_country_waits_for_its_providers_answer(make_fleet, monkeypatch):
    fleet, host, restarted = await a_parked_machine_of_no_country(make_fleet, monkeypatch, None)
    assert restarted is None and host.state == "parked" and not host.released
    for _ in range(3):
        await fleet.restart_parked(fleet.leases.get(host.lease_id))
    assert len(said_of(fleet, "park_restart_refused")) == 1, "said once, not at every attempt"
    assert "could not be asked where it is" in said_of(fleet, "park_restart_refused")[0]["summary"]


@pytest.mark.parametrize("answered, kept", [("DE", True), ("US", False), (None, False)])
async def test_and_is_restarted_or_released_by_what_it_answers(make_fleet, monkeypatch, answered, kept):
    fleet, host, restarted = await a_parked_machine_of_no_country(make_fleet, monkeypatch, (answered,))
    assert (restarted is host, host.released) == (kept, not kept)
    assert not kept or host.offer.country == "DE"


async def test_an_outbid_machine_its_search_no_longer_allows_is_not_bid_for_again(make_fleet):
    fleet = make_fleet(pool(), [offer("us", "US")])
    host = await fleet.rent_one(lease_on(fleet), [])
    fleet.rented.offer_policy.excluded_countries = ["US"]
    fleet.provider.evict(host.instance.instance_id)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.released and "set_bid" not in fleet.provider.calls


async def test_the_country_is_kept_in_the_machines_record_beside_its_offer(make_fleet):
    fleet = make_fleet(pool(allowed_countries=["DE"]), [offer("de", "DE")])
    ref = fleet.published_ref(await fleet.rent_one(lease_on(fleet), []))
    assert ref["offer_beside"]["country"] == "DE" and "country" not in ref["offer"], "an older release still adopts it"


async def test_the_market_preview_says_each_offers_country(make_fleet):
    fleet = make_fleet(pool(), [offer("de", "DE"), offer("unsaid")])
    best = (await fleet.market_preview())["best"]
    assert {row["machine"]: row["country"] for row in best} == {"m-de": "DE", "m-unsaid": None}
    limited = await fleet.market_preview(offer_policy={"allowed_countries": ["DE"]})
    assert limited["rejected_by_reason"] == {"country": 1}


# --- a profile's own offer policy ---


async def test_only_the_profile_that_states_a_ceiling_may_pay_it(make_fleet):
    dear = [offer("dear", price=1.50, on_demand_hourly=9.0)]
    refused = make_fleet(pool(), dear)
    assert await refused.rent_one(lease_on(refused), []) is None
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0})), dear)
    host = await fleet.rent_one(lease_on(fleet), [])
    assert host is not None and host.profile == "large"
    assert host.bid_hourly == pytest.approx(1.52), "bid past the pool-wide ceiling, not clamped to it"
    assert fleet.provider.queries[-1].max_all_in_hourly == 2.0
    other = make_fleet(pool(rent=("small",), rented=own(large={"max_all_in_hourly": 2.0})), dear)
    assert await other.rent_one(lease_on(other), []) is None, "every other profile keeps the pool-wide one"
    assert other.provider.queries[-1].max_all_in_hourly == 0.60


async def test_a_profiles_lower_ceiling_holds_its_bid_down(make_fleet):
    fleet = make_fleet(pool(rented={**own(large={"max_all_in_hourly": 0.30}), "bidding": {"premium": 5.0}}),
                       [offer("n", price=0.20, on_demand_hourly=9.0, storage_hourly=0.0)])
    host = await fleet.rent_one(lease_on(fleet), [])
    assert host.bid_hourly <= 0.30


async def test_a_leases_own_ceiling_still_tightens_a_profiles(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0})), [offer("dear", price=1.50, on_demand_hourly=9.0)])
    lease = lease_on(fleet, max_all_in_hourly=1.0)
    assert await fleet.rent_one(lease, []) is None or next(iter(fleet.hosts.values())).bid_hourly <= 1.0
    with pytest.raises(LeaseRefused, match=r"above the pool's \$2.000/h"):
        lease_on(fleet, max_all_in_hourly=2.5)


async def test_the_pools_burn_cap_still_bounds_a_profile_that_may_pay_more(make_fleet):
    fleet = make_fleet(pool(limits={"max_rented_hosts": 3, "max_hourly_burn": 1.0},
                            rented=own(large={"max_all_in_hourly": 2.0})), [offer("dear", price=1.50, on_demand_hourly=9.0)])
    assert await fleet.rent_one(lease_on(fleet), []) is None
    assert "1.0" in fleet.last_refusal and fleet.provider.instances == {}


def test_the_worst_case_is_counted_at_the_highest_ceiling_any_profile_states(make_fleet):
    assert make_fleet(pool()).worst_case_hourly() == pytest.approx(1.80)
    assert make_fleet(pool(rented=own(small={"max_all_in_hourly": 2.0}))).worst_case_hourly() == pytest.approx(6.0)
    assert make_fleet(pool(rented=own(small={"max_all_in_hourly": 0.1}))).worst_case_hourly() == pytest.approx(1.80)


async def test_the_search_the_disk_and_every_filter_are_the_profiles(make_fleet):
    fleet = make_fleet(pool(min_reliability=0.95, min_ram_gb=8, rented=own(large={
        "min_disk_gb": 200, "min_ram_gb": 64, "min_download_mbps": 400, "min_reliability": 0.5, "verified_only": False,
        "excluded_countries": ["CN"]})),
        [offer("n", "DE", reliability=0.6, verified=False, ram_gb=128.0)])
    host = await fleet.rent_one(lease_on(fleet), [])
    asked = fleet.provider.queries[-1]
    assert (asked.min_disk_gb, asked.min_ram_gb, asked.min_download_mbps, asked.min_reliability, asked.verified_only,
            asked.excluded_countries) == (200, 64, 400, 0.5, False, ("CN",))
    assert host.disk_gb == 200 and fleet.provider.instances[host.instance.instance_id].spec.disk_gb == 200


@pytest.mark.parametrize("stated", [
    {"allowed_countries": None}, {"excluded_countries": ["FR"]}, {"allowed_countries": ["DE", "CN"]},
    {"allowed_countries": ["EU", "CN"], "max_all_in_hourly": 5.0}])
async def test_no_profile_widens_the_pools_countries(make_fleet, make_supervisor, stated):
    """For the shared lease, and for a workload naming the profile."""
    offers = [offer("cn", "CN", 0.10), offer("unsaid", None, 0.11), offer("de", "DE", 0.30)]
    cfg = pool(rented=own(large=stated), allowed_countries=["DE"])
    fleet = make_fleet(cfg, offers)
    host = await fleet.rent_one(lease_on(fleet), [])
    assert host.offer.country == "DE" and fleet.provider.queries[-1].allowed_countries == ("DE",)
    assert (await fleet.market_preview())["offer_policy"]["allowed_countries"] == ["DE"]
    sup = make_supervisor(cfg, offers)
    workload, plan = await create(sup, "large")
    assert plan["first_host"]["country"] == "DE"
    rented = await sup.fleet.rent_one(sup.leases.get(workload.lease_id), [], workload=workload.name,
                                      group=workload.groups[0].key)
    assert rented.offer.country == "DE" and sup.fleet.policy_of_host(rented).allowed_countries == ["DE"]


async def test_the_preview_refuses_typed_countries_the_next_profile_leaves_none_of(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"allowed_countries": ["DE"]})), [offer("de", "DE")])
    assert (await fleet.market_preview())["next_host"]["countries"] == "in DE only"
    with pytest.raises(ValueError, match="no country is left"):
        await fleet.market_preview(offer_policy={"allowed_countries": ["US"]})


async def test_what_the_models_need_still_raises_a_profiles_own_minimum(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"min_disk_gb": 1, "min_gpu_memory_gb": 1})), [offer("n")])
    policy = fleet.next_host_policy()
    assert policy.min_disk_gb > 30 and policy.min_gpu_memory_gb > 30, "30 GB of models"


async def test_an_outbid_machine_is_won_back_within_its_profiles_ceiling(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0, "verified_only": False})),
                       [offer("dear", price=1.0, on_demand_hourly=9.0, verified=False)])
    host = await fleet.rent_one(lease_on(fleet), [])
    fleet.provider.set_floor("m-dear", 1.50)
    fleet.provider.evict(host.instance.instance_id)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert not host.released and host.bid_hourly == pytest.approx(1.52)


async def test_a_parked_machine_is_restarted_within_its_profiles_ceiling(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0, "verified_only": False})),
                       [offer("dear", price=1.0, on_demand_hourly=9.0, verified=False)])
    lease = lease_on(fleet)
    host = await fleet.rent_one(lease, [])
    await fleet.provider.stop(host.instance)
    host.state, host.parked_at = "parked", time.time()
    assert await fleet.restart_parked(lease) is host
    assert host.bid_hourly == pytest.approx(1.02)


async def test_a_spot_price_past_its_profiles_ceiling_is_let_go_and_under_it_kept(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0})),
                       [offer("spot", price=1.0, on_demand_hourly=9.0, bidding=False)])
    host = await fleet.rent_one(lease_on(fleet), [])
    assert fleet.provider.instances[host.instance.instance_id].max_price > 0.60, "told the profile's most"
    fleet.provider.set_spot_price(host.instance.instance_id, 1.8)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.state not in ("draining", "released")
    fleet.provider.set_spot_price(host.instance.instance_id, 2.5)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert host.state in ("draining", "released") or host.released


async def test_a_bid_is_weighed_against_a_fixed_price_by_the_profiles_ceiling(make_fleet):
    """Weighed at the pool-wide $0.60, the bid it could not win for would look the cheaper."""
    fleet = make_fleet(pool(rented={**own(large={"max_all_in_hourly": 2.0}), "mode": "cheaper"}), [
        offer("bid", price=1.5, on_demand_hourly=9.0),
        offer("fixed", price=1.0, on_demand_hourly=1.0, interruptible=False)])
    host = await fleet.rent_one(lease_on(fleet), [])
    assert host.offer.machine_id == "m-fixed"


async def test_a_held_machine_is_priced_for_its_profiles_own_disk(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"min_disk_gb": 400})), [offer("n", storage_per_gb_hourly=0.001)])
    wide, = await fleet._offers(fresh=True)
    its_own, = await fleet._offers(fresh=True, held_to=fleet.rented.policy_of("large"))
    assert (wide.storage_hourly, its_own.storage_hourly) == (pytest.approx(0.02), pytest.approx(0.4))


async def test_the_preview_and_the_plan_search_by_the_next_profiles_own_values(make_fleet):
    fleet = make_fleet(pool(rented=own(large={"max_all_in_hourly": 2.0})), [offer("dear", price=1.50, on_demand_hourly=9.0)])
    lease_on(fleet)
    assert (await acquire_step(fleet))["would_bid"]["bid"] == pytest.approx(1.52)
    market = await fleet.market_preview(offer_policy={"max_all_in_hourly": 0.10})
    assert market["passed"] == 1 and market["policy"]["max_all_in_hourly"] == 2.0
    assert market["next_host"]["own_policy"] == {"max_all_in_hourly": 2.0}
    assert market["saved"]["offer_policy"]["max_all_in_hourly"] == 0.60, "the form still edits the pool-wide one"


async def create(supervisor, profile, model=LARGE, max_spend=9.0):
    req = WorkloadRequest.of("w", [ModelTarget(model, 30.0, 1)], 1.0, max_spend=max_spend, profile=profile)
    workload, _, plan, _ = await supervisor.workloads.create(req)
    supervisor.fleet.workloads = {workload.name: workload}
    return workload, plan


async def test_a_workload_naming_the_profile_is_planned_and_rented_by_its_values(make_supervisor):
    offers = [offer("us", "US", 1.0, on_demand_hourly=9.0), offer("de", "DE", 1.5, on_demand_hourly=9.0)]
    values = own(large={"max_all_in_hourly": 2.0, "allowed_countries": ["EU"]})
    sup = make_supervisor(pool(rented=values), offers)
    unnamed = await sup.workloads.plan(WorkloadRequest.of("w", [ModelTarget(LARGE, 30.0, 1)], 1.0, max_spend=9.0))
    assert "no machine on the market passes" in unnamed["refused"], "naming no profile: the pool-wide ceiling"
    workload, plan = await create(sup, "large")
    assert plan["refused"] is None and plan["first_host"]["machine"] == "m-de" and plan["first_host"]["country"] == "DE"
    fleet = sup.fleet
    host = await fleet.rent_one(sup.leases.get(workload.lease_id), [], workload=workload.name,
                                group=workload.groups[0].key)
    assert host is not None and host.offer.country == "DE" and host.bid_hourly > 0.60
    assert fleet.policy_of_host(host).max_all_in_hourly == 2.0, "re-bid and restarted by the same"


async def test_a_workload_whose_profile_is_gone_is_held_to_the_pool_wide_policy(make_supervisor):
    sup = make_supervisor(pool(rented=own(large={"max_all_in_hourly": 2.0})), [offer("n", price=1.5, on_demand_hourly=9.0)])
    workload, _ = await create(sup, "large")
    sup.config.rented.profile_offer_policy.pop("large")
    assert await sup.fleet.rent_one(sup.leases.get(workload.lease_id), [], workload=workload.name,
                                    group=workload.groups[0].key) is None


# --- a change of the file ---


def changes(before, after, held=()):
    return {c.kind: c for c in plan_changes(before, after, list(held))}


def test_raising_a_profiles_ceiling_is_a_loosening_confirmed_with_its_value():
    raised = changes(pool(), pool(rented=own(large={"max_all_in_hourly": 2.0})))["max_all_in_hourly_raised"]
    assert raised.requires_retype == "2.000" and "profile large goes from $0.600/h to $2.000/h" in raised.detail
    assert "a workload created naming the profile, by a provisioning key too" in raised.detail
    again = changes(pool(rented=own(large={"max_all_in_hourly": 2.0})), pool(rented=own(large={"max_all_in_hourly": 3.0})))
    assert again["max_all_in_hourly_raised"].requires_retype == "3.000"


def test_taking_a_profiles_lower_ceiling_away_is_a_loosening_and_a_higher_ones_is_not():
    low, high = (pool(rented=own(large={"max_all_in_hourly": p})) for p in (0.2, 2.0))
    assert changes(low, pool())["max_all_in_hourly_raised"].requires_retype == "0.600"
    lowered = changes(high, pool(), [RentedNow("r-1", 1.5, profile="large"), RentedNow("r-2", 1.5, profile="small")])
    assert lowered["max_all_in_hourly_lowered"].requires_retype is None
    assert "r-1" in lowered["max_all_in_hourly_lowered"].detail and "r-2" not in lowered["max_all_in_hourly_lowered"].detail


def test_a_pool_wide_change_is_said_once_and_not_for_a_profile_that_states_its_own():
    values = own(large={"max_all_in_hourly": 2.0}, small={"min_ram_gb": 32})
    found = [c for c in plan_changes(pool(rented=values), pool(rented=values, max_all_in_hourly=0.9), [])
             if c.kind.startswith("max_all_in_hourly")]
    assert len(found) == 1 and "profile" not in found[0].detail


@pytest.mark.parametrize("before, after, loosened", [
    ({}, {"allowed_countries": ["US"]}, False), ({"allowed_countries": ["US"]}, {}, True),
    ({"allowed_countries": ["US"]}, {"allowed_countries": ["US", "DE"]}, True),
    ({"allowed_countries": ["EU"]}, {"allowed_countries": ["DE"]}, False),
    ({"excluded_countries": ["CN", "RU"]}, {"excluded_countries": ["CN"]}, True),
    ({"allowed_countries": ["US"]}, {"excluded_countries": ["DE"]}, True),
])
def test_widening_where_machines_may_be_is_a_loosening(before, after, loosened):
    kind = "countries_widened" if loosened else "countries_narrowed"
    for change in (changes(pool(**before), pool(**after))[kind],
                   changes(pool(rented=own(large={"min_ram_gb": 1, **before})),
                           pool(rented=own(large={"min_ram_gb": 1, **after})))[kind]):
        assert change.requires_retype == ("countries" if loosened else None)
        assert ("by a provisioning key too" in change.detail) == ("profile large" in change.detail)


@pytest.mark.parametrize("before, after, stated, said", [
    # The search's list changes; the profile's own holds its machines where they were, or does not.
    (["DE"], ["DE", "FR"], {"allowed_countries": ["EU"]}, "widened"),
    (["DE", "FR"], ["DE"], {"allowed_countries": ["EU"]}, "narrowed"),
    (["DE"], None, {"excluded_countries": ["FR"]}, "widened"),
    (["DE"], ["DE", "FR"], {"allowed_countries": ["DE"]}, None),
])
def test_a_profiles_countries_are_planned_by_what_both_limits_leave(before, after, stated, said):
    old, new = (pool(rented=own(large=stated), **({"allowed_countries": c} if c else {})) for c in (before, after))
    found = [c for c in plan_changes(old, new, []) if c.kind.startswith("countries") and "profile large" in c.detail]
    assert [c.kind for c in found] == ([f"countries_{said}"] if said else [])
    assert all(c.requires_retype == ("countries" if said == "widened" else None) for c in found)


def test_a_profiles_own_wider_list_within_the_pools_is_no_loosening():
    found = plan_changes(pool(allowed_countries=["DE"]),
                         pool(rented=own(large={"allowed_countries": ["DE", "CN"]}), allowed_countries=["DE"]), [])
    assert [(c.kind, c.requires_retype) for c in found] == [("profile_setup", None)], "said, and nothing to confirm"


def test_every_other_value_a_profile_states_is_said():
    (change,) = plan_changes(pool(), pool(rented=own(large={"min_ram_gb": 64})), [])
    assert change.kind == "profile_setup" and "its own min_ram_gb, 64" in change.detail


POOL_YAML = textwrap.dedent(f"""
    pool: {{ name: t, model_set: [{SMALL}, {LARGE}], models_per_host: declared }}
    auth: {{ app_keys: [gpma_t], admin_keys: [{ADMIN}] }}
    catalog:
      {SMALL}: {{ variants: [{{ tag: {SMALL}, engine: ollama, size_gb: 4 }}] }}
      {LARGE}: {{ variants: [{{ tag: {LARGE}, engine: ollama, size_gb: 30 }}] }}
    hosts: []
    limits: {{ max_rented_hosts: 3 }}
    rented:
      provider: fake
      engine: ollama
      workers: 2
      offer_policy: {{ min_disk_gb: 20, max_all_in_hourly: 0.6, allowed_countries: [US] }}
      search_profiles:
        night: {{ min_disk_gb: 20, max_all_in_hourly: 0.6, allowed_countries: [US] }}
      model_profiles:
        small: {{ {SMALL}: {SMALL} }}
        large: {{ {LARGE}: {LARGE} }}
      rent_profiles: [small, large]
      profile_offer_policy: {{ large: {{ max_all_in_hourly: 2.0 }} }}
""").strip()


@pytest.fixture
def served(tmp_path):
    loop, held = BackgroundLoop(), []

    def start(text=POOL_YAML):
        path = tmp_path / "pool.yaml"
        path.write_text(f"{text}\nrequest_log: {tmp_path / 'gpm.sqlite3'}\n")
        database = Database(tmp_path / "gpm.sqlite3")
        supervisor = Supervisor(load_config(path), database, config_path=str(path))
        server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
        held.append((server, database))
        return supervisor, httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {ADMIN}"},
                                        timeout=30), path

    yield start
    for server, database in held:
        server.stop()
        database.close()
    loop.stop()


def test_the_console_shows_a_profiles_own_values_and_its_save_keeps_them(served):
    supervisor, api, path = served()
    status = api.get("/pool/status").json()
    assert {p["name"]: p["offer_policy"] for p in status["engine"]["profiles"]} == {
        "small": {}, "large": {"max_all_in_hourly": 2.0}}
    assert status["limits"]["per_host_ceiling"] == 2.0 and status["limits"]["worst_case_hourly"] == pytest.approx(6.0)
    same = {"profiles": {"small": {SMALL: SMALL}, "large": {LARGE: LARGE}}, "rent": ["small", "large"]}
    assert api.put("/pool/config/profiles", json=same).status_code == 200
    assert supervisor.config.rented.profile_offer_policy == {"large": {"max_all_in_hourly": 2.0}}
    renamed = {"profiles": {"small": {SMALL: SMALL}, "huge": {LARGE: LARGE}}, "rent": ["small", "huge"]}
    assert api.put("/pool/config/profiles", json=renamed).status_code == 200
    assert yaml.safe_load(path.read_text())["rented"]["profile_offer_policy"] == {}


@pytest.mark.parametrize("search_profile", [None, "night"])
def test_the_search_form_changes_and_clears_a_country_limit_and_clearing_is_confirmed(served, search_profile):
    supervisor, api, path = served(POOL_YAML + (f"\n  search_profile: {search_profile}" if search_profile else ""))
    swap = {"offer_policy": {"allowed_countries": None, "excluded_countries": ["no"]}}
    refused = api.patch("/pool/config/rented", json=swap)
    assert refused.status_code == 400 and refused.json()["error"] == "not_confirmed"
    answer = api.patch("/pool/config/rented", json={**swap, "confirm": "countries"})
    assert answer.status_code == 200, answer.text
    assert supervisor.config.rented.policy_in_force.allowed_countries is None
    assert supervisor.config.rented.policy_in_force.excluded_countries == ["NO"], "quoted, so read back as Norway"
    cleared = api.patch("/pool/config/rented", json={"offer_policy": {"excluded_countries": None}, "confirm": "countries"})
    assert cleared.status_code == 200 and not supervisor.config.rented.policy_in_force.limits_countries


def test_the_plan_of_a_file_that_raises_a_profiles_ceiling_asks_for_it_to_be_typed(served):
    supervisor, api, path = served()
    text = path.read_text().replace("max_all_in_hourly: 2.0", "max_all_in_hourly: 5.0")
    planned = api.post("/pool/config/plan", json={"text": text}).json()
    raised = next(c for c in planned["changes"] if c["kind"] == "max_all_in_hourly_raised")
    assert (raised["requires_retype"], raised["value"]) == (True, "5.000") and "for machines of profile large" in raised["detail"]


def test_a_lowered_ceiling_names_the_machines_of_that_profile_the_pool_holds(served):
    supervisor, api, path = served(POOL_YAML.replace("rent_profiles: [small, large]", "rent_profiles: [large, small]"))
    fleet = supervisor.fleet
    fleet.provider.offers = [offer("n", "US", 1.5, on_demand_hourly=9.0)]
    host = asyncio.run(fleet.rent_one(lease_on(fleet), []))
    text = path.read_text().replace("max_all_in_hourly: 2.0", "max_all_in_hourly: 1.0")
    planned = api.post("/pool/config/plan", json={"text": text}).json()
    lowered = next(c for c in planned["changes"] if c["kind"] == "max_all_in_hourly_lowered")
    assert f"{host.host_id} at $" in lowered["detail"]


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(180)
def test_the_market_screen_says_countries_and_a_profiles_own_values(served):
    supervisor, api, path = served(POOL_YAML.replace("rent_profiles: [small, large]", "rent_profiles: [large, small]"))
    supervisor.fleet.provider.offers = [offer("us", "US", 1.5, on_demand_hourly=9.0), offer("unsaid")]
    shown = "document.getElementById('screen').textContent"
    with open_page(f"{str(api.base_url).rstrip('/')}/ui/#rented/finding") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.until(f"{shown}.includes('What the pool looks for')", within=30, what="Finding machines")
        assert "Profile large states its own values" in page.js(shown) and "max_all_in_hourly 2" in page.js(shown)
        row = "[...document.querySelectorAll('#screen tr')].find((r) => r.textContent.startsWith('allowed_countries'))"
        assert page.js(f"{row}.querySelector('input').value") == "US"
        page.js("[...document.querySelectorAll('button')].find(b => b.textContent === 'Search the market').click(); true")
        page.until(f"{shown}.match(/m-us · [0-9.]+GB · US/) !== null", within=30, what="the offer and its country")
        assert "country" in page.js(shown)
        page.js("location.hash = '#rented/engine'; true")
        page.until(f"{shown}.includes('its own offer policy: max_all_in_hourly 2')", within=30, what="the profile's line")
