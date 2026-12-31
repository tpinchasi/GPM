"""A search asks only the providers that sell the listings it is for, and says which it did not ask
and why (D317).

Found live on 2026-12-09: `rented.mode` was unset, so `interruptible` (the default until D320), and
the shared lease's search asked for bid and spot offers only. The one provider enabled sells on
demand alone, so its plug-in answered nothing without calling its API — and the pool still said it
had searched: the market view `asked: true, seen: 0`, the `no_offer` event "no offer matches the
search", D315's `rent_refused` "the market returned no offers". It read as no stock for a day. With
`rented.mode: on_demand` the next pass rented within two minutes. Since D320 a file that names no
mode searches both listings, so such a provider is asked (the last section here).

Against the fake provider; nothing here rents for real or spends.
"""

import asyncio
import dataclasses
import time

import httpx
import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, ProviderCapabilities, default_offer, presentation
from gpm_server.providers.runpod import RunPodProvider
from gpm_server.providers.vast import VastProvider
from gpm_server.providers.verda import VerdaProvider
from gpm_server.supervisor.renting import Fleet, listings_sold
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest
from gpm_server.workload_store import Workload, WorkloadStore
from test_provider_credentials import AUTH, pool  # noqa: F401 - the fixture
from test_rented_maker_match import MODEL as MAKER_MODEL
from test_rented_maker_match import card, make_supervisor  # noqa: F401 - the fixture
from test_rented_maker_match import config as maker_config

#: A provider that sells on demand alone: it declares no interruptible offers.
ON_DEMAND_ONLY = ProviderCapabilities(interruptible=False, parkable=True, self_terminate=True, reports_charges=True)
#: The words the market and the events give for it under `rented.mode: interruptible` — the
#: default until D320, named by every test here that is about it.
UNDER_THE_MODE = ("sells only on demand (fixed price); `rented.mode` is `interruptible`, which searches bid and "
                  "spot offers only — `on_demand` or `cheaper` would search it")


def fixed_offer(offer_id="f-1", machine="mf-1", price=0.40):
    return default_offer(offer_id, machine, min_bid_hourly=price, all_in_hourly=price, interruptible=False)


def bid_offer(offer_id="b-1", machine="mb-1", floor=0.30):
    return default_offer(offer_id, machine, min_bid_hourly=floor, on_demand_hourly=3.0)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def make_fleet(db, providers, **rented):
    config = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["m1", "big"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": {"big": {"variants": [{"tag": "big:q4", "size_gb": 20}]}},
        "hosts": [{"id": "laptop", "kind": "local", "models": ["m1"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        "limits": {"max_rented_hosts": 4},
        "workloads": {"min_reliability": 0.0, "eviction_prior_per_hour": 0.0},
        "rented": {"engine": "ollama", "providers": {name: {"type": f"fake-{name}"} for name in providers},
                   "models": ["big"], "workers": 4,
                   "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 2.0},
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0}, **rented},
    })
    return Fleet(config, config.rented, providers, LeaseStore(db), EventLog(db), SpendLedger(db))


def fixed_only():
    return FakeProvider(offers=[fixed_offer()], capabilities=ON_DEMAND_ONLY)


def events(fleet, kind):
    return [e for e in fleet.events.recent(limit=200) if e["kind"] == kind]


# --- what a provider sells, from what it declares ---


def test_what_a_provider_sells_is_read_from_its_capabilities_never_its_name():
    assert listings_sold(RunPodProvider.capabilities) == (False, True), "RunPod no longer offers spot pods"
    assert listings_sold(VastProvider.capabilities) == (True, True)
    assert listings_sold(VerdaProvider.capabilities) == (True, True)
    assert listings_sold({"interruptible": True}) == (True, True), "a class's declared mapping reads the same"
    assert listings_sold(ProviderCapabilities()) == (False, True), "declaring nothing is on demand alone"


# --- the market view ---


async def test_under_the_interruptible_mode_a_provider_selling_only_on_demand_is_not_counted_as_asked(db):
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode="interruptible")
    preview = await fleet.market_preview(search=True)
    line = preview["by_connection"]["fixed"]
    assert (line["asked"], line["seen"], line["why_not"]) == (False, 0, UNDER_THE_MODE)
    assert "search_offers" not in fixed.calls, "not asked at all: it could only answer nothing"
    assert preview["problem"] is None, "not a market that could not be asked either"
    assert preview["filtered_by_provider"] == [] and preview["provider_errors"] == {}, "nothing asked of anyone"


@pytest.mark.parametrize("mode", ["on_demand", "cheaper"])
async def test_a_mode_that_searches_on_demand_asks_it_as_before(db, mode):
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode=mode)
    preview = await fleet.market_preview(search=True)
    line = preview["by_connection"]["fixed"]
    assert (line["asked"], line["seen"], line["why_not"]) == (True, 1, None)
    assert "search_offers" in fixed.calls


async def test_a_search_naming_its_own_kinds_says_so_rather_than_the_mode(db):
    fleet = make_fleet(db, {"fixed": fixed_only()}, mode="cheaper")
    preview = await fleet.market_preview(search=True, kinds="interruptible")
    assert preview["by_connection"]["fixed"]["why_not"] == (
        "sells only on demand (fixed price), and this search asks for bid and spot offers only (`interruptible`)")
    both = await fleet.market_preview(search=True, kinds="both")
    assert both["by_connection"]["fixed"]["asked"] and both["by_connection"]["fixed"]["seen"] == 1


async def test_before_any_search_the_line_already_says_why_it_would_not_be_asked(db):
    fleet = make_fleet(db, {"fixed": fixed_only()}, mode="interruptible")
    assert (await fleet.market_preview(search=False))["by_connection"]["fixed"]["why_not"] == UNDER_THE_MODE
    on_demand = make_fleet(db, {"fixed": fixed_only()}, mode="on_demand")
    assert (await on_demand.market_preview(search=False))["by_connection"]["fixed"]["why_not"] == "no search yet"


async def test_a_provider_that_sells_bids_beside_it_is_still_asked_and_rented_from(db):
    bids = FakeProvider(offers=[bid_offer()])
    fixed = fixed_only()
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed}, mode="interruptible")
    preview = await fleet.market_preview(search=True)
    lines = preview["by_connection"]
    assert (lines["bids"]["asked"], lines["bids"]["seen"], lines["bids"]["why_not"]) == (True, 1, None)
    assert not lines["fixed"]["asked"] and lines["fixed"]["why_not"] == UNDER_THE_MODE
    assert [row["would_rent"] for row in preview["best"]] == [True]

    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["test"])
    assert host is not None and host.connection_name == "bids"
    assert "search_offers" not in fixed.calls


# --- the events and refusals ---


async def test_the_shared_lease_says_it_searched_nothing_and_why_once(db):
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode="interruptible")
    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    for _ in range(3):
        await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})

    assert fleet.hosts == {} and "search_offers" not in fixed.calls
    said = f"nothing was searched; fixed was not asked: it {UNDER_THE_MODE}"
    assert fleet.last_refusal == said
    (no_offer,) = events(fleet, "no_offer")
    assert no_offer["summary"] == said, "never 'no offer matches the search', said once over three passes"
    assert no_offer["numbers"]["not_asked"] == {"fixed": UNDER_THE_MODE}


async def test_with_another_provider_asked_the_empty_answer_names_the_one_not_asked(db):
    bids = FakeProvider()
    bids.offers = []  # its market is empty: asked, it answers nothing
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed_only()}, mode="interruptible")
    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})

    (no_offer,) = events(fleet, "no_offer")
    assert no_offer["summary"].startswith("no offer matches the search (asked of the provider: ")
    assert no_offer["summary"].endswith(f"; fixed was not asked: it {UNDER_THE_MODE}")
    assert fleet.last_refusal == f"the market returned no offers; fixed was not asked: it {UNDER_THE_MODE}"


async def test_several_providers_not_asked_for_the_same_reason_are_said_together(db):
    fleet = make_fleet(db, {"one": fixed_only(), "two": fixed_only()}, mode="interruptible")
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    assert await fleet.rent_one(lease, ["test"]) is None
    assert fleet.last_refusal == (
        "nothing was searched; one, two were not asked: each sells only on demand (fixed price); `rented.mode` is "
        "`interruptible`, which searches bid and spot offers only — `on_demand` or `cheaper` would search them")


async def test_a_provider_that_failed_beside_one_not_asked_is_named(db):
    """"could not be asked" beside a provider named as not asked must say which one could not."""
    bids = FakeProvider(offers=[bid_offer()])
    bids.unavailable = True
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed_only()}, mode="interruptible")
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    assert await fleet.rent_one(lease, ["test"]) is None
    assert fleet.last_refusal.startswith("bids: ")
    assert fleet.last_refusal.endswith(f"; fixed was not asked: it {UNDER_THE_MODE}")


async def test_a_search_made_meanwhile_for_other_listings_does_not_change_what_a_pass_says(db):
    """What a search did not ask travels with its answer: a market view searching every listing
    while a pass waits on a provider must not make the pass say it asked everyone."""

    class Slow(FakeProvider):
        async def search_offers(self, query):
            await asyncio.sleep(0.05)
            return await super().search_offers(query)

    bids = Slow()
    bids.offers = []
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed_only()}, mode="interruptible")
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)

    async def view():
        await asyncio.sleep(0.01)
        await fleet.market_preview(search=True, kinds="both")

    await asyncio.gather(fleet.rent_one(lease, ["test"]), view())
    assert fleet.last_refusal == f"the market returned no offers; fixed was not asked: it {UNDER_THE_MODE}"


async def test_once_the_provider_is_asked_the_empty_market_is_said_again_without_it(db):
    """The event is written when what it says changes (D82): a line still naming a provider as not
    asked, once it is, would be wrong."""
    bids, fixed = FakeProvider(), fixed_only()
    bids.offers, fixed.offers = [], []
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed}, mode="interruptible")
    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    fleet.rented.mode = "cheaper"
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})

    said = [e["summary"] for e in reversed(events(fleet, "no_offer"))]
    assert len(said) == 2 and "fixed was not asked" in said[0] and "not asked" not in said[1]
    assert "search_offers" in fixed.calls


async def test_offers_refused_by_the_policy_still_name_the_provider_not_asked(db):
    # Its cards' maker unsaid: returned by the provider, refused by the pool (D303).
    bids = FakeProvider(offers=[bid_offer()])
    bids.offers = [dataclasses.replace(bids.offers[0], accelerator=None)]
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed_only()}, mode="interruptible")
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    assert await fleet.rent_one(lease, ["test"]) is None
    assert fleet.last_refusal == (
        "1 offers seen, none passed the policy; most often (1 of 1): accelerator: this machine does not say who made its "
        f"cards, and cuda is required; fixed was not asked: it {UNDER_THE_MODE}")
    (no_offer,) = events(fleet, "no_offer")
    assert no_offer["summary"].endswith(f"rather than relaxing a filter; fixed was not asked: it {UNDER_THE_MODE}")


async def test_a_model_only_a_rented_machine_serves_says_what_was_not_searched(db, tmp_path):
    """D315's refusal said "nothing rented: the market returned no offers" in the live case."""
    from test_rent_for_unserved_model import CLIP, config, live, open_lease, run_pass

    cfg = config(mode="interruptible")
    provider = FakeProvider(offers=[fixed_offer("o-1", "m-1"), fixed_offer("o-2", "m-2")], capabilities=ON_DEMAND_ONLY)
    fleet = Fleet(cfg, cfg.rented, provider, LeaseStore(db), EventLog(db), SpendLedger(db))
    open_lease(fleet)
    for _ in range(2):
        await run_pass(fleet, asked={CLIP: (1, 0)})

    assert live(fleet) == [] and "search_offers" not in provider.calls
    (refused,) = events(fleet, "rent_refused")
    assert refused["summary"].endswith(
        f"; nothing rented: nothing was searched; fake was not asked: it {UNDER_THE_MODE}")
    assert "returned no offers" not in refused["summary"]


async def test_the_same_model_rents_once_the_mode_searches_on_demand(db):
    from test_rent_for_unserved_model import CLIP, config, live, open_lease, run_pass

    cfg = config(mode="on_demand")
    provider = FakeProvider(offers=[fixed_offer("o-1", "m-1")], capabilities=ON_DEMAND_ONLY)
    fleet = Fleet(cfg, cfg.rented, provider, LeaseStore(db), EventLog(db), SpendLedger(db))
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    (host,) = live(fleet)
    assert not host.interruptible and "search_offers" in provider.calls


async def test_the_plan_says_which_provider_it_did_not_ask(db):
    fleet = make_fleet(db, {"fixed": fixed_only()}, mode="interruptible")
    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    (acquire,) = [s for s in await fleet.plan(0) if s["step"] == "acquire"]
    assert acquire["not_asked"] == {"fixed": UNDER_THE_MODE}
    assert acquire["refused_by_caps"] == f"nothing was searched; fixed was not asked: it {UNDER_THE_MODE}"


# --- a workload's search, and its parked machines ---


def open_workload(fleet, kind="roi", hours=2.0):
    lease = fleet.leases.open(workers=4, max_hours=hours, max_spend=20.0, allow_rent=True, workload="w")
    now = time.time()
    workload = Workload(name="w", model="big", builds={"big": "big:q4"}, latency_s=30, parallel=4, kind=kind,
                        lease_id=lease.lease_id, state="preparing", workers_per_host=4, hosts_at_start=1, plan={},
                        created_at=now, updated_at=now, ends_at=now + hours * 3600)
    WorkloadStore(fleet.leases.db).create(workload)
    return workload, lease


async def run(fleet, workload):
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={},
                          workloads=[WorkloadStore(fleet.leases.db).get("w") or workload], loads={})


async def test_a_workloads_search_follows_its_own_kind_not_the_pools_mode(db):
    """Why the live workloads rented on the same provider the day before: `roi` searches both."""
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode="interruptible")
    workload, _ = open_workload(fleet, kind="roi")
    await run(fleet, workload)
    (host,) = fleet.hosts_of("w")
    assert host.connection_name == "fixed" and not host.interruptible


async def test_a_workload_of_interruptible_machines_says_the_provider_it_did_not_ask(db):
    fleet = make_fleet(db, {"fixed": fixed_only()}, mode="on_demand")
    workload, _ = open_workload(fleet, kind="interruptible")
    await run(fleet, workload)
    assert fleet.hosts_of("w") == []
    assert fleet.last_refusal == ("nothing was searched; fixed was not asked: it sells only on demand (fixed "
                                  "price), and this search asks for bid and spot offers only (`interruptible`)")


async def test_a_workloads_parked_machine_is_restarted_whatever_the_pools_mode(db):
    """Restarting asked for the pool's mode: a workload's machine bought on demand under `roi` was
    never found again while the mode searched bid and spot alone, and a new one was rented."""
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode="interruptible")
    workload, lease = open_workload(fleet, kind="roi")
    await run(fleet, workload)
    (host,) = fleet.hosts_of("w")
    host.state = "parked"
    host.parked_at = time.time()
    instances = set(fixed.instances)

    assert await fleet.restart_parked(lease, "w") is host
    assert set(fixed.instances) == instances, "the machine held, restarted: nothing new rented"
    asked = fixed.queries[-1]
    assert asked.on_demand and not asked.interruptible, "its own listing alone: the machine is found nowhere else"


async def test_a_parked_machine_of_a_kind_its_demand_no_longer_rents_is_not_restarted(db):
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed}, mode="interruptible")
    workload, lease = open_workload(fleet, kind="roi")
    await run(fleet, workload)
    (host,) = fleet.hosts_of("w")
    host.state = "parked"
    host.parked_at = time.time()
    fleet.steady_targets["w"] = "rented:interruptible"  # a rule switched its steady to interruptible machines
    searched = len(fixed.queries)

    assert await fleet.restart_parked(lease, "w") is None
    assert len(fixed.queries) == searched, "not searched for: its demand rents bid and spot machines now"


async def test_each_demand_is_said_once_however_the_other_searches(db):
    """Two demands searching different listings, both answered nothing: one line each — not one
    every pass, as each overwrote what the other had said."""
    bids = FakeProvider()
    bids.offers = []
    fixed = fixed_only()
    fixed.offers = []
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed}, mode="interruptible")
    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    workload, _ = open_workload(fleet, kind="on_demand")
    for _ in range(4):
        await run(fleet, workload)

    said = events(fleet, "no_offer")
    assert len(said) == 2, [e["summary"] for e in said]
    assert sum("fixed was not asked" in e["summary"] for e in said) == 1, "the shared lease's, not the workload's"


async def test_a_workloads_plan_counts_the_providers_not_asked_without_naming_them(make_supervisor):  # noqa: F811
    """A workload's plan is read by applications too, which are never told where the pool rents."""
    supervisor = make_supervisor(maker_config("ollama"), [card("od", interruptible=False, all_in_hourly=0.40)])
    market = supervisor.fleet.provider_for("fake")
    market.capabilities = dataclasses.replace(market.capabilities, interruptible=False)
    asked = WorkloadRequest.of("research", [ModelTarget(MAKER_MODEL, 30, 1)], 1, max_spend=5.0, kind="interruptible")
    plan = await supervisor.workloads.plan(asked)
    assert plan["refused"] == (
        f"no machine on the market passes the search for {MAKER_MODEL} (0 seen; a provider here was not asked: it "
        "sells only on demand (fixed price), and this search asks for bid and spot offers only (`interruptible`))")
    assert "search_offers" not in market.calls

    roi = await supervisor.workloads.plan(dataclasses.replace(asked, kind="roi"))
    assert roi["refused"] is None and roi["offers_seen"] == 1, "the same market, asked for either kind"


# --- the plan and validation of a file ---


def _install_on_demand_plugin(monkeypatch, supervisor, market):
    """A plug-in `ondemand` declaring no interruptible offers, as the framework's own would list it;
    a connection to it is built declaring the same."""
    import gpm_server.supervisor.connections as connections

    def built(type_name, settings):
        twin = market.twin()
        if type_name == "ondemand":
            twin.capabilities = ON_DEMAND_ONLY
        return twin

    supervisor.accounts.factory = built
    cls = type("OnDemandOnly", (FakeProvider,), {"capabilities": ON_DEMAND_ONLY})
    listed = {**connections.installed_plugins(),
              "ondemand": {"package": "gpm-server", "version": "test", "loaded": True, **presentation(cls, "ondemand")}}
    monkeypatch.setattr(connections, "installed_plugins", lambda: listed)


OLD_SHAPE = "provider: fake   # the old shape: the console's first save rewrites it"


def _only_on_demand(text: str, mode: str | None = None) -> str:
    added = "providers:\n    fake: { type: fake, enabled: false }\n    od: { type: ondemand }"
    if mode is not None:
        added += f"\n  mode: {mode}"
    return text.replace(OLD_SHAPE, added)


WARNED = ("no enabled provider sells interruptible offers (od sells only on demand, at a fixed price): with "
          "`rented.mode: interruptible` the shared lease rents nothing, nor does a model asked for — set `on_demand` "
          "or `cheaper`; only a workload, or a host prepared, naming its own kind rents there (D317)")


def test_the_plan_warns_when_no_enabled_provider_sells_what_the_mode_searches_for(pool, monkeypatch):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_on_demand_plugin(monkeypatch, supervisor, market)
    plain, version = supervisor.store.read()
    bids_alone = _only_on_demand(plain, "interruptible")

    plan = httpx.post(f"{base}/pool/config/plan", headers=AUTH, json={"text": bids_alone}).json()
    warned = [c for c in plan["changes"] if c["kind"] == "rents_nothing"]
    assert [c["detail"] for c in warned] == [WARNED], "what this change causes"
    assert warned[0]["refused"] is None and not warned[0]["requires_retype"], "a warning, never a refusal"
    assert plan["warnings"] == [WARNED]

    checked = httpx.post(f"{base}/pool/config/validate", headers=AUTH, json={"text": bids_alone}).json()
    assert checked == {"ok": True, "errors": [], "warnings": [WARNED], "tls_sources": {}}

    # Applied, it is the pool's state: a plan of the same file is no change, and still warns.
    applied = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": bids_alone, "version": version})
    assert applied.status_code == 200, applied.text
    again = httpx.post(f"{base}/pool/config/plan", headers=AUTH, json={"text": supervisor.store.read()[0]}).json()
    assert again["changes"] == [] and again["warnings"] == [WARNED]


@pytest.mark.parametrize("mode", ["on_demand", "cheaper"])
def test_a_mode_the_provider_sells_or_one_provider_that_sells_bids_warns_nothing(pool, monkeypatch, mode):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_on_demand_plugin(monkeypatch, supervisor, market)
    plain, _ = supervisor.store.read()
    beside_bids = _only_on_demand(plain, "interruptible").replace("enabled: false", "enabled: true")
    for text in (_only_on_demand(plain, mode), beside_bids):
        plan = httpx.post(f"{base}/pool/config/plan", headers=AUTH, json={"text": text}).json()
        assert not [c for c in plan["changes"] if c["kind"] == "rents_nothing"] and plan["warnings"] == [], text
        assert httpx.post(f"{base}/pool/config/validate", headers=AUTH, json={"text": text}).json()["warnings"] == []


def test_a_pool_whose_renting_is_not_set_up_is_not_warned(pool, monkeypatch):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_on_demand_plugin(monkeypatch, supervisor, market)
    plain, _ = supervisor.store.read()
    unset = _only_on_demand(plain, "interruptible").replace("max_all_in_hourly: 0.60", "min_reliability: 0.9")
    plan = httpx.post(f"{base}/pool/config/plan", headers=AUTH, json={"text": unset}).json()
    assert not plan["errors"] and not [c for c in plan["changes"] if c["kind"] == "rents_nothing"]
    assert plan["warnings"] == []


# --- a file that names no mode: `cheaper` (D320) ---


async def test_a_pool_that_names_no_mode_asks_a_provider_selling_on_demand_alone_and_rents_there(db):
    """The owner, 2026-12-09: "cheaper is good default". Under the old default, `interruptible`, this
    pool rented nothing by itself: its one provider sells on demand alone, and was never asked."""
    fixed = fixed_only()
    fleet = make_fleet(db, {"fixed": fixed})
    assert "mode" not in fleet.rented.model_fields_set, "the file names no mode"
    assert fleet.rented.mode == "cheaper"

    preview = await fleet.market_preview(search=True)
    line = preview["by_connection"]["fixed"]
    assert (line["asked"], line["seen"], line["why_not"]) == (True, 1, None)
    assert [row["would_rent"] for row in preview["best"]] == [True]

    fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    (host,) = fleet.hosts.values()
    assert host.connection_name == "fixed" and not host.interruptible, "the shared lease rented on demand"
    assert fixed.queries[-1].on_demand
    assert events(fleet, "no_offer") == [] and fleet.last_refusal is None


@pytest.mark.parametrize(("floor", "fixed_price", "rented_from"), [(0.10, 0.90, "bids"), (0.90, 0.20, "fixed")])
async def test_a_pool_that_names_no_mode_rents_whichever_listing_costs_less(db, floor, fixed_price, rented_from):
    """Both listings are searched together and ranking decides: a bid where it is cheaper all-in,
    a fixed price where that is — within the same ceilings either way."""
    bids = FakeProvider(offers=[bid_offer(floor=floor)])
    fixed = FakeProvider(offers=[fixed_offer(price=fixed_price)], capabilities=ON_DEMAND_ONLY)
    fleet = make_fleet(db, {"bids": bids, "fixed": fixed})
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["test"])
    assert host is not None and host.connection_name == rented_from
    assert host.interruptible == (rented_from == "bids")
    assert "search_offers" in bids.calls and "search_offers" in fixed.calls, "both asked"


async def test_a_pool_that_names_no_mode_still_refuses_a_fixed_price_above_its_ceiling(db):
    """Searching on demand too widens what can be chosen, never what can be spent: a fixed price
    above `max_all_in_hourly` is refused by the pool itself, never clamped (D52) — even from a
    provider that returns it in spite of the ceiling it was asked under."""
    fixed = FakeProvider(offers=[fixed_offer(price=2.50)], capabilities=ON_DEMAND_ONLY)
    asked = []

    async def ignores_the_ceiling(query):
        asked.append(query)
        return list(fixed.offers) if query.on_demand else []

    fixed.search_offers = ignores_the_ceiling
    fleet = make_fleet(db, {"fixed": fixed})
    lease = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    assert await fleet.rent_one(lease, ["test"]) is None
    assert fixed.instances == {} and fleet.hosts == {}
    assert asked and asked[-1].on_demand and asked[-1].max_all_in_hourly == 2.0, "asked, under the ceiling"
    assert fleet.last_refusal.startswith("1 offers seen, none passed the policy"), fleet.last_refusal
    preview = await fleet.market_preview(search=True)
    assert preview["by_connection"]["fixed"]["rejected_by_reason"] == {"all-in ceiling": 1}


def test_a_file_that_names_no_mode_is_not_warned_where_a_provider_sells_on_demand_alone(pool, monkeypatch):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_on_demand_plugin(monkeypatch, supervisor, market)
    plain, _ = supervisor.store.read()
    unnamed = _only_on_demand(plain)
    assert "\n  mode:" not in unnamed, "the file names no mode"
    plan = httpx.post(f"{base}/pool/config/plan", headers=AUTH, json={"text": unnamed}).json()
    assert not plan["errors"] and not [c for c in plan["changes"] if c["kind"] == "rents_nothing"]
    assert plan["warnings"] == []
    assert httpx.post(f"{base}/pool/config/validate", headers=AUTH, json={"text": unnamed}).json()["warnings"] == []
