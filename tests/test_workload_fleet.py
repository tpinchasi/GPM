"""The fleet, per workload (D115, workloads.md §5–§8): each workload rents its own hosts, starts on
the hosts its plan said, keeps them for its lease, and lets them go when the lease is gone; the
shared workload is not covered by a workload's hosts, and the pool's caps bound them all.

Against the fake provider; nothing here spends money."""

import json
import time

import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database, RequestLog, RequestRecord
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.strategies import Load
from gpm_server.supervisor.renting import Fleet, failure_kind, same_failure
from gpm_server.workload_store import Workload, WorkloadStore

MODEL, BIG = "m1", "big"


def make_fleet(database, provider, max_rented_hosts=6, **rented_overrides):
    rented = {
        "provider": "fake", "engine": "ollama", "workers": 4,
        "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 2.0},
        "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
        "teardown": {"idle_minutes": 1},
    }
    rented.update(rented_overrides)
    config = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [MODEL, BIG], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": {BIG: {"variants": [{"tag": "big:q4", "size_gb": 20}]}},
        "hosts": [{"id": "laptop", "kind": "local", "models": [MODEL],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        "limits": {"max_rented_hosts": max_rented_hosts},
        "workloads": {"min_reliability": 0.0},
        "rented": rented,
    })
    return Fleet(config, config.rented, provider, LeaseStore(database), EventLog(database), SpendLedger(database))


def offers(n=6, **overrides):
    return [default_offer(f"o-{i}", f"m-{i}", **overrides) for i in range(n)]


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def open_workload(fleet, name="research", hosts_at_start=2, workers_per_host=4, kind="interruptible",
                  latency_s=30.0, parallel=8, hours=4.0, max_spend=20.0):
    lease = fleet.leases.open(workers=parallel, max_hours=hours, max_spend=max_spend, allow_rent=True,
                              workload=name)
    now = time.time()
    workload = Workload(
        name=name, model=BIG, builds={BIG: "big:q4"}, latency_s=latency_s, parallel=parallel, kind=kind,
        lease_id=lease.lease_id, state="preparing", workers_per_host=workers_per_host,
        hosts_at_start=hosts_at_start, plan={}, created_at=now, updated_at=now, ends_at=now + hours * 3600,
    )
    WorkloadStore(fleet.leases.db).create(workload)
    return workload, lease


async def run(fleet, workloads, passes=1, idle=None, loads=None, ready_higher=0):
    for _ in range(passes):
        await fleet.pass_once(ready_workers_higher_tiers=ready_higher, idle_seconds=idle or {},
                              workloads=workloads, loads=loads or {})


def mine(fleet, name):
    return fleet.hosts_of(name)


async def test_a_workload_starts_on_the_hosts_its_plan_said(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    hosts = mine(fleet, "research")
    assert len(hosts) == 2
    assert all(h.lease_id == lease.lease_id and h.models == (BIG,) and h.builds == {BIG: "big:q4"} for h in hosts)
    assert all(h.instance.label.startswith("gpm/test/research/") for h in hosts), "the name is in the label"
    assert fleet.hosts_of(None) == [], "nothing was rented for the shared workload"
    # Once they are rented, the next pass rents nothing more: the floor is met.
    await run(fleet, [workload])
    assert len(mine(fleet, "research")) == 2


async def test_its_hosts_are_kept_for_its_lease_even_idle(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, _ = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    for host in mine(fleet, "research"):
        host.state, host.ready_at = "ready", time.time() - 3600
    await run(fleet, [workload], passes=3, idle={h.host_id: 3600 for h in mine(fleet, "research")})
    assert len(mine(fleet, "research")) == 2 and all(not h.released for h in mine(fleet, "research"))


async def test_a_workloads_hosts_never_cover_the_shared_demand(db):
    """The shared lease wants workers; the workload's ready hosts are not its."""
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, _ = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    for host in mine(fleet, "research"):
        host.state = "ready"
    shared = fleet.leases.open(workers=4, max_hours=2, max_spend=5.0, allow_rent=True)
    await run(fleet, [workload])
    assert [h.lease_id for h in fleet.hosts_of(None)] == [shared.lease_id]


async def test_when_its_lease_closes_its_hosts_go(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    hosts = list(mine(fleet, "research"))
    fleet.leases.close(lease.lease_id, "workload ended")
    await run(fleet, [])
    assert all(h.released for h in hosts), "not serving anything, so nothing to drain: destroyed at once"
    assert all(h.instance.instance_id not in fleet.provider.instances for h in hosts)


async def test_a_ready_host_with_work_in_flight_drains_when_its_lease_closes(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    host.state = "ready"
    fleet.leases.close(lease.lease_id, "workload ended")
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, busy={host.host_id: 2}, workloads=[])
    assert host.state == "draining" and not host.released
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, busy={host.host_id: 0}, workloads=[])
    assert host.released


async def test_spend_is_recorded_for_a_host_whose_lease_has_closed(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    host.state = "ready"
    host.created_at -= 3600
    fleet.leases.close(lease.lease_id, "workload ended")
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, busy={host.host_id: 1}, workloads=[])
    spent, _ = fleet.lease_spend(fleet.leases.get(lease.lease_id))
    assert spent > 0, "the draining hour is on the workload's lease"


async def test_the_pools_host_limit_bounds_every_workload_together(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()), max_rented_hosts=3)
    first, _ = open_workload(fleet, name="first", hosts_at_start=2)
    second, _ = open_workload(fleet, name="second", hosts_at_start=2)
    await run(fleet, [first, second])
    assert len(mine(fleet, "first")) == 2 and len(mine(fleet, "second")) == 1
    assert any(e["kind"] == "rent_refused" for e in fleet.events.recent())


async def test_the_room_left_is_taken_in_the_order_the_leases_were_opened(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()), max_rented_hosts=2)
    later, _ = open_workload(fleet, name="later", hosts_at_start=2)
    time.sleep(0.01)
    earlier_lease_opened_second, _ = open_workload(fleet, name="also", hosts_at_start=2)
    await run(fleet, [earlier_lease_opened_second, later])
    assert len(mine(fleet, "later")) == 2 and mine(fleet, "also") == []


async def test_a_machine_one_workload_rents_is_not_bid_on_for_another(db):
    fleet = make_fleet(db, FakeProvider(offers=offers(n=2)))
    first, _ = open_workload(fleet, name="first", hosts_at_start=1)
    second, _ = open_workload(fleet, name="second", hosts_at_start=1)
    await run(fleet, [first, second])
    machines = [h.offer.machine_id for h in fleet.hosts.values()]
    assert sorted(machines) == ["m-0", "m-1"]


async def test_what_a_workload_host_is_survives_a_restart(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, _ = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert fleet.published_ref(host)["workload"] == "research"


async def test_scale_up_above_the_floor_comes_from_load(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()),
                       dynamic={"window_s": 0, "ramp_backoff_s": 0, "target_utilisation": 1.0})
    workload, _ = open_workload(fleet, hosts_at_start=1, parallel=12)
    await run(fleet, [workload])
    for host in mine(fleet, "research"):
        host.state = "ready"
    busy = Load(busy_workers=4, ready_workers=4, waiting=8)
    await run(fleet, [workload], loads={"research": busy})
    await run(fleet, [workload], loads={"research": busy})
    assert len(mine(fleet, "research")) >= 2, "load above the floor adds hosts"
    assert len(mine(fleet, "research")) <= 3, "never past the workload's own parallelism"


# --- the rental-kind rule (D115, workloads.md §5) ---


def market_both_kinds(download_mbps=100.0):
    """A bid and an on-demand machine; at 100 Mbps a 20 GB replacement is 30 minutes from ready,
    which is what makes an eviction expensive."""
    bid = default_offer("bid-1", "m-bid", min_bid_hourly=0.9, interruptible=True, on_demand_hourly=1.5,
                        download_mbps=download_mbps)
    od = default_offer("od-1", "m-od", min_bid_hourly=1.5, all_in_hourly=1.5, interruptible=False,
                       on_demand_hourly=1.5, download_mbps=download_mbps)
    return [bid, od]


async def test_a_lone_first_host_goes_on_demand_when_evictions_are_likely(db):
    fleet = make_fleet(db, FakeProvider(offers=market_both_kinds()), mode="cheaper")
    fleet.config.workloads.eviction_prior_per_hour = 1.0
    workload, _ = open_workload(fleet, hosts_at_start=1, kind="roi")
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert not host.interruptible and host.offer.machine_id == "m-od"
    (event,) = [e for e in fleet.events.recent() if e["kind"] == "rental_kind"]
    assert event["summary"].startswith("rental kind: on demand on m-od")


async def test_a_bid_wins_when_evictions_are_rare(db):
    fleet = make_fleet(db, FakeProvider(offers=market_both_kinds()), mode="cheaper")
    fleet.config.workloads.eviction_prior_per_hour = 0.0
    workload, _ = open_workload(fleet, hosts_at_start=1, kind="roi")
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert host.interruptible


async def test_a_bid_chosen_is_a_bid_rented_when_the_provider_lists_both_under_one_id(db):
    """D127. Found live: the provider lists one machine's bid and its fixed price under the same
    offer id; the rule chose the bid, and the pool rented the machine on demand at twice the price."""
    bid = default_offer("ask-1", "m-1", min_bid_hourly=0.5, interruptible=True, on_demand_hourly=1.5)
    od = default_offer("ask-1", "m-1", min_bid_hourly=1.5, all_in_hourly=1.5, interruptible=False,
                       on_demand_hourly=1.5)
    fleet = make_fleet(db, FakeProvider(offers=[bid, od]), mode="cheaper")
    fleet.config.workloads.eviction_prior_per_hour = 0.0
    workload, _ = open_workload(fleet, hosts_at_start=1, kind="roi")
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert host.interruptible and host.bid_hourly < 1.0


async def test_a_fixed_kind_is_what_it_says(db):
    fleet = make_fleet(db, FakeProvider(offers=market_both_kinds()), mode="cheaper")
    workload, _ = open_workload(fleet, hosts_at_start=1, kind="on_demand")
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert not host.interruptible
    # Chosen by what it costs, among on-demand offers only (D131): the note never names a bid.
    assert all(e["summary"].startswith("rental kind: on demand") for e in fleet.events.recent() if e["kind"] == "rental_kind")


# --- workers per host at the latency target ---


def served(db, host_id, concurrency, latency_s, n=25, tag="big:q4"):
    log = RequestLog(db)
    for i in range(n):
        log._insert(RequestRecord(request_id=f"{host_id}-{concurrency}-{i}", outcome="ok", host_id=host_id,
                                  model_served=tag, latency_ms=latency_s * 1000, concurrency=concurrency))


async def test_a_host_is_held_to_what_its_class_served_within_the_target(db):
    fleet = make_fleet(db, FakeProvider(offers=offers(hardware="FakeGPU 48GB")))
    # A host of the same class served this build before: fine at 2 at once, too slow at 4.
    fleet.events.record("rented", "bid on m-old (FakeGPU 48GB)", host_id="rented-old",
                        numbers={"machine": "m-old", "hardware": "FakeGPU 48GB"})
    served(db, "rented-old", 2, 10.0)
    served(db, "rented-old", 4, 40.0)
    workload, _ = open_workload(fleet, hosts_at_start=1, latency_s=20.0)
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert host.workers == 2 and host.launch_workers == 2
    rented = next(e for e in fleet.events.recent() if e["kind"] == "rented" and e["host_id"] == host.host_id)
    assert "held to 2 for the 20s target" in rented["summary"]


async def test_nothing_measured_is_said_and_the_cards_number_is_used(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, _ = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (host,) = mine(fleet, "research")
    assert host.workers == 4
    rented = next(e for e in fleet.events.recent() if e["kind"] == "rented" and e["host_id"] == host.host_id)
    assert "unmeasured" in rented["summary"]


def test_the_eviction_rate_is_per_rented_hour():
    from gpm_server import history

    start = 1_000_000.0
    events = [
        {"kind": "rented", "host_id": "h1", "ts": start, "numbers": {"machine": "m", "hardware": "X"}},
        {"kind": "eviction", "host_id": "h1", "ts": start + 1800, "numbers": {}},
        {"kind": "released", "host_id": "h1", "ts": start + 7200, "numbers": {}},
    ]
    (record,) = history.build(events, []).values()
    assert record.hours_rented == pytest.approx(2.0) and record.evictions_per_hour == pytest.approx(0.5)
    assert json.dumps(record.as_dict())  # the view stays serialisable


async def test_the_shared_workload_does_not_take_room_a_starting_workload_reserved(db):
    """Created with room for its start; the shared lease acquires first each pass, and must not
    take that room while the workload's hosts are still being rented (workloads.md §8)."""
    fleet = make_fleet(db, FakeProvider(offers=offers()), max_rented_hosts=2)
    workload, _ = open_workload(fleet, hosts_at_start=2)
    fleet.workloads = {"research": workload}
    shared = fleet.leases.open(workers=8, max_hours=4, max_spend=5.0, allow_rent=True)
    assert fleet.reserved_hosts(besides=None) == 2
    assert "reserved for workloads still starting" in fleet._refuse_for_caps(None, shared)
    assert fleet._refuse_for_caps(None, fleet.leases.get(workload.lease_id)) is None, "its own room"


def test_a_workloads_name_never_looks_like_a_host_id():
    from gpm_server.workloads import valid_name

    assert not valid_name("rented-a1b2c3") and valid_name("rentals")


# --- machine after machine failing the same way (D3xx-rented-disk) ---


def no_space(host, written):
    """A machine's failure to fetch the workload's build, in its engine's words, its own figures in it."""
    return (f"could not serve the model set — big:q4 on {host.host_id}: no space left on device (wrote "
            f"{written} GB of 20.3 GB to /var/lib/engine)")


def no_room(free_bytes):
    """An agent's refusal to install ONNX Runtime on a volume too small, as the pool keeps it: its
    words cut to their last 300 characters (`agents.printable`)."""
    from gpm_agent.installs import size_words
    from gpm_server.supervisor.agents import printable

    said = (f"onnx 1.32.0 is not installed: it needs about {size_words(6_346_307_044)} on the engines' volume "
            f"(its locked set's wheels, {size_words(1_586_576_761)}, held while they install, and the environment "
            f"they make: up to 4 times that), which has {size_words(free_bytes)} free, and that would leave less "
            f"than the 10.0 GB this machine's owner keeps free (min_free_disk_gb)")
    return f"its agent could not install onnx: {printable(said)}"


def test_two_machines_failing_for_the_same_reason_say_the_same_kind_whatever_their_figures():
    first = "pytorch 2.15.0.3 is not installed: it needs about 12.9 GB on the engines' volume, which has 21.4 GB free"
    second = "pytorch 2.15.0.3 is not installed: it needs about 12.9 GB on the engines'  volume, which has 21.3 GB free"
    assert failure_kind(first) == failure_kind(second)
    assert failure_kind(first) == failure_kind(first.replace("21.4 GB", "980 MB")), "a figure's unit is its own"
    assert failure_kind("model abcdef failed on pod-xyzzy", ("pod-xyzzy",)) == \
        failure_kind("model abcdef failed on pod-plugh", ("pod-plugh",)), "its own names, digits or none"
    assert not same_failure(failure_kind(first), failure_kind("pulling big:q4 failed: the registry has no such tag"))


def test_words_cut_where_their_figures_move_the_cut_are_still_one_reason():
    """An agent's long words are kept by their end, and the cut falls a character or a word earlier
    or later as the figures before it are longer or shorter (found in review)."""
    said = [no_room(free) for free in (9_800_000_000, 12_100_000_000, 980_000_000, 21_400_000_000)]
    assert all("…" in words for words in said) and len({words.index("…") for words in said}) == 1
    kinds = [failure_kind(words) for words in said]
    assert all(same_failure(one, other) for one in kinds for other in kinds)
    other = failure_kind("its agent could not install onnx: " + "…" + said[0].split("…")[1].replace("keeps free",
                                                                                                    "may not use"))
    assert not same_failure(kinds[0], other), "the words after the cut are compared"
    whole = failure_kind(said[0].replace("…", "onnx 1.32.0 is not installed: it needs about 6.3 GB on the engines' "))
    assert same_failure(kinds[0], whole), "cut on one machine, whole on the other"


async def test_a_workloads_machines_failing_the_same_way_stop_its_renting_until_it_is_extended(db):
    """Two machines rented for one workload's group, one after the other, released for the same
    reason in their engine's words: its renting stops — said once, in its view's stops — and rents
    nothing more on pass after pass, until its lease is extended; then it rents again."""
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (first,) = mine(fleet, "research")
    await fleet.destroy(first, no_space(first, "11.8"), failed_preparing=no_space(first, "11.8"))
    assert fleet.stops_of(lease.lease_id, "research") == [], "one machine's failure may be the machine's"
    await run(fleet, [workload])
    (second,) = mine(fleet, "research")
    await fleet.destroy(second, no_space(second, "12.1"), failed_preparing=no_space(second, "12.1"))
    (stop,) = fleet.stops_of(lease.lease_id, "research")
    assert (stop["workload"], stop["group"], stop["failures"]) == ("research", [BIG], 2)
    assert stop["words"] == no_space(second, "12.1")
    assert stop["resumes_when"] == "the workload is extended or made again, or the pool's configuration is applied"
    assert fleet.stops_of(lease.lease_id, None) == [], "the shared workload's renting is not stopped"

    await run(fleet, [workload], passes=3)
    assert mine(fleet, "research") == [] and fleet.provider.calls.count("create") == 2, "nothing more rented"
    (said,) = fleet.events.recent(50, kind="renting_stopped")
    assert said["summary"].startswith("renting stopped for workload research (big): 2 machines in a row failed")

    fleet.leases.tighten(lease.lease_id, max_hours=8.0, loosen=True)
    await run(fleet, [workload])
    assert len(mine(fleet, "research")) == 1, "extended: it rents again"
    (resumed,) = fleet.events.recent(50, kind="renting_resumed")
    assert resumed["summary"].startswith("renting again for workload research (big): the workload was extended")
    assert fleet.stops_of(lease.lease_id, "research") == []


async def test_machines_rented_together_that_fail_alike_count_once(db):
    """Two machines rented at once that meet one passing fault — a hub refusing both for a minute —
    count as one; a machine rented after them, failing the same way, is the second in a row."""
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    first, second = mine(fleet, "research")
    for host in (first, second):
        await fleet.destroy(host, "x", failed_preparing=f"could not serve the model set — big:q4: 429 from {host.host_id}")
        await fleet.destroy(host, "x", failed_preparing=f"could not serve the model set — big:q4: 429 from {host.host_id}")
    assert fleet.stops_of(lease.lease_id, "research") == [], "rented together, and each counted once"
    await run(fleet, [workload])
    third, _ = mine(fleet, "research")
    await fleet.destroy(third, "x", failed_preparing=f"could not serve the model set — big:q4: 429 from {third.host_id}")
    assert [s["failures"] for s in fleet.stops_of(lease.lease_id, "research")] == [2]


async def test_two_different_failures_or_one_after_a_machine_that_served_stop_nothing(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()))
    workload, lease = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    first, second = mine(fleet, "research")
    await fleet.destroy(first, "x", failed_preparing=no_space(first, "11.8"))
    await fleet.destroy(second, "y", failed_preparing="pulling big:q4 failed: the registry has no such tag")
    await run(fleet, [workload])
    third, fourth = mine(fleet, "research")
    fleet.preparation_succeeded(third)  # a machine of the group became ready
    await fleet.destroy(fourth, "z", failed_preparing="pulling big:q4 failed: the registry has no such tag")
    assert fleet.stops_of(lease.lease_id, "research") == []
    # Released for anything not said by the machine — too slow, never started, idle — counts nothing;
    # nor does a machine that served.
    await run(fleet, [workload])
    fifth = next(h for h in mine(fleet, "research") if h is not third)
    third.ready_at = 1.0
    await fleet.destroy(third, "z", failed_preparing="pulling big:q4 failed: the registry has no such tag")
    await fleet.destroy(fifth, "idle")
    assert fleet.stops_of(lease.lease_id, "research") == [] and not fleet.events.recent(50, kind="renting_stopped")
