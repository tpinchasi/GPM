"""A rented machine's charge, read after it was released (D323). Against fake providers, and
RunPod's plug-in over a scripted API: nothing here needs a cloud account or spends.

D318 read a provider's charges only while the pool held the machine. RunPod's billing records lag
a pod's use — a pod released at about 06:44 UTC had no record at 06:49 — so a short rental never
got a reported charge: the ledger kept the pool's estimate for it, and RunPod never earned the
narrow cap margin. Asked whether the pool should keep reading charges after a machine is
released, the owner said "yes".
"""

import time
from types import SimpleNamespace

import httpx
import pytest
from gpm_server.config import PoolConfig, StatsConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.providers.base import ProviderCapabilities, ProviderError
from gpm_server.providers.fake import default_offer
from gpm_server.providers.runpod import RunPodProvider
from gpm_server.stats import DAY_S, Stats
from gpm_server.supervisor.renting import CHARGES_AFTER_RELEASE_S, Fleet

REPORTS = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=True)
REPORTS_NONE = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=False)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def config(names):
    rented = {"engine": "ollama", "providers": {name: {"type": f"fake-{name}"} for name in names},
              "workers": 2, "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60},
              "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0}}
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["m1"]}, "auth": {"app_keys": ["k"]}, "hosts": [], "rented": rented})


def make_fleet(db, providers):
    made = config(list(providers))
    fleet = Fleet(made, made.rented, providers, LeaseStore(db), EventLog(db), SpendLedger(db))
    fleet.charges_after_release_every_s = 0  # every call reads; the cadence has a test of its own
    return fleet


def lagging(capabilities=REPORTS):
    """RunPod's way (D318): nothing posted for a pod until a while after it ended."""
    provider = FakeProvider(capabilities=capabilities)
    provider.charges_posted_after_s = 3600.0
    return provider


def posted(provider):
    provider.charges_posted_after_s = 0.0


async def rented_and_released(fleet, hours=1.0, multiplier=1.0, connection="runpod"):
    """A machine rented, held `hours`, its estimate in the ledger as a pass writes it, then
    released — before its provider posted anything for it."""
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["for the test"])
    provider = fleet.providers[connection]
    host.created_at -= hours * 3600
    provider.instances[host.instance.instance_id].created_at = host.created_at
    provider.set_reported_charges(host.instance.instance_id, multiplier)
    await fleet.record_spend_all()
    await fleet.destroy(host, "for the test")
    assert host.released
    return lease, host


def rows(db, source="reported"):
    return [dict(r) for r in db.query("SELECT * FROM spend WHERE source = ? ORDER BY id", (source,))]


def events(fleet, kind):
    return [e for e in fleet.events.recent(200) if e["kind"] == kind]


# --- read after the release ---


async def test_a_rental_released_before_its_charge_appeared_gets_it_read_afterwards(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    lease, host = await rented_and_released(fleet)
    assert rows(db) == [], "nothing posted while it ran"
    assert fleet.margin("runpod") == 0.25 and fleet.margin_reason("runpod") == "not_reported"
    (awaited,) = fleet.spend.awaited()
    assert (awaited["instance_id"], awaited["host_id"], awaited["lease_id"]) == (
        host.instance.instance_id, host.host_id, lease.lease_id)

    await fleet.read_charges_after_release()
    assert rows(db) == [], "not posted yet: asked again later"
    assert len(fleet.spend.awaited()) == 1

    posted(provider)
    await fleet.read_charges_after_release()
    (late,) = rows(db)
    assert late["amount"] == pytest.approx(1.0 * host.bid_hourly, rel=1e-3)
    assert late["host_id"] == host.host_id and late["lease_id"] == lease.lease_id and late["connection"] == "runpod"
    (estimate,) = rows(db, "estimate")
    assert late["ts"] == pytest.approx(estimate["ts"], abs=1e-3) and late["ts"] <= awaited["released_at"], \
        "written when the machine ran, not when the figure was read"
    assert late["read_at"] == pytest.approx(time.time(), abs=5) and estimate["read_at"] is None

    # The connection has reported a charge: a lease opened now stops at the narrow margin there.
    assert fleet.margin("runpod") == 0.10 and fleet.margin_reason("runpod") is None
    opened = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    assert fleet.stops_at(opened) == {"runpod": pytest.approx(4.50)}
    assert fleet.stop_line(opened) == "Of its $5.00 cap, the lease stops at $4.50 on runpod (10% held back)."


async def test_the_ledger_and_the_leases_counted_spend_take_a_late_charge_above_the_estimate(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    lease, host = await rented_and_released(fleet, hours=2.0, multiplier=1.5)
    fleet.leases.close(lease.lease_id, "for the test")
    spent, estimate = fleet.lease_spend(fleet.leases.get(lease.lease_id))
    assert spent == pytest.approx(estimate), "before: counted on the estimate"

    posted(fleet.providers["runpod"])
    await fleet.read_charges_after_release()
    closed = fleet.leases.get(lease.lease_id)
    assert closed.state == "closed", "never reopened"
    spent, estimate_after = fleet.lease_spend(closed)
    assert estimate_after == pytest.approx(estimate)
    assert spent == pytest.approx(estimate * 1.5, rel=1e-3), "the higher figure: what the provider charged"
    assert fleet.charges_after_release(closed) == pytest.approx(spent)

    (drift,) = events(fleet, "spend_drift")
    assert drift["numbers"]["after_release"] is True
    assert drift["numbers"]["reported"] == pytest.approx(spent)
    assert drift["numbers"]["counted"] == pytest.approx(estimate) == drift["numbers"]["estimate"]
    assert drift["host_id"] == host.host_id and drift["lease_id"] == lease.lease_id
    assert f"runpod reports ${spent:.4f} for {host.host_id}" in drift["summary"]
    assert "after its release" in drift["summary"]

    # Read again, the same figure: nothing new written or said.
    await fleet.read_charges_after_release()
    assert len(rows(db)) == 1 and len(events(fleet, "spend_drift")) == 1


async def test_a_late_charge_below_the_estimate_is_recorded_and_changes_nothing_counted(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    lease, _ = await rented_and_released(fleet, multiplier=0.5)
    before = fleet.lease_spend(lease)
    posted(fleet.providers["runpod"])
    await fleet.read_charges_after_release()
    assert len(rows(db)) == 1, "what the provider charged is in the ledger"
    assert fleet.lease_spend(lease) == pytest.approx(before), "each machine counts at its higher figure"
    assert events(fleet, "spend_drift") == []


async def test_an_open_lease_is_held_to_its_cap_by_a_late_charge_and_nothing_is_rented(db):
    """Recorded as it was charged, even past the cap: a cap bounds what the pool starts, not what
    a provider already charged — as for a figure read live (D24), the pass then ends the lease."""
    fleet = make_fleet(db, {"runpod": lagging()})
    lease, _ = await rented_and_released(fleet, hours=1.0, multiplier=60.0)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert [h for h in fleet.hosts.values() if not h.released], "open, with offers: the pass rents for it"
    for host in list(fleet.hosts.values()):
        await fleet.destroy(host, "for the test")

    posted(fleet.providers["runpod"])
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    late = max(rows(db), key=lambda r: r["amount"])
    assert late["amount"] > 5.0, "recorded truthfully, past the lease's cap"
    assert fleet.leases.get(lease.lease_id).state == "closed"
    assert [e for e in events(fleet, "lease_capped") if e["lease_id"] == lease.lease_id]
    assert not [h for h in fleet.hosts.values() if not h.released], "closed before anything was rented"


async def test_a_late_charge_counts_in_the_hours_the_machine_ran_not_when_it_was_read(db):
    """The day's spend — the stats a dashboard reads, a burst's daily budget — counted the estimate
    when the machine ran. A figure read later is spread over those hours in proportion to the
    estimate, so each day takes its own share of what the provider charged, and the next day
    nothing: a machine that ran across midnight is not counted twice."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    yesterday = time.time() - DAY_S
    start = yesterday - yesterday % DAY_S  # yesterday's midnight, UTC
    today = start + DAY_S
    db.execute("INSERT INTO leases (lease_id, workers, max_hours, max_spend, allow_rent, state, opened_at) "
               "VALUES ('lease-a', 1, 4, 10, 1, 'closed', ?)", (start,))
    fleet.events.record("rented", "a burst host", host_id="rented-a", lease_id="lease-a", numbers={"burst": 1})
    # $0.50 an hour from 22:00 yesterday to 02:00 today, written each half hour as a pass does.
    for n in range(1, 9):
        db.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) VALUES (?, ?, ?, ?, ?, ?)",
                   (today - 7200 + n * 1800 - 1, "lease-a", "rented-a", "estimate", 0.25 * n, "runpod"))
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.0)
    fleet.spend.await_charges(connection="runpod", instance_id="i-9", label=None, machine_id=None,
                              host_id="rented-a", lease_id="lease-a", released_at=today + 7200)
    provider.ended["i-9"] = (3.0, today + 7200)  # charged $3 for its $2 of estimate
    await fleet.read_charges_after_release()

    assert fleet.lease_spend(fleet.leases.get("lease-a")) == (pytest.approx(3.0), pytest.approx(2.0))
    stats = Stats(db, lambda: SimpleNamespace(hosts=[], stats=StatsConfig()))
    stats.roll_up()
    days = stats.query(start, start + 3 * DAY_S, bucket="day")
    assert days["totals"]["rented_usd"] == pytest.approx(3.0), "once, at the provider's figure"
    assert [point["rented_usd"] for point in days["points"]] == [pytest.approx(1.5), pytest.approx(1.5), 0.0]
    hours = stats.query(today - 7200, today + 7200)
    assert [point["rented_usd"] for point in hours["points"]] == [pytest.approx(0.75)] * 4
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.5), "today's half of it"


async def test_a_machine_that_moved_leases_charges_the_new_one_only_its_own_share(db):
    """A parked machine restarted for another lease (D115): of a figure that lagged, the lease
    before is counted what it estimated, and the new one the rest — not the whole again."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    first = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    second = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(first, ["for the test"])
    host.created_at -= 7200
    provider.instances[host.instance.instance_id].created_at = host.created_at
    hour = host.bid_hourly
    fleet.spend.record(lease_id=first.lease_id, host_id=host.host_id, source="estimate", amount=hour,
                       connection="runpod")
    host.move_to_lease(second.lease_id, now=time.time() - 3600)
    assert host.charges_base == pytest.approx(hour, rel=1e-3), "nothing reported yet: the estimate"
    await fleet.record_spend_all()
    await fleet.destroy(host, "for the test")
    (awaited,) = fleet.spend.awaited()
    assert awaited["lease_id"] == second.lease_id and awaited["charges_base"] == pytest.approx(hour, rel=1e-3)

    posted(provider)
    await fleet.read_charges_after_release()
    assert fleet.lease_spend(first)[0] == pytest.approx(hour, rel=1e-3)
    assert fleet.lease_spend(second)[0] == pytest.approx(hour, rel=1e-3), "its own hour, not both"


# --- across a restart ---


async def test_a_released_machine_is_still_read_after_a_supervisor_restart(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    lease, host = await rented_and_released(fleet)

    restarted = make_fleet(db, {"runpod": provider})
    assert restarted.margin("runpod") == 0.25
    posted(provider)
    await restarted.read_charges_after_release()
    (late,) = rows(db)
    assert late["host_id"] == host.host_id and late["lease_id"] == lease.lease_id
    assert restarted.margin("runpod") == 0.10

    # And a restart after that keeps the margin, from when the figure was read (D318).
    assert make_fleet(db, {"runpod": provider}).margin("runpod") == 0.10


async def test_a_machine_ended_while_no_supervisor_ran_is_read_after_it_too(db):
    """Found gone at a restart's adoption: its dead-man timer fired, or its provider took it."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["for the test"])
    host.charges_base = 0.05  # it moved leases once: that much of its figure was another's
    ref = fleet.published_ref(host)
    provider.end(host.instance.instance_id)

    class Row:
        host_id, lease_id, provider_ref, hourly_rate = host.host_id, lease.lease_id, ref, None

    restarted = make_fleet(db, {"runpod": provider})
    await restarted.adopt([Row()])
    (awaited,) = restarted.spend.awaited()
    assert (awaited["instance_id"], awaited["lease_id"]) == (host.instance.instance_id, lease.lease_id)
    assert awaited["label"] == host.instance.label and awaited["charges_base"] == 0.05

    # Found gone again by a later restart: still awaited once, from when it was first found.
    restarted.spend.await_charges(connection="runpod", instance_id=host.instance.instance_id, label=None,
                                  machine_id=None, host_id=host.host_id, lease_id=lease.lease_id,
                                  released_at=time.time() + 60)
    assert restarted.spend.awaited() == [awaited]


async def test_a_machine_found_gone_during_a_pass_is_read_after_it_too(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["for the test"])
    provider.end(host.instance.instance_id)
    await fleet.handle_evictions()
    assert host.released and events(fleet, "host_gone")
    (awaited,) = fleet.spend.awaited()
    assert awaited["host_id"] == host.host_id


# --- when reading stops ---


async def test_reading_stops_once_the_provider_says_the_charge_is_whole(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    await rented_and_released(fleet)
    posted(provider)
    provider.posted_charges_final = True
    await fleet.read_charges_after_release()
    assert len(rows(db)) == 1 and fleet.spend.awaited() == []
    asked = provider.calls.count("reported_charges")
    await fleet.read_charges_after_release()
    assert provider.calls.count("reported_charges") == asked, "asked no more"


async def test_reading_stops_once_the_window_has_passed(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    await rented_and_released(fleet)
    posted(provider)
    await fleet.read_charges_after_release()
    assert len(rows(db)) == 1 and len(fleet.spend.awaited()) == 1, "not said to be whole: asked again"

    db.execute("UPDATE charges_awaited SET released_at = ?", (time.time() - CHARGES_AFTER_RELEASE_S - 1,))
    await fleet.read_charges_after_release()
    assert fleet.spend.awaited() == [], "asked a last time, then no more"
    assert events(fleet, "charges_not_reported") == [], "a figure was read"
    asked = provider.calls.count("reported_charges")
    await fleet.read_charges_after_release()
    assert provider.calls.count("reported_charges") == asked


async def test_a_window_that_passes_with_no_figure_says_the_estimate_is_kept(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    lease, host = await rented_and_released(fleet)
    db.execute("UPDATE charges_awaited SET released_at = ?", (time.time() - CHARGES_AFTER_RELEASE_S - 1,))
    await fleet.read_charges_after_release()
    assert fleet.spend.awaited() == []
    (said,) = events(fleet, "charges_not_reported")
    assert said["host_id"] == host.host_id and said["lease_id"] == lease.lease_id
    assert "its lease keeps the pool's estimate for it" in said["summary"]
    assert fleet.margin("runpod") == 0.25


# --- how often, and how many calls ---


async def test_one_call_per_connection_per_cadence_however_many_machines_are_awaited(db):
    """RunPod's plug-in reads every pod's records in one request: three pods awaited, one call."""
    seen = []

    def billing(request):
        seen.append(request)
        assert request.url.path == "/v2/billing/pods"
        return httpx.Response(200, json={"records": [
            {"podId": pod, "startTime": "2026-12-09T00:00:00Z", "endTime": "2026-12-10T00:00:00Z",
             "totalAmount": amount} for pod, amount in (("pod-a", 0.11), ("pod-b", 0.22), ("pod-c", 0.33))]})

    client = httpx.AsyncClient(base_url="https://api.runpod.io/v2", transport=httpx.MockTransport(billing))
    runpod = RunPodProvider(client=client)
    runpod.set_credential("not-a-real-key")
    runpod._client = client
    fleet = make_fleet(db, {"runpod": runpod})
    fleet.charges_after_release_every_s = 600
    for n, pod in enumerate(("pod-a", "pod-b", "pod-c")):
        fleet.spend.await_charges(connection="runpod", instance_id=pod, label=None, machine_id=None,
                                  host_id=f"rented-{n}", lease_id="lease-a", released_at=time.time() - 60)

    await fleet.read_charges_after_release()
    assert len(seen) == 1
    assert sorted(r["amount"] for r in rows(db)) == pytest.approx([0.11, 0.22, 0.33])

    runpod._charges = None  # the plug-in's own ten seconds aside
    await fleet.read_charges_after_release()
    assert len(seen) == 1, "within the cadence: not asked"

    fleet._charges_after_release_at -= 600
    await fleet.read_charges_after_release()
    assert len(seen) == 2, "once more, for all three"


async def test_a_failing_read_is_said_retried_later_and_stops_nothing(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
    for _ in range(2):
        lease, _ = await rented_and_released(fleet)
        fleet.leases.close(lease.lease_id, "for the test: nothing more is rented")
    assert len(fleet.spend.awaited()) == 2
    posted(provider)
    working = provider.reported_charges
    asked = []

    async def refused(instance):
        asked.append(instance.instance_id)
        raise ProviderError("GET /billing/pods: 503 try again later")

    provider.reported_charges = refused
    for _ in range(3):
        await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert len(asked) == 3, "the first failure ends the connection's turn: one call a time"
    (said,) = events(fleet, "charges_unreadable")
    assert said["numbers"] == {"connection": "runpod", "error": "GET /billing/pods: 503 try again later",
                               "after_release": True}
    assert "for machines it has released could not be read" in said["summary"]
    assert len(fleet.spend.awaited()) == 2 and rows(db) == []

    provider.reported_charges = working
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert len(rows(db)) == 2 and fleet.margin("runpod") == 0.10

    provider.reported_charges = refused
    await fleet.read_charges_after_release()
    assert len(events(fleet, "charges_unreadable")) == 2, "failing again after it worked is said again"


async def test_one_machine_whose_read_always_fails_does_not_hold_back_the_others(db):
    """A plug-in that reads each instance on its own may fail on one for ever: each turn starts at
    the next machine, so the others on its connection are read all the same."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
    _, stuck = await rented_and_released(fleet)
    _, fine = await rented_and_released(fleet)
    posted(provider)
    working = provider.reported_charges

    async def one_refused(instance):
        if instance.instance_id == stuck.instance.instance_id:
            raise ProviderError("GET /billing/pods: 404 no such pod")
        return await working(instance)

    provider.reported_charges = one_refused
    for _ in range(2):
        await fleet.read_charges_after_release()
    assert {r["host_id"] for r in rows(db)} == {fine.host_id}
    assert len(events(fleet, "charges_unreadable")) == 1


async def test_a_plug_in_failing_in_its_own_way_is_said_without_its_words(db):
    """Not a provider error: the words are not the plug-in's own, and could carry anything."""
    fleet = make_fleet(db, {"runpod": lagging()})
    await rented_and_released(fleet)

    async def broken(instance):
        raise KeyError("token=not-a-real-secret")

    fleet.providers["runpod"].reported_charges = broken
    await fleet.read_charges_after_release()
    (said,) = events(fleet, "charges_unreadable")
    assert said["numbers"]["error"] == "the plug-in failed (KeyError)"
    assert "not-a-real-secret" not in said["summary"]


# --- a plug-in that reports no charges ---


async def test_a_plug_in_that_reports_no_charges_is_not_asked_after_a_release(db):
    fleet = make_fleet(db, {"verda": lagging(REPORTS_NONE)})
    provider = fleet.providers["verda"]
    await rented_and_released(fleet, connection="verda")
    assert fleet.spend.awaited() == []
    posted(provider)
    asked = provider.calls.count("reported_charges")
    await fleet.read_charges_after_release()
    assert provider.calls.count("reported_charges") == asked
    assert rows(db) == [] and fleet.margin("verda") == 0.25


async def test_a_connection_no_longer_configured_waits_out_its_window_unasked(db):
    fleet = make_fleet(db, {"runpod": lagging()})
    fleet.spend.await_charges(connection="gone", instance_id="i-1", label=None, machine_id=None,
                              host_id="rented-x", lease_id="lease-a", released_at=time.time())
    await fleet.read_charges_after_release()
    assert len(fleet.spend.awaited()) == 1 and fleet.providers["runpod"].calls == []
    db.execute("UPDATE charges_awaited SET released_at = ?", (time.time() - CHARGES_AFTER_RELEASE_S - 1,))
    await fleet.read_charges_after_release()
    assert fleet.spend.awaited() == []
