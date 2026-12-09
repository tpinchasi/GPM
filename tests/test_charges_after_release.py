"""A rented machine's charge, read after it was released (D323). Against fake providers, and
RunPod's plug-in over a scripted API: nothing here needs a cloud account or spends.

D318 read a provider's charges only while the pool held the machine. RunPod's billing records lag
a pod's use — a pod released at about 06:44 UTC had no record at 06:49 — so a short rental never
got a reported charge: the ledger kept the pool's estimate for it, and RunPod never earned the
narrow cap margin. Asked whether the pool should keep reading charges after a machine is
released, the owner said "yes".
"""

import logging
import random
import sqlite3
import time
from types import SimpleNamespace

import httpx
import pytest
from gpm_server.config import PoolConfig, StatsConfig
from gpm_server.db import Database, HostRow
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.providers.base import ProviderCapabilities, ProviderError
from gpm_server.providers.fake import default_offer
from gpm_server.providers.runpod import RunPodProvider
from gpm_server.providers.vast import VastProvider
from gpm_server.stats import DAY_S, Stats
from gpm_server.supervisor.renting import CHARGES_AFTER_RELEASE_S, Fleet, _burst_spend_by_host

REPORTS = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=True)
REPORTS_NONE = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=False)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def config(names, types=None):
    rented = {"engine": "ollama",
              "providers": {name: {"type": (types or {}).get(name, f"fake-{name}")} for name in names},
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


def across_midnight(fleet, db, live=None):
    """A burst host's ledger as passes wrote it: $0.50 an hour from 22:00 yesterday to 02:00 today,
    a row each half hour — and, with `live`, the provider's figure read with each but the last, at
    that multiple of the estimate. The machine is awaited. Yesterday's and today's midnights (UTC)."""
    yesterday = time.time() - DAY_S
    start = yesterday - yesterday % DAY_S
    today = start + DAY_S
    db.execute("INSERT INTO leases (lease_id, workers, max_hours, max_spend, allow_rent, state, opened_at) "
               "VALUES ('lease-a', 1, 4, 10, 1, 'closed', ?)", (start,))
    fleet.events.record("rented", "a burst host", host_id="rented-a", lease_id="lease-a", numbers={"burst": 1})
    for n in range(1, 9):
        ts = today - 7200 + n * 1800 - 1
        db.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) VALUES (?, ?, ?, ?, ?, ?)",
                   (ts, "lease-a", "rented-a", "estimate", 0.25 * n, "runpod"))
        if live is not None and n < 8:
            db.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) "
                       "VALUES (?, ?, ?, ?, ?, ?)", (ts, "lease-a", "rented-a", "reported", 0.25 * n * live, "runpod"))
    fleet.spend.await_charges(connection="runpod", instance_id="i-9", label=None, machine_id=None,
                              host_id="rented-a", lease_id="lease-a", released_at=today + 7200)
    return start, today


async def charged(fleet, total):
    """The provider has posted `total` for the machine across midnight, and it is read."""
    provider = fleet.providers["runpod"]
    posted(provider)
    provider.ended["i-9"] = (total, time.time())
    await fleet.read_charges_after_release()


def by_day(db, start):
    stats = Stats(db, lambda: SimpleNamespace(hosts=[], stats=StatsConfig()))
    stats.roll_up()
    return [point["rented_usd"] for point in stats.query(start, start + 3 * DAY_S, bucket="day")["points"]]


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
    passed, estimate = rows(db, "estimate")
    assert estimate["amount"] > passed["amount"] and estimate["ts"] == pytest.approx(awaited["released_at"], abs=1), \
        "the estimate to its release, not to the pass before"
    assert late["ts"] == pytest.approx(estimate["ts"], abs=1e-3) and late["ts"] < awaited["released_at"] + 1, \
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


async def test_a_late_charge_a_little_over_the_estimate_is_not_said(db):
    """Half a percent over, or twice the estimate of a minute's rental — under the live rule's
    threshold, or under a cent: rounding and a provider's last seconds, not a machine billed past
    its bid (D323's review: a 0.5% overrun was said)."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
    await rented_and_released(fleet, hours=2.0, multiplier=1.005)
    await rented_and_released(fleet, hours=1 / 60, multiplier=2.0)
    posted(provider)
    await fleet.read_charges_after_release()
    assert len(rows(db)) == 2 and events(fleet, "spend_drift") == []


async def test_a_late_charge_growing_past_the_estimate_is_said_again_only_a_step_further(db):
    """Said once for a machine on its lease, and again only once its figure has risen a further
    `drift_alert` of the estimate since — through a restart too."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    _, host = await rented_and_released(fleet, hours=2.0)
    posted(provider)
    estimate = fleet.spend.newest_of(host.lease_id, host.host_id)["estimate"]
    step = fleet.rented.spend.drift_alert * estimate
    instance_id = host.instance.instance_id

    async def reads(fleet, over):
        provider.ended[instance_id] = (estimate + over, time.time())
        await fleet.read_charges_after_release()
        return [e["numbers"]["reported"] for e in events(fleet, "spend_drift")]

    assert await reads(fleet, step * 0.9) == [], "under the threshold"
    assert await reads(fleet, step * 1.5) == [pytest.approx(estimate + step * 1.5)]
    assert len(await reads(fleet, step * 2.0)) == 1, "risen half a step since it was said"
    restarted = make_fleet(db, {"runpod": provider})
    assert len(await reads(restarted, step * 2.4)) == 1, "nor after a restart"
    assert sorted(await reads(restarted, step * 2.6)) == [pytest.approx(estimate + step * 1.5),
                                                           pytest.approx(estimate + step * 2.6)]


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
    start, today = across_midnight(fleet, db)
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.0)
    await charged(fleet, 3.0)  # $3 for its $2 of estimate

    assert fleet.lease_spend(fleet.leases.get("lease-a")) == (pytest.approx(3.0), pytest.approx(2.0))
    stats = Stats(db, lambda: SimpleNamespace(hosts=[], stats=StatsConfig()))
    stats.roll_up()
    days = stats.query(start, start + 3 * DAY_S, bucket="day")
    assert days["totals"]["rented_usd"] == pytest.approx(3.0), "once, at the provider's figure"
    assert [point["rented_usd"] for point in days["points"]] == [pytest.approx(1.5), pytest.approx(1.5), 0.0]
    hours = stats.query(today - 7200, today + 7200)
    assert [point["rented_usd"] for point in hours["points"]] == [pytest.approx(0.75)] * 4
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.5), "today's half of it"
    assert fleet.burst_spend("lease-a", start) == pytest.approx(3.0)


async def test_a_late_charge_above_a_figure_read_live_adds_to_each_day_and_takes_none_away(db):
    """Read live at 1.5 times the estimate until 01:30, then whole after the release: what it adds
    goes to the hours it ran, and the day's spend a burst budget reads is the day the stats show —
    never less than before the late figure (D323's review: written as the whole-life total on each
    hour's row, it took today's spend from $1.35 down to $1.00)."""
    fleet = make_fleet(db, {"runpod": lagging()})
    start, today = across_midnight(fleet, db, live=1.5)
    before = fleet.burst_spend("lease-a", today)
    assert before == pytest.approx(1.125), "today's live figures: 01:00 to 01:30, at $0.75 an hour"
    await charged(fleet, 3.0)

    # $0.375 more than the $2.625 read live, an even share to each of the four hours.
    assert fleet.lease_spend(fleet.leases.get("lease-a"))[0] == pytest.approx(3.0)
    after = fleet.burst_spend("lease-a", today)
    assert after == pytest.approx(1.125 + 0.1875) and after > before
    assert fleet.burst_spend("lease-a", start) == pytest.approx(3.0)
    assert by_day(db, start) == [pytest.approx(1.5 + 0.1875), pytest.approx(1.125 + 0.1875), 0.0]


async def test_a_late_charge_read_twice_as_it_grows_counts_each_rise_in_its_hours(db):
    """Posted in parts: $1.50 first (below the estimate), then $3.00."""
    fleet = make_fleet(db, {"runpod": lagging()})
    start, today = across_midnight(fleet, db)
    await charged(fleet, 1.5)
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.0), "today's estimate, still the higher"
    await charged(fleet, 3.0)
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.5)
    assert fleet.burst_spend("lease-a", start) == pytest.approx(3.0)
    assert by_day(db, start) == [pytest.approx(1.5), pytest.approx(1.5), 0.0]


def whole_ledger_burst_spend(db, lease_id, since):
    """A burst's spend since a moment as gpm-server 0.124.0 was first reviewed reading it: a window
    over every row the lease's burst hosts ever had. The reader now reads only the period's rows,
    and must say the same."""
    ids = [r["host_id"] for r in db.query(
        "SELECT host_id FROM events WHERE kind = 'rented' AND lease_id = ? AND json_extract(numbers, '$.burst') = 1",
        (lease_id,))]
    marks = ",".join("?" * len(ids))
    per_host = {}
    for row in db.query(
            "SELECT host_id, source, SUM(CASE WHEN ts >= ? THEN MAX(0, amount - COALESCE(before, 0)) ELSE 0 END) "
            "AS spent, MAX(connection) AS connection FROM (SELECT host_id, source, ts, amount, connection, "
            "LAG(amount) OVER (PARTITION BY host_id, source ORDER BY id) AS before "
            f"FROM spend WHERE lease_id = ? AND host_id IN ({marks})) GROUP BY host_id, source",
            (since, lease_id, *ids)):
        was, named = per_host.get(row["host_id"], (0.0, None))
        per_host[row["host_id"]] = (max(was, max(0.0, float(row["spent"] or 0.0))), named or row["connection"])
    return per_host


def test_a_bursts_spend_read_from_its_periods_rows_alone_says_what_the_whole_ledger_says(db):
    """Random ledgers — rows written in time order, figures read after a release dated back over
    earlier hours, totals re-based lower, rows before connections naming none, the two sources'
    writes interleaved — read since many moments: the same figures, to the last bit (D323's review:
    a window over every row ran to 3.3 s a pass on a month of four hosts' rows)."""
    rng = random.Random(323)
    events = EventLog(db)
    rows = []
    for n in range(150):
        lease_id = f"lease-{n}"
        for h in range(rng.randint(1, 3)):
            host_id = f"rented-{n}-{h}"
            events.record("rented", "a burst host", host_id=host_id, lease_id=lease_id, numbers={"burst": 1})
            for source in ("estimate", "reported"):
                value, t, written = 0.0, 1_000_000.0, []
                for _ in range(rng.randint(0, 40)):
                    kind = rng.random()
                    if kind < 0.7 or not written:
                        t += rng.uniform(60, 3 * 3600)
                        value += rng.uniform(0, 0.4)
                        written.append((t, value))
                    elif kind < 0.85:  # read after a release: rising, dated back over earlier hours
                        for when in sorted(rng.uniform(written[0][0], t) for _ in range(rng.randint(1, 6))):
                            value += rng.uniform(0, 0.3)
                            written.append((when, value))
                    else:  # re-based lower
                        value = max(0.0, value - rng.uniform(0, 1.0))
                        written.append((t, value))
                named = rng.random() < 0.8
                rows += [(rng.random(), i, ts, lease_id, host_id, source, amount,
                          "runpod" if named or i > 3 else None) for i, (ts, amount) in enumerate(written)]
    # Interleaved at random across hosts and sources; each host's and source's rows keep their order.
    order: dict = {}
    for row in sorted(rows):
        order.setdefault((row[4], row[5]), []).append(row)
    queues = [sorted(q, key=lambda r: r[1]) for q in order.values()]
    with db.transaction() as conn:
        while queues:
            queue = rng.choice(queues)
            _, _, ts, lease_id, host_id, source, amount, connection = queue.pop(0)
            conn.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) "
                         "VALUES (?, ?, ?, ?, ?, ?)", (ts, lease_id, host_id, source, amount, connection))
            if not queue:
                queues.remove(queue)
    compared = 0
    for n in range(150):
        for since in (0.0, *(1_000_000.0 + rng.uniform(0, 40 * 3 * 3600) for _ in range(6)), 1e12):
            assert _burst_spend_by_host(db, f"lease-{n}", since) == whole_ledger_burst_spend(db, f"lease-{n}", since)
            compared += 1
    assert compared == 150 * 8


async def test_a_late_charge_below_a_figure_read_live_is_the_leases_and_takes_back_no_days_spend(db):
    """The provider's newest word is the machine's reported charge on its lease, as live. A day's
    spend, as the stats and a burst's budget read it, takes nothing back from a figure that fell:
    it is read as re-based, as a live one is."""
    fleet = make_fleet(db, {"runpod": lagging()})
    start, today = across_midnight(fleet, db, live=1.5)
    await charged(fleet, 2.4)  # below the $2.625 read live, above the $2.00 estimate
    late = rows(db)[-1]
    assert late["amount"] == pytest.approx(2.4) and late["ts"] == today + 7200, "one row, at the release"
    assert fleet.lease_spend(fleet.leases.get("lease-a"))[0] == pytest.approx(2.4)
    assert fleet.burst_spend("lease-a", today) == pytest.approx(1.125)
    assert by_day(db, start) == [pytest.approx(1.5), pytest.approx(1.125), 0.0]
    assert events(fleet, "spend_drift") == [], "nothing counted more than was counted live"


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


async def test_a_machine_read_live_hands_the_new_lease_its_figure_not_the_estimate(db):
    """Billed below its bid and read a pass ago: the lease before's share is what its provider
    reported, so the new lease's figure is its own time at the provider's rate (D323's review:
    the estimate as the share left the new lease short by the difference, for its whole life)."""
    provider = FakeProvider(capabilities=REPORTS)  # read live, as Vast's
    fleet = make_fleet(db, {"runpod": provider})
    first = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    second = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(first, ["for the test"])
    instance = provider.instances[host.instance.instance_id]
    host.created_at -= 7200
    instance.created_at = host.created_at
    provider.set_reported_charges(host.instance.instance_id, 0.8)
    await fleet.record_spend_all()
    hour = host.bid_hourly
    assert host.reported_spend_total == pytest.approx(1.6 * hour, rel=1e-3)
    host.move_to_lease(second.lease_id)
    assert host.charges_base == pytest.approx(1.6 * hour, rel=1e-3), "its figure, not the $2 hours estimated"

    host.accrued_at -= 3600  # an hour on the new lease
    instance.created_at -= 3600
    await fleet.record_spend_all()
    assert fleet.spend.newest_of(second.lease_id, host.host_id)["reported"] == pytest.approx(0.8 * hour, rel=1e-3)


def adopted_row(fleet, host):
    return HostRow(host_id=host.host_id, kind="rented-interruptible", transport_type="http", priority=20,
                   dial_url="http://x", state="ready", workers=host.workers, capabilities=("cuda",), variants={},
                   resident=frozenset(), lease_id=host.lease_id, provider_ref=fleet.published_ref(host),
                   hourly_rate=host.bid_hourly)


async def test_a_restart_between_two_moves_counts_the_first_leases_time_once(db):
    """What it cost its current lease, and from when, outlive a restart: lost, the restarted pool
    estimated it from the rental, and a second move took the first lease's hour as a share again."""
    provider = lagging()  # nothing read: the estimate carries each share
    fleet = make_fleet(db, {"runpod": provider})
    a, b, c = (fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True) for _ in range(3))
    host = await fleet.rent_one(a, ["for the test"])
    host.created_at -= 7200
    provider.instances[host.instance.instance_id].created_at = host.created_at
    host.move_to_lease(b.lease_id, now=time.time() - 3600)  # an hour on a, then an hour on b
    hour = host.bid_hourly
    assert host.charges_base == pytest.approx(hour, rel=1e-3)

    restarted = make_fleet(db, {"runpod": provider})
    await restarted.adopt([adopted_row(fleet, host)])
    adopted = restarted.hosts[host.host_id]
    assert adopted.estimate() == pytest.approx(hour, rel=1e-3), "b's hour, not the two since its rental"
    adopted.move_to_lease(c.lease_id)
    assert adopted.charges_base == pytest.approx(2 * hour, rel=1e-3), "a's hour and b's, each once"


async def test_an_adopted_machine_read_live_keeps_the_lease_befores_share_off_its_figure(db):
    provider = FakeProvider(capabilities=REPORTS)
    fleet = make_fleet(db, {"runpod": provider})
    a, b = (fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True) for _ in range(2))
    host = await fleet.rent_one(a, ["for the test"])
    instance = provider.instances[host.instance.instance_id]
    host.created_at -= 7200
    instance.created_at = host.created_at
    await fleet.record_spend_all()
    host.move_to_lease(b.lease_id)
    hour = host.bid_hourly
    assert host.charges_base == pytest.approx(2 * hour, rel=1e-3)

    restarted = make_fleet(db, {"runpod": provider})
    await restarted.adopt([adopted_row(fleet, host)])
    adopted = restarted.hosts[host.host_id]
    assert adopted.charges_base == pytest.approx(host.charges_base)
    adopted.accrued_at -= 3600  # an hour on b
    instance.created_at -= 3600
    await restarted.record_spend_all()
    assert restarted.spend.newest_of(b.lease_id, host.host_id)["reported"] == pytest.approx(hour, rel=1e-3), \
        "b's hour, not a's two as well"


async def test_a_figure_partly_posted_at_a_move_counts_its_lag_on_both_leases(db):
    """A documented limit (D323 (7)), on the safe side. Two hours on lease a, its figure read at an
    hour and a half's worth; an hour on b, and the figure catches up. One read cannot tell a machine
    billed below its bid from a figure partly posted, so the share is the figure read: a keeps its
    two hours' estimate, and b is charged the half hour that lagged as well as its own — at $0.12
    an hour, $0.18 for its $0.12 hour. Counted twice, never lost."""
    provider = FakeProvider(capabilities=REPORTS)
    fleet = make_fleet(db, {"runpod": provider})
    a, b = (fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True) for _ in range(2))
    host = await fleet.rent_one(a, ["for the test"])
    instance = provider.instances[host.instance.instance_id]
    host.created_at -= 7200
    instance.created_at = host.created_at
    provider.set_reported_charges(host.instance.instance_id, 0.75)  # an hour and a half posted of two
    await fleet.record_spend_all()
    host.move_to_lease(b.lease_id)
    hour = host.bid_hourly

    host.accrued_at -= 3600  # an hour on b, and every hour posted by then
    instance.created_at -= 3600
    provider.set_reported_charges(host.instance.instance_id, 1.0)
    await fleet.record_spend_all()
    assert fleet.lease_spend(a)[0] == pytest.approx(2 * hour, rel=1e-3), "a keeps its estimate"
    assert fleet.lease_spend(b)[0] == pytest.approx(1.5 * hour, rel=1e-3), "b: its hour and the half that lagged"


async def test_a_record_from_before_these_fields_adopts_with_its_estimate_from_the_rental(db):
    """A host published by gpm-server 0.123.0 or before has none of what 0.124.0 added to its
    record: it is adopted as it was, nothing taken from another lease and its estimate from its
    rental — the reading before."""
    provider = lagging()
    fleet = make_fleet(db, {"runpod": provider})
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    host = await fleet.rent_one(lease, ["for the test"])
    host.created_at -= 7200
    provider.instances[host.instance.instance_id].created_at = host.created_at
    row = adopted_row(fleet, host)
    added = ("charges_base", "label", "accrued", "accrued_at", "reported_spend_total", "charges_read_estimate")
    assert set(added) <= set(row.provider_ref)
    for field in added:
        del row.provider_ref[field]

    restarted = make_fleet(db, {"runpod": provider})
    assert await restarted.adopt([row]) == [host.host_id]
    adopted = restarted.hosts[host.host_id]
    assert (adopted.charges_base, adopted.accrued, adopted.accrued_at, adopted.reported_spend_total,
            adopted.charges_read_estimate) == (0.0, 0.0, None, 0.0, None)
    assert adopted.estimate() == pytest.approx(2 * host.bid_hourly, rel=1e-3)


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


async def test_a_charge_that_cannot_be_awaited_leaves_the_release_whole(db, caplog):
    """Written after the release's own bookkeeping, and never in its way: a prepare lease whose
    host is gone is closed, not left as spending authority, whatever the database said."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]

    def locked(**_):
        raise sqlite3.OperationalError("database is locked")

    fleet.spend.await_charges = locked
    for gone in (False, True):
        lease = fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
        host = await fleet.rent_one(lease, ["for the test"])
        host.prepared = True
        with caplog.at_level(logging.WARNING):
            if gone:
                provider.end(host.instance.instance_id)
                await fleet.handle_evictions()
            else:
                await fleet.destroy(host, "for the test")
        assert host.released and host.host_id not in fleet.hosts
        assert fleet.leases.get(lease.lease_id).state == "closed", "its prepare lease ended with it"
        assert [e for e in events(fleet, "lease_closed") if e["lease_id"] == lease.lease_id]
    assert [e for e in events(fleet, "released")]
    assert caplog.text.count("will not be read after its release: database is locked") == 2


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


async def test_a_window_ends_on_a_read_even_when_a_failure_cut_its_turn_short(db):
    """Two machines past their window, and the connection's first read fails: the one asked goes,
    the one its turn never reached is kept, and read next turn before it goes."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
    for _ in range(2):
        lease, _ = await rented_and_released(fleet)
        fleet.leases.close(lease.lease_id, "for the test")
    db.execute("UPDATE charges_awaited SET released_at = ?", (time.time() - CHARGES_AFTER_RELEASE_S - 1,))
    posted(provider)
    working = provider.reported_charges
    asked = []

    async def refused(instance):
        asked.append(instance.instance_id)
        raise ProviderError("GET /billing/pods: 503 try again later")

    provider.reported_charges = refused
    await fleet.read_charges_after_release()
    (kept,) = fleet.spend.awaited()
    assert asked == [a for a in asked if a != kept["instance_id"]] and len(asked) == 1, "the one asked went"

    provider.reported_charges = working
    await fleet.read_charges_after_release()
    assert fleet.spend.awaited() == []
    (late,) = rows(db)
    assert late["host_id"] == kept["host_id"], "read before it went"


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


async def test_vast_answers_for_every_released_machine_in_one_call(db):
    """Vast's plug-in reads every instance's daily charge rows in one request, as RunPod's does."""
    seen = []

    def charges(request):
        seen.append(request)
        assert request.url.path == "/api/v0/charges/"
        return httpx.Response(200, json={"results": [
            {"source": f"instance-{iid}", "type": "instance", "amount": amount}
            for iid, amount in (("101", 0.10), ("102", 0.20), ("102", 0.05))]})

    client = httpx.AsyncClient(base_url="https://console.vast.ai", transport=httpx.MockTransport(charges),
                               headers={"Authorization": "Bearer test"})
    fleet = make_fleet(db, {"vast": VastProvider(client=client)})
    for n, iid in enumerate(("101", "102", "103")):
        fleet.spend.await_charges(connection="vast", instance_id=iid, label=None, machine_id=None,
                                  host_id=f"rented-{n}", lease_id="lease-a", released_at=time.time() - 60)
    await fleet.read_charges_after_release()
    assert len(seen) == 1
    assert sorted(r["amount"] for r in rows(db)) == pytest.approx([0.10, 0.25])
    assert [r["instance_id"] for r in fleet.spend.awaited()] == ["101", "102", "103"], \
        "none said whole, and 103 has no row yet: all asked again"
    assert fleet.margin("vast") == 0.10


async def test_a_connection_renamed_while_machines_are_awaited_reads_them_under_its_new_name(db):
    """Renamed while the pool runs (D174): its records keep the name they were written under, and
    resolve to the provider's new one (D133) — what is read, and what is said, carry on."""
    fleet = make_fleet(db, {"runpod": lagging()})
    provider = fleet.providers["runpod"]
    await rented_and_released(fleet)
    working = provider.reported_charges

    async def refused(instance):
        raise ProviderError("GET /billing/pods: 503 try again later")

    provider.reported_charges = refused
    await fleet.read_charges_after_release()
    assert len(events(fleet, "charges_unreadable")) == 1

    renamed = config(["pods"], types={"pods": "fake-runpod"})
    fleet.config, fleet.rented = renamed, renamed.rented
    fleet.rename_connection("runpod", "pods")
    await fleet.read_charges_after_release()
    assert len(events(fleet, "charges_unreadable")) == 1, "the same failure, said once under either name"

    provider.reported_charges = working
    posted(provider)
    await fleet.read_charges_after_release()
    (late,) = rows(db)
    assert late["connection"] == "runpod", "written under the name it was rented under (D133)"
    assert set(fleet.charges_reported_at) == {"pods"} and fleet.margin("pods") == 0.10
    assert fleet.spend.awaited()[0]["connection"] == "runpod"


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
