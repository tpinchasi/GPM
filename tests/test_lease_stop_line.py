"""Each provider's own cap margin; where a lease stops, said when it is opened; a reported charge
remembered across a restart; and a provider's charges that cannot be read, said once (D318).
Against fake providers: nothing here needs a cloud account or spends.

Found live (2026-12-09): the owner opened a lease with $5 and asked why it stopped at $3.75. The
margin was one for the whole pool, and the wide 25% because one enabled provider's plug-in reports
no charges — so every lease, whatever it spent on, held back 25% — while another's charge read had
been refused on every pass for weeks, silently, and what little had been reported was forgotten at
each restart. The owner's answer: "Each provider setting of margin".
"""

import time

import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.providers.base import ProviderCapabilities, ProviderError
from gpm_server.providers.fake import default_offer
from gpm_server.supervisor.renting import CHARGES_REMEMBERED_S, Fleet
from pydantic import ValidationError

REPORTS = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=True)
REPORTS_NONE = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=False)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def config(names, own=None, spend=None):
    rented = {"engine": "ollama",
              "providers": {name: {"type": f"fake-{name}", **(own or {}).get(name, {})} for name in names},
              "workers": 2, "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60},
              "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0}}
    if spend is not None:
        rented["spend"] = spend
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["m1"]}, "auth": {"app_keys": ["k"]}, "hosts": [], "rented": rented})


def make_fleet(db, providers, own=None):
    made = config(list(providers), own)
    return Fleet(made, made.rented, providers, LeaseStore(db), EventLog(db), SpendLedger(db))


def three(db, own=None):
    """The owner's three: two that report charges and have, one whose plug-in reports none."""
    fleet = make_fleet(db, {"runpod": FakeProvider(capabilities=REPORTS), "vast": FakeProvider(capabilities=REPORTS),
                            "verda": FakeProvider(capabilities=REPORTS_NONE)}, own)
    fleet.charges_reported_at.update(runpod=time.time(), vast=time.time())
    return fleet


def one(db):
    return make_fleet(db, {"runpod": FakeProvider(capabilities=REPORTS)})


def lease(fleet, max_spend=5.0):
    return fleet.leases.open(workers=2, max_hours=4, max_spend=max_spend, allow_rent=True)


def spent(fleet, lease_id, host, amount, connection, source="estimate"):
    fleet.spend.record(lease_id=lease_id, host_id=host, source=source, amount=amount, connection=connection)


def reported(db, connection, age_s=0.0):
    db.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) VALUES (?, ?, ?, ?, ?, ?)",
               (time.time() - age_s, "lease-old", "host-old", "reported", 0.42, connection))


# --- each provider's own margin ---


def test_a_provider_that_reports_no_charges_holds_back_its_own_share_only(db):
    """The rule found live: one such provider enabled held every lease at 25%."""
    fleet = three(db)
    assert {name: fleet.margin(name) for name in ("runpod", "vast", "verda")} == {
        "runpod": 0.10, "vast": 0.10, "verda": 0.25}
    assert fleet.margin_reason("runpod") is None and fleet.margin_reason("verda") == "reports_none"
    assert fleet.margin() == 0.25, "named no connection: the most conservative of those searched"


def test_the_stop_line_says_each_providers_stop_and_why(db):
    fleet = three(db)
    opened = lease(fleet)
    assert fleet.stops_at(opened) == {"runpod": pytest.approx(4.50), "vast": pytest.approx(4.50),
                                      "verda": pytest.approx(3.75)}
    assert fleet.stop_line(opened) == (
        "Of its $5.00 cap, the lease stops at $4.50 on runpod and vast (10% held back), at $3.75 on verda "
        "(25%: it reports no charges); spent on several, each provider's share is held back at its own rate.")


def test_a_provider_not_yet_reporting_is_said_with_the_margin_it_will_narrow_to(db):
    fleet = one(db)
    opened = lease(fleet)
    assert fleet.stop_line(opened) == (
        "Of its $5.00 cap, the lease stops at $3.75 on runpod (25%: it has not reported a charge in the last "
        "30 days; 10% once it has).")
    fleet.charges_reported_at["runpod"] = time.time()
    assert fleet.stop_line(opened) == "Of its $5.00 cap, the lease stops at $4.50 on runpod (10% held back)."


def test_a_narrow_margin_lapses_when_no_figure_has_come_for_the_window(db):
    """While running too, not only at a restart: a provider that stopped reporting goes back to
    the wide margin once its last figure is older than the window."""
    fleet = one(db)
    fleet.charges_reported_at["runpod"] = time.time() - CHARGES_REMEMBERED_S + 60
    assert fleet.margin("runpod") == 0.10
    fleet.charges_reported_at["runpod"] = time.time() - CHARGES_REMEMBERED_S - 60
    assert fleet.margin("runpod") == 0.25 and fleet.margin_reason("runpod") == "not_reported"


def test_a_renamed_connection_keeps_the_margin_its_provider_earned(db):
    """A rename while the pool runs (D174) carries on under the new name: records under the old
    one are its provider's (D133), and so is the figure it reported."""
    fleet = one(db)
    fleet.charges_reported_at["runpod"] = time.time()
    renamed = config(["pods"], own={"pods": {"type": "fake-runpod"}})
    fleet.config, fleet.rented = renamed, renamed.rented
    fleet.rename_connection("runpod", "pods")
    assert set(fleet.charges_reported_at) == {"pods"}
    assert fleet.margin("pods") == 0.10 and fleet.margin("runpod") == 0.10, "the old name is the same provider"


def test_a_paused_connection_is_held_at_its_wide_margin(db):
    fleet = one(db)
    fleet.charges_reported_at["runpod"] = time.time()
    fleet.paused.add("runpod")
    assert fleet.margin("runpod") == 0.25 and fleet.margin_reason("runpod") == "paused"


def test_with_nothing_to_rent_from_the_line_says_so(db):
    fleet = one(db)
    fleet.paused.add("runpod")
    assert fleet.stop_line(lease(fleet, 2.0)) == (
        "Of its $2.00 cap, the lease stops at $1.50 (25% held back): no provider connection can be rented from now.")


def test_a_lease_with_no_dollars_has_no_stop_line(db):
    fleet = one(db)
    assert fleet.stop_line(fleet.leases.open(workers=1, max_hours=1, max_spend=None, allow_rent=False)) is None


def test_a_connection_may_set_its_own_margins(db):
    fleet = three(db, own={"runpod": {"cap_safety_margin": 0.05}, "verda": {"margin_without_reported_charges": 0.4}})
    assert fleet.margin("runpod") == 0.05
    assert fleet.margin("vast") == 0.10, "unset: the pool's"
    assert fleet.margin("verda") == 0.40
    assert fleet.margins_of("runpod") == (0.05, 0.25)


@pytest.mark.parametrize("where", ["own", "spend"])
@pytest.mark.parametrize("value", [-0.01, 1.0, 1.5])
def test_a_margin_outside_zero_to_one_is_refused(where, value):
    """A lease's spend is grossed up by 1 / (1 - margin): 1 would divide by nothing, and a
    negative margin would let a lease spend past its cap."""
    with pytest.raises(ValidationError):
        if where == "own":
            config(["runpod"], own={"runpod": {"cap_safety_margin": value}})
        else:
            config(["runpod"], spend={"margin_without_reported_charges": value})


# --- a lease's cap across several providers ---


def test_with_one_margin_the_cap_is_reached_where_it_was_before(db):
    """Grossing each provider's spend up by its own margin is the rule before when every margin
    is the same: the lease is closed once its spend reaches the cap less that margin."""
    fleet = make_fleet(db, {"runpod": FakeProvider(capabilities=REPORTS), "vast": FakeProvider(capabilities=REPORTS)})
    fleet.charges_reported_at.update(runpod=time.time(), vast=time.time())
    for first, second in [(0.0, 4.49), (2.0, 2.49), (4.49, 0.0), (1.234, 3.2), (2.5, 2.01)]:
        opened = lease(fleet)
        spent(fleet, opened.lease_id, "h1", first, "runpod")
        spent(fleet, opened.lease_id, "h2", second, "vast")
        total = first + second
        assert fleet.budget_left(opened, "runpod") == pytest.approx(5.0 * 0.9 - total)
        assert fleet.budget_left(opened, "vast") == pytest.approx(5.0 * 0.9 - total)
        assert fleet.budget_left(opened) == pytest.approx(5.0 * 0.9 - total)
        assert (fleet.lease_grossed(opened) >= 5.0) == (total >= 4.5)


async def test_each_providers_spend_is_held_back_at_its_own_margin(db):
    fleet = three(db)
    opened = lease(fleet)
    spent(fleet, opened.lease_id, "on-verda", 2.0, "verda")
    spent(fleet, opened.lease_id, "on-runpod", 2.09, "runpod")
    # $2 on verda is $2.67 of the cap at 25%; $2.09 on runpod is $2.32 at 10%: $4.99 of $5.
    assert fleet.lease_grossed(opened) == pytest.approx(2.0 / 0.75 + 2.09 / 0.9)
    room = 5.0 - 2.0 / 0.75 - 2.09 / 0.9
    assert fleet.budget_left(opened, "runpod") == pytest.approx(room * 0.9)
    assert fleet.budget_left(opened, "verda") == pytest.approx(room * 0.75)
    assert fleet.budget_left(opened) == pytest.approx(room * 0.75), "none named: the most conservative"
    assert not await fleet.enforce_lease_limits(opened)

    spent(fleet, opened.lease_id, "on-runpod", 2.11, "runpod")
    assert await fleet.enforce_lease_limits(opened)
    capped = next(e for e in fleet.events.recent() if e["kind"] == "lease_capped")
    assert capped["numbers"]["margins"] == {"runpod": 0.10, "verda": 0.25}
    assert capped["numbers"]["enforced_at"] == pytest.approx(4.11 * 5.0 / (2.0 / 0.75 + 2.11 / 0.9))
    assert "runpod 10%, verda 25%" in capped["summary"]


async def test_spend_exactly_at_the_cap_less_its_margin_closes_the_lease(db):
    """As before the division: $4.50 of $5 at 10% is the cap reached, whatever the float says."""
    fleet = one(db)
    fleet.charges_reported_at["runpod"] = time.time()
    short = lease(fleet)
    spent(fleet, short.lease_id, "h", 4.49, "runpod")
    assert not await fleet.enforce_lease_limits(short)
    at = lease(fleet)
    spent(fleet, at.lease_id, "h", 4.5, "runpod")
    assert await fleet.enforce_lease_limits(at)


async def test_a_bursts_budget_holds_back_each_providers_share_at_its_own_margin(db):
    """$0.80 of a $1-a-day burst: within it at 10%, past it at 25% ($0.80 / 0.75 = $1.07)."""
    from types import SimpleNamespace

    for connection, ended in (("runpod", False), ("verda", True)):
        fleet = three(db)
        opened = lease(fleet)
        fleet.events.record("rented", "a burst host", host_id=f"b-{connection}", lease_id=opened.lease_id,
                            numbers={"burst": 1})
        spent(fleet, opened.lease_id, f"b-{connection}", 0.8, connection)
        drained = []

        async def drain(host, why, drained=drained):
            drained.append(why)

        fleet.workloads = {"w": None}
        fleet.hosts_of = lambda name, c=connection: [SimpleNamespace(burst=True, state="ready", host_id=f"b-{c}")]
        fleet.lease_of = lambda leases, name, opened=opened: opened
        fleet.rented_burst_of = lambda name: SimpleNamespace(budget=SimpleNamespace(per_day=1.0, per_month=None))
        fleet.drain = drain
        await fleet.enforce_burst_budgets([opened])
        assert bool(drained) is ended, connection
        if ended:
            assert "$0.8000 of its $1.00 a day, less a 25% margin" in drained[0]


async def test_the_plan_says_where_each_lease_stops(db):
    fleet = three(db)
    opened = lease(fleet)
    (step,) = [s for s in await fleet.plan(0) if s["step"] == "lease"]
    assert step["lease_id"] == opened.lease_id
    assert step["stops_at"] == {"runpod": 4.5, "vast": 4.5, "verda": 3.75}
    assert step["stop_line"] == fleet.stop_line(opened) and step["detail"] == "within its caps"


def test_a_lease_stops_on_each_provider_after_what_it_spent(db):
    fleet = three(db)
    opened = lease(fleet)
    spent(fleet, opened.lease_id, "on-verda", 1.0, "verda")
    stops = fleet.stops_at(opened)
    assert stops["verda"] == pytest.approx(3.75), "all of it on verda: where it always stopped"
    assert stops["runpod"] == pytest.approx(1.0 + (5.0 - 1.0 / 0.75) * 0.9)


def test_each_host_counts_at_the_higher_of_its_estimate_and_its_report(db):
    fleet = one(db)
    opened = lease(fleet)
    spent(fleet, opened.lease_id, "a", 1.0, "runpod")  # its report not in yet
    spent(fleet, opened.lease_id, "b", 0.5, "runpod")
    spent(fleet, opened.lease_id, "b", 0.9, "runpod", source="reported")
    assert fleet.lease_spend(opened) == (pytest.approx(1.9), pytest.approx(1.5))


def test_a_volumes_cost_is_its_own_connections(db):
    fleet = three(db)
    opened = lease(fleet)
    spent(fleet, opened.lease_id, "volume:v1", 0.3, "verda")
    spent(fleet, opened.lease_id, "h1", 0.6, "runpod")
    assert fleet.lease_spend_by_connection(opened) == {"verda": (0.3, 0.3), "runpod": (0.6, 0.6)}


def test_a_record_from_before_connections_is_the_legacy_connections(db):
    fleet = one(db)
    opened = lease(fleet)
    spent(fleet, opened.lease_id, "old", 0.7, None)
    assert fleet.lease_spend_by_connection(opened) == {"runpod": (0.7, 0.7)}


def test_a_bursts_spend_is_split_by_connection(db):
    fleet = three(db)
    opened = lease(fleet)
    for host, connection, amount in (("b1", "runpod", 0.4), ("b2", "verda", 0.3)):
        fleet.events.record("rented", "a burst host", host_id=host, lease_id=opened.lease_id, numbers={"burst": 1})
        spent(fleet, opened.lease_id, host, amount, connection)
    by = fleet.burst_spent_by_connection(opened.lease_id)
    assert by["today"] == {"runpod": pytest.approx(0.4), "verda": pytest.approx(0.3)}
    assert fleet.grossed(by["today"]) == pytest.approx(0.4 / 0.9 + 0.3 / 0.75)
    assert fleet.burst_spend(opened.lease_id, 0.0) == pytest.approx(0.7)


# --- remembered across a restart ---


def test_a_restart_keeps_the_narrow_margin_a_provider_earned(db):
    fleet = one(db)
    reported(db, "runpod", age_s=CHARGES_REMEMBERED_S - 3600)
    assert fleet.margin("runpod") == 0.25, "read when the fleet is made, not on every pass"

    restarted = one(db)
    assert restarted.margin("runpod") == 0.10
    assert restarted.charges_ever_reported


def test_a_reported_charge_older_than_the_window_is_not_remembered(db):
    reported(db, "runpod", age_s=CHARGES_REMEMBERED_S + 3600)
    fleet = one(db)
    assert fleet.margin("runpod") == 0.25 and fleet.margin_reason("runpod") == "not_reported"


def test_an_estimate_is_not_a_reported_charge(db):
    db.execute("INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) VALUES (?, ?, ?, ?, ?, ?)",
               (time.time(), "l", "h", "estimate", 1.0, "runpod"))
    assert one(db).margin("runpod") == 0.25


def test_a_reported_charge_from_before_connections_counts_for_the_legacy_connection(db):
    """A row that names no connection is the legacy one's (D129) — which is settled only once
    `claim_records` runs, under the pool lock: what was remembered is read again then."""
    reported(db, None)
    fleet = make_fleet(db, {"first": FakeProvider(capabilities=REPORTS), "second": FakeProvider(capabilities=REPORTS)})
    assert set(fleet.charges_reported_at) == {"first"}, "until settled, the legacy connection is the first"

    db.execute("INSERT INTO pool_meta (key, value) VALUES ('legacy_connection', 'second')")
    fleet.claim_records()
    assert set(fleet.charges_reported_at) == {"second"}
    assert (fleet.margin("first"), fleet.margin("second")) == (0.25, 0.10)


# --- a charge read that fails, said once ---


async def test_a_charge_read_that_fails_is_said_once_and_again_after_it_worked(db):
    fleet = one(db)
    fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={})
    assert fleet.hosts, "a host to read charges for"
    fleet.charges_reported_at.clear()
    words = {"now": "GET /billing/pods: 400 startTime and endTime must be provided together"}

    async def refused(instance):
        raise ProviderError(words["now"])

    provider = fleet.providers["runpod"]
    working = provider.reported_charges
    provider.reported_charges = refused

    def said():
        return [e for e in fleet.events.recent() if e["kind"] == "charges_unreadable"]

    for _ in range(3):
        await fleet.record_spend_all()
    (first,) = said()
    assert "runpod's charges could not be read" in first["summary"]
    assert "startTime and endTime must be provided together" in first["summary"]
    assert first["numbers"]["connection"] == "runpod"
    assert fleet.margin("runpod") == 0.25, "no figure: the wide margin, the safe side"

    words["now"] = "GET /billing/pods: 503 try again later"
    await fleet.record_spend_all()
    await fleet.record_spend_all()
    assert len(said()) == 2, "other words are said"

    provider.reported_charges = working
    await fleet.record_spend_all()
    assert fleet.margin("runpod") == 0.10
    provider.reported_charges = refused
    await fleet.record_spend_all()
    assert len(said()) == 3, "failing again after it worked is said again"


async def test_one_host_read_and_another_refused_is_said_once(db):
    """A plug-in that reads each host's charges on its own may refuse one and read another on
    the same pass: that is not "it worked", so the refusal is not said again on every pass."""
    fleet = one(db)
    fleet.providers["runpod"].offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
    opened = fleet.leases.open(workers=4, max_hours=4, max_spend=5.0, allow_rent=True)
    first = await fleet.rent_one(opened, ["for the test"])
    await fleet.rent_one(opened, ["for the test"])
    assert len([h for h in fleet.hosts.values() if not h.released]) == 2
    provider = fleet.providers["runpod"]
    working = provider.reported_charges

    async def one_refused(instance):
        if instance.instance_id == first.instance.instance_id:
            raise ProviderError("GET /billing/pods: 400 no such pod")
        return await working(instance)

    provider.reported_charges = one_refused
    for _ in range(3):
        await fleet.record_spend_all()
    assert len([e for e in fleet.events.recent() if e["kind"] == "charges_unreadable"]) == 1
    assert fleet.margin("runpod") == 0.10, "the other host's figure is a reported charge"


# --- the configuration's plan ---


def test_a_providers_own_margins_are_planned_and_said():
    """`gpm config plan` takes them, says what each provider's leases will hold back, and needs
    no restart: the margins are read on every pass (D318)."""
    from gpm_server.configplan import plan_changes

    before = config(["runpod", "verda"])
    after = config(["runpod", "verda"], own={"verda": {"margin_without_reported_charges": 0.4},
                                               "runpod": {"cap_safety_margin": 0.05}})
    (change,) = [c for c in plan_changes(before, after) if c.kind == "providers"]
    assert not change.needs_restart and change.refused is None and change.requires_retype is None
    assert ("a lease holds back 5% of its cap for what is spent on runpod once it has reported a charge, "
            "25% until then") in change.detail
    assert "40% until then" in change.detail
    assert not [c for c in plan_changes(after, after) if c.kind == "providers"], "unchanged: nothing said"
