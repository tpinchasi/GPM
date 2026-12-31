"""What a rented machine's downloads cost is in the pool's own estimate (D391).

Found live: a machine fetched 137 GB, and the pool's estimate — its price for the time alone — read
$1.22 where the provider's figure ended at $1.73, so the lease's cap was held to the lower one until
the provider had posted its own. Each byte is counted once, as it arrives, on the lease open then.
"""

import asyncio
import time

import pytest
from fakes.fake_ollama import FakeOllama
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server import image_check
from gpm_server.config import PoolConfig
from gpm_server.db import Database, HostRow
from gpm_server.engines.base import PullResult
from gpm_server.engines.ollama import OllamaEngine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.providers.fake import default_offer
from gpm_server.supervisor import renting
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.renting import Fleet
from gpm_server.transports import build_client

A, B = "a-model:1", "b-model:1"
PER_GB = 0.02
DISK_GB = 60
GB = 10**9


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        yield database
    finally:
        database.close()


def make_fleet(db, provider=None, sizes=None):
    config = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": list(sizes or [A])},
        "catalog": {tag: {"variants": [{"tag": tag, "size_gb": gb}]} for tag, gb in (sizes or {}).items()},
        "auth": {"app_keys": ["k"]},
        "hosts": [{"id": "local-1", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        "rented": {"provider": "fake", "engine": "ollama", "workers": 2,
                   "offer_policy": {"min_disk_gb": DISK_GB, "max_all_in_hourly": 0.60},
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "teardown": {"pull_retry_after_s": 0, "min_pull_mbps": 0}},
    })
    provider = provider or FakeProvider(offers=[default_offer("o-1", "m-1", download_per_gb=PER_GB)])
    return Fleet(config, config.rented, provider, LeaseStore(db), EventLog(db), SpendLedger(db))


async def rented(fleet, max_spend=5.0):
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=max_spend, allow_rent=True)
    return lease, await fleet.rent_one(lease, ["for the test"])


def another_lease(fleet):
    return fleet.leases.open(workers=2, max_hours=4, max_spend=5.0, allow_rent=True)


def cents(amount):
    """The seconds a test takes cost a machine at these prices far less than this."""
    return pytest.approx(amount, abs=0.0005)


def report(*models):
    return {"models": list(models)}


def pulling(tag, done, total=20 * GB):
    return {"tag": tag, "on_disk": False, "pulling": {"tag": tag, "completed_bytes": done, "total_bytes": total}}


def on_disk(tag, size=20 * GB):
    return {"tag": tag, "on_disk": True, "size_bytes": size}


def row_of(fleet, host):
    return HostRow(host_id=host.host_id, kind="rented-interruptible", transport_type="http", priority=20,
                   dial_url="http://x", state="ready", workers=host.workers, capabilities=("cuda",), variants={},
                   resident=frozenset(), lease_id=host.lease_id, provider_ref=fleet.published_ref(host),
                   hourly_rate=host.bid_hourly)


async def restarted(db, fleet, host, without=()):
    row = row_of(fleet, host)
    for field in without:
        del row.provider_ref[field]
    after = make_fleet(db, fleet.provider)
    await after.adopt([row])
    return after, after.hosts[host.host_id]


# --- as early as the pool can know it ---


async def test_a_download_its_agent_is_running_counts_as_it_arrives_and_closes_a_lease_at_its_cap(db):
    fleet = make_fleet(db)
    lease, host = await rented(fleet, max_spend=0.30)
    fleet._note_fetched_by_agent(host, [A, B], report(pulling(A, 5 * GB)))
    await fleet.record_spend(lease)
    assert fleet.lease_spend(lease)[0] == cents(5 * PER_GB)
    assert not await fleet.enforce_lease_limits(lease)

    fleet._note_fetched_by_agent(host, [A, B], report(pulling(A, 16 * GB)))
    await fleet.record_spend(lease)
    assert await fleet.enforce_lease_limits(lease), "16 GB at $0.02 is past the $0.30, with the machine still fetching"


async def test_a_download_over_the_engines_own_api_counts_while_it_runs_and_once_though_cut(db):
    fleet = make_fleet(db)
    lease, host = await rented(fleet)
    loop = BackgroundLoop()
    engine = FakeOllama(resident=set())
    engine.pull_bytes, engine.pull_small_layers = 40 * GB, [2 * GB]
    engine.pull_delay_s, engine.pull_cut_times = 0.3, 1
    server = ServerHandle(engine.app, loop)
    client = build_client(fleet.config.hosts[0].transport, fleet.config.pool, server.base_url)
    try:
        loading = asyncio.create_task(fleet.load_model_set(host, OllamaEngine(), client))
        seen = []
        while not loading.done():
            await fleet.record_spend(lease)
            seen.append(fleet.lease_spend(lease)[0])
            await asyncio.sleep(0.05)
        assert await loading and engine.pulls == 2
        assert any(0.2 < spent < 0.7 for spent in seen), f"nothing was counted before it had all arrived: {seen}"
        assert seen == sorted(seen), "a total that goes down is read as begun again, and its rise counted twice"
        assert host.estimate() == cents(42 * PER_GB), "both layers, and the part before the cut once"
        # Asked for again — a machine started again after it was parked: nothing arrives, nothing is added.
        engine.pull_delay_s = 0
        host.progress.clear()
        before = host.download_cost
        frames = [(40 * GB, 40 * GB), (2 * GB, 2 * GB)]

        class Held(OllamaEngine):
            async def pull(self, client, tag, on_progress=None):
                for done, total in frames:
                    on_progress(done, total)
                return await super().pull(client, tag)

        assert await fleet.load_model_set(host, Held(), client)
        assert host.download_cost == before
        # Its disk had lost the large layer: that one is downloaded, and paid for, again.
        frames[:1] = [(0, 40 * GB), (25 * GB, 40 * GB), (40 * GB, 40 * GB)]
        assert await fleet.load_model_set(host, Held(), client)
        assert host.download_cost == pytest.approx(before + 40 * PER_GB)
        assert host.refetch_cost() == pytest.approx(before), "what fetching it all once more would cost"
    finally:
        await client.aclose()
        server.stop()
        loop.stop()


async def test_what_fetches_it_and_how_many_models_make_no_difference(db):
    fleet = make_fleet(db)
    _, host = await rented(fleet)
    tags = [A, B]
    fleet._note_fetched_by_agent(host, tags, report(pulling(A, 5 * GB), {"tag": "another:1", "on_disk": True,
                                                                        "size_bytes": 50 * GB}))
    fleet._note_fetched_by_agent(host, tags, report(on_disk(A), pulling(B, 0, None)))
    fleet._note_fetched_by_agent(host, tags, report(on_disk(A), pulling(B, 7 * GB)))
    fleet._note_fetched_by_agent(host, tags, report(on_disk(A), pulling(B, 2 * GB)))  # cut, and resumed
    fleet._note_fetched_by_agent(host, tags, report(on_disk(A), on_disk(B, 8 * GB)))
    fleet._note_fetched_by_agent(host, tags, report({**on_disk(A), "loaded": True}, on_disk(B, 8 * GB)))
    assert host.estimate() == cents(28 * PER_GB)


@pytest.mark.parametrize("said", [None, "x", -5, float("nan"), float("inf"), True, 10**40, 10**400, {}])
async def test_a_figure_that_is_none_counts_nothing_and_one_too_large_no_more_than_its_disk(db, said):
    """A rented machine is not trusted: a figure that is none counts nothing, and none stops a pass."""
    fleet = make_fleet(db)
    _, host = await rented(fleet)
    fleet._note_fetched_by_agent(host, [A], report(pulling(A, said)))
    fleet._note_fetched_by_agent(host, [A], {"models": "none"})
    assert 0 <= host.estimate() <= DISK_GB * PER_GB + 0.0005


def flapping(times=400):
    """A machine that says its model is all there, then that it is one byte into fetching it, for ever."""
    for _ in range(times):
        yield report(on_disk(A, 10**15), on_disk(B, 10**15))
        yield report(pulling(A, 1), pulling(B, 1))


@pytest.mark.parametrize("volume", [None, "vol-1"])
@pytest.mark.parametrize("sizes", [{A: 20, B: 8}, {A: 20, B: None}])
async def test_whatever_a_machine_reports_its_downloads_are_bounded_by_its_disk_twice(db, volume, sizes):
    """Found in review: bounded per model and per report, a machine that said its models came and went
    was charged another disk each time — $240 in 400 reports — and one pull over the engine's API any sum."""
    fleet = make_fleet(db, sizes=sizes)
    _, host = await rented(fleet)
    host.volume_id = volume
    assert host.offer.disk_gb > DISK_GB, "what the machine has free is not what was rented of it"
    fleet._note_fetched_by_agent(host, [A, B], report(on_disk(A, 10**15), on_disk(B, 10**15)))
    assert host.estimate() == cents(DISK_GB * PER_GB), "all its models at once, not each"
    for said in flapping():
        fleet._note_fetched_by_agent(host, [A, B], said)
    assert host.estimate() == cents(2 * DISK_GB * PER_GB), "and once more for all it ever fetched again"
    assert host.refetch_cost() == pytest.approx(DISK_GB * PER_GB)


async def test_a_machine_cannot_raise_its_own_bound_by_what_it_says_a_build_measures(db, monkeypatch):
    """Found in review: a build neither the catalog nor the hub sizes has the size its hosts measured,
    and this machine's own facts are such a measurement — $20,000 for one report of 10^15 bytes."""
    fleet = make_fleet(db, sizes={A: None})
    _, host = await rented(fleet)
    facts = {"engine": {"name": "ollama", "answers": True, "models_on_disk": [
        {"tag": A, "digest": "sha256:" + "a" * 64, "size_bytes": 10**15}]}}

    async def says(agent, transport=None):
        return AgentView(reachable=True, facts=facts)

    monkeypatch.setattr(renting.agents, "ask", says)
    host.agent = object()
    await fleet.ask_agent(host)
    assert fleet.download_sizes([A])[A] == pytest.approx(10**6), "the pool did keep what it said"
    fleet._note_fetched_by_agent(host, [A], report(on_disk(A, 10**15)))
    assert host.estimate() == cents(DISK_GB * PER_GB)
    for said in flapping():
        fleet._note_fetched_by_agent(host, [A], said)
    assert host.estimate() == cents(2 * DISK_GB * PER_GB)


async def test_a_container_builds_weights_are_counted_whole_though_only_its_image_has_a_size(db):
    """Found in review: with no `size_gb` its size is its image's, which left out the weights its agent
    fetches (D208) — $0.125 counted of $1.20."""
    from test_container_weights import config as with_weights
    from test_trained_models import DETECTOR, IMAGE

    fleet = make_fleet(db)
    _, host = await rented(fleet)
    fleet.config = with_weights()
    host.models, host.builds, host.engine = (DETECTOR,), {DETECTOR: IMAGE}, "container"
    image_check.remember(db, image_check.ImageCheck(image=IMAGE, checked=True, platforms=["linux/amd64"],
                                                    size_bytes=5 * GB, rented=True))
    assert fleet.download_sizes([DETECTOR], host.builds) == {DETECTOR: 5.0}
    fleet._note_fetched_by_agent(host, [IMAGE], report(pulling(IMAGE, 30 * GB, 60 * GB)))
    assert host.estimate() == cents(30 * PER_GB)
    fleet._note_fetched_by_agent(host, [IMAGE], report(on_disk(IMAGE, 60 * GB)))
    assert host.estimate() == cents(60 * PER_GB)


@pytest.mark.parametrize("disk", ["absent", None, "x", -1, 0])
async def test_a_record_without_the_disk_it_was_rented_with_takes_the_pools_own(db, disk):
    """A row from before it was written: never the offer's, which may be all the machine has free."""
    fleet = make_fleet(db)
    _, host = await rented(fleet)
    row = row_of(fleet, host)
    if disk == "absent":
        del row.provider_ref["disk_gb"]
    else:
        row.provider_ref["disk_gb"] = disk
    after = make_fleet(db, fleet.provider)
    await after.adopt([row])
    adopted = after.hosts[host.host_id]
    assert adopted.offer.disk_gb > DISK_GB
    for said in (report(on_disk(A, 40 * GB)), *flapping()):
        after._note_fetched_by_agent(adopted, [A], said)
    assert adopted.estimate() == cents(2 * DISK_GB * PER_GB)


async def test_a_pull_over_the_engines_own_api_is_bounded_the_same_way(db):
    fleet = make_fleet(db, sizes={A: 20})
    _, host = await rented(fleet)

    class Lies(OllamaEngine):
        async def pull(self, client, tag, on_progress=None):
            for done in (0, 10**15, 10**400):
                on_progress(done, 10**15)
            return PullResult(tag=tag, ok=True, bytes_total=10**15)

    for _ in range(3):
        assert (await fleet._pull_with_retries(host, Lies(), None, A)).ok
    assert host.estimate() == cents(2 * DISK_GB * PER_GB)


# --- once, and to the lease that was open ---


async def test_a_download_is_the_lease_befores_when_a_machine_moves_or_is_parked_and_restarted(db):
    fleet = make_fleet(db)
    first, host = await rented(fleet)
    host.note_fetched(A, 20 * GB, whole=True)
    host.settle()
    assert host.estimate() == cents(0.40), "settled into what it has cost, and not again beside it"
    await fleet.record_spend(first)

    await fleet.park(host, "between runs")
    second = another_lease(fleet)
    assert await fleet.restart_parked(second) is host
    host.note_fetched(A, 20 * GB, whole=True)  # still on its disk
    await fleet.record_spend(second)
    assert fleet.lease_spend(first)[0] == cents(0.40) and fleet.lease_spend(second)[0] == cents(0.0)

    # Gone from its disk after all: downloaded again, on the lease open now.
    host.note_fetched(A, 3 * GB)
    host.note_fetched(A, 20 * GB, whole=True)
    await fleet.record_spend(second)
    assert fleet.lease_spend(first)[0] == cents(0.40) and fleet.lease_spend(second)[0] == cents(0.40)


async def test_a_provider_figure_holding_the_download_leaves_none_of_it_to_the_next_lease(db):
    fleet = make_fleet(db)
    first, host = await rented(fleet)
    host.note_fetched(A, 20 * GB, whole=True)
    host.charges_read_estimate, host.reported_spend_total = host.estimate(), 0.41
    second = another_lease(fleet)
    host.move_to_lease(second.lease_id)
    assert host.charges_base == cents(0.41) and host.estimate() == cents(0.0)


# --- across a restart of the pool ---


async def test_a_pool_restarted_mid_download_counts_the_rest_and_nothing_twice(db):
    fleet = make_fleet(db)
    lease, host = await rented(fleet)
    host.note_fetched(A, 12 * GB)
    after, adopted = await restarted(db, fleet, host)
    assert adopted.estimate() == cents(0.24)
    after._note_fetched_by_agent(adopted, [A], report(pulling(A, 4 * GB)))  # taken up again
    assert adopted.estimate() == cents(0.24)
    after._note_fetched_by_agent(adopted, [A], report(on_disk(A)))
    assert adopted.estimate() == cents(0.40)

    adopted.settle()
    again, twice = await restarted(db, after, adopted)
    again._note_fetched_by_agent(twice, [A], report(on_disk(A)))
    assert twice.estimate() == cents(0.40)
    moved = another_lease(again)
    twice.move_to_lease(moved.lease_id)
    _, third = await restarted(db, again, twice)
    assert third.estimate() == cents(0.0), "the lease before's, still, after another restart"


BEFORE = ("download_base", "fetched", "fetched_whole", "fetched_again")


async def test_a_record_from_before_charges_its_lease_for_the_download_once(db):
    fleet = make_fleet(db)
    _, host = await rented(fleet)
    host.download_cost = 0.40  # as the release before kept it: known, and in no estimate
    host.charges_read_estimate, host.reported_spend_total = 0.10, 0.55
    after, adopted = await restarted(db, fleet, host, without=BEFORE)
    assert adopted.estimate() == cents(0.40)
    after._note_fetched_by_agent(adopted, [A], report(on_disk(A)))  # what that cost was for
    assert adopted.estimate() == cents(0.40)
    again, twice = await restarted(db, after, adopted)
    again._note_fetched_by_agent(twice, [A], report(on_disk(A)))
    assert twice.estimate() == cents(0.40)

    # The provider's figure held it already: only the time since that was read is the lease before's.
    twice.accrued, twice.accrued_at = 0.10, time.time()
    twice.move_to_lease(another_lease(again).lease_id)
    assert twice.charges_base == cents(0.55)


async def test_a_record_from_before_of_a_machine_that_moved_charges_its_new_lease_nothing(db):
    fleet = make_fleet(db)
    _, host = await rented(fleet)
    host.download_cost, host.charges_base = 0.40, 0.60
    after, adopted = await restarted(db, fleet, host, without=BEFORE)
    after._note_fetched_by_agent(adopted, [A], report(on_disk(A)))
    assert adopted.estimate() == cents(0.0) and adopted.download_cost == pytest.approx(0.40)
