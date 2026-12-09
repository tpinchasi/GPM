"""A model of the set that only a rented machine serves is rented for when it is asked for (D315).

Found live on 2026-12-08 with a clip model: under the shared lease's static renting the pool rented
only when the whole pool was short of workers ("no overflow: 1 wanted, 10 already available"),
never because one model had no ready machine. A request for such a model was answered `503
no_eligible_host` and counted as nothing; a clip job for it waited and failed `no_capacity`. The
owner chose (b): a request or job for a model of the set that no ready machine serves counts as
asking for a machine of the rented profile holding it, which the shared lease rents within its caps.

Against the fake provider and fake engines; nothing here spends money.
"""

import time

import pytest
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server.config import PoolConfig, ScaleConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.strategies import LeaseView, decide_rent_for_model
from gpm_server.supervisor.renting import Fleet, StoppedRenting

OWNED, CHAT, CLIP = "owned:1b", "chat:4b", "clip:14b"
OWNED_REPO, CHAT_REPO, CLIP_REPO = "org/Owned-1B", "org/Chat-4B", "org/Clip-14B"

CATALOG = {
    OWNED: {"variants": [{"tag": OWNED, "engine": "ollama"}, {"tag": OWNED_REPO, "engine": "vllm", "size_gb": 2.0}]},
    CHAT: {"variants": [{"tag": CHAT, "engine": "ollama"}, {"tag": CHAT_REPO, "engine": "vllm", "size_gb": 8.0}]},
    CLIP: {"variants": [{"tag": CLIP, "engine": "ollama"}, {"tag": CLIP_REPO, "engine": "vllm", "size_gb": 16.0}]},
}

LAPTOP = {"id": "laptop", "kind": "local", "workers": 2, "models": [OWNED],
          "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}


def config(*, hosts=None, allocation="lease", rent=("chat", "clips"), limits=None, **rented_overrides):
    rented = {
        "provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9", "workers": 1,
        "bidding": {"premium": 0.02},
        "offer_policy": {"min_disk_gb": 40, "max_all_in_hourly": 0.60},
        "model_profiles": {"chat": {CHAT: CHAT_REPO}, "clips": {CLIP: CLIP_REPO}, "owned": {OWNED: OWNED_REPO}},
        "rent_profiles": list(rent),
        "allocation": allocation,
    }
    rented.update(rented_overrides)
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [OWNED, CHAT, CLIP], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": CATALOG,
        "hosts": [LAPTOP] if hosts is None else hosts,
        "rented": rented,
        "limits": limits or {"max_rented_hosts": 4},
    })


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg, offers=None):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        provider = FakeProvider(offers=offers or [default_offer("o-1", "m-1"), default_offer("o-2", "m-2"),
                                                  default_offer("o-3", "m-3")])
        return Fleet(cfg, cfg.rented, provider, LeaseStore(database), EventLog(database), SpendLedger(database))

    yield build
    for database in databases:
        database.close()


def open_lease(fleet, **overrides):
    args = dict(workers=1, max_hours=4, max_spend=5.0, allow_rent=True,
                pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    args.update(overrides)
    return fleet.leases.open(**args)


async def run_pass(fleet, asked=None, idle=None, ready_workers=2):
    """One renting pass, the operator's laptop's two workers ready, with what asks as the supervisor
    would read it."""
    await fleet.pass_once(
        ready_workers_higher_tiers=ready_workers, idle_seconds=idle or {},
        only_rented=frozenset(fleet.config.models_only_rented()), asked_unserved=asked or {},
    )


def live(fleet):
    return [h for h in fleet.hosts.values() if not h.released]


def ready(host):
    host.state = "ready"
    host.ready_at = time.time()
    return host


def kinds(fleet):
    return [event["kind"] for event in fleet.events.recent(limit=200)]


# --- which models count ---


def test_a_model_only_a_rented_profile_holds_is_only_rented():
    assert set(config().models_only_rented()) == {CHAT, CLIP}


def test_a_model_a_machine_of_the_operators_in_service_holds_is_not():
    held = {**LAPTOP, "models": [OWNED, CLIP]}
    assert set(config(hosts=[held]).models_only_rented()) == {CHAT}


def test_a_machine_out_of_service_holds_nothing_here():
    """The live check's case: the Mac holding the clip model taken out of service for the rented run."""
    out = {**LAPTOP, "models": [OWNED, CLIP]}
    other = {"id": "box", "kind": "fixed-remote", "workers": 1, "models": [OWNED], "disabled": True,
             "transport": {"type": "http", "base_url": "http://127.0.0.1:2"}}
    assert CLIP not in config(hosts=[out, other]).models_only_rented()
    assert CLIP in config(hosts=[{**out, "disabled": True}, {**other, "disabled": False}]).models_only_rented()


def test_a_pool_that_rents_nothing_has_none():
    assert config(limits={"max_rented_hosts": 0}).models_only_rented() == []


def test_the_machines_the_lease_could_rent_for_a_model_are_its_profiles():
    machines = config(rent=("clips", "both"), model_profiles={
        "clips": {CLIP: CLIP_REPO}, "both": {CHAT: CHAT_REPO, CLIP: CLIP_REPO}}).rented_machines_for(CLIP)
    assert [(engine, [b.tag for b in builds]) for engine, builds in machines] == [
        ("vllm", [CLIP_REPO]), ("vllm", [CLIP_REPO])]
    assert config().rented_machines_for(OWNED) == [], "no profile the lease rents holds it"


COMMIT = "0123456789abcdef0123456789abcdef01234567"
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16", "size_gb": 10.0,
          "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}
CLIPPER = {**DRAWER, "tag": "clipper", "task": "text-to-video", "dtype": "bfloat16", "memory_in_turns_gb": 30.0}


def pictures_pool(build):
    """A pool of no machine of its own that rents `pytorch` machines for one model."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["made"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": {"made": {"variants": [build]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "pytorch", "workers": 1, "models": ["made"],
                   "bidding": {"premium": 0.02}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}},
    })


def test_a_queued_job_asks_only_where_every_machine_the_lease_could_rent_makes_clips(tmp_path):
    """From review: a job for a model whose rented build makes no clips would rent a machine, see it
    given up unused, and rent it again for as long as the job stays queued."""
    from types import SimpleNamespace

    from gpm_server.engines import VIDEO
    from gpm_server.supervisor.service import Supervisor

    assert pictures_pool(CLIPPER).every_rented_machine_does("made", VIDEO)
    assert pictures_pool(CLIPPER).every_rented_machine_does("made", VIDEO, "clipper"), "named by its build's tag"
    assert not pictures_pool(DRAWER).every_rented_machine_does("made", VIDEO)
    database = Database(tmp_path / "jobs.sqlite3")
    now = time.time()
    database.execute(
        "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
        "queued_at) VALUES (?, ?, ?, 'queued', 1, '640x480', '{}', ?, ?, ?)",
        ("video_" + "0" * 32, "owner", "made", b"\0" * 32, now, now))
    try:
        for build, asked in ((CLIPPER, {"made": (0, 1)}), (DRAWER, {})):
            supervisor = SimpleNamespace(config=pictures_pool(build), db=database,
                                         MACHINE_ASKED_WINDOW_S=Supervisor.MACHINE_ASKED_WINDOW_S)
            assert Supervisor._asked_unserved(supervisor, frozenset({"made"})) == asked
    finally:
        database.close()


def test_a_machine_bought_for_one_model_of_a_spread_set_is_published_holding_it_alone(make_fleet):
    """From review: where each machine holds one model of the set (D94), a ready one was published
    holding them all — so a request for another read it as ready and holding its model, and never
    asked for a machine of its own."""
    from types import SimpleNamespace

    from gpm_server.catalog import variants_for_host
    from gpm_server.supervisor.service import Supervisor

    cfg = without_profiles(engine="vllm", image="vastai/vllm:v0.29.0-cuda-12.9")
    fleet = make_fleet(cfg)
    assert fleet.one_model_per_host
    variants = variants_for_host([CHAT, CLIP], cfg.catalog, cfg.rented_capabilities("vllm"), "vllm")
    supervisor = SimpleNamespace(config=cfg, fleet=fleet)
    bought = SimpleNamespace(builds={}, models=(CLIP,))
    assert set(Supervisor._rented_variants_of(supervisor, bought, variants, "vllm")) == {CLIP}
    earlier = SimpleNamespace(builds={}, models=())
    assert set(Supervisor._rented_variants_of(supervisor, earlier, variants, "vllm")) == {CHAT, CLIP}, (
        "one bought before models were assigned holds the whole set (D97)")


# --- the strategy ---


def lease_view(**overrides):
    args = dict(lease_id="l-1", allow_rent=True, hours_left=3.0, dollars_left=4.0)
    args.update(overrides)
    return LeaseView(**args)


def test_the_strategy_rents_at_once_with_no_persistence_window():
    decision = decide_rent_for_model(CLIP, 1, 0, lease_view(), ScaleConfig(scale_up_after_s=600),
                                     on_its_way=0, rented_workers=0, lease_workers=1)
    assert decision.rent and decision.count == 1
    assert decision.reasons == ["renting one machine for clip:14b now",
                                "1 request refused in the last minute for clip:14b, which no ready machine serves"]


@pytest.mark.parametrize(("lease", "on_its_way", "rented", "words"), [
    (None, 0, 0, "no lease is open"),
    (lease_view(allow_rent=False), 0, 0, "does not allow renting"),
    (lease_view(), 1, 0, "already on its way; one at a time"),
    (lease_view(), 0, 1, "lease's 1 worker is all rented"),
    (lease_view(hours_left=0.5), 0, 0, "below the 1.0h a new host needs"),
])
def test_the_strategy_refuses_with_its_reason(lease, on_its_way, rented, words):
    decision = decide_rent_for_model(CLIP, 0, 1, lease, ScaleConfig(), on_its_way=on_its_way,
                                     rented_workers=rented, lease_workers=1)
    assert not decision.rent and words in decision.reasons[0]


# --- renting for it ---


async def test_a_request_for_it_rents_one_machine_of_the_profile_that_holds_it(make_fleet):
    """The gap: the lease's static demand sees no overflow (one worker wanted, two ready), and the
    pool's coverage-first choice would buy `chat`, the first profile no host serves."""
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})

    (host,) = live(fleet)
    assert host.profile == "clips" and host.models == (CLIP,)
    rented = next(e for e in fleet.events.recent(limit=50) if e["kind"] == "rented")
    assert rented["numbers"]["for_model"] == CLIP and rented["lease_id"] == lease.lease_id
    assert rented["numbers"]["reasons"][:2] == [
        "renting one machine for clip:14b now",
        "1 request refused in the last minute for clip:14b, which no ready machine serves"]


async def test_without_anything_asking_nothing_is_rented(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet)
    await run_pass(fleet)
    assert live(fleet) == []


async def test_a_queued_clip_job_asks_as_a_request_does(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (0, 1)})
    (host,) = live(fleet)
    assert host.profile == "clips"


async def test_one_machine_at_a_time_for_the_model(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, workers=4)
    await run_pass(fleet, asked={CLIP: (3, 2)})
    await run_pass(fleet, asked={CLIP: (5, 2)})
    assert len(live(fleet)) == 1, "the machine on its way serves it"


async def test_each_model_asked_for_gets_its_own_machine(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, workers=2)
    await run_pass(fleet, asked={CLIP: (1, 0), CHAT: (2, 0)})
    assert sorted(h.profile for h in live(fleet)) == ["chat", "clips"]


async def test_never_more_than_the_leases_workers(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, workers=1)
    await run_pass(fleet, asked={CLIP: (1, 0), CHAT: (2, 0)})
    (host,) = live(fleet)
    assert host.profile == "chat", "the most asked for first"
    refused = [e for e in fleet.events.recent(limit=50) if e["kind"] == "rent_refused"]
    assert refused and "all rented" in refused[0]["summary"] and refused[0]["numbers"]["for_model"] == CLIP


async def test_a_model_a_ready_rented_machine_serves_is_not_rented_for_again(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, workers=3)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    ready(live(fleet)[0])
    await run_pass(fleet, asked={CLIP: (4, 1)})  # refused a moment before it was ready
    assert len(live(fleet)) == 1


async def test_the_dynamic_allocation_rents_for_it_too_without_measured_load(make_fleet):
    fleet = make_fleet(config(allocation="dynamic"))
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    (host,) = live(fleet)
    assert host.profile == "clips"


async def test_a_pool_without_profiles_buys_its_rented_set(make_fleet):
    fleet = make_fleet(without_profiles())
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    (host,) = live(fleet)
    assert set(host.models) == {CHAT, CLIP}


# --- nothing without the authority to spend ---


async def test_no_lease_rents_nothing(make_fleet):
    fleet = make_fleet(config())
    await run_pass(fleet, asked={CLIP: (3, 1)})
    assert live(fleet) == [] and fleet.provider.instances == {}


async def test_a_lease_that_may_not_rent_rents_nothing(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, allow_rent=False, max_spend=None)
    await run_pass(fleet, asked={CLIP: (3, 1)})
    assert live(fleet) == []


async def test_a_spent_lease_is_closed_and_rents_nothing(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet)
    # Its whole cap spent on its one connection (per connection since D318).
    fleet.lease_spend_by_connection = lambda lease: {fleet.connection: (lease.max_spend, lease.max_spend)}
    await run_pass(fleet, asked={CLIP: (3, 1)})
    assert live(fleet) == [] and fleet.leases.open_leases() == []


async def test_the_leases_dollars_are_re_checked_after_the_strategy(make_fleet):
    """The strategy does not weigh dollars; the caps re-checked after it do (CLAUDE.md)."""
    fleet = make_fleet(config())
    open_lease(fleet)
    fleet.budget_left = lambda _lease, _connection=None: 0.0  # what is left once the margin is taken off
    await run_pass(fleet, asked={CLIP: (3, 1)})
    assert live(fleet) == []
    refused = [e for e in fleet.events.recent(limit=50) if e["kind"] == "rent_refused"]
    assert len(refused) == 1 and "left once the safety margin is taken off" in refused[0]["summary"]
    await run_pass(fleet, asked={CLIP: (4, 1)})
    assert len([e for e in fleet.events.recent(limit=50) if e["kind"] == "rent_refused"]) == 1, "said once"


async def test_the_pools_host_limit_is_re_checked(make_fleet):
    fleet = make_fleet(config(limits={"max_rented_hosts": 1}))
    open_lease(fleet, workers=3)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    await run_pass(fleet, asked={CLIP: (1, 0), CHAT: (1, 0)})
    assert len(live(fleet)) == 1
    refused = [e for e in fleet.events.recent(limit=50) if e["kind"] == "rent_refused"]
    assert any("at the pool's limit of 1" in e["summary"] and e["numbers"]["for_model"] == CHAT for e in refused)


async def test_a_profile_whose_renting_stopped_rents_nothing(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    demand = fleet.shared_stop_key(lease.lease_id, "clips", (CLIP,))
    fleet.renting_stopped[demand] = StoppedRenting(
        lease_id=lease.lease_id, workload=None, group=None, profile="clips", words="its engine would not start",
        failures=2, since=time.time(), max_spend=lease.max_spend, max_hours=lease.max_hours, config=fleet.config)
    await run_pass(fleet, asked={CLIP: (2, 0)})
    assert live(fleet) == [] and fleet.provider.instances == {}
    await run_pass(fleet, asked={CLIP: (2, 0), CHAT: (1, 0)})
    assert [h.profile for h in live(fleet)] == ["chat"], "another profile's machine is never bought in its place"


# --- a parked machine comes back first ---


async def test_a_parked_machine_holding_it_is_restarted_rather_than_a_new_one_rented(make_fleet):
    fleet = make_fleet(config())
    open_lease(fleet, workers=2)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    host = ready(live(fleet)[0])
    await run_pass(fleet, idle={host.host_id: 200})  # unused past idle_minutes: paused
    assert host.state == "parked"
    await run_pass(fleet, asked={CLIP: (1, 0)})
    assert host.state == "preparing" and len(fleet.provider.instances) == 1
    assert "park_restarted" in kinds(fleet)


# --- when it goes again ---


async def test_once_unused_it_goes_by_the_idle_limits(make_fleet):
    """D95 kept the only host serving a model for the lease's whole length; for a model only a
    rented machine serves, its next request now rents one back, so an idle one is let go (D64)."""
    fleet = make_fleet(config(teardown={"park_when_idle": False}))
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    host = ready(live(fleet)[0])
    await run_pass(fleet, idle={host.host_id: 30})
    assert not host.released, "in use a moment ago"
    await run_pass(fleet, idle={host.host_id: 200})
    assert host.released


def without_profiles(**rented):
    """Every rented machine holds the rented set: D95's last-host rule never applied here."""
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [OWNED, CHAT, CLIP], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": CATALOG,
        "hosts": [LAPTOP],
        "rented": {"provider": "fake", "engine": "ollama", "workers": 1, "models": [CHAT, CLIP],
                   "bidding": {"premium": 0.02}, "offer_policy": {"min_disk_gb": 40, "max_all_in_hourly": 0.60},
                   **rented},
    })


async def test_it_is_not_surplus_to_the_leases_overflow(make_fleet):
    """Under static renting the lease's one worker is covered by the laptop's two, so every rented
    host is surplus to the overflow: the one alone serving its model is kept while in use."""
    fleet = make_fleet(without_profiles(scale={"scale_down_after_s": 0}))
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    host = ready(live(fleet)[0])
    for _ in range(3):
        await run_pass(fleet, idle={host.host_id: 5})
    assert not host.released
    declined = [e for e in fleet.events.recent(limit=50) if e["kind"] == "teardown_declined"]
    assert len(declined) == 1 and CLIP in declined[0]["summary"], "said once"
    await run_pass(fleet, idle={host.host_id: 400})
    assert host.released, "unused, it goes"


async def test_a_model_the_operators_machine_holds_keeps_d95_as_it_was(make_fleet):
    """Unchanged where the model's requests would not rent a machine back: the only rented host
    serving a model a machine of the operator's holds is kept, idle or not (D95). Beside it, the
    one alone serving a model only rented machines serve is let go once unused."""
    fleet = make_fleet(config(rent=("owned", "chat", "clips"), scale={"scale_up_after_s": 0}))
    open_lease(fleet, workers=4)
    await run_pass(fleet, ready_workers=0)  # the lease's own demand: one of each profile (D213)
    by_profile = {h.profile: ready(h) for h in live(fleet)}
    assert set(by_profile) == {"owned", "chat", "clips"}
    idle = {by_profile["owned"].host_id: 200, by_profile["clips"].host_id: 200}
    await run_pass(fleet, idle=idle, ready_workers=0)
    assert by_profile["owned"].state == "ready" and not by_profile["owned"].released
    assert by_profile["clips"].state == "parked", "paused after idle_minutes, as any unused host"
    assert any(e["kind"] == "teardown_declined" and "the only host serving owned:1b" in e["summary"]
               for e in fleet.events.recent(limit=50))


async def test_a_machine_also_last_serving_a_model_the_operator_holds_keeps_d95_for_it(make_fleet):
    """From review: a machine bought for a model only rented machines serve, whose profile also
    holds one the operator's machine holds, is still the last rented host serving that one — D95
    keeps it for that model as it did before."""
    fleet = make_fleet(config(rent=("mixed", "chat"), teardown={"park_when_idle": False}, model_profiles={
        "mixed": {OWNED: OWNED_REPO, CLIP: CLIP_REPO}, "chat": {CHAT: CHAT_REPO}}))
    open_lease(fleet)
    await run_pass(fleet, asked={CLIP: (1, 0)})
    (host,) = live(fleet)
    ready(host)
    await run_pass(fleet, idle={host.host_id: 400})
    assert not host.released
    assert any(e["kind"] == "teardown_declined" and "the only host serving" in e["summary"]
               for e in fleet.events.recent(limit=50))


async def test_a_refusal_whose_figures_alone_moved_is_said_once(make_fleet, monkeypatch):
    """From review: in the lease's last hour its hours left change every 36 s in the second
    decimal; a refusal compared with them would be written that often."""
    fleet = make_fleet(config())
    open_lease(fleet, max_hours=0.9)
    start = time.time()
    for minute in range(3):
        monkeypatch.setattr(time, "time", lambda m=minute: start + 72 * m)
        await run_pass(fleet, asked={CLIP: (1, 0)})
    assert live(fleet) == []
    refused = [e for e in fleet.events.recent(limit=50) if e["kind"] == "rent_refused"]
    assert len(refused) == 1 and "0.90h left" in refused[0]["summary"]


# --- the plan says it ---


async def test_the_plan_says_what_it_would_rent_for_the_model(make_fleet):
    fleet = make_fleet(config())
    await run_pass(fleet, asked={CLIP: (2, 1)})  # no lease yet: nothing rented
    open_lease(fleet)
    steps = await fleet.plan(2)
    acquire = next(s for s in steps if s["step"] == "acquire")
    assert acquire["would_rent"] is False and "no overflow" in acquire["reasons"][0]
    step = next(s for s in steps if s["step"] == "acquire_for_model")
    assert step["model"] == CLIP and step["profile"] == "clips" and step["would_rent"] is True
    assert step["requests_refused"] == 2 and step["jobs_queued"] == 1


# --- end to end: the router's answer, and the supervisor's pass ---

RENTED_MODEL = "rented-model"
RENTING = {
    "provider": "fake", "engine": "ollama", "workers": 2, "models": [RENTED_MODEL],
    "offer_policy": {"min_gpu_memory_gb": 24, "min_disk_gb": 10, "max_all_in_hourly": 0.60},
    "bidding": {"premium": 0.02},
}


def end_to_end(**overrides):
    return pool_harness(
        [EngineSpec(id="laptop", resident={OWNED}, workers=2)],
        rentable=[EngineSpec(id="market-1", resident={RENTED_MODEL}, workers=2)],
        model_set=[OWNED, RENTED_MODEL],
        pool_settings={"models_per_host": "declared"},
        host_overrides={"laptop": {"models": [OWNED]}},
        rented={**RENTING, **overrides},
    )


def ask(pool, model, **headers):
    with pool.client() as client:
        return client.post("/v1/chat/completions", headers=headers,
                           json={"model": model, "messages": [{"role": "user", "content": "hi"}]})


def rented_hosts(pool):
    return [h for h in pool.supervisor.fleet.hosts.values() if not h.released]


def test_a_request_is_told_a_machine_is_starting_and_the_next_pass_rents_it():
    with end_to_end() as pool:
        pool.supervisor.fleet.open_lease(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        pool.reprobe()
        assert rented_hosts(pool) == [], "the lease's one worker is the laptop's: no overflow"

        answer = ask(pool, RENTED_MODEL)
        assert answer.status_code == 503 and answer.headers["Retry-After"] == "30"
        body = answer.json()
        assert body["reason"] == "machine_starting" and body["retry_after_s"] == 30
        assert "starting one for it" in body["detail"]
        assert pool.wait_for_log(1)[0]["reason"] == "machine_starting"

        pool.reprobe()
        (host,) = rented_hosts(pool)
        assert host.models == (RENTED_MODEL,)
        while_coming = ask(pool, RENTED_MODEL).json()
        assert while_coming["reason"] == "machine_starting" and host.host_id in while_coming["detail"]

        for _ in range(4):
            pool.reprobe()
            if host.state == "ready":
                break
        assert host.state == "ready"
        served = ask(pool, RENTED_MODEL)
        assert served.status_code == 200 and served.headers["X-GPM-Host"] == host.host_id
        assert len(rented_hosts(pool)) == 1


def test_a_queued_job_for_a_model_its_machine_would_not_make_clips_of_rents_nothing():
    """The supervisor's own read of the job table: a job the machine could never run asks for none.
    (Where it would make clips the job asks as a request does — above, from the same table.)"""
    with end_to_end() as pool:
        pool.supervisor.fleet.open_lease(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        now = time.time()
        # As the router writes one it has accepted (router/videos.py), waiting for a machine.
        pool.database.execute(
            "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
            "queued_at) VALUES (?, ?, ?, 'queued', 1, '640x480', '{}', ?, ?, ?)",
            ("video_" + "0" * 32, "owner", RENTED_MODEL, b"\0" * 32, now, now))
        pool.reprobe()
        assert rented_hosts(pool) == []


KIND_CATALOG = {
    OWNED: {"variants": [{"tag": OWNED, "engine": "ollama"}]},
    RENTED_MODEL: {"variants": [{"tag": "rented-chat", "engine": "ollama", "serves": ["chat"]},
                                {"tag": "rented-embed", "engine": "ollama", "serves": ["embed"]}]},
}


def test_a_request_no_machine_the_lease_could_rent_would_serve_asks_for_none():
    """From review: the model's rented profile holds a build that only chats. An embedding for it
    was told a machine was starting, and asked for one — rented, unused, parked, and restarted for
    the next embedding, over and over. Only a request every such machine would serve asks."""
    renting = {key: value for key, value in RENTING.items() if key != "models"}
    with pool_harness([EngineSpec(id="laptop", resident={OWNED}, workers=2)], model_set=[OWNED, RENTED_MODEL],
                      catalog=KIND_CATALOG, pool_settings={"models_per_host": "declared"},
                      host_overrides={"laptop": {"models": [OWNED]}},
                      rented={**renting, "model_profiles": {"chat": {RENTED_MODEL: "rented-chat"}},
                              "rent_profiles": ["chat"]}) as pool:
        pool.stop_supervisor()
        LeaseStore(pool.database).open(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        pool.loop.run(pool.state.registry.refresh())
        with pool.client() as client:
            embedding = client.post("/v1/embeddings", json={"model": RENTED_MODEL, "input": "hi"})
        assert embedding.status_code == 503 and embedding.json()["reason"] == "no_eligible_host"
        assert pool.wait_for_log(1)[0]["reason"] == "no_eligible_host", "nothing for the supervisor to count"
        assert ask(pool, RENTED_MODEL).json()["reason"] == "machine_starting", "a chat would be served"


def test_a_model_the_operators_ready_machine_serves_is_answered_as_before():
    with end_to_end() as pool:
        pool.supervisor.fleet.open_lease(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        assert ask(pool, OWNED).status_code == 200
        pool.reprobe()
        assert rented_hosts(pool) == []


def test_a_request_kept_off_rented_machines_asks_for_none():
    with end_to_end() as pool:
        pool.supervisor.fleet.open_lease(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        answer = ask(pool, RENTED_MODEL, **{"X-GPM-Keep-On": "owned"})
        assert answer.status_code == 503 and answer.json()["reason"] != "machine_starting"
        pool.reprobe()
        assert rented_hosts(pool) == []


def test_without_a_lease_the_request_is_told_none_can_rent_and_nothing_is_rented():
    with end_to_end() as pool:
        answer = ask(pool, RENTED_MODEL)
        assert answer.json()["reason"] == "no_lease" and "no lease that may rent is open" in answer.json()["detail"]
        pool.reprobe()
        assert rented_hosts(pool) == []


def test_the_sdk_waits_a_machine_starting_out():
    from gpm_client import PoolClient, PoolUnavailable, RetryPolicy

    with end_to_end() as pool:
        pool.supervisor.fleet.open_lease(workers=1, max_hours=2, max_spend=2.0, allow_rent=True)
        waits = []
        policy = RetryPolicy(max_wait_s=0.5, on_wait=lambda *args: waits.append(args))
        with PoolClient(pool.url, api_key=APP_KEY, retry_policy=policy) as client:
            with pytest.raises(PoolUnavailable):
                client.chat(RENTED_MODEL, [{"role": "user", "content": "hi"}])
        assert waits and waits[0][0] == "machine_starting", "waited, not failed fast as for no_lease"
