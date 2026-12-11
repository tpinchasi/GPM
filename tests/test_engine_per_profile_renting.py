"""A rented machine runs its profile's engine (D211), stage 2: renting.

A pool whose profiles run on several engines rents them side by side: each machine is sized,
imaged, started, recorded and published with its own profile's engine, and a replacement is
bought as the host it replaces was. Against the fake provider; nothing here spends money.
"""

import dataclasses

import httpx
import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.registry_logins import RegistryLogin
from gpm_server.state import RouterState
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.renting import Fleet

BIG, PAINTER_MODEL = "big:26b", "painter"
CHAT_MODEL, CHAT_BUILDS = "small:1b", {"variants": [{"tag": "small:1b", "engine": "ollama"}]}
BIG_FP4 = "org/Big-26B-NVFP4"
PAINTER = "registry.example/me/painter@sha256:" + "b" * 64
OLLAMA_IMAGE, VLLM_IMAGE = "ollama/ollama:0.40.15", "vastai/vllm:v0.29.0-cuda-12.9"

CATALOG = {
    BIG: {"variants": [{"tag": BIG, "engine": "ollama", "size_gb": 17.0},
                       {"tag": BIG_FP4, "engine": "vllm", "size_gb": 17.0}]},
    PAINTER_MODEL: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080,
                                  "start": ["python", "-m", "server", "--port", "8080"]}]},
}
PROFILES = {"chat-vllm": {BIG: BIG_FP4}, "chat": {BIG: BIG}, "images": [PAINTER_MODEL]}


def config(rent=("chat-vllm", "chat", "images"), profiles=None, **rented_overrides):
    rented = {
        "provider": "fake", "engine": "vllm", "image": VLLM_IMAGE, "workers": 2,
        "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
        "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
        "engine_setup": {"ollama": {"image": OLLAMA_IMAGE}},
        "model_profiles": PROFILES if profiles is None else profiles,
        "rent_profiles": list(rent),
    }
    rented.update(rented_overrides)
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": CATALOG,
        "containers": {"enabled": True},
        "hosts": [],
        "rented": rented,
    })


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        offers = [default_offer(f"o-{i}", f"m-{i}") for i in range(1, 6)]
        return Fleet(cfg, cfg.rented, FakeProvider(offers=offers), LeaseStore(database), EventLog(database),
                     SpendLedger(database))

    yield build
    for database in databases:
        database.close()


def open_lease(fleet):
    return fleet.leases.open(workers=6, max_hours=4, max_spend=10.0, allow_rent=True,
                             pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)


async def test_profiles_on_three_engines_rent_a_machine_of_each_with_its_own_setup(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    first = await fleet.rent_one(lease, [])
    second = await fleet.rent_one(lease, [])
    third = await fleet.rent_one(lease, [])
    by_profile = {h.profile: h for h in (first, second, third)}
    assert set(by_profile) == {"chat-vllm", "images", "chat"}

    vllm, container, ollama = by_profile["chat-vllm"], by_profile["images"], by_profile["chat"]
    assert (vllm.engine, vllm.engine_port, vllm.image) == ("vllm", 8000, VLLM_IMAGE)
    assert (ollama.engine, ollama.engine_port, ollama.image) == ("ollama", 11434, OLLAMA_IMAGE)
    assert (container.engine, container.engine_port, container.image) == ("container", 8080, PAINTER)

    onstart = {h.profile: fleet.provider.instances[h.instance.instance_id].spec.onstart for h in (vllm, container, ollama)}
    assert "python" in onstart["images"] and "8080" in onstart["images"], "the build's own start"
    assert "ollama" in onstart["chat"] and "ollama" not in onstart["chat-vllm"]
    assert {fleet.published_ref(h)["engine"] for h in (vllm, container, ollama)} == {"vllm", "container", "ollama"}
    assert fleet.engine_of(ollama).name == "ollama" and fleet.port_of(container) == 8080


async def test_each_machine_is_sized_and_built_for_its_own_engine(make_fleet):
    fleet = make_fleet(config())
    assert fleet.builds_of([BIG], {BIG: BIG}) == {BIG: BIG}
    assert fleet.engine_name_for({BIG: BIG}) == "ollama"
    assert fleet.engine_name_for({BIG: BIG_FP4}) == "vllm"
    assert fleet.engine_name_for({PAINTER_MODEL: PAINTER}) == "container"
    assert fleet.engine_name_for({}) == "vllm", "no builds: rented.engine"
    assert "--proxy" not in fleet.engine_start_command([BIG], {BIG: BIG_FP4})
    env = fleet.instance_env(2, [BIG], {BIG: BIG})
    assert any("11434" in value for value in env.values()), env


async def test_a_replacement_is_bought_as_the_host_it_replaces(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    for host in hosts:
        host.state = "ready"  # serving: none is passed over as a profile with a machine on its way (D213)
    ollama = next(h for h in hosts if h.profile == "chat")
    fleet._waiting_by_model = {PAINTER_MODEL: 5}  # left to itself, the next machine would be an images one
    assert fleet.profile_for_new_host() == "images"

    await fleet.give_up_for_value(ollama, "worse value than the market", 0.5)
    assert fleet.profile_for_new_host(lease.lease_id) == "chat", "bought as the host it replaces was"
    assert fleet.profile_for_new_host() == "chat", "a preview shows what the next rental would buy"
    other = open_lease(fleet)
    assert fleet.profile_for_new_host(other.lease_id) == "images", "another lease does not use it"
    replacement = await fleet.rent_one(lease, [])
    assert (replacement.profile, replacement.engine) == ("chat", "ollama")
    assert fleet.profile_for_new_host(lease.lease_id) == "images", "the held replacement is done"


async def test_a_hold_never_comes_before_a_model_no_host_serves(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    images = next(h for h in hosts if h.profile == "images")
    ollama = next(h for h in hosts if h.profile == "chat")
    await fleet.destroy(images, "gone")
    fleet.replace_later(ollama)
    assert fleet.profile_for_new_host(lease.lease_id) == "images", "the painter has no host at all: it comes first"


async def test_a_hold_no_offer_meets_is_used_by_one_search_and_blocks_nothing(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    ollama = next(h for h in hosts if h.profile == "chat")
    fleet.replace_later(ollama)
    fleet.provider.offers = []
    assert await fleet.rent_one(lease, []) is None
    assert fleet.replacement_profiles == [], "used by the search that found nothing"
    fleet._waiting_by_model = {PAINTER_MODEL: 5}
    assert fleet.profile_for_new_host(lease.lease_id) == "images"


async def test_a_hold_is_used_only_by_a_search_and_never_by_a_named_offer(make_fleet):
    """Found by review: a hold was used up where no search ran (no account could pay, D188), and a
    rental of an offer the operator named bought the held profile."""
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    fleet.replace_later(next(h for h in hosts if h.profile == "chat"))
    fleet._waiting_by_model = {PAINTER_MODEL: 5}

    fleet.balance_refusal = lambda name, hourly, **_: "no account would cover it"
    assert await fleet.rent_one(lease, []) is None
    assert [p for p, _, _ in fleet.replacement_profiles] == ["chat"], "no search ran: the hold stands"
    del fleet.balance_refusal

    named = await fleet.rent_one(lease, [], offer_id="o-4")
    assert named is not None and named.profile == "images", "the operator's machine, bought by the usual choice"
    assert [p for p, _, _ in fleet.replacement_profiles] == ["chat"], "and the hold untouched"


async def test_a_hold_survives_a_search_that_asked_no_market(make_fleet):
    """Found by review: after a re-bid search drew a rate limit, the replacement's search during the
    back-off asked nothing, and the hold was used up anyway."""
    from gpm_server.providers import ProviderRateLimited

    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    fleet.replace_later(next(h for h in hosts if h.profile == "chat"))
    real = fleet.provider.search_offers

    async def refused(query):
        raise ProviderRateLimited("429: slow down")

    fleet.provider.search_offers = refused
    await fleet._offers(fresh=True)  # the re-bid's search draws the refusal; the back-off starts
    fleet.provider.search_offers = real
    assert await fleet.rent_one(lease, []) is None
    assert [p for p, _, _ in fleet.replacement_profiles] == ["chat"], "no market was asked: the hold stands"


async def test_a_hold_is_used_up_by_an_answer_from_a_search_asked_a_moment_ago(make_fleet):
    """A search answered from the market's own answer of a moment ago (D206) is a search: the hold
    it follows is used up, though the provider is not asked again."""
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    fleet.replace_later(next(h for h in hosts if h.profile == "chat"))
    chat = fleet.rented.model_profiles["chat"]
    kept = await fleet._offers(fleet.policy_for(tuple(chat), dict(chat), cards_per_copy=1))
    assert kept.asked and kept

    async def not_again(query):
        raise AssertionError("the market was asked again within the reuse window")

    fleet.provider.search_offers = not_again
    replacement = await fleet.rent_one(lease, [])
    assert replacement is not None and replacement.profile == "chat"
    assert fleet.replacement_profiles == [], "answered from a search asked a moment ago: the hold is used up"


async def test_a_hold_is_used_up_when_the_first_rule_itself_picks_it(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    for host in hosts:
        if host.profile in ("chat", "chat-vllm"):
            await fleet.destroy(host, "gone")
    fleet.replace_later(next(h for h in hosts if h.profile == "chat"))
    replacement = await fleet.rent_one(lease, [])
    assert replacement.profile == "chat", "of the profiles holding the uncovered model, the held one"
    assert fleet.replacement_profiles == []


async def test_the_preview_shows_the_hold_of_the_lease_the_pass_rents_under(make_fleet):
    """Found by review: with two leases the preview showed a hold the pass's lease does not have."""
    fleet = make_fleet(config())
    shared = open_lease(fleet)
    hosts = [await fleet.rent_one(shared, []) for _ in range(3)]
    prepare = fleet.leases.open(workers=1, max_hours=1, max_spend=1.0, allow_rent=True,
                                pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    fleet.replacement_profiles.append(("chat-vllm", prepare.lease_id, __import__("time").time()))
    fleet._waiting_by_model = {PAINTER_MODEL: 5}
    assert fleet.lease_of(fleet.leases.open_leases(), None).lease_id == shared.lease_id
    assert fleet.profile_for_new_host() == "images", "the pass rents under the shared lease, which holds nothing"
    fleet.replace_later(next(h for h in hosts if h.profile == "chat"))
    assert fleet.profile_for_new_host() == "chat"
    assert fleet.cards_per_copy_for_new_host == 1


async def test_a_lost_re_bid_holds_the_profile_for_its_replacement(make_fleet):
    fleet = make_fleet(config(mode="interruptible"))
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    ollama = next(h for h in hosts if h.profile == "chat")
    ollama.rebid_at = 0.0  # re-bid long ago, and the machine is still not ours
    fleet.provider.evict(ollama.instance.instance_id)
    await fleet.handle_evictions()
    assert any(e["kind"] == "rebid_lost" for e in fleet.events.recent(20))
    assert fleet.profile_for_new_host(lease.lease_id) == "chat"


# --- one at a time, per profile (D213) ---


def shared_fleet(make_fleet, rent=("chat", "images"), hosts=5, **overrides):
    fleet = make_fleet(config(rent=rent, **overrides))
    fleet.config.limits.max_rented_hosts = hosts
    return fleet


async def one_pass(fleet, waiting=None):
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, waiting_by_model=waiting)


def coming(fleet):
    return sorted(h.profile for h in fleet.hosts.values() if not h.released)


async def test_two_profiles_on_different_engines_rent_in_the_same_pass(make_fleet):
    """Seen live: the images machine waited twelve minutes for the chat machine to become ready,
    though a chat machine can never serve the images model."""
    fleet = shared_fleet(make_fleet)
    fleet.leases.open(workers=4, max_hours=4, max_spend=10.0, allow_rent=True,
                      pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    await one_pass(fleet)
    assert coming(fleet) == ["chat", "images"]
    assert {h.state for h in fleet.hosts.values()} <= {"scheduling", "preparing"}, "neither waited for the other"
    assert {h.engine for h in fleet.hosts.values()} == {"ollama", "container"}


async def test_a_second_machine_of_a_profile_waits_for_the_first(make_fleet):
    fleet = shared_fleet(make_fleet)
    open_lease(fleet)  # six workers: more than the two machines' four
    await one_pass(fleet)
    await one_pass(fleet)
    assert coming(fleet) == ["chat", "images"], "one of each, and no second while each is on its way"
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert not step["would_rent"] and "one at a time per profile" in step["reasons"][0], "the plan shows the pass"

    next(h for h in fleet.hosts.values() if h.profile == "chat").state = "ready"
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert step["would_rent"]
    await one_pass(fleet)
    assert coming(fleet) == ["chat", "chat", "images"], "the images machine still on its way: a chat one"
    await one_pass(fleet)
    assert len(coming(fleet)) == 3


async def test_machines_on_their_way_count_towards_the_leases_workers(make_fleet):
    fleet = shared_fleet(make_fleet)
    fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                      pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    await one_pass(fleet)
    await one_pass(fleet)
    assert coming(fleet) == ["chat"], "the lease calls for one machine's workers: one, though images has none"
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert not step["would_rent"] and "on their way" in step["reasons"][0]


async def test_the_pools_host_limit_still_refuses_the_second_profile(make_fleet):
    fleet = shared_fleet(make_fleet, hosts=1)
    open_lease(fleet)
    await one_pass(fleet)
    assert len(coming(fleet)) == 1
    refusals = [e for e in fleet.events.recent() if e["kind"] == "rent_refused"]
    assert refusals and "limit of 1" in refusals[0]["summary"]


async def test_no_machine_is_bought_for_nobody_while_the_one_waited_for_is_on_its_way(make_fleet):
    fleet = shared_fleet(make_fleet)
    open_lease(fleet)
    await one_pass(fleet)
    by_profile = {h.profile: h for h in fleet.hosts.values()}
    by_profile["images"].state = "ready"
    await one_pass(fleet, waiting={BIG: 5})
    assert coming(fleet) == ["chat", "images"], "only chat's requests wait, and its machine is on its way"
    await one_pass(fleet, waiting={PAINTER_MODEL: 5})
    assert coming(fleet) == ["chat", "images", "images"], "the images requests are another profile's: not held"


async def test_a_hold_for_a_profile_on_its_way_is_kept_for_after_it(make_fleet):
    fleet = shared_fleet(make_fleet)
    lease = open_lease(fleet)
    await one_pass(fleet)
    by_profile = {h.profile: h for h in fleet.hosts.values()}
    by_profile["images"].state = "ready"
    fleet.replace_later(by_profile["chat"])
    assert fleet.profile_for_new_host(lease.lease_id) == "images", "chat's machine is on its way"
    assert [p for p, _, _ in fleet.replacement_profiles] == ["chat"], "passed over, not used up"
    by_profile["chat"].state = "ready"
    assert fleet.profile_for_new_host(lease.lease_id) == "chat"


async def test_one_at_a_time_switched_off_is_not_held_per_profile(make_fleet):
    fleet = shared_fleet(make_fleet, scale={"scale_up_after_s": 0, "one_at_a_time": False})
    assert not fleet.one_at_a_time_per_profile
    open_lease(fleet)
    await one_pass(fleet)
    assert len(coming(fleet)) == 1, "one a pass, as before: nothing about it changes"


# --- what a mixed pool says and keeps ---


async def test_a_container_profiles_private_image_is_given_its_login_in_a_pool_of_another_engine(make_fleet):
    """Found by review: the login was decided by the pool-wide container build, which a pool whose
    rented.engine is another has none of — so the machine was created unable to pull."""
    fleet = make_fleet(config(rent=("chat", "images")))
    login = RegistryLogin("registry.example", "me", "not-a-real-password", "k1")
    fleet.registry_login = lambda image: login if image.startswith("registry.example/") else None
    lease = open_lease(fleet)
    chat, images = await fleet.rent_one(lease, []), await fleet.rent_one(lease, [])
    assert images.profile == "images" and fleet.provider.registry_logins[images.instance.instance_id] == login
    assert chat.instance.instance_id not in fleet.provider.registry_logins, "Ollama's image needs none"

    refusing = make_fleet(config(rent=("chat", "images")))
    refusing.provider.capabilities = dataclasses.replace(refusing.provider.capabilities, private_images=False)
    refusing.registry_login = fleet.registry_login
    lease = open_lease(refusing)
    assert (await refusing.rent_one(lease, [])).profile == "chat"
    assert await refusing.rent_one(lease, []) is None
    assert "takes a registry login, and registry.example needs one" in (refusing.last_refusal or "")
    assert refusing.provider.calls.count("create") == 1


async def test_a_container_profile_with_weights_gets_its_agent_first_in_a_pool_of_another_engine(make_fleet):
    weighted = {**CATALOG, PAINTER_MODEL: {"variants": [{**CATALOG[PAINTER_MODEL]["variants"][0],
                                                          "weights": {"hub": "org/painter-weights"}}]}}
    cfg = PoolConfig.model_validate({**config().model_dump(mode="json", exclude_none=True), "catalog": weighted})
    fleet = make_fleet(cfg)
    lease = open_lease(fleet)
    host = next(h for h in [await fleet.rent_one(lease, []) for _ in range(2)] if h.profile == "images")
    assert fleet.weights_through_agent(host)
    onstart = fleet.provider.instances[host.instance.instance_id].spec.onstart
    assert fleet.rented_weights_dir(host.builds) in onstart, "the start waits for the weights"


async def test_a_mixed_pool_survives_a_restart_each_host_on_its_engine_and_port(make_fleet):
    from gpm_server.db import HostRow

    first = make_fleet(config())
    lease = open_lease(first)
    hosts = [await first.rent_one(lease, []) for _ in range(3)]
    successor = make_fleet(config())
    successor.provider = first.provider
    rows = [HostRow(host_id=h.host_id, kind="rented-interruptible", transport_type="http", priority=20,
                    dial_url="http://x", state="ready", workers=h.workers, capabilities=(), variants={},
                    resident=frozenset(), lease_id=h.lease_id, provider_ref=first.published_ref(h),
                    hourly_rate=h.bid_hourly) for h in hosts]
    await successor.adopt(rows)
    for h in hosts:
        adopted = successor.hosts[h.host_id]
        assert (adopted.engine, adopted.engine_port) == (h.engine, h.engine_port)
        assert successor.engine_of(adopted).name == h.engine


async def test_published_rows_and_console_rows_say_each_hosts_own_engine(tmp_path):
    cfg = config()
    cfg.auth.admin_keys = ["gpmx_mixed_admin"]
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        supervisor = Supervisor(cfg, database)
        fleet = supervisor.fleet
        fleet.provider_for("fake").offers = [default_offer(f"o-{i}", f"m-{i}") for i in range(1, 6)]
        lease = open_lease(fleet)
        hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
        for h in hosts:
            h.dial_url = "http://127.0.0.1:1"
        supervisor._publish_rented()
        published = {row.host_id: row.engine for row in supervisor.table.all() if row.host_id in fleet.hosts}
        assert published == {h.host_id: h.engine for h in hosts}

        app = create_control_app(supervisor, cfg)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pool") as client:
            status = (await client.get("/pool/status", headers={"Authorization": "Bearer gpmx_mixed_admin"})).json()
        assert {r["host_id"]: r["engine"] for r in status["rented"]} == {h.host_id: h.engine for h in hosts}
    finally:
        database.close()


async def test_images_are_refreshed_for_every_engine_the_pool_rents(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        cfg = config(image=None, engine_setup={})
        supervisor = Supervisor(cfg, database)
        asked = []
        supervisor.fleet.image_tracker.due = lambda engines, also=None, platforms=None: True
        async def refresh(engines, also=None, platforms=None):
            asked.append(list(engines))
        supervisor.fleet.image_tracker.refresh = refresh
        supervisor._refresh_images()
        await supervisor._image_refresh
        assert asked == [["vllm", "ollama"]], "every rented engine with no image named; the container build has none"
    finally:
        database.close()


async def test_several_container_images_under_a_container_pool_each_rent_their_own(make_fleet):
    """Found by review: with `rented.engine: container` and two container profiles, a machine got
    Ollama's default image (the pool-wide container build is none) and no registry login."""
    second = "registry.example/me/other@sha256:" + "c" * 64
    cfg = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [PAINTER_MODEL, "other"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "containers": {"enabled": True}, "hosts": [],
        "catalog": {PAINTER_MODEL: CATALOG[PAINTER_MODEL],
                    "other": {"variants": [{"tag": second, "engine": "container", "port": 8081,
                                            "start": ["python", "-m", "other", "--port", "8081"]}]}},
        "rented": {"provider": "fake", "engine": "container", "workers": 1, "bidding": {"premium": 0.02},
                   "scale": {"scale_up_after_s": 0}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                   "model_profiles": {"a": [PAINTER_MODEL], "b": ["other"]}, "rent_profiles": ["a", "b"]},
    })
    fleet = make_fleet(cfg)
    login = RegistryLogin("registry.example", "me", "not-a-real-password", "k1")
    fleet.registry_login = lambda image: login
    lease = open_lease(fleet)
    a, b = await fleet.rent_one(lease, []), await fleet.rent_one(lease, [])
    assert (a.profile, a.image, a.engine_port) == ("a", PAINTER, 8080)
    assert (b.profile, b.image, b.engine_port) == ("b", second, 8081)
    for host, word in ((a, "server"), (b, "other")):
        spec = fleet.provider.instances[host.instance.instance_id].spec
        assert spec.image == host.image and word in spec.onstart
        assert fleet.provider.registry_logins[host.instance.instance_id] == login


def _router(tmp_path, catalog, model_set, profiles, rent, hosts=(), engine="ollama"):
    cfg = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": model_set, "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "catalog": catalog, "hosts": list(hosts),
        "rented": {"provider": "fake", "engine": engine,
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                   "model_profiles": profiles, "rent_profiles": rent},
    })
    database = Database(tmp_path / f"router-{len(list(tmp_path.iterdir()))}.sqlite3")
    try:
        return RouterState(cfg, database)
    finally:
        database.close()


def rented_holds(state, name):
    return any(h.host_id is None for h in state._holders_of(name))


VISION = {"variants": [{"tag": "org/Vision-8B", "engine": "vllm", "inputs": ["image"]}]}
BOX = {"id": "box", "kind": "local", "engine": "vllm", "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}


def test_the_router_counts_only_what_some_profile_or_a_workload_would_rent(tmp_path):
    """Found by review: where the pool rents by profile, a model nothing would rent was counted as
    one a rented machine could hold, so a request for it waited for a host never bought."""
    loose = {"variants": [{"tag": "org/Loose-8B", "engine": "vllm", "inputs": ["image"]}]}
    state = _router(tmp_path, {"vision": VISION, "loose": loose}, ["vision", "loose"],
                    {"see": ["vision"]}, ["see"], hosts=[{**BOX, "models": ["loose"]}])
    assert rented_holds(state, "vision")
    assert not rented_holds(state, "loose"), "no profile holds it, and rented.engine (ollama) has no build of it"


def test_the_router_counts_a_profile_a_workload_may_name_though_the_pool_rents_another(tmp_path):
    state = _router(tmp_path, {"vision": VISION, CHAT_MODEL: CHAT_BUILDS}, ["vision", CHAT_MODEL],
                    {"see": ["vision"], "chat": [CHAT_MODEL]}, ["chat"], hosts=[{**BOX, "models": ["vision"]}])
    assert rented_holds(state, "vision"), "a workload may name the `see` profile, which is not rented"


def test_the_router_counts_what_a_workload_without_a_profile_would_rent(tmp_path):
    only = {"variants": [{"tag": "only:7b", "engine": "ollama"}]}
    catalog = {"vision": VISION, "only": {**only, "workloads_only": True}}
    state = _router(tmp_path, catalog, ["vision"], {"see": ["vision"]}, ["see"])
    assert rented_holds(state, "only"), "a workload of its own rents rented.engine's first build of it"


def test_the_router_counts_another_models_shared_tag_by_its_own_model(tmp_path):
    twin = {"variants": [{"tag": "org/Vision-8B", "engine": "vllm", "inputs": ["image"]}]}
    state = _router(tmp_path, {"vision": VISION, "twin": twin}, ["vision", "twin"], {"see": ["vision"]}, ["see"],
                    hosts=[{**BOX, "models": ["twin"]}])
    assert rented_holds(state, "vision") and not rented_holds(state, "twin")


def test_the_router_counts_a_rented_profile_of_another_engine_as_a_holder(tmp_path):
    """Found by review: only `rented.engine`'s builds counted, so a request only a vLLM profile could
    serve was refused `input_not_accepted` in a pool renting Ollama by default."""
    vision = {"variants": [{"tag": "org/Vision-8B", "engine": "vllm", "inputs": ["image"]}]}
    cfg = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["vision"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "catalog": {"vision": vision}, "hosts": [],
        "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                   "model_profiles": {"see": ["vision"]}, "rent_profiles": ["see"]},
    })
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        state = RouterState(cfg, database)
        assert any(h.host_id is None for h in state._holders["vision"]), "a rented vLLM machine could hold it"
    finally:
        database.close()


# --- the per-engine checks the first stage could not reach ---


def test_a_container_profile_beside_another_engine_holds_one_model_that_says_how_it_starts():
    second = "registry.example/me/other@sha256:" + "c" * 64
    other = {"variants": [{"tag": second, "engine": "container", "port": 8081, "start": ["python", "-m", "other"]}]}
    with pytest.raises(ValueError, match=r"rented.model_profiles.both holds one model"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL, "other"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {**CATALOG, "other": other}, "containers": {"enabled": True},
            "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"chat": {BIG: BIG}, "both": {PAINTER_MODEL: PAINTER, "other": second}},
                       "rent_profiles": ["chat", "both"]},
        })
    no_start = {**CATALOG, PAINTER_MODEL: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080}]}}
    with pytest.raises(ValueError, match="says no `start`"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": no_start, "containers": {"enabled": True}, "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"chat": {BIG: BIG}, "images": {PAINTER_MODEL: PAINTER}},
                       "rent_profiles": ["chat", "images"]},
        })


def test_another_engines_profile_split_across_cards_is_held_to_that_engine():
    with pytest.raises(ValueError, match=r"rented hosts run 'ollama', which cannot be told to split"):
        config(split_across_cards={"chat": 2})
    with pytest.raises(ValueError, match=r"rented.engine_setup.vllm.engine_start replaces it"):
        config(engine="ollama", image=OLLAMA_IMAGE, engine_setup={"vllm": {"image": VLLM_IMAGE,
                                                                             "engine_start": "vllm serve x"}},
               split_across_cards={"chat-vllm": 2})


def test_another_engines_profile_needs_an_image_that_carries_what_its_builds_need():
    speech = {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"]}]}
    with pytest.raises(ValueError, match=r"`rented.engine_setup.vllm.images` with `capabilities: \['audio-decoding'\]`"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, "speech"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {BIG: CATALOG[BIG], "speech": speech}, "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "image": OLLAMA_IMAGE,
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "engine_setup": {"vllm": {"images": [{"image": VLLM_IMAGE, "min_driver": "550"}]}},
                       "model_profiles": {"chat": {BIG: BIG}, "speech": ["speech"]},
                       "rent_profiles": ["chat", "speech"]},
        })


def test_the_router_and_a_workload_choose_the_same_build(tmp_path):
    """Found by review: the router took the catalog's first build for rented.engine, while a
    workload skips builds the engine does not serve or whose image is not listed — so the router
    counted a build no workload would rent."""
    from gpm_server.catalog import workload_build

    m = {"workloads_only": True, "variants": [{"tag": "m-tr", "serves": ["transcribe"]},
                                              {"tag": "m-chat", "engine": "ollama", "inputs": ["image"]}]}
    state = _router(tmp_path, {"vision": VISION, "m": m}, ["vision"], {"see": ["vision"]}, ["see"])
    assert workload_build(state.config, "m").tag == "m-chat"
    assert ("m", "m-chat") in state._rented_pairs and ("m", "m-tr") not in state._rented_pairs
