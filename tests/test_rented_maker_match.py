"""A rented machine's cards are the maker's its engine's image is built for (D303).

Every engine a machine is rented for says the accelerator platforms its rented image runs on, and
every search that leads to a rental is for one of them: another maker's card, and one whose maker
the provider does not say, is refused before the bid — whichever way the machine's image is chosen
(a followed line, one pinned image, a list by driver, a container build's own), and whether it is
bought for the shared pool, by a profile, for a workload or as an offer an operator named. The host
rented is then of the platform its offer said, never one typed in `rented.capabilities`.

The fake provider, serving both makers' cards and cards of no maker said; nothing here spends money
or needs a card."""

import dataclasses
import time
import types

import httpx
import pytest
from gpm_server import sizing
from gpm_server.catalog import workload_build
from gpm_server.config import (
    OfferPolicy,
    PoolConfig,
    engine_accelerators,
    rented_accelerators_of,
    rented_capabilities_of,
)
from gpm_server.db import Database, HostRow
from gpm_server.engines import get_engine
from gpm_server.engines.ollama import OllamaEngine
from gpm_server.engines.vllm import VllmEngine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, OfferQuery, default_offer
from gpm_server.state import RouterState
from gpm_server.strategies import accelerator_refusal, rank_offers, reject_reasons
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.renting import Fleet, describe_query
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest
from gpm_server.workload_store import Workload, WorkloadStore
from test_trained_models import ONNX_BUILD

MODEL = "chat"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CONTAINER_IMAGE = "registry.example/me/chat@sha256:" + "c" * 64
#: A build of each engine a machine is rented for today.
BUILDS = {
    "ollama": {"tag": "chat:7b", "size_gb": 5.0},
    "vllm": {"tag": "org/Chat-7B", "engine": "vllm", "size_gb": 5.0},
    "onnx": ONNX_BUILD,
    "container": {"tag": CONTAINER_IMAGE, "engine": "container", "port": 8080,
                  "start": ["python", "-m", "server", "--port", "8080"]},
    "pytorch": {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16", "size_gb": 10.0,
                "weights": {"hub": "owner/drawing-model", "revision": COMMIT}},
}
#: Every way a rented machine's image is chosen (D92, D177, D183), by engine.
PATHS = {
    "ollama, the release line it follows": ("ollama", {}),
    "ollama, one pinned image": ("ollama", {"image": "ollama/ollama:0.40.15"}),
    "vllm, the release lines it follows": ("vllm", {}),
    "vllm, one pinned image": ("vllm", {"image": "vastai/vllm:v0.29.0-cuda-12.9"}),
    "vllm, a list of images by driver": ("vllm", {"images": [{"image": "example/vllm:new", "min_driver": "580"},
                                                            {"image": "example/vllm:old", "min_driver": "550"}]}),
    "onnx, the image its agent installs on": ("onnx", {}),
    "container, the build's own image": ("container", {}),
    "pytorch, the image its agent installs on": ("pytorch", {}),
}
ENGINES = sorted(BUILDS)

WRONG_MAKER = "accelerator: rocm, not cuda"
NO_MAKER = "accelerator: this machine does not say who made its cards, and cuda is required"
ADMIN_KEY = "gpmx_maker_admin"


def config(engine="ollama", *, build=None, catalog=None, policy=None, **rented):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [MODEL], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"], "admin_keys": [ADMIN_KEY]},
        "containers": {"enabled": True},
        "catalog": catalog or {MODEL: {"variants": [build or BUILDS[engine]]}},
        "hosts": [],
        "limits": {"max_rented_hosts": 6},
        "workloads": {"min_reliability": 0.0},
        "rented": {"provider": "fake", "engine": engine, "workers": 1, "models": [MODEL],
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00, **(policy or {})}, **rented},
    })


def card(offer_id, accelerator="cuda", **said):
    """A one-card machine that passes every search here but for who made its card."""
    base = dict(gpu_memory_gb=48.0, disk_gb=200.0, driver_version="580.95.05", compute_capability="8.6", ram_gb=64.0)
    return default_offer(offer_id, f"m-{offer_id}", accelerator=accelerator, **{**base, **said})


def mixed():
    """AMD's card and a card of no maker said, both cheaper than NVIDIA's: left to price alone, the
    pool would take either before it."""
    return [card("amd", "rocm", min_bid_hourly=0.05), card("unsaid", None, min_bid_hourly=0.06),
            card("nvidia", "cuda", min_bid_hourly=0.30)]


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg, offers):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        return Fleet(cfg, cfg.rented, FakeProvider(offers=offers), LeaseStore(database), EventLog(database),
                     SpendLedger(database))

    yield build
    for database in databases:
        database.close()


@pytest.fixture
def make_supervisor(tmp_path):
    databases = []

    def build(cfg, offers):
        database = Database(tmp_path / f"pool{len(databases)}.sqlite3")
        databases.append(database)
        supervisor = Supervisor(cfg, database)
        supervisor.fleet.provider_for("fake").offers = offers
        return supervisor

    yield build
    for database in databases:
        database.close()


def open_lease(fleet, workers=1):
    return fleet.leases.open(workers=workers, max_hours=4, max_spend=10.0, allow_rent=True,
                             pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)


async def acquire_step(fleet):
    return next(s for s in await fleet.plan(0) if s["step"] == "acquire")


# --- every engine, every way its image is chosen ---


@pytest.mark.parametrize("engine", ENGINES)
def test_every_engine_rented_today_says_its_image_runs_on_nvidias_cards(engine):
    """NVIDIA's first for every engine; Ollama's also on AMD's, from its own ROCm image (D309), and
    vLLM's, from its own ROCm repository's (D332); the engines whose agent installs them from locked
    sets also on AMD's, rented there only where the agent carries a ROCm set for them (D335,
    D336) — as this release does."""
    said = ("cuda", "rocm") if engine in ("ollama", "vllm", "pytorch", "onnx") else ("cuda",)
    assert get_engine(engine).accelerators == said
    assert engine_accelerators(get_engine(engine)) == said


@pytest.mark.parametrize("path", PATHS)
async def test_only_a_machine_of_the_engines_maker_is_rented_whatever_chooses_its_image(make_fleet, path):
    engine, rented = PATHS[path]
    fleet = make_fleet(config(engine, **rented), mixed())
    policy = fleet.next_host_policy()
    assert policy.accelerators == ["cuda"]
    ranked, rejected = rank_offers(fleet.provider.offers, policy, fleet.rented.bidding, 4.0, 5.0)
    assert [o.offer_id for o, _ in ranked] == ["nvidia"]
    assert rejected == {"amd": [WRONG_MAKER], "unsaid": [NO_MAKER]}

    host = await fleet.rent_one(open_lease(fleet), [])
    assert host is not None and (host.offer.offer_id, host.offer.accelerator) == ("nvidia", "cuda")
    assert [i.spec.image for i in fleet.provider.instances.values()] == [host.image], "one machine, and no other"
    # Asked of the provider too, so one that filters by maker returns no row the pool refuses.
    assert fleet.provider.queries[-1].accelerators == ("cuda",)
    assert "cuda cards only" in fleet.last_query_filters


@pytest.mark.parametrize("engine", ENGINES)
async def test_a_market_of_other_makers_cards_rents_nothing_and_says_why(make_fleet, engine):
    fleet = make_fleet(config(engine), mixed()[:2])
    lease = open_lease(fleet)
    assert await fleet.rent_one(lease, []) is None
    assert fleet.provider.instances == {}, "nothing bills"
    assert fleet.last_refusal == f"2 offers seen, none passed the policy; most often (2 of 2): {min(WRONG_MAKER, NO_MAKER)}"
    (said,) = [e for e in fleet.events.recent(50) if e["kind"] == "no_offer"]
    assert said["numbers"]["rejected"] == {"amd": [WRONG_MAKER], "unsaid": [NO_MAKER]}
    assert "cuda cards only" in said["numbers"]["asked_of_provider"]


@pytest.mark.parametrize("path", PATHS)
def test_no_way_of_choosing_an_image_goes_round_the_cards_maker(make_fleet, path):
    """The search refuses another maker's card already; where the image is chosen it is refused
    again, in the same words, before any of the ways of choosing one is taken."""
    engine, rented = PATHS[path]
    fleet = make_fleet(config(engine, **rented), [])
    tags = list(fleet.builds_of([MODEL]).values())
    for builds in ({}, {MODEL: tags[0]}):  # the pool's own choice of build, and a profile's or a workload's
        assert fleet.image_for(card("amd", "rocm"), tags, builds) == (None, WRONG_MAKER)
        assert fleet.image_for(card("unsaid", None), tags, builds) == (None, NO_MAKER)
        image, why = fleet.image_for(card("nvidia"), tags, builds)
        assert image, why
    if engine == "container":
        assert fleet.image_for(card("nvidia"), tags, {MODEL: CONTAINER_IMAGE}) == (
            CONTAINER_IMAGE, "the container build's own image (D183)")


def test_the_refusal_is_in_the_same_fixed_words_wherever_it_is_made():
    assert accelerator_refusal(card("amd", "rocm"), ["cuda"]) == WRONG_MAKER
    assert accelerator_refusal(card("unsaid", None), ["cuda"]) == NO_MAKER
    assert accelerator_refusal(card("nvidia"), ["cuda"]) is None
    assert accelerator_refusal(card("nvidia"), []) == (
        "accelerator: none is allowed — the search's accelerators share none with the engine's platforms")
    assert accelerator_refusal(card("unsaid", None), ["rocm", "cuda"]) == (
        "accelerator: this machine does not say who made its cards, and one of rocm, cuda is required")
    policy = OfferPolicy(accelerators=["cuda"])
    assert reject_reasons(card("amd", "rocm"), policy) == [WRONG_MAKER]
    assert reject_reasons(card("unsaid", None), policy) == [NO_MAKER]
    assert reject_reasons(card("nvidia"), policy) == []


# --- every path that leads to a rental ---


async def test_an_offer_the_operator_names_is_held_to_the_engines_maker_too(make_fleet):
    fleet = make_fleet(config("vllm"), mixed())
    lease = open_lease(fleet)
    assert await fleet.rent_one(lease, [], offer_id="amd") is None
    assert fleet.last_refusal == f"that offer no longer passes: {WRONG_MAKER}"
    assert await fleet.rent_one(lease, [], offer_id="unsaid") is None
    assert fleet.last_refusal == f"that offer no longer passes: {NO_MAKER}"
    assert fleet.provider.instances == {}
    named = await fleet.rent_one(lease, [], offer_id="nvidia")
    assert named is not None and named.offer.offer_id == "nvidia"


async def test_a_second_machine_is_held_to_it_as_the_first_was(make_fleet):
    fleet = make_fleet(config("ollama"), [*mixed(), card("nvidia-2", min_bid_hourly=0.40)])
    lease = open_lease(fleet, workers=3)
    first = await fleet.rent_one(lease, [])
    second = await fleet.rent_one(lease, [])
    assert [h.offer.offer_id for h in (first, second)] == ["nvidia", "nvidia-2"]
    fleet.provider.offers = mixed()[:2]
    assert await fleet.rent_one(lease, []) is None, "the cheaper cards of other makers are still not taken"
    assert len(fleet.provider.instances) == 2


async def test_machines_bought_by_profile_are_each_of_their_own_engines_maker(make_fleet):
    big, painter = "big:26b", "painter"
    cfg = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [big, painter], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "containers": {"enabled": True},
        "catalog": {big: {"variants": [{"tag": big, "engine": "ollama", "size_gb": 17.0},
                                       {"tag": "org/Big-26B", "engine": "vllm", "size_gb": 17.0}]},
                    painter: {"variants": [{**BUILDS["container"], "tag": CONTAINER_IMAGE}]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9", "workers": 2,
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
                   "engine_setup": {"ollama": {"image": "ollama/ollama:0.40.15"}},
                   "model_profiles": {"chat-vllm": {big: "org/Big-26B"}, "chat": {big: big}, "images": [painter]},
                   "rent_profiles": ["chat-vllm", "chat", "images"]},
    })
    offers = [card("amd-1", "rocm", min_bid_hourly=0.01), card("amd-2", "rocm", min_bid_hourly=0.02),
              card("unsaid", None, min_bid_hourly=0.03),
              *(card(f"nvidia-{i}", min_bid_hourly=0.20 + i / 100) for i in range(3))]
    fleet = make_fleet(cfg, offers)
    for profile in ("chat-vllm", "chat", "images"):
        builds = dict(cfg.rented.model_profiles[profile])
        assert fleet.policy_for(tuple(builds), builds).accelerators == ["cuda"], profile
    lease = open_lease(fleet, workers=6)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    assert {h.engine for h in hosts} == {"vllm", "ollama", "container"}
    assert {h.offer.accelerator for h in hosts} == {"cuda"}
    assert sorted(h.offer.offer_id for h in hosts) == ["nvidia-0", "nvidia-1", "nvidia-2"]
    assert await fleet.rent_one(lease, []) is None, "three cheaper cards left, none of them NVIDIA's"


async def test_a_workloads_machines_are_of_its_engines_maker(make_fleet):
    fleet = make_fleet(config("ollama"), [*mixed(), card("nvidia-2", min_bid_hourly=0.40)])
    lease = fleet.leases.open(workers=2, max_hours=4, max_spend=20.0, allow_rent=True, workload="research")
    now = time.time()
    workload = Workload(
        name="research", model=MODEL, builds={MODEL: "chat:7b"}, latency_s=30.0, parallel=2, kind="interruptible",
        lease_id=lease.lease_id, state="preparing", workers_per_host=1, hosts_at_start=2, plan={},
        created_at=now, updated_at=now, ends_at=now + 4 * 3600,
    )
    WorkloadStore(fleet.leases.db).create(workload)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, workloads=[workload], loads={})
    hosts = fleet.hosts_of("research")
    assert sorted(h.offer.offer_id for h in hosts) == ["nvidia", "nvidia-2"]
    assert all(h.builds == {MODEL: "chat:7b"} and h.offer.accelerator == "cuda" for h in hosts)
    # A third is wanted and only other makers' cards are left: none is taken.
    workload = dataclasses.replace(workload, hosts_at_start=3)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, workloads=[workload], loads={})
    assert len(fleet.hosts_of("research")) == 2 and len(fleet.provider.instances) == 2


async def test_a_workloads_plan_prices_no_machine_of_another_maker(make_supervisor):
    supervisor = make_supervisor(config("ollama"), mixed())
    request = WorkloadRequest.of("research", [ModelTarget(MODEL, 30, 1)], 1, max_spend=5.0)
    plan = await supervisor.workloads.plan(request)
    assert plan["refused"] is None and plan["offers_seen"] == 3 and plan["offers_passed"] == 1, plan
    assert supervisor.fleet.provider_for("fake").queries[-1].accelerators == ("cuda",)

    supervisor = make_supervisor(config("ollama"), mixed()[:2])
    plan = await supervisor.workloads.plan(request)
    assert plan["refused"].startswith(f"no machine on the market passes the search for {MODEL} (2 seen")
    assert plan["rejected_by_reason"] == {"accelerator": 2}


async def test_a_held_machine_is_found_by_a_search_that_names_no_maker(make_fleet):
    """A resume and a re-bid are for the machine a host is already on — bought under a search that
    named its maker — and search for it broadly, as it need not pass today's search (D123)."""
    fleet = make_fleet(config("ollama"), mixed())
    assert fleet.query_for(None, True, False).accelerators is None
    assert fleet.query_for(fleet.next_host_policy(), True, False).accelerators == ("cuda",)
    assert not any("cards only" in said for said in describe_query(fleet.query_for(None, True, False)))


# --- an engine that says nothing, and one built for the other maker's cards ---


def test_an_engine_that_says_no_platform_is_taken_to_run_on_nvidias_cards(monkeypatch, make_fleet):
    """A plug-in written before engines said: rented on any card until now, and on NVIDIA's alone
    from here — what every rented machine was taken to have (D147)."""
    monkeypatch.delattr(OllamaEngine, "accelerators")
    assert not hasattr(get_engine("ollama"), "accelerators")
    assert engine_accelerators(get_engine("ollama")) == ("cuda",)
    fleet = make_fleet(config("ollama"), mixed())
    policy = fleet.next_host_policy()
    assert policy.accelerators == ["cuda"]
    assert reject_reasons(card("amd", "rocm"), policy) == [WRONG_MAKER]


def test_what_an_engine_says_is_held_to_the_platforms_an_offer_can_say():
    assert engine_accelerators(None) == ("cuda",)
    assert engine_accelerators(types.SimpleNamespace(accelerators=())) == ("cuda",)
    assert engine_accelerators(types.SimpleNamespace(accelerators=("rocm", "cuda", "rocm", "metal"))) == ("rocm", "cuda")
    both = types.SimpleNamespace(accelerators=("cuda", "rocm"))
    assert rented_accelerators_of(both, []) == ("cuda", "rocm")
    assert rented_accelerators_of(both, ["fp8", "rocm"]) == ("rocm",), "the operator's word narrows"
    assert rented_accelerators_of(types.SimpleNamespace(accelerators=("cuda",)), ["rocm"]) == (), "and never widens"
    assert rented_capabilities_of(["fp8", "cuda", "rocm", "apple-silicon"], "rocm") == {"fp8", "rocm"}
    assert rented_capabilities_of(["fp8", "cuda"], None) == {"fp8"}


async def test_an_engine_built_for_amds_cards_is_rented_on_them_alone_and_its_host_is_one(monkeypatch, make_supervisor):
    """The same rule from the other side, with a stand-in for an engine whose image is AMD's: only
    AMD's card is rented, and a build that requires NVIDIA's is not resolved on it."""
    monkeypatch.setattr(OllamaEngine, "accelerators", ("rocm",))
    catalog = {MODEL: {"variants": [{"tag": "chat:cuda-only", "requires": ["cuda"], "size_gb": 5.0},
                                    {"tag": "chat:any", "size_gb": 5.0}]}}
    supervisor = make_supervisor(config("ollama", catalog=catalog), mixed())
    fleet = supervisor.fleet
    policy = fleet.next_host_policy()
    assert policy.accelerators == ["rocm"]
    assert reject_reasons(card("nvidia"), policy) == ["accelerator: cuda, not rocm"]
    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.offer.offer_id, host.offer.accelerator) == ("amd", "rocm")
    assert fleet.capabilities_of(host) == {"rocm"}
    assert fleet.tags_for(host) == {"chat:any"}, "the build that requires NVIDIA's card is not this machine's"
    host.dial_url = "http://127.0.0.1:1"
    supervisor._publish_rented()
    (row,) = [r for r in supervisor.table.all() if r.host_id == host.host_id]
    assert tuple(row.capabilities) == ("rocm",)
    assert [tuple(v)[:2] for v in row.variants[MODEL]] == [("chat:any", "rocm-ollama")]


async def test_an_engine_of_two_platforms_is_searched_for_on_its_first_unless_the_file_names_the_other(
        make_fleet):
    """Ollama runs on either maker's cards. A machine's builds, disk and card are chosen before its
    offer, for one platform — so the search is for one: the first in the engine's order that the
    operator's lists leave (`offer_policy.accelerators`, `rented.capabilities`, D309),
    and builds and search move together. Both named: NVIDIA's, the engine's first."""
    catalog = {MODEL: {"variants": [{"tag": "chat:rocm", "requires": ["rocm"], "size_gb": 5.0},
                                    {"tag": "chat:cuda", "requires": ["cuda"], "size_gb": 5.0}]}}
    for lists in ({}, {"policy": {"accelerators": ["cuda", "rocm"]}}, {"policy": {"accelerators": ["rocm", "cuda"]}},
                  {"capabilities": ["rocm", "cuda"]}):
        fleet = make_fleet(config("ollama", catalog=catalog, **lists), mixed())
        assert fleet.builds_of([MODEL]) == {MODEL: "chat:cuda"} and fleet.next_host_policy().accelerators == ["cuda"]
        host = await fleet.rent_one(open_lease(fleet), [])
        assert (host.offer.offer_id, fleet.tags_for(host)) == ("nvidia", {"chat:cuda"}), lists

    # A list that leaves the engine's other platform alone moves the search there, and the builds
    # with it: the file loads (it was refused before this decision), and rents AMD's card.
    for lists in ({"policy": {"accelerators": ["rocm"]}}, {"capabilities": ["rocm"]},
                  {"search_profile": "amd", "search_profiles": {"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0,
                                                                         "accelerators": ["rocm"]}}}):
        named = make_fleet(config("ollama", catalog=catalog, **lists), mixed())
        assert named.builds_of([MODEL]) == {MODEL: "chat:rocm"} and named.next_host_policy().accelerators == ["rocm"]
        assert named.image_for(card("nvidia"), ["chat:rocm"]) == (None, "accelerator: cuda, not rocm")
        host = await named.rent_one(open_lease(named), [])
        assert (host.offer.offer_id, host.platform, named.tags_for(host)) == ("amd", "rocm", {"chat:rocm"}), lists

    # The two lists together may leave none: refused when the file loads, naming both.
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['cuda'\], and rented.capabilities "
                                         r"holds machines for the ollama engine to \['rocm'\]: no machine bought for "
                                         "its builds could pass"):
        config("ollama", catalog=catalog, capabilities=["rocm"], policy={"accelerators": ["cuda"]})
    # One sent with a preview request (D122) never went through the file's check: it narrows the
    # search in force to nothing, and never moves it to the other platform behind the builds' back.
    fleet = make_fleet(config("ollama", catalog=catalog), mixed())
    typed = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, accelerators=["rocm"])
    assert fleet.next_host_policy(typed).accelerators == [], "so the other is never searched for with these builds"
    assert fleet.no_platform_refusal([MODEL], base=typed) == (
        "no machine is searched for: machines rented for ollama run on cuda, rocm, one is searched for on cuda, "
        "`offer_policy.accelerators` allows rocm, a build of chat requires cuda — no accelerator platform is left "
        "to search for, and nothing is rented until they agree")
    held = make_fleet(config("ollama", catalog=catalog, capabilities=["rocm"]), [])
    assert held.no_platform_refusal([MODEL], base=OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0,
                                                              accelerators=["cuda"])) == (
        "no machine is searched for: machines rented for ollama run on cuda, rocm, `rented.capabilities` holds them "
        "to rocm, one is searched for on rocm, `offer_policy.accelerators` allows cuda, a build of chat requires rocm "
        "— no accelerator platform is left to search for, and nothing is rented until they agree")

    # Where the image is chosen the refusal is the search's, word for word: by the one platform
    # searched for, never "one of" the two the engine runs on — and never letting the other through.
    for offer in (card("amd", "rocm"), card("unsaid", None)):
        (said_by_the_search,) = reject_reasons(offer, fleet.next_host_policy())
        assert fleet.image_for(offer, ["chat:cuda"]) == (None, said_by_the_search)
    assert fleet.image_for(card("amd", "rocm"), ["chat:cuda"]) == (None, WRONG_MAKER)
    assert fleet.image_for(card("unsaid", None), ["chat:cuda"]) == (None, NO_MAKER)
    assert fleet.image_for(card("nvidia"), ["chat:cuda"])[0]


# --- before there is an offer: the platform searched for ---


async def test_a_workloads_build_and_the_routers_list_are_resolved_as_on_the_machine_searched_for(
        monkeypatch, tmp_path, make_supervisor):
    """A workload without a profile rents the catalog's first build a rented machine can run (D98),
    and the router counts that same build as one a rented host could hold (D211). Both are
    resolved as on a machine of the platform searched for: a build that requires NVIDIA's card is
    the one, though `rented.capabilities` never typed `cuda` — and is not, for an engine whose
    machines are AMD's."""
    extra = {"workloads_only": True, "variants": [{"tag": "extra:fast", "requires": ["cuda"], "size_gb": 5.0},
                                                   {"tag": "extra:any", "size_gb": 5.0}]}
    catalog = {MODEL: {"variants": [BUILDS["ollama"]]}, "extra": extra}

    def pool():
        return config("ollama", catalog=catalog, models=None, model_profiles={"chat": [MODEL]}, rent_profiles=["chat"])

    def routers_list(cfg):
        database = Database(tmp_path / f"router-{len(list(tmp_path.iterdir()))}.sqlite3")
        try:
            return RouterState(cfg, database)._rented_pairs
        finally:
            database.close()

    cfg = pool()
    assert cfg.rented.capabilities == [] and cfg.rented_capabilities() == {"cuda"}
    assert workload_build(cfg, "extra").tag == "extra:fast"
    pairs = routers_list(cfg)
    assert ("extra", "extra:fast") in pairs and ("extra", "extra:any") not in pairs
    supervisor = make_supervisor(cfg, mixed())
    plan = await supervisor.workloads.plan(WorkloadRequest.of("research", [ModelTarget("extra", 30, 1)], 1, max_spend=5.0))
    assert plan["refused"] is None and plan["builds"] == {"extra": "extra:fast"}, plan

    # The same rule from the other side: on AMD's cards the build for NVIDIA's is passed by.
    monkeypatch.setattr(OllamaEngine, "accelerators", ("rocm",))
    amd = pool()
    assert amd.rented_capabilities() == {"rocm"}
    assert workload_build(amd, "extra").tag == "extra:any"
    pairs = routers_list(amd)
    assert ("extra", "extra:any") in pairs and ("extra", "extra:fast") not in pairs


# --- the host's platform is its offer's ---


async def test_a_rented_hosts_platform_is_its_offers_and_never_the_configurations(make_supervisor):
    """`rented.capabilities` names what the cards support beyond their platform; the platform is the
    offer's. Typed there or not, a build that requires NVIDIA's card resolves on an NVIDIA machine —
    and one that requires AMD's never does, though the list names both."""
    catalog = {MODEL: {"variants": [{"tag": "chat:rocm", "requires": ["rocm"], "size_gb": 5.0},
                                    {"tag": "chat:fp8", "requires": ["cuda", "fp8"], "size_gb": 5.0},
                                    {"tag": "chat:q4", "size_gb": 5.0}]}}
    for typed in (["fp8"], ["fp8", "cuda"], ["rocm", "fp8", "cuda"]):
        supervisor = make_supervisor(config("ollama", catalog=catalog, capabilities=typed), mixed())
        fleet = supervisor.fleet
        assert fleet.builds_of([MODEL]) == {MODEL: "chat:fp8"}, "chosen before the offer, for the platform searched"
        host = await fleet.rent_one(open_lease(fleet), [])
        assert host.offer.offer_id == "nvidia"
        assert fleet.capabilities_of(host) == {"cuda", "fp8"}
        assert fleet.tags_for(host) == {"chat:fp8"}
        ref = fleet.published_ref(host)
        assert (ref["platform"], ref["offer_beside"]["accelerator"]) == ("cuda", "cuda"), "kept with the host's record"
        host.dial_url = "http://127.0.0.1:1"
        supervisor._publish_rented()
        (row,) = [r for r in supervisor.table.all() if r.host_id == host.host_id]
        assert tuple(row.capabilities) == ("cuda", "fp8")
        assert [tuple(v)[:2] for v in row.variants[MODEL]] == [("chat:fp8", "cuda-ollama"), ("chat:q4", "cuda-ollama")]

        app = create_control_app(supervisor, supervisor.config)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pool") as client:
            status = (await client.get("/pool/status", headers={"Authorization": f"Bearer {ADMIN_KEY}"})).json()
        (shown,) = status["rented"]
        assert shown["capabilities"] == ["cuda", "fp8"]


async def test_a_host_adopted_after_a_restart_keeps_its_offers_platform(make_fleet):
    first = make_fleet(config("ollama"), mixed())
    host = await first.rent_one(open_lease(first), [])
    row = HostRow(host_id=host.host_id, kind="rented-interruptible", transport_type="http", priority=20,
                  dial_url="http://x", state="ready", workers=host.workers, capabilities=(), variants={},
                  resident=frozenset(), lease_id=host.lease_id, provider_ref=first.published_ref(host),
                  hourly_rate=host.bid_hourly)
    successor = Fleet(first.config, first.rented, first.provider, first.leases, first.events, first.spend)
    await successor.adopt([row])
    adopted = successor.hosts[host.host_id]
    assert host.platform == "cuda" and first.published_ref(host)["platform"] == "cuda", "fixed at the rent, and kept"
    assert adopted.platform == "cuda" and adopted.offer.accelerator == "cuda"
    assert successor.capabilities_of(adopted) == {"cuda"}


@pytest.mark.parametrize("typed, held", [([], "chat:q4"), (["cuda"], "chat:fp8")])
async def test_a_host_rented_before_this_keeps_the_builds_it_was_rented_with(make_fleet, typed, held):
    """A host alive across the upgrade was sized and filled by `rented.capabilities` as typed. Its
    record names no platform — whatever its offer says, which a release that recorded the maker
    without resolving by it wrote too — so it stays resolved as it was: handing it the build that
    requires NVIDIA's card now would have a paid-for machine pull a build its disk was not bought
    for. The next machine rented is resolved by its offer."""
    catalog = {MODEL: {"variants": [{"tag": "chat:fp8", "requires": ["cuda"], "size_gb": 5.0},
                                    {"tag": "chat:q4", "size_gb": 5.0}]}}
    first = make_fleet(config("ollama", catalog=catalog, capabilities=typed), mixed())
    host = await first.rent_one(open_lease(first), [])
    for said_by_its_offer in ("cuda", None):
        ref = {k: v for k, v in first.published_ref(host).items() if k != "platform"}
        ref["offer_beside"] = {**ref["offer_beside"], "accelerator": said_by_its_offer}
        row = HostRow(host_id=host.host_id, kind="rented-interruptible", transport_type="http", priority=20,
                      dial_url="http://x", state="ready", workers=host.workers, capabilities=(), variants={},
                      resident=frozenset(), lease_id=host.lease_id, provider_ref=ref, hourly_rate=host.bid_hourly)
        successor = Fleet(first.config, first.rented, first.provider, first.leases, first.events, first.spend)
        await successor.adopt([row])
        before = successor.hosts[host.host_id]
        assert before.platform == ""
        assert successor.capabilities_of(before) == set(typed), "as typed, as it was resolved when it was rented"
        assert successor.tags_for(before) == {held}
        assert "platform" in successor.published_ref(before) and not successor.published_ref(before)["platform"]
    assert first.tags_for(host) == {"chat:fp8"}, "a machine rented now is NVIDIA's by its offer, typed or not"


def test_workers_by_a_capacity_profile_follow_the_offers_platform(make_fleet):
    cfg = config("ollama")
    cfg = PoolConfig.model_validate({**cfg.model_dump(), "capacity_profiles": [
        {"match": {"capability": "cuda"}, "max_workers": 5, "note": "NVIDIA's cards"}]})
    fleet = make_fleet(cfg, [])
    assert fleet._workers_for_card(card("nvidia"))[0] == 5, "its offer says cuda, though the file types no platform"
    assert fleet._workers_for_card(card("amd", "rocm"))[0] == 1, "the rented default: this card is not NVIDIA's"


# --- what the file may say ---


def test_rented_capabilities_cannot_name_a_platform_no_offer_says():
    with pytest.raises(ValueError, match=r"rented.capabilities names \['apple-silicon'\], which no rented machine is"):
        config("ollama", capabilities=["apple-silicon"])


def test_rented_capabilities_holding_machines_to_a_platform_the_engine_never_runs_on_is_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"rented.capabilities holds rented machines to \['rocm'\], and machines "
                                         r"rented for container run on cuda: no machine could be rented for it"):
        config("container", capabilities=["rocm"])
    assert config("onnx", capabilities=["rocm"]).rented_accelerators() == ("rocm",), "its agent carries a ROCm set"
    with monkeypatch.context() as patched:
        patched.setattr(sizing, "agent_carries", lambda engine, platform: platform != "linux-x86_64-rocm")
        with pytest.raises(ValueError, match=r"rented.capabilities holds rented machines to \['rocm'\], and machines "
                                             r"rented for onnx run on cuda \(the agent this release puts on rented "
                                             r"machines has no locked onnx set for rocm cards yet\): no machine could "
                                             "be rented for it"):
            config("onnx", capabilities=["rocm"])
    assert config("ollama", capabilities=["rocm"]).rented_accelerators() == ("rocm",), "Ollama runs on it"
    assert config("vllm", capabilities=["rocm"]).rented_accelerators() == ("rocm",), "and vLLM (D332)"
    # Judged once renting is set up (D172): an account added first rents nothing.
    not_set_up = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [MODEL]}, "auth": {"app_keys": ["gpma_t"]}, "hosts": [],
        "rented": {"provider": "fake", "engine": "ollama", "capabilities": ["rocm"]},
    })
    assert not not_set_up.rented.set_up


def test_an_engine_naming_no_platform_an_offer_says_is_refused_in_its_own_words(monkeypatch):
    """A plug-in whose `accelerators` names only platforms no offer can say: no machine could be
    rented for it, and that is what is said — with a list of the operator's or without, never
    as a list that should name a platform there is none of."""
    monkeypatch.setattr(OllamaEngine, "accelerators", ("metal",))
    assert engine_accelerators(get_engine("ollama")) == ()
    refusal = "machines rented for ollama could be of no platform an offer says: its engine names none of cuda, rocm"
    for policy in (None, {"accelerators": ["rocm"]}, {"accelerators": ["cuda"]}):
        with pytest.raises(ValueError, match=refusal):
            config("ollama", policy=policy)

    # Before renting is set up (D172) a list is still refused, as D301 refuses one no machine
    # could pass; with none, the engine is judged once renting is set up.
    def not_set_up(**offer_policy):
        return PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": [MODEL]}, "auth": {"app_keys": ["gpma_t"]}, "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": offer_policy},
        })

    with pytest.raises(ValueError, match=refusal):
        not_set_up(accelerators=["rocm"])
    assert not not_set_up().rented.set_up


@pytest.mark.parametrize("lease_engine", ["vllm", "ollama"])
def test_rented_capabilities_are_judged_for_every_engine_a_machine_may_be_rented_for(monkeypatch, lease_engine):
    """Not only the engines rented for the shared pool: `rented.engine`'s beside its rented
    profiles, and a profile only a workload rents as, rent under the same `rented.capabilities` —
    as they are searched under the same `offer_policy`. Ollama stands in for an engine built for
    AMD's cards, the one profile rented; vLLM, made to run on NVIDIA's alone here, is
    `rented.engine` or the profile left for workloads."""
    monkeypatch.setattr(OllamaEngine, "accelerators", ("rocm",))
    monkeypatch.setattr(VllmEngine, "accelerators", ("cuda",))
    images = {"vllm": "vastai/vllm:v0.29.0-cuda-12.9", "ollama": "ollama/ollama:0.40.15"}
    other = "ollama" if lease_engine == "vllm" else "vllm"

    def build(**rented):
        return PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": [MODEL, "big"], "models_per_host": "declared"},
            "auth": {"app_keys": ["gpma_t"]},
            "catalog": {MODEL: {"variants": [{"tag": "chat:7b", "engine": "ollama", "size_gb": 5.0}]},
                        "big": {"variants": [{"tag": "org/Big-26B", "engine": "vllm", "size_gb": 17.0}]}},
            # `big` is held by an owned machine, so no shared machine is rented as its profile.
            "hosts": [{"id": "box", "kind": "local", "engine": "vllm", "models": ["big"],
                       "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            "rented": {"provider": "fake", "engine": lease_engine, "image": images[lease_engine], "workers": 2,
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00},
                       "engine_setup": {other: {"image": images[other]}},
                       "model_profiles": {MODEL: [MODEL], "big": ["big"]}, "rent_profiles": [MODEL], **rented},
        })

    cfg = build()
    assert cfg.rented_engines() == ["ollama"], "the one engine rented for the shared pool"
    assert (cfg.rented_accelerators("ollama"), cfg.rented_accelerators("vllm")) == (("rocm",), ("cuda",))
    with pytest.raises(ValueError, match=r"rented.capabilities holds rented machines to \['rocm'\], and machines "
                                         "rented for vllm run on cuda: no machine could be rented for it"):
        build(capabilities=["rocm"])
    with pytest.raises(ValueError, match=r"rented.capabilities holds rented machines to \['cuda'\], and machines "
                                         "rented for ollama run on rocm: no machine could be rented for it"):
        build(capabilities=["cuda"])


def test_a_platform_typed_in_rented_capabilities_narrows_the_search_and_makes_no_machine_one():
    assert config("ollama").rented_accelerators() == ("cuda", "rocm"), "NVIDIA's first: what a search is for"
    assert config("ollama").rented_capabilities() == {"cuda"}
    both = config("ollama", capabilities=["rocm", "cuda", "fp8"])
    assert both.rented_accelerators() == ("cuda", "rocm"), "the engine's order, whatever the list's"
    assert both.rented_capabilities() == {"cuda", "fp8"}, "never rocm: the machine searched for is NVIDIA's"
    assert config("vllm", capabilities=["rocm", "cuda", "fp8"]).rented_accelerators() == ("cuda", "rocm")
    assert config("onnx", capabilities=["rocm", "cuda", "fp8"]).rented_accelerators() == ("cuda", "rocm")
    assert config("container", capabilities=["rocm", "cuda", "fp8"]).rented_accelerators() == ("cuda",)


@pytest.mark.parametrize("engine", ["ollama", "container"])
def test_a_build_that_requires_amds_cards_has_no_rented_machine_yet(engine):
    """A build that says it needs AMD's card, where no search is for AMD's cards — Ollama's machines
    are searched for on NVIDIA's unless the list leaves `rocm` alone (D309), and the
    operator's own container's image is taken for NVIDIA's — is refused when the file loads, never
    rented for and found out."""
    build = {**BUILDS[engine], "requires": ["rocm"]}
    with pytest.raises(ValueError, match="the catalog has no build of"):
        config(engine, build=build)
    with pytest.raises(ValueError, match="the catalog has no build of"):
        config(engine, build=build, capabilities=["cuda", "rocm"])


def test_a_profile_naming_a_build_for_another_platform_is_refused():
    catalog = {MODEL: {"variants": [{"tag": "chat:rocm", "requires": ["rocm"], "size_gb": 5.0},
                                    {"tag": "chat:q4", "size_gb": 5.0}]}}
    profiles = {"models": None, "model_profiles": {"amd": {MODEL: "chat:rocm"}, "any": {MODEL: "chat:q4"}}}
    with pytest.raises(ValueError, match=r"which rented hosts cannot serve: they run 'ollama' with capabilities "
                                         r"\['cuda'\], and that build is for any engine requiring \['rocm'\]"):
        config("ollama", catalog=catalog, rent_profiles=["amd"], **profiles)
    # Where rented machines may be either maker's, the profile is searched for only on the platform
    # its build requires (D328): it loads, and its machines are AMD's.
    loaded = config("ollama", catalog=catalog, rent_profiles=["amd"], capabilities=["cuda", "rocm"], **profiles)
    assert loaded.profile_platforms("amd") == ("rocm",)
    assert loaded.profile_platforms("any") == ("cuda", "rocm")
    assert config("ollama", catalog=catalog, rent_profiles=["any"], **{
        **profiles, "model_profiles": {"any": {MODEL: "chat:q4"}}}).rented.rent_profiles == ["any"]


# --- no platform left to search for ---


NO_PLATFORM = ("no machine is searched for: machines rented for vllm run on cuda, `offer_policy.accelerators` "
               "allows rocm — no accelerator platform is left to search for, and nothing is rented until they agree")
#: The same for an engine of two platforms, where a preview's list leaves out the one searched for.
NO_PLATFORM_FOR_OLLAMA = (
    "no machine is searched for: machines rented for ollama run on cuda, rocm, one is searched for on cuda, "
    "`offer_policy.accelerators` allows rocm — no accelerator platform is left to search for, and nothing is rented "
    "until they agree")


def test_a_list_that_leaves_an_engine_no_platform_is_refused_when_the_file_loads(monkeypatch):
    """D301's check, for every engine now: each says a platform, and one that says none is `cuda`.
    Ollama and vLLM run on AMD's cards too (D309, D332), and the engines the agent installs from
    locked sets where it carries a ROCm set (D335, D336): `[rocm]` loads for them alone."""
    for engine in ENGINES:
        assert config(engine, policy={"accelerators": ["rocm", "cuda"]})
        if engine in ("ollama", "vllm", "pytorch", "onnx"):
            assert config(engine, policy={"accelerators": ["rocm"]}).rented_accelerators() == ("rocm",)
            continue
        with pytest.raises(ValueError, match=rf"rented.offer_policy.accelerators is \['rocm'\], and the {engine} "
                                             r"engine runs only on \['cuda'\]: no machine bought for its "
                                             "builds could pass"):
            config(engine, policy={"accelerators": ["rocm"]})
    with pytest.raises(ValueError, match=r"rented.search_profiles.amd.accelerators is \['rocm'\]"):
        config("container", search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0,
                                                     "accelerators": ["rocm"]}})
    # An agent carrying no ROCm set (every release before this one): the engines it installs say so.
    with monkeypatch.context() as patched:
        patched.setattr(sizing, "agent_carries", lambda engine, platform: platform != "linux-x86_64-rocm")
        for engine in ("pytorch", "onnx"):
            with pytest.raises(ValueError, match=rf"rented.offer_policy.accelerators is \['rocm'\], and the "
                                                 rf"{engine} engine runs only on \['cuda'\] \(the agent .* has no "
                                                 rf"locked {engine} set for rocm cards yet\): no machine bought"):
                config(engine, policy={"accelerators": ["rocm"]})
    monkeypatch.delattr(OllamaEngine, "accelerators")
    with pytest.raises(ValueError, match=r"and the ollama engine runs only on \['cuda'\]"):
        config("ollama", policy={"accelerators": ["rocm"]})


def past_the_files_check(cfg):
    """A list that reached the pool without the file's check: nothing a file can say — it is refused
    when it loads — so set behind it, to show the refusal before the market holds by itself."""
    cfg.rented.offer_policy.accelerators = ["rocm"]
    return cfg


@pytest.fixture
def vllm_on_nvidias_alone(monkeypatch):
    """vLLM made to run on NVIDIA's cards alone, as it did before D332: the engine these
    tests stand an engine of one platform by."""
    monkeypatch.setattr(VllmEngine, "accelerators", ("cuda",))


async def test_a_search_no_platform_is_left_for_rents_nothing_and_asks_no_market(make_fleet, vllm_on_nvidias_alone):
    fleet = make_fleet(past_the_files_check(config("vllm")), mixed())
    assert fleet.next_host_policy().accelerators == [], "the operator's list narrows the engine's, never widens it"
    assert fleet.no_platform_refusal([MODEL]) == NO_PLATFORM
    lease = open_lease(fleet)
    reasons: list[str] = []
    assert await fleet.rent_one(lease, reasons) is None
    assert reasons == [NO_PLATFORM] and fleet.last_refusal == NO_PLATFORM
    assert await fleet.rent_one(lease, []) is None
    said = fleet.events.recent(kind="rent_refused")
    assert [e["summary"] for e in said] == [NO_PLATFORM], "written down once, not on every pass"
    assert said[0]["numbers"]["no_platform"] == [MODEL]
    step = await acquire_step(fleet)
    assert step["would_rent"] is False and step["no_platform"] == NO_PLATFORM, "the plan says so too"
    preview = await fleet.market_preview(hours=1)
    assert preview["no_platform"] == NO_PLATFORM and preview["searched"] is False and preview["seen"] == 0
    assert all(line["why_not"] == "not asked: no offer could pass" for line in preview["by_connection"].values())
    assert fleet.provider.queries == [] and fleet.provider.instances == {}, "no market asked, nothing rented"


async def test_a_workloads_plan_says_it_too_and_asks_no_market(make_supervisor, vllm_on_nvidias_alone):
    supervisor = make_supervisor(past_the_files_check(config("vllm")), mixed())
    plan = await supervisor.workloads.plan(WorkloadRequest.of("research", [ModelTarget(MODEL, 30, 1)], 1, max_spend=5.0))
    assert plan["refused"] == NO_PLATFORM and plan["offers_passed"] == 0
    assert supervisor.fleet.provider_for("fake").queries == []


async def test_a_list_sent_with_a_preview_that_leaves_no_platform_asks_no_market(make_fleet):
    """A preview request's unsaved values (D122, `POST /pool/market/preview`) never go through the
    file's check: a list sent there that leaves the next machine no platform is answered with the
    reason, and no market. The renting screen's own form carries no such list."""
    fleet = make_fleet(config("ollama"), mixed())
    preview = await fleet.market_preview(hours=1, offer_policy={"accelerators": ["rocm"]})
    assert preview["no_platform"] == NO_PLATFORM_FOR_OLLAMA and preview["searched"] is False and preview["seen"] == 0
    assert preview["next_host"]["typed"]["accelerators"] == ["rocm"]
    assert preview["next_host"]["searched"]["accelerators"] == []
    assert fleet.provider.queries == []
    with pytest.raises(ValueError, match="at least 1 item"):
        await fleet.market_preview(hours=1, offer_policy={"accelerators": []})
    both = await fleet.market_preview(hours=1, offer_policy={"accelerators": ["rocm", "cuda"]})
    assert both["no_platform"] is None and [o["offer_id"] for o in both["best"]] == ["nvidia"]


def two_engines(rent):
    """Two profiles of two engines: `chat`, Ollama's, and `big`, vLLM's."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [MODEL, "big"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {MODEL: {"variants": [{"tag": "chat:7b", "engine": "ollama", "size_gb": 5.0}]},
                    "big": {"variants": [{"tag": "org/Big-26B", "engine": "vllm", "size_gb": 17.0}]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9", "workers": 2,
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00},
                   "engine_setup": {"ollama": {"image": "ollama/ollama:0.40.15"}},
                   "model_profiles": {MODEL: [MODEL], "big": ["big"]}, "rent_profiles": list(rent)},
    })


@pytest.mark.parametrize("rent", [(MODEL, "big"), ("big", MODEL)])
async def test_a_profile_no_platform_is_left_for_is_passed_over_and_the_others_still_rent(make_fleet, rent):
    """As a profile that cannot be sized is (D301): listed first or second, one no machine is
    searched for never stops another's rental — never having a host, it would have the fewest for
    ever. Requests waiting for it alone choose it, and it is refused and said, once."""
    cfg = two_engines(rent)
    fleet = make_fleet(cfg, [card("nvidia"), card("nvidia-2", min_bid_hourly=0.40), card("amd", "rocm")])
    # Nothing a file can say — a profile naming a build for another platform is refused when it
    # loads — so set behind it, to show the rule holds by itself.
    chat_only_on_amd = cfg.catalog[MODEL].variants[0].model_copy(update={"requires": ["rocm"]})
    cfg.catalog[MODEL].variants[0] = chat_only_on_amd
    refusal = fleet.no_platform_refusal((MODEL,), {MODEL: "chat:7b"})
    assert refusal == ("no machine is searched for: machines rented for ollama run on cuda, rocm, one is searched "
                       "for on cuda, a build of chat requires rocm — no accelerator platform is left to search for, "
                       "and nothing is rented until they agree")
    assert fleet.profile_for_new_host() == "big"
    lease = open_lease(fleet, workers=4)
    for _ in range(2):
        host = await fleet.rent_one(lease, [])
        assert host is not None and host.profile == "big", fleet.last_refusal
    assert fleet.profile_for_new_host() == "big", "more as its load grows: never the profile it cannot buy"
    assert fleet.events.recent(kind="rent_refused") == []

    fleet._waiting_by_model = {MODEL: 2}
    assert fleet.profile_for_new_host() == MODEL
    asked = len(fleet.provider.queries)
    for _ in range(2):
        assert await fleet.rent_one(lease, []) is None
    assert fleet.last_refusal == refusal and len(fleet.provider.queries) == asked, "no market asked for it"
    said = fleet.events.recent(kind="rent_refused")
    assert [e["summary"] for e in said] == [refusal], "written down once"
    assert said[0]["numbers"] == {"no_platform": [MODEL], "workload": None, "profile": MODEL}
    assert [h.profile for h in fleet.hosts.values()] == ["big"] * 2


def test_a_build_chosen_for_a_machine_that_requires_another_platform_leaves_none(make_fleet):
    """However a build comes to be chosen for a machine, one that requires a platform other than
    the one searched for leaves no platform — refused before the market, never rented for."""
    catalog = {MODEL: {"variants": [{"tag": "chat:rocm", "requires": ["rocm"], "size_gb": 5.0},
                                    {"tag": "chat:q4", "size_gb": 5.0}]}}
    fleet = make_fleet(config("ollama", catalog=catalog), [])
    assert fleet.accelerators_for([MODEL]) == ["cuda"]
    assert fleet.accelerators_for([MODEL], {MODEL: "chat:rocm"}) == []
    assert fleet.no_platform_refusal([MODEL], {MODEL: "chat:rocm"}) == (
        "no machine is searched for: machines rented for ollama run on cuda, rocm, one is searched for on cuda, a "
        "build of chat requires rocm — no accelerator platform is left to search for, and nothing is rented until "
        "they agree")


# --- what the plan and the search say ---


def test_the_search_says_the_cards_platform_it_asks_for():
    assert describe_query(OfferQuery()) == []
    assert describe_query(OfferQuery(accelerators=("cuda",))) == ["cuda cards only"]
    assert describe_query(OfferQuery(accelerators=("cuda", "rocm"))) == ["cuda, rocm cards only"]
    assert describe_query(OfferQuery(accelerators=())) == [
        "cards of no platform: none the engine and its builds run on is allowed"]


async def test_the_plan_says_the_platform_searched_for_and_each_refusal(make_fleet):
    fleet = make_fleet(config("ollama"), mixed())
    open_lease(fleet)
    step = await acquire_step(fleet)
    assert step["would_rent"] is True and step["accelerators"] == ["cuda"]
    assert step["offers_seen"] == 3 and step["offers_rejected"] == {"amd": [WRONG_MAKER], "unsaid": [NO_MAKER]}
    assert step["would_bid"]["machine"] == "m-nvidia"


async def test_the_renting_screens_preview_says_it(make_fleet):
    fleet = make_fleet(config("ollama"), mixed())
    preview = await fleet.market_preview(hours=1)
    assert (preview["seen"], preview["passed"], preview["rejected"]) == (3, 1, 2)
    assert preview["rejected_by_reason"] == {"accelerator": 2}
    assert "cuda cards only" in preview["filtered_by_provider"]
    assert preview["no_platform"] is None
    assert preview["next_host"]["searched"]["accelerators"] == ["cuda"]
    assert preview["next_host"]["typed"]["accelerators"] is None, "the operator typed no list of their own"
    assert [o["offer_id"] for o in preview["best"]] == ["nvidia"]


async def test_a_provider_that_filters_by_maker_changes_what_is_seen_never_what_is_rented(make_fleet):
    """A provider may apply a condition the pool applies again (D123): one that leaves other makers'
    cards out at the source returns fewer rows — on some, rows counted against a quota — and the same machine is
    rented either way."""
    fleet = make_fleet(config("ollama"), mixed())
    fleet.provider.filters_by_maker = True
    preview = await fleet.market_preview(hours=1)
    assert (preview["seen"], preview["passed"], preview["rejected"]) == (1, 1, 0)
    host = await fleet.rent_one(open_lease(fleet), [])
    assert host.offer.offer_id == "nvidia"
