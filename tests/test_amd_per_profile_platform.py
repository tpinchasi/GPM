"""Each kind of rented machine is searched for on its own platform, AMD's where no NVIDIA machine
passes, and an operator's own container image says what it is built for (D328).

- A profile has its own list (`rented.profile_accelerators`): one profile's machines may be AMD's
  while another's, in the same pool, are NVIDIA's.
- Where a list names more than one platform an engine runs on, the next is searched in the same
  pass only where the one before found no offer that passes — never otherwise, so a provider's
  search quota is spent on a second search only for a machine the first could not find. A
  provider that rents none of a platform is not asked for it.
- A container build says the platforms its own image is built for (`accelerators`); unset, `cuda`.

The fake provider and fake engines only; nothing here spends money or needs a card.
"""

import dataclasses
import time

import pytest
from gpm_server.config import PoolConfig, Variant, builds_accelerators, rented_platforms
from gpm_server.db import Database
from gpm_server.engines import get_engine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.renting import Fleet, platform_not_sold_why, platforms_said
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest
from gpm_server.workload_store import Workload, WorkloadStore
from test_rented_maker_match import (
    ADMIN_KEY,
    BUILDS,
    CONTAINER_IMAGE,
    MODEL,
    card,
    config,
    mixed,
    open_lease,
)

BIG, SMALL, PAINTER = "big", "small", "painter"
OLLAMA_BUILD = {"tag": "big:26b", "engine": "ollama", "size_gb": 17.0}
VLLM_BUILD = {"tag": "org/Small-1B", "engine": "vllm", "size_gb": 3.0}
BOTH = {"accelerators": ["cuda", "rocm"]}


def profiles(profile_accelerators=None, *, policy=None, painter=None, **rented):
    """A pool of three profiles: Ollama's (`chat`), vLLM's (`chat-vllm`) and, where a container
    build is given, the operator's own image (`images`)."""
    model_profiles = {"chat": {BIG: OLLAMA_BUILD["tag"]}, "chat-vllm": {SMALL: VLLM_BUILD["tag"]}}
    catalog = {BIG: {"variants": [OLLAMA_BUILD]}, SMALL: {"variants": [VLLM_BUILD]}}
    if painter is not None:
        model_profiles["images"] = [PAINTER]
        catalog[PAINTER] = {"variants": [painter]}
    extra = {"profile_accelerators": profile_accelerators} if profile_accelerators is not None else {}
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": list(catalog), "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"], "admin_keys": [ADMIN_KEY]},
        "containers": {"enabled": True},
        "catalog": catalog,
        "hosts": [],
        "limits": {"max_rented_hosts": 6},
        "rented": {"provider": "fake", "engine": "ollama", "workers": len(model_profiles),
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "model_profiles": model_profiles, "rent_profiles": list(model_profiles),
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **(policy or {})},
                   **extra, **rented},
    })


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


def amd_only():
    """AMD's card, and one of no maker said: no NVIDIA machine is on the market."""
    return [card("amd", "rocm", min_bid_hourly=0.05), card("unsaid", None, min_bid_hourly=0.06)]


# --- a platform per profile ---


async def test_one_profile_rents_amds_cards_beside_another_on_nvidias(make_fleet):
    cfg = profiles({"chat": ["rocm"]})
    assert cfg.profile_platforms("chat") == ("rocm",) and cfg.profile_platforms("chat-vllm") == ("cuda",)
    assert cfg.rented_image_suffixes("ollama") == ("-rocm",), "AMD's image line is followed for the profile"
    fleet = make_fleet(cfg, mixed())
    lease = open_lease(fleet, workers=2)
    hosts = [await fleet.rent_one(lease, []) for _ in range(2)]
    by_engine = {h.engine: h for h in hosts}
    assert (by_engine["ollama"].offer.offer_id, by_engine["ollama"].platform) == ("amd", "rocm")
    assert by_engine["ollama"].image.endswith("-rocm"), "the engine's own image for AMD's cards"
    assert (by_engine["vllm"].offer.offer_id, by_engine["vllm"].platform) == ("nvidia", "cuda")
    assert sorted(q.accelerators for q in fleet.provider.queries) == [("cuda",), ("rocm",)], "one search each"


async def test_without_a_profiles_list_every_profile_is_searched_as_before(make_fleet):
    cfg = profiles()
    assert cfg.profile_platforms("chat") == ("cuda",) and cfg.rented_image_suffixes("ollama") == ()
    fleet = make_fleet(cfg, mixed())
    lease = open_lease(fleet, workers=2)
    first = await fleet.rent_one(lease, [])
    assert first.platform == "cuda"
    assert await fleet.rent_one(lease, []) is None, "the cheaper AMD card is not taken for either"


async def test_the_market_view_searches_for_the_next_machine_by_its_profiles_list(make_fleet):
    fleet = make_fleet(profiles({"chat": ["rocm"]}), mixed())
    preview = await fleet.market_preview(hours=1)
    assert preview["next_host"]["profile"] == "chat", "the first profile rented for"
    assert preview["next_host"]["searched"]["accelerators"] == ["rocm"] and preview["platform"] == "rocm"
    assert preview["platforms_said"] is None, "one platform a candidate: said as before"


def test_a_profiles_list_is_checked_when_the_file_loads():
    with pytest.raises(ValueError, match="profile_accelerators names 'chat-x', which is not among the model_profiles"):
        profiles({"chat-x": ["rocm"]})
    # vLLM runs on AMD's cards too (D332): a build of NVIDIA's alone is the operator's own image.
    nvidias = {**BUILDS["container"], "tag": CONTAINER_IMAGE, "accelerators": ["cuda"]}
    assert profiles({"chat-vllm": ["rocm"]}).profile_platforms("chat-vllm") == ("rocm",)
    with pytest.raises(ValueError, match=rf"rented.profile_accelerators.images is \['rocm'\], and the container build "
                                         rf"{CONTAINER_IMAGE} is built only for \['cuda'\]: no machine bought for the "
                                         r"profile could pass"):
        profiles({"images": ["rocm"]}, painter=nvidias)
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['cuda'\], and "
                                         r"rented.profile_accelerators.chat is \['rocm'\]: together they leave"):
        profiles({"chat": ["rocm"]}, policy={"accelerators": ["cuda"]})
    with pytest.raises(ValueError, match="names no platform"):
        profiles({"chat": []})
    # A pool-wide list of AMD's cards puts Ollama's and vLLM's profiles there together (D332);
    # beside a profile built for NVIDIA's alone it is refused, naming that profile, and pointing at
    # the profile's own list.
    both = profiles(policy={"accelerators": ["rocm"]})
    assert (both.profile_platforms("chat"), both.profile_platforms("chat-vllm")) == (("rocm",), ("rocm",))
    with pytest.raises(ValueError, match=r"\(rented.model_profiles.images holds it\).*rented.profile_accelerators"):
        profiles(policy={"accelerators": ["rocm"]}, painter=nvidias)


def test_a_pinned_image_is_refused_for_a_profile_searched_on_amds_cards():
    with pytest.raises(ValueError, match=r"machines of rented.model_profiles.chat \(the ollama engine\) are searched "
                                         r"for on rocm \(rented.profile_accelerators.chat\), and rented pins"):
        profiles({"chat": ["rocm"]}, image="ollama/ollama:0.40.15")
    assert profiles({"chat": ["cuda"]}, image="ollama/ollama:0.40.15").profile_platforms("chat") == ("cuda",)


# --- AMD's where no NVIDIA machine passes ---


async def test_amds_cards_are_searched_in_the_same_pass_where_no_nvidia_machine_passes(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), amd_only())
    reasons: list[str] = []
    host = await fleet.rent_one(open_lease(fleet), reasons)
    assert (host.offer.offer_id, host.platform) == ("amd", "rocm") and host.image.endswith("-rocm")
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",), ("rocm",)]
    (rented,) = fleet.events.recent(kind="rented")
    said = ("searched for cuda machines (2 seen, none passed), then for rocm machines, as no cuda offer passed "
            "(2 seen, 1 passed)")
    assert [line["platform"] for line in rented["numbers"]["platforms"]] == ["cuda", "rocm"]
    assert said in rented["numbers"]["reasons"]


async def test_a_second_platform_is_never_searched_where_the_first_passes(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), mixed())
    host = await fleet.rent_one(open_lease(fleet), [])
    assert host.platform == "cuda" and [q.accelerators for q in fleet.provider.queries] == [("cuda",)]
    (rented,) = fleet.events.recent(kind="rented")
    assert "platforms" not in rented["numbers"], "one platform searched: said as before"


async def test_an_offer_the_operator_names_is_looked_for_on_its_own_platform(make_fleet):
    """NVIDIA's cards passing does not hide AMD's card an operator named (D55): its platform is
    searched for too, and that machine is rented — or nothing, never a substitute."""
    fleet = make_fleet(config("ollama", policy=BOTH), mixed())
    host = await fleet.rent_one(open_lease(fleet), [], offer_id="amd")
    assert (host.offer.offer_id, host.platform) == ("amd", "rocm")
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",), ("rocm",)]
    named = make_fleet(config("ollama", policy=BOTH), mixed())
    host = await named.rent_one(open_lease(named), [], offer_id="nvidia")
    assert host.platform == "cuda" and len(named.provider.queries) == 1, "found on the first: no second search"
    held = make_fleet(config("ollama"), mixed())
    assert await held.rent_one(open_lease(held), [], offer_id="amd") is None, "no list names AMD's: never searched"
    # Why the second platform was searched is said as it was: the offer named was not among the
    # first's, though NVIDIA's offers passed there.
    (rented,) = fleet.events.recent(kind="rented")
    assert ("searched for cuda machines (3 seen, 1 passed), then for rocm machines, as offer amd was not among "
            "the cuda offers (3 seen, 1 passed)") in rented["numbers"]["reasons"]


async def test_a_named_offer_on_a_connection_the_lease_is_too_long_for_is_said_so_after_one_search(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), mixed())
    fleet.provider.capabilities = dataclasses.replace(fleet.provider.capabilities, self_terminate=False)
    assert await fleet.rent_one(open_lease(fleet), [], offer_id="nvidia") is None
    assert "cannot arm a dead-man timer" in fleet.last_refusal
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",)], "found where it was: no second search"


async def test_a_pinned_image_beside_both_platforms_says_why_amds_is_left_out_without_naming_it_on_each_rental(
        make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH, image="ollama/ollama:0.40.15"), mixed())
    host = await fleet.rent_one(open_lease(fleet), [])
    assert host.platform == "cuda"
    (rented,) = fleet.events.recent(kind="rented")
    assert "platforms" not in rented["numbers"], "rented on the first platform: said as before"


async def test_a_file_naming_no_platform_never_searches_a_second(make_fleet):
    fleet = make_fleet(config("ollama"), amd_only())
    assert await fleet.rent_one(open_lease(fleet), []) is None
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",)]


async def test_where_neither_passes_the_pause_names_both_searches(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), [card("unsaid", None)])
    lease = open_lease(fleet)
    assert await fleet.rent_one(lease, []) is None
    said = ("searched for cuda machines (1 seen, none passed), then for rocm machines, as no cuda offer passed "
            "(1 seen, none passed)")
    assert said in fleet.last_refusal
    (no_offer,) = fleet.events.recent(kind="no_offer")
    assert said in no_offer["summary"] and len(no_offer["numbers"]["platforms"]) == 2
    # Each platform's refusals are kept, never the last's alone; the offer is counted once.
    assert no_offer["summary"].startswith("1 offers seen, none passed the policy")
    by_platform = no_offer["numbers"]["rejected_by_platform"]
    assert set(by_platform) == {"cuda", "rocm"}
    assert by_platform["cuda"]["unsaid"] == [
        "accelerator: this machine does not say who made its cards, and cuda is required"]
    assert set(no_offer["numbers"]["rejected"]["unsaid"]) == {
        "accelerator: this machine does not say who made its cards, and cuda is required",
        "accelerator: this machine does not say who made its cards, and rocm is required"}
    # The same answer again is not news: written once.
    assert await fleet.rent_one(lease, []) is None
    assert len(fleet.events.recent(kind="no_offer")) == 1


async def test_passes_within_the_reuse_window_ask_each_platform_once(make_fleet):
    """D206's reuse holds for each platform apart: three passes that search both within 30 s ask
    the provider twice — once for NVIDIA's machines, once for AMD's."""
    fleet = make_fleet(config("ollama", policy=BOTH), [card("unsaid", None)])
    lease = open_lease(fleet)
    for _ in range(3):
        assert await fleet.rent_one(lease, []) is None
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",), ("rocm",)]


async def test_a_workloads_rental_takes_no_second_platform(make_fleet):
    """Its plan priced NVIDIA's machines: with no NVIDIA machine passing, nothing is rented for it,
    though AMD's passes and the pool's list names both."""
    fleet = make_fleet(config("ollama", policy=BOTH), amd_only())
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=20.0, allow_rent=True, workload="research")
    now = time.time()
    workload = Workload(
        name="research", model=MODEL, builds={MODEL: "chat:7b"}, latency_s=30.0, parallel=1, kind="interruptible",
        lease_id=lease.lease_id, state="preparing", workers_per_host=1, hosts_at_start=1, plan={},
        created_at=now, updated_at=now, ends_at=now + 4 * 3600,
    )
    WorkloadStore(fleet.leases.db).create(workload)
    await fleet.pass_once(ready_workers_higher_tiers=0, idle_seconds={}, workloads=[workload], loads={})
    assert fleet.hosts_of("research") == [] and fleet.provider.instances == {}
    assert {q.accelerators for q in fleet.provider.queries} == {("cuda",)}


def test_a_profiles_list_that_leaves_its_builds_no_platform_is_refused_when_the_file_loads():
    catalog = {MODEL: {"variants": [{"tag": "chat:cuda", "requires": ["cuda"], "size_gb": 5.0}]}}
    with pytest.raises(ValueError, match=r"rented.profile_accelerators.chat is \['rocm'\], which leave "
                                         r"rented.model_profiles.chat's machines \['rocm'\]; its build 'chat:cuda' "
                                         r"of 'chat' requires \['cuda'\]: no machine bought for the profile could "
                                         "hold it"):
        config("ollama", catalog=catalog, models=None, model_profiles={"chat": {MODEL: "chat:cuda"}},
               rent_profiles=["chat"], profile_accelerators={"chat": ["rocm"]})
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], which leave"):
        config("ollama", catalog=catalog, models=None, model_profiles={"chat": {MODEL: "chat:cuda"}},
               rent_profiles=["chat"], policy={"accelerators": ["rocm"]})
    assert config("ollama", catalog=catalog, models=None, model_profiles={"chat": {MODEL: "chat:cuda"}},
                  rent_profiles=["chat"], policy=BOTH).profile_platforms("chat") == ("cuda",)


async def test_a_provider_that_rents_no_amd_machine_is_not_asked_for_one(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), amd_only())
    fleet.provider.capabilities = dataclasses.replace(fleet.provider.capabilities, accelerators=("cuda",))
    assert await fleet.rent_one(open_lease(fleet), []) is None
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",)], "the second search asks no one"
    assert fleet.last_refusal == (
        "2 offers seen, none passed the policy; most often (2 of 2): accelerator: rocm, not cuda; searched for cuda machines (2 seen, none passed); not for rocm "
        "machines: fake rents no rocm machines — its plug-in rents cuda machines alone")
    # Where the first platform is one it rents none of, it is not asked at all, as D317 says.
    first = make_fleet(config("ollama", policy={"accelerators": ["rocm"]}), amd_only())
    first.provider.capabilities = dataclasses.replace(first.provider.capabilities, accelerators=("cuda",))
    assert await first.rent_one(open_lease(first), []) is None and first.provider.queries == []
    assert "fake was not asked: it rents no rocm machines" in first.last_refusal
    assert platform_not_sold_why(("cuda",), ["rocm"]) == "rents no rocm machines — its plug-in rents cuda machines alone"
    assert platform_not_sold_why(None, ["rocm"]) is None and platform_not_sold_why(("cuda",), None) is None


async def test_a_market_that_could_not_be_asked_is_not_asked_again_for_the_next_platform(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), amd_only())
    fleet.provider.unavailable = True
    assert await fleet.rent_one(open_lease(fleet), []) is None
    assert "not for rocm machines: the market could not be asked for cuda machines" in fleet.last_refusal


def test_a_pinned_image_leaves_amds_cards_out_of_the_search_and_says_why():
    cfg = config("ollama", policy=BOTH, image="ollama/ollama:0.40.15")
    assert cfg.rented_accelerators() == ("cuda", "rocm"), "the file loads: the pinned image is NVIDIA's"


async def test_a_pinned_image_leaves_amds_cards_out_of_the_rental(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH, image="ollama/ollama:0.40.15"), amd_only())
    assert await fleet.rent_one(open_lease(fleet), []) is None
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",)]
    assert "not for rocm machines: the image pinned for ollama says no platform" in fleet.last_refusal


async def test_a_workloads_machine_is_searched_for_on_the_platform_its_plan_priced(make_supervisor):
    supervisor = make_supervisor(config("ollama", policy=BOTH), amd_only())
    request = WorkloadRequest.of("research", [ModelTarget(MODEL, 30, 1)], 1, max_spend=5.0)
    plan = await supervisor.workloads.plan(request)
    assert plan["refused"] is not None
    assert {q.accelerators for q in supervisor.fleet.provider_for("fake").queries} == {("cuda",)}


async def test_the_market_view_and_the_plan_say_each_platform_searched(make_fleet):
    fleet = make_fleet(config("ollama", policy=BOTH), amd_only())
    preview = await fleet.market_preview(hours=1)
    assert preview["platform"] == "rocm" and preview["passed"] == 1
    assert [(p["platform"], p["searched"], p["passed"]) for p in preview["platforms"]] == [
        ("cuda", True, 0), ("rocm", True, 1)]
    assert preview["platforms_said"].startswith("searched for cuda machines (2 seen, none passed), then for rocm")
    quiet = await fleet.market_preview(hours=1, search=False)
    assert [p["why"] for p in quiet["platforms"]] == [
        "no search yet", "searched only where the one before finds no offer that passes"]
    open_lease(fleet)
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert step["accelerators"] == ["rocm"] and [p["platform"] for p in step["platforms"]] == ["cuda", "rocm"]


def test_the_words_for_the_platforms_searched():
    assert platforms_said([{"platform": "cuda", "searched": True, "seen": 3, "passed": 1}]) is None
    assert platforms_said([{"platform": "cuda", "searched": True, "seen": 3, "passed": 1},
                           {"platform": "rocm", "searched": False, "after_a_pass": True, "why": "1 cuda offer(s) passed"}
                           ]) is None, "the second was not needed: said as before"
    assert platforms_said([{"platform": "cuda", "searched": True, "seen": 3, "passed": 0},
                           {"platform": "rocm", "searched": False, "why": "a reason"}]) == (
        "searched for cuda machines (3 seen, none passed); not for rocm machines: a reason")


def test_the_platforms_a_machine_is_searched_for_on():
    """The first alone where no list names one; every one left, in the engine's order, where any does."""
    assert rented_platforms(("cuda", "rocm"), []) == ("cuda",)
    assert rented_platforms(("cuda", "rocm"), [], ["rocm", "cuda"]) == ("cuda", "rocm")
    assert rented_platforms(("cuda", "rocm"), [], ["cuda", "rocm"], ["rocm"]) == ("rocm",)
    assert rented_platforms(("cuda", "rocm"), ["rocm"]) == ("rocm",)
    assert rented_platforms(("cuda", "rocm"), [], None, ["cuda"]) == ("cuda",)


# --- a container build says its platform ---


def rocm_container(**more):
    return {**BUILDS["container"], "accelerators": ["rocm"], **more}


async def test_a_container_build_for_amds_cards_is_rented_on_them_from_its_own_image(make_fleet):
    cfg = config("container", build=rocm_container())
    assert cfg.rented_accelerators() == ("rocm",)
    fleet = make_fleet(cfg, mixed())
    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.offer.offer_id, host.platform, host.image) == ("amd", "rocm", CONTAINER_IMAGE)
    assert fleet.provider.queries[-1].accelerators == ("rocm",)


async def test_a_container_build_that_says_nothing_is_for_nvidias_cards(make_fleet):
    assert config("container").rented_accelerators() == ("cuda",)
    fleet = make_fleet(config("container"), mixed())
    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.offer.offer_id, host.platform) == ("nvidia", "cuda")


def test_a_container_build_for_both_is_searched_as_an_engine_of_both_is(make_fleet):
    """In the order offers name platforms, never the list's: NVIDIA's first, and AMD's only where a
    list names a platform and no NVIDIA machine passes."""
    either = Variant.model_validate(rocm_container(accelerators=["rocm", "cuda"]))
    assert builds_accelerators(get_engine("container"), either) == ("cuda", "rocm")
    assert make_fleet(config("container", build=either.model_dump(exclude_none=True)), []).platforms_for(
        [MODEL]) == ["cuda"]
    assert make_fleet(config("container", build=either.model_dump(exclude_none=True), policy=BOTH), []).platforms_for(
        [MODEL]) == ["cuda", "rocm"]


def test_what_a_container_build_says_of_its_platform_is_checked_when_the_file_loads():
    with pytest.raises(ValueError, match="`accelerators` says what a container build's own image is built for"):
        config("ollama", build={**BUILDS["ollama"], "accelerators": ["rocm"]})
    with pytest.raises(ValueError, match=r"it requires \['cuda'\], and its `accelerators` says its image is built for "
                                         r"\['rocm'\]: no machine could hold it"):
        config("container", build=rocm_container(requires=["cuda"]))
    with pytest.raises(ValueError, match="names a platform twice"):
        config("container", build=rocm_container(accelerators=["rocm", "rocm"]))
    with pytest.raises(ValueError, match=rf"rented.offer_policy.accelerators is \['cuda'\], and the container build "
                                         rf"{CONTAINER_IMAGE} is built only for \['rocm'\]"):
        config("container", build=rocm_container(), policy={"accelerators": ["cuda"]})


async def test_an_operators_image_for_amds_cards_is_rented_beside_ollama_on_nvidias(make_fleet):
    painter = {**rocm_container(), "tag": CONTAINER_IMAGE}
    cfg = profiles(painter=painter)
    assert cfg.profile_platforms("images") == ("rocm",) and cfg.profile_platforms("chat") == ("cuda",)
    fleet = make_fleet(cfg, [*mixed(), card("nvidia-2", min_bid_hourly=0.40)])
    lease = open_lease(fleet, workers=3)
    hosts = {h.engine: h for h in [await fleet.rent_one(lease, []) for _ in range(3)]}
    assert hosts["container"].image == CONTAINER_IMAGE
    assert (hosts["container"].offer.offer_id, hosts["container"].platform) == ("amd", "rocm")
    assert hosts["ollama"].platform == hosts["vllm"].platform == "cuda"


async def test_a_container_host_on_amds_cards_is_published_as_one(make_supervisor):
    supervisor = make_supervisor(config("container", build=rocm_container()), mixed())
    fleet = supervisor.fleet
    host = await fleet.rent_one(open_lease(fleet), [])
    host.dial_url = "http://127.0.0.1:1"
    supervisor._publish_rented()
    (row,) = [r for r in supervisor.table.all() if r.host_id == host.host_id]
    assert tuple(row.capabilities) == ("rocm",)
    assert [tuple(v)[:2] for v in row.variants[MODEL]] == [(CONTAINER_IMAGE, "rocm-container")]
