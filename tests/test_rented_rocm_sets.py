"""A rented machine with an AMD card for the engines the agent installs from locked sets
(D335, D336): rented on AMD's cards only where the agent the pool puts there carries a
ROCm set for the engine; searched for with one whole card and none of CUDA's floors; started from
the same plain Python image; sized by the figures measured on an AMD card and by the ROCm set's own
install, never an NVIDIA card's; and a host's figures kept apart by its cards' maker.

The fake provider and the real fleet; nothing here spends money or needs a card."""

from __future__ import annotations

import math

import pytest
from gpm_server import sizing
from gpm_server.config import engine_accelerators
from gpm_server.db import Database
from gpm_server.directory import RENTED_PLATFORM, machine_platform, rented_platform
from gpm_server.engines import get_engine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.sizing import CARD_RESERVE_GB, agent_carries, agent_floor_gb, agent_install_gb
from gpm_server.strategies import reject_reasons
from gpm_server.supervisor import renting
from gpm_server.supervisor.renting import Fleet
from test_rented_pytorch_host import CUDA, DRAWER, IMAGE, card, config, measure

ROCM = "linux-x86_64-rocm"
ON_AMD = {"min_disk_gb": 20, "max_all_in_hourly": 1.00, "accelerators": ["rocm"]}


def amd(offer_id, **said):
    """A machine with one AMD card: no NVIDIA driver, no compute capability."""
    return card(offer_id, accelerator="rocm", driver_version=None, compute_capability=None, **said)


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
def carries_rocm(monkeypatch):
    """The agent carrying a ROCm set for every engine it installs from sets, as this release does
    for `pytorch` and `onnx`."""
    monkeypatch.setattr(sizing, "agent_carries", lambda engine, platform: True)


# --- which machines, by the sets the agent carries ---


@pytest.mark.parametrize("engine", ["pytorch", "onnx"])
def test_amds_cards_are_rented_for_an_engine_the_agent_installs_only_once_it_carries_a_rocm_set(engine, monkeypatch):
    assert get_engine(engine).accelerators == ("cuda", "rocm")
    assert agent_carries(engine, CUDA) is True and agent_carries(engine, ROCM) is True, "this release carries both"
    assert engine_accelerators(get_engine(engine)) == ("cuda", "rocm"), "NVIDIA's first, in the engine's order"
    carried = sizing.agent_carries
    monkeypatch.setattr(sizing, "agent_carries", lambda engine, platform: platform != ROCM and carried(engine, platform))
    assert engine_accelerators(get_engine(engine)) == ("cuda",), \
        "a release carrying no ROCm set: on an AMD card its agent would install nothing — or the processor's set, " \
        "at the card's price"


def test_an_engine_not_installed_from_sets_is_not_held_to_them():
    assert agent_carries("ollama", ROCM) is None
    assert engine_accelerators(get_engine("ollama")) == ("cuda", "rocm"), "Ollama's own ROCm image (D309)"


def test_an_operator_asking_for_amds_cards_before_the_agent_carries_their_set_is_told_why(no_rocm_sets):
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], and the pytorch engine runs "
                                         r"only on \['cuda'\] \(the agent this release puts on rented machines has no "
                                         r"locked pytorch set for rocm cards yet\): no machine bought for its builds "
                                         "could pass"):
        config(offer_policy=ON_AMD)
    with pytest.raises(ValueError, match=r"rented.capabilities holds rented machines to \['rocm'\], and machines rented "
                                         r"for pytorch run on cuda \(the agent this release puts on rented machines has "
                                         r"no locked pytorch set for rocm cards yet\): no machine could be rented"):
        config(capabilities=["rocm"])


# --- the search, the image and the size of an AMD machine ---


def test_an_amd_machine_is_searched_for_with_one_whole_card_and_none_of_cudas_floors(make_fleet, carries_rocm):
    fleet = make_fleet(config(offer_policy=ON_AMD), [])
    policy = fleet.next_host_policy()
    assert policy.accelerators == ["rocm"]
    assert (policy.max_gpus, policy.whole_cards) == (1, True), "the server runs on one card, sized by its memory"
    assert (policy.min_cuda_version, policy.min_compute_capability) == (None, None), \
        "an NVIDIA card's floors: the agent's set refuses an AMD card it has no libraries for, in words"
    assert reject_reasons(amd("amd"), policy) == []
    assert reject_reasons(amd("two", gpus=2), policy) != [], "one card"
    assert reject_reasons(card("nvidia"), policy) == ["accelerator: cuda, not rocm"]

    # Both makers allowed: NVIDIA's searched first, with its floors, as before.
    both = make_fleet(config(), []).next_host_policy()
    assert both.accelerators == ["cuda"] and both.min_cuda_version == "13.0"


def test_an_amd_machine_is_sized_by_figures_measured_on_an_amd_card_and_the_rocm_sets_install(
        make_fleet, carries_rocm, monkeypatch):
    weighs = {CUDA: 12.9, ROCM: 15.4}
    monkeypatch.setattr(renting, "agent_install_gb", lambda engine, platform: weighs[platform])
    fleet = make_fleet(config(offer_policy=ON_AMD), [])
    assert fleet._sized_platform("pytorch") == ROCM
    beside = math.ceil(15.4 + agent_floor_gb())
    assert fleet.next_host_policy().min_disk_gb == math.ceil(10 * 1.1 + 10) + beside, "the ROCm set's install"

    measure(fleet.leases.db, 12 * 10**9, CUDA)
    assert fleet.next_host_policy().min_gpu_memory_gb == 16, "an NVIDIA card's figure never sizes an AMD card"
    measure(fleet.leases.db, 20 * 10**9, ROCM)
    assert fleet.next_host_policy().min_gpu_memory_gb == math.ceil(20 + CARD_RESERVE_GB)

    nvidia = make_fleet(config(), [])
    measure(nvidia.leases.db, 12 * 10**9, CUDA)
    measure(nvidia.leases.db, 20 * 10**9, ROCM)
    assert nvidia._sized_platform("pytorch") == CUDA == RENTED_PLATFORM
    assert nvidia.next_host_policy().min_gpu_memory_gb == math.ceil(12 + CARD_RESERVE_GB), "and the other way"


async def test_an_amd_machine_starts_from_the_same_plain_python_image(make_fleet, carries_rocm):
    fleet = make_fleet(config(offer_policy=ON_AMD), [amd("amd", gpu_memory_gb=192.0)])
    assert fleet.image_for(amd("amd"), ["drawing"])[0] == IMAGE, "the ROCm runtime comes as wheels"
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    assert host is not None and (host.offer.offer_id, host.platform, host.image) == ("amd", "rocm", IMAGE)
    assert fleet.provider.queries[-1].accelerators == ("rocm",), "the market asked for AMD's cards alone"



# --- the platforms of each kind of machine (D328) ---

BOTH = {"min_disk_gb": 20, "max_all_in_hourly": 1.00, "accelerators": ["cuda", "rocm"]}
NO_SET = "the agent this release puts on rented machines has no locked pytorch set for rocm cards yet"


def drawn(**rented):
    """The pytorch pool's one model, rented for under a profile of its own."""
    return config(models=None, model_profiles={"draw": ["drawing"]}, rent_profiles=["draw"], **rented)


async def test_a_list_naming_both_makers_searches_amds_cards_after_nvidias_only_once_a_rocm_set_is_carried(
        make_fleet, no_rocm_sets, monkeypatch):
    # No ROCm set in the release: the file loads, AMD's cards are said not searched, and why.
    fleet = make_fleet(config(offer_policy=BOTH), [amd("amd", gpu_memory_gb=192.0)])
    assert fleet.platforms_searched(["drawing"]) == (["cuda"], {"rocm": NO_SET})
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    assert await fleet.rent_one(lease, []) is None, "an AMD machine its agent could install nothing on"
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",)], "AMD's cards never asked for"
    preview = await fleet.market_preview(hours=1)
    assert {"platform": "rocm", "searched": False, "why": NO_SET} in preview["platforms"]

    # Carried: AMD's searched in the same pass where no NVIDIA machine passes, each by its own floors.
    monkeypatch.setattr(sizing, "agent_carries", lambda engine, platform: True)
    fleet = make_fleet(config(offer_policy=BOTH), [amd("amd", gpu_memory_gb=192.0)])
    assert fleet.platforms_searched(["drawing"]) == (["cuda", "rocm"], {})
    on_nvidia, on_amd = (fleet.policy_for(["drawing"], platform=p) for p in ("cuda", "rocm"))
    assert (on_nvidia.accelerators, on_nvidia.min_cuda_version) == (["cuda"], "13.0")
    assert (on_amd.accelerators, on_amd.min_cuda_version, on_amd.min_compute_capability) == (["rocm"], None, None)
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    assert host is not None and (host.offer.offer_id, host.platform, host.image) == ("amd", "rocm", IMAGE)
    assert [q.accelerators for q in fleet.provider.queries] == [("cuda",), ("rocm",)], "one pass, NVIDIA's first"


def test_each_platform_searched_in_a_pass_is_sized_as_its_own(make_fleet, carries_rocm, monkeypatch):
    weighs = {CUDA: 12.9, ROCM: 15.4}
    monkeypatch.setattr(renting, "agent_install_gb", lambda engine, platform: weighs[platform])
    fleet = make_fleet(config(offer_policy=BOTH), [])
    measure(fleet.leases.db, 12 * 10**9, CUDA)
    measure(fleet.leases.db, 20 * 10**9, ROCM)
    on_nvidia, on_amd = (fleet.policy_for(["drawing"], platform=p) for p in ("cuda", "rocm"))
    assert on_nvidia.min_gpu_memory_gb == math.ceil(12 + CARD_RESERVE_GB)
    assert on_amd.min_gpu_memory_gb == math.ceil(20 + CARD_RESERVE_GB), "the AMD card's own figure, not the first's"
    assert on_amd.min_disk_gb - on_nvidia.min_disk_gb == math.ceil(15.4 + agent_floor_gb()) - math.ceil(
        12.9 + agent_floor_gb()), "the ROCm set's install"
    assert fleet._sized_platform("pytorch", "rocm") == ROCM and fleet._sized_platform("pytorch") == CUDA


async def test_a_profiles_own_list_is_held_to_the_sets_the_agent_carries(make_fleet, no_rocm_sets, monkeypatch):
    with pytest.raises(ValueError, match=r"rented.profile_accelerators.draw is \['rocm'\], and the pytorch engine "
                                         r"runs only on \['cuda'\] \(" + NO_SET + r"\): no machine bought for the "
                                         "profile could pass"):
        drawn(profile_accelerators={"draw": ["rocm"]})
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], and the pytorch engine "
                                         r"runs only on \['cuda'\] \(rented.model_profiles.draw's builds are for it; "
                                         + NO_SET + r"\): no machine bought for the profile could pass"):
        drawn(offer_policy=ON_AMD, engine="ollama")
    cfg = drawn(profile_accelerators={"draw": ["cuda", "rocm"]})
    assert cfg.profile_platforms("draw") == ("cuda",), "AMD's never searched for the profile"
    fleet = make_fleet(cfg, [])
    assert fleet.platforms_searched(["drawing"], profile="draw") == (["cuda"], {"rocm": NO_SET})

    monkeypatch.setattr(sizing, "agent_carries", lambda engine, platform: True)
    cfg = drawn(profile_accelerators={"draw": ["rocm"]})
    assert cfg.profile_platforms("draw") == ("rocm",)
    assert make_fleet(cfg, []).platforms_searched(["drawing"], profile="draw") == (["rocm"], {})



async def test_a_preview_asking_for_amds_cards_alone_says_why_in_the_words_the_file_would_be_refused_in(
        make_fleet, no_rocm_sets):
    fleet = make_fleet(config(), [])
    preview = await fleet.market_preview(hours=1, offer_policy={"accelerators": ["rocm"]})
    said = [v for v in preview.values() if isinstance(v, str) and "no machine is searched" in v]
    assert said and f"machines rented for pytorch run on cuda ({NO_SET})" in said[0]
    assert said[0].count(NO_SET) == 1, "said once, not again as a platform skipped"
    with pytest.raises(ValueError, match=NO_SET):
        config(offer_policy=ON_AMD)


def test_a_profiles_machine_is_sized_on_the_platform_it_is_searched_for_first(make_fleet, carries_rocm):
    unsized = {k: v for k, v in DRAWER.items() if k != "size_gb"}
    on_amd = make_fleet(config(build=unsized, models=None, model_profiles={"draw": ["drawing"]},
                               rent_profiles=["draw"], profile_accelerators={"draw": ["rocm"]}), [])
    builds = on_amd.config.rented.model_profiles["draw"]
    assert on_amd.profile_first_platform("draw", builds) == "rocm"
    assert on_amd._profile_cannot_be_sized("draw", builds)
    assert ROCM in on_amd.unsized_refusal(tuple(builds), dict(builds), 1, "rocm")
    on_nvidia = make_fleet(config(build=unsized, models=None, model_profiles={"draw": ["drawing"]},
                                  rent_profiles=["draw"]), [])
    assert on_nvidia.profile_first_platform("draw", on_nvidia.config.rented.model_profiles["draw"]) == "cuda"


# --- a host's own figures ---


def test_a_hosts_figures_are_kept_by_its_cards_maker():
    linux = {"os": "Linux", "arch": "x86_64"}
    radeon = {"kind": "rocm", "name": "AMD Radeon RX 7900 XTX"}
    ada = {"kind": "cuda", "name": "NVIDIA GeForce RTX 4090"}
    assert machine_platform({**linux, "accelerators": [radeon]}) == ROCM
    assert machine_platform({**linux, "accelerators": [radeon, ada]}) == CUDA, \
        "the agent takes the CUDA set where an NVIDIA card runs it"
    assert machine_platform({**linux, "accelerators": []}) == CUDA, "as before: the engine runs on an NVIDIA card"
    assert machine_platform({"os": "Linux", "arch": "aarch64", "accelerators": [radeon]}) == "linux-aarch64-cuda", \
        "no ROCm set for aarch64: the agent runs the engine on no AMD card there"
    assert machine_platform({**linux, "accelerators": "rocm"}) == CUDA
    # Both makers' cards, the NVIDIA one too old for the CUDA set: the engine says it runs the ROCm
    # set, and its figures are an AMD card's — never sizing a rented NVIDIA machine.
    on_rocm = {"name": "pytorch", "accelerator": "rocm"}
    assert machine_platform({**linux, "accelerators": [radeon, ada], "engine": on_rocm}) == ROCM
    assert machine_platform({**linux, "accelerators": [radeon], "engine": {**on_rocm, "accelerator": "cuda"}}) == CUDA
    assert machine_platform({**linux, "accelerators": [radeon, ada], "engine": {**on_rocm, "name": "onnx"}}) == CUDA, \
        "another engine's word is not the pytorch engine's"
    assert (rented_platform("rocm"), rented_platform("cuda"), rented_platform(None)) == (ROCM, CUDA, CUDA)


def test_the_install_is_weighed_by_the_sets_of_the_machines_cards():
    assert agent_install_gb("pytorch", CUDA) > 5, "the CUDA set, as before"
    assert agent_install_gb("pytorch", ROCM) > 5 and agent_install_gb("pytorch", ROCM) != agent_install_gb(
        "pytorch", CUDA), "the ROCm set's own, AMD's runtime and its largest target's libraries in it"
    assert agent_install_gb("onnx", ROCM) > agent_install_gb("onnx", "linux-x86_64-cpu") > 0, \
        "ONNX Runtime's ROCm set: the processor's, and AMD's provider and runtime beside it"
