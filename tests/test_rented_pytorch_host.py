"""A rented machine for `pytorch` builds (S20 stage 8, D300, D301): searched for at CUDA 13, its
card's compute capability and one card; sized by the card its server runs on — each build's figure
as measured on such a machine, never a Mac's, and a 1 GB reserve — with the disk for the agent's
PyTorch environment and the free disk it keeps, on the volume each lands on (D313); started from a plain Python image; its agent installing PyTorch's locked set,
fetching into the models directory, given the hub's read token, and told each build's memory.

The fake provider and the real fleet, supervisor and router; the machine's agent is a stand-in.
Nothing here spends money or needs a card."""

import dataclasses
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fakes.harness import EngineSpec, ServerHandle, pool_harness
from gpm_server.config import CUDA_DRIVER_FLOORS, OfferPolicy, PoolConfig
from gpm_server.db import Database
from gpm_server.directory import record_measurements
from gpm_server.engines.ollama import OllamaEngine
from gpm_server.engines.trained import PytorchEngine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.sizing import (
    CARD_RESERVE_GB,
    CLIP_BYTES_A_PIXEL,
    HOST_MARGIN_SHARE,
    LEAST_HOST_MARGIN_GB,
    agent_floor_gb,
    agent_install_gb,
    clip_memory_gb,
    memory_estimate_bytes,
    pytorch_needs_for,
)
from gpm_server.strategies import rank_offers, reject_reasons
from gpm_server.supervisor import hostagent
from gpm_server.supervisor.renting import Fleet

COMMIT = "0123456789abcdef0123456789abcdef01234567"
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16", "size_gb": 10.0,
          "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}
CLIPPER = {**DRAWER, "tag": "clipper", "task": "text-to-video", "dtype": "bfloat16", "memory_in_turns_gb": 30.0}
IMAGE = "python:3.12.16-slim-bookworm"
MAC, CUDA = "macos-aarch64-mps", "linux-x86_64-cuda"
#: Beside the models directory on a machine for `pytorch` builds (D313): what the agent's
#: installer asks free for its newest PyTorch set and the free disk the agent keeps — read from the
#: agent package, as the pool reads them (12.9 GB and 10 GB with PyTorch 2.15.0.3's set: 23 GB).
BESIDE = math.ceil(agent_install_gb("pytorch", CUDA) + agent_floor_gb())
#: A machine for 10 GB of weights: the models directory's 21 GB — the weights, a tenth over, and the
#: headroom — and what lies beside it.
DISK_FOR_TEN = math.ceil(10 * 1.1 + 10) + BESIDE
AGENT_KEY = "gpmg_" + "e" * 64
TOKEN = "hf_not_a_real_read_token"


def config(build=DRAWER, **rented):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [build]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "pytorch", "workers": 1, "models": ["drawing"],
                   "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}, **rented},
    })


def card(offer_id, **said):
    """A one-card machine that passes everything a pytorch machine is searched for, but what is said."""
    base = dict(gpu_memory_gb=48.0, disk_gb=200.0, driver_version="580.95.05", compute_capability="8.6", ram_gb=64.0)
    return default_offer(offer_id, f"m-{offer_id}", **{**base, **said})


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


def measure(database, memory_bytes, platform, digest=COMMIT):
    engine = {"name": "pytorch", "answers": True,
              "models_on_disk": [{"tag": "drawer", "size_bytes": 10 * 10**9, "digest": digest}],
              "models_loaded_sizes": [{"tag": "drawer", "digest": digest, "size_bytes": memory_bytes}]}
    record_measurements(database, engine, "a-host", platform)


# --- the search ---


def test_a_pytorch_machine_is_searched_for_at_cuda_13_its_cards_capability_and_one_card(make_fleet):
    fleet = make_fleet(config(), [])
    policy = fleet.next_host_policy()
    assert (policy.max_gpus, policy.min_cuda_version, policy.min_compute_capability) == (1, "13.0", "7.5")
    assert policy.accelerators == ["cuda"], "the sets are built for NVIDIA's cards alone"
    assert policy.whole_cards is True, "sized by the card's memory, as nvidia-smi reads it"
    assert policy.min_ram_gb == 0, "no clip's frames to hold beside the card"
    estimate = memory_estimate_bytes(10e9) / 1e9
    assert policy.min_gpu_memory_gb == math.ceil(estimate + CARD_RESERVE_GB) == 16
    assert policy.min_disk_gb == DISK_FOR_TEN

    clips = make_fleet(config(CLIPPER), []).next_host_policy()
    assert clips.min_compute_capability == "8.0", "a bfloat16 build needs a card with bfloat16 of its own (D295)"
    assert clips.min_gpu_memory_gb == math.ceil(30.0 + CARD_RESERVE_GB), "a clip's build by its figure in turns (D290)"
    assert clips.min_ram_gb == clip_memory_gb(832, 480, 241) == math.ceil(832 * 480 * 241 * 32 / 1e9 + 4)


def test_a_clip_machines_memory_is_sized_at_its_models_own_frame_rate(make_fleet):
    """The longest clip a job may ask is counted at the clip build's frame rate (D296), not the
    pool's: a 24 fps model on a pool at 16 holds half again the frames in the machine's memory —
    one more than asked, as the agent counts them (D297), the cap on frames included."""
    def clips_at(build, max_frames=400):
        fleet = make_fleet(config(build), [])
        fleet.config = fleet.config.model_copy(update={"pool": fleet.config.pool.model_copy(update={
            "videos": fleet.config.pool.videos.model_copy(update={"fps": 16, "max_frames": max_frames})})})
        return fleet.next_host_policy().min_ram_gb

    assert clips_at(CLIPPER) == clip_memory_gb(832, 480, 10 * 16 + 1), "unstated: the pool's rate"
    assert clips_at({**CLIPPER, "fps": 24}) == clip_memory_gb(832, 480, 10 * 24 + 1), "stated: the model's"
    assert clips_at({**CLIPPER, "fps": 24}, max_frames=200) == clip_memory_gb(832, 480, 200 + 1), "the cap, and one more"


def test_an_operators_stricter_search_stands_and_a_looser_one_is_raised(make_fleet):
    fleet = make_fleet(config(), [])
    stricter = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_cuda_version="13.2",
                           min_compute_capability="8.9", min_ram_gb=128)
    assert fleet.next_host_policy(stricter).model_dump(include={"min_cuda_version", "min_compute_capability",
                                                                 "min_ram_gb", "max_gpus"}) == {
        "min_cuda_version": "13.2", "min_compute_capability": "8.9", "min_ram_gb": 128, "max_gpus": 1}
    looser = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_cuda_version="12.4", max_gpus=8)
    raised = fleet.next_host_policy(looser)
    assert (raised.min_cuda_version, raised.max_gpus) == ("13.0", 1)
    # A list of platforms is narrowed to the engine's, never widened.
    both = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, accelerators=["rocm", "cuda"])
    assert fleet.next_host_policy(both).accelerators == ["cuda"]
    other = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, accelerators=["rocm"])
    assert fleet.next_host_policy(other).accelerators == [], "the operator's list and the engine's share none"
    assert reject_reasons(card("any"), fleet.next_host_policy(other))[0].startswith("accelerator: none is allowed")


def test_another_engines_search_takes_none_of_the_one_card_floors(make_fleet):
    cfg = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chat"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]}, "catalog": {"chat": {"variants": [{"tag": "chat:7b", "size_gb": 5.0}]}},
        "hosts": [], "rented": {"provider": "fake", "engine": "ollama", "workers": 1,
                                "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}},
    })
    policy = make_fleet(cfg, []).next_host_policy()
    assert (policy.max_gpus, policy.min_cuda_version, policy.min_compute_capability, policy.min_ram_gb,
            policy.whole_cards) == (None, None, None, 0, False)
    # The cards' maker is every engine's (D303): its image is NVIDIA's, so another's card is refused
    # for it too — this once passed, and the machine billed for an engine that could not use it.
    assert policy.accelerators == ["cuda"]
    assert reject_reasons(card("amd", accelerator="rocm"), policy) == ["accelerator: rocm, not cuda"]


@pytest.mark.parametrize(("offer", "filter_name"), [
    (card("two", gpus=2), "cards"),
    (card("old-driver", driver_version="550.144.03"), "cuda"),
    (card("old-card", compute_capability="7.0"), "compute capability"),
    (card("silent", driver_version=None), "cuda"),
    (card("cuda-12", driver_version=None, cuda_version="12.8"), "cuda"),
    (card("amd", accelerator="rocm"), "accelerator"),
    (card("slice", card_slice=True), "cards"),
])
def test_a_machine_that_cannot_run_the_engine_is_refused_by_name(make_fleet, offer, filter_name):
    policy = make_fleet(config(), []).next_host_policy()
    reasons = reject_reasons(offer, policy)
    assert [r.split(":")[0] for r in reasons] == [filter_name], reasons


def test_a_machine_saying_neither_its_driver_nor_its_cuda_is_refused_in_fixed_words():
    """A provider whose offers say neither — one that boots its own image, of a driver it does not
    report — is never rented for these builds: every offer refused, the reason the same each time."""
    policy = OfferPolicy(min_cuda_version="13.0")
    (reason,) = reject_reasons(default_offer(), policy)
    assert reason == "cuda: this machine says neither its driver nor the CUDA it runs, and CUDA 13.0 is required"


def test_a_machine_that_does_not_say_who_made_its_cards_is_refused_in_fixed_words():
    policy = OfferPolicy(accelerators=["cuda"])
    assert reject_reasons(card("unsaid", accelerator=None), policy) == [
        "accelerator: this machine does not say who made its cards, and cuda is required"]
    assert reject_reasons(card("amd", accelerator="rocm"), policy) == [
        "accelerator: rocm, not cuda"]
    assert reject_reasons(card("nvidia"), policy) == []
    assert reject_reasons(card("unsaid", accelerator=None), OfferPolicy()) == [], "no list, no reason"
    # Said by the list applied: an operator's own, for an engine that says none, is not the engine's.
    either = OfferPolicy(accelerators=["rocm", "cuda"])
    assert reject_reasons(card("unsaid", accelerator=None), either) == [
        "accelerator: this machine does not say who made its cards, and one of rocm, cuda is required"]
    assert reject_reasons(card("amd", accelerator="rocm"), OfferPolicy(accelerators=["cuda"])) == [
        "accelerator: rocm, not cuda"]


def test_a_list_of_platforms_that_no_machine_could_pass_is_refused_where_it_is_written(no_rocm_sets):
    with pytest.raises(ValueError, match="at least 1 item"):
        OfferPolicy(accelerators=[])
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], and the pytorch engine "
                                         r"runs only on \['cuda'\] \(the agent this release puts on rented "
                                         r"machines has no locked pytorch set for rocm cards yet\): no machine bought "
                                         "for its builds could pass"):
        config(offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": ["rocm"]})
    with pytest.raises(ValueError, match=r"rented.search_profiles.amd.accelerators is \['rocm'\]"):
        config(search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": ["rocm"]}})
    assert config(offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": ["rocm", "cuda"]})
    # Every engine says a platform (D303), so none takes the operator's list as it is: this file
    # once loaded for vLLM while its image ran on NVIDIA's cards alone; it runs on AMD's now too,
    # from its own ROCm image (D332), and the file rents its machines there.
    def chat(engine, build):
        return PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chat"], "models_per_host": "declared"},
            "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"chat": {"variants": [build]}},
            "hosts": [], "rented": {"provider": "fake", "engine": engine, "workers": 1, "offer_policy": {
                "min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": ["rocm"]}},
        })

    assert chat("vllm", {"tag": "org/Chat-7B", "engine": "vllm", "size_gb": 5.0}).rented_accelerators() == ("rocm",)
    # Ollama's image has an AMD track (D309): the same file rents its machines on AMD's cards.
    assert chat("ollama", {"tag": "chat:7b", "size_gb": 5.0}).rented_accelerators() == ("rocm",)


def workloads_only_drawing(*accelerators):
    """`draw` a profile no shared machine is rented as — its model held by an owned machine — which
    a workload may still rent as."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing", "chat"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [DRAWER]},
                    "chat": {"variants": [{"tag": "chat:7b", "engine": "ollama", "size_gb": 5.0}]}},
        "hosts": [{"id": "box", "kind": "local", "engine": "pytorch", "models": ["drawing"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"},
                   "agent": {"url": "http://127.0.0.1:2", "bearer_env": "TEST_AGENT_KEY"}}],
        "rented": {"provider": "fake", "engine": "ollama", "workers": 2,
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": list(accelerators)},
                   "model_profiles": {"draw": ["drawing"], "chat": ["chat"]}, "rent_profiles": ["chat"]},
    })


def the_lease_engine_beside_its_profiles(*accelerators):
    """`rented.engine` pytorch while only an Ollama profile is rented: a workload created on no
    profile still rents `rented.engine`'s builds, under the same search."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing", "chat"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [DRAWER]},
                    "chat": {"variants": [{"tag": "chat:7b", "engine": "ollama", "size_gb": 5.0}]}},
        "hosts": [{"id": "box", "kind": "local", "engine": "pytorch", "models": ["drawing"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"},
                   "agent": {"url": "http://127.0.0.1:2", "bearer_env": "TEST_AGENT_KEY"}}],
        "rented": {"provider": "fake", "engine": "pytorch", "workers": 2,
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, "accelerators": list(accelerators)},
                   "model_profiles": {"chat": ["chat"]}, "rent_profiles": ["chat"]},
    })


def rented_side_by_side(rent):
    def build(*accelerators):
        return profiles_config(rent, offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 1.0,
                                                   "accelerators": list(accelerators)})
    return build


@pytest.mark.parametrize("build", [rented_side_by_side(("chat", "draw")), rented_side_by_side(("draw", "chat")),
                                   workloads_only_drawing, the_lease_engine_beside_its_profiles])
def test_every_profiles_engine_is_checked_rented_beside_another_or_for_workloads_alone(build, monkeypatch,
                                                                                         no_rocm_sets):
    """Several engines rented at once, each named by the list that leaves it no platform whichever
    comes first; and a profile no shared machine is rented as, which a workload still rents under
    the same search. Every engine says a platform (D303), so the one beside pytorch stands here
    for an engine built for AMD's cards: a list either of them cannot pass is refused for it. The
    agent here carries no ROCm set, so pytorch's machines are NVIDIA's alone."""
    with monkeypatch.context() as patched:
        patched.setattr(OllamaEngine, "accelerators", ("rocm",))
        with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], and the pytorch "
                                             r"engine runs only on \['cuda'\]"):
            build("rocm")
        with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['cuda'\], and the ollama "
                                             r"engine runs only on \['rocm'\]"):
            build("cuda")
        assert build("rocm", "cuda")
    # As the engines are, with no ROCm set carried, the list that names AMD's alone is refused for
    # whichever is checked first, and one naming NVIDIA's loads.
    with pytest.raises(ValueError, match=r"rented.offer_policy.accelerators is \['rocm'\], and the (pytorch|ollama) "
                                         r"engine runs only on \['cuda'\]"):
        build("rocm")
    assert build("cuda") and build("rocm", "cuda")


def test_a_driver_is_judged_by_nvidias_floor_and_a_cuda_figure_only_where_there_is_no_driver():
    policy = OfferPolicy(min_cuda_version="13.0")
    assert reject_reasons(card("ok", driver_version="580.65.06"), policy) == []
    assert reject_reasons(card("under", driver_version="580.65.05"), policy)
    # The driver decides where it is reported, whatever the provider's own CUDA figure says.
    assert reject_reasons(card("driver", driver_version="590.44.01", cuda_version="12.8"), policy) == []
    assert reject_reasons(card("placed", driver_version=None, cuda_version="13.0"), policy) == []
    assert reject_reasons(card("placed-later", driver_version=None, cuda_version="13.2"), policy) == []


def test_a_machine_that_does_not_say_its_memory_is_refused_where_a_clip_needs_some():
    """A clip's frames are held in the machine's memory beside the card, and the server refuses a
    clip that does not fit only once the machine bills: unknown is refused where a floor applies."""
    policy = OfferPolicy(min_ram_gb=32)
    assert reject_reasons(card("unsaid", ram_gb=None), policy) == [
        "machine memory: this machine does not say its memory, and 32GB is required"]
    assert [r.split(":")[0] for r in reject_reasons(card("small", ram_gb=16.0), policy)] == ["machine memory"]
    assert reject_reasons(card("enough", ram_gb=32.0), policy) == []
    assert reject_reasons(card("unsaid", ram_gb=None), OfferPolicy()) == [], "no floor, no reason"


def test_a_card_that_does_not_say_its_compute_capability_is_refused_in_fixed_words():
    """Below the floor a card has no kernels in the sets, and the agent would refuse it only once the
    machine bills: an unknown capability is refused as an unknown driver is."""
    policy = OfferPolicy(min_compute_capability="8.0")
    assert reject_reasons(card("unsaid", compute_capability=None), policy) == [
        "compute capability: this card does not say its compute capability, and 8.0 is required"]
    assert reject_reasons(card("newer", compute_capability="12.0"), policy) == [], "compared as numbers"
    assert reject_reasons(card("unsaid", compute_capability=None), OfferPolicy()) == [], "no floor, no reason"


def test_a_policy_no_machine_could_pass_is_refused_and_an_unknown_cuda_too():
    with pytest.raises(ValueError, match="no machine could pass both"):
        OfferPolicy(max_gpus=1, gpus_multiple_of=2)
    with pytest.raises(ValueError, match="least driver of CUDA 12, 13 only"):
        OfferPolicy(min_cuda_version="11.8")
    with pytest.raises(ValueError):
        OfferPolicy(min_compute_capability="eight")


async def test_the_machine_rented_is_the_one_that_can_run_it_and_placed_at_cuda_13(make_fleet):
    cheap = dict(min_bid_hourly=0.05)
    offers = [card("two", gpus=2, **cheap), card("old-driver", driver_version="550.144.03", **cheap),
              card("old-card", compute_capability="7.0", **cheap), card("silent", driver_version=None, **cheap),
              card("good", min_bid_hourly=0.20), card("placed", driver_version=None, cuda_version="13.0",
                                                     min_bid_hourly=0.40)]
    fleet = make_fleet(config(), offers)
    ranked, rejected = rank_offers(offers, fleet.next_host_policy(), fleet.rented.bidding, 4.0, 10.0)
    assert [o.offer_id for o, _ in ranked] == ["good", "placed"]
    assert set(rejected) == {"old-driver", "old-card", "silent", "two"}

    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    assert host.offer.offer_id == "good"
    spec = fleet.provider.instances[host.instance.instance_id].spec
    assert spec.image == IMAGE
    assert spec.min_cuda_version == "13.0", "a provider that places by CUDA is held to it"
    assert spec.disk_gb == DISK_FOR_TEN
    assert spec.outside_models_gb == BESIDE, "a split disk keeps the environment's room and the agent's floor"


# --- the disk, for what lands on each volume (D313) ---

#: A text-to-image build of 6.9 GB: the one a live check rented seven machines for, each too small —
#: now 41 GB with PyTorch 2.15.0.3's set: 18 for the models directory, 23 beside it.
SMALL_DRAWER = {**DRAWER, "size_gb": 6.9}
SMALL_DISK = math.ceil(6.9 * 1.1 + 10) + BESIDE


async def test_the_disk_holds_the_install_the_agent_asks_room_for_beside_the_free_disk_it_keeps(make_fleet):
    """The machines rented for a 6.9 GB build were given 20 GB beside the models directory, for an
    environment its agent asked 12.9 GB free for while keeping 10 GB free: "that would leave less than
    the 10.0 GB … (min_free_disk_gb)". The part beside the models directory now holds both — by the
    agent's own figures — and the models directory its weights and the headroom."""
    from gpm_agent import installs, settings

    fleet = make_fleet(config(SMALL_DRAWER), [card("good", min_bid_hourly=0.20)])
    need = installs.newest_install_need_bytes("pytorch", "linux", "x86_64", "cuda")
    floor = next(f.default for f in dataclasses.fields(settings.Settings) if f.name == "min_free_disk_gb")
    assert (need / 1e9, floor) == (agent_install_gb("pytorch", CUDA), agent_floor_gb()), "the figures sizing reads"
    assert need >= 12_000_000_000, "the 12.9 GB the live check's agents asked for, or its successor's"
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    spec = fleet.provider.instances[host.instance.instance_id].spec
    assert spec.outside_models_gb == math.ceil(need / 1e9 + floor) == BESIDE
    assert spec.outside_models_gb * 1e9 - need >= floor * 1e9, "the agent's own room check passes"
    assert spec.disk_gb == SMALL_DISK == fleet.next_host_policy().min_disk_gb


@pytest.mark.parametrize(("install", "in_models_dir", "floor", "disk", "outside"), [
    (12.887899708, True, 10.0, 41, 23),  # PyTorch's: weights in the models directory, its install beside it
    (None, True, 10.0, 18, 0),           # vLLM's, a container build's: as before, all in the models directory
    (6.346307044, False, 10.0, 25, 25),  # ONNX's: its install and its own store on one volume, one floor
    (None, False, 10.0, 18, 18),         # Ollama's: its own store, nothing installed
    (12.887899708, True, 15.0, 51, 28),  # a floor above the headroom raises both volumes
])
def test_the_disk_is_placed_on_the_volume_each_part_lands_on(install, in_models_dir, floor, disk, outside):
    from gpm_server.sizing import Needs, placed_on_disk

    weights = Needs(card_memory_gb=8.0, disk_gb=float(math.ceil(6.9 * 1.1 + 10)), weights_gb=6.9)
    placed = placed_on_disk(weights, install_gb=install, floor_gb=floor, weights_in_models_dir=in_models_dir)
    assert (placed.disk_gb, placed.outside_models_gb) == (disk, outside)
    assert placed.card_memory_gb == 8.0
    nothing_known = placed_on_disk(dataclasses.replace(weights, disk_gb=0.0), install_gb=install, floor_gb=floor,
                                   weights_in_models_dir=in_models_dir)
    if install is not None:
        assert nothing_known.outside_models_gb == math.ceil(install + floor), "the install and the floor still"


async def test_an_offer_whose_disk_cannot_hold_it_is_refused_before_anything_is_rented(make_fleet):
    """An offer of a fixed disk — the size it is sold with — too small for the install, the floor and
    the weights is refused by the search, in its words, and nothing is rented: one GB short, more than
    the 31 GB the pool asked for before, which held no room for the agent's floor."""
    short = SMALL_DISK - 1
    assert short > math.ceil(6.9 * 1.1 + 10 + 13), "an offer the pool took before"
    small = card("small", disk_gb=float(short), min_bid_hourly=0.05)
    fleet = make_fleet(config(SMALL_DRAWER), [small])
    policy = fleet.next_host_policy()
    assert f"disk: {short}GB below the {SMALL_DISK}GB this pool rents a host with" in reject_reasons(small, policy)
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    assert await fleet.rent_one(lease, []) is None
    assert fleet.provider.queries[-1].min_disk_gb == SMALL_DISK, "and the market is asked for no less"
    assert fleet.provider.instances == {}, "nothing rented"
    # Beside one that can, the cheaper one too small is passed over.
    fleet = make_fleet(config(SMALL_DRAWER), [small, card("big", disk_gb=float(SMALL_DISK), min_bid_hourly=0.20)])
    ranked, rejected = rank_offers(fleet.provider.offers, fleet.next_host_policy(), fleet.rented.bidding, 4.0, 10.0)
    assert [o.offer_id for o, _ in ranked] == ["big"] and list(rejected) == ["small"]
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    assert host is not None and host.offer.offer_id == "big"


async def test_a_build_nothing_sizes_rents_nothing_and_says_why(make_fleet):
    """No figure measured on the platform rented, none stated, no size: a card sized as if it took
    nothing would be any card, refused by the agent once it bills. The pool stays paused and says why,
    without asking the market."""
    unsized = {k: v for k, v in DRAWER.items() if k != "size_gb"}
    fleet = make_fleet(config(unsized), [card("good")])
    assert fleet.needs_of(["drawing"]).unsized == ["drawing"]
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    reasons: list[str] = []
    assert await fleet.rent_one(lease, reasons) is None
    assert reasons == [fleet.last_refusal]
    assert fleet.last_refusal == (
        "the machine for drawing cannot be sized: the files' size is not known — no `size_gb` in the catalog, and "
        "no host has held it — so neither the disk the weights land on nor, without a figure measured on "
        "linux-x86_64-cuda or a stated `memory_in_turns_gb`, the card can be; nothing is rented for it until a "
        "`size_gb` is written or a host holds it")
    assert fleet.provider.instances == {} and not [c for c in fleet.provider.calls if "search" in c]
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert step["would_rent"] is False and step["cannot_size"] == fleet.last_refusal, "the plan says so too"
    # Held on a Mac, its files' size is known — the same everywhere — and sizes the card by the
    # estimate; the Mac's own figure never does.
    measure(fleet.leases.db, 30 * 10**9, MAC)
    needs = fleet.needs_of(["drawing"])
    assert needs.unsized == [] and needs.card_memory_gb == math.ceil(memory_estimate_bytes(10e9) / 1e9 + 1)
    host = await fleet.rent_one(lease, [])
    assert host is not None and host.offer.offer_id == "good"


def test_a_build_is_sized_only_where_its_size_is_known_and_other_engines_never_wait():
    """A card figure alone sizes the card, not the disk the weights land on: without the files' size
    the machine is not rented (a clip's build in turns once came out at a 31 GB card on a 23 GB disk)."""
    assert pytorch_needs_for({"a": 10.0}).unsized == []
    stated = pytorch_needs_for({"a": None}, in_turns={"a": 30.0})
    assert (stated.card_memory_gb, stated.unsized) == (31.0, ["a"])
    assert pytorch_needs_for({"a": None}, measured={"a": 12.0}).unsized == ["a"]
    assert pytorch_needs_for({"a": None, "b": 10.0}).unsized == ["a"]
    from gpm_server.sizing import needs_for

    assert needs_for({"a": None}).unsized == [], "vLLM's and Ollama's machines are rented and measured"


async def test_a_clip_build_with_a_stated_figure_and_no_size_rents_nothing_until_a_host_holds_it(make_fleet):
    sizeless = {k: v for k, v in CLIPPER.items() if k != "size_gb"}
    fleet = make_fleet(config(sizeless), [card("good", gpu_memory_gb=48.0, compute_capability="8.9")])
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    assert await fleet.rent_one(lease, []) is None
    assert fleet.last_refusal.startswith("the machine for drawing cannot be sized: the files' size is not known")
    assert fleet.provider.instances == {}
    # A host holding it — any platform — says its files' size: the disk is sized, the card by the figure.
    engine = {"name": "pytorch", "answers": True,
              "models_on_disk": [{"tag": "clipper", "size_bytes": 10 * 10**9, "digest": COMMIT}]}
    record_measurements(fleet.leases.db, engine, "a-mac", MAC)
    policy = fleet.next_host_policy()
    assert (policy.min_gpu_memory_gb, policy.min_disk_gb) == (31, DISK_FOR_TEN)
    host = await fleet.rent_one(lease, [])
    assert host is not None and host.offer.offer_id == "good"


SIZELESS = {k: v for k, v in DRAWER.items() if k != "size_gb"}


def profiles_config(rent, drawing=SIZELESS, chat=None, **rented):
    """Two profiles: `draw`, a pytorch build (with no size, by default), and `chat`, an Ollama one."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing", "chat"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [drawing]},
                    "chat": {"variants": [chat or {"tag": "chat:7b", "engine": "ollama", "size_gb": 5.0}]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "ollama", "workers": 2, "bidding": {"premium": 0.02},
                   "scale": {"scale_up_after_s": 0}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00},
                   "model_profiles": {"draw": ["drawing"], "chat": ["chat"]}, "rent_profiles": list(rent), **rented},
    })


@pytest.mark.parametrize("rent", [("draw", "chat"), ("chat", "draw")])
async def test_a_profile_that_cannot_be_sized_is_passed_over_and_the_others_still_rent(make_fleet, rent):
    """Listed first or second, a profile no machine can be sized for never stops another's rental."""
    fleet = make_fleet(profiles_config(rent), [card("good")])
    assert fleet.profile_for_new_host() == "chat"
    lease = fleet.leases.open(workers=4, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    assert host is not None and host.profile == "chat", fleet.last_refusal
    # Requests waiting for it alone choose it: no machine nobody asks for is bought instead, and
    # the refusal says why.
    fleet._waiting_by_model = {"drawing": 3}
    assert fleet.profile_for_new_host() == "draw"
    assert await fleet.rent_one(lease, []) is None
    assert fleet.last_refusal.startswith("the machine for drawing cannot be sized")


@pytest.mark.parametrize("rent", [("draw", "chat"), ("chat", "draw")])
async def test_a_profile_that_cannot_be_sized_is_said_where_requests_wait_for_it(make_fleet, rent):
    """A lease of 6 workers, 2 a machine: its machines are bought as `chat`, the profile that can be
    sized — `draw`, never having a host, would otherwise have the fewest for ever and stop every
    later machine. Requests waiting for `draw` alone choose it: refused and said, once."""
    fleet = make_fleet(profiles_config(rent), [card("good"), card("other"), card("third")])
    lease = fleet.leases.open(workers=6, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    for _ in range(3):
        host = await fleet.rent_one(lease, [])
        assert host is not None and host.profile == "chat", fleet.last_refusal
    assert fleet.profile_for_new_host() == "chat", "more as its load grows: never the profile it cannot buy"
    assert fleet.events.recent(kind="rent_refused") == []

    fleet._waiting_by_model = {"drawing": 2}
    for _ in range(2):
        assert await fleet.rent_one(lease, []) is None
    said = fleet.events.recent(kind="rent_refused")
    assert len(said) == 1 and said[0]["summary"].startswith("the machine for drawing cannot be sized")
    preview = await fleet.market_preview()
    assert preview["next_host"]["profile"] == "draw"
    assert preview["next_host"]["cannot_size"] == fleet.last_refusal
    assert [h.profile for h in fleet.hosts.values()] == ["chat"] * 3


async def test_with_every_profile_unsized_the_choice_is_over_all_and_nothing_is_rented(make_fleet):
    sizeless_chat = {**SIZELESS, "tag": "chatter"}
    fleet = make_fleet(profiles_config(("draw", "chat"), chat=sizeless_chat), [card("good")])
    assert fleet.profile_for_new_host() == "draw", "the operator's order, as with no profile passed over"
    lease = fleet.leases.open(workers=4, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    assert await fleet.rent_one(lease, []) is None, "the profile path, its builds named, is checked too"
    assert fleet.last_refusal.startswith("the machine for drawing cannot be sized")
    assert fleet.provider.instances == {}


async def test_the_refusal_is_written_down_once_until_it_changes(make_fleet):
    fleet = make_fleet(config(SIZELESS), [card("good")])
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    for _ in range(3):
        assert await fleet.rent_one(lease, []) is None
    said = fleet.events.recent(kind="rent_refused")
    assert [e["summary"] for e in said] == [fleet.last_refusal], "once, however often the pass asks"
    # Sized, it rents; unsized again, it is news again.
    measure(fleet.leases.db, 12 * 10**9, CUDA)
    assert await fleet.rent_one(lease, []) is not None
    fleet.leases.db.execute("DELETE FROM build_measurements")
    assert await fleet.rent_one(lease, []) is None
    assert len(fleet.events.recent(kind="rent_refused")) == 2


async def test_the_refusal_is_written_down_once_for_each_machine_asked_for(make_fleet):
    """The shared lease's machine and a workload's, asked for in turn: each said once, neither
    written again because the other was asked for in between."""
    from gpm_server.workload_store import Workload

    fleet = make_fleet(config(SIZELESS), [card("good")])
    shared = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                               pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    own = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True, workload="research")
    now = time.time()
    fleet.workloads = {"research": Workload(
        name="research", model="drawing", builds={"drawing": "drawer"}, latency_s=30.0, parallel=1,
        kind="interruptible", lease_id=own.lease_id, state="preparing", workers_per_host=1, hosts_at_start=1,
        plan={}, created_at=now, updated_at=now, ends_at=now + 3600)}
    for _ in range(3):
        assert await fleet.rent_one(shared, []) is None
        assert await fleet.rent_one(own, [], workload="research") is None
    said = fleet.events.recent(kind="rent_refused")
    assert sorted(str(e["numbers"]["workload"]) for e in said) == ["None", "research"]
    assert {e["lease_id"] for e in said} == {shared.lease_id, own.lease_id}


async def test_the_market_preview_picks_nothing_for_a_machine_that_cannot_be_sized(make_fleet):
    fleet = make_fleet(config(SIZELESS), [card("good")])
    preview = await fleet.market_preview()
    assert preview["next_host"]["cannot_size"] == fleet.unsized_refusal(["drawing"])
    assert preview["best"] and not [row for row in preview["best"] if row["would_rent"]], "shown, not picked"
    measure(fleet.leases.db, 12 * 10**9, CUDA)
    preview = await fleet.market_preview()
    assert preview["next_host"]["cannot_size"] is None
    assert [row["offer_id"] for row in preview["best"] if row["would_rent"]] == ["good"]


def test_a_workloads_plan_for_a_build_that_cannot_be_sized_is_refused_and_asks_no_market():
    from gpm_server.supervisor.workloads import WorkloadRequest

    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["chatter"]}},
        model_set=["drawing", "chatter"],
        catalog={"drawing": {"variants": [SIZELESS]}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "pytorch", "workers": 2, "models": ["drawing"],
                "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 10}},
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        fleet = pool.supervisor.fleet
        fleet.provider.offers = [card("good")]
        plan = pool.loop.run(pool.supervisor.workloads.plan(
            WorkloadRequest(name="research", model="drawing", latency_s=30, parallel=1, hours=1, max_spend=2.0)))
        assert plan["refused"] == fleet.unsized_refusal(["drawing"], {"drawing": "drawer"})
        assert plan["offers_seen"] == 0 and not [c for c in fleet.provider.calls if "search" in c]


# --- what each floor reaches ---


async def test_a_clips_machine_memory_reaches_the_pods_create_from_the_search(tmp_path):
    """From `policy_for`'s floor for a clip's frames, through the spec, to the create's body."""
    from unit.test_runpod_provider import DATA_CENTERS, Api, cuda_row
    from unit.test_runpod_provider import provider as runpod

    rows = [cuda_row("NVIDIA RTX 6000 Ada Generation", [("13.0", True)], memory=48)]
    api = Api(**{"GET /v2/catalog/gpus": lambda _: httpx.Response(200, json={"gpus": rows}),
                 "GET /v2/catalog/datacenters": lambda _: httpx.Response(200, json=DATA_CENTERS)})
    # The provider puts no account key on its machines: the pool's own (obviously not a real one).
    (tmp_path / "pool_key").write_text("not a real key\n")
    (tmp_path / "pool_key.pub").write_text("ssh-ed25519 not-a-real-key test\n")
    cfg = config(CLIPPER, ssh_key=str(tmp_path / "pool_key"), mode="on_demand")
    database = Database(tmp_path / "rp.sqlite3")
    try:
        fleet = Fleet(cfg, cfg.rented, runpod(api), LeaseStore(database), EventLog(database), SpendLedger(database))
        floor = fleet.next_host_policy().min_ram_gb
        assert floor == clip_memory_gb(832, 480, 241) > 0
        lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                                  pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
        assert await fleet.rent_one(lease, []) is not None, fleet.last_refusal
        assert api.body("POST", "/v2/pods")["gpu"]["minRamPerGpu"] == math.ceil(floor)
    finally:
        database.close()


async def test_the_search_asks_the_provider_for_whole_cards_and_says_it_did(make_fleet):
    fleet = make_fleet(config(), [card("good")])
    query = fleet.query_for(fleet.next_host_policy(), True, True)
    assert (query.whole_cards, query.max_gpus) == (True, 1)
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    assert await fleet.rent_one(lease, []) is not None
    assert {"whole cards, no slice", "≤ 1 card"} <= set(fleet.last_query_filters)


#: What an offer says that a release from before D301 does not know: its record keeps them beside
#: the offer, so rolling back still adopts the host (D129).
SAID_SINCE_D301 = {"accelerator", "card_slice", "cuda_version", "compute_capability", "ram_gb",
                   "storage_beside_gb", "storage_least_gb", "parked_storage_per_gb_hourly", "parked_storage_hourly"}


async def test_a_hosts_record_keeps_what_an_older_release_does_not_know_beside_its_offer(make_fleet):
    from gpm_server.providers import Offer
    from gpm_server.supervisor.renting import _offer_beside

    priced = dict(storage_per_gb_hourly=0.0001, storage_beside_gb=20.0, storage_least_gb=10.0,
                  parked_storage_per_gb_hourly=0.0003)
    fleet = make_fleet(config(), [card("good", cuda_version="13.0", **priced)])
    lease = fleet.leases.open(workers=1, max_hours=4, max_spend=10.0, allow_rent=True,
                              pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)
    host = await fleet.rent_one(lease, [])
    ref = fleet.published_ref(host)
    older = {f.name for f in dataclasses.fields(Offer)} - SAID_SINCE_D301
    assert set(ref["offer"]) <= older, "an older release builds its offer from this, and refuses what it does not know"
    beside = _offer_beside(json.loads(json.dumps(ref["offer_beside"])))
    disk = host.disk_gb
    assert {k: beside[k] for k in SAID_SINCE_D301} == {
        "accelerator": "cuda", "card_slice": False, "cuda_version": "13.0", "compute_capability": "8.6", "ram_gb": 64.0,
        "storage_beside_gb": 20.0, "storage_least_gb": 10.0, "parked_storage_per_gb_hourly": 0.0003,
        "parked_storage_hourly": pytest.approx(0.0003 * disk)}
    adopted = Offer(**{**ref["offer"], **beside, "connection": host.offer.connection})
    assert dataclasses.replace(adopted, raw={}) == dataclasses.replace(host.offer, raw={}), "this release's, whole"
    assert adopted.parked_hourly == pytest.approx(0.0003 * disk) and host.offer.storage_hourly == pytest.approx(
        0.0001 * (disk + 20)), "priced for the disk rented, with what is billed beside it"


# --- sizing by the platform rented ---


def test_a_macs_figure_never_sizes_a_rented_card_and_one_measured_on_a_card_does(make_fleet):
    fleet = make_fleet(config(), [])
    measure(fleet.leases.db, 30 * 10**9, MAC)
    assert fleet.next_host_policy().min_gpu_memory_gb == 16, "still D207's estimate"
    measure(fleet.leases.db, 12 * 10**9, CUDA)
    assert fleet.next_host_policy().min_gpu_memory_gb == math.ceil(12 + CARD_RESERVE_GB)


def test_a_figure_measured_for_another_commit_does_not_size_this_one(make_fleet):
    fleet = make_fleet(config(), [])
    measure(fleet.leases.db, 40 * 10**9, CUDA, digest="f" * 40)
    assert fleet.next_host_policy().min_gpu_memory_gb == 16


def test_the_card_holds_every_build_at_once_and_the_disk_the_weights():
    needs = pytorch_needs_for({"a": 10.0, "b": 4.0}, {"a": 12.0}, {"b": 2.0})
    assert needs.card_memory_gb == math.ceil(12.0 + 2.0 + CARD_RESERVE_GB)
    assert needs.disk_gb == math.ceil(14 * 1.1 + 10), "the environment is placed beside them (D313)"
    assert needs.cards_per_copy == 1
    unknown = pytorch_needs_for({"a": None})
    assert (unknown.card_memory_gb, unknown.unknown) == (0.0, ["a"])
    assert unknown.disk_gb == 10, "the headroom, whatever the weights"


# --- held equal to the agent's own figures ---


def test_the_pools_figures_are_the_agents():
    from gpm_agent import pytorch_engine, pytorch_install, pytorch_server, vllm_install

    assert CARD_RESERVE_GB * 1e9 == pytorch_engine.CARD_RESERVE
    assert CLIP_BYTES_A_PIXEL == pytorch_server.CLIP_BYTES_A_PIXEL
    assert HOST_MARGIN_SHARE == pytorch_server.HOST_MARGIN_SHARE
    assert LEAST_HOST_MARGIN_GB * 1e9 == pytorch_server.LEAST_HOST_MARGIN
    assert tuple(int(n) for n in PytorchEngine.bfloat16_compute_capability.split(".")) \
        == pytorch_engine.BFLOAT16_CAPABILITY
    linux = [s for s in pytorch_install.load_sets()
             if (s.system, s.platform, s.accelerator) == ("linux", "x86_64", "cuda")]
    newest = max(s.release for s in linux)
    for found in (s for s in linux if s.release == newest):
        major = int(found.cuda_runtime.split(".")[0])
        assert PytorchEngine.min_cuda_version == f"{major}.0"
        assert CUDA_DRIVER_FLOORS[major] == found.driver_floor
        assert PytorchEngine.min_compute_capability == found.min_capability
        assert agent_install_gb("pytorch", CUDA) * 1e9 >= found.size_bytes * vllm_install.UNPACKED_MARGIN
        assert found.python in ("3.11", "3.12", "3.13", "3.14") and found.glibc <= "2.36"
    assert IMAGE.startswith("python:3.12.") and "bookworm" in IMAGE, "Debian 12: glibc 2.36, a Python a set is for"
    from gpm_agent.settings import Settings

    assert agent_floor_gb() == next(f.default for f in dataclasses.fields(Settings) if f.name == "min_free_disk_gb")


# --- the machine, through its agent ---


#: Where the agent's install of PyTorch stands (`engine.install`, host-agent §2.3), as it says it.
INSTALL = {"allowed": True, "engine": "pytorch", "running": None, "staged": None, "previous": None,
           "latest": "2.15.0.3", "latest_checked_at": 1.0, "wanted": "latest", "working": None, "error": None,
           "signature": "not checked", "switch_bound_s": 360.0}
INSTALLING = {**INSTALL, "working": {"step": "downloading", "version": "2.15.0.3", "done": 0, "total": 3_200_000_000,
                                    "bytes_per_s": None}}
INSTALLED = {**INSTALL, "running": "2.15.0.3"}
INSTALL_FAILED = {**INSTALL, "error": "installing PyTorch 2.15.0.3's set failed (ERROR: No matching distribution "
                                      "found for nvidia-cublas); the log is /root/engines/pytorch/8192/logs/install.log"}
NOT_ALLOWED = {**INSTALL, "allowed": False, "latest": None, "latest_checked_at": None, "wanted": None,
               "signature": None, "switch_bound_s": None}
#: What the agent's `pytorch` engine says of each model it is asked to hold before PyTorch runs there.
NO_PROGRAM = ("PyTorch is not installed here yet: this agent installs it when the pool names a version, "
              "and its facts say how that stands (engine.install)")


@dataclasses.dataclass
class Said:
    """One answer to *set engine version*: its status and body — no status, an answer lost on the
    way; a string body, one that is not JSON — and where the install then stands, as the facts say."""

    status: Optional[int]
    body: Any
    state: Optional[dict]


def said(install: dict) -> Said:
    return Said(200, install, install)


class MachineAgent:
    """What the pool hears from the rented machine's agent. Its engine holds nothing before its
    install runs, as the agent's own does: each model fails for want of a program."""

    def __init__(self, server, answers=None):
        self.server = server
        self.asked: list[tuple[str, dict]] = []
        self.loaded: list[str] = []
        #: Its answers to *set engine version*, in turn, the last one again and again.
        self.answers = list(answers or [said({"allowed": True, "running": "2.15.0.3"})])
        self.install: Optional[dict] = None
        #: Where the install stood each time the pool asked it to hold the set.
        self.held_at: list[Optional[dict]] = []
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        body = json.loads(request.content) if request.content else None
        self.asked.append((request.url.path, body))
        if request.url.path.endswith("/facts"):
            engine = {"name": "pytorch", "answers": bool(self.loaded), "models_loaded": self.loaded}
            if self.install is not None:
                engine["install"] = self.install
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Linux", "arch": "x86_64",
                                             "capabilities": ["cuda"], "engine": engine})
        if request.url.path.endswith("/engine/version"):
            now = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            self.install = now.state
            if now.status is None:
                raise httpx.ReadTimeout("the answer was lost on the way", request=request)
            if isinstance(now.body, str):
                return httpx.Response(now.status, text=now.body)
            return httpx.Response(now.status, json=now.body)
        if request.url.path.endswith("/models"):
            self.held_at.append(self.install)
            if not (self.install or {}).get("running"):
                return httpx.Response(200, json={"engine_answers": False, "models": [
                    {"tag": t, "on_disk": False, "loaded": False, "error": NO_PROGRAM} for t in body["tags"]],
                    "surplus": []})
            self.server.start(body["tags"])
            self.loaded = list(body["tags"])
            return httpx.Response(200, json={"engine_answers": True, "models": [
                {"tag": t, "on_disk": True, "loaded": True, "size_bytes": 1000} for t in body["tags"]], "surplus": []})
        return httpx.Response(404)


def test_a_rented_machine_is_bought_for_a_pytorch_build_and_serves_it(monkeypatch):
    offer = card("o-1")
    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["chatter"]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="pytorch")],
        model_set=["drawing", "chatter"],
        catalog={"drawing": {"variants": [DRAWER]}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "pytorch", "workers": 2, "models": ["drawing"],
                "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 10}},
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        fleet = pool.supervisor.fleet
        fleet.provider.offers = [offer]
        assert pool.supervisor.config.rented_image() == IMAGE
        measure(fleet.leases.db, 30 * 10**9, MAC)
        measure(fleet.leases.db, 12 * 10**9, CUDA)
        server = pool.rentable["market-1"].fake
        agent = MachineAgent(server)
        fleet._agent_transport = agent.transport
        fleet.agent_hold_retry_s = 0.01
        fleet.hub_read_token = lambda: TOKEN
        given: list[dict] = []

        async def install(**kwargs):
            given.append(kwargs)
            return AGENT_KEY

        async def forward(*_):
            return "http://agent-market-1"

        monkeypatch.setattr(hostagent, "install", install)
        monkeypatch.setattr(fleet, "_open_agent_tunnel", forward)
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)

        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            pool.reprobe()
            live = [h for h in fleet.hosts.values() if not h.released]
            if live and all(h.state == "ready" for h in live):
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"not ready: {[(h.host_id, h.state) for h in fleet.hosts.values()]}; {fleet.last_refusal}; "
                                 f"{[e['summary'] for e in pool.supervisor.events.recent(15)]}")

        (host,) = [h for h in fleet.hosts.values() if not h.released]
        (installed,) = given
        assert installed["engine"] == "pytorch" and installed["installs_engine"] is True
        assert installed["models_path"] == hostagent.MODELS_DIR, "on the disk the machine was sized for"
        assert installed["hub_token"] == TOKEN and installed["hub_endpoint"]
        version = next(body for path, body in agent.asked if path.endswith("/engine/version"))
        assert version["version"] == "latest", "told to install PyTorch's newest set it carries"
        held = next(body for path, body in agent.asked if path.endswith("/models"))
        assert held["specs"]["drawer"]["memory_bytes"] == 12 * 10**9, "the card's figure, never the Mac's"
        spec = fleet.provider.instances[host.instance.instance_id].spec
        assert (spec.image, spec.min_cuda_version) == (IMAGE, "13.0")
        with pool.client() as client:
            answer = client.post("/v1/predict", json={"model": "drawing", "inputs": {"prompt": "a boat"}})
        assert answer.status_code == 200, answer.text
        assert answer.headers["X-GPM-Host"] == host.host_id
        summaries = [e["summary"] for e in pool.supervisor.events.recent(50)]
        assert all(TOKEN not in s for s in summaries)


def test_the_agent_is_installed_to_install_pytorch_and_fetch_into_the_models_directory():
    import asyncio

    ran: list[str] = []

    async def run(command):
        ran.append(command)
        if command.startswith("command -v"):
            return 0, "/usr/local/bin/python3"
        if " init " in command:
            return 0, "agent key: gpmg_" + "d" * 64
        return 0, "started"

    async def push(data, path):
        return 0, ""

    asyncio.run(hostagent.install(run=run, push=push, archive=Path(__file__), engine_port=8192, engine="pytorch",
                                  models_path=hostagent.MODELS_DIR, installs_engine=True))
    init = next(c for c in ran if " init " in c)
    assert "--install-engines" in init and "--engine pytorch" in init
    assert f"--models-path {hostagent.MODELS_DIR}" in init and "--restart-command" not in init


# --- its engine installed before anything is held (D304) ---


ADMIN_KEY = "gpmx_install_admin"


@contextmanager
def renting(monkeypatch, answers):
    """A pool renting one machine for a `pytorch` build, its agent the stand-in answering *set
    engine version* with `answers` in turn; and a client of the control API, as the console reads it."""
    from gpm_server.supervisor.control import create_control_app

    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["chatter"]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="pytorch")],
        model_set=["drawing", "chatter"],
        catalog={"drawing": {"variants": [DRAWER]}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "pytorch", "workers": 2, "models": ["drawing"],
                "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 10}},
        pool_settings={"models_per_host": "declared"},
        extra_config={"auth": {"app_keys": ["test-app-key"], "admin_keys": [ADMIN_KEY]}},
    ) as pool:
        fleet = pool.supervisor.fleet
        fleet.provider.offers = [card("o-1")]
        agent = MachineAgent(pool.rentable["market-1"].fake, answers)
        fleet._agent_transport = agent.transport
        fleet.agent_hold_retry_s = 0.01

        async def installed(host):
            if host.agent is None:
                host.agent = hostagent.RentedAgent(url="http://agent-market-1", secret=AGENT_KEY)

        monkeypatch.setattr(fleet, "install_agent", installed)
        control = ServerHandle(create_control_app(pool.supervisor, pool.supervisor.config), pool.loop)
        try:
            with httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"},
                              timeout=10) as http:
                fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
                yield pool, fleet, agent, http
        finally:
            control.stop()


def follow(pool, fleet, http, until, within_s=30.0):
    """Passes until `until` holds for the first machine rented, reading its detail as the Hosts
    screen does after each while it is there: that machine, and every detail read."""
    first, seen = None, []
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        pool.reprobe()
        if first is None and fleet.hosts:
            first = min(fleet.hosts.values(), key=lambda h: h.created_at)
        if first is not None:
            if not first.released:
                answer = http.get(f"/pool/hosts/{first.host_id}")
                if answer.status_code == 200:
                    seen.append(answer.json())
            if until(first):
                return first, seen
        time.sleep(0.05)
    raise AssertionError(f"{[(h.host_id, h.state) for h in fleet.hosts.values()]}; {fleet.last_refusal}; "
                         f"{[e['summary'] for e in pool.supervisor.events.recent(15)]}")


def events_of(pool, host_id, kind):
    return [e["summary"] for e in pool.supervisor.events.recent(200, kind=kind, host_id=host_id)]


def test_while_its_agent_installs_pytorch_nothing_is_held_and_the_machine_is_kept(monkeypatch):
    """Seen live on 2026-12-07: the pool told the agent to install PyTorch and asked it to hold the
    set at once; every model failed for want of a program, and the machine was released a minute
    into an install that would have served. Now nothing is held until the install runs, the
    operator is shown it meanwhile, and then the set is held and served."""
    with renting(monkeypatch, [said(INSTALLING)] * 4 + [said(INSTALLED)]) as (pool, fleet, agent, http):
        host, seen = follow(pool, fleet, http, lambda h: h.state == "ready" or h.released)
        assert not host.released and host.state == "ready", events_of(pool, host.host_id, "released")
        assert not events_of(pool, host.host_id, "prepare_failed")
        assert agent.held_at and all(state == INSTALLED for state in agent.held_at), "held only once it ran"
        asks = [path for path, _ in agent.asked if path.endswith("/engine/version")]
        assert len(asks) >= 5, "asked again on each pass while it installed"
        installing = [s for s in seen if s["engine"].get("installing")]
        assert installing, "the install was never shown"
        assert installing[0]["engine"]["expected"] is True, "an engine's silence while it installs is no fault"
        assert installing[0]["stage_detail"] == ("its agent is installing pytorch 2.15.0.3 — downloading, 3.2 GB; "
                                                 "its models are fetched once it runs")
        with pool.client() as client:
            answer = client.post("/v1/predict", json={"model": "drawing", "inputs": {"prompt": "a boat"}})
        assert answer.status_code == 200, answer.text
        assert answer.headers["X-GPM-Host"] == host.host_id


def test_an_install_that_failed_releases_the_machine_at_once_in_the_agents_words(monkeypatch):
    with renting(monkeypatch, [said(INSTALLING), said(INSTALL_FAILED)]) as (pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.released)
        why = "its agent could not install pytorch: installing PyTorch 2.15.0.3's set failed (ERROR: No matching"
        (released,) = events_of(pool, host.host_id, "released")
        assert why in released, released
        (failed,) = events_of(pool, host.host_id, "prepare_failed")
        assert why in failed and NO_PROGRAM not in failed
        assert agent.held_at == [], "nothing is asked of a machine whose engine will not run"


def no_room(free_gb: str) -> dict:
    """Where the install stands on a machine whose engines' volume is too small, as its agent says it."""
    return {**INSTALL, "error": (
        f"pytorch 2.15.0.3 is not installed: it needs about 12.9 GB on the engines' volume (its wheels and the "
        f"environment they make), which has {free_gb} GB free, and that would leave less than the 10.0 GB this "
        "machine's owner keeps free (min_free_disk_gb)")}


def pass_until(pool, until, within_s=30.0):
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        pool.reprobe()
        if until():
            return
        time.sleep(0.05)
    raise AssertionError(f"{[e['summary'] for e in pool.supervisor.events.recent(15)]}")


def test_machines_failing_the_same_way_stop_the_renting_until_the_operator_acts(monkeypatch):
    """Seen live on 2026-12-08: seven machines rented and released in nine minutes, each agent saying
    its engines' volume was too small, the next rented as the last was released (D304). The second
    machine to fail the same way — its own figures aside — stops the renting for what they were
    rented for: said once, in the machine's words, in the status and the refusal; nothing more is
    rented until the operator acts; the lease extended, it rents again."""
    with renting(monkeypatch, [said(no_room("21.4")), said(no_room("21.3"))]) as (pool, fleet, agent, http):
        fleet.provider.reuse_engine_urls = True

        def stopped():
            return pool.supervisor.events.recent(50, kind="renting_stopped")

        pass_until(pool, lambda: bool(stopped()))
        for _ in range(20):  # passes after it stopped
            pool.reprobe()
        assert fleet.provider.calls.count("create") == 2, "no third machine"
        assert not [h for h in fleet.hosts.values() if not h.released]
        (event,) = stopped()
        assert event["summary"].startswith("renting stopped for the shared pool's machines for drawing: 2 machines in a "
                                           "row failed their preparation the same way, the last saying: its agent "
                                           "could not install pytorch: pytorch 2.15.0.3 is not installed")
        assert "until its lease is extended or another is opened" in event["summary"]
        assert fleet.last_refusal == event["summary"]
        (lease,) = http.get("/pool/status").json()["open_leases"]
        (stop,) = lease["renting_stopped"]
        assert (stop["failures"], stop["profile"], stop["workload"], stop["group"]) == (2, None, None, ["drawing"])
        assert "GB free" in stop["words"] and stop["said"] == event["summary"]

        # The operator acts: the lease extended. The next machine installs, and serves.
        agent.answers, agent.install = [said(INSTALLED)], None
        extended = http.patch(f"/pool/leases/{lease['lease_id']}", json={"max_spend": 3.0, "confirm": 3.0})
        assert extended.status_code == 200, extended.text
        pass_until(pool, lambda: any(h.state == "ready" and not h.released for h in fleet.hosts.values()))
        (resumed,) = pool.supervisor.events.recent(50, kind="renting_resumed")
        assert resumed["summary"].startswith("renting again for the shared pool's machines for drawing: its lease was "
                                             "extended since it stopped")
        assert http.get("/pool/status").json()["open_leases"][0]["renting_stopped"] == []
        assert len(stopped()) == 1, "said once"


@pytest.mark.parametrize(("answer", "why"), [
    (Said(403, {"error": "installs_not_allowed", "detail": "this machine's owner has not set install_engines: true "
                "in the agent's settings (`gpm-agent init --install-engines`); the pool cannot change that"},
          NOT_ALLOWED),
     "its agent may not install its engine: this machine's owner has not set install_engines: true"),
    (said(NOT_ALLOWED), "its agent may not install pytorch: install_engines is not set in its settings"),
], ids=["refused", "said in the answer"])
def test_an_agent_that_may_not_install_releases_the_machine_saying_so(monkeypatch, answer, why):
    with renting(monkeypatch, [answer]) as (pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.released)
        (released,) = events_of(pool, host.host_id, "released")
        assert why in released, released
        assert agent.held_at == []


def test_an_agent_not_listening_yet_is_asked_again_before_anything_is_held(monkeypatch):
    """An agent started a second ago may not be listening (found in review): its first answer lost,
    and its facts not read yet, the ask is made again with the hold's patience — never the set held
    before the agent was asked to install, which fails each model as before."""
    lost = Said(None, None, None)
    with renting(monkeypatch, [lost, lost, said(INSTALLING), said(INSTALLING), said(INSTALLED)]) as (
            pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.state == "ready" or h.released)
        assert not host.released and host.state == "ready", events_of(pool, host.host_id, "released")
        assert agent.held_at and all(state == INSTALLED for state in agent.held_at)


def test_an_agent_silent_for_every_try_mid_install_is_read_from_the_pass_facts(monkeypatch):
    """Every ask of one pass lost — the agent or its tunnel out for those seconds, mid-install
    (found in review) — while the facts read earlier on that pass say the install is in hand: the
    set is not held, and the machine is kept; and the same for a failed install, released in the
    agent's words."""
    lost = Said(None, None, INSTALLING)
    silent = [lost] * Fleet.agent_hold_attempts
    with renting(monkeypatch, [said(INSTALLING), *silent, said(INSTALLED)]) as (pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.state == "ready" or h.released)
        assert not host.released and host.state == "ready", events_of(pool, host.host_id, "released")
        assert agent.held_at and all(state == INSTALLED for state in agent.held_at)
    failed = [Said(None, None, INSTALL_FAILED)] * Fleet.agent_hold_attempts
    with renting(monkeypatch, [said(INSTALLING), *failed]) as (pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.released)
        (released,) = events_of(pool, host.host_id, "released")
        assert "its agent could not install pytorch: installing PyTorch 2.15.0.3's set failed" in released
        assert agent.held_at == []


@pytest.mark.parametrize("answer", [
    Said(500, "Internal Server Error", INSTALLED),
    Said(409, {"error": "foreign_engine", "detail": "something else answers on port 8192"}, INSTALLED),
    Said(None, None, INSTALLED),
], ids=["not JSON", "refused", "lost"])
def test_an_answer_that_says_nothing_is_held_on_as_before(monkeypatch, answer):
    """Nothing read, nothing concluded: the set is asked for on the same pass — after the hold's few
    tries where no answer came — as it was before the pool read the answer. Here the engine runs
    regardless, and the machine serves."""
    with renting(monkeypatch, [answer]) as (pool, fleet, agent, http):
        host, _ = follow(pool, fleet, http, lambda h: h.state == "ready" or h.released)
        assert not host.released and host.state == "ready"
        # One preparation at a time: the version asks before the first hold are its own (a pass's
        # facts and heartbeat may fall between its tries, and are left out).
        asked = [path for path, _ in agent.asked if path.endswith(("/engine/version", "/models"))]
        held = next(i for i, path in enumerate(asked) if path.endswith("/models"))
        assert held == (fleet.agent_hold_attempts if answer.status in (None, 500) else 1), asked[:held + 1]


@pytest.mark.parametrize(("status", "install", "stands", "words"), [
    (200, INSTALLED, "running", "pytorch 2.15.0.3 runs"),
    (200, INSTALLING, "installing", "its agent is installing pytorch 2.15.0.3 — downloading, 3.2 GB"),
    (200, {**INSTALLING, "working": {"step": "downloading", "version": "2.15.0.3", "done": 1_600_000_000,
                                     "total": 3_200_000_000}},
     "installing", "its agent is installing pytorch 2.15.0.3 — downloading, 1.6 of 3.2 GB"),
    (200, {**INSTALL, "working": {"step": "resolving", "version": "latest", "done": 0, "total": None}},
     "installing", "its agent is installing pytorch — resolving"),
    (200, {**INSTALL_FAILED, "working": {"step": "downloading", "version": "2.15.0.3", "done": 0, "total": None}},
     "installing", "its agent is installing pytorch 2.15.0.3 — downloading"),
    (200, INSTALL, "installing", "its agent is about to install pytorch"),
    (200, INSTALL_FAILED, "failed", "its agent could not install pytorch: installing PyTorch 2.15.0.3's set failed"),
    (200, {**INSTALLED, "error": "a notice"}, "running", "pytorch 2.15.0.3 runs"),
    (200, NOT_ALLOWED, "failed", "its agent may not install pytorch"),
    (403, {"error": "installs_not_allowed", "detail": "not set"}, "failed", "its agent may not install its engine: not set"),
    (403, {"error": "forbidden"}, "unknown", ""),
    (502, None, "unknown", ""),
    (200, None, "unknown", ""),
    (200, {}, "unknown", ""),
    (200, {**INSTALLING, "allowed": 1}, "unknown", ""),
    (200, {**INSTALLING, "working": "downloading"}, "unknown", ""),
    (200, {**INSTALLED, "running": 2}, "unknown", ""),
])
def test_where_an_install_stands_is_read_from_the_agents_words_alone(status, install, stands, words):
    from gpm_server.supervisor import agents

    said_now = agents.install_stands(status, install)
    assert said_now[0] == stands
    assert said_now[1].startswith(words), said_now[1]
