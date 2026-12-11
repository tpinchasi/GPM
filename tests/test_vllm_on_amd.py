"""vLLM rented on AMD's cards, from its own ROCm image (D332).

vLLM publishes its build for AMD's cards in a repository of its own, under the same release tags:
`vllm/vllm-openai:v0.33.0` for NVIDIA's, `vllm/vllm-openai-rocm:v0.33.0` for AMD's. A machine of
AMD's is searched for only where the operator's list leaves `rocm` alone (D309); it starts from
that repository's release, followed as a line of its own and judged by AMD's machines alone (D316);
it is held to one card, since the launcher pins copies to NVIDIA's cards alone; and it is published
as `rocm-vllm`. What vLLM's ROCm build cannot be told to do is refused when the file loads: an
image pinned, a build that needs the audio extra, a split across cards. On a machine its owner
gives the agent, vLLM's ROCm build is not installed — it cannot be locked into a set — and the
agent says so; a launch on AMD's card sizes each model's share by the card's memory the kernel
states, as on NVIDIA's.

The fake provider, the fake registry and files laid out as the kernel lays them out only: nothing
here spends money, pulls an image or needs a card.
"""

from __future__ import annotations

import asyncio
import sys
import time

import httpx
import pytest
import test_rented_maker_match
from gpm_agent import facts as agent_facts
from gpm_agent import vllm_launch
from gpm_server import engine_images
from gpm_server.config import (
    PoolConfig,
    engine_accelerators,
    engine_platform_image,
    platform_image_apart,
    platform_image_repository,
    platform_image_suffix,
)
from gpm_server.db import Database
from gpm_server.engine_images import newest
from gpm_server.engines import get_engine
from gpm_server.engines.vllm import VllmEngine
from gpm_server.ledger import EventLog
from gpm_server.supervisor import Supervisor
from gpm_server.workload_store import Group, Workload
from test_engine_images import registry, tags, tracker
from test_rented_maker_match import ADMIN_KEY, BUILDS, MODEL, card, config, mixed, open_lease

# The maker tests' fixture: a fleet on the fake provider.
make_fleet = test_rented_maker_match.make_fleet

SHIPPED = VllmEngine.default_image
ROCM_SHIPPED = "vllm/vllm-openai-rocm:" + SHIPPED.rsplit(":", 1)[1]
ON_AMD = {"accelerators": ["rocm"]}
TAG = BUILDS["vllm"]["tag"]
NVIDIA_LINE, ROCM_LINE = engine_images.TRACKS["vllm"][0], engine_images.platform_track("vllm", "rocm")
PINNED_IMAGE = engine_images.PINNED["vllm"][0].image
MIB = 1024 * 1024


# --- the image ---


def test_vllm_names_its_rocm_image_in_a_repository_of_its_own_under_the_same_release():
    vllm = get_engine("vllm")
    assert engine_accelerators(vllm) == ("cuda", "rocm"), "NVIDIA's first: the platform searched by default"
    assert platform_image_suffix(vllm, "rocm") == "" and platform_image_repository(vllm, "rocm") == "vllm/vllm-openai-rocm"
    assert platform_image_apart(vllm, "rocm") and not platform_image_apart(vllm, "cuda")
    assert platform_image_repository(vllm, "cuda") is None, "the first platform's image is the engine's own"
    assert engine_platform_image(vllm, SHIPPED, "rocm") == ROCM_SHIPPED == "vllm/vllm-openai-rocm:v0.33.0"
    assert engine_platform_image(vllm, SHIPPED, "cuda") == SHIPPED
    assert engine_platform_image(vllm, "vllm/vllm-openai@sha256:" + "a" * 64, "rocm") is None, \
        "an image named by its digest has no release to look up in the other repository"
    assert engine_platform_image(vllm, "vastai/vllm:v0.29.0-cuda-12.9", "rocm") is None, \
        "another publisher's tags are not the ROCm repository's"
    assert engine_images.platform_track("vllm", "rocm").repo == VllmEngine.image_repository["rocm"], \
        "the tracker follows the repository the engine names"


def test_the_rocm_line_takes_vllms_plain_release_tags_from_its_own_repository():
    """`vX.Y.Z` is the release on vLLM's default ROCm; `-rocm72`, `-base` and candidates are not it."""
    assert (ROCM_LINE.key, ROCM_LINE.repo, ROCM_LINE.platform, ROCM_LINE.min_driver) == (
        "vllm-rocm", "vllm/vllm-openai-rocm", "rocm", None), "never matched to NVIDIA's driver numbers"
    listed = tags("latest", "nightly", "v0.34.0-rocm72", "v0.34.0-rocm100", "v0.34.0-base", "v0.35.0rc1", "v0.33.0",
                  "v0.34.0")
    assert newest(listed, ROCM_LINE)[0] == "v0.34.0"
    assert newest(tags("v0.35.0", arch="arm64") + tags("v0.34.0"), ROCM_LINE)[0] == "v0.34.0", "x86-64 builds only"
    assert engine_images.first_platform_tracks("vllm") == engine_images.TRACKS["vllm"][:1], \
        "NVIDIA's machines are matched by driver to their own line (and the pinned one), never to AMD's"
    assert engine_images.platform_track("ollama", "rocm") is None, "Ollama's ROCm image is a suffix of its own line"


def test_the_rocm_line_is_followed_only_where_a_search_may_rent_amds_cards(tmp_path):
    assert config("vllm").rented_platforms_apart() == ()
    # A list naming both searches AMD's where no NVIDIA machine passes (D328): its line is followed.
    assert config("vllm", policy={"accelerators": ["rocm", "cuda"]}).rented_platforms_apart() == ("rocm",)
    assert config("vllm", policy=ON_AMD).rented_platforms_apart() == ("rocm",)
    assert config("vllm", capabilities=["rocm"]).rented_platforms_apart() == ("rocm",)
    assert config("vllm", search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **ON_AMD}}) \
        .rented_platforms_apart() == ("rocm",)
    assert config("vllm", policy=ON_AMD).rented_image_suffixes() == (), "no suffix: a repository of its own"

    fetch, calls = registry({"vllm/vllm-openai": tags("v0.34.0", "v0.34.0-cu129"),
                             "vllm/vllm-openai-rocm": tags("v0.33.0", "v0.34.0-rocm72")})
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["vllm"]))
        assert not any("vllm-openai-rocm" in url for url in calls), "a pool that never rents AMD's never asks"
        assert images.platform_image("vllm", "", "rocm") is None
        assert images.view("vllm")[0]["platforms"] == []
        assert not images.due(["vllm"])
        amd = {"vllm": ("rocm",)}
        assert images.due(["vllm"], platforms=amd), "asked at once once a search may rent AMD's machines"
        asyncio.run(images.refresh(["vllm"], platforms=amd))
        assert any("vllm-openai-rocm" in url for url in calls)
        assert not images.due(["vllm"], platforms=amd)
        assert images.platform_image("vllm", "", "rocm") == ("vllm/vllm-openai-rocm:v0.33.0",
                                                             "vLLM's own ROCm image — new, on trial")
        assert [i[0] for i in images.images("vllm", [])] == ["vllm/vllm-openai:v0.34.0", PINNED_IMAGE], \
            "NVIDIA's machines are matched to their own lines alone"
        (said,) = [e for e in EventLog(db).recent(20) if e["kind"] == "engine_image_new"
                   and e["numbers"]["platform"] == "rocm"]
        assert said["summary"] == ("rented rocm hosts of vllm now start from vllm/vllm-openai-rocm:v0.33.0; on trial "
                                   "until a rocm host started from it serves; cuda hosts start from "
                                   "vllm/vllm-openai:v0.34.0")
        assert said["numbers"]["line"] == "vllm-rocm"

        # No search for AMD's any more: kept, neither asked about nor shown, until one is again.
        asked = len(calls)
        images.state[NVIDIA_LINE.key]["checked_at"] = 0
        asyncio.run(images.refresh(["vllm"]))
        assert not any("vllm-openai-rocm" in url for url in calls[asked:])
        assert images.state[ROCM_LINE.key]["followed"] is False and images.state[ROCM_LINE.key]["tag"] == "v0.33.0"
        assert images.view("vllm")[0]["platforms"] == []
        assert images.due(["vllm"], platforms=amd)
    finally:
        db.close()


def test_the_status_shows_amds_line_under_nvidias_with_the_image_its_machines_start_from(tmp_path):
    fetch, _ = registry({})
    images, db = tracker(tmp_path, fetch)
    try:
        images.line(NVIDIA_LINE).update(tag="v0.35.0", proven=True)
        (first,) = images.view("vllm", shipped=SHIPPED, platforms=("rocm",))
        (amd,) = first["platforms"]
        assert (amd["platform"], amd["suffix"], amd["repo"], amd["image"], amd["shipped"], amd["same_release"]) == (
            "rocm", "", "vllm/vllm-openai-rocm", None, ROCM_SHIPPED, False)
        images.line(ROCM_LINE).update(tag="v0.35.0", previous="v0.34.0", dropped=["v0.35.1"])
        (amd,) = images.view("vllm", shipped=SHIPPED, platforms=("rocm",))[0]["platforms"]
        assert (amd["image"], amd["previous"], amd["on_trial"], amd["dropped"], amd["same_release"]) == (
            "vllm/vllm-openai-rocm:v0.35.0", "vllm/vllm-openai-rocm:v0.34.0", True, ["v0.35.1"], True)
        assert images.view("vllm", shipped=SHIPPED, platforms=("rocm",))[0]["platform_images"] == [
            "vllm/vllm-openai-rocm:v0.35.0"]
    finally:
        db.close()


def test_a_repository_that_cannot_be_asked_holds_back_its_own_lines_alone(tmp_path):
    """Neither maker's line waits on the other's: NVIDIA's take their new release while AMD's
    repository does not answer, which is said and asked again after `RETRY_S`."""
    fetch, calls = registry({"vllm/vllm-openai": tags("v0.34.0", "v0.34.0-cu129")})  # the ROCm one is not there
    images, db = tracker(tmp_path, fetch)
    amd = {"vllm": ("rocm",)}
    try:
        asyncio.run(images.refresh(["vllm"], platforms=amd))
        assert [i[0] for i in images.images("vllm", [])] == ["vllm/vllm-openai:v0.34.0", PINNED_IMAGE]
        assert images.platform_image("vllm", "", "rocm") is None, "AMD's machines keep the shipped version's"
        assert images.problem == ("the registry could not be asked about vllm/vllm-openai-rocm (KeyError); "
                                  "the images in use are kept")
        assert not images.due(["vllm"], platforms=amd), "asked again after RETRY_S, not at once"
        images._next_try = 0
        assert images.due(["vllm"], platforms=amd), "and then, though NVIDIA's lines were just asked"
    finally:
        db.close()


@pytest.mark.parametrize("policy, said", [({}, ()), (ON_AMD, ("rocm",))])
async def test_the_supervisor_asks_the_registry_for_the_platforms_its_file_searches_for(tmp_path, policy, said):
    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("vllm", policy=policy), database)
        asked = []

        async def refresh(engines, also=None, platforms=None):
            asked.append((engines, also, platforms))

        supervisor.fleet.image_tracker.refresh = refresh
        supervisor._refresh_images()
        await supervisor._image_refresh
        assert asked == [(["vllm"], {"vllm": ()}, {"vllm": said})]
    finally:
        database.close()


# --- the machine rented ---


async def test_an_amd_machine_for_vllm_starts_from_amds_own_line_else_the_shipped_versions_rocm_image(make_fleet):
    fleet = make_fleet(config("vllm", policy=ON_AMD), [*mixed(), card("amd2", "rocm", gpus=2, min_bid_hourly=0.01)])
    shipped = (ROCM_SHIPPED, f"the engine's rocm image of {SHIPPED} — the shipped version's, until a release is "
                             "followed for rocm machines")
    assert fleet.image_for(card("amd", "rocm"), [TAG]) == shipped
    # NVIDIA's line moving moves nothing of AMD's (D316).
    fleet.image_tracker.line(NVIDIA_LINE).update(tag="v0.35.0", proven=True)
    assert fleet.image_for(card("amd", "rocm"), [TAG]) == shipped
    fleet.image_tracker.line(ROCM_LINE).update(tag="v0.34.0", proven=True, followed=True)
    assert fleet.image_for(card("amd", "rocm"), [TAG]) == (
        "vllm/vllm-openai-rocm:v0.34.0", "the engine's newest release, its rocm image — vLLM's own ROCm image")

    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.offer.offer_id, host.platform, host.image) == ("amd", "rocm", "vllm/vllm-openai-rocm:v0.34.0"), \
        "one card: the cheaper machine of two would pay for a card the launcher never uses"
    (started,) = fleet.provider.instances.values()
    assert started.spec.image == "vllm/vllm-openai-rocm:v0.34.0", "the machine is created from it"
    query = fleet.provider.queries[-1]
    assert (query.accelerators, query.max_gpus) == (("rocm",), 1), "the market asked for one AMD card"

    # NVIDIA's machines, searched as before, are not held to one card and keep their own line.
    nvidia = make_fleet(config("vllm"), mixed())
    nvidia.image_tracker.line(NVIDIA_LINE).update(tag="v0.35.0", proven=True)
    assert nvidia.policy_for([MODEL]).max_gpus is None
    assert nvidia.image_for(card("nvidia"), [TAG])[0] == "vllm/vllm-openai:v0.35.0"


async def test_amds_next_vllm_machine_starts_from_the_last_good_rocm_release_after_two_fail_on_a_new_one(make_fleet):
    """A new release of AMD's line that two AMD hosts never answered on is dropped for AMD's
    machines: the next one starts from the last release that served there, while NVIDIA's machines
    keep the new release, on trial for them (D316)."""
    fleet = make_fleet(config("vllm", policy=ON_AMD), mixed())
    fleet.image_tracker.line(NVIDIA_LINE).update(tag="v0.35.0")
    fleet.image_tracker.line(ROCM_LINE).update(tag="v0.35.0", previous="v0.34.0", last_proven="v0.34.0",
                                               followed=True)
    first = await fleet.rent_one(open_lease(fleet), [])
    assert first.image == "vllm/vllm-openai-rocm:v0.35.0"
    fleet.image_tracker.outcome("vllm/vllm-openai:v0.35.0", served=True)  # NVIDIA's serving proves nothing of AMD's
    for _ in range(engine_images.FAILURES_TO_DROP):
        fleet.image_tracker.outcome(first.image, served=False)  # as a host given up never having answered
    assert fleet.image_for(card("amd", "rocm"), [TAG]) == (
        "vllm/vllm-openai-rocm:v0.34.0", "the engine's newest release, its rocm image — vLLM's own ROCm image")
    assert fleet.image_tracker.images("vllm", [])[0][0] == "vllm/vllm-openai:v0.35.0", "NVIDIA's line untouched"
    (dropped,) = [e for e in fleet.events.recent(20) if e["kind"] == "engine_image_dropped"]
    assert dropped["summary"] == (
        f"vllm/vllm-openai-rocm:v0.35.0: {engine_images.FAILURES_TO_DROP} rocm hosts started from it never answered, "
        "so rented rocm hosts go back to vllm/vllm-openai-rocm:v0.34.0; it is not taken again for them on its own; "
        "cuda hosts start from vllm/vllm-openai:v0.35.0")


async def test_an_amd_machine_for_vllm_is_published_as_rocm_vllm(tmp_path):
    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("vllm", policy=ON_AMD), database)
        supervisor.fleet.provider_for("fake").offers = mixed()
        host = await supervisor.fleet.rent_one(open_lease(supervisor.fleet), [])
        assert (host.offer.offer_id, host.platform) == ("amd", "rocm")
        assert supervisor.fleet.capabilities_of(host) == {"rocm"}
        host.dial_url = "http://127.0.0.1:1"
        supervisor._publish_rented()
        (row,) = [r for r in supervisor.table.all() if r.host_id == host.host_id]
        assert tuple(row.capabilities) == ("rocm",)
        assert [tuple(v)[:2] for v in row.variants[MODEL]] == [(TAG, "rocm-vllm")]
    finally:
        database.close()


async def test_the_status_says_amds_vllm_line_where_a_search_may_rent_amds_cards(tmp_path):
    from gpm_server.supervisor.control import create_control_app

    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("vllm", policy=ON_AMD), database)
        supervisor.fleet.image_tracker.line(NVIDIA_LINE).update(tag="v0.35.0", proven=True)
        app = create_control_app(supervisor, supervisor.config)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pool") as client:
            status = (await client.get("/pool/status", headers={"Authorization": f"Bearer {ADMIN_KEY}"})).json()
        (first,) = status["renting"]["images"]["lines"]
        (amd,) = first["platforms"]
        assert (amd["platform"], amd["repo"], amd["image"], amd["shipped"]) == (
            "rocm", "vllm/vllm-openai-rocm", None, ROCM_SHIPPED)
        (held,) = status["renting"]["images"]["pinned_lines"]
        assert (held["image"], held["min_driver"]) == (PINNED_IMAGE, "550"), "the pinned CUDA 12.9 line beside it"
    finally:
        database.close()


# --- what the file may not ask of AMD's machines ---


def test_a_pinned_vllm_image_is_refused_where_machines_are_searched_for_on_amds_cards():
    """A pinned image says no platform, and is taken for the engine's first (D303 (4))."""
    with pytest.raises(ValueError, match=r"machines for the vllm engine are searched for on rocm "
                                         r"\(rented.offer_policy.accelerators\), and rented pins vllm/vllm-openai:v0.33.0"):
        config("vllm", policy=ON_AMD, image=SHIPPED)
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.capabilities\), and rented pins"):
        config("vllm", capabilities=["rocm"], images=[{"image": "example/vllm:new", "min_driver": "580"}])
    assert config("vllm", policy=ON_AMD, image="latest").rented_platforms_apart() == ("rocm",)
    assert config("vllm", image=SHIPPED).rented_platforms_apart() == (), "NVIDIA's machines: as before"


def test_speech_on_vllm_is_refused_where_machines_are_searched_for_on_amds_cards():
    """Speech needs vLLM's audio extra, which only an image pinned with it says it carries (D146);
    no image pinned starts on AMD's cards, and vLLM's own ROCm image is not known to carry it."""
    speech = {MODEL: {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"]}]}}
    refused = (r"machines for the vllm engine are searched for on rocm \(rented.offer_policy.accelerators\), and "
               r"they may hold 'chat', which vllm serves only from an image carrying \['audio-decoding'\] "
               r"\(D146\): the engine's own rocm image is not known to carry it")
    with pytest.raises(ValueError, match=refused):
        config("vllm", catalog=speech, policy=ON_AMD)
    with pytest.raises(ValueError, match=refused):
        config("vllm", catalog=speech, policy=ON_AMD,
               images=[{"image": SHIPPED, "min_driver": "580", "capabilities": ["audio-decoding"]}])
    assert config("vllm", catalog=speech,
                  images=[{"image": SHIPPED, "min_driver": "580", "capabilities": ["audio-decoding"]}]), \
        "on NVIDIA's machines, as before"


def test_speech_in_a_profile_only_workloads_rent_is_refused_on_amds_cards_too():
    """A workload may rent a machine as any profile (D211), rented by the pool or not."""
    def pool(policy):
        return PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chat", "speech"], "models_per_host": "declared"},
            "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"chat": {"variants": [{"tag": "chat:7b", "size_gb": 5.0}]},
                        "speech": {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"],
                                                 "size_gb": 3.0}]}},
            "hosts": [{"id": "box", "kind": "local", "workers": 1, "models": ["speech"], "engine": "vllm",
                       "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            "rented": {"provider": "fake", "engine": "ollama", "workers": 1,
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **policy},
                       "model_profiles": {"chat": {"chat": "chat:7b"}, "speech": {"speech": "org/Whisper-v3"}},
                       "rent_profiles": ["chat"]},
        })

    assert pool({}).rented.rent_profiles == ["chat"]
    with pytest.raises(ValueError, match=r"machines of rented.model_profiles.speech \(the vllm engine\) are searched "
                                         r"for on rocm \(rented.offer_policy.accelerators\), and they may hold "
                                         r"'speech', which vllm serves only from an image carrying"):
        pool(ON_AMD)


def split(**rented):
    """A pool of profiles whose `chat-fp8` profile is split across two cards (D114)."""
    import test_model_profiles

    return test_model_profiles.config(rent=("chat-fp8",), image="latest", split_across_cards={"chat-fp8": 2},
                                      **rented)


def test_a_split_or_a_group_of_cards_is_refused_where_vllms_machines_are_searched_for_on_amds_cards():
    said = (r"are searched for on rocm \(rented.offer_policy.accelerators\), and there a "
            r"machine runs one copy of each model, on one card: its start places copies on cuda cards alone "
            r"\(D332\)")
    with pytest.raises(ValueError, match=r"machines of rented.model_profiles.chat-fp8 \(the vllm engine\) " + said
                       + r" — rented.split_across_cards.chat-fp8 is 2; remove the split, or search for cuda machines"):
        split(offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 0.6, **ON_AMD})
    with pytest.raises(ValueError, match=r"machines for the vllm engine " + said
                       + r" — rented.offer_policy.gpus_multiple_of is 2"):
        config("vllm", policy={**ON_AMD, "gpus_multiple_of": 2})
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.search_profiles.amd.accelerators\), and there"):
        config("vllm", search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **ON_AMD,
                                                "gpus_multiple_of": 2}})
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.capabilities\), and there .* — "
                                         r"rented.offer_policy.gpus_multiple_of is 2"):
        config("vllm", capabilities=["rocm"], policy={"gpus_multiple_of": 2})
    assert split().rented.split_across_cards == {"chat-fp8": 2}, "NVIDIA's machines split as before (D114)"
    assert config("vllm", policy={"gpus_multiple_of": 2}).rented.offer_policy.gpus_multiple_of == 2


def test_where_amds_cards_are_searched_only_after_nvidias_what_they_cannot_hold_is_not_searched_there(make_fleet):
    """A list naming both platforms searches AMD's in the same pass where no NVIDIA machine passes
    (D328). A machine AMD's could not serve — speech, a split, a group of cards, a pinned image — is
    not refused at load for it: AMD's is not searched for that machine, and the plan says why."""
    both = {"accelerators": ["cuda", "rocm"]}
    assert make_fleet(config("vllm", policy=both), mixed()).platforms_searched([MODEL]) == (["cuda", "rocm"], {})
    speech = {MODEL: {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"],
                                    "size_gb": 3.0}]}}
    fleet = make_fleet(config("vllm", catalog=speech, policy=both,
                              images=[{"image": SHIPPED, "min_driver": "580", "capabilities": ["audio-decoding"]}]),
                       mixed())
    platforms, skipped = fleet.platforms_searched([MODEL])
    assert platforms == ["cuda"]
    assert skipped["rocm"] == ("a build of chat needs audio-decoding of its image (D146), and vllm's own rocm image "
                               "is not known to carry it")
    fleet = make_fleet(config("vllm", policy={**both, "gpus_multiple_of": 2}), mixed())
    assert fleet.platforms_searched([MODEL])[1]["rocm"] == (
        "a rocm machine for vllm runs one copy of each model on one card (D332), and the search asks for cards "
        "in groups of 2")
    assert "each copy is split across 2 cards" in fleet.platforms_searched([MODEL], cards_per_copy=2)[1]["rocm"]
    pinned = make_fleet(config("vllm", policy=both, image=SHIPPED), mixed()).platforms_searched([MODEL])
    assert pinned[0] == ["cuda"] and "the image pinned for vllm says no platform" in pinned[1]["rocm"]
    assert split(offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 0.6, **both}), "loads: AMD's is never first"


async def test_a_workload_group_split_across_cards_is_not_searched_for_on_amds_cards_alone(make_fleet):
    """A workload's group carries its own split (D114), which the file's checks never see: where
    AMD's cards are the only platform left, its search, its refusal and its plan all count the
    group's cards, so nothing is searched and the rental says why rather than failing its pass."""
    tag = BUILDS["vllm"]["tag"]
    fleet = make_fleet(config("vllm", policy=ON_AMD), mixed())
    platforms, skipped = fleet.platforms_searched([MODEL], {MODEL: tag}, cards_per_copy=2)
    assert platforms == [] and "each copy is split across 2 cards" in skipped["rocm"]
    refusal = fleet.no_platform_refusal([MODEL], {MODEL: tag}, cards_per_copy=2)
    assert refusal is not None and "rocm is not searched: a rocm machine for vllm runs one copy" in refusal
    assert fleet.no_platform_refusal([MODEL], {MODEL: tag}) is None, "one card a copy: searched on rocm"
    assert fleet.policy_for([MODEL], {MODEL: tag}, cards_per_copy=2).accelerators == [], \
        "the workload plan prices no rocm machine for the split group"

    lease = open_lease(fleet)
    now = time.time()
    group = Group(models=(MODEL,), builds={MODEL: tag}, hosts_at_start=1, workers_per_host=1, cards_per_copy=2)
    fleet.workloads = {"w": Workload(
        name="w", model=MODEL, builds={MODEL: tag}, latency_s=5.0, parallel=1, kind="both", lease_id=lease.lease_id,
        state="preparing", workers_per_host=1, hosts_at_start=1, plan={"cards_per_copy": 2}, created_at=now,
        updated_at=now, groups=(group,))}
    reasons: list[str] = []
    assert await fleet.rent_one(lease, reasons, workload="w", group=group.key) is None
    assert fleet.provider.queries == [], "no market asked"
    assert "each copy is split across 2 cards" in fleet.last_refusal


def test_an_engine_whose_image_tag_for_a_platform_cannot_be_read_is_refused(monkeypatch):
    monkeypatch.setattr(VllmEngine, "image_tag_suffix", {"rocm": 5}, raising=False)
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.offer_policy.accelerators\), and the vllm "
                                         r"engine names no image tag for rocm it can be read by"):
        config("vllm", policy=ON_AMD)


def test_an_engine_is_held_to_one_card_only_on_the_platforms_it_names(make_fleet, monkeypatch):
    """Only the platforms an engine names (`single_card_platforms`) hold its machines to one card."""
    fleet = make_fleet(config("vllm", policy=ON_AMD), mixed())
    assert fleet.policy_for([MODEL]).max_gpus == 1
    assert make_fleet(config("vllm", policy={**ON_AMD, "max_gpus": 4}), mixed()).policy_for([MODEL]).max_gpus == 1, \
        "whatever the operator allowed"
    monkeypatch.setattr(VllmEngine, "single_card_platforms", ())
    assert make_fleet(config("vllm", policy=ON_AMD), mixed()).policy_for([MODEL]).max_gpus is None
    assert split(offer_policy={"min_disk_gb": 20, "max_all_in_hourly": 0.6, **ON_AMD})


# --- on the machine: the agent ---


kernel_file_names = pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")


@kernel_file_names
def test_the_launcher_sizes_each_models_share_by_an_amd_cards_memory_as_by_an_nvidia_ones(tmp_path):
    from test_agent_amd_cards import MI300X, RX_7900_XTX, KernelFiles, machine

    kernel = KernelFiles(tmp_path / "machine")
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:c1:00.0", **MI300X)
    kernel.device("0000:c2:00.0", given=False, **MI300X)  # on the machine, not given to this container
    probes, asked = machine(kernel)
    cards = agent_facts.amd_cards_given(probes)
    assert [(c["pci_address"], c["memory_bytes"]) for c in cards] == [
        ("0000:03:00.0", RX_7900_XTX["total"]), ("0000:c1:00.0", MI300X["total"])]
    assert asked == [], "no tool is asked: the kernel's files alone"

    def no_nvidia(*_, **__):
        raise FileNotFoundError("nvidia-smi")

    amd = [c["memory_bytes"] for c in cards]
    assert vllm_launch.card_memory_bytes(run=no_nvidia, amd=lambda: amd) == RX_7900_XTX["total"], "the smallest card"
    assert vllm_launch.card_memory_bytes(run=no_nvidia, amd=lambda: []) is None, "neither says: unknown, never guessed"

    class Answered:
        stdout = "81559\n"

    assert vllm_launch.card_memory_bytes(run=lambda *_, **__: Answered(), amd=lambda: amd) == 81559 * MIB, \
        "NVIDIA's driver first, where it answers"

    # A start on the AMD card: each model's share planned by the card's memory, as on NVIDIA's —
    # and a set too large for it refused with the arithmetic, before anything starts.
    from test_vllm_launch import BIG, EMBED, Processes, downloaded

    models = tmp_path / "models"
    downloaded(models, BIG, 16 * 10**9 // 1000)
    downloaded(models, EMBED, 10**6)
    processes = Processes()
    started = processes.launch(models, proxy=True,
                               probe_card=lambda: vllm_launch.card_memory_bytes(run=no_nvidia, amd=lambda: amd[:1]))
    assert started.plan["card_bytes"] == RX_7900_XTX["total"] and started.refused is None
    sizes = [started.plan["models"][e["model"]]["weights_bytes"] for e in started.engines]
    shares = [e["memory_share"] for e in started.engines]
    assert shares == vllm_launch.memory_plan(sizes, RX_7900_XTX["total"])[0]
    assert shares != vllm_launch.memory_shares(sizes), "not the guess kept for a card of unknown size"
    tight = vllm_launch.memory_plan([24 * 10**9], RX_7900_XTX["total"])
    assert tight[0] == [] and "this card gives 23.2 GB" in tight[1]


@kernel_file_names
def test_an_amd_card_beside_anything_of_nvidias_is_not_the_card_vllm_runs_on(tmp_path, monkeypatch):
    """A processor's own AMD graphics beside an NVIDIA card whose `nvidia-smi` did not answer —
    at boot, or with its driver missing — sizes nothing and is not said to be the machine's cards."""
    from gpm_agent import vllm_install
    from test_agent_amd_cards import PROCESSOR_GRAPHICS, KernelFiles, machine

    kernel = KernelFiles(tmp_path / "machine")
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    probes, _ = machine(kernel)
    assert not agent_facts.nvidia_here(probes)
    kernel.device("0000:01:00.0", vendor="0x10de", device="0x2684", kind="0x030000", driver=None)  # no driver holds it
    assert agent_facts.nvidia_here(probes), "an NVIDIA card on the bus, whichever driver holds it, or none"
    assert [c["pci_address"] for c in agent_facts.amd_cards_given(probes)] == ["0000:c5:00.0"]
    no_card = KernelFiles(tmp_path / "other")
    driver_only = agent_facts.Probes(
        system=lambda: "Linux", sysfs=str(no_card.root), dev=str(no_card.dev),
        read=lambda path: "NVRM version: 580.95.05" if path == agent_facts.NVIDIA_DRIVER_FILE else None)
    assert agent_facts.nvidia_here(driver_only), "or the NVIDIA driver's own file"

    # The launcher sizes nothing by such a card, and the installer says nothing of AMD's there.
    monkeypatch.setattr(agent_facts, "amd_cards_given", lambda probes: [{"kind": "rocm", "memory_bytes": 512 * MIB}])
    monkeypatch.setattr(agent_facts, "nvidia_here", lambda probes: True)
    assert vllm_launch.amd_card_memory() == []
    assert vllm_install.amd_cards_alone() == [] and vllm_install.nvidia_here()
    monkeypatch.setattr(agent_facts, "nvidia_here", lambda probes: False)
    assert vllm_launch.amd_card_memory() == [512 * MIB]
    assert vllm_install.amd_cards_alone() == [{"kind": "rocm", "memory_bytes": 512 * MIB}]
