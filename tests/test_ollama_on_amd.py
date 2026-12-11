"""Ollama rented on AMD's cards, from its own ROCm image (D309).

Ollama runs on either maker's cards, from one release built twice: `ollama/ollama:<version>` for
NVIDIA's, `ollama/ollama:<version>-rocm` for AMD's. A machine of AMD's is searched for only where
the operator's list leaves `rocm` alone; it starts from the same version NVIDIA's machines start
from; its driver is held to AMD's own floor, never NVIDIA's numbers; it is one server, never one
per card; and it is published as `rocm-ollama`. vLLM runs there too, from its own repository's image
(tests/test_vllm_on_amd.py, D332); every other engine is still refused on AMD's cards.

The fake provider and fake engines only; nothing here spends money or needs a card.
"""

import dataclasses

import httpx
import pytest
from gpm_server import engine_images
from gpm_server.config import (
    OfferPolicy,
    PoolConfig,
    engine_accelerators,
    engine_platform_image,
    platform_image_apart,
    platform_image_repository,
    platform_image_suffix,
)
from gpm_server.db import Database
from gpm_server.engines import get_engine
from gpm_server.engines.base import available_engines
from gpm_server.engines.ollama import OllamaEngine
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.strategies import reject_reasons
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.renting import Fleet
from test_rented_maker_match import BUILDS, MODEL, card, config, mixed, open_lease

SHIPPED = OllamaEngine.default_image
ON_AMD = {"accelerators": ["rocm"]}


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


# --- the image ---


def test_ollama_names_its_rocm_image_as_the_same_release_with_rocm_added():
    ollama = get_engine("ollama")
    assert engine_accelerators(ollama) == ("cuda", "rocm"), "NVIDIA's first: the platform searched by default"
    assert platform_image_suffix(ollama, "cuda") == "" and platform_image_suffix(ollama, "rocm") == "-rocm"
    assert engine_platform_image(ollama, "ollama/ollama:0.40.15", "rocm") == "ollama/ollama:0.40.15-rocm"
    assert engine_platform_image(ollama, "ollama/ollama:0.40.15", "cuda") == "ollama/ollama:0.40.15"
    assert engine_platform_image(ollama, "ollama/ollama@sha256:" + "a" * 64, "rocm") is None, \
        "an image named by its digest has no tag to add to"
    assert engine_platform_image(get_engine("container"), "example/app:1", "rocm") is None, \
        "an engine that does not run on a platform has no image for it"
    assert engine_platform_image(get_engine("onnx"), "example/onnx:1", "rocm") == "example/onnx:1", \
        "the same plain image on AMD's cards: the agent installs AMD's runtime as wheels (D335, D336)"


@pytest.mark.parametrize("engine", sorted(available_engines()))
def test_only_ollama_and_vllm_of_the_shipped_engines_name_an_image_apart_for_another_platform(engine):
    """Ollama by a suffix to the same release's tag (D309); vLLM by a repository of its own, under
    the same release's tag (D332). The engines the agent installs from locked sets run on AMD's
    cards from the same image (D335, D336)."""
    found = get_engine(engine)
    said = {p: (platform_image_suffix(found, p), platform_image_repository(found, p))
            for p in engine_accelerators(found)[1:]}
    assert said == {"ollama": {"rocm": ("-rocm", None)}, "vllm": {"rocm": ("", "vllm/vllm-openai-rocm")},
                    "onnx": {"rocm": ("", None)}, "pytorch": {"rocm": ("", None)}}.get(engine, {})
    assert all(platform_image_apart(found, p) == (engine in ("ollama", "vllm")) for p in said)


async def test_an_engine_of_two_platforms_naming_no_image_apart_runs_its_images_on_both(monkeypatch, make_fleet):
    """D303 let a plug-in engine say it runs on two platforms with one image: it still does — its
    images, a pinned one included, start on either, and its release is followed as before."""
    from gpm_server.engines.vllm import VllmEngine

    monkeypatch.setattr(VllmEngine, "image_repository", {})
    monkeypatch.setattr(VllmEngine, "single_card_platforms", ())
    pinned = "vastai/vllm:v0.29.0-cuda-12.9"
    cfg = config("vllm", capabilities=["rocm"], image=pinned)
    assert cfg.rented_accelerators("vllm") == ("rocm",) and cfg.rented_image_suffixes("vllm") == ()
    assert cfg.rented_platforms_apart("vllm") == ()
    fleet = make_fleet(cfg, mixed())
    assert fleet.image_for(card("amd", "rocm"), ["org/Chat-7B"]) == (pinned, "the pool's only image")


async def test_an_amd_machine_starts_from_the_release_followed_for_amds_machines_built_for_rocm(make_fleet):
    fleet = make_fleet(config("ollama", policy=ON_AMD), mixed())
    shipped = (f"{SHIPPED}-rocm", f"the engine's rocm image of {SHIPPED} — the shipped version's, until a release is "
                                  "followed for rocm machines")
    assert fleet.image_for(card("amd", "rocm"), ["chat:7b"]) == shipped
    # The release followed (D177) for AMD's machines is their own line's (D316), never NVIDIA's.
    line = fleet.image_tracker.line(engine_images.TRACKS["ollama"][0])
    line.update(tag="0.41.3", proven=True)
    assert fleet.image_for(card("amd", "rocm"), ["chat:7b"]) == shipped
    line["platforms"]["-rocm"] = {**engine_images._fresh(), "tag": "0.41.2", "proven": True}
    assert fleet.image_for(card("amd", "rocm"), ["chat:7b"]) == (
        "ollama/ollama:0.41.2-rocm", "the engine's newest release, its rocm image — Ollama's own image")

    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.offer.offer_id, host.platform, host.image) == ("amd", "rocm", "ollama/ollama:0.41.2-rocm")
    (started,) = fleet.provider.instances.values()
    assert started.spec.image == "ollama/ollama:0.41.2-rocm", "the machine is created from it"
    assert fleet.provider.queries[-1].accelerators == ("rocm",), "and the market asked for AMD's cards alone"

    # NVIDIA's machines, searched as before, keep the image as it is.
    nvidia = make_fleet(config("ollama"), mixed())
    nvidia.image_tracker.line(engine_images.TRACKS["ollama"][0]).update(tag="0.41.2", proven=True)
    assert nvidia.image_for(card("nvidia"), ["chat:7b"]) == ("ollama/ollama:0.41.2", "the engine's newest release — "
                                                                                       "Ollama's own image")


async def test_amds_next_machine_starts_from_the_last_good_rocm_image_after_two_fail_on_a_new_one(make_fleet):
    """A new release's `-rocm` image that two AMD hosts never answered on is dropped for AMD's
    machines: the next one rented starts from the last release that served on AMD's cards, while
    NVIDIA's machines keep the new release, on trial for them (D316)."""
    fleet = make_fleet(config("ollama", policy=ON_AMD), mixed())
    line = fleet.image_tracker.line(engine_images.TRACKS["ollama"][0])
    line.update(tag="0.41.3", previous="0.41.2", last_proven="0.41.2")
    line["platforms"]["-rocm"] = {**engine_images._fresh(), "tag": "0.41.3", "previous": "0.41.2",
                                  "last_proven": "0.41.2"}
    first = await fleet.rent_one(open_lease(fleet), [])
    assert first.image == "ollama/ollama:0.41.3-rocm"
    for _ in range(engine_images.FAILURES_TO_DROP):
        fleet.image_tracker.outcome(first.image, served=False)  # as a host given up never having answered
    assert fleet.image_for(card("amd", "rocm"), ["chat:7b"]) == (
        "ollama/ollama:0.41.2-rocm", "the engine's newest release, its rocm image — Ollama's own image")
    assert fleet.image_tracker.images("ollama", []) == [
        ("ollama/ollama:0.41.3", None, "Ollama's own image — new, on trial")], "NVIDIA's line untouched"


def test_a_pinned_image_is_refused_when_machines_are_searched_for_on_amds_cards():
    """A pinned image says no platform, and is taken for the engine's first (D303 (4)): an AMD
    machine would start from NVIDIA's image and serve from the processor. Refused where it is
    written, for each place an image is pinned; `latest` lets the pool choose, and loads."""
    refused = (r"machines for the ollama engine are searched for on rocm \(rented.offer_policy.accelerators\), and "
               r"rented pins ollama/ollama:0.40.15: a pinned image says no platform and is taken for the engine's "
               r"first, cuda — remove it \(or write `latest`\) so the pool starts the engine's own rocm image, or "
               r"search for cuda machines")
    with pytest.raises(ValueError, match=refused):
        config("ollama", policy=ON_AMD, image="ollama/ollama:0.40.15")
    with pytest.raises(ValueError, match="and rented pins ollama/ollama:0.40.15-rocm: a pinned image says no"):
        config("ollama", policy=ON_AMD, image="ollama/ollama:0.40.15-rocm")
    with pytest.raises(ValueError, match="and rented pins example/ollama:new, example/ollama:old"):
        config("ollama", policy=ON_AMD, images=[{"image": "example/ollama:new", "min_driver": "580"},
                                                {"image": "example/ollama:old", "min_driver": "550"}])
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.capabilities\), and rented pins"):
        config("ollama", capabilities=["rocm"], image="ollama/ollama:0.40.15")
    # A search profile that may be put in force is judged as the offer policy is.
    with pytest.raises(ValueError, match=r"searched for on rocm \(rented.search_profiles.amd.accelerators\), and"):
        config("ollama", image="ollama/ollama:0.40.15",
               search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **ON_AMD}})
    assert config("ollama", policy=ON_AMD, image="latest").rented_accelerators() == ("rocm",)
    assert config("ollama", image="ollama/ollama:0.40.15").rented_accelerators() == ("cuda", "rocm"), \
        "a pinned image on NVIDIA's machines, as before"


def test_the_image_is_refused_where_it_is_chosen_too(make_fleet):
    """Behind the file's check, the same refusal where the image is chosen: no machine of AMD's is
    started from an image pinned for NVIDIA's, nor from one no build of it is known to carry."""
    cfg = config("ollama", policy=ON_AMD)
    cfg.rented.image = "ollama/ollama:0.40.15"
    fleet = make_fleet(cfg, mixed())
    assert fleet.image_for(card("amd", "rocm"), ["chat:7b"]) == (
        None, "image: machines for ollama are searched for on rocm, and the image pinned for it says no platform — "
              "it is taken for the engine's first; leave it unpinned")
    assert fleet.image_for(card("nvidia"), ["chat:7b"]) == (None, "accelerator: cuda, not rocm")


# --- the platform searched ---


@pytest.mark.parametrize("lists, searched", [
    ({}, "cuda"),
    ({"policy": {"accelerators": ["cuda", "rocm"]}}, "cuda"),
    ({"policy": {"accelerators": ["rocm", "cuda"]}}, "cuda"),
    ({"policy": ON_AMD}, "rocm"),
    ({"capabilities": ["rocm"]}, "rocm"),
])
async def test_amds_cards_are_rented_only_where_the_list_leaves_them_alone(make_fleet, lists, searched):
    """AMD's card is the cheapest here: left to price, the pool would take it. Only a list that
    leaves `rocm` alone rents it; both named, the engine's order decides, never the list's — so no
    file that loaded before this rents a machine of another maker after it."""
    fleet = make_fleet(config("ollama", **lists), mixed())
    host = await fleet.rent_one(open_lease(fleet), [])
    assert (host.platform, host.offer.offer_id) == (searched, "amd" if searched == "rocm" else "nvidia")
    assert fleet.provider.queries[-1].accelerators == (searched,)


@pytest.mark.parametrize("engine", ["onnx", "container", "pytorch"])
def test_a_list_of_amds_cards_is_refused_for_an_engine_built_for_nvidias_or_whose_agent_carries_no_rocm_set(
        engine, no_rocm_sets):
    with pytest.raises(ValueError, match=rf"rented.offer_policy.accelerators is \['rocm'\], and the {engine} engine "
                                         r"runs only on \['cuda'\]"):
        config(engine, policy=ON_AMD)
    waiting = rf" \(the agent .* has no locked {engine} set for rocm cards yet\)" if engine in ("onnx", "pytorch") else ""
    with pytest.raises(ValueError, match=rf"machines rented for {engine} run on cuda{waiting}: no machine could be rented"):
        config(engine, capabilities=["rocm"])


def test_a_pool_wide_list_of_amds_cards_puts_ollama_and_vllm_profiles_on_them_together():
    """A pool-wide list that rents Ollama's machines on AMD's cards rents a vLLM profile's there too,
    now that vLLM runs on them (D332) — where until then it was refused naming vLLM, and a
    profile's own list (D328) was the only way to put one profile on AMD's cards beside the other.
    A profile's own list still puts one on each maker's cards (test_amd_per_profile_platform)."""
    big, small = "big", "small"
    profiles = {"chat": {big: "big:26b"}, "chat-vllm": {small: "org/Small-1B"}}
    file = {
        "pool": {"name": "t", "model_set": [big, small], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {big: {"variants": [{"tag": "big:26b", "engine": "ollama", "size_gb": 17.0}]},
                    small: {"variants": [{"tag": "org/Small-1B", "engine": "vllm", "size_gb": 3.0}]}},
        "hosts": [],
        "rented": {"provider": "fake", "engine": "ollama", "workers": 1, "model_profiles": profiles,
                   "rent_profiles": ["chat", "chat-vllm"],
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **ON_AMD}},
    }
    loaded = PoolConfig.model_validate(file)
    assert (loaded.rented_accelerators("ollama"), loaded.rented_accelerators("vllm")) == (("rocm",), ("rocm",))
    assert (loaded.rented_image_suffixes("ollama"), loaded.rented_platforms_apart("vllm")) == (("-rocm",), ("rocm",))
    assert (loaded.profile_platforms("chat"), loaded.profile_platforms("chat-vllm")) == (("rocm",), ("rocm",))


def test_a_build_that_requires_amds_cards_is_rented_for_where_the_search_is_for_them():
    build = {**BUILDS["ollama"], "requires": ["rocm"]}
    assert config("ollama", build=build, policy=ON_AMD).rented_accelerators() == ("rocm",)
    with pytest.raises(ValueError, match="the catalog has no build of"):
        config("ollama", build=build)


# --- each maker's driver by its own floor ---


def amd(driver):
    return card("amd", "rocm", driver_version=driver)


def test_an_amd_machines_driver_is_never_held_to_nvidias_numbers():
    """A driver's number is its maker's own: AMD's 6.x is not "below" NVIDIA's 550."""
    nvidia_floor = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_driver_version="550", **ON_AMD)
    assert reject_reasons(amd("6.12.12"), nvidia_floor) == []
    assert reject_reasons(amd(None), nvidia_floor) == [], "NVIDIA's floor asks nothing of an AMD machine"
    anyone = dataclasses.replace(card("nvidia", driver_version="535.104"))
    assert reject_reasons(anyone, OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_driver_version="550")) == [
        "driver: 535.104 below the 550 this engine image needs — the card would sit idle while the CPU serves"], \
        "NVIDIA's machines in the words they had"


def test_an_amd_machine_below_amds_floor_is_refused_in_the_same_words():
    floor = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_rocm_driver_version="6.14", **ON_AMD)
    assert reject_reasons(amd("6.12.12"), floor) == [
        "driver: 6.12.12 below the 6.14 this engine image needs on AMD's cards — the card would sit idle while the "
        "CPU serves"]
    assert reject_reasons(amd(None), floor) == [
        "driver: this machine does not say, and 6.14 is required on AMD's cards"], "an unknown driver is no pass"
    assert reject_reasons(amd("6.16.6"), floor) == []
    either = OfferPolicy(min_disk_gb=20, max_all_in_hourly=1.0, min_rocm_driver_version="6.14")
    assert reject_reasons(card("nvidia", driver_version="535.104"), either) == [], "never an NVIDIA machine's"


def test_the_registry_is_asked_for_amds_image_only_where_a_search_may_be_for_amds_cards():
    """A pool that never searches for AMD's cards follows Ollama's releases as before; one whose
    offer policy or any search profile may, follows a release only where its `-rocm` is listed. A
    list naming both may search for AMD's where no NVIDIA machine passes (D328), so AMD's
    image is followed there too."""
    assert config("ollama").rented_image_suffixes() == ()
    assert config("ollama", policy={"accelerators": ["cuda"]}).rented_image_suffixes() == ()
    assert config("ollama", policy={"accelerators": ["rocm", "cuda"]}).rented_image_suffixes() == ("-rocm",)
    assert config("ollama", policy=ON_AMD).rented_image_suffixes() == ("-rocm",)
    assert config("ollama", capabilities=["rocm"]).rented_image_suffixes() == ("-rocm",)
    assert config("ollama", search_profiles={"amd": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **ON_AMD}}) \
        .rented_image_suffixes() == ("-rocm",)


@pytest.mark.parametrize("policy, said", [({}, ()), (ON_AMD, ("-rocm",))])
async def test_the_supervisor_asks_the_registry_with_what_its_file_searches_for(tmp_path, policy, said):
    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("ollama", policy=policy), database)
        asked = []

        async def refresh(engines, also=None, platforms=None):
            asked.append((engines, also))

        supervisor.fleet.image_tracker.refresh = refresh
        supervisor._refresh_images()
        await supervisor._image_refresh
        assert asked == [(["ollama"], {"ollama": said})]
    finally:
        database.close()


@pytest.mark.parametrize("policy", [{}, ON_AMD])
async def test_the_status_says_each_makers_release_and_where_they_differ(tmp_path, policy):
    """The two makers' machines may run different releases (D316): `renting.images` says each
    platform's apart — for the platforms a search may rent on — and whether it is another release."""
    from gpm_server.supervisor.control import create_control_app
    from test_rented_maker_match import ADMIN_KEY

    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("ollama", policy=policy), database)
        line = supervisor.fleet.image_tracker.line(engine_images.TRACKS["ollama"][0])
        line.update(tag="0.41.3", proven=True)
        line["platforms"]["-rocm"] = {**engine_images._fresh(), "tag": "0.41.2", "dropped": ["0.41.3"]}
        app = create_control_app(supervisor, supervisor.config)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pool") as client:
            status = (await client.get("/pool/status", headers={"Authorization": f"Bearer {ADMIN_KEY}"})).json()
        (shown,) = status["renting"]["images"]["lines"]
        assert (shown["platform"], shown["image"], shown["on_trial"]) == ("cuda", "ollama/ollama:0.41.3", False)
        if not policy:
            assert shown["platforms"] == [] and shown["platform_images"] == [], "no search for AMD's: not shown"
            return
        (amd,) = shown["platforms"]
        assert (amd["platform"], amd["image"], amd["on_trial"], amd["dropped"], amd["same_release"]) == (
            "rocm", "ollama/ollama:0.41.2-rocm", True, ["0.41.3-rocm"], False)
    finally:
        database.close()


def test_amds_floor_is_read_from_the_file_and_set_by_none_by_default():
    assert config("ollama", policy=ON_AMD).rented.offer_policy.min_rocm_driver_version is None
    assert config("ollama", policy={**ON_AMD, "min_rocm_driver_version": "6.14"}).rented.offer_policy \
        .min_rocm_driver_version == "6.14"


# --- the host rented ---


async def test_an_amd_machine_for_ollama_is_published_as_rocm_ollama(tmp_path):
    database = Database(tmp_path / "pool.sqlite3")
    try:
        supervisor = Supervisor(config("ollama", policy=ON_AMD), database)
        supervisor.fleet.provider_for("fake").offers = mixed()
        host = await supervisor.fleet.rent_one(open_lease(supervisor.fleet), [])
        assert (host.offer.offer_id, host.platform) == ("amd", "rocm")
        assert supervisor.fleet.capabilities_of(host) == {"rocm"}
        host.dial_url = "http://127.0.0.1:1"
        supervisor._publish_rented()
        (row,) = [r for r in supervisor.table.all() if r.host_id == host.host_id]
        assert tuple(row.capabilities) == ("rocm",)
        assert [tuple(v)[:2] for v in row.variants[MODEL]] == [("chat:7b", "rocm-ollama")]
    finally:
        database.close()


def ps(*models):
    def handler(request):
        assert request.url.path == "/api/ps"
        return httpx.Response(200, json={"models": list(models)})

    return httpx.AsyncClient(base_url="http://engine", transport=httpx.MockTransport(handler))


async def test_ollama_on_amds_card_is_not_taken_for_serving_from_the_processor():
    """D81's check reads Ollama's `size_vram`, which counts every buffer not on the processor —
    ROCm's (`ROCm0`) as CUDA's: a model on AMD's card is on the accelerator, and one with none of
    it there is still given up, whichever maker's card the machine has."""
    engine = OllamaEngine()
    async with ps({"name": "chat:7b", "size": 5_400_000_000, "size_vram": 5_400_000_000}) as on_card:
        assert await engine.serving_from_cpu(on_card) == frozenset()
    async with ps({"name": "chat:7b", "size": 5_400_000_000, "size_vram": 0}) as on_cpu:
        assert await engine.serving_from_cpu(on_cpu) == {"chat:7b"}
