"""The RunPod client, against stubbed HTTP. No network, no credentials, no spending.

The catalog fixture is a real answer of the provider's public GPU catalog (prices and stock,
nothing of any account's). Everything else is shaped after the provider's published v2 OpenAPI
document.
"""

import dataclasses
import datetime
import json
import logging
import math
import pathlib
import subprocess

import httpx
import pytest
from gpm_server.providers import (
    Instance,
    InstanceSpec,
    InstanceState,
    OfferGone,
    OfferQuery,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimited,
    ProviderUnavailable,
    RunPodProvider,
)
from gpm_server.providers.base import LandedElsewhere, VolumeSpec
from gpm_server.providers.runpod import _data_center_country

CATALOG = json.loads((pathlib.Path(__file__).parent.parent / "fixtures" / "runpod_catalog.json").read_text())
BASE = "https://api.runpod.io/v2"
#: Obviously not a real key, and shorter than any.
KEY = "rp_test_key"

ON_DEMAND = OfferQuery(on_demand=True, interruptible=False)


def row(gpu_id="NVIDIA Test 1", name="Test 1", memory=24, availability="LOW", secure=True, community=True,
        price=(0.5, 0.3), max_count=(8, 4)):
    return {"id": gpu_id, "name": name, "memory": memory, "availability": availability, "secure": secure,
            "community": community, "manufacturer": "NVIDIA", "pool": None,
            "price": {"secure": price[0], "community": price[1]},
            "maxCount": {"secure": max_count[0], "community": max_count[1]}}


def data_center(dc_id, volumes=True):
    return {"id": dc_id, "name": dc_id, "region": "NORTH_AMERICA", "globalNetwork": False, "compliance": [],
            "networkVolumeTypes": ["STANDARD"] if volumes else []}


#: Shaped after `ListDataCentersResponse`, by hand. Which of these take a network volume is made up
#: for the tests, not read from the provider: of the RTX 4090's two data centers in the catalog
#: fixture, one does; of the H100's eight, two do.
DATA_CENTERS = {"dataCenters": [
    data_center("EU-RO-1"), data_center("EUR-NO-1", volumes=False),
    data_center("CA-MTL-1"), data_center("US-CA-2"), data_center("AP-JP-1", volumes=False),
    data_center("US-KS-2"), data_center("US-TX-3"),
]}


def catalog(*rows, seen=None, data_centers=None, dc_seen=None):
    """A handler answering the catalog — the real one unless rows are given — and the data
    centers. `seen` records the catalog's requests, `dc_seen` the data centers'."""

    def handler(request):
        if request.url.path == "/v2/catalog/datacenters":
            if dc_seen is not None:
                dc_seen.append(request)
            if isinstance(data_centers, httpx.Response):
                return data_centers
            return httpx.Response(200, json=data_centers if data_centers is not None else DATA_CENTERS)
        if seen is not None:
            seen.append(request)
        assert request.url.path == "/v2/catalog/gpus", request.url.path
        return httpx.Response(200, json={"gpus": list(rows)} if rows else CATALOG)

    return handler


def provider(handler, **settings) -> RunPodProvider:
    client = httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(handler),
                               headers={"Authorization": f"Bearer {KEY}"})
    p = RunPodProvider(client=client, **settings)
    p.set_credential(KEY)
    p._client = client  # set_credential drops a client; keep the stubbed one
    return p


def pod(pod_id="pod1", name="p/rented-1", status="RUNNING", **more):
    entry = {
        "id": pod_id, "name": name, "status": status, "image": "img", "args": "arm-the-timer", "disk": 20,
        "ports": ["22/tcp"], "env": {}, "registry": None, "actions": [], "cloud": "SECURE",
        "dataCenterId": "US-KS-2", "cudaVersion": "12.8", "template": None, "cost": 0.74, "locked": False,
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "vcpuCount": 16, "memory": 64},
        "mounts": {"persistent": {"size": 130, "path": "/opt/gpm/models"}},
        "ssh": {"proxy": {"host": "ssh.runpod.io", "port": 22, "username": "x-1", "command": "ssh x"},
                "direct": {"host": "195.26.233.3", "port": 34446, "username": "root", "command": "ssh y"}},
        "runtime": None, "createdAt": "2026-06-01T12:00:00Z", "startedAt": None, "globalNetworking": {"enabled": False},
    }
    entry.update(more)
    return entry


def problem(status, detail, **headers):
    return httpx.Response(status, headers=headers,
                          json={"title": "x", "status": status, "detail": detail})


# --- offers ---


async def test_offers_come_from_the_real_catalog_per_cloud_and_only_what_is_available():
    seen = []
    offers = await provider(catalog(seen=seen)).search_offers(ON_DEMAND)

    # One read per cloud: the catalog's availability is computed for one cloud and card count.
    assert [(r.url.params["cloud"], r.url.params["count"]) for r in seen] == [("SECURE", "1"), ("COMMUNITY", "1")]
    assert all(r.url.params["include"] == "AVAILABILITY" and r.url.params["product"] == "POD" for r in seen)

    rows = {r["id"]: r for r in CATALOG["gpus"]}
    assert offers, "the fixture holds available rows"
    for offer in offers:
        cloud, gpu_id, gpus = offer.offer_id.split(":")
        entry = rows[gpu_id]
        assert entry["availability"] != "NONE"
        assert entry[cloud.lower()] is True and entry["maxCount"][cloud.lower()] >= 1
        assert offer.raw is entry or offer.raw == entry
    ids = {o.offer_id for o in offers}
    assert "SECURE:NVIDIA GeForce RTX 4090:1" in ids and "COMMUNITY:NVIDIA GeForce RTX 4090:1" in ids
    # Stock NONE: never offered.
    assert not any("NVIDIA GeForce RTX 3090:" in i for i in ids)
    # Not offered in community (`community: false`), whatever its price there says.
    assert "COMMUNITY:NVIDIA A40:1" not in ids and "SECURE:NVIDIA A40:1" in ids
    # `secure: true` but no secure machine of it (`maxCount.secure` 0).
    assert "SECURE:NVIDIA RTX PRO 5000 Blackwell:1" not in ids
    # Sorted cheapest first.
    assert [o.all_in_hourly for o in offers] == sorted(o.all_in_hourly for o in offers)


async def test_an_offer_maps_on_to_what_ranking_and_the_ceilings_need():
    query = OfferQuery(on_demand=True, interruptible=False, min_gpus=2, min_disk_gb=150)
    offers = await provider(catalog(row(price=(0.5, 0.3)))).search_offers(query)
    secure = next(o for o in offers if o.offer_id.startswith("SECURE:"))

    assert secure.offer_id == secure.machine_id == "SECURE:NVIDIA Test 1:2"
    assert secure.hardware == "2x Test 1"  # Vast's "N x card" form
    assert secure.gpus == 2 and secure.gpu_memory_gb == 24  # per card
    # The disk asked for, and the 20 GB container disk every pod is given on top of it.
    storage = (150 + 20) * 0.10 / 720
    assert secure.storage_hourly == pytest.approx(storage) and secure.storage_beside_gb == 20
    assert secure.all_in_hourly == pytest.approx(0.5 * 2 + storage)
    assert secure.min_bid_hourly == secure.on_demand_hourly == secure.all_in_hourly
    assert secure.interruptible is False and secure.bidding is False
    assert secure.verified is True and secure.disk_gb == 1000.0
    assert secure.download_per_gb == 0.0, "the provider charges nothing for transfer"
    community = next(o for o in offers if o.offer_id.startswith("COMMUNITY:"))
    assert community.verified is False and community.all_in_hourly == pytest.approx(0.3 * 2 + storage)


async def test_an_offer_is_repriced_for_the_disk_the_pool_rents():
    (offer, *_) = await provider(catalog(row(community=False))).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_disk_gb=10))
    priced = offer.priced_for(200)
    assert priced.all_in_hourly == pytest.approx(0.5 + (200 + 20) * 0.10 / 720), "the container disk on top"
    assert priced.min_bid_hourly == priced.all_in_hourly, "a fixed price has no floor apart from itself"
    (alone,) = await provider(catalog(row(community=False)), volume_path=None).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_disk_gb=10))
    assert alone.storage_beside_gb == 0 and alone.priced_for(200).all_in_hourly == pytest.approx(0.5 + 200 * 0.10 / 720)


async def test_what_the_provider_does_not_report_is_said_to_be_assumed():
    (offer, *_) = await provider(catalog(row()), assumed_download_mbps=500.0,
                                 assumed_reliability=0.95).search_offers(ON_DEMAND)
    assert set(offer.assumed) == {"download_mbps", "reliability", "verified"}
    assert offer.download_mbps == 500.0 and offer.reliability == 0.95
    assert "download_per_gb" not in offer.assumed, "documented: no transfer fees"


async def test_cards_memory_and_stock_filter_the_catalog():
    rows = [
        row("A", "A", memory=16), row("B", "B", memory=48),
        row("C", "C", max_count=(1, 1)), row("D", "D", availability="NONE"), row("E", "E", availability=None),
    ]
    query = OfferQuery(on_demand=True, interruptible=False, min_gpus=2, min_gpu_memory_gb=24)
    ids = {o.offer_id for o in await provider(catalog(*rows)).search_offers(query)}
    assert ids == {"SECURE:B:2", "COMMUNITY:B:2"}


async def test_the_querys_own_limits_are_applied():
    rows = [row("A", "A", price=(0.5, 0.3)), row("B", "B", price=(2.0, 1.5)), row("C", "Excluded")]
    api = provider(catalog(*rows))

    cheap = await api.search_offers(OfferQuery(on_demand=True, interruptible=False, max_all_in_hourly=1.0))
    assert {o.offer_id for o in cheap} == {"SECURE:A:1", "COMMUNITY:A:1", "SECURE:C:1", "COMMUNITY:C:1"}
    excluded = await api.search_offers(OfferQuery(on_demand=True, interruptible=False, exclude_hardware=("Excluded",)))
    assert not any(o.offer_id.endswith(":C:1") for o in excluded)
    verified = await api.search_offers(OfferQuery(on_demand=True, interruptible=False, verified_only=True))
    assert verified and all(o.verified for o in verified)
    limited = await api.search_offers(OfferQuery(on_demand=True, interruptible=False, limit=2))
    assert [o.offer_id for o in limited] == ["COMMUNITY:A:1", "COMMUNITY:C:1"]
    avoided = await api.search_offers(OfferQuery(on_demand=True, interruptible=False, avoid_machines=("SECURE:A:1",)))
    assert "SECURE:A:1" not in {o.offer_id for o in avoided}


async def test_a_search_for_bids_only_finds_nothing_and_asks_nothing():
    seen = []
    assert await provider(catalog(seen=seen)).search_offers(OfferQuery(interruptible=True, on_demand=False)) == []
    assert seen == []


# --- the cards' maker (D301, D303) ---


def test_every_nvidia_card_in_the_recorded_catalog_says_its_maker():
    """D303 refuses an offer that does not say who made its cards, for every engine. Pinned to the
    recorded catalog, so that refusal loses no machine rented before it: every row of an NVIDIA
    card names NVIDIA and reads as `cuda`, and what is left is AMD's two types and one placeholder
    no cloud offers."""
    from gpm_server.providers.base import accelerator_of

    rows = CATALOG["gpus"]
    nvidia = [r for r in rows if r["manufacturer"] == "NVIDIA"]
    assert len(rows) == 50 and len(nvidia) == 47
    assert {accelerator_of(r["manufacturer"]) for r in nvidia} == {"cuda"}
    others = {r["id"]: r for r in rows if r["manufacturer"] != "NVIDIA"}
    assert sorted(others) == ["AMD Instinct MI300X OAM", "AMD Instinct MI350 OAM", "unknown"], \
        "no NVIDIA card is listed under another maker, or under none"
    assert {accelerator_of(others[i]["manufacturer"]) for i in others if i.startswith("AMD")} == {"rocm"}
    placeholder = others["unknown"]
    assert accelerator_of(placeholder["manufacturer"]) is None
    assert not placeholder["secure"] and not placeholder["community"] and placeholder["memory"] == 0, \
        "the one row with no maker is no card: offered in neither cloud"


async def test_a_search_for_cuda_loses_no_nvidia_machine_and_offers_no_amd_one():
    """The recorded catalog searched with no maker asked, then for `cuda` (D303): every offer says
    its cards' platform, the search for `cuda` returns every NVIDIA offer the other did, and AMD's
    type in stock is never offered to it."""
    every = await provider(catalog()).search_offers(ON_DEMAND)
    assert every and all(o.accelerator in ("cuda", "rocm") for o in every), "none is refused for saying no maker"
    amd = [o.offer_id for o in every if o.accelerator == "rocm"]
    assert amd == ["SECURE:AMD Instinct MI350 OAM:1"], "the AMD type in stock; the other has none"

    cuda = await provider(catalog()).search_offers(dataclasses.replace(ON_DEMAND, accelerators=("cuda",)))
    assert [o.offer_id for o in cuda] == [o.offer_id for o in every if o.accelerator == "cuda"]
    assert (len(every), len(cuda)) == (37, 36), "23 NVIDIA types in stock across the two clouds, and AMD's one"
    assert not any("AMD" in o.offer_id or "AMD" in o.hardware for o in cuda)
    for cards in (2, 4, 8):  # the catalog is asked per card count: the same holds for each
        several = OfferQuery(on_demand=True, interruptible=False, min_gpus=cards)
        found = await provider(catalog()).search_offers(several)
        asked = await provider(catalog()).search_offers(dataclasses.replace(several, accelerators=("cuda",)))
        assert all(o.accelerator in ("cuda", "rocm") for o in found)
        assert [o.offer_id for o in asked] == [o.offer_id for o in found if o.accelerator == "cuda"]

    rocm = await provider(catalog()).search_offers(dataclasses.replace(ON_DEMAND, accelerators=("rocm",)))
    assert [o.offer_id for o in rocm] == amd


async def test_a_card_type_whose_maker_the_catalog_does_not_say_is_not_offered_to_a_search_for_a_platform():
    unsaid = {**row("X", "X"), "manufacturer": "UNKNOWN"}
    absent = {k: v for k, v in row("Y", "Y").items() if k != "manufacturer"}
    api = provider(catalog(unsaid, absent, row("Z", "Z")))
    assert {o.offer_id: o.accelerator for o in await api.search_offers(ON_DEMAND)} == {
        "SECURE:X:1": None, "COMMUNITY:X:1": None, "SECURE:Y:1": None, "COMMUNITY:Y:1": None,
        "SECURE:Z:1": "cuda", "COMMUNITY:Z:1": "cuda"}
    asked = await api.search_offers(dataclasses.replace(ON_DEMAND, accelerators=("cuda",)))
    assert {o.offer_id for o in asked} == {"SECURE:Z:1", "COMMUNITY:Z:1"}


async def test_a_search_no_cards_platform_could_pass_asks_nothing():
    seen = []
    assert await provider(catalog(seen=seen)).search_offers(dataclasses.replace(ON_DEMAND, accelerators=())) == []
    assert seen == []


async def test_only_the_clouds_configured_are_asked():
    seen = []
    offers = await provider(catalog(row(), seen=seen), clouds=["secure"]).search_offers(ON_DEMAND)
    assert [r.url.params["cloud"] for r in seen] == ["SECURE"]
    assert {o.offer_id for o in offers} == {"SECURE:NVIDIA Test 1:1"}


async def test_a_catalog_without_its_list_is_refused_not_read_as_empty():
    with pytest.raises(ProviderUnavailable, match="no `gpus` list"):
        await provider(lambda r: httpx.Response(200, json={})).search_offers(ON_DEMAND)


async def test_a_secure_offer_says_where_a_volume_can_follow_it():
    """D139: the data centers with the GPU in stock *and* taking a network volume, sorted."""
    offers = {o.offer_id: o for o in await provider(catalog()).search_offers(ON_DEMAND)}

    # In stock in EU-RO-1 and EUR-NO-1; only EU-RO-1 takes a volume.
    assert offers["SECURE:NVIDIA GeForce RTX 4090:1"].locations == ("EU-RO-1",)
    # Two of its eight take one; sorted, whatever order the catalog lists them in.
    assert offers["SECURE:NVIDIA H100 80GB HBM3:1"].locations == ("CA-MTL-1", "US-CA-2")
    # In stock only in EU-SE-1, which takes no volume here: an offer still, going nowhere a volume
    # can follow.
    nowhere = offers["SECURE:NVIDIA RTX A6000:1"]
    assert nowhere.locations == ()
    assert nowhere.volume_per_gb_hourly == pytest.approx(0.07 / 720)
    # A network volume mounts only on Secure Cloud: a Community offer takes none, nor is priced for one.
    community = offers["COMMUNITY:NVIDIA GeForce RTX 4090:1"]
    assert community.locations == () and community.volume_per_gb_hourly is None


async def test_a_data_center_listed_with_none_in_stock_is_not_a_location():
    stocked = row(community=False)
    stocked["dataCenters"] = [{"id": "US-TX-3", "name": "x", "availability": "NONE"},
                              {"id": "US-KS-2", "name": "y", "availability": "HIGH"},
                              {"id": "EU-RO-1", "name": "z"}]
    (offer,) = await provider(catalog(stocked)).search_offers(ON_DEMAND)
    assert offer.locations == ("US-KS-2",)


async def test_the_data_centers_are_read_at_most_once_an_hour():
    seen, dc_seen = [], []
    api = provider(catalog(seen=seen, dc_seen=dc_seen))
    await api.search_offers(ON_DEMAND)
    await api.search_offers(ON_DEMAND)
    assert len(seen) == 4 and len(dc_seen) == 1, "the catalog every search, the data centers once"
    assert dc_seen[0].url.path == "/v2/catalog/datacenters"

    read_at, held = api._volume_dcs
    api._volume_dcs = (read_at - 3601, held)
    await api.search_offers(ON_DEMAND)
    assert len(dc_seen) == 2, "an hour on, read again"


async def test_a_community_only_search_never_asks_for_the_data_centers():
    dc_seen = []
    offers = await provider(catalog(dc_seen=dc_seen), clouds=["community"]).search_offers(ON_DEMAND)
    assert offers and dc_seen == []


@pytest.mark.parametrize("failed", [
    problem(500, "down"),
    problem(429, "slow down", **{"Retry-After": "0"}),
    httpx.Response(200, json={"message": "moved"}),
])
async def test_data_centers_that_cannot_be_read_cost_the_offers_their_locations_not_the_search(failed):
    dc_seen = []
    api = provider(catalog(data_centers=failed, dc_seen=dc_seen))
    offers = await api.search_offers(ON_DEMAND)
    assert offers and all(o.locations == () for o in offers)
    await api.search_offers(ON_DEMAND)
    assert len(dc_seen) == 1, "a failed read is not retried every search"
    read_at, _ = api._volume_dcs
    api._volume_dcs = (read_at - 301, None)
    await api.search_offers(ON_DEMAND)
    assert len(dc_seen) == 2, "but sooner than an hour"


# --- creating ---


async def an_offer(**query):
    (offer, *_) = await provider(catalog(row(community=False))).search_offers(
        OfferQuery(on_demand=True, interruptible=False, **query))
    return offer


SPEC = InstanceSpec(label="p/rented-1", image="ollama/ollama:0.12.0", disk_gb=150,
                    env={"OLLAMA_NUM_PARALLEL": "2"}, onstart="arm-the-timer", ports=(11434,))


async def test_creating_asks_for_the_pod_the_offer_and_the_spec_describe():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201, json=pod(status="PROVISIONING"))

    offer = await an_offer(min_gpus=2)
    instance = await provider(handler).create(offer, SPEC, None)

    assert instance.instance_id == "pod1" and instance.label == "p/rented-1"
    assert instance.machine_id == "SECURE:NVIDIA Test 1:2"
    (request,) = seen
    assert request.method == "POST" and request.url.path == "/v2/pods"
    body = json.loads(request.read())
    assert body["name"] == "p/rented-1"
    assert body["image"] == "ollama/ollama:0.12.0"
    assert body["cloud"] == "SECURE"
    assert body["gpu"] == {"id": "NVIDIA Test 1", "count": 2}
    # The container disk is wiped at every stop, and given on top of the disk asked for, which is
    # the volume a park keeps: the weights and their headroom, where the models directory is.
    assert body["disk"] == 20
    assert body["mounts"] == {"persistent": {"size": 150, "path": "/opt/gpm/models"}}
    assert body["ports"] == ["11434/tcp", "22/tcp"]
    assert body["env"] == {"OLLAMA_NUM_PARALLEL": "2"}
    assert body["entrypoint"] == ["/bin/sh", "-c"]
    script = body["cmd"][0].splitlines()
    assert script[1:] == ["arm-the-timer", "while :; do sleep 3600; done"]
    # RunPod starts no SSH daemon of its own: the script starts one first, in the background,
    # key login only — and it is a script `sh` can read.
    assert script[0].endswith("&") and "/usr/sbin/sshd" in script[0]
    assert "PasswordAuthentication=no" in script[0] and "PermitRootLogin=prohibit-password" in script[0]
    assert subprocess.run(["sh", "-n", "-c", body["cmd"][0]]).returncode == 0
    assert "price" not in json.dumps(body) and "bid" not in body


async def test_a_small_disk_still_gets_the_providers_smallest_volume():
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    await provider(handler).create(await an_offer(), InstanceSpec(label="l", image="i", disk_gb=15), None)
    assert seen[0]["mounts"]["persistent"]["size"] == 15 and seen[0]["disk"] == 20
    seen.clear()
    await provider(handler).create(await an_offer(), InstanceSpec(label="l", image="i", disk_gb=4), None)
    assert seen[0]["mounts"]["persistent"]["size"] == 10, "never below the provider's floor"
    assert seen[0]["ports"] == ["22/tcp"] and "env" not in seen[0] and "cmd" not in seen[0]


async def test_an_environment_the_agent_installs_keeps_its_room_on_the_container_disk():
    """D300: the agent's PyTorch environment goes on the container disk. However small the weights,
    that disk keeps the 20 GB floor — at least the environment and the image's room — and the
    volume its own; the total is raised, never the container disk shrunk to make it."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    small = InstanceSpec(label="l", image="i", disk_gb=23, outside_models_gb=13.0)
    await provider(handler).create(await an_offer(), small, None)
    assert (seen[0]["disk"], seen[0]["mounts"]["persistent"]["size"]) == (20, 10), "once 13 GB beside the image"
    seen.clear()
    await provider(handler).create(await an_offer(), dataclasses.replace(small, disk_gb=100), None)
    assert (seen[0]["disk"], seen[0]["mounts"]["persistent"]["size"]) == (20, 87), "the weights' part, whole"
    seen.clear()
    await provider(handler, container_disk_gb=10).create(await an_offer(), small, None)
    assert seen[0]["disk"] == 15, "never below the environment and the image's room, whatever the setting"
    seen.clear()
    await provider(handler, volume_path=None).create(await an_offer(), dataclasses.replace(small, disk_gb=5), None)
    assert seen[0]["disk"] == 15 and "mounts" not in seen[0]
    seen.clear()
    await provider(handler).create(await an_offer(), InstanceSpec(label="l", image="i", disk_gb=23), None)
    assert (seen[0]["disk"], seen[0]["mounts"]["persistent"]["size"]) == (20, 23), "another engine's: all of it"


async def test_what_lies_outside_the_models_directory_is_on_the_container_disk_and_the_volume_keeps_the_rest():
    """D313: the pool says what lies outside the models directory — an install with the
    free disk its agent keeps beside it, an engine's own store of models. The container disk holds it
    and the image's room; the volume the rest, whole. A text-to-image build of 6.9 GB on `pytorch`
    asks for 41 GB, 23 of them outside: its install's 12.9 GB and the agent's 10 GB floor."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    spec = InstanceSpec(label="l", image="i", disk_gb=41, outside_models_gb=23.0)
    await provider(handler).create(await an_offer(), spec, None)
    assert (seen[0]["disk"], seen[0]["mounts"]["persistent"]["size"]) == (25, 18)
    seen.clear()
    # An engine that keeps its models in a store of its own (Ollama's), or a container build whose
    # weights are in its image: all of it on the container disk, where it lands, and no volume —
    # nothing would land on one (found live, 2026-12-12: a container build's pod got a 10 GB volume
    # it never used).
    await provider(handler).create(await an_offer(), InstanceSpec(label="l", image="i", disk_gb=29,
                                                                  outside_models_gb=29.0), None)
    assert seen[0]["disk"] == 31 and "mounts" not in seen[0]


async def test_the_volume_holds_the_weights_it_was_sized_for_with_the_container_disk_on_top():
    """A machine sized for 50 GB of weights asks for 65 GB of disk (the weights, a tenth and 10 GB).
    Its volume, where the models directory is, once got 65 less the container's 20: 45 GB, smaller
    than the weights. It gets the 65, and the container its 20 beside them — priced so."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    offer = await an_offer(min_disk_gb=65)
    await provider(handler).create(offer, InstanceSpec(label="l", image="i", disk_gb=65), None)
    assert (seen[0]["mounts"]["persistent"]["size"], seen[0]["disk"]) == (65, 20)
    billed = seen[0]["mounts"]["persistent"]["size"] + seen[0]["disk"]
    assert offer.storage_hourly == pytest.approx(billed * 0.10 / 720), "the storage priced is the storage billed"


async def billed_and_priced(disk_gb, install_gb=0.0, **settings):
    """The GB a pod is billed for running, and the GB its offer was priced for, at this disk."""
    seen = []

    def handler(request):
        if request.url.path.startswith("/v2/catalog"):
            return catalog(row(community=False))(request)
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    (offer,) = await provider(handler, **settings).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_disk_gb=disk_gb))
    await provider(handler, **settings).create(
        offer, InstanceSpec(label="l", image="i", disk_gb=disk_gb, outside_models_gb=install_gb), None)
    (body,) = seen
    billed = body["disk"] + (body["mounts"]["persistent"]["size"] if "mounts" in body else 0)
    return billed, offer.storage_hourly / (0.10 / 720), offer


@pytest.mark.parametrize(("disk_gb", "install_gb", "settings", "billed_gb", "priced_gb"), [
    (0, 0.0, {}, 30, 30),                          # the volume's 10 GB floor, and the container's 20
    (5, 0.0, {}, 30, 30),
    (65, 0.0, {}, 85, 85),
    (40, 13.0, {"container_disk_gb": 1}, 42, 52),  # the environment and the image's room, not the setting
    (40, 13.0, {"container_disk_gb": 0}, 42, 52),
    (40, 13.0, {}, 47, 60),                        # the environment only takes from the volume: above
    (40, 0.0, {"volume_path": None}, 40, 40),
    (29, 29.0, {}, 31, 49),                        # all of it outside (D313): no volume
    (29, 29.0, {"container_disk_gb": 1}, 31, 41),
])
async def test_the_storage_priced_is_never_below_the_storage_billed(disk_gb, install_gb, settings, billed_gb,
                                                                    priced_gb):
    billed, priced, _ = await billed_and_priced(disk_gb, install_gb, **settings)
    assert (billed, priced) == (billed_gb, pytest.approx(priced_gb))


async def test_a_stopped_pod_is_priced_by_its_volume_alone_at_the_stopped_rate():
    """82 GB of weights asks for 101 GB: stopped, the 101 GB volume bills $0.20 a GB-month."""
    _, _, offer = await billed_and_priced(101)
    assert offer.parked_hourly == pytest.approx(101 * 0.20 / 720)
    assert offer.priced_for(5).parked_hourly == pytest.approx(10 * 0.20 / 720), "the volume's floor"
    _, _, alone = await billed_and_priced(101, volume_path=None)
    assert alone.parked_storage_hourly is None, "no volume: nothing a stop keeps, and never parked"


async def test_a_pod_on_a_network_volume_is_priced_above_its_disk_by_the_container_part():
    """With a network volume the pod has no persistent volume, and the disk asked for is all its
    container disk: the offer, priced before it is known, is 20 GB above it — never below. The
    network volume itself is priced apart (`volume_per_gb_hourly`)."""
    api = Api()
    offer = dataclasses.replace(await an_offer(min_disk_gb=150), locations=("US-KS-2",))
    await provider(api).create(offer, with_volume(size_gb=40), None)
    billed = api.body("POST", "/v2/pods")["disk"]
    assert billed == 150 and offer.storage_hourly == pytest.approx((billed + 20) * 0.10 / 720)


async def test_without_a_volume_path_everything_is_container_disk_and_nothing_parks():
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(201, json=pod())

    api = provider(handler, volume_path=None)
    await api.create(await an_offer(), SPEC, None)
    assert seen[0]["disk"] == 150 and "mounts" not in seen[0]
    assert api.capabilities.parkable is False
    assert RunPodProvider.capabilities.parkable is True, "the class's own declaration is untouched"


async def test_a_bid_is_refused_before_anything_is_asked():
    seen = []
    with pytest.raises(ProviderError, match="on demand only"):
        await provider(lambda r: seen.append(r)).create(await an_offer(), SPEC, 0.4)
    assert seen == []


async def test_no_capacity_is_a_gone_offer_and_a_broken_rule_is_not():
    no_capacity = problem(400, "There are no longer any instances available with the requested specifications.")
    with pytest.raises(OfferGone, match="no capacity"):
        await provider(lambda r: no_capacity).create(await an_offer(), SPEC, None)

    rule = problem(400, "minCudaVersion and allowedCudaVersions are mutually exclusive")
    with pytest.raises(ProviderError, match="refused the request") as refused:
        await provider(lambda r: rule).create(await an_offer(), SPEC, None)
    assert not isinstance(refused.value, OfferGone)


async def test_insufficient_balance_stops_and_says_so():
    with pytest.raises(ProviderError, match="insufficient balance") as stopped:
        await provider(lambda r: problem(402, "insufficient balance")).create(await an_offer(), SPEC, None)
    assert not isinstance(stopped.value, OfferGone)


async def test_a_refused_credential_on_create_is_typed():
    with pytest.raises(ProviderAuthError):
        await provider(lambda r: problem(401, "invalid bearer token")).create(await an_offer(), SPEC, None)


async def test_a_gpu_pool_the_account_cannot_use_is_skipped_not_fatal():
    with pytest.raises(OfferGone, match="may not create it"):
        await provider(lambda r: problem(403, "access denied")).create(await an_offer(), SPEC, None)


async def test_an_unanswered_create_leaves_nothing_behind():
    """A 5xx is not a refusal: the pod may exist. Whatever the label names is ended."""
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            return problem(502, "upstream failure")
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"pods": [pod("pod9", "p/rented-1"), pod("pod8", "p/rented-10")],
                                         "pagination": {"nextCursor": None, "hasNextPage": False}})

    with pytest.raises(ProviderUnavailable, match="created pod9, which has been destroyed"):
        await provider(handler).create(await an_offer(), SPEC, None)
    assert ("DELETE", "/v2/pods/pod9") in seen
    assert ("DELETE", "/v2/pods/pod8") not in seen, "only the exact label, never a longer one"


async def test_a_create_whose_aftermath_cannot_be_checked_says_so():
    def handler(request):
        if request.method == "POST":
            raise httpx.ConnectError("reset")
        return problem(500, "down")

    with pytest.raises(ProviderUnavailable, match="could not be checked"):
        await provider(handler).create(await an_offer(), SPEC, None)


async def test_an_answer_naming_no_pod_is_checked_by_label():
    seen = []

    def handler(request):
        seen.append(request.method)
        if request.method == "POST":
            return httpx.Response(201, json={})
        return httpx.Response(200, json={"pods": [], "pagination": {"nextCursor": None, "hasNextPage": False}})

    with pytest.raises(ProviderUnavailable, match="names no pod"):
        await provider(handler).create(await an_offer(), SPEC, None)
    assert seen == ["POST", "GET"]


async def test_a_pod_created_in_error_is_destroyed_rather_than_handed_back():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(201, json=pod("pod5", status="ERROR"))
        return httpx.Response(204)

    with pytest.raises(ProviderError, match="created error, and has been destroyed"):
        await provider(handler).create(await an_offer(), SPEC, None)
    assert ("DELETE", "/v2/pods/pod5") in seen


async def test_the_credential_never_appears_in_an_error():
    echo = problem(400, f"bad token {KEY} rejected")
    with pytest.raises(ProviderError) as refused:
        await provider(lambda r: echo).create(await an_offer(), SPEC, None)
    assert KEY not in str(refused.value) and "[credential]" in str(refused.value)

    with pytest.raises(ProviderError) as failed:
        await provider(lambda r: problem(500, f"oops {KEY}")).list_instances("p/")
    assert KEY not in str(failed.value)


# --- creating with a model volume (D139) ---


def volume(volume_id="vol1", name="gpm/p/w/models", size=50, dc="US-KS-2"):
    return {"id": volume_id, "name": name, "size": size, "dataCenter": dc, "type": "STANDARD"}


class Api:
    """Answers by (method, path); records every request as (method, path, body)."""

    def __init__(self, **answers):
        self.answers = {"GET /v2/network-volumes": httpx.Response(200, json={"networkVolumes": []}),
                        "POST /v2/network-volumes": httpx.Response(201, json=volume()),
                        "POST /v2/pods": httpx.Response(201, json=pod(status="PROVISIONING")),
                        "DELETE /v2/pods/pod1": httpx.Response(204),
                        "DELETE /v2/network-volumes/vol1": httpx.Response(204),
                        "GET /v2/network-volumes/vol1": problem(404, "not found")}
        self.answers.update({k.replace("_", " ", 1): v for k, v in answers.items()})
        self.seen = []

    def __call__(self, request):
        body = json.loads(request.read()) if request.content else None
        self.seen.append((request.method, request.url.path, body))
        answer = self.answers[f"{request.method} {request.url.path}"]
        return answer(request) if callable(answer) else answer

    def calls(self):
        return [(m, p) for m, p, _ in self.seen]

    def body(self, method, path):
        return next(b for m, p, b in self.seen if (m, p) == (method, path))


async def a_secure_offer(locations=("US-KS-2", "US-TX-3")):
    return dataclasses.replace(await an_offer(), locations=locations)


def with_volume(**volume_spec):
    return dataclasses.replace(SPEC, volume=VolumeSpec(mount="/opt/gpm/volume", label="gpm/p/w/models",
                                                      **volume_spec))


async def test_a_new_volume_is_made_in_a_data_center_the_offer_can_land_in_and_mounted():
    api = Api()
    instance = await provider(api).create(await a_secure_offer(), with_volume(size_gb=40.5), None)

    # What is there first (to tell its own volume from another after an unclear create), then the
    # volume, then the pod.
    assert api.calls() == [("GET", "/v2/network-volumes"), ("POST", "/v2/network-volumes"), ("POST", "/v2/pods")]
    assert api.body("POST", "/v2/network-volumes") == {"name": "gpm/p/w/models", "size": 41, "dataCenter": "US-KS-2"}
    body = api.body("POST", "/v2/pods")
    assert body["mounts"] == {"network": [{"volumeId": "vol1", "path": "/opt/gpm/volume"}]}
    assert body["dataCenterIds"] == ["US-KS-2"]
    assert body["disk"] == 150, "no persistent volume beside a network one: the whole disk is the container's"
    assert body["cloud"] == "SECURE"
    assert instance.instance_id == "pod1" and instance.volume_id == "vol1" and instance.location == "US-KS-2"


async def test_a_new_volume_goes_where_asked_if_the_offer_lands_there_and_is_never_below_the_floor():
    api = Api(**{"POST_/v2/network-volumes": httpx.Response(201, json=volume(dc="US-TX-3")),
                 "POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="US-TX-3"))})
    instance = await provider(api).create(await a_secure_offer(), with_volume(size_gb=3, location="US-TX-3"), None)
    assert api.body("POST", "/v2/network-volumes") == {"name": "gpm/p/w/models", "size": 10, "dataCenter": "US-TX-3"}
    assert instance.location == "US-TX-3"

    elsewhere = Api()
    await provider(elsewhere).create(await a_secure_offer(), with_volume(size_gb=20, location="EU-RO-1"), None)
    assert elsewhere.body("POST", "/v2/network-volumes")["dataCenter"] == "US-KS-2", "not one it lands in: the first"


async def test_an_existing_volume_is_mounted_where_it_is():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="US-TX-3"))})
    instance = await provider(api).create(
        await a_secure_offer(), with_volume(volume_id="vol7", location="US-TX-3"), None)
    assert api.calls() == [("POST", "/v2/pods")]
    body = api.body("POST", "/v2/pods")
    assert body["mounts"] == {"network": [{"volumeId": "vol7", "path": "/opt/gpm/volume"}]}
    assert body["dataCenterIds"] == ["US-TX-3"] and body["disk"] == 150
    assert instance.volume_id == "vol7" and instance.location == "US-TX-3"


async def test_an_existing_volume_named_without_its_data_center_is_looked_up():
    api = Api(**{"GET_/v2/network-volumes/vol7": httpx.Response(200, json=volume("vol7", dc="US-KS-2"))})
    await provider(api).create(await a_secure_offer(), with_volume(volume_id="vol7"), None)
    assert api.calls() == [("GET", "/v2/network-volumes/vol7"), ("POST", "/v2/pods")]
    assert api.body("POST", "/v2/pods")["dataCenterIds"] == ["US-KS-2"]


async def test_an_existing_volume_where_the_gpu_is_not_in_stock_is_a_gone_offer_asking_nothing():
    api = Api()
    with pytest.raises(OfferGone, match="not in stock in EU-RO-1"):
        await provider(api).create(await a_secure_offer(), with_volume(volume_id="vol7", location="EU-RO-1"), None)
    assert api.seen == []


async def test_a_pod_that_is_not_created_takes_its_new_volume_with_it():
    api = Api(**{"POST_/v2/pods": problem(400, "minCudaVersion and allowedCudaVersions are mutually exclusive")})
    with pytest.raises(ProviderError, match="refused the request") as refused:
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    assert not isinstance(refused.value, (OfferGone, ProviderUnavailable)), "the pod's own error, re-raised"
    # Deleted, and checked to be gone.
    assert api.calls()[-2:] == [("DELETE", "/v2/network-volumes/vol1"), ("GET", "/v2/network-volumes/vol1")]


async def test_no_capacity_for_the_pod_is_still_a_gone_offer_once_the_volume_is_deleted():
    api = Api(**{"POST_/v2/pods": problem(400, "There are no longer any instances available")})
    with pytest.raises(OfferGone, match="US-KS-2: no capacity"):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    assert ("DELETE", "/v2/network-volumes/vol1") in api.calls()


async def test_a_new_volume_that_cannot_be_deleted_is_said():
    api = Api(**{"POST_/v2/pods": problem(400, "no longer available"),
                 "DELETE_/v2/network-volumes/vol1": problem(500, "storage backend down")})
    with pytest.raises(ProviderUnavailable, match="volume vol1, made for it in US-KS-2, could not be deleted"):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)

    lingering = Api(**{"POST_/v2/pods": problem(400, "no longer available"),
                       "GET_/v2/network-volumes/vol1": httpx.Response(200, json=volume())})
    with pytest.raises(ProviderUnavailable, match="still lists it"):
        await provider(lingering).create(await a_secure_offer(), with_volume(size_gb=40), None)


async def test_a_rate_limited_pod_create_still_deletes_its_volume_once_allowed():
    api = Api(**{"POST_/v2/pods": problem(429, "slow down", **{"Retry-After": "0.05"})})
    with pytest.raises(ProviderRateLimited):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    assert ("DELETE", "/v2/network-volumes/vol1") in api.calls()


async def test_a_pod_that_lands_away_from_its_volume_is_given_up_and_the_volume_with_it():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1"))})
    with pytest.raises(OfferGone, match="landed in 'EU-RO-1', not in US-KS-2"):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    calls = api.calls()
    assert calls.index(("DELETE", "/v2/pods/pod1")) < calls.index(("DELETE", "/v2/network-volumes/vol1"))


async def test_a_pod_landing_away_from_an_existing_volume_leaves_the_volume():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1"))})
    with pytest.raises(OfferGone, match="landed in 'EU-RO-1'"):
        await provider(api).create(await a_secure_offer(), with_volume(volume_id="vol1", location="US-KS-2"), None)
    assert ("DELETE", "/v2/pods/pod1") in api.calls()
    assert not any(p.startswith("/v2/network-volumes") for _, p in api.calls()), "not this create's to delete"


async def test_an_answer_that_does_not_say_where_is_taken_as_landed_and_said(caplog):
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId=None))})
    with caplog.at_level(logging.WARNING, logger="gpm.runpod"):
        instance = await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    assert instance.location == "US-KS-2" and instance.volume_id == "vol1"
    assert "does not say which data center" in caplog.text


async def test_a_community_offer_with_a_volume_is_refused_before_anything_is_asked():
    api = Api()
    community = dataclasses.replace(await a_secure_offer(), offer_id="COMMUNITY:NVIDIA Test 1:1",
                                    machine_id="COMMUNITY:NVIDIA Test 1:1")
    with pytest.raises(ProviderError, match="only on a Secure Cloud pod"):
        await provider(api).create(community, with_volume(size_gb=40), None)
    assert api.seen == []


async def test_an_offer_with_nowhere_a_volume_can_follow_is_a_gone_offer_asking_nothing():
    api = Api()
    with pytest.raises(OfferGone, match="no data center that takes a network volume"):
        await provider(api).create(await a_secure_offer(locations=()), with_volume(size_gb=40), None)
    assert api.seen == []


async def test_a_volume_above_the_providers_ceiling_is_refused_before_anything_is_asked():
    api = Api()
    with pytest.raises(ProviderError, match="at most 4096 GB"):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=5000), None)
    assert api.seen == []


async def test_a_volume_refused_for_a_rule_is_not_a_gone_offer():
    api = Api(**{"POST_/v2/network-volumes": problem(400, "name too long")})
    with pytest.raises(ProviderError, match="refused the volume") as refused:
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    assert not isinstance(refused.value, OfferGone)
    assert ("POST", "/v2/pods") not in api.calls()


async def test_an_unanswered_volume_create_deletes_only_the_volume_it_made():
    """Names need not be unique: one of the same name that was there before is not touched."""
    listings = iter([
        [volume("old", dc="US-KS-2")],
        [volume("old", dc="US-KS-2"), volume("new", dc="US-KS-2"), volume("other", dc="US-TX-3")],
    ])
    api = Api(**{"GET_/v2/network-volumes": lambda r: httpx.Response(200, json={"networkVolumes": next(listings)}),
                 "POST_/v2/network-volumes": problem(502, "upstream failure"),
                 "DELETE_/v2/network-volumes/new": httpx.Response(204)})
    with pytest.raises(ProviderUnavailable, match="created volume new, which has been deleted"):
        await provider(api).create(await a_secure_offer(), with_volume(size_gb=40), None)
    deleted = [p for m, p in api.calls() if m == "DELETE"]
    assert deleted == ["/v2/network-volumes/new"]
    assert ("POST", "/v2/pods") not in api.calls()


# --- the volumes ---


async def test_volumes_are_listed_by_label_with_their_data_center_and_price():
    listing = {"networkVolumes": [volume("v1", "gpm/p/w/models", 40, "US-KS-2"),
                                  volume("v2", "someone-else", 100, "EU-RO-1")]}
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=listing)

    (found,) = await provider(handler).list_volumes("gpm/p/")
    assert seen == ["/v2/network-volumes"]
    assert (found.volume_id, found.label, found.size_gb) == ("v1", "gpm/p/w/models", 40)
    assert found.location == found.machine_id == "US-KS-2"
    assert found.hourly == pytest.approx(40 * 0.07 / 720)
    assert math.isclose(found.hourly * 720, 2.8)


async def test_a_volume_listing_that_cannot_be_read_is_refused_not_read_as_empty():
    with pytest.raises(ProviderUnavailable, match="no `networkVolumes` list"):
        await provider(lambda r: httpx.Response(200, json={})).list_volumes("gpm/")
    with pytest.raises(ProviderUnavailable):
        await provider(lambda r: problem(503, "down")).list_volumes("gpm/")


async def test_deleting_a_volume_is_idempotent():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(204) if request.url.path.endswith("/v1") else problem(404, "not found")

    await provider(handler).delete_volume("v1")
    await provider(handler).delete_volume("v2")
    assert seen == [("DELETE", "/v2/network-volumes/v1"), ("DELETE", "/v2/network-volumes/v2")]
    with pytest.raises(ProviderError):
        await provider(lambda r: problem(409, "still mounted")).delete_volume("v1")


# --- the listing ---


async def test_every_page_is_read_and_only_this_pools_label_kept():
    pages = {
        None: {"pods": [pod("1", "p/a"), pod("2", "someone-else/x")],
               "pagination": {"nextCursor": "c2", "hasNextPage": True}},
        "c2": {"pods": [pod("3", "p/b", status="EXITED"), pod("4", "p/c", status="TERMINATED")],
               "pagination": {"nextCursor": None, "hasNextPage": False}},
    }
    cursors = []

    def handler(request):
        assert request.url.path == "/v2/pods"
        cursors.append(request.url.params.get("cursor"))
        return httpx.Response(200, json=pages[request.url.params.get("cursor")])

    found = await provider(handler).list_instances("p/")
    assert [i.instance_id for i in found] == ["1", "3"], "stopped kept; terminated is gone"
    assert cursors == [None, "c2"]
    assert found[0].machine_id == "SECURE:NVIDIA GeForce RTX 4090:1" and found[0].label == "p/a"
    assert found[0].location == "US-KS-2", "where it runs, as the pod says"


async def test_a_listing_that_never_ends_is_refused_rather_than_half_believed():
    def handler(request):
        return httpx.Response(200, json={"pods": [pod()], "pagination": {"nextCursor": "more", "hasNextPage": True}})

    api = provider(handler)
    api.max_instance_pages = 3
    with pytest.raises(ProviderUnavailable, match="partial list"):
        await api.list_instances("p/")


async def test_a_listing_with_no_pods_list_or_no_cursor_is_refused():
    with pytest.raises(ProviderUnavailable, match="no `pods` list"):
        await provider(lambda r: httpx.Response(200, json={"message": "moved"})).list_instances("p/")
    broken = {"pods": [], "pagination": {"nextCursor": None, "hasNextPage": True}}
    with pytest.raises(ProviderUnavailable, match="no cursor"):
        await provider(lambda r: httpx.Response(200, json=broken)).list_instances("p/")


async def test_a_redirect_is_never_read_as_the_answer():
    with pytest.raises(ProviderUnavailable, match="redirect"):
        await provider(lambda r: httpx.Response(302, headers={"location": "/x"}, json={"pods": []})).list_instances("p/")


# --- state ---


@pytest.mark.parametrize("said, state", [
    ("RUNNING", InstanceState.RUNNING), ("PROVISIONING", InstanceState.SCHEDULING),
    ("STARTING", InstanceState.SCHEDULING), ("EXITED", InstanceState.STOPPED),
    ("ERROR", InstanceState.STOPPED), ("TERMINATED", InstanceState.GONE),
])
async def test_status_maps_the_providers_states(said, state):
    status = await provider(lambda r: httpx.Response(200, json=pod(status=said))).status(Instance("pod1"))
    assert status.state == state
    assert status.detail == f"status {said}"


async def test_a_pod_the_provider_no_longer_knows_is_gone():
    status = await provider(lambda r: problem(404, "pod not found")).status(Instance("pod1"))
    assert status.state == InstanceState.GONE


async def test_status_carries_the_rate_and_the_start_up_material():
    status = await provider(lambda r: httpx.Response(200, json=pod(cost=0.74))).status(Instance("pod1"))
    assert status.bid_hourly == 0.74 and status.startup_material is True and status.stopped_by_provider is None
    lost = await provider(lambda r: httpx.Response(200, json=pod(args="", cost=0))).status(Instance("pod1"))
    assert lost.startup_material is False and lost.bid_hourly is None


async def test_the_connection_is_ssh_direct_never_the_proxy():
    info = await provider(lambda r: httpx.Response(200, json=pod())).connection(Instance("pod1"))
    assert (info.ssh_host, info.ssh_port, info.ssh_user) == ("195.26.233.3", 34446, "root")
    assert info.public_url is None


async def test_the_connection_falls_back_to_the_runtime_port_mapping():
    entry = pod(ssh={"proxy": None, "direct": None},
                runtime={"ports": [{"private": 11434, "public": 4000, "ip": "1.2.3.4", "type": "tcp"},
                                   {"private": 22, "public": 40022, "ip": "1.2.3.4", "type": "tcp"}]})
    info = await provider(lambda r: httpx.Response(200, json=entry)).connection(Instance("pod1"))
    assert (info.ssh_host, info.ssh_port) == ("1.2.3.4", 40022)
    none = await provider(lambda r: httpx.Response(200, json=pod(ssh={"proxy": None, "direct": None}))).connection(
        Instance("pod1"))
    assert none.ssh_host is None


async def test_status_and_connection_share_one_fetch():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json=pod())

    api = provider(handler)
    await api.status(Instance("pod1"))
    await api.connection(Instance("pod1"))
    assert calls == ["/v2/pods/pod1"]


# --- park, resume, destroy ---


async def test_stop_and_start_are_actions_on_the_pod():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.read())))
        return httpx.Response(200, json=pod())

    api = provider(handler)
    await api.stop(Instance("pod1"))
    await api.start(Instance("pod1"))
    assert seen == [("/v2/pods/pod1/action", {"action": "stop"}), ("/v2/pods/pod1/action", {"action": "start"})]


async def test_a_start_whose_gpu_was_taken_raises():
    with pytest.raises(ProviderError, match="could not be started"):
        await provider(lambda r: problem(400, "no GPUs free on this machine")).start(Instance("pod1"))


async def test_stopping_a_stopped_pod_is_not_an_error():
    def handler(request):
        if request.method == "POST":
            return problem(409, "action not valid for current status")
        return httpx.Response(200, json=pod(status="EXITED"))

    await provider(handler).stop(Instance("pod1"))


async def test_destroy_is_idempotent():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return problem(404, "pod not found")

    await provider(handler).destroy(Instance("pod1"))
    assert seen == [("DELETE", "/v2/pods/pod1")]
    with pytest.raises(ProviderError):
        await provider(lambda r: problem(409, "cluster member")).destroy(Instance("pod1"))


async def test_destroying_forgets_what_was_remembered():
    def handler(request):
        if request.method == "DELETE":
            return httpx.Response(204)
        return problem(404, "pod not found")

    api = provider(handler)
    api._instances["pod1"] = (10**12, pod())
    await api.destroy(Instance("pod1"))
    assert (await api.status(Instance("pod1"))).state == InstanceState.GONE


async def test_set_bid_is_refused():
    with pytest.raises(ProviderError):
        await provider(lambda r: httpx.Response(200)).set_bid(Instance("pod1"), 0.5)


# --- money ---

# The records as RunPod's `GET /v2/billing/pods` gives them (read live 2026-12-09, D318).
BILLING = {"records": [
    {"podId": "pod1", "startTime": "2026-06-01T00:00:00Z", "endTime": "2026-06-02T00:00:00Z",
     "gpuAmount": 1.0, "diskAmount": 0.25, "cpuAmount": 0, "diskSpaceBilledGb": 40, "timeBilledMs": 3600000,
     "totalAmount": 1.25},
    {"podId": "pod1", "startTime": "2026-06-02T00:00:00Z", "endTime": "2026-06-03T00:00:00Z",
     "gpuAmount": 0.4, "diskAmount": 0.1, "cpuAmount": 0, "diskSpaceBilledGb": 40, "timeBilledMs": 1440000,
     "totalAmount": 0.5},
    {"podId": "pod2", "startTime": "2026-06-02T00:00:00Z", "endTime": "2026-06-03T00:00:00Z",
     "gpuAmount": 9.0, "diskAmount": 0, "cpuAmount": 0, "diskSpaceBilledGb": 0, "timeBilledMs": 7200000,
     "totalAmount": 9.0},
]}


def billing_api(seen):
    """`GET /v2/billing/pods` as RunPod answers it: a window's start without its end — or an end
    without its start — is refused, in its own words (found live 2026-12-09, D318); with both,
    or with neither, the records."""
    def handler(request):
        seen.append(request)
        assert request.url.path == "/v2/billing/pods"
        if ("startTime" in request.url.params) != ("endTime" in request.url.params):
            return httpx.Response(400, headers={"content-type": "application/problem+json"}, json={
                "detail": "startTime and endTime must be provided together", "status": 400, "title": "Bad Request"})
        return httpx.Response(200, json=BILLING)
    return handler


async def test_charges_are_the_pods_billing_records_summed_and_fetched_once_per_pass():
    seen = []
    api = provider(billing_api(seen))
    charges = await api.reported_charges(Instance("pod1"))
    assert charges.total == pytest.approx(1.75) and charges.currency == "USD"
    assert (await api.reported_charges(Instance("pod2"))).total == 9.0
    assert await api.reported_charges(Instance("pod3")) is None, "no record is None, not zero"
    assert len(seen) == 1 and seen[0].url.path == "/v2/billing/pods"
    assert seen[0].url.params["bucketSize"] == "day" and seen[0].url.params["startTime"].endswith("T00:00:00Z")


async def test_the_billing_window_is_asked_with_its_end_the_start_of_tomorrow():
    """Found live (D318): the window was asked with its start alone, which RunPod refuses —
    so no RunPod charge was ever read, and the owner's ledger held 258 estimates and no report."""
    seen = []
    await provider(billing_api(seen)).reported_charges(Instance("pod1"))
    params = seen[0].url.params
    today = datetime.datetime.now(datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    assert params["endTime"] == (today + datetime.timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert params["startTime"] == (today - datetime.timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")


async def test_a_refused_billing_read_is_an_error_in_runpods_words_never_no_figure():
    """What the supervisor says when the read fails (D318) is this error's text."""
    def refused(request):
        return httpx.Response(400, headers={"content-type": "application/problem+json"}, json={
            "detail": "startTime and endTime must be provided together", "status": 400, "title": "Bad Request"})

    with pytest.raises(ProviderError, match="startTime and endTime must be provided together"):
        await provider(refused).reported_charges(Instance("pod1"))


async def test_billing_without_its_records_is_refused():
    with pytest.raises(ProviderUnavailable):
        await provider(lambda r: httpx.Response(200, json={})).reported_charges(Instance("pod1"))


def account_handler(graphql, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        if request.url.path == "/graphql":
            return graphql(request) if callable(graphql) else graphql
        assert request.url.path == "/v2/pods"
        return httpx.Response(200, json={"pods": [], "pagination": {"nextCursor": None, "hasNextPage": False}})
    return handler


async def test_the_balance_comes_from_graphql_and_only_the_balance():
    seen = []
    balance = httpx.Response(200, json={"data": {"myself": {"clientBalance": 12.5}}})
    status = await provider(account_handler(balance, seen)).account()
    assert status.credential_valid is True and status.credit_remaining == 12.5
    graphql = [r for r in seen if r.url.path == "/graphql"]
    assert len(graphql) == 1 and str(graphql[0].url) == "https://api.runpod.io/graphql"
    assert json.loads(graphql[0].read()) == {"query": "query { myself { clientBalance } }"}
    assert graphql[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize("graphql", [
    httpx.Response(500, json={}),
    httpx.Response(401, json={}),
    httpx.Response(200, json={"errors": [{"message": "nope"}]}),
    httpx.Response(200, text="not json"),
])
async def test_a_balance_that_cannot_be_read_leaves_the_credential_valid(graphql):
    status = await provider(account_handler(graphql)).account()
    assert status.credential_valid is True and status.credit_remaining is None
    assert status.detail and "balance not read" in status.detail


async def test_a_balance_read_that_fails_in_transit_is_unknown_too():
    def graphql(request):
        raise httpx.ConnectError("unreachable")

    status = await provider(account_handler(graphql)).account()
    assert status.credential_valid is True and status.credit_remaining is None


async def test_a_refused_credential_is_typed():
    with pytest.raises(ProviderAuthError):
        await provider(lambda r: problem(401, "invalid bearer token")).account()


async def test_rate_limiting_is_typed_and_its_retry_after_honoured():
    calls = []

    def handler(request):
        calls.append(1)
        return problem(429, "rate limit exceeded for the minute window", **{"Retry-After": "12"})

    api = provider(handler)
    with pytest.raises(ProviderRateLimited, match="12s") as limited:
        await api.list_instances("p/")
    assert limited.value.retry_after_s == 12
    with pytest.raises(ProviderRateLimited, match="asked for"):
        await api.list_instances("p/")
    assert len(calls) == 1, "no call before the provider's Retry-After has passed"


# --- logs ---


async def test_boot_logs_are_the_tail_of_the_event_streams_data_lines():
    seen = []
    stream = (
        "id: 2026-06-01T12:02:01Z/1\n"
        'data: {"ts":"2026-06-01T12:02:01Z","source":"system","line":"pulling image"}\n\n'
        "id: 2026-06-01T12:02:02Z/2\n"
        'data: {"ts":"2026-06-01T12:02:02Z","source":"container","line":"starting engine"}\n\n'
        ": keep-alive\n\n"
        'data: {"ts":"2026-06-01T12:02:03Z","source":"container","line":"listening"}\n\n'
    )

    def handler(request):
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream)

    logs = await provider(handler).instance_logs(Instance("pod1"), tail=2)
    assert logs == "starting engine\nlistening"
    assert seen[0].url.path == "/v2/pods/pod1/logs" and seen[0].url.params["tail"] == "2"
    everything = await provider(handler).instance_logs(Instance("pod1"))
    assert everything.splitlines()[0] == "[system] pulling image"


async def test_boot_logs_that_cannot_be_read_are_none():
    assert await provider(lambda r: problem(404, "pod not found")).instance_logs(Instance("pod1")) is None
    assert await provider(lambda r: httpx.Response(200, text="")).instance_logs(Instance("pod1")) is None

    def broken(request):
        raise httpx.ReadTimeout("slow")

    assert await provider(broken).instance_logs(Instance("pod1")) is None


# --- the credential ---


async def test_a_handed_credential_is_the_one_sent_and_a_new_one_is_used_at_once(monkeypatch):
    """D134: the supervisor hands the plug-in its credential; the environment is not read."""
    monkeypatch.setenv("RUNPOD_API_KEY", "from-the-environment")
    seen = []

    def answer(request):
        seen.append(request.headers["authorization"])
        if request.url.path == "/graphql":
            return httpx.Response(200, json={"data": {"myself": {"clientBalance": 1.0}}})
        return httpx.Response(200, json={"pods": [], "pagination": {"nextCursor": None, "hasNextPage": False}})

    real = httpx.AsyncClient
    monkeypatch.setattr("gpm_server.providers.runpod.httpx.AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    api = RunPodProvider()
    assert api.credential_env == "RUNPOD_API_KEY"
    api.set_credential("handed-first")
    await api.account()
    api.set_credential("handed-second")
    await api.account()
    assert seen == ["Bearer handed-first"] * 2 + ["Bearer handed-second"] * 2
    assert "from-the-environment" not in " ".join(seen)
    api.set_credential(None)
    with pytest.raises(ProviderAuthError, match="no credential is set"):
        await api.account()


async def test_the_account_credential_is_never_read_from_configuration(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(ProviderAuthError, match="no credential is set"):
        _ = RunPodProvider(api_key="in-the-settings").client


async def test_the_api_key_variable_is_a_setting(monkeypatch):
    monkeypatch.setenv("OTHER_RUNPOD_KEY", "x" * 8)
    api = RunPodProvider(api_key_env="OTHER_RUNPOD_KEY")
    assert api.credential_env == "OTHER_RUNPOD_KEY"
    assert api.client.headers["authorization"] == "Bearer " + "x" * 8
    await api.aclose()


def test_how_it_presents_itself():
    from gpm_server.providers import presentation

    shown = presentation(RunPodProvider, "runpod")
    assert shown["display_name"] == "RunPod" and shown["interface_version"] == "2"
    assert shown["icon_url"] is None  # its mark is the console's own (D276)
    assert shown["endpoint_settings"] == ["base_url", "graphql_url"]
    assert shown["offered"] is True and shown["takes_credential"] is True
    caps = shown["capabilities"]
    assert caps["interruptible"] is False and caps["parkable"] is True and caps["self_terminate"] is True
    assert caps["reports_charges"] and caps["direct_port_mapping"] and caps["reports_instance_logs"]
    # D139: network volumes, one data center's, for any pod there.
    assert caps["volumes"] is True and caps["volume_reach"] == "data_center"
    assert RunPodProvider.capabilities.reach == "data_center"


def test_it_is_installed_under_its_name():
    from gpm_server.providers.base import available_providers

    assert available_providers()["runpod"].load() is RunPodProvider


# --- what goes on the host ---


def test_the_self_terminate_request_uses_only_the_pods_own_key_and_id():
    request = RunPodProvider().self_terminate_request("destroy")
    assert request.method == "DELETE"
    assert request.url == "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"
    assert request.headers == {"Authorization": "Bearer $RUNPOD_API_KEY"}
    assert request.body is None


def test_the_self_terminate_request_never_carries_a_credential(monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "account-key-in-env")
    api = RunPodProvider()
    api.set_credential("handed-account-key")
    for action in ("destroy", "stop"):
        text = repr(api.self_terminate_request(action))
        assert "account-key-in-env" not in text and "handed-account-key" not in text
    stop = api.self_terminate_request("stop")
    assert stop.method == "POST" and stop.url.endswith("/pods/$RUNPOD_POD_ID/action")
    assert json.loads(stop.body) == {"action": "stop"}


async def test_a_private_images_login_is_saved_with_runpod_once_and_named_on_each_pod():
    """D183: `POST /v2/registries` once per login, its id as the pod's `registry`."""
    from gpm_server.providers import RunPodProvider as Provider
    from gpm_server.registry_logins import RegistryLogin

    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.read() or b"null")))
        if request.url.path == "/v2/registries":
            return httpx.Response(201, json={"id": "reg42", "name": "x"})
        return httpx.Response(201, json=pod(status="PROVISIONING"))

    login = RegistryLogin("ghcr.io", "me", "not-a-real-password", key="test-login-key")
    p = provider(handler)
    offer = await an_offer(min_gpus=1)
    await p.create(offer, SPEC, None, registry_login=login)
    await p.create(offer, SPEC, None, registry_login=login)
    registries = [body for method, path, body in seen if path == "/v2/registries"]
    assert len(registries) == 1, "saved once, then named"
    assert registries[0]["username"] == "me" and registries[0]["password"] == "not-a-real-password"
    assert registries[0]["name"] == "gpm-test-login-key", "named by the login's random key, nothing of the password"
    pods = [body for method, path, body in seen if path == "/v2/pods"]
    assert [b["registry"] for b in pods] == ["reg42", "reg42"]
    assert all("not-a-real-password" not in json.dumps(b) for b in pods)
    assert Provider.capabilities.private_images


async def test_a_login_runpod_already_keeps_is_found_by_its_name():
    from gpm_server.registry_logins import RegistryLogin

    names = []

    def handler(request):
        if request.method == "POST" and request.url.path == "/v2/registries":
            names.append(json.loads(request.read())["name"])
            return httpx.Response(400, json={"error": "a registry auth with this name already exists"})
        if request.method == "GET" and request.url.path == "/v2/registries":
            return httpx.Response(200, json=[{"id": "other", "name": "gpm-else"}, {"id": "reg7", "name": names[0]}])
        body = json.loads(request.read())
        assert body["registry"] == "reg7"
        return httpx.Response(201, json=pod(status="PROVISIONING"))

    await provider(handler).create(await an_offer(min_gpus=1), SPEC, None,
                                   registry_login=RegistryLogin("ghcr.io", "me", "not-a-real-password"))


async def test_a_credential_deleted_in_the_account_is_asked_for_again_after_a_failed_create():
    from gpm_server.registry_logins import RegistryLogin

    made, fail = [], [True]

    def handler(request):
        if request.url.path == "/v2/registries":
            made.append(1)
            return httpx.Response(201, json={"id": f"reg{len(made)}"})
        if fail[0]:
            fail[0] = False
            return httpx.Response(400, json={"error": "registry auth not found"})
        return httpx.Response(201, json=pod(status="PROVISIONING"))

    p = provider(handler)
    login = RegistryLogin("ghcr.io", "me", "not-a-real-password", key="k" * 20)
    offer = await an_offer(min_gpus=1)
    with pytest.raises(Exception):
        await p.create(offer, SPEC, None, registry_login=login)
    await p.create(offer, SPEC, None, registry_login=login)
    assert len(made) == 2, "the stale id was forgotten and the login saved again"


async def test_a_registry_answer_that_is_not_json_is_a_provider_error():
    from gpm_server.providers.base import ProviderError
    from gpm_server.registry_logins import RegistryLogin

    def handler(request):
        return httpx.Response(201, content=b"<html>ok</html>")

    with pytest.raises(ProviderError, match="gave no id"):
        await provider(handler).create(await an_offer(min_gpus=1), SPEC, None,
                                       registry_login=RegistryLogin("ghcr.io", "me", "x", key="k" * 20))


# --- a least CUDA version (D301) ---


def cuda_row(gpu_id, versions, **more):
    return {**row(gpu_id=gpu_id, name=gpu_id, community=False, **more),
            "cudaVersions": [{"available": free, "version": version} for version, free in versions]}


async def test_a_search_at_a_least_cuda_scopes_the_catalog_and_says_the_least_each_type_is_free_at():
    seen = []
    rows = [cuda_row("newer", [("12.8", True), ("13.0", False), ("13.2", True)]),
            cuda_row("older", [("12.4", True), ("13.0", False)]),
            cuda_row("unlisted", []),
            {**cuda_row("other-maker", [("13.0", True)]), "manufacturer": "AMD"}]
    del rows[2]["cudaVersions"]
    offers = await provider(catalog(*rows, seen=seen)).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_cuda_version="13.0"))
    assert all(r.url.params["minCudaVersion"] == "13.0" for r in seen)
    found = {o.offer_id.split(":")[1]: o.cuda_version for o in offers}
    # Free only on hosts older than asked: no offer. Listing none says nothing of CUDA: no offer,
    # whatever the stock was scoped to. Another maker's card runs no CUDA: no offer.
    assert found == {"newer": "13.2"}
    assert all(o.driver_version is None for o in offers)


async def test_the_real_catalogs_cuda_versions_are_read():
    offers = await provider(catalog()).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_cuda_version="13.0"))
    found = {o.offer_id: o.cuda_version for o in offers}
    assert found["SECURE:NVIDIA GeForce RTX 4090:1"] == "13.0"
    assert all(tuple(map(int, v.split("."))) >= (13, 0) for v in found.values())
    rows = {r["id"]: r for r in CATALOG["gpus"]}
    for offer_id in found:
        row = rows[offer_id.split(":")[1]]
        assert row["manufacturer"] == "NVIDIA", offer_id
        assert any(v["available"] and v["version"] == found[offer_id] for v in row["cudaVersions"]), offer_id
    # The catalog's AMD rows and its `unknown` row list no CUDA versions: none is offered at a CUDA.
    assert not [o for o in found if "AMD" in o or ":unknown:" in o]
    everything = {o.offer_id for o in await provider(catalog()).search_offers(ON_DEMAND)}
    assert any("AMD" in o for o in everything), "offered where no CUDA is asked, as before"


async def test_an_offer_says_the_platform_its_cards_run_by_their_maker():
    rows = [row(gpu_id="nv", community=False), {**row(gpu_id="amd", community=False), "manufacturer": "AMD"},
            {**row(gpu_id="who", community=False), "manufacturer": "UNKNOWN"}]
    offers = await provider(catalog(*rows)).search_offers(ON_DEMAND)
    assert {o.offer_id.split(":")[1]: o.accelerator for o in offers} == {"nv": "cuda", "amd": "rocm", "who": None}


async def test_a_slice_of_a_card_says_so_and_is_left_out_where_whole_cards_are_asked():
    """D301: the catalog names a MIG slice by its card and profile. A whole-card search — for an
    engine sized by its card's memory as `nvidia-smi` reads it — leaves every one out."""
    every = await provider(catalog()).search_offers(ON_DEMAND)
    slices = {o.offer_id.split(":")[1] for o in every if o.card_slice}
    assert slices and all(" MIG " in t for t in slices)
    assert not [o for o in every if not o.card_slice and " MIG " in o.offer_id]
    whole = await provider(catalog()).search_offers(OfferQuery(on_demand=True, interruptible=False, whole_cards=True))
    assert whole and not [o for o in whole if o.card_slice or " MIG " in o.offer_id]


async def test_a_search_without_a_least_cuda_asks_and_says_none():
    seen = []
    offers = await provider(catalog(cuda_row("newer", [("13.2", True)]), seen=seen)).search_offers(ON_DEMAND)
    assert all("minCudaVersion" not in r.url.params for r in seen)
    assert [o.cuda_version for o in offers] == [None], "an offer that says nothing of its driver is refused for CUDA"


async def test_a_search_for_one_card_at_most_never_asks_for_more():
    seen = []
    assert await provider(catalog(seen=seen)).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_gpus=2, max_gpus=1)) == []
    assert seen == []


async def test_an_amd_type_of_the_recorded_catalog_is_found_by_a_search_for_rocm_and_created_with_its_image():
    """D309: Ollama's machines on AMD's cards. The recorded catalog's MI300X — out of
    stock when it was recorded, put in stock here — is offered to a search for `rocm`, as AMD's,
    saying no CUDA, no compute capability and no driver; and its pod is created from the image it
    was searched for, with nothing asked of an AMD type that is not asked of NVIDIA's."""
    rows = [dict(r, availability="HIGH") if r["id"] == "AMD Instinct MI300X OAM" else r for r in CATALOG["gpus"]]
    rocm = dataclasses.replace(ON_DEMAND, accelerators=("rocm",))
    offers = await provider(catalog(*rows)).search_offers(rocm)
    assert [o.offer_id for o in offers] == ["SECURE:AMD Instinct MI300X OAM:1", "SECURE:AMD Instinct MI350 OAM:1"]
    mi300x = offers[0]
    assert (mi300x.accelerator, mi300x.gpu_memory_gb, mi300x.gpus) == ("rocm", 192, 1)
    assert (mi300x.cuda_version, mi300x.compute_capability, mi300x.driver_version) == (None, None, None)

    api = Api()
    await provider(api).create(mi300x, dataclasses.replace(SPEC, image="ollama/ollama:0.40.15-rocm"), None)
    body = api.body("POST", "/v2/pods")
    assert body["gpu"] == {"id": "AMD Instinct MI300X OAM", "count": 1}, "no CUDA asked of it"
    assert (body["cloud"], body["image"]) == ("SECURE", "ollama/ollama:0.40.15-rocm")


async def test_a_pod_is_created_held_to_the_least_cuda_its_offer_was_searched_at():
    api = Api()
    await provider(api).create(await an_offer(), dataclasses.replace(SPEC, min_cuda_version="13.0"), None)
    assert api.body("POST", "/v2/pods")["gpu"] == {"id": "NVIDIA Test 1", "count": 1, "minCudaVersion": "13.0"}
    api = Api()
    await provider(api).create(await an_offer(), SPEC, None)
    assert "minCudaVersion" not in api.body("POST", "/v2/pods")["gpu"]


# --- a card's compute capability, from NVIDIA's table (D301) ---


def test_every_nvidia_type_in_the_real_catalog_has_its_compute_capability():
    """The catalog says no capability: every NVIDIA type it lists is in the table, a slice its card's."""
    from gpm_server.providers.runpod import _compute_capability

    nvidia = [r["id"] for r in CATALOG["gpus"] if r["manufacturer"] == "NVIDIA"]
    assert nvidia and [t for t in nvidia if _compute_capability(t) is None] == []
    assert _compute_capability("Tesla V100-SXM2-16GB") == "7.0"
    assert _compute_capability("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb") == "12.0"
    assert _compute_capability("NVIDIA B300 SXM6 AC MIG 1g.34gb") == "10.3"
    assert _compute_capability("NVIDIA Some Card Not Yet Listed") is None


#: One type of each generation the table names, with its capability as NVIDIA's own pages give it
#: (developer.nvidia.com/cuda-gpus): an edit that moves a generation is caught, and a generation
#: added to the table without one here fails the test below.
ONE_OF_EACH = {"Tesla V100-PCIE-16GB": "7.0", "NVIDIA A100-SXM4-80GB": "8.0", "NVIDIA A40": "8.6",
               "NVIDIA RTX 6000 Ada Generation": "8.9", "NVIDIA H100 80GB HBM3": "9.0", "NVIDIA B200": "10.0",
               "NVIDIA B300 SXM6 AC": "10.3", "NVIDIA GeForce RTX 5090": "12.0"}


def test_each_capability_the_table_names_is_pinned_by_one_type_of_its_generation():
    from gpm_server.providers.runpod import _COMPUTE_CAPABILITY, _compute_capability

    assert {gpu: _compute_capability(gpu) for gpu in ONE_OF_EACH} == ONE_OF_EACH
    assert set(_COMPUTE_CAPABILITY.values()) == set(ONE_OF_EACH.values()), "a capability with no type pinned"


async def test_an_offer_says_its_cards_compute_capability_and_a_search_with_a_floor_keeps_only_those_at_it():
    offers = {o.offer_id.split(":")[1]: o for o in await provider(catalog()).search_offers(ON_DEMAND)}
    assert offers["NVIDIA GeForce RTX 4090"].compute_capability == "8.9"
    assert all(o.compute_capability is None for t, o in offers.items() if "AMD" in t), "not NVIDIA's: no capability"
    floored = await provider(catalog()).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_compute_capability="8.0"))
    assert floored and all(tuple(map(int, o.compute_capability.split("."))) >= (8, 0) for o in floored)
    assert not [o for o in floored if "V100" in o.offer_id], "Volta, 7.0, is below the floor"


async def test_a_type_not_in_the_table_is_not_offered_where_a_capability_is_asked():
    rows = [cuda_row("NVIDIA GeForce RTX 4090", [("13.0", True)]), cuda_row("NVIDIA Next Card", [("13.0", True)])]
    asked = OfferQuery(on_demand=True, interruptible=False, min_compute_capability="7.5", min_cuda_version="13.0")
    assert [o.offer_id.split(":")[1] for o in await provider(catalog(*rows)).search_offers(asked)] == [
        "NVIDIA GeForce RTX 4090"]
    unasked = await provider(catalog(*rows)).search_offers(ON_DEMAND)
    assert {o.offer_id.split(":")[1]: o.compute_capability for o in unasked} == {
        "NVIDIA GeForce RTX 4090": "8.9", "NVIDIA Next Card": None}


# --- the machine's own memory (D301) ---


async def test_a_search_for_machine_memory_scopes_the_catalog_per_card_and_says_the_least_the_pod_gets():
    seen = []
    offers = await provider(catalog(row(community=False), seen=seen)).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_ram_gb=30.4))
    assert seen and {r.url.params["minRamPerGpu"] for r in seen} == {"31"}, "whole GB, never below what was asked"
    assert [o.ram_gb for o in offers] == [31.0]
    seen.clear()
    (two,) = await provider(catalog(row(community=False), seen=seen)).search_offers(
        OfferQuery(on_demand=True, interruptible=False, min_gpus=2, min_ram_gb=61))
    assert seen[0].url.params["minRamPerGpu"] == "31", "per card: the catalog multiplies it by the cards"
    assert two.ram_gb == 62.0


async def test_a_search_for_no_machine_memory_asks_none_and_says_none():
    seen = []
    offers = await provider(catalog(row(community=False), seen=seen)).search_offers(ON_DEMAND)
    assert all("minRamPerGpu" not in r.url.params for r in seen)
    assert [o.ram_gb for o in offers] == [None], "the pool does not guess a machine's memory"


async def test_a_pod_is_created_held_to_the_machine_memory_its_offer_was_searched_at():
    api = Api()
    await provider(api).create(await an_offer(min_ram_gb=31), dataclasses.replace(SPEC, min_ram_gb=31.0), None)
    assert api.body("POST", "/v2/pods")["gpu"] == {"id": "NVIDIA Test 1", "count": 1, "minRamPerGpu": 31}
    api = Api()
    await provider(api).create(await an_offer(min_gpus=2), dataclasses.replace(SPEC, min_ram_gb=61.0), None)
    assert api.body("POST", "/v2/pods")["gpu"]["minRamPerGpu"] == 31
    api = Api()
    await provider(api).create(await an_offer(), SPEC, None)
    assert "minRamPerGpu" not in api.body("POST", "/v2/pods")["gpu"]


# --- the country a pod is in (D392) ---


def stocked(*places, **more):
    """A GPU type in stock in these data centers."""
    return {**row(**more), "dataCenters": [{"id": p, "availability": "LOW"} for p in places]}


def in_countries(*codes, **more):
    return dataclasses.replace(ON_DEMAND, allowed_countries=tuple(codes), **more)


@pytest.mark.parametrize("name, country", [
    ("US-KS-2", "US"), ("CA-MTL-1", "CA"), ("EU-RO-1", "RO"), ("EUR-IS-1", "IS"), ("AP-JP-1", "JP"),
    ("OC-AU-1", "AU"), ("SEA-SG-1", "SG"), ("US-CA-2", "US"),
    # Not one of the two forms known: no country, never a guess.
    ("EU-RO", None), ("XX-RO-1", None), ("EU-ZZ-1", None), ("DE-FRA-1", None), ("eu-ro-1", None), ("", None), (None, None),
])
def test_a_data_centers_name_says_its_country_or_none(name, country):
    assert _data_center_country(name) == country


async def test_a_limited_search_offers_each_allowed_country_apart_and_asks_the_catalog_for_them():
    seen = []
    p = provider(catalog(stocked("US-KS-2", "US-TX-3", "EU-RO-1", "CA-MTL-1"), seen=seen))
    offers = await p.search_offers(in_countries("RO", "US", verified_only=True))
    assert {(o.offer_id, o.country, o.locations) for o in offers} == {
        ("SECURE:NVIDIA Test 1:1@RO", "RO", ("EU-RO-1",)),
        ("SECURE:NVIDIA Test 1:1@US", "US", ("US-KS-2", "US-TX-3"))}
    assert {o.machine_id for o in offers} == {"SECURE:NVIDIA Test 1:1"}, "one class of machine"
    assert seen[0].url.params["countryCodes"] == "RO,US"


async def test_an_exclusion_goes_by_each_data_centers_own_country():
    seen = []
    p = provider(catalog(stocked("US-KS-2", "EU-RO-1"), seen=seen))
    offers = await p.search_offers(dataclasses.replace(ON_DEMAND, excluded_countries=("US",), verified_only=True))
    assert [o.country for o in offers] == ["RO"] and "countryCodes" not in seen[0].url.params
    alone = provider(catalog(stocked("US-KS-2")))
    assert await alone.search_offers(dataclasses.replace(ON_DEMAND, excluded_countries=("US",), verified_only=True)) == []


async def test_a_type_that_says_no_data_center_is_offered_with_no_country():
    offers = await provider(catalog(row())).search_offers(in_countries("US"))
    assert offers and {o.country for o in offers} == {None}, "for the pool to refuse, in words"


async def test_a_search_with_no_limit_offers_each_type_once_as_before():
    offers = await provider(catalog(stocked("US-KS-2", "EU-RO-1"))).search_offers(ON_DEMAND)
    assert sorted(o.offer_id for o in offers) == ["COMMUNITY:NVIDIA Test 1:1", "SECURE:NVIDIA Test 1:1"]
    assert {o.country for o in offers} == {None}


async def an_offer_in(country="US", places=("US-KS-2", "US-TX-3", "EU-RO-1")):
    (offer,) = await provider(catalog(stocked(*places))).search_offers(in_countries(country, verified_only=True))
    return offer


def quick(api):
    p = provider(api)
    p.landing_wait_s = 0.0
    return p


async def test_a_pod_is_asked_for_in_the_countrys_data_centers_alone_and_says_where_it_landed():
    api = Api()
    instance = await quick(api).create(await an_offer_in(), SPEC, None)
    assert api.body("POST", "/v2/pods")["dataCenterIds"] == ["US-KS-2", "US-TX-3"]
    assert (instance.country, instance.location) == ("US", "US-KS-2")
    assert ("DELETE", "/v2/pods/pod1") not in api.calls()


async def test_a_pod_that_lands_in_another_country_is_destroyed_and_never_handed_back():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1"))})
    with pytest.raises(LandedElsewhere, match="landed in 'EU-RO-1', and its offer was for US") as gone:
        await quick(api).create(await an_offer_in(), SPEC, None)
    assert (gone.value.instance.instance_id, gone.value.still_there) == ("pod1", False), "what it cost can be read"
    assert api.calls()[-1] == ("DELETE", "/v2/pods/pod1")


async def test_a_pod_whose_place_is_said_a_moment_later_is_read_again():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(status="PROVISIONING", dataCenterId=None)),
                 "GET_/v2/pods/pod1": httpx.Response(200, json=pod(dataCenterId="US-TX-3"))})
    instance = await quick(api).create(await an_offer_in(), SPEC, None)
    assert (instance.country, instance.location) == ("US", "US-TX-3")


async def test_a_pod_that_never_says_where_it_is_is_destroyed():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(status="PROVISIONING", dataCenterId=None)),
                 "GET_/v2/pods/pod1": httpx.Response(200, json=pod(dataCenterId=None))})
    with pytest.raises(LandedElsewhere, match="does not say which data center"):
        await quick(api).create(await an_offer_in(), SPEC, None)
    assert api.calls()[-1] == ("DELETE", "/v2/pods/pod1")


async def test_a_place_no_data_center_is_named_like_is_quoted_and_cut():
    odd = "EU-RO-1\n\x1b[31mERROR " + "x" * 5000
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId=odd)),
                 "GET_/v2/pods": httpx.Response(200, json={"pods": [pod(dataCenterId=odd)]})})
    with pytest.raises(LandedElsewhere) as gone:
        await quick(api).create(await an_offer_in(), SPEC, None)
    assert "\n" not in str(gone.value) and "\x1b" not in str(gone.value) and len(str(gone.value)) < 300
    (listed,) = await provider(api).list_instances("p/")
    assert len(listed.location) <= 40 and listed.location.isprintable() and listed.country is None


async def test_a_pod_elsewhere_that_cannot_be_destroyed_says_it_is_still_there():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1")),
                 "DELETE_/v2/pods/pod1": problem(500, "no")})
    with pytest.raises(LandedElsewhere, match="could not be destroyed") as gone:
        await quick(api).create(await an_offer_in(), SPEC, None)
    assert gone.value.still_there and gone.value.instance.instance_id == "pod1"


async def test_and_with_a_new_volume_that_cannot_be_deleted_either_it_still_says_so():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1")),
                 "DELETE_/v2/pods/pod1": problem(500, "no"), "DELETE_/v2/network-volumes/vol1": problem(500, "in use")})
    with pytest.raises(LandedElsewhere, match="could not be deleted") as gone:
        await quick(api).create(await an_offer_in(), with_volume(size_gb=20), None)
    assert gone.value.still_there and gone.value.instance.instance_id == "pod1"


async def test_a_volume_in_another_country_than_the_offer_is_never_followed():
    api = Api(**{"GET_/v2/network-volumes/vol1": httpx.Response(200, json=volume(dc="EU-RO-1"))})
    with pytest.raises(OfferGone, match="offered in US, and volume vol1 is in 'EU-RO-1'"):
        await quick(api).create(await an_offer_in(), with_volume(volume_id="vol1"), None)
    assert ("POST", "/v2/pods") not in api.calls()


async def test_a_pod_landing_elsewhere_with_a_new_volume_leaves_neither():
    api = Api(**{"POST_/v2/pods": httpx.Response(201, json=pod(dataCenterId="EU-RO-1"))})
    with pytest.raises(LandedElsewhere):
        await quick(api).create(await an_offer_in(), with_volume(size_gb=20), None)
    assert {("DELETE", "/v2/pods/pod1"), ("DELETE", "/v2/network-volumes/vol1")} <= set(api.calls())


async def test_a_pods_status_and_listing_say_its_country():
    api = Api(**{"GET_/v2/pods/pod1": httpx.Response(200, json=pod(dataCenterId="EU-RO-1")),
                 "GET_/v2/pods": httpx.Response(200, json={"pods": [pod(dataCenterId="EU-RO-1")]})})
    (instance,) = await provider(api).list_instances("p/")
    assert instance.country == "RO" and (await provider(api).status(instance)).country == "RO"
