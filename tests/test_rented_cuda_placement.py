"""A machine whose provider says no driver is judged by the CUDA version it is placed at (D-RUNPOD-CUDA).

Found live on 2026-12-11: the pool refused every RunPod offer for a vLLM machine before renting —
"driver: this machine reports nothing, and no release of the engine runs on it
(vllm/vllm-openai:v0.35.0 needs 580)". RunPod reports no driver; it places a pod by the CUDA
version of the host (`gpu.minCudaVersion`) and its catalog says per GPU type which CUDA versions are
free. Now the search asks for the CUDA at which the machine's image runs, an offer that says no
driver is judged by the CUDA it says, and the machine is created held to that CUDA — so it lands
only where the image runs. An offer that reports its driver is judged by its driver, as before.

The fake provider, and RunPod's plug-in over a stubbed HTTP answer built from its real catalog: no
network, no credential, nothing rented.
"""

from __future__ import annotations

import json
import pathlib

import httpx
import pytest
import test_rented_maker_match
from gpm_server import engine_images
from gpm_server.config import EngineImage, OfferPolicy
from gpm_server.providers import InstanceSpec, ProviderError, RunPodProvider, default_offer
from gpm_server.strategies import cuda_for_driver, image_for, meets_driver_floor, reject_reasons
from gpm_server.supervisor.renting import cuda_held_for
from test_rented_maker_match import BUILDS, MODEL, card, config, open_lease

make_fleet = test_rented_maker_match.make_fleet

TAG = BUILDS["vllm"]["tag"]
NEW, OLD = engine_images.TRACKS["vllm"][0], engine_images.TRACKS["vllm"][1]
CATALOG = json.loads((pathlib.Path(__file__).parent / "fixtures" / "runpod_catalog.json").read_text())
#: Obviously not a real key.
KEY = "rp_test_key"


def says_cuda(offer_id, cuda, **said):
    """A one-card NVIDIA machine whose provider says the CUDA it is placed at, and no driver."""
    return card(offer_id, driver_version=None, cuda_version=cuda, **said)


# --- the judgement ---


def test_a_driver_floor_is_met_from_the_cuda_major_whose_least_driver_is_at_or_above_it():
    assert cuda_for_driver("580") == "13.0" and cuda_for_driver("580.65.06") == "13.0"
    assert cuda_for_driver("525.60.13") == "12.0"
    # Between two majors' least drivers: held to the next major — stricter than the floor, never looser.
    assert cuda_for_driver("550") == "13.0"
    assert cuda_for_driver("590") is None and cuda_for_driver(None) is None, "above every major known: none"


def test_an_offer_that_says_no_driver_is_judged_by_the_cuda_it_says():
    lines = [EngineImage(image="vllm/vllm-openai:v0.35.0", min_driver="580"),
             EngineImage(image="vllm/vllm-openai:v0.32.0-cu129", min_driver="550")]
    at_13 = default_offer(driver_version=None, cuda_version="13.0")
    assert meets_driver_floor(at_13, "580") is True
    assert image_for(at_13, lines).image == "vllm/vllm-openai:v0.35.0"
    at_12 = default_offer(driver_version=None, cuda_version="12.8")
    assert meets_driver_floor(at_12, "550") is False, "12.8 may run a driver below 550"
    assert image_for(at_12, lines) is None
    assert image_for(default_offer(driver_version=None), lines) is None, "saying neither is no pass (D81)"
    # A driver reported is what is judged, whatever CUDA is also said.
    assert image_for(default_offer(driver_version="575.51", cuda_version="12.9"), lines).image.endswith("-cu129")
    # A CUDA version says nothing of an AMD card's driver, nor of a card whose maker is not said.
    assert meets_driver_floor(default_offer(accelerator="rocm", driver_version=None, cuda_version="13.0"), "580") is None
    assert meets_driver_floor(default_offer(accelerator=None, driver_version=None, cuda_version="13.0"), "580") is None
    assert cuda_held_for(default_offer(accelerator=None, driver_version=None, cuda_version="13.0"), OfferPolicy()) is None


def test_the_policys_driver_floor_is_met_by_the_cuda_an_offer_says():
    policy = OfferPolicy(min_driver_version="550")
    assert not [r for r in reject_reasons(default_offer(driver_version=None, cuda_version="13.2"), policy)
                if r.startswith("driver")]
    assert ("driver: this machine says no driver and runs CUDA 12.8, and 550 is required — CUDA 13.0 or later"
            in reject_reasons(default_offer(driver_version=None, cuda_version="12.8"), policy))
    assert ("driver: this machine does not say, and 550 is required"
            in reject_reasons(default_offer(driver_version=None), policy)), "as before where it says neither"


# --- the search, the choice and the create ---


def test_vllms_search_asks_for_the_cuda_its_newest_line_runs_at_and_refuses_no_driver_said(make_fleet):
    fleet = make_fleet(config("vllm"), [])
    fleet.image_tracker.line(NEW).update(tag="v0.35.0", proven=True)
    policy = fleet.policy_for([MODEL])
    assert policy.placement_cuda_version == "13.0"
    assert policy.min_cuda_version is None, "not a hard filter: an offer reporting its driver is judged by it"
    assert fleet.query_for(policy, bids=False, fixed=True).min_cuda_version == "13.0"
    # A machine whose driver is reported is chosen by it, as before (D92): no CUDA floor refuses it.
    fleet.image_tracker.line(OLD).update(tag="v0.32.0-cu129", proven=True)
    older = card("older", driver_version="560.35")
    assert reject_reasons(older, fleet.policy_for([MODEL])) == []
    assert fleet.image_for(older, [TAG])[0] == "vllm/vllm-openai:v0.32.0-cu129"


@pytest.mark.parametrize("rented", [
    {},
    {"images": [{"image": "example/vllm:new", "min_driver": "580"}, {"image": "example/vllm:old", "min_driver": "550"}]},
], ids=["the release lines it follows", "a list of images by driver"])
async def test_a_vllm_machine_placed_by_cuda_is_rented_where_its_image_runs_and_held_there(make_fleet, rented):
    fleet = make_fleet(config("vllm", **rented),
                       [says_cuda("cuda12", "12.8", min_bid_hourly=0.05), says_cuda("cuda13", "13.0", min_bid_hourly=0.30)])
    fleet.image_tracker.line(NEW).update(tag="v0.35.0", proven=True)
    image = "example/vllm:new" if rented else "vllm/vllm-openai:v0.35.0"

    host = await fleet.rent_one(open_lease(fleet), [])

    assert host is not None and host.offer.offer_id == "cuda13" and host.image == image
    assert fleet.provider.queries[-1].min_cuda_version == "13.0", "the search asked for it"
    (started,) = fleet.provider.instances.values()
    assert started.spec.min_cuda_version == "13.0", "created held to the CUDA its image was chosen by"
    (refused,) = [e["summary"] for e in fleet.events.recent(20) if e["kind"] == "offer_refused"]
    assert refused.startswith("m-cuda12: driver: this machine reports no driver and runs CUDA 12.8, and no ")
    assert "needs 580, CUDA 13.0 or later" in refused


def test_the_create_is_held_to_the_cuda_the_offer_said_not_the_searchs_least():
    """Asked at 12.0, an offer may say 13.0 — no 12.x host free — and its image be chosen for 13.0: the
    create is held to 13.0, so a 12.x host freed meanwhile is never the one it lands on."""
    offer = default_offer(driver_version=None, cuda_version="13.0")
    assert cuda_held_for(offer, OfferPolicy().placed_at_cuda("12.0")) == "13.0"
    assert cuda_held_for(offer, OfferPolicy(min_cuda_version="13.0")) == "13.0"
    assert cuda_held_for(default_offer(driver_version="580.95", cuda_version="13.0"), OfferPolicy()) is None, \
        "a machine chosen by its driver is not held by CUDA"


def test_no_cuda_is_asked_where_the_image_needs_no_driver_or_the_cards_are_amds(make_fleet):
    ollama = make_fleet(config("ollama"), [])
    assert ollama.policy_for([MODEL]).placement_cuda_version is None
    assert ollama.query_for(ollama.policy_for([MODEL]), bids=False, fixed=True).min_cuda_version is None, \
        "RunPod's AMD rows are left out wherever a CUDA is asked"
    assert make_fleet(config("vllm", image="vastai/vllm:v0.29.0-cuda-12.9"), []).policy_for(
        [MODEL]).placement_cuda_version is None, "the pool's only image: the offer policy's floor alone"
    on_amd = make_fleet(config("vllm", policy={"accelerators": ["rocm"]}), [])
    assert on_amd.policy_for([MODEL]).placement_cuda_version is None
    # The policy's own floor is one every offer of NVIDIA's cards is held to.
    floored = make_fleet(config("ollama", policy={"min_driver_version": "580"}), [])
    assert floored.policy_for([MODEL]).placement_cuda_version == "13.0"
    above = make_fleet(config("vllm", policy={"min_driver_version": "590"}), [])
    assert above.policy_for([MODEL]).placement_cuda_version is None, "no CUDA is known to meet it: none asked"


# --- RunPod, as the live check saw it ---


def a6000_catalog(seen):
    """RunPod's catalog answer for the RTX A6000 alone, scoped as RunPod scopes it to `minCudaVersion`."""
    (a6000,) = [dict(r) for r in CATALOG["gpus"] if r["id"] == "NVIDIA RTX A6000"]

    def handler(request):
        seen.append(request)
        if request.url.path == "/v2/catalog/datacenters":
            return httpx.Response(200, json={"dataCenters": []})
        if request.method == "POST" and request.url.path == "/v2/pods":
            return httpx.Response(400, json={"title": "x", "status": 400, "detail": "stop here: nothing is created"})
        assert request.url.path == "/v2/catalog/gpus", request.url.path
        least = request.url.params.get("minCudaVersion")
        row = dict(a6000)
        if least is not None:
            row["cudaVersions"] = [v for v in a6000["cudaVersions"]
                                   if tuple(map(int, v["version"].split("."))) >= tuple(map(int, least.split(".")))]
        return httpx.Response(200, json={"gpus": [row]})

    return handler


async def test_runpods_a6000_is_offered_for_vllm_at_cuda_13_and_created_held_to_it(make_fleet):
    seen: list[httpx.Request] = []
    client = httpx.AsyncClient(base_url="https://api.runpod.io/v2", transport=httpx.MockTransport(a6000_catalog(seen)),
                               headers={"Authorization": f"Bearer {KEY}"})
    runpod = RunPodProvider(client=client, clouds=("SECURE",))
    runpod.set_credential(KEY)
    runpod._client = client
    fleet = make_fleet(config("vllm"), [])
    fleet.image_tracker.line(NEW).update(tag="v0.35.0", proven=True)
    policy = fleet.policy_for([MODEL])

    # The pool's question, asked of RunPod's plug-in.
    (offer,) = await runpod.search_offers(fleet.query_for(policy, bids=False, fixed=True))

    assert seen[0].url.params["minCudaVersion"] == "13.0"
    assert (offer.machine_id, offer.driver_version, offer.cuda_version) == ("SECURE:NVIDIA RTX A6000:1", None, "13.0")
    assert reject_reasons(offer, policy) == []
    image, why = fleet.image_for(offer, [TAG])
    assert image == "vllm/vllm-openai:v0.35.0", why
    assert why.startswith("CUDA 13.0 meets 580 (CUDA 13.0 or later)")
    spec = InstanceSpec(label="p/rented-1", image=image, disk_gb=20, min_cuda_version=cuda_held_for(offer, policy))
    with pytest.raises(ProviderError):  # answered 400 here: nothing is created
        await runpod.create(offer, spec, None)
    (create,) = [r for r in seen if r.method == "POST"]
    assert json.loads(create.content)["gpu"]["minCudaVersion"] == "13.0"
