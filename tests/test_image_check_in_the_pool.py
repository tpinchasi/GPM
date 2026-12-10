"""A container build's image in the pool (D-IMAGE-CHECK): checked against its registry at Test and Add
and in `gpm config validate|plan`; a rented machine ready only once its server lists its model and
answers its build's example input; an image that failed on a rented machine remembered by digest and
not rented for again until the operator clears it.

The control API over a pool from a file; the real supervisor, fake provider and router; an
in-process registry. No test reaches a real registry or provider."""

import json
import time

import httpx
import pytest
from fakes.fake_registry import FakeRegistry
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server import directory, image_check
from gpm_server.providers.base import InstanceState
from gpm_server.providers.fake import default_offer
from gpm_server.registry_logins import RegistryLogin
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.renting import _IMAGE_REFUSED, example_key
from test_rented_container_host import BUILD, RENTED
from test_trained_add import pool  # noqa: F401 - the control API over a pool from a file
from test_trained_models import DETECTOR, IMAGE

ADMIN = "gpmx_image_check_admin"


def containers_on(api, supervisor):
    """Containers on, and a machine of the operator's own that runs them, `studio`."""
    answer = api.patch("/pool/containers", json={"enabled": True, "confirm": "trained"})
    assert answer.status_code == 200, answer.text
    text, version = supervisor.store.read()
    studio = ("  - id: studio\n    kind: local\n    engine: container\n"
              "    transport: {type: http, base_url: 'http://127.0.0.1:8191'}\n"
              "    agent: {url: 'http://127.0.0.1:8097', bearer_env: BOX_AGENT_KEY}\n")
    before, after = text.split("hosts:\n", 1)
    put = api.put("/pool/config", json={"text": f"{before}hosts:\n{studio}{after}", "version": version})
    assert put.status_code == 200, put.text


def an_image(registry, repo="me/painter", **kwargs):
    return registry.ref(repo, registry.image(repo, layers=(400_000_000, 600_000_000), **kwargs))


def container(tag, **more):
    return {"tag": tag, "engine": "container", "port": 8080, **more}


# --- Test and Add ---


def test_test_says_what_the_registry_says_and_add_refuses_an_image_it_refuses(pool):  # noqa: F811
    supervisor, api, _ = pool
    registry = FakeRegistry()
    supervisor._registry_transport = registry.transport
    containers_on(api, supervisor)
    image = an_image(registry)

    tested = api.post("/pool/models/test", json={"build": container(image)}).json()
    assert tested["ok"] and tested["warnings"] == [], tested
    assert tested["image"]["size_bytes"] == 1_000_000_000 and tested["image"]["platforms"] == ["linux/amd64"]

    missing = registry.ref("me/painter", "sha256:" + "d" * 64)
    tested = api.post("/pool/models/test", json={"build": container(missing)}).json()
    assert not tested["ok"] and tested["problems"][0].startswith("the image: the registry has no me/painter@")
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": container(missing), "hosts": ["studio"]})
    assert refused.status_code == 400 and refused.json()["error"] == "image_refused", refused.text
    assert "no machine could pull it" in refused.json()["detail"]
    assert "painter" not in supervisor.config.catalog, "nothing is written"

    added = api.post("/pool/models/trained", json={"name": "painter", "build": container(image), "hosts": ["studio"]})
    assert added.status_code == 200 and "warnings" not in added.json(), added.text
    assert supervisor.config.catalog["painter"].variants[0].tag == image
    # Its size is kept as what a rented machine downloads — never as the build's own size, which
    # sizes the card searched for.
    assert image_check.remembered(supervisor.db, image)["size_gb"] == 1.0
    assert directory.build_sizes_gb(supervisor.db, {"painter": image}) == {"painter": None}


def test_an_image_whose_registry_cannot_be_reached_is_added_and_said_not_checked(pool):  # noqa: F811
    supervisor, api, _ = pool
    containers_on(api, supervisor)
    tested = api.post("/pool/models/test", json={"build": container(IMAGE)}).json()
    assert tested["ok"] and not tested["image"]["checked"]
    assert "was not checked against its registry: registry.example could not be reached" in tested["warnings"][0]
    added = api.post("/pool/models/trained", json={"name": DETECTOR, "build": container(IMAGE), "hosts": ["studio"]})
    assert added.status_code == 200, added.text
    assert "was not checked against its registry" in added.json()["warnings"][0]


def test_what_rented_machines_could_not_run_is_a_problem_only_where_they_are_to_run_it(pool):  # noqa: F811
    supervisor, api, _ = pool
    registry = FakeRegistry()
    supervisor._registry_transport = registry.transport
    containers_on(api, supervisor)
    image = an_image(registry, platform="linux/arm64/v8")
    owned = api.post("/pool/models/test", json={"build": container(image)}).json()
    assert owned["ok"] and "not linux/amd64" in " ".join(owned["image"]["notes"])
    rented = api.post("/pool/models/test", json={"build": container(image), "rented": True}).json()
    assert not rented["ok"] and "not linux/amd64, which every rented machine runs" in rented["problems"][0]


def test_config_validate_and_plan_say_of_each_image_and_refuse_none(pool):  # noqa: F811
    supervisor, api, _ = pool
    containers_on(api, supervisor)
    added = api.post("/pool/models/trained", json={"name": DETECTOR, "build": container(IMAGE), "hosts": ["studio"]})
    assert added.status_code == 200, added.text
    text = supervisor.store.read()[0]

    for path in ("/pool/config/validate", "/pool/config/plan"):
        said = api.post(path, json={"text": text}).json()
        assert not said["errors"] and any(f"{IMAGE} was not checked" in w for w in said["warnings"]), said

    registry = FakeRegistry()
    supervisor._registry_transport = registry.transport
    said = api.post("/pool/config/validate", json={"text": text}).json()
    assert said["ok"] and any(f"{IMAGE}: the registry has no me/detector@" in w for w in said["warnings"]), said

    registry.manifests.clear()
    tag = registry.image("me/detector")
    text = text.replace(IMAGE, registry.ref("me/detector", tag))
    assert api.post("/pool/config/plan", json={"text": text}).json()["warnings"] == []
    asked = len(registry.seen)
    assert api.post("/pool/config/validate", json={"text": text}).json()["warnings"] == []
    assert len(registry.seen) == asked, "an image found good is not asked again: a digest's bytes do not change"


# --- a rented machine's readiness, and an image that failed there ---


def rented_pool(build):
    return pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["chatter"]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="container")],
        model_set=[DETECTOR, "chatter"],
        catalog={DETECTOR: {"variants": [build]}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        rented=RENTED,
        pool_settings={"models_per_host": "declared"},
        extra_config={"containers": {"enabled": True}, "auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]}},
    )


def until(rig, done, within=20.0, what=""):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        rig.reprobe()
        if done():
            return
        time.sleep(0.05)
    fleet = rig.supervisor.fleet
    raise AssertionError(f"{what}: {[(h.host_id, h.state, h.stage) for h in fleet.hosts.values()]}; "
                         f"{[e['summary'] for e in rig.supervisor.events.recent(15)]}")


def ready(fleet):
    live = [h for h in fleet.hosts.values() if not h.released]
    return bool(live) and all(h.state == "ready" for h in live)


def test_a_rented_machine_serves_once_its_model_is_listed_and_its_example_answered():
    example = {"frame": "aGk="}
    with rented_pool({**BUILD, "example": example}) as rig:
        fleet, server = rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.models_answer = (503, {"error": "loading"})
        server.start([IMAGE])
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: any(h.stage.startswith("checking it serves") for h in fleet.hosts.values()),
              what="its /health answers, and it is checked")
        for _ in range(5):
            rig.reprobe()
        (host,) = fleet.hosts.values()
        assert host.state == "preparing" and "GET /v1/models answered 503" in host.serving_said
        host.serving_asked_at = 0  # asked again at the next pass, not after the spacing
        server.models_answer = None
        until(rig, lambda: ready(fleet), what="it lists its model")
        assert ("/v1/predict", {"model": IMAGE, "inputs": example}) in server.received
        assert fleet.failed_images() == []
        with rig.client() as client:
            answer = client.post("/v1/predict", json={"model": DETECTOR, "inputs": {"frame": "aGk="}})
        assert answer.status_code == 200, answer.text


@pytest.mark.parametrize(("break_it", "said", "on_its_example"), [
    (lambda server: setattr(server, "refuse_with", (422, {"error": "frame is not an image"})),
     "answered 422 to the build's example input: {\"error\":\"frame is not an image\"}", True),
    (lambda server: setattr(server, "models_answer", (404, {"detail": "Not Found"})),
     "does not serve GET /v1/models (it answered 404)", False),
    (lambda server: setattr(server, "models_answer", (200, {"models": ["x"]})),
     "with something other than a list of models", False),
])
def test_an_image_that_does_not_serve_gives_its_machine_up_and_is_not_rented_for_again(break_it, said, on_its_example):
    with rented_pool({**BUILD, "example": {"frame": "aGk="}}) as rig:
        supervisor, fleet, server = rig.supervisor, rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.start([IMAGE])
        break_it(server)
        fleet.provider_for(None).reuse_engine_urls = True  # the machine rented after the clear serves there too
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: fleet.failed_images(), what="its image fails")
        (failed,) = fleet.failed_images()
        assert failed["image"] == IMAGE and said in failed["why"]
        # Failed on its example: remembered with it, so a corrected example is tried afresh; failed
        # whatever the example: remembered by its digest alone.
        assert bool(failed["example"]) is on_its_example
        event = next(e for e in supervisor.events.recent(50) if e["kind"] == "image_failed")
        assert IMAGE in event["summary"] and "until its build names another digest" in event["summary"]
        provider = fleet.provider_for(None)
        until(rig, lambda: not [h for h in fleet.hosts.values() if not h.released], what="its machine is given up")
        made = provider.calls.count("create")

        for _ in range(5):
            rig.reprobe()
        assert not [h for h in fleet.hosts.values() if not h.released], "nothing more is rented for it"
        assert provider.calls.count("create") == made and made == 1
        refusals = [e for e in supervisor.events.recent(100)
                    if e["kind"] == "rent_refused" and "failed on a rented machine" in e["summary"]]
        assert len(refusals) == 1 and refusals[0]["numbers"]["failed_image"] == IMAGE, "said once"
        (acquire,) = [s for s in rig.loop.run(fleet.plan(0)) if s["step"] == "acquire"]
        assert not acquire["would_rent"] and IMAGE in acquire["failed_image"]

        # The operator's word, through the control API: rented for again.
        control = ServerHandle(create_control_app(supervisor, supervisor.config), rig.loop)
        try:
            api = httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN}"})
            listed = api.get("/pool/containers/failed-images").json()["images"]
            assert [i["image"] for i in listed] == [IMAGE]
            assert [i["image"] for i in api.get("/pool/status").json()["failed_images"]] == [IMAGE]
            assert api.delete("/pool/containers/failed-images", params={"image": IMAGE}).status_code == 200
            assert api.delete("/pool/containers/failed-images", params={"image": IMAGE}).status_code == 404
        finally:
            control.stop()
        assert any(e["kind"] == "image_cleared" for e in supervisor.events.recent(20))
        server.refuse_with, server.models_answer = None, None
        until(rig, lambda: ready(fleet), what="rented again, and serves")


def test_an_image_its_provider_cannot_pull_is_remembered_and_its_machine_not_blamed():
    with rented_pool(BUILD) as rig:
        fleet = rig.supervisor.fleet
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: fleet.hosts, what="a machine is rented")
        (host,) = fleet.hosts.values()
        instance = fleet.provider_for(host.offer).instances[host.instance.instance_id]
        instance.state = InstanceState.SCHEDULING
        instance.reported = f"Error response from daemon: manifest for {IMAGE} not found: manifest unknown"
        host.engine_seen_at = None
        until(rig, lambda: fleet.failed_images(), what="its image is refused")
        assert "could not be pulled — the provider says: Error response from daemon" in fleet.failed_images()[0]["why"]
        assert host.released and host.offer.machine_id not in fleet.avoided_now(), "the image's fault, not the machine's"


def test_an_image_is_remembered_by_its_digest_alone():
    with rented_pool(BUILD) as rig:
        fleet = rig.supervisor.fleet
        fleet.leases.db.execute("INSERT INTO failed_images (image, why, failed_at) VALUES (?, ?, ?)",
                                ("registry.example/me/detector@sha256:" + "b" * 64, "did not serve", time.time()))
        assert fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE}) is None, "another digest is another image"
        fleet.leases.db.execute("INSERT INTO failed_images (image, why, failed_at) VALUES (?, ?, ?)",
                                (IMAGE, "did not serve", time.time()))
        assert "failed on a rented machine (did not serve)" in fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE})
        assert json.dumps(fleet.failed_images())


def test_a_failure_on_an_example_holds_for_that_example_alone():
    with rented_pool({**BUILD, "example": {"frame": "aGk="}}) as rig:
        fleet = rig.supervisor.fleet
        build = fleet.config.catalog[DETECTOR].variants[0]
        fleet.leases.db.execute("INSERT INTO failed_images (image, example, why, failed_at) VALUES (?, ?, ?, ?)",
                                (IMAGE, example_key(build.example), "did not serve: answered 422", time.time()))
        refusal = fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE})
        assert refusal and "until the build names another digest or example input" in refusal
        build.example = {"frame": "aGVsbG8="}  # the example corrected: tried afresh
        assert fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE}) is None
        build.example = None
        assert fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE}) is None
        # A failure whatever the example — a pull refused, /v1/models — holds for every example.
        fleet.leases.db.execute("INSERT INTO failed_images (image, why, failed_at) VALUES (?, ?, ?)",
                                (IMAGE, "could not be pulled", time.time()))
        build.example = {"frame": "b3RoZXI="}
        assert "could not be pulled" in fleet.failed_image_refusal((DETECTOR,), {DETECTOR: IMAGE})


def test_a_server_error_on_one_machine_avoids_it_and_on_a_second_remembers_the_image():
    with rented_pool({**BUILD, "example": {"frame": "aGk="}}) as rig:
        supervisor, fleet, server = rig.supervisor, rig.supervisor.fleet, rig.rentable["market-1"].fake
        provider = fleet.provider_for(None)
        provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2", min_bid_hourly=0.11)]
        provider.reuse_engine_urls = True
        server.start([IMAGE])
        server.refuse_with = (500, {"error": "CUDA error: out of memory"})
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: any(e["kind"] == "image_suspected" for e in supervisor.events.recent(50)),
              what="the first machine's server error")
        assert fleet.failed_images() == [], "one machine's server error is not the image's"
        assert "m-1" in fleet.avoided_now(), "the machine is avoided"
        until(rig, lambda: fleet.failed_images(), what="a second machine says the same")
        (failed,) = fleet.failed_images()
        assert failed["example"] and "as machine m-1 did before it" in failed["why"]
        assert [h.offer.machine_id for h in fleet.hosts.values() if not h.released] == []


def test_a_machine_that_serves_its_image_clears_what_was_remembered_of_it():
    with rented_pool(BUILD) as rig:
        supervisor, fleet, server = rig.supervisor, rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.models_answer = (503, {"error": "loading"})
        server.start([IMAGE])
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: any(h.stage.startswith("checking it serves") for h in fleet.hosts.values()),
              what="it is checked")
        # Another machine's failure, remembered while this one was still coming up.
        fleet.leases.db.execute("INSERT INTO failed_images (image, why, failed_at) VALUES (?, ?, ?)",
                                (IMAGE, "could not be pulled", time.time()))
        (host,) = fleet.hosts.values()
        host.serving_asked_at = 0
        server.models_answer = None
        until(rig, lambda: ready(fleet), what="it serves")
        assert fleet.failed_images() == []
        cleared = next(e for e in supervisor.events.recent(30) if e["kind"] == "image_cleared")
        assert f"{host.host_id} serves it" in cleared["summary"] and cleared["numbers"]["by"] == "served"


def test_the_serving_check_never_holds_the_supervisors_pass():
    with rented_pool({**BUILD, "example": {"frame": "aGk="}}) as rig:
        fleet, server = rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.start([IMAGE])
        server.predict_delay_s = 2.0  # a first answer that takes its time
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        longest = 0.0
        deadline = time.monotonic() + 20
        while not ready(fleet) and time.monotonic() < deadline:
            started = time.monotonic()
            rig.reprobe()
            longest = max(longest, time.monotonic() - started)
            time.sleep(0.05)
        assert ready(fleet) and ("/v1/predict", {"model": IMAGE, "inputs": {"frame": "aGk="}}) in server.received
        assert longest < 1.5, f"a pass waited {longest:.1f} s on the example's answer: it is asked off the pass"


def test_a_provider_echoing_the_registry_login_keeps_no_password():
    with rented_pool(BUILD) as rig:
        supervisor, fleet = rig.supervisor, rig.supervisor.fleet
        fleet.registry_login = lambda image: RegistryLogin("registry.example", "puller", "not-a-real-token", "k")
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: fleet.hosts, what="a machine is rented")
        (host,) = fleet.hosts.values()
        instance = fleet.provider_for(host.offer).instances[host.instance.instance_id]
        instance.state = InstanceState.SCHEDULING
        instance.reported = ("docker login -u puller -p not-a-real-token registry.example: "
                             "unauthorized: authentication required")
        host.engine_seen_at = None
        until(rig, lambda: fleet.failed_images(), what="its image is refused")
        assert "unauthorized: authentication required" in fleet.failed_images()[0]["why"]
        kept = json.dumps([fleet.failed_images(), supervisor.events.recent(100)])
        assert "not-a-real-token" not in kept and "[redacted]" in kept


@pytest.mark.parametrize("words", [
    "Pulling fs layer", "a1b2c3: Retrying in 5 seconds", "Download complete", "Pull complete",
    "Digest: sha256:" + "a" * 64, "Status: Downloaded newer image for registry.example/me/detector",
    "loading: the manifest of the model is being read", "unauthorized access to the GPU was not seen",
    "Error response from daemon: toomanyrequests: You have reached your pull rate limit",
])
def test_only_dockers_own_refusals_read_as_an_image_refused(words):
    assert _IMAGE_REFUSED.search(words) is None


def test_a_machine_already_up_is_never_given_up_for_its_providers_words():
    with rented_pool(BUILD) as rig:
        fleet, server = rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.start([IMAGE])
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: ready(fleet), what="it serves")
        (host,) = fleet.hosts.values()
        instance = fleet.provider_for(host.offer).instances[host.instance.instance_id]
        instance.reported = "pull access denied for registry.example/me/other"  # an old line, still shown
        for _ in range(3):
            rig.reprobe()
        assert ready(fleet) and fleet.failed_images() == []


def test_a_check_that_breaks_never_fails_a_test_add_validate_or_plan(pool):  # noqa: F811
    supervisor, api, _ = pool
    containers_on(api, supervisor)

    def broken(request):
        raise ValueError("an answer no check expected")

    supervisor._registry_transport = httpx.MockTransport(broken)
    tested = api.post("/pool/models/test", json={"build": container(IMAGE)})
    assert tested.status_code == 200 and "(ValueError)" in tested.json()["warnings"][0], tested.text
    added = api.post("/pool/models/trained", json={"name": DETECTOR, "build": container(IMAGE), "hosts": ["studio"]})
    assert added.status_code == 200 and "(ValueError)" in added.json()["warnings"][0], added.text

    async def raises(*args, **kwargs):
        raise RuntimeError("a check that raised")

    supervisor.check_container_image = raises
    text = supervisor.store.read()[0]
    for path in ("/pool/config/validate", "/pool/config/plan"):
        said = api.post(path, json={"text": text})
        assert said.status_code == 200, said.text
        assert any(f"{IMAGE} was not checked" in w and "(RuntimeError)" in w for w in said.json()["warnings"])


def test_an_images_size_counts_for_its_download_and_disk_and_never_its_card():
    with rented_pool(BUILD) as rig:
        fleet = rig.supervisor.fleet
        builds = {DETECTOR: IMAGE}
        before = fleet.needs_of((DETECTOR,), builds)
        assert fleet.model_set_gb((DETECTOR,), builds) == 0.0
        image_check.remember(rig.supervisor.db, image_check.ImageCheck(
            image=IMAGE, checked=True, platforms=["linux/amd64"], size_bytes=30_000_000_000, rented=True))

        assert fleet.image_sizes((DETECTOR,), builds) == {DETECTOR: 30.0}
        assert fleet.model_set_gb((DETECTOR,), builds) == 30.0, "the download line counts the image"
        assert fleet.model_set_gb((DETECTOR,), builds, images=False) == 0.0, "a volume holds no image"
        after = fleet.needs_of((DETECTOR,), builds)
        assert after.disk_gb > 30 > before.disk_gb, "the disk holds the image"
        assert after.card_memory_gb == before.card_memory_gb, "an image's bytes say nothing of its card"
        policy = fleet.policy_for((DETECTOR,), builds)
        assert policy.min_disk_gb == after.disk_gb
        assert policy.min_gpu_memory_gb == fleet.rented.policy_in_force.min_gpu_memory_gb, "the card searched for is unchanged"

        # A size the catalog states is the build's: the image's stands only where none does.
        fleet.config.catalog[DETECTOR].variants[0].size_gb = 2.0
        assert fleet.model_set_gb((DETECTOR,), builds) == 2.0


def test_an_example_input_is_a_container_builds_and_small():
    from gpm_server.config import Variant
    from test_trained_add import SPEC

    assert Variant.model_validate(container(IMAGE, example={"frame": "aGk="})).example == {"frame": "aGk="}
    with pytest.raises(ValueError, match="`example` is a container build's"):
        Variant.model_validate({"tag": "owner/repo/model.onnx", "engine": "onnx", "spec": SPEC, "example": {"a": 1}})
    with pytest.raises(ValueError, match="for a trained model's build"):
        Variant.model_validate({"tag": "gemma4:31b", "example": {"a": 1}})
    with pytest.raises(ValueError, match="one small input"):
        Variant.model_validate(container(IMAGE, example={"frame": "a" * 70_000}))
