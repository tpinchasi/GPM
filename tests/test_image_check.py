"""A container build's image checked against its registry before money is spent on it (D-IMAGE-CHECK):
over the registry's own API, with the pool's login for it — the digest there, the login able to pull
it, a platform rented machines run, the cards it says it is built for, its size. A registry that
cannot be reached leaves it not checked, said as such, never refused.

Against an in-process registry (`fakes.fake_registry`): no test reaches a real one."""

import asyncio
import json

import httpx
import pytest
from fakes.fake_registry import FakeRegistry
from gpm_server import image_check
from gpm_server.registry_logins import RegistryLogin

LOGIN = RegistryLogin("registry.example", "puller", "not-a-real-token", "k")


def check(image, registry, **kwargs):
    return asyncio.run(image_check.check_image(image, transport=registry.transport, **kwargs))


def a_public_image(registry, env=None):
    amd = registry.image("me/detector", env=env, layers=(3_000_000, 7_000_000))
    arm = registry.image("me/detector", platform="linux/arm64/v8", layers=(1, 2))
    return registry.ref("me/detector", registry.index("me/detector", {"linux/amd64": amd, "linux/arm64/v8": arm}))


def test_a_public_image_is_there_offers_the_rented_platform_and_says_its_size():
    registry = FakeRegistry()
    image = a_public_image(registry, env=["PATH=/usr/bin", "CUDA_VERSION=12.4.1"])
    found = check(image, registry)
    assert found.ok and found.checked and not found.problems, found
    assert found.platforms == ["linux/amd64", "linux/arm64/v8"], "an attestation's entry is no platform"
    assert found.size_bytes == 10_000_000, "the linux/amd64 layers, summed: what a rented machine downloads"
    assert found.accelerator == "cuda" and found.login is None
    said = found.as_dict()
    assert said["size_gb"] == 0.01 and said["ok"] and said["rented"]


def test_one_platforms_image_says_its_platform_from_its_configuration():
    registry = FakeRegistry()
    image = registry.ref("me/x", registry.image("me/x", layers=(5,)))
    found = check(image, registry)
    assert found.ok and found.platforms == ["linux/amd64"] and found.size_bytes == 5
    assert found.accelerator is None and any("does not say which maker" in n for n in found.notes)


def test_a_digest_the_registry_does_not_hold_is_refused_in_its_words():
    registry = FakeRegistry()
    a_public_image(registry)
    found = check(registry.ref("me/detector", "sha256:" + "a" * 64), registry)
    assert found.checked and not found.ok
    assert "has no me/detector@sha256:aaaaaaaaaaaa" in found.problems[0] and "(MANIFEST_UNKNOWN)" in found.problems[0]


def test_a_private_image_is_pulled_with_the_pools_login_and_refused_without_it():
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"))
    image = a_public_image(registry)
    anonymous = check(image, registry)
    assert not anonymous.ok and "to no one without a login" in anonymous.problems[0]

    registry.seen.clear()
    found = check(image, registry, login=LOGIN)
    assert found.ok, found
    assert found.login == "the login saved for registry.example (puller)"
    token_asks = [r for r in registry.seen if r.url.host == "auth.example"]
    assert token_asks and token_asks[0].url.params["scope"] == "repository:me/detector:pull"
    assert "not-a-real-token" not in json.dumps(found.as_dict())

    wrong = check(image, registry, login=RegistryLogin("registry.example", "puller", "another-token", "k"))
    assert not wrong.ok and "refused the login saved for it (puller)" in wrong.problems[0]
    assert "another-token" not in json.dumps(wrong.as_dict())


def test_a_private_image_owned_machines_alone_hold_is_not_checked_without_the_pools_login():
    # They pull with their own login, never the pool's (D181): a refusal of none, or of the pool's,
    # says nothing of theirs — a warning, never a reason to refuse adding it.
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"))
    image = a_public_image(registry)
    anonymous = check(image, registry, rented=False)
    assert not anonymous.checked and not anonymous.problems
    assert "only with a login, and the pool keeps none for it" in anonymous.warning()
    wrong = check(image, registry, rented=False, login=RegistryLogin("registry.example", "puller", "another-token", "k"))
    assert not wrong.checked and not wrong.problems and "refused the pool's" in wrong.why_not
    assert "another-token" not in json.dumps(wrong.as_dict())


def test_a_registry_that_asks_for_basic_sign_in_is_given_the_login_itself():
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"), auth="basic")
    image = registry.ref("me/x", registry.image("me/x"))
    assert check(image, registry, login=LOGIN).ok
    assert "to no one without a login" in check(image, registry).problems[0]


def test_no_login_goes_to_a_token_service_off_https():
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"), realm="http://auth.example/token")
    image = registry.ref("me/x", registry.image("me/x"))
    found = check(image, registry, login=LOGIN)
    assert not found.checked and "not on HTTPS" in found.why_not
    assert not [r for r in registry.seen if r.url.host == "auth.example"]


@pytest.mark.parametrize("rented", [True, False])
def test_an_image_with_no_linux_amd64_is_refused_only_for_rented_machines(rented):
    registry = FakeRegistry()
    arm = registry.image("me/x", platform="linux/arm64/v8")
    image = registry.ref("me/x", registry.index("me/x", {"linux/arm64/v8": arm}))
    found = check(image, registry, rented=rented)
    said = "offers linux/arm64/v8, not linux/amd64, which every rented machine runs"
    assert found.checked and (said in found.problems[0] if rented else said in found.notes[0] and found.ok)
    single = registry.ref("me/y", registry.image("me/y", platform="linux/arm64"))
    assert ("offers linux/arm64, not linux/amd64" in " ".join(check(single, registry, rented=rented).problems)) is rented


def test_an_image_built_for_the_other_makers_cards_is_refused_where_the_build_needs_a_card():
    registry = FakeRegistry()
    image = registry.ref("me/x", registry.image("me/x", env=["ROCM_PATH=/opt/rocm"]))
    found = check(image, registry, accelerator="cuda", needs_card=True)
    assert found.accelerator == "rocm" and "built for AMD's cards (ROCm)" in found.problems[0]
    assert "rented with NVIDIA's cards (CUDA)" in found.problems[0]
    assert check(image, registry, accelerator="cuda", needs_card=False).ok, "a build on the processor runs anywhere"
    assert check(image, registry, accelerator="rocm", needs_card=True).ok


def test_what_is_not_an_image_or_not_its_digests_bytes_is_refused():
    registry = FakeRegistry()
    chart = registry.ref("me/chart", registry.image("me/chart", config_type="application/vnd.cncf.helm.config.v1+json"))
    assert "is not a container image" in check(chart, registry).problems[0]
    image = registry.ref("me/x", registry.image("me/x"))
    registry.tampered[image.split("@")[1]] = b'{"schemaVersion": 2}'
    assert "whose bytes are not sha256:" in check(image, registry).problems[0]


@pytest.mark.parametrize(("answer", "said"), [(500, "answered 500"), (429, "asked to be asked later (429)")])
def test_a_registry_that_fails_or_asks_to_wait_leaves_the_image_not_checked(answer, said):
    registry = FakeRegistry()
    image = a_public_image(registry)
    registry.answer = answer
    found = check(image, registry)
    assert not found.checked and not found.problems and said in found.why_not
    assert found.warning().startswith(f"{image} was not checked against its registry")


def test_a_registry_out_of_reach_leaves_the_image_not_checked():
    def away(request):
        raise httpx.ConnectError("unreachable", request=request)

    found = asyncio.run(image_check.check_image("registry.example/me/x@sha256:" + "a" * 64,
                                                transport=httpx.MockTransport(away)))
    assert not found.checked and "could not be reached (ConnectError)" in found.why_not and not found.problems


def test_a_registry_that_never_answers_is_given_up_in_time():
    async def slow(request):
        await asyncio.sleep(5)

    found = asyncio.run(image_check.check_image("registry.example/me/x@sha256:" + "a" * 64,
                                                transport=httpx.MockTransport(slow), timeout_s=0.2))
    assert not found.checked and "did not answer within 0.2 s" in found.why_not


def test_a_registry_on_this_machine_is_no_registry_a_rented_machine_can_pull_from():
    found = asyncio.run(image_check.check_image("localhost:5000/me/x@sha256:" + "a" * 64))
    assert found.checked and "this machine's own registry" in found.problems[0]


@pytest.mark.parametrize(("image", "where"), [
    ("docker.io/me/x@sha256:" + "a" * 64, ("docker.io", "https://registry-1.docker.io", "me/x")),
    ("me/x@sha256:" + "a" * 64, ("docker.io", "https://registry-1.docker.io", "me/x")),
    ("docker.io/python@sha256:" + "a" * 64, ("docker.io", "https://registry-1.docker.io", "library/python")),
    ("ghcr.io/me/team/x@sha256:" + "a" * 64, ("ghcr.io", "https://ghcr.io", "me/team/x")),
    ("registry.example:5000/me/x@sha256:" + "a" * 64, ("registry.example:5000", "https://registry.example:5000", "me/x")),
])
def test_an_images_registry_and_repository_are_read_from_its_name(image, where):
    assert image_check.registry_address(image) == where


def test_docker_hubs_images_are_asked_of_its_registrys_own_address():
    registry = FakeRegistry(host="docker.io")
    digest = registry.image("me/x")
    assert check(f"me/x@{digest}", registry).ok
    assert {r.url.host for r in registry.seen if r.url.path.startswith("/v2/")} == {"registry-1.docker.io"}


# --- what a hostile or odd registry answers: read capped, never followed far, only ever a warning ---


def test_an_answer_past_the_cap_is_not_read_whole():
    registry = FakeRegistry()
    big = registry.raw("me/x", {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                                "annotations": {"pad": "x" * (image_check.MOST_BYTES + 1)}})
    found = check(registry.ref("me/x", big), registry)
    assert not found.checked and not found.problems and "more than 4 MB" in found.why_not


def test_a_redirects_body_is_never_read():
    registry = FakeRegistry()
    image = a_public_image(registry)
    sent = []

    async def endless():
        for _ in range(64):  # 64 MB, were it read
            sent.append(1)
            yield b"x" * 2**20

    registry.redirect_body = endless()
    found = check(image, registry)
    assert found.ok, found
    assert len(sent) <= 1, "a redirect's body is not read: only where it points is"


@pytest.mark.parametrize(("storage", "said"), [
    ("http://storage.example", "is not on HTTPS, so it is not asked"),
    ("https://127.0.0.1", "an address of this machine or its own network (127.0.0.1)"),
    ("https://169.254.169.254", "an address of this machine or its own network (169.254.169.254)"),
    ("https://[::1]", "an address of this machine or its own network (::1)"),
    ("https://localhost", "an address of this machine or its own network (localhost)"),
    ("https://storage.internal", "an address of this machine or its own network (storage.internal)"),
])
def test_a_redirect_off_https_or_to_this_machines_network_is_not_followed(storage, said, monkeypatch):
    async def resolve(host):
        return ["10.0.0.5"] if host == "storage.internal" else ["1.2.3.4"]

    monkeypatch.setattr(image_check, "addresses_of", resolve)
    registry = FakeRegistry()
    image = a_public_image(registry)
    registry.storage = storage
    found = check(image, registry)
    assert not found.checked and not found.problems and said in found.why_not, found
    assert not [r for r in registry.seen if r.url.host == httpx.URL(storage).host], "it is never asked"


def test_a_registry_on_its_own_network_may_send_a_read_within_it(monkeypatch):
    async def resolve(host):
        return ["10.0.0.5"]  # the registry, its token service and its storage, all on one network

    monkeypatch.setattr(image_check, "addresses_of", resolve)
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"))
    image = a_public_image(registry)
    registry.storage = "https://storage.internal"
    assert check(image, registry, login=LOGIN).ok


def test_every_answer_is_asked_uncompressed_and_a_compressed_one_is_not_expanded():
    registry = FakeRegistry()
    image = a_public_image(registry)
    assert check(image, registry).ok
    assert registry.seen and all(r.headers.get("accept-encoding") == "identity" for r in registry.seen)
    registry.encoding = "gzip"
    found = check(image, registry)
    assert not found.checked and "answered compressed" in found.why_not


@pytest.mark.parametrize(("document", "said"), [
    ({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "layers": 5},
     "`layers` is not a list"),
    ({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json", "manifests": 5},
     "`manifests` is not a list"),
])
def test_a_manifest_of_another_shape_leaves_the_image_not_checked(document, said):
    registry = FakeRegistry()
    found = check(registry.ref("me/x", registry.raw("me/x", document)), registry)
    assert not found.checked and not found.problems and said in found.why_not


def test_a_configuration_of_another_shape_says_no_cards():
    assert image_check.accelerator_of({"config": "x"}) is None
    assert image_check.accelerator_of({"config": {"Env": "CUDA_VERSION=12"}}) is None
    assert image_check.accelerator_of({"config": {"Env": ["CUDA_VERSION=12", 7]}}) == "cuda"


def test_a_token_service_named_by_no_address_leaves_the_image_not_checked():
    registry = FakeRegistry(private=True, login=("puller", "not-a-real-token"), realm="https://[::1/t")
    image = registry.ref("me/x", registry.image("me/x"))
    found = check(image, registry, login=LOGIN)
    assert not found.checked and "no address this check reads" in found.why_not


def test_whatever_breaks_in_a_check_only_says_it_was_not_checked():
    def broken(request):
        raise ValueError("not-a-real-token somewhere in a message")

    found = asyncio.run(image_check.check_image("registry.example/me/x@sha256:" + "a" * 64, login=LOGIN,
                                                transport=httpx.MockTransport(broken)))
    assert not found.checked and not found.problems and found.why_not.endswith("(ValueError)")
    assert "not-a-real-token" not in json.dumps(found.as_dict()), "only its kind is said"
