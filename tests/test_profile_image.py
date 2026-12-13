"""A model profile's own image and engine options, and the architecture check before money is spent
(DPH-PROFILE-IMAGE).

- `rented.profile_images.<profile>`: the image that profile's machines start from instead of their
  engine's — pinned by digest, refused for a container profile and an engine its agent installs —
  while every other profile keeps its engine's (the tracked release stays tracked).
- `rented.profile_engine_options.<profile>`: named options of the engine's start for that profile's
  machines, held to the same closed list as `engine_options`.
- A rented vLLM machine is never started from an image whose release's model registry is known not
  to list a build's architecture: the offer is refused before the bid, and where no image is left the
  machine is not rented at all, saying how to get one. Unknown on either side never refuses.
- Where the engine's own image would now do, the pool says once that a profile's image may go.

The fake provider, a fake hub and a fake registry (httpx MockTransport): no network, no account,
nothing rented.
"""

from __future__ import annotations

import asyncio
import re
import textwrap

import httpx
import pytest
import yaml
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_agent import vllm_launch
from gpm_server import architectures, engine_images
from gpm_server.architectures import Architectures, parse_registry, release_of
from gpm_server.config import PoolConfig, load_config
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.renting import Fleet
from test_rented_maker_match import BUILDS, card, open_lease

BIG, SMALL = "bigmoe", "small"
BIG_REPO, SMALL_REPO = "example/big-moe", "org/Small-1B"
NEW_ARCH, OLD_ARCH = "ExampleMoeForCausalLM", "ExampleForCausalLM"
DIGEST = "sha256:" + "a" * 64
OWN = f"vllm/vllm-openai:custom-moe@{DIGEST}"
SHIPPED = "vllm/vllm-openai:v0.33.0"
CU129 = "0.32.0"  # the pinned CUDA 12.9 line's release (D341), a candidate beside the shipped one
ADMIN_KEY = "gpmx_profile_admin"
FILLER = [f"Filler{i}ForCausalLM" for i in range(12)]


def pool(*, catalog=None, profiles=None, rent=("big", "small"), **rented):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": list(catalog or {BIG: 0, SMALL: 0}), "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"], "admin_keys": [ADMIN_KEY]},
        "containers": {"enabled": True},
        "catalog": catalog or {BIG: {"variants": [{"tag": BIG_REPO, "engine": "vllm", "size_gb": 20.0}]},
                               SMALL: {"variants": [{"tag": SMALL_REPO, "engine": "vllm", "size_gb": 3.0}]}},
        "hosts": [],
        "limits": {"max_rented_hosts": 4},
        "rented": {"provider": "fake", "engine": "vllm", "workers": 2, "bidding": {"premium": 0.02},
                   "scale": {"scale_up_after_s": 0},
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0},
                   "model_profiles": profiles or {"big": {BIG: BIG_REPO}, "small": {SMALL: SMALL_REPO}},
                   "rent_profiles": list(rent), **rented},
    })


def only_big(**rented):
    """A pool renting the big model's profile alone."""
    return pool(catalog={BIG: {"variants": [{"tag": BIG_REPO, "engine": "vllm", "size_gb": 20.0}]}},
                profiles={"big": {BIG: BIG_REPO}}, rent=("big",), **rented)


def registry(*names):
    """A registry file as vLLM writes one: tables of `"Name": ("module", "Class"),`."""
    lines = "".join(f'    "{n}": ("mod", "{n}"),\n' for n in [*FILLER, *names])
    return f"_TEXT_GENERATION_MODELS = {{\n    # a comment\n{lines}}}\n"


def knows(fleet, *, shipped=(OLD_ARCH,), cu129=(OLD_ARCH,), builds=None):
    """What the fleet has read: each candidate release's registry, and each build's architecture."""
    fleet.architectures.releases["vllm:0.33.0"] = frozenset([*FILLER, *shipped])
    fleet.architectures.releases[f"vllm:{CU129}"] = frozenset([*FILLER, *cu129])
    fleet.architectures.builds.update(builds if builds is not None else {BIG_REPO: (NEW_ARCH,), SMALL_REPO: (OLD_ARCH,)})


def sources(registries, configs):
    """A fake registry (by release) and a fake hub (by repository): text, a JSON config, or a status."""
    asked = []

    def handler(request):
        asked.append(str(request.url))
        if request.url.host == "raw.githubusercontent.com":
            said = registries.get(re.search(r"/v(\d+\.\d+\.\d+)/", str(request.url)).group(1), 404)
            return httpx.Response(said) if isinstance(said, int) else httpx.Response(200, text=said)
        said = configs.get(request.url.path.removeprefix("/api/models/"), 404)
        if isinstance(said, int):
            return httpx.Response(said)
        if isinstance(said, (bytes, str)):
            return httpx.Response(200, content=said)
        return httpx.Response(200, json={"config": said})

    return httpx.MockTransport(handler), asked


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg, offers=()):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        return Fleet(cfg, cfg.rented, FakeProvider(offers=list(offers)), LeaseStore(database), EventLog(database),
                     SpendLedger(database))

    yield build
    for database in databases:
        database.close()


# --- the configuration ---


def test_a_profile_image_and_options_load_for_a_vllm_profile():
    cfg = pool(profile_images={"big": {"image": OWN}}, profile_engine_options={"big": ["expert_parallel"]})
    assert cfg.profile_image("big").image == OWN and cfg.profile_image("small") is None
    assert cfg.profile_engine_options("big") == ["expert_parallel"] and cfg.profile_engine_options("small") == []
    assert cfg.rented_setup("vllm").tracks_latest, "the engine's release stays tracked for every other profile"
    bare_digest = pool(profile_images={"big": {"image": f"registry.example:5000/me/vllm@{DIGEST}"}})
    assert bare_digest.profile_image("big").image.endswith(DIGEST)


@pytest.mark.parametrize("rented, words", [
    ({"profile_images": {"huge": {"image": OWN}}}, "profile_images names 'huge', which is not among the model_profiles"),
    ({"profile_engine_options": {"huge": ["expert_parallel"]}},
     "profile_engine_options names 'huge', which is not among the model_profiles"),
    ({"profile_images": {"big": {"image": "vllm/vllm-openai:custom-moe"}}}, "is not named by its digest"),
    ({"profile_images": {"big": {"image": "vllm/vllm-openai:latest"}}}, "is not named by its digest"),
    ({"profile_images": {"big": {"image": OWN, "min_driver": "580"}}}, "Extra inputs are not permitted"),
    ({"profile_engine_options": {"big": []}}, "names no option"),
    ({"profile_engine_options": {"big": ["expert_parallel", "expert_parallel"]}}, "names an option twice"),
    ({"profile_engine_options": {"big": ["--enable-expert-parallel"]}},
     r"rented.profile_engine_options.big names \['--enable-expert-parallel'\], which 'vllm' does not offer"),
    ({"profile_engine_options": {"big": ["expert_parallel"]}, "engine_start": "vllm serve /opt/gpm/models"},
     "apply to the engine's own start, and rented.engine_start replaces it"),
    ({"profile_images": {"big": {"image": OWN}}, "profile_accelerators": {"big": ["rocm"]}},
     r"rented.profile_images.big pins .*: a pinned image says no platform"),
])
def test_what_the_file_refuses(rented, words):
    with pytest.raises(ValueError, match=words):
        pool(**rented)


def test_a_container_profile_or_an_agent_installed_engine_takes_no_image():
    catalog = {BIG: {"variants": [BUILDS["container"]]}, SMALL: {"variants": [BUILDS["pytorch"]]}}
    profiles = {"big": [BIG], "small": [SMALL]}
    with pytest.raises(ValueError, match="rented.profile_images.big: the profile's machines start from its container build"):
        pool(catalog=catalog, profiles=profiles, profile_images={"big": {"image": OWN}})
    with pytest.raises(ValueError, match="rented.profile_engine_options.big: the profile's machines start from its container"):
        pool(catalog=catalog, profiles=profiles, profile_engine_options={"big": ["expert_parallel"]})
    with pytest.raises(ValueError, match="rented.profile_images.small: the profile's machines run pytorch, which starts "
                                         "from no image of its own"):
        pool(catalog=catalog, profiles=profiles, profile_images={"small": {"image": OWN}})


def test_a_profile_image_says_what_its_builds_need_of_it():
    """Speech on vLLM needs an image carrying its audio extra (D146): a profile's own image must say
    so, as `rented.images` must — and then the engine's images need not."""
    speech = {BIG: {"variants": [{"tag": "org/Speech-v3", "engine": "vllm", "serves": ["transcribe"]}]},
              SMALL: {"variants": [{"tag": SMALL_REPO, "engine": "vllm"}]}}
    profiles = {"big": {BIG: "org/Speech-v3"}, "small": {SMALL: SMALL_REPO}}
    with pytest.raises(ValueError, match=r"rented.profile_images.big .* carrying \['audio-decoding'\], and it does not"):
        pool(catalog=speech, profiles=profiles, profile_images={"big": {"image": OWN}})
    cfg = pool(catalog=speech, profiles=profiles,
               profile_images={"big": {"image": OWN, "capabilities": ["audio-decoding"]}})
    assert cfg.profile_image("big").capabilities == ["audio-decoding"]


# --- the image a machine starts from ---


def test_a_profile_starts_from_its_own_image_and_every_other_from_the_engines(make_fleet):
    fleet = make_fleet(pool(profile_images={"big": {"image": OWN}}, profile_engine_options={"big": ["expert_parallel"]}))
    knows(fleet)  # the tracked release is known not to list the big model's architecture
    builds = {BIG: BIG_REPO}
    assert fleet.image_for(card("n"), [BIG_REPO], builds, None, "big") == (
        OWN, "the profile's own image (rented.profile_images.big)")
    assert fleet.image_for(card("n"), [SMALL_REPO], {SMALL: SMALL_REPO}, None, "small")[0] == SHIPPED
    assert fleet.architecture_refusal([BIG], builds, "big") is None, "the operator's pin is never second-guessed"
    start = fleet.engine_start_command([BIG], builds, "big")
    assert "--option expert_parallel" in start
    assert "--option" not in fleet.engine_start_command([SMALL], {SMALL: SMALL_REPO}, "small"), "its own options alone"


async def test_a_profile_machine_is_rented_from_its_image_and_its_record_keeps_it(make_fleet):
    fleet = make_fleet(only_big(profile_images={"big": {"image": OWN}}), [card("n")])
    knows(fleet)
    host = await fleet.rent_one(open_lease(fleet), [])
    assert host is not None and host.profile == "big" and host.image == OWN
    assert fleet.published_ref(host)["image"] == OWN, "a restarted supervisor follows the machine, not the file"


def test_an_image_known_not_to_list_a_builds_architecture_is_not_chosen(make_fleet):
    fleet = make_fleet(pool())
    knows(fleet)
    image, why = fleet.image_for(card("n"), [BIG_REPO], {BIG: BIG_REPO}, None, "big")
    assert image is None
    assert why == (f"architecture: the vllm image this machine would start from ({SHIPPED}) does not list {NEW_ARCH}, "
                   f"which {BIG_REPO} needs; name an image for its profile (rented.profile_images.big) or wait for a "
                   "vllm release that lists it")
    assert fleet.architecture_refusal([BIG], {BIG: BIG_REPO}, "big") == (
        f"no machine is rented for {BIG}: the vllm image this machine would start from ({SHIPPED}) does not list "
        f"{NEW_ARCH}, which {BIG_REPO} needs; name an image for its profile (rented.profile_images.big) or wait for a "
        "vllm release that lists it")


def test_a_release_that_lists_it_is_chosen_and_one_that_does_not_is_passed_over(make_fleet):
    """The newest release lists the architecture, the pinned CUDA 12.9 one does not: a machine on a
    new driver is given the newest; one whose driver only the old line runs on is refused before its
    bid; and the machine is still rented for — some image may serve."""
    fleet = make_fleet(pool())
    knows(fleet, shipped=(NEW_ARCH,), cu129=(OLD_ARCH,))
    fleet.image_tracker.line(engine_images.TRACKS["vllm"][0]).update(tag="v0.35.0", proven=True)
    fleet.architectures.releases["vllm:0.35.0"] = frozenset([*FILLER, NEW_ARCH])
    builds = {BIG: BIG_REPO}
    assert fleet.image_for(card("new", driver_version="590.44.01"), [BIG_REPO], builds, None, "big")[0] == \
        "vllm/vllm-openai:v0.35.0"
    image, why = fleet.image_for(card("old", driver_version="560.35"), [BIG_REPO], builds, None, "big")
    assert image is None and why.startswith("driver: this machine reports 560.35"), why
    assert fleet.architecture_refusal([BIG], builds, "big") is None


async def test_a_machine_no_image_could_load_is_refused_before_any_market_is_asked(make_fleet):
    fleet = make_fleet(only_big(), [card("n")])
    knows(fleet)
    lease = open_lease(fleet)
    reasons = []
    assert await fleet.rent_one(lease, reasons) is None
    assert fleet.provider.queries == [], "no market asked, nothing bid"
    assert reasons[-1].startswith(f"no machine is rented for {BIG}: the vllm image") and NEW_ARCH in reasons[-1]
    refused = [e for e in fleet.events.recent(20) if e["kind"] == "rent_refused"]
    assert len(refused) == 1 and NEW_ARCH in refused[0]["summary"]
    assert await fleet.rent_one(lease, []) is None
    assert len([e for e in fleet.events.recent(20) if e["kind"] == "rent_refused"]) == 1, "said once, not every pass"
    step = next(s for s in await fleet.plan(0) if s["step"] == "acquire")
    assert step["would_rent"] is False and NEW_ARCH in step["architecture"]
    preview = await fleet.market_preview(hours=1, search=False)
    assert NEW_ARCH in preview["next_host"]["architecture"]


async def test_a_workloads_machine_is_refused_the_same_way(make_fleet):
    fleet = make_fleet(pool())
    knows(fleet)
    assert NEW_ARCH in fleet.architecture_refusal([BIG], {BIG: BIG_REPO})
    assert "rented.profile_images)" in fleet.architecture_refusal([BIG], {BIG: BIG_REPO}), "no profile named"


@pytest.mark.parametrize("what", ["registry unread", "build unread", "pinned tag", "both listed"])
def test_unknown_never_refuses(make_fleet, what):
    if what == "pinned tag":
        fleet = make_fleet(pool(image=f"example/vllm:custom@{DIGEST}"))
        knows(fleet)
        expected = f"example/vllm:custom@{DIGEST}"
    else:
        fleet = make_fleet(pool())
        expected = SHIPPED
        if what == "build unread":
            knows(fleet, builds={})
        elif what == "both listed":
            knows(fleet, shipped=(NEW_ARCH,), cu129=(NEW_ARCH,))
    assert fleet.image_for(card("n"), [BIG_REPO], {BIG: BIG_REPO}, None, "big")[0] == expected
    assert fleet.architecture_refusal([BIG], {BIG: BIG_REPO}, "big") is None


# --- reading the two facts ---


def test_the_registry_is_read_by_its_tables_keys_alone():
    text = registry(OLD_ARCH, NEW_ARCH) + textwrap.dedent('''
        _PREVIOUSLY_SUPPORTED_MODELS = {
            "RetiredForCausalLM": "0.9.2",
        }
        # "CommentedForCausalLM": ("x", "y"),
        x = {"__import__('os').system('true')": ("a", "b")}
    ''')
    found = parse_registry(text)
    assert {OLD_ARCH, NEW_ARCH} <= found
    assert "RetiredForCausalLM" not in found and "CommentedForCausalLM" not in found
    assert not any("import" in name for name in found), "only a class name is a key"
    assert parse_registry('"OnlyForCausalLM": ("a", "b"),\n') is None, "too few names: a shape changed, not none listed"
    assert parse_registry("\x00" * 1000 + "(" * 10_000) is None


@pytest.mark.parametrize("image, release", [
    ("vllm/vllm-openai:v0.35.0", "0.35.0"),
    ("vllm/vllm-openai:v0.32.0-cu129@sha256:" + "b" * 64, "0.32.0"),
    ("docker.io/vllm/vllm-openai-rocm:v0.35.1", "0.35.1"),
    ("vllm/vllm-openai-rocm:v0.35.0-rocm7.0", "0.35.0"),
    ("vllm/vllm-openai:nightly", None),
    ("vllm/vllm-openai:v0.36.0rc1", None),
    ("vllm/vllm-openai:latest", None),
    (OWN, None),
    ("example/vllm:v0.35.0", None),
])
def test_which_images_name_a_release(image, release):
    assert release_of("vllm", image) == release
    assert release_of("ollama", "ollama/ollama:0.40.15") is None, "only an engine with a registry is checked"


def test_both_facts_are_read_kept_and_said_unknown_where_not_read(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        known = Architectures(database)
        transport, asked = sources(
            {"0.35.0": registry(OLD_ARCH), "0.34.0": "x" * (architectures.MOST_REGISTRY_BYTES + 1), "0.33.0": 500,
             "0.31.0": "not a registry at all"},
            {BIG_REPO: {"architectures": [NEW_ARCH]}, "example/gated": 401, "example/broken": b"{not json",
             "example/nothing": {"model_type": "x"}, "example/hostile": {"architectures": ["os.system('x')"]}})
        repos = [BIG_REPO, "example/gated", "example/broken", "example/nothing", "example/hostile", "example/absent"]
        releases = [("vllm", v) for v in ("0.35.0", "0.34.0", "0.33.0", "0.31.0")]
        asyncio.run(known.refresh(releases, repos, hub="https://hub.example", transport=transport))
        assert known.supported("vllm", "vllm/vllm-openai:v0.35.0") >= {OLD_ARCH}
        assert known.needs(BIG_REPO) == (NEW_ARCH,)
        for release in ("0.34.0", "0.33.0", "0.31.0"):
            assert known.supported("vllm", f"vllm/vllm-openai:v{release}") is None
        assert known.unknown["release:vllm:0.33.0"][0] == "answered 500"
        assert known.unknown["release:vllm:0.34.0"][0] == "could not be read: ValueError"
        assert known.unknown["release:vllm:0.31.0"][0] == "its text did not read as a registry"
        assert known.unknown["build:example/gated"][0] == "the hub refused it: gated or private"
        assert known.unknown["build:example/absent"][0] == "the hub has no such repository"
        for repo in ("example/broken", "example/nothing", "example/hostile"):
            assert known.needs(repo) is None
        assert all("Authorization" not in url for url in asked)
        assert any(url.startswith("https://hub.example/api/models/example/big-moe?expand") for url in asked)
        # Kept: a restarted supervisor asks neither again.
        again = Architectures(database)
        assert again.needs(BIG_REPO) == (NEW_ARCH,) and again.supported("vllm", "vllm/vllm-openai:v0.35.0")
        assert again.wanted([("vllm", "vllm/vllm-openai:v0.35.0")], [BIG_REPO]) == ([], [])
        # What failed is asked again only after RETRY_S.
        assert known.wanted([("vllm", "vllm/vllm-openai:v0.33.0")], ["example/gated"]) == ([], [])
        later = known.unknown["build:example/gated"][1] + architectures.RETRY_S + 1
        assert known.wanted([("vllm", "vllm/vllm-openai:v0.33.0")], ["example/gated"], now=later) == (
            [("vllm", "0.33.0")], ["example/gated"])
    finally:
        database.close()


def test_the_network_away_reads_nothing_and_refuses_nothing(tmp_path, make_fleet):
    fleet = make_fleet(pool())
    releases, repos = architectures.to_read(fleet.config, fleet.image_tracker, fleet.architectures)
    assert ("vllm", "0.33.0") in releases and BIG_REPO in repos
    asyncio.run(fleet.architectures.refresh(releases, repos, hub="https://hub.example"))  # the suite's: away
    assert fleet.architectures.unknown["release:vllm:0.33.0"][0] == "could not be read: ConnectError"
    assert fleet.image_for(card("n"), [BIG_REPO], {BIG: BIG_REPO}, None, "big")[0] == SHIPPED


# --- saying when a pin can go ---


def test_the_pool_says_once_that_a_profile_image_may_go(make_fleet):
    fleet = make_fleet(pool(profile_images={"big": {"image": OWN}}))
    knows(fleet)
    assert fleet.profile_images_unneeded() == {}
    fleet.say_profile_images_unneeded()
    assert not [e for e in fleet.events.recent(20) if e["kind"] == "profile_image_unneeded"]
    knows(fleet, shipped=(NEW_ARCH,))  # a release that lists it is what the engine would start from
    words = fleet.profile_images_unneeded()["big"]
    assert words.startswith(f"rented.profile_images.big ({OWN}) may be removed: {SHIPPED}")
    fleet.say_profile_images_unneeded()
    fleet.say_profile_images_unneeded()
    said = [e for e in fleet.events.recent(20) if e["kind"] == "profile_image_unneeded"]
    assert len(said) == 1 and said[0]["summary"] == words
    assert fleet.config.profile_image("big").image == OWN, "never removed by the pool"


# --- the options ---


def test_expert_parallel_is_one_of_vllms_options_for_every_family():
    flags, missing = vllm_launch.option_flags(["expert_parallel"], "some_new_family")
    assert flags == ["--enable-expert-parallel"] and missing == []
    assert vllm_launch.option_flags(["tool_calling"], "some_new_family") == ([], ["tool_calling"])


# --- the file, the console and the warnings ---


POOL_YAML = textwrap.dedent(f"""
    pool: {{ name: t, model_set: [{BIG}, {SMALL}], models_per_host: declared }}
    auth: {{ app_keys: [gpma_t], admin_keys: [{ADMIN_KEY}] }}
    catalog:
      {BIG}: {{ variants: [{{ tag: "{BIG_REPO}", engine: vllm, size_gb: 20.0 }}] }}
      {SMALL}: {{ variants: [{{ tag: "{SMALL_REPO}", engine: vllm, size_gb: 3.0 }}] }}
    hosts: []
    limits: {{ max_rented_hosts: 4 }}
    rented:
      provider: fake
      engine: vllm
      workers: 2
      offer_policy: {{ min_disk_gb: 20, max_all_in_hourly: 1.0 }}
      model_profiles:
        big: {{ {BIG}: "{BIG_REPO}" }}
        small: {{ {SMALL}: "{SMALL_REPO}" }}
      rent_profiles: [big, small]
""").strip()


@pytest.fixture
def served(tmp_path):
    def start(extra=""):
        config_path = tmp_path / "pool.yaml"
        config_path.write_text(POOL_YAML + "\n" + textwrap.indent(textwrap.dedent(extra).strip(), "  ")
                               + f"\nrequest_log: {tmp_path / 'gpm.sqlite3'}\n")
        database = Database(tmp_path / "gpm.sqlite3")
        supervisor = Supervisor(load_config(config_path), database, config_path=str(config_path))
        server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
        held.append((server, database))
        api = httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30)
        return supervisor, api, config_path

    loop = BackgroundLoop()
    held = []
    yield start
    for server, database in held:
        server.stop()
        database.close()
    loop.stop()


def test_the_console_shows_a_profiles_own_setup_and_its_save_keeps_it(served):
    supervisor, api, path = served("""
        profile_images: { big: { image: "%s" } }
        profile_engine_options: { big: [expert_parallel] }
    """ % OWN)
    profiles = {p["name"]: p for p in api.get("/pool/status").json()["engine"]["profiles"]}
    assert profiles["big"]["image"] == {"image": OWN, "capabilities": []}
    assert profiles["big"]["engine_options"] == ["expert_parallel"] and profiles["small"]["image"] is None
    same = {"profiles": {"big": {BIG: BIG_REPO}, "small": {SMALL: SMALL_REPO}}, "rent": ["big", "small"]}
    answer = api.put("/pool/config/profiles", json=same)
    assert answer.status_code == 200, answer.text
    assert supervisor.config.profile_image("big").image == OWN, "kept by the save"
    assert supervisor.config.profile_engine_options("big") == ["expert_parallel"]
    renamed = {"profiles": {"huge": {BIG: BIG_REPO}, "small": {SMALL: SMALL_REPO}}, "rent": ["huge", "small"]}
    answer = api.put("/pool/config/profiles", json=renamed)
    assert answer.status_code == 200, answer.text
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["profile_images"] == {} and written["profile_engine_options"] == {}, "taken away with its profile"


def test_validate_and_plan_warn_and_never_refuse(served):
    supervisor, api, path = served()
    supervisor._architecture_transport, _ = sources(
        {"0.33.0": registry(OLD_ARCH), CU129: registry(OLD_ARCH)},
        {BIG_REPO: {"architectures": [NEW_ARCH]}, SMALL_REPO: {"architectures": [OLD_ARCH]}})
    text = path.read_text()
    for where in ("/pool/config/validate", "/pool/config/plan"):
        said = api.post(where, json={"text": text}).json()
        assert not said["errors"], said
        lacking = [w for w in said["warnings"] if NEW_ARCH in w]
        assert len(lacking) == 1 and lacking[0].startswith("rented.model_profiles.big: the vllm image"), said
        assert not any("rented.model_profiles.small" in w for w in said["warnings"])
    # A profile's own image is trusted: nothing said of it.
    pinned = text.replace("rent_profiles: [big, small]",
                          f'rent_profiles: [big, small]\n  profile_images: {{ big: {{ image: "{OWN}" }} }}')
    said = api.post("/pool/config/validate", json={"text": pinned}).json()
    assert said["ok"] and not any(NEW_ARCH in w for w in said["warnings"]), said


def test_what_could_not_be_checked_is_said(served):
    supervisor, api, path = served()  # the suite's transport: nothing answers
    said = api.post("/pool/config/validate", json={"text": path.read_text()}).json()
    assert said["ok"]
    unread = [w for w in said["warnings"] if w.startswith("architecture not checked:")]
    assert len(unread) == 1 and "vllm 0.33.0's model registry (could not be read: ConnectError)" in unread[0]
    assert f"{BIG_REPO}'s configuration (the hub could not be asked: ConnectError)" in unread[0]


def test_adding_a_model_says_its_image_cannot_load_it(served):
    supervisor, api, path = served()
    supervisor._architecture_transport, _ = sources(
        {"0.33.0": registry(OLD_ARCH), CU129: registry(OLD_ARCH)},
        {BIG_REPO: {"architectures": [NEW_ARCH]}, SMALL_REPO: {"architectures": [OLD_ARCH]},
         "example/other-moe": {"architectures": [NEW_ARCH]}})
    answer = api.post("/pool/config/models", json={"add": [{"name": "other", "builds": {"vllm": "example/other-moe"},
                                                             "workloads_only": True}]})
    assert answer.status_code == 200, answer.text
    assert any(NEW_ARCH in w and "rented.model_profiles.big" in w for w in answer.json()["warnings"])


def test_a_build_naming_several_architectures_needs_one_listed_and_a_derived_class_is_unknown(make_fleet):
    """The engine loads the first architecture of a configuration's list it supports, and makes
    sequence classifiers, reward and pooling models from its generative classes: a build is lacking
    only where none of its architectures is listed, each a generative class."""
    fleet = make_fleet(pool())
    knows(fleet, builds={BIG_REPO: ("CustomThingForCausalLM", OLD_ARCH)})
    assert fleet.architecture_refusal([BIG], {BIG: BIG_REPO}, "big") is None, "one listed is enough"
    knows(fleet, builds={BIG_REPO: ("ExampleForSequenceClassification",)})
    assert fleet.architecture_refusal([BIG], {BIG: BIG_REPO}, "big") is None, "a derived class is unknown, not lacking"
    knows(fleet, builds={BIG_REPO: (NEW_ARCH, "OtherNewForConditionalGeneration")})
    assert f"does not list {NEW_ARCH} or OtherNewForConditionalGeneration" in \
        fleet.architecture_refusal([BIG], {BIG: BIG_REPO}, "big")


def test_a_builds_configuration_is_read_again_after_a_week(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    try:
        known = Architectures(database)
        transport, _ = sources({}, {BIG_REPO: {"architectures": [NEW_ARCH]}})
        asyncio.run(known.refresh([], [BIG_REPO], hub="https://hub.example", transport=transport))
        read = known.read_at[BIG_REPO]
        assert known.wanted([], [BIG_REPO], now=read + 60) == ([], [])
        assert known.wanted([], [BIG_REPO], now=read + architectures.BUILD_MAX_AGE_S) == ([], [BIG_REPO])
        assert Architectures(database).read_at[BIG_REPO] == read, "kept with when it was read"
    finally:
        database.close()


def test_a_workloads_builds_are_read_too(make_fleet):
    fleet = make_fleet(pool())
    releases, repos = architectures.to_read(fleet.config, fleet.image_tracker, fleet.architectures,
                                            also=["example/workload-moe"])
    assert "example/workload-moe" in repos and ("vllm", "0.33.0") in releases


def test_nothing_is_checked_before_renting_is_set_up():
    cfg = pool()
    cfg.rented.offer_policy.max_all_in_hourly = None
    assert not cfg.rented.set_up
    assert architectures.subjects(cfg) == []
