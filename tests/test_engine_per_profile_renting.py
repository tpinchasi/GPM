"""A rented machine runs its profile's engine (D211), stage 2: renting.

A pool whose profiles run on several engines rents them side by side: each machine is sized,
imaged, started, recorded and published with its own profile's engine, and a replacement is
bought as the host it replaces was. Against the fake provider; nothing here spends money.
"""

import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.supervisor.renting import Fleet

BIG, PAINTER_MODEL = "big:26b", "painter"
BIG_FP4 = "org/Big-26B-NVFP4"
PAINTER = "registry.example/me/painter@sha256:" + "b" * 64
OLLAMA_IMAGE, VLLM_IMAGE = "ollama/ollama:0.40.15", "vastai/vllm:v0.29.0-cuda-12.9"

CATALOG = {
    BIG: {"variants": [{"tag": BIG, "engine": "ollama", "size_gb": 17.0},
                       {"tag": BIG_FP4, "engine": "vllm", "size_gb": 17.0}]},
    PAINTER_MODEL: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080,
                                  "start": ["python", "-m", "server", "--port", "8080"]}]},
}
PROFILES = {"chat-vllm": {BIG: BIG_FP4}, "chat": {BIG: BIG}, "images": [PAINTER_MODEL]}


def config(rent=("chat-vllm", "chat", "images"), profiles=None, **rented_overrides):
    rented = {
        "provider": "fake", "engine": "vllm", "image": VLLM_IMAGE, "workers": 2,
        "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
        "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
        "engine_setup": {"ollama": {"image": OLLAMA_IMAGE}},
        "model_profiles": PROFILES if profiles is None else profiles,
        "rent_profiles": list(rent),
    }
    rented.update(rented_overrides)
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": CATALOG,
        "containers": {"enabled": True},
        "hosts": [],
        "rented": rented,
    })


@pytest.fixture
def make_fleet(tmp_path):
    databases = []

    def build(cfg):
        database = Database(tmp_path / f"gpm{len(databases)}.sqlite3")
        databases.append(database)
        offers = [default_offer(f"o-{i}", f"m-{i}") for i in range(1, 6)]
        return Fleet(cfg, cfg.rented, FakeProvider(offers=offers), LeaseStore(database), EventLog(database),
                     SpendLedger(database))

    yield build
    for database in databases:
        database.close()


def open_lease(fleet):
    return fleet.leases.open(workers=6, max_hours=4, max_spend=10.0, allow_rent=True,
                             pool_max_all_in_hourly=fleet.rented.max_all_in_hourly)


async def test_profiles_on_three_engines_rent_a_machine_of_each_with_its_own_setup(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    first = await fleet.rent_one(lease, [])
    second = await fleet.rent_one(lease, [])
    third = await fleet.rent_one(lease, [])
    by_profile = {h.profile: h for h in (first, second, third)}
    assert set(by_profile) == {"chat-vllm", "images", "chat"}

    vllm, container, ollama = by_profile["chat-vllm"], by_profile["images"], by_profile["chat"]
    assert (vllm.engine, vllm.engine_port, vllm.image) == ("vllm", 8000, VLLM_IMAGE)
    assert (ollama.engine, ollama.engine_port, ollama.image) == ("ollama", 11434, OLLAMA_IMAGE)
    assert (container.engine, container.engine_port, container.image) == ("container", 8080, PAINTER)

    onstart = {h.profile: fleet.provider.instances[h.instance.instance_id].spec.onstart for h in (vllm, container, ollama)}
    assert "python" in onstart["images"] and "8080" in onstart["images"], "the build's own start"
    assert "ollama" in onstart["chat"] and "ollama" not in onstart["chat-vllm"]
    assert {fleet.published_ref(h)["engine"] for h in (vllm, container, ollama)} == {"vllm", "container", "ollama"}
    assert fleet.engine_of(ollama).name == "ollama" and fleet.port_of(container) == 8080


async def test_each_machine_is_sized_and_built_for_its_own_engine(make_fleet):
    fleet = make_fleet(config())
    assert fleet.builds_of([BIG], {BIG: BIG}) == {BIG: BIG}
    assert fleet.engine_name_for({BIG: BIG}) == "ollama"
    assert fleet.engine_name_for({BIG: BIG_FP4}) == "vllm"
    assert fleet.engine_name_for({PAINTER_MODEL: PAINTER}) == "container"
    assert fleet.engine_name_for({}) == "vllm", "no builds: rented.engine"
    assert "--proxy" not in fleet.engine_start_command([BIG], {BIG: BIG_FP4})
    env = fleet.instance_env(2, [BIG], {BIG: BIG})
    assert any("11434" in value for value in env.values()), env


async def test_a_replacement_is_bought_as_the_host_it_replaces(make_fleet):
    fleet = make_fleet(config())
    lease = open_lease(fleet)
    hosts = [await fleet.rent_one(lease, []) for _ in range(3)]
    ollama = next(h for h in hosts if h.profile == "chat")
    fleet._waiting_by_model = {PAINTER_MODEL: 5}  # left to itself, the next machine would be an images one
    assert fleet.profile_for_new_host() == "images"

    await fleet.give_up_for_value(ollama, "worse value than the market", 0.5)
    assert fleet.profile_for_new_host() == "chat", "bought as the host it replaces was"
    replacement = await fleet.rent_one(lease, [])
    assert (replacement.profile, replacement.engine) == ("chat", "ollama")
    assert fleet.profile_for_new_host() == "images", "the held replacement is done"


# --- the per-engine checks the first stage could not reach ---


def test_a_container_profile_beside_another_engine_holds_one_model_that_says_how_it_starts():
    tiny = {"variants": [{"tag": "tiny:1b"}]}  # names no engine: goes with the container build
    with pytest.raises(ValueError, match=r"rented.model_profiles.both holds one model"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL, "tiny"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {**CATALOG, "tiny": tiny}, "containers": {"enabled": True},
            "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"chat": {BIG: BIG}, "both": {PAINTER_MODEL: PAINTER, "tiny": "tiny:1b"}},
                       "rent_profiles": ["chat", "both"]},
        })
    no_start = {**CATALOG, PAINTER_MODEL: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080}]}}
    with pytest.raises(ValueError, match="says no `start`"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, PAINTER_MODEL], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": no_start, "containers": {"enabled": True}, "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"chat": {BIG: BIG}, "images": {PAINTER_MODEL: PAINTER}},
                       "rent_profiles": ["chat", "images"]},
        })


def test_another_engines_profile_split_across_cards_is_held_to_that_engine():
    with pytest.raises(ValueError, match=r"rented hosts run 'ollama', which cannot be told to split"):
        config(split_across_cards={"chat": 2})
    with pytest.raises(ValueError, match=r"rented.engine_setup.vllm.engine_start replaces it"):
        config(engine="ollama", image=OLLAMA_IMAGE, engine_setup={"vllm": {"image": VLLM_IMAGE,
                                                                             "engine_start": "vllm serve x"}},
               split_across_cards={"chat-vllm": 2})


def test_another_engines_profile_needs_an_image_that_carries_what_its_builds_need():
    speech = {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"]}]}
    with pytest.raises(ValueError, match=r"`rented.engine_setup.vllm.images` with `capabilities: \['audio-decoding'\]`"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [BIG, "speech"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {BIG: CATALOG[BIG], "speech": speech}, "hosts": [],
            "rented": {"provider": "fake", "engine": "ollama", "image": OLLAMA_IMAGE,
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "engine_setup": {"vllm": {"images": [{"image": VLLM_IMAGE, "min_driver": "550"}]}},
                       "model_profiles": {"chat": {BIG: BIG}, "speech": ["speech"]},
                       "rent_profiles": ["chat", "speech"]},
        })
