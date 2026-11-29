"""A rented machine runs its profile's engine, and a profile may name its models alone (D211),
stage 1: the configuration.

A profile's engine is read from its builds; a profile mixing two is refused; machines of another
engine have their own setup under `rented.engine_setup`; a profile may list model names where each
has one build a rented machine can run. Renting still runs one engine until the second stage, so a
file whose profiles run another engine than `rented.engine` is refused for now. Nothing here rents.
"""

import pytest
from gpm_server.config import EngineSetup, PoolConfig

CHAT, IMAGES, EMBED, CLAUDE = "chat:7b", "painter", "embed:v1", "claude"
PAINTER = "registry.example/me/painter@sha256:" + "a" * 64

CATALOG = {
    CHAT: {"variants": [{"tag": "chat:7b"}]},  # names no engine: `rented.engine`'s
    EMBED: {"variants": [{"tag": "embed:v1", "engine": "ollama"}, {"tag": "org/Embed-v1", "engine": "vllm"}]},
    IMAGES: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080, "start": ["python", "-m", "server"]}]},
    CLAUDE: {"variants": [{"tag": "claude-model", "engine": "anthropic-api",
                           "price": {"input": 1, "output": 5, "cache_write": 1.25}}]},
}


def config(profiles, rent=None, *, engine="ollama", containers=None, models=None, **rented_overrides):
    held = [m for items in profiles.values() for m in (items if isinstance(items, list) else items)]
    model_set = list(dict.fromkeys([CHAT, *held, *(models or [])]))
    containers = IMAGES in model_set if containers is None else containers
    rented = {
        "provider": "fake", "engine": engine, "workers": 1,
        "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
        "model_profiles": profiles,
        "rent_profiles": list(rent if rent is not None else profiles),
    }
    if models is not None:
        rented["models"] = models
    rented.update(rented_overrides)
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": model_set, "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": {name: CATALOG[name] for name in model_set},
        "hosts": [{"id": "laptop", "kind": "local", "workers": 1, "models": [CHAT],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        "containers": {"enabled": containers},
        "rented": rented,
    })


# --- a profile may name its models alone ---


def test_a_model_with_one_build_is_named_alone_and_read_as_its_build():
    loaded = config({"chat": [CHAT]})
    assert loaded.rented.model_profiles["chat"] == {CHAT: "chat:7b"}
    assert loaded.rented.profiles_rented() == {"chat": {CHAT: "chat:7b"}}


def test_a_model_with_several_builds_needs_the_choice_said():
    with pytest.raises(ValueError, match=r"embed:v1.*alone.*2 builds.*embed:v1, org/Embed-v1.*say which"):
        config({"embed": [EMBED]})


def test_a_model_only_hosted_apis_serve_cannot_be_named_alone():
    with pytest.raises(ValueError, match="no build a rented machine can run"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [CHAT, CLAUDE], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]},
            "catalog": {CHAT: CATALOG[CHAT], CLAUDE: CATALOG[CLAUDE]},
            "hosts": [{"id": "laptop", "kind": "local", "models": [CHAT],
                       "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}},
                      {"id": "api", "kind": "hosted", "engine": "anthropic-api",
                       "transport": {"type": "https", "base_url": "https://api.example/v1"}}],
            "rented": {"provider": "fake", "engine": "ollama",
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"api": [CLAUDE]}},
        })


def test_names_alone_and_named_builds_sit_in_one_file():
    loaded = config({"chat": [CHAT], "embed": {EMBED: "embed:v1"}})
    assert loaded.rented.model_profiles == {"chat": {CHAT: "chat:7b"}, "embed": {EMBED: "embed:v1"}}


def test_a_list_naming_a_model_twice_is_refused():
    with pytest.raises(ValueError, match="lists a model twice"):
        config({"chat": [CHAT, CHAT]})


# --- a profile's engine is its builds' ---


def test_a_profiles_engine_is_its_builds_and_an_unmarked_build_takes_rented_engine():
    loaded = config({"chat": [CHAT], "embed": {EMBED: "embed:v1"}})
    assert loaded.profile_engine("chat") == "ollama", "names no engine: rented.engine's"
    assert loaded.profile_engine("embed") == "ollama", "marked ollama"
    assert loaded.profile_engine(None) == "ollama" and loaded.profile_engine("nope") == "ollama"
    assert loaded.rented_engines() == ["ollama"]


def test_a_profile_mixing_two_engines_is_refused():
    with pytest.raises(ValueError, match=r"holds builds for ollama and container: a machine runs one engine — split it"):
        config({"mixed": {EMBED: "embed:v1", IMAGES: PAINTER}}, containers=True)


def test_profiles_on_several_engines_are_rented_side_by_side():
    loaded = config({"chat": [CHAT], "images": [IMAGES]}, containers=True)
    assert loaded.rented_engines() == ["ollama", "container"]
    assert "container" in loaded.engines_in_use()
    vllm = config({"embed": {EMBED: "org/Embed-v1"}}, rent=["embed"])  # a vLLM build, rented.engine ollama
    assert vllm.rented_engines() == ["vllm"]


def test_a_pool_without_profiles_rents_rented_engine():
    loaded = config({}, rent=[])
    assert loaded.rented_engines() == ["ollama"]
    assert loaded.engines_in_use() == ["ollama"]


# --- machine setup by engine ---


def test_rented_engines_setup_is_the_top_level_fields_and_another_has_its_own():
    loaded = config({"chat": [CHAT]}, image="ollama/ollama:0.40.15", engine_options=[],
                    engine_setup={"vllm": {"image": "vllm/vllm-openai:v0.29.0", "engine_options": ["tool_calling"]}})
    assert loaded.rented_setup().image == "ollama/ollama:0.40.15"
    assert loaded.rented_setup("ollama") == loaded.rented_setup()
    assert loaded.rented_setup("vllm").image == "vllm/vllm-openai:v0.29.0"
    assert loaded.rented_image("vllm") == "vllm/vllm-openai:v0.29.0"
    assert loaded.rented_setup("onnx") == EngineSetup(), "nothing set: its own defaults"


def test_rented_engine_named_in_engine_setup_too_is_refused():
    with pytest.raises(ValueError, match=r"rented.engine_setup.ollama says how rented.engine's machines start"):
        config({"chat": [CHAT]}, engine_setup={"ollama": {"image": "ollama/ollama:0.40.15"}})


@pytest.mark.parametrize("engine, words", [
    ("container", "start from the build's image"),
    ("anthropic-api", "a hosted API"),
    ("auto", "cannot name `auto`"),
    ("not-an-engine", "not an installed engine"),
])
def test_engine_setup_names_only_engines_a_rented_machine_runs(engine, words):
    with pytest.raises(ValueError, match=words):
        config({"chat": [CHAT]}, engine_setup={engine: {}})


def test_another_engines_setup_is_held_to_that_engine():
    with pytest.raises(ValueError, match=r"rented.engine_setup.vllm.engine_options names \['not_an_option'\]"):
        config({"chat": [CHAT]}, engine_setup={"vllm": {"engine_options": ["not_an_option"]}})
    with pytest.raises(ValueError, match=r"rented hosts run 'vllm' but the image 'ollama/ollama:0.40.15' is built for 'ollama'"):
        config({"chat": [CHAT]}, engine_setup={"vllm": {"image": "ollama/ollama:0.40.15"}})
    with pytest.raises(ValueError, match=r"rented hosts run 'vllm', but rented.engine_setup.vllm.engine_start starts 'ollama'"):
        config({"chat": [CHAT]}, engine_setup={"vllm": {"engine_start": "nohup ollama serve &"}})


# --- what reads one engine still reads rented.engine where nothing else is said ---


def test_the_helpers_read_rented_engine_by_default():
    loaded = config({"chat": [CHAT]}, image="ollama/ollama:0.40.15")
    assert loaded.rented_image() == "ollama/ollama:0.40.15"
    assert loaded.engine_port() == 11434
    assert loaded.engine_port("vllm") == 8000, "another engine's own port"
    assert loaded.engine_port(profile="chat") == 11434
    assert loaded.rented_container_build() is None and loaded.rented_container_build("chat") is None
    assert loaded.image_needs(["chat:7b"]) == frozenset()


def test_a_container_profiles_build_is_its_image_and_port():
    loaded = config({"images": [IMAGES]}, engine="container", containers=True)
    assert loaded.profile_engine("images") == "container"
    assert loaded.rented_container_build("images").tag == PAINTER
    assert loaded.rented_image(profile="images") == PAINTER
    assert loaded.engine_port(profile="images") == 8080


# --- found by review ---


def _not_set_up(profiles, catalog, model_set, hosts, **rented):
    """A pool whose renting is not set up (D172): no disk, no hourly ceiling."""
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": model_set, "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]},
        "catalog": catalog,
        "hosts": hosts,
        "rented": {"provider": "fake", "model_profiles": profiles, **rented},
    })


LAPTOP = {"id": "laptop", "kind": "local", "workers": 1, "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}


def test_while_renting_is_not_set_up_the_file_is_read_as_before():
    """Found by review: these loaded before D211, and the per-engine checks refused them though
    nothing could be rented. Until renting is set up, `rented.engine` alone is checked."""
    split = _not_set_up({"e": {EMBED: "embed:v1"}}, {EMBED: CATALOG[EMBED]}, [EMBED],
                        [{**LAPTOP, "models": [EMBED]}], split_across_cards={"e": 2})
    assert not split.rented.set_up and split.rented_engines() == ["vllm"]

    hosted = _not_set_up({"api": {CLAUDE: "claude-model"}}, {CHAT: CATALOG[CHAT], CLAUDE: CATALOG[CLAUDE]},
                         [CHAT, CLAUDE],
                         [{**LAPTOP, "models": [CHAT]},
                          {"id": "api", "kind": "hosted", "engine": "anthropic-api",
                           "transport": {"type": "https", "base_url": "https://api.example/v1"}}])
    assert hosted.engines_in_use() == ["ollama", "anthropic-api", "vllm"]


def test_a_profile_whose_engine_no_rented_machine_runs_is_refused():
    with pytest.raises(ValueError, match=r"rented.model_profiles.api holds 'claude' as 'claude-model', a build for "
                                         r"anthropic-api, which a rented machine cannot run: it is a hosted API"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [CHAT, CLAUDE], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]},
            "catalog": {CHAT: CATALOG[CHAT], CLAUDE: CATALOG[CLAUDE]},
            "hosts": [{**LAPTOP, "models": [CHAT]},
                      {"id": "api", "kind": "hosted", "engine": "anthropic-api",
                       "transport": {"type": "https", "base_url": "https://api.example/v1"}}],
            "rented": {"provider": "fake", "engine": "ollama",
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"api": {CLAUDE: "claude-model"}}},
        })


SPEECH = "speech"
SPEECH_BUILDS = {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"]},
                              {"tag": "org/whisper-ggml/ggml-large-v3.bin", "engine": "whisper-cpp", "serves": ["transcribe"]}]}


WHISPER_BOX = {**LAPTOP, "models": [SPEECH], "engine": "whisper-cpp",
               "agent": {"url": "http://127.0.0.1:8096", "bearer_env": "NOT_SET_FOR_TESTS"}}


def test_models_alone_counts_only_builds_a_rented_machine_runs():
    """Found by review: a whisper.cpp build (D148) was counted, so a model with one vLLM build and
    one whisper.cpp build listed alone was refused as having two."""
    audio = [{"image": "vllm/vllm-openai:v0.33.0", "min_driver": "580", "capabilities": ["audio-decoding"]}]
    loaded = _not_set_up({"s": [SPEECH]}, {SPEECH: SPEECH_BUILDS}, [SPEECH], [WHISPER_BOX], images=audio)
    assert loaded.rented.model_profiles["s"] == {SPEECH: "org/Whisper-v3"}
    only_whisper = {"variants": [SPEECH_BUILDS["variants"][1]]}
    with pytest.raises(ValueError, match="lists 'speech', which has no build a rented machine can run"):
        _not_set_up({"s": [SPEECH]}, {SPEECH: only_whisper}, [SPEECH], [WHISPER_BOX])


def test_unmarked_builds_go_with_the_engine_the_others_name_where_it_can_fetch_them():
    """Found by review: a build naming no engine is any machine engine's, so a profile of one
    unmarked build and one vLLM build is a vLLM profile, not a mixed one — but only where vLLM can
    fetch the unmarked build as written. An Ollama tag is not a hub repository (D147)."""
    with pytest.raises(ValueError, match=r"holds 'chat:7b' as 'chat:7b', which vllm — the engine its machines run — "
                                         r"cannot fetch as written \(a hub repository"):
        config({"p": {CHAT: "chat:7b", EMBED: "org/Embed-v1"}})
    repo = {"variants": [{"tag": "org/Chat-7B"}]}  # names no engine, and is a hub repository
    loaded = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["chat-repo", EMBED], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "catalog": {"chat-repo": repo, EMBED: CATALOG[EMBED]}, "hosts": [],
        "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                   "model_profiles": {"p": {"chat-repo": "org/Chat-7B", EMBED: "org/Embed-v1"}}, "rent_profiles": ["p"]},
    })
    assert loaded.profile_engine("p") == "vllm"


def test_while_renting_is_not_set_up_a_profile_runs_rented_engine():
    loaded = _not_set_up({"p": {EMBED: "org/Embed-v1"}}, {EMBED: CATALOG[EMBED]}, [EMBED],
                         [{**LAPTOP, "models": [EMBED]}], engine="ollama")
    assert loaded.profile_engine("p") == "ollama" and loaded.rented_engines() == ["ollama"]


def test_while_renting_is_not_set_up_an_image_need_of_another_engine_is_not_asked():
    """Found by review: as before D211, a profile rented while renting is not set up is judged by
    `rented.engine` alone — a vLLM speech build there needs no audio image yet."""
    loaded = _not_set_up({"speech": {SPEECH: "org/Whisper-v3"}}, {SPEECH: SPEECH_BUILDS}, [SPEECH], [WHISPER_BOX],
                         engine="ollama", rent_profiles=["speech"])
    assert not loaded.rented.set_up


def test_a_hosted_build_beside_a_machines_build_is_refused_for_what_it_is_not_split():
    with pytest.raises(ValueError, match=r"holds 'claude' as 'claude-model', a build for anthropic-api.*cannot run") as refused:
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [CHAT, CLAUDE], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {CHAT: CATALOG[CHAT], CLAUDE: CATALOG[CLAUDE]},
            "hosts": [{**LAPTOP, "models": [CHAT]},
                      {"id": "api", "kind": "hosted", "engine": "anthropic-api",
                       "transport": {"type": "https", "base_url": "https://api.example/v1"}}],
            "rented": {"provider": "fake", "engine": "ollama",
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"both": {CHAT: "chat:7b", CLAUDE: "claude-model"}}},
        })
    assert "split it" not in str(refused.value)


def test_several_container_images_are_several_profiles_under_a_container_pool():
    second = "registry.example/me/other@sha256:" + "c" * 64
    catalog = {IMAGES: CATALOG[IMAGES], "other": {"variants": [{"tag": second, "engine": "container", "port": 8081,
                                                               "start": ["python", "-m", "other"]}]}}
    loaded = PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": [IMAGES, "other"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "catalog": catalog, "containers": {"enabled": True}, "hosts": [],
        "rented": {"provider": "fake", "engine": "container",
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                   "model_profiles": {"a": [IMAGES], "b": ["other"]}, "rent_profiles": ["a", "b"]},
    })
    assert loaded.engine_port(profile="a") == 8080 and loaded.engine_port(profile="b") == 8081
    with pytest.raises(ValueError, match=r"rented.model_profiles.ab holds one model"):
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": [IMAGES, "other"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": catalog, "containers": {"enabled": True}, "hosts": [],
            "rented": {"provider": "fake", "engine": "container",
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"ab": {IMAGES: PAINTER, "other": second}}, "rent_profiles": ["ab"]},
        })


# --- every profile's builds are ones its engine fetches (the owner's tightening, 2026-11-29) ---


GEMMA = {"variants": [{"tag": "gemma4:31b"}, {"tag": "google/gemma-4-31b-it", "engine": "vllm"}]}


def _vllm_pool(profiles, offer_policy=None):
    return PoolConfig.model_validate({
        "pool": {"name": "test", "model_set": ["gemma4"], "models_per_host": "declared"},
        "auth": {"app_keys": ["k"]}, "catalog": {"gemma4": GEMMA},
        "hosts": [{**LAPTOP, "models": ["gemma4"]}],
        "rented": {"provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9",
                   **({"offer_policy": offer_policy} if offer_policy else {}),
                   "model_profiles": profiles, "rent_profiles": list(profiles)},
    })


def test_a_vllm_pools_profile_of_an_ollama_tag_is_refused():
    """Loaded before D211: a vLLM machine told to fetch `gemma4:31b` from the hub is never ready,
    and is replaced until the lease's cap. The owner chose to refuse it."""
    with pytest.raises(ValueError, match=r"rented.model_profiles.chat holds 'gemma4' as 'gemma4:31b', which vllm — the "
                                         r"engine its machines run — cannot fetch as written \(a hub repository, "
                                         r"owner/name\). Name a build of 'gemma4' for vllm"):
        _vllm_pool({"chat": {"gemma4": "gemma4:31b"}}, {"min_disk_gb": 20, "max_all_in_hourly": 0.6})


def test_a_vllm_pools_profile_of_a_hub_repository_loads_and_of_its_ollama_tag_does_not():
    set_up = {"min_disk_gb": 20, "max_all_in_hourly": 0.6}
    loaded = _vllm_pool({"chat": {"gemma4": "google/gemma-4-31b-it"}}, set_up)
    assert loaded.profile_engine("chat") == "vllm"
    with pytest.raises(ValueError, match="cannot fetch as written"):
        _vllm_pool({"chat": {"gemma4": "gemma4:31b"}}, set_up)


def test_a_pool_not_set_up_to_rent_is_not_held_to_it_and_one_set_up_is():
    assert not _vllm_pool({"chat": {"gemma4": "gemma4:31b"}}).rented.set_up
    with pytest.raises(ValueError, match="cannot fetch as written"):
        _vllm_pool({"chat": {"gemma4": "gemma4:31b"}}, {"min_disk_gb": 20, "max_all_in_hourly": 0.6})


def test_a_model_outside_the_set_is_refused_as_that_not_as_a_build_its_engine_cannot_fetch():
    with pytest.raises(ValueError, match="not in the pool's set") as refused:
        PoolConfig.model_validate({
            "pool": {"name": "test", "model_set": ["gemma4"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]}, "catalog": {"gemma4": GEMMA}, "hosts": [{**LAPTOP, "models": ["gemma4"]}],
            "rented": {"provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9",
                       "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.6},
                       "model_profiles": {"chat": {"gemma4": "google/gemma-4-31b-it", "other:1b": "other:1b"}},
                       "rent_profiles": ["chat"]},
        })
    assert "cannot fetch" not in str(refused.value)
