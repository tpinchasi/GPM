"""The operator's best model per operation and language (D350, D351), and what
each model does (D345), said to a key in `GET /pool/status`.

`pool.best` names, for the shared workload, one model per operation — the same for every language,
or one per ISO 639-1 language with a `default` beside them; `workloads.best` does so per workload,
an operation at a time over the pool's. The file is refused where a named model is not the key's,
does not serve the operation, or does not take the language. The status says what each of the key's
models does (`models`) and, without naming any model, what the key can have done and in which
languages (`best`). Advice only: a request still names its model. Fake engines; no GPU, no account.
"""

from __future__ import annotations

import json
import time

import pytest
import yaml
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server.config import ANY_INPUT, PoolConfig, best_as_written
from gpm_server.configplan import _as_yaml, without_run_limits
from gpm_server.workload_store import Workload, WorkloadStore
from pydantic import ValidationError

WHISPER = "owner/whisper-test"
CATALOG = {
    "chat": {"variants": [{"tag": "chat:7b"}]},
    "vision": {"variants": [{"tag": "vision:7b", "inputs": ["image"]}]},
    "listener": {"variants": [{"tag": WHISPER, "engine": "vllm", "serves": ["transcribe"]}]},
    "listener-he": {"variants": [{"tag": "owner/whisper-he", "engine": "vllm", "serves": ["transcribe"],
                                  "languages": ["he"]}]},
    "picture": {"variants": [{"tag": "provider-picture", "engine": "openai-api", "serves": ["image"],
                              "languages": ["en"], "price": {"per_image": 0.04}}]},
}
HOSTS = [
    {"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:9"},
     "models": ["chat", "vision"]},
    {"id": "gpu", "kind": "local", "engine": "vllm", "transport": {"type": "http", "base_url": "http://127.0.0.1:9"},
     "models": ["listener"]},
    {"id": "gpu-he", "kind": "local", "engine": "vllm",
     "transport": {"type": "http", "base_url": "http://127.0.0.1:9"}, "models": ["listener-he"]},
    {"id": "provider", "kind": "hosted", "engine": "openai-api", "workers": 4,
     "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1", "bearer_env": "TEST_HOSTED_KEY"}},
]


def config(best=None, workloads=None, catalog=None, model_set=None):
    catalog = catalog or CATALOG
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": model_set or [m for m, e in catalog.items() if not e.get("workloads_only")],
                 "models_per_host": "declared", **({"best": best} if best is not None else {})},
        "auth": {"app_keys": [APP_KEY]},
        "catalog": catalog,
        "hosts": HOSTS,
        **({"workloads": {"best": workloads}} if workloads is not None else {}),
    })


def plain(**by_language):
    """An entry for whatever a job starts from, its languages each to an ordered list."""
    return {ANY_INPUT: {language: [models] if isinstance(models, str) else models
                        for language, models in by_language.items()}}


def refusal(**given):
    with pytest.raises(ValidationError) as caught:
        config(**given)
    return str(caught.value)


# --- the file ---


def test_a_bare_name_is_every_language_and_a_table_is_by_language():
    pool = config(best={"chat": "chat", "transcribe": {"default": "listener", "he": "listener-he"},
                        "image": {"en": "picture"}})
    assert pool.pool.best == {"chat": plain(default="chat"),
                              "transcribe": plain(default="listener", he="listener-he"),
                              "image": plain(en="picture")}
    assert config().pool.best == {} and config().workloads.best == {}


@pytest.mark.parametrize(("best", "words"), [
    ({"draw": "picture"}, "'draw', which is not an operation"),
    ({"chat": {"HE": "chat"}}, "'HE': a language is an ISO 639-1 code"),
    ({"chat": {"heb": "chat"}}, "'heb': a language is an ISO 639-1 code"),
    ({"chat": {"xx": "chat"}}, "'xx': a language is an ISO 639-1 code"),
    ({"chat": {}}, "pool.best.chat is a model's name"),
    ({"chat": []}, "pool.best.chat is a model's name, or a list of names"),
    ({"chat": ["chat", 3]}, "pool.best.chat is a model's name, or a list of names"),
    ({"chat": {"he": []}}, "pool.best.chat.he is a model's name, or a list of names"),
    ({"chat": {"default": ""}}, "pool.best.chat.default is a model's name"),
    ("chat", "maps each operation"),
])
def test_a_table_not_in_its_shape_is_refused_naming_where(best, words):
    assert words in refusal(best=best)


def test_a_best_model_the_shared_key_cannot_use_is_refused_naming_model_operation_and_workload():
    catalog = {**CATALOG, "private": {"variants": [{"tag": "private:7b"}], "workloads_only": True}}
    said = refusal(best={"chat": "private"}, catalog=catalog)
    assert "pool.best.chat names 'private' for chat in the shared workload" in said
    assert "not in pool.model_set" in said


def test_a_best_model_whose_builds_do_not_serve_the_operation_is_refused():
    said = refusal(best={"transcribe": {"he": "chat"}})
    assert "pool.best.transcribe.he names 'chat' for transcribe in the shared workload" in said
    assert "no build of it this pool could hold serves transcribe" in said


def test_a_best_model_for_a_language_its_builds_do_not_take_is_refused():
    said = refusal(best={"image": {"he": "picture"}})
    assert "pool.best.image.he names 'picture' for image in he" in said and "take en only" in said
    # As its default it is fine: the app is told to write in English.
    assert config(best={"image": "picture"}).pool.best == {"image": plain(default="picture")}


def test_a_builds_languages_are_iso_codes():
    catalog = {**CATALOG, "chat": {"variants": [{"tag": "chat:7b", "languages": ["English"]}]}}
    with pytest.raises(ValidationError, match="languages lists ISO 639-1 codes"):
        config(catalog=catalog)
    catalog = {**CATALOG, "chat": {"variants": [{"tag": "chat:7b", "languages": ["en", "en"]}]}}
    with pytest.raises(ValidationError, match="names a language twice"):
        config(catalog=catalog)


def test_norwegian_written_bare_is_yaml_s_false_and_is_refused_saying_to_quote_it():
    catalog = {**CATALOG, "chat": {"variants": [{"tag": "chat:7b", "languages": yaml.safe_load("[en, no]")}]}}
    with pytest.raises(ValidationError, match='quote it: "no"'):
        config(catalog=catalog)
    with pytest.raises(ValidationError, match='quote it: "no"'):
        config(best={"chat": yaml.safe_load("{default: chat, no: vision}")})
    # Written back by the pool, it is quoted, so it reads back as Norwegian.
    assert yaml.safe_load(_as_yaml({"chat": {"default": "chat", "no": "vision"}})) == {
        "chat": {"default": "chat", "no": "vision"}}


def test_a_workloads_best_names_a_workload_and_models_of_the_catalog():
    catalog = {**CATALOG, "private": {"variants": [{"tag": "private:7b"}], "workloads_only": True}}
    pool = config(workloads={"research": {"chat": "private"}}, catalog=catalog)
    assert pool.workloads.best == {"research": {"chat": plain(default="private")}}
    assert "not a workload's name" in refusal(workloads={"Research": {"chat": "chat"}})
    said = refusal(workloads={"research": {"chat": "nowhere"}})
    assert "workloads.best.research.chat names 'nowhere' for chat in workload 'research'" in said
    said = refusal(workloads={"research": {"image": "chat"}})
    assert "workloads.best.research.image names 'chat' for image in workload 'research'" in said


def test_a_workloads_entry_replaces_the_pools_for_its_operation_and_keeps_the_rest_it_serves():
    pool = config(best={"chat": {"default": "chat", "he": "vision"}, "transcribe": "listener"},
                  workloads={"research": {"chat": "vision"}})
    assert pool.best_for(None, pool.pool.model_set) == {"chat": plain(default="chat", he="vision"),
                                                         "transcribe": plain(default="listener")}
    # Its chat entry, whole; the pool's transcribe entry, where it serves that model.
    assert pool.best_for("research", ["vision", "listener"]) == {"chat": plain(default="vision"),
                                                                 "transcribe": plain(default="listener")}
    assert pool.best_for("research", ["vision"]) == {"chat": plain(default="vision")}
    assert pool.best_for("other", ["chat"]) == {"chat": plain(default="chat")}


def test_a_model_leaving_the_set_takes_its_best_entries_with_it():
    pool = config(best={"chat": {"default": "chat", "he": "vision"}, "transcribe": "listener"})
    text = ("pool:\n  name: t\n  model_set: [chat, vision, listener]\n"
            "  best: {chat: {default: chat, he: vision}, transcribe: listener}\n")
    written = without_run_limits(text, pool, ["chat", "picture"])
    assert 'best: { chat: "chat" }' in written
    # A workload's goes too, but for a model only workloads serve.
    catalog = {**CATALOG, "private": {"variants": [{"tag": "private:7b"}], "workloads_only": True}}
    pool = config(catalog=catalog, workloads={"research": {"chat": "private", "transcribe": "listener"},
                                              "other": {"transcribe": "listener"}})
    text = ("pool:\n  name: t\nworkloads:\n  best:\n    research: {chat: private, transcribe: listener}\n"
            "    other: {transcribe: listener}\n")
    written = without_run_limits(text, pool, ["chat", "vision"])
    assert yaml.safe_load(written)["workloads"]["best"] == {"research": {"chat": "private"}}


# --- the status ---


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setenv("TEST_HOSTED_KEY", "test-hosted-key")
    with pool_harness(
        [EngineSpec(id="mac", resident={"chat:7b", "vision:7b"}),
         EngineSpec(id="gpu", resident={WHISPER}, engine="vllm"),
         EngineSpec(id="gpu-he", resident={"owner/whisper-he"}, engine="vllm")],
        model_set=[m for m in CATALOG], catalog=CATALOG,
        pool_settings={"models_per_host": "declared",
                       "best": {"chat": {"default": "chat", "ar": "vision"},
                                "transcribe": {"default": "listener", "he": "listener-he"},
                                "image": "picture"}},
        host_overrides={"mac": {"models": ["chat", "vision"]}, "gpu": {"models": ["listener"]},
                        "gpu-he": {"models": ["listener-he"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1",
                                    "bearer_env": "TEST_HOSTED_KEY"}}],
        extra_config={"workloads": {"best": {"research": {"chat": "vision"}}}},
    ) as running:
        yield running


def status(pool, key=APP_KEY):
    with pool.client(key=key) as client:
        answer = client.get("/pool/status")
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_the_status_says_what_each_model_does_and_never_which_host_holds_it(pool):
    models = status(pool)["models"]
    assert set(models) == set(CATALOG)
    assert models["vision"]["kinds"] == ["chat", "embed"] and models["vision"]["inputs"] == ["image", "text"]
    assert models["vision"]["outputs"] == ["embedding", "text"]
    assert models["chat"]["inputs"] == ["text"] and "languages" not in models["chat"]
    assert models["listener"]["kinds"] == ["transcribe"] and models["listener"]["inputs"] == ["audio"]
    assert models["listener"]["outputs"] == ["text"]
    assert models["listener-he"]["languages"] == ["he"]
    # The hosted API here answers nothing, so its model is not ready.
    assert models["picture"] == {"kinds": ["image"], "inputs": ["text"], "outputs": ["image"], "languages": ["en"],
                                 "ready": False,
                                 "best_for": {"image": ["default"]}}
    assert models["chat"]["ready"] is True and models["listener"]["ready"] is True
    assert models["listener"]["best_for"] == {"transcribe": ["default"]}
    assert models["vision"]["best_for"] == {"chat": ["ar"]}
    for entry in models.values():
        assert not {"host", "host_id", "hosts"} & set(entry)


#: A single name: the first of one choice.
FIRST = {"choice": 1, "choices": 1}


def test_the_best_per_operation_is_said_by_language_without_a_models_name(pool):
    best = status(pool)["best"]
    assert best == {
        "chat": {"default": {"inputs": ["text"], "input_languages": None, "ready": True, **FIRST},
                 "by_language": {"ar": {"inputs": ["image", "text"], "input_languages": None, "ready": True,
                                        **FIRST}}},
        "image": {"default": {"inputs": ["text"], "input_languages": ["en"], "ready": False, **FIRST},
                  "by_language": {}},
        "transcribe": {"default": {"inputs": ["audio"], "input_languages": None, "ready": True, **FIRST},
                       "by_language": {"he": {"inputs": ["audio"], "input_languages": ["he"], "ready": True,
                                              **FIRST}}},
    }
    assert not any(name in json.dumps(best) for name in ("vision", "listener", "picture", "chat:7b", WHISPER))


def test_a_model_not_ready_is_said_so(pool):
    pool.stop_supervisor()
    pool.database.execute("UPDATE hosts SET state = 'unreachable', updated_at = ? WHERE host_id = 'gpu'",
                          (time.time() + 1,))
    pool.loop.run(pool.state.registry.refresh())
    said = status(pool)
    assert said["models"]["listener"]["ready"] is False and said["models"]["chat"]["ready"] is True
    assert said["best"]["transcribe"]["default"]["ready"] is False


def test_a_workloads_key_sees_its_own_models_and_best(pool):
    pool.stop_supervisor()
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name="research", model="vision", builds={"vision": "vision:7b"}, latency_s=20, parallel=4,
                          kind="roi", lease_id="lease-research", state="serving", workers_per_host=4,
                          hosts_at_start=1, plan={}, created_at=now, updated_at=now))
    _, key = store.mint_key("research")
    pool.loop.run(pool.state.registry.refresh())
    said = status(pool, key)
    assert said["workload"] == "research"
    assert set(said["models"]) == {"vision"}
    assert said["models"]["vision"]["best_for"] == {"chat": ["default"]}
    # Its own chat entry over the pool's; the pool's others name models it does not serve.
    assert set(said["best"]) == {"chat"} and said["best"]["chat"]["by_language"] == {}
    assert said["best"]["chat"]["default"]["inputs"] == ["image", "text"]
    # No machine of its own yet, and not borrowing: the shared workload's ready Mac is not its.
    assert said["models"]["vision"]["ready"] is False and said["best"]["chat"]["default"]["ready"] is False
    pool.database.execute("UPDATE hosts SET workload = 'research', updated_at = ? WHERE host_id = 'mac'",
                          (time.time() + 1,))
    pool.loop.run(pool.state.registry.refresh())
    said = status(pool, key)
    assert said["models"]["vision"]["ready"] is True and said["best"]["chat"]["default"]["ready"] is True
    # Its machine ready for another model alone (D277) is not ready for this one.
    mac = next(h for h in pool.state.hosts if h.host_id == "mac")
    mac.resident = frozenset({"chat:7b"})
    assert status(pool, key)["models"]["vision"]["ready"] is False


def test_a_pool_with_no_best_says_an_empty_best(monkeypatch):
    with pool_harness([EngineSpec(id="mac", resident={"m1"})], model_set=["m1"]) as running:
        said = status(running)
    assert said["best"] == {} and said["models"]["m1"]["kinds"] == ["chat", "embed"]
    assert "best_for" not in said["models"]["m1"]


# --- a workload created against its best ---


@pytest.fixture
def renting():
    from fakes.harness import ServerHandle  # noqa: F401 - the harness's, as the other workload tests use it
    from gpm_server.providers import default_offer

    catalog = {"m1": {"variants": [{"tag": "m1"}]},
               "chat": {"variants": [{"tag": "chat", "size_gb": 4}], "workloads_only": True},
               "embed": {"variants": [{"tag": "embed", "size_gb": 1}], "workloads_only": True}}
    with pool_harness(
        [EngineSpec(id="laptop", resident={"m1"}, workers=4)],
        model_set=["m1"], catalog=catalog,
        rentable=[EngineSpec(id="market-0", resident={"chat", "embed"}, workers=4)],
        rented={"provider": "fake", "workers": 2, "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 1.0},
                "teardown": {"idle_minutes": 30}},
        extra_config={"limits": {"max_rented_hosts": 2},
                      "workloads": {"min_reliability": 0.0, "best": {"research": {"chat": "chat"}}}},
    ) as harness:
        harness.supervisor.fleet.provider.offers = [default_offer("o-0", "m-0", min_bid_hourly=0.2, download_per_gb=0.0)]
        yield harness


def test_a_workload_created_without_its_best_model_is_refused_naming_it(renting):
    from gpm_server.supervisor.workloads import WorkloadRefused, WorkloadRequest
    from gpm_server.workload_store import ModelTarget

    def plan(name, *models):
        return renting.loop.run(renting.supervisor.workloads.plan(
            WorkloadRequest.of(name, [ModelTarget(m, 30, 2) for m in models], 2, max_spend=5.0)))

    with pytest.raises(WorkloadRefused) as refused:
        plan("research", "embed")
    said = str(refused.value)
    assert "'chat'" in said and "for chat" in said and "workload 'research' would not serve it" in said
    assert plan("research", "chat", "embed").get("refused") is None
    assert plan("other", "embed").get("refused") is None, "a workload the file does not name is not held to it"


# --- an ordered list, the first ready model wins (D362) ---


def test_a_list_is_allowed_wherever_a_name_is_and_kept_in_its_order():
    pool = config(best={"chat": ["vision", "chat"],
                        "transcribe": {"default": ["listener"], "he": ["listener-he", "listener"]}})
    assert pool.pool.best == {"chat": plain(default=["vision", "chat"]),
                              "transcribe": plain(default="listener", he=["listener-he", "listener"])}
    assert best_as_written(pool.pool.best) == {"chat": ["vision", "chat"],
                                               "transcribe": {"default": "listener", "he": ["listener-he", "listener"]}}
    assert config(best=best_as_written(pool.pool.best)).pool.best == pool.pool.best


def test_every_model_of_a_list_is_checked_and_named_once():
    said = refusal(best={"chat": ["chat", "listener"]})
    assert "pool.best.chat names 'listener' for chat in the shared workload" in said and "serve transcribe" in said
    assert "pool.best.chat names 'chat' twice" in refusal(best={"chat": ["chat", "chat"]})
    assert "pool.best.chat.ar names 'vision' twice" in refusal(best={"chat": {"ar": ["vision", "vision"]}})
    said = refusal(best={"transcribe": {"he": ["listener-he", "picture"]}})
    assert "pool.best.transcribe.he names 'picture' for transcribe" in said
    said = refusal(best={"image": {"he": ["picture"]}})
    assert "for image in he" in said and "take en only" in said
    said = refusal(workloads={"research": {"chat": ["vision", "nowhere"]}})
    assert "workloads.best.research.chat names 'nowhere' for chat in workload 'research'" in said


def test_a_model_leaving_the_set_leaves_its_lists_and_the_rest_keep_their_order():
    pool = config(best={"chat": {"default": ["vision", "chat"], "he": ["chat", "vision"]}})
    text = "pool:\n  name: t\n  best: {chat: {default: [vision, chat], he: [chat, vision]}}\n"
    assert yaml.safe_load(without_run_limits(text, pool, ["chat", "listener"]))["pool"]["best"] == {
        "chat": {"default": "chat", "he": "chat"}}
    kept = without_run_limits(text, pool, ["vision", "chat"])
    assert kept == text, "nothing leaves: the file is not rewritten"


def test_a_workloads_list_is_its_operations_whole_entry_and_keeps_the_models_it_serves():
    pool = config(best={"chat": ["chat", "vision"]}, workloads={"research": {"chat": ["vision", "chat"]}})
    assert pool.best_for("research", ["chat"]) == {"chat": plain(default=["chat"])}
    assert pool.best_for("research", ["vision", "chat"]) == {"chat": plain(default=["vision", "chat"])}
    assert pool.best_for(None, ["vision"]) == {"chat": plain(default=["vision"])}


@pytest.fixture
def ranked():
    """A big model on a big machine, a small one on a small machine, a tiny one on a third."""
    catalog = {"big": {"variants": [{"tag": "big:70b"}]}, "small": {"variants": [{"tag": "small:7b"}]},
               "tiny": {"variants": [{"tag": "tiny:1b"}]}}
    with pool_harness(
        [EngineSpec(id="rig", resident={"big:70b"}), EngineSpec(id="mac", resident={"small:7b"}),
         EngineSpec(id="pi", resident={"tiny:1b"})],
        model_set=list(catalog), catalog=catalog,
        pool_settings={"models_per_host": "declared",
                       "best": {"chat": {"default": ["big", "small"], "he": ["tiny", "big"]}}},
        host_overrides={"rig": {"models": ["big"]}, "mac": {"models": ["small"]}, "pi": {"models": ["tiny"]}},
        extra_config={"workloads": {"best": {"research": {"chat": ["big", "small"]}}}},
    ) as running:
        running.stop_supervisor()
        yield running


def down(pool, *hosts):
    for host in hosts:
        pool.database.execute("UPDATE hosts SET state = 'unreachable', updated_at = ? WHERE host_id = ?",
                              (time.time() + 1, host))
    pool.loop.run(pool.state.registry.refresh())


def test_the_first_ready_model_of_a_list_is_the_answer(ranked):
    said = status(ranked)
    best, models = said["best"]["chat"], said["models"]
    assert best["default"] == {"inputs": ["text"], "input_languages": None, "ready": True, "choice": 1, "choices": 2}
    assert best["by_language"]["he"]["choice"] == 1
    assert models["big"]["best_for"] == {"chat": ["default"]} and models["tiny"]["best_for"] == {"chat": ["he"]}
    assert "best_for" not in models["small"], "a model behind a ready one is no answer now"
    assert not any(name in json.dumps(said["best"]) for name in ("big", "small", "tiny"))


def test_with_the_first_not_ready_the_next_ready_one_is(ranked):
    down(ranked, "rig")
    said = status(ranked)
    assert said["best"]["chat"]["default"] == {"inputs": ["text"], "input_languages": None, "ready": True,
                                               "choice": 2, "choices": 2}
    assert said["models"]["small"]["best_for"] == {"chat": ["default"]} and "best_for" not in said["models"]["big"]
    down(ranked, "pi")
    said = status(ranked)
    # Hebrew's list: tiny is down, and so is big behind it: none ready, so the first.
    assert said["best"]["chat"]["by_language"]["he"] == {"inputs": ["text"], "input_languages": None, "ready": False,
                                                         "choice": 1, "choices": 2}
    assert said["models"]["tiny"]["best_for"] == {"chat": ["he"]}


def test_with_none_ready_the_first_is_the_answer(ranked):
    down(ranked, "rig", "mac")
    said = status(ranked)
    assert said["best"]["chat"]["default"]["ready"] is False and said["best"]["chat"]["default"]["choice"] == 1
    assert said["models"]["big"]["best_for"] == {"chat": ["default"]}


def test_a_workloads_key_reads_its_list_kept_to_its_models_without_a_name(ranked):
    store = WorkloadStore(ranked.database)
    now = time.time()
    store.create(Workload(name="research", model="small", builds={"small": "small:7b"}, latency_s=20, parallel=4,
                          kind="roi", lease_id="lease-research", state="serving", workers_per_host=4,
                          hosts_at_start=1, plan={}, created_at=now, updated_at=now))
    _, key = store.mint_key("research")
    ranked.database.execute("UPDATE hosts SET workload = 'research', updated_at = ? WHERE host_id = 'mac'",
                            (time.time() + 1,))
    ranked.loop.run(ranked.state.registry.refresh())
    said = status(ranked, key)
    assert said["best"] == {"chat": {"default": {"inputs": ["text"], "input_languages": None, "ready": True,
                                                 "choice": 1, "choices": 1}, "by_language": {}}}
    assert said["models"]["small"]["best_for"] == {"chat": ["default"]}
    assert not any(name in json.dumps(said["best"]) for name in ("big", "small", "tiny"))


def test_a_workload_created_without_a_model_of_its_list_is_refused_naming_it(renting):
    from gpm_server.supervisor.workloads import WorkloadRefused, WorkloadRequest
    from gpm_server.workload_store import ModelTarget

    renting.supervisor.config.workloads.best = {"research": {"chat": plain(default=["chat", "embed"])}}
    with pytest.raises(WorkloadRefused, match="names 'embed' as its best model for chat"):
        renting.loop.run(renting.supervisor.workloads.plan(
            WorkloadRequest.of("research", [ModelTarget("chat", 30, 2)], 2, max_spend=5.0)))


# --- video, by what a clip starts from (D362) ---

COMMIT = "0123456789abcdef0123456789abcdef01234567"
V2A_IMAGE = "registry.example/owner/video-to-audio@sha256:" + "f" * 64
GEMINI_PRICE = {"input": 1.5, "output": 9.0, "video_per_second": {720: 0.07}}
VIDEO_CATALOG = {
    # A clip build whose start picture, reference pictures and speech track its engine says (D282).
    "clips": {"variants": [{"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
                            "weights": {"hub": "owner/clip-model", "revision": COMMIT}}]},
    # A clip given sound: its source alone (D354, D355).
    "sounds": {"variants": [{"tag": V2A_IMAGE, "engine": "container", "task": "video-to-audio", "serves": ["video"],
                             "port": 8080, "needs": {"memory_gb": 24, "card": True}}]},
    # A hosted API's, whose entry says it takes pictures — to start from, and to draw from (D388).
    "stills": {"variants": [{"tag": "models/still", "engine": "gemini-api", "serves": ["video"],
                             "inputs": ["image"], "price": GEMINI_PRICE}]},
    # A hosted API's, whose entry says it takes no picture at all.
    "words": {"variants": [{"tag": "models/words", "engine": "gemini-api", "serves": ["video"],
                            "inputs": [], "price": GEMINI_PRICE}]},
}
VIDEO_HOSTS = [
    {"id": "studio", "kind": "local", "engine": "pytorch", "transport": {"type": "http", "base_url": "http://127.0.0.1:9"},
     "models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "TEST_AGENT_KEY"}},
    {"id": "gpu", "kind": "local", "engine": "container", "transport": {"type": "http", "base_url": "http://127.0.0.1:9"},
     "models": ["sounds"], "agent": {"url": "http://127.0.0.1:8098", "bearer_env": "TEST_AGENT_KEY"}},
    {"id": "provider", "kind": "hosted", "engine": "gemini-api", "workers": 2,
     "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1beta", "bearer_env": "TEST_HOSTED_KEY"}},
]


def video_config(best):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": list(VIDEO_CATALOG), "models_per_host": "declared", "best": best},
        "auth": {"app_keys": [APP_KEY]}, "catalog": VIDEO_CATALOG, "hosts": VIDEO_HOSTS,
        "containers": {"enabled": True},
    })


def video_refusal(best):
    with pytest.raises(ValidationError) as caught:
        video_config(best)
    return str(caught.value)


def test_video_may_be_chosen_by_what_the_clip_starts_from():
    pool = video_config({"video": {"text": ["clips", "stills"], "image": {"default": ["stills", "clips"], "he": "clips"},
                                   "reference_images": "clips", "speech_track": "clips", "source_video": "sounds"}})
    assert pool.pool.best["video"] == {"text": {"default": ["clips", "stills"]},
                                       "image": {"default": ["stills", "clips"], "he": ["clips"]},
                                       "reference_images": {"default": ["clips"]},
                                       "speech_track": {"default": ["clips"]},
                                       "source_video": {"default": ["sounds"]}}
    # A plain value still means every input.
    assert video_config({"video": ["clips", "stills"]}).pool.best == {"video": plain(default=["clips", "stills"])}
    assert best_as_written(pool.pool.best)["video"]["source_video"] == "sounds"


@pytest.mark.parametrize(("best", "words"), [
    ({"video": {"source_video": "clips"}}, "pool.best.video.source_video names 'clips' for a clip made from a "
                                           "finished clip to give sound to"),
    ({"video": {"text": "sounds"}}, "pool.best.video.text names 'sounds' for a clip made from a prompt alone"),
    ({"video": {"image": ["clips", "sounds"]}}, "pool.best.video.image names 'sounds'"),
    ({"video": {"speech_track": "sounds"}}, "pool.best.video.speech_track names 'sounds'"),
    # Its entry says it takes no picture: neither to start from nor reference pictures (D388).
    ({"video": {"reference_images": {"he": "words"}}}, "pool.best.video.reference_images.he names 'words'"),
    ({"video": {"image": "words"}}, "pool.best.video.image names 'words'"),
    ({"video": {"text": ["clips", "clips"]}}, "pool.best.video.text names 'clips' twice"),
    ({"video": {"text": "clips", "he": "clips"}}, "names 'he' beside them: put languages under each input"),
    ({"video": {"image": "chat"}}, "names 'chat' for video in the shared workload, which cannot use it"),
])
def test_a_video_entry_by_input_is_refused_where_its_model_does_not_take_the_input(best, words):
    assert words in video_refusal(best)


def test_a_hosted_clip_model_whose_entry_says_image_may_be_chosen_for_reference_pictures():
    """D388: for a clip, the catalog's `image` covers reference pictures as well as a start picture."""
    pool = video_config({"video": {"reference_images": "stills"}})
    assert pool.pool.best["video"] == {"reference_images": {"default": ["stills"]}}


def test_only_video_is_chosen_by_input():
    assert "only video is chosen by input" in refusal(best={"chat": {"image": "vision"}})


@pytest.fixture
def clips(monkeypatch):
    monkeypatch.setenv("TEST_HOSTED_KEY", "test-hosted-key")
    catalog = {"chat": {"variants": [{"tag": "chat:7b"}]},
               "words": {"variants": [{"tag": "models/words", "engine": "gemini-api", "serves": ["video"],
                                       "price": GEMINI_PRICE}]},
               "stills": VIDEO_CATALOG["stills"]}
    with pool_harness(
        [EngineSpec(id="mac", resident={"chat:7b"})], model_set=list(catalog), catalog=catalog,
        pool_settings={"models_per_host": "declared",
                       "best": {"chat": "chat", "video": {"text": "words", "image": ["stills", "words"]}}},
        host_overrides={"mac": {"models": ["chat"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "engine": "gemini-api", "workers": 2, "capabilities": [],
                      "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1beta",
                                    "bearer_env": "TEST_HOSTED_KEY"}}],
    ) as running:
        yield running


def test_the_status_says_video_by_input_without_a_models_name(clips):
    said = status(clips)
    unready = {"inputs": ["text"], "input_languages": None, "ready": False}
    assert said["best"]["video"] == {
        "default": None, "by_language": {},
        "by_input": {"text": {"default": {**unready, "choice": 1, "choices": 1}, "by_language": {}},
                     "image": {"default": {**unready, "inputs": ["image", "text"], "choice": 1, "choices": 2},
                               "by_language": {}}}}
    assert said["models"]["stills"]["best_for"] == {"video": {"image": ["default"]}}
    assert said["models"]["words"]["best_for"] == {"video": {"text": ["default"]}}
    assert said["models"]["chat"]["best_for"] == {"chat": ["default"]}
    assert not any(name in json.dumps(said["best"]) for name in ("words", "stills", "models/"))
