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
from gpm_server.config import PoolConfig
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


def refusal(**given):
    with pytest.raises(ValidationError) as caught:
        config(**given)
    return str(caught.value)


# --- the file ---


def test_a_bare_name_is_every_language_and_a_table_is_by_language():
    pool = config(best={"chat": "chat", "transcribe": {"default": "listener", "he": "listener-he"},
                        "image": {"en": "picture"}})
    assert pool.pool.best == {"chat": {"default": "chat"},
                              "transcribe": {"default": "listener", "he": "listener-he"},
                              "image": {"en": "picture"}}
    assert config().pool.best == {} and config().workloads.best == {}


@pytest.mark.parametrize(("best", "words"), [
    ({"draw": "picture"}, "'draw', which is not an operation"),
    ({"chat": {"HE": "chat"}}, "'HE': a language is an ISO 639-1 code"),
    ({"chat": {"heb": "chat"}}, "'heb': a language is an ISO 639-1 code"),
    ({"chat": {"xx": "chat"}}, "'xx': a language is an ISO 639-1 code"),
    ({"chat": {}}, "pool.best.chat is a model's name"),
    ({"chat": ["chat"]}, "pool.best.chat is a model's name"),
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
    assert config(best={"image": "picture"}).pool.best == {"image": {"default": "picture"}}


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
    assert pool.workloads.best == {"research": {"chat": {"default": "private"}}}
    assert "not a workload's name" in refusal(workloads={"Research": {"chat": "chat"}})
    said = refusal(workloads={"research": {"chat": "nowhere"}})
    assert "workloads.best.research.chat names 'nowhere' for chat in workload 'research'" in said
    said = refusal(workloads={"research": {"image": "chat"}})
    assert "workloads.best.research.image names 'chat' for image in workload 'research'" in said


def test_a_workloads_entry_replaces_the_pools_for_its_operation_and_keeps_the_rest_it_serves():
    pool = config(best={"chat": {"default": "chat", "he": "vision"}, "transcribe": "listener"},
                  workloads={"research": {"chat": "vision"}})
    assert pool.best_for(None, pool.pool.model_set) == {"chat": {"default": "chat", "he": "vision"},
                                                         "transcribe": {"default": "listener"}}
    # Its chat entry, whole; the pool's transcribe entry, where it serves that model.
    assert pool.best_for("research", ["vision", "listener"]) == {"chat": {"default": "vision"},
                                                                 "transcribe": {"default": "listener"}}
    assert pool.best_for("research", ["vision"]) == {"chat": {"default": "vision"}}
    assert pool.best_for("other", ["chat"]) == {"chat": {"default": "chat"}}


def test_a_model_leaving_the_set_takes_its_best_entries_with_it():
    pool = config(best={"chat": {"default": "chat", "he": "vision"}, "transcribe": "listener"})
    text = ("pool:\n  name: t\n  model_set: [chat, vision, listener]\n"
            "  best: {chat: {default: chat, he: vision}, transcribe: listener}\n")
    written = without_run_limits(text, pool, ["chat", "picture"])
    assert 'best: { chat: { default: "chat" } }' in written
    # A workload's goes too, but for a model only workloads serve.
    catalog = {**CATALOG, "private": {"variants": [{"tag": "private:7b"}], "workloads_only": True}}
    pool = config(catalog=catalog, workloads={"research": {"chat": "private", "transcribe": "listener"},
                                              "other": {"transcribe": "listener"}})
    text = ("pool:\n  name: t\nworkloads:\n  best:\n    research: {chat: private, transcribe: listener}\n"
            "    other: {transcribe: listener}\n")
    written = without_run_limits(text, pool, ["chat", "vision"])
    assert yaml.safe_load(written)["workloads"]["best"] == {"research": {"chat": {"default": "private"}}}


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
    assert models["vision"]["kinds"] == ["chat", "embed"] and models["vision"]["inputs"] == ["image"]
    assert models["chat"]["inputs"] == [] and "languages" not in models["chat"]
    assert models["listener"]["kinds"] == ["transcribe"] and models["listener"]["inputs"] == ["audio"]
    assert models["listener-he"]["languages"] == ["he"]
    # The hosted API here answers nothing, so its model is not ready.
    assert models["picture"] == {"kinds": ["image"], "inputs": [], "languages": ["en"], "ready": False,
                                 "best_for": {"image": ["default"]}}
    assert models["chat"]["ready"] is True and models["listener"]["ready"] is True
    assert models["listener"]["best_for"] == {"transcribe": ["default"]}
    assert models["vision"]["best_for"] == {"chat": ["ar"]}
    for entry in models.values():
        assert not {"host", "host_id", "hosts"} & set(entry)


def test_the_best_per_operation_is_said_by_language_without_a_models_name(pool):
    best = status(pool)["best"]
    assert best == {
        "chat": {"default": {"inputs": [], "input_languages": None, "ready": True},
                 "by_language": {"ar": {"inputs": ["image"], "input_languages": None, "ready": True}}},
        "image": {"default": {"inputs": [], "input_languages": ["en"], "ready": False}, "by_language": {}},
        "transcribe": {"default": {"inputs": ["audio"], "input_languages": None, "ready": True},
                       "by_language": {"he": {"inputs": ["audio"], "input_languages": ["he"], "ready": True}}},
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
    assert said["best"]["chat"]["default"]["inputs"] == ["image"]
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
