"""An enhancement build's repository and plan (S29 (c): D359, D360).

A network whose code GPM's server carries is fetched as its config.json and safetensors weights
alone. Its repository may hold its makers' scripts beside them — RE-USE's does — which are never
fetched; every other task's repository holding a `.py` file is refused as before. No network, no
PyTorch: the hub is `test_agent_pytorch`'s fake.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from gpm_agent import pytorch_builds
from gpm_agent.pytorch_builds import Refused, check_repository
from test_agent_pytorch import COMMIT, REPO, TAG, Hub, engine_for, pull

TASK = "enhance-audio"
CONFIG = {"env_setting": {"num_gpus": 8},
          "stft_cfg": {"sampling_rate": 8000, "n_fft": 320, "hop_size": 40, "win_size": 320, "sfi": True},
          "model_cfg": {"hid_feature": 64, "compress_factor": "relu_log1p", "num_tfmamba": 30, "d_state": 16,
                        "d_conv": 4, "expand": 4, "norm_epsilon": 1e-5, "beta": 2.0, "input_channel": 2,
                        "output_channel": 1, "inner_mamba_nlayer": 1, "nonlinear": "None", "mapping": True}}


def reuse_repository(**changes) -> dict[str, bytes]:
    """A repository shaped as RE-USE's is: its config and weights, and its makers' scripts beside them."""
    files = {
        "config.json": json.dumps(CONFIG).encode(), "model.safetensors": b"w" * 40, "LICENSE": b"OpenMDW",
        "README.md": b"# RE-USE", "inference.py": b"import torch", "inference_chunk.py": b"import torch",
        "models/generator_SEMamba_time_d4.py": b"class SEMamba: pass", "models/stfts.py": b"",
        "utils/util.py": b"", "recipes/recipe.yaml": b"x: 1",
    }
    files.update(changes)
    return {path: data for path, data in files.items() if data is not None}


def listing(files):
    return {path: len(data) for path, data in files.items()}, \
        {path: data.decode() for path, data in files.items() if path.endswith(".json")}


def test_a_networks_repository_is_its_config_and_weights_alone_its_scripts_never_fetched():
    found = check_repository(TASK, *listing(reuse_repository()))
    assert found.task == TASK and found.class_name == "SEMamba"
    assert found.files == ("config.json", "model.safetensors") and found.size_bytes == len(json.dumps(CONFIG)) + 40
    assert pytorch_builds.task_of(*listing(reuse_repository())) == (TASK, "SEMamba")


def test_every_other_tasks_repository_holding_code_is_refused_as_before():
    files, texts = listing(reuse_repository())
    for other in ("text-to-image", "text-to-audio", "text-to-speech"):
        with pytest.raises(Refused, match="holds Python code"):
            check_repository(other, files, texts)
    assert pytorch_builds.tolerates_code(TASK) and not pytorch_builds.tolerates_code("text-to-image")


def test_a_repository_with_code_that_is_not_the_networks_is_refused_for_its_code():
    files, texts = listing(reuse_repository(**{"config.json": json.dumps({"architectures": ["Other"]}).encode()}))
    with pytest.raises(Refused, match="holds Python code"):
        check_repository(TASK, files, texts)


def test_weights_as_a_pickle_are_refused_and_a_pickle_beside_them_is_never_fetched():
    files, texts = listing(reuse_repository(**{"model.safetensors": None, "model.bin": b"p" * 40}))
    with pytest.raises(Refused, match="are a pickle"):
        check_repository(TASK, files, texts)
    found = check_repository(TASK, *listing(reuse_repository(**{"model.bin": b"p" * 40})))
    assert found.files == ("config.json", "model.safetensors")


@pytest.mark.parametrize(("variant", "include", "said"), [
    ("fp16", None, "takes no variant"), (None, ["README.md", "*.safetensors", "config.json"], "matches no file"),
    (None, ["config.json"], "leaves out model.safetensors"),
])
def test_a_variant_or_an_include_that_reaches_past_the_two_files_is_refused(variant, include, said):
    with pytest.raises(Refused, match=said):
        check_repository(TASK, *listing(reuse_repository()), variant=variant, include=include)


def test_a_config_holding_settings_the_network_is_not_built_from_is_refused():
    config = {**CONFIG, "quantization": {"bits": 4}}
    with pytest.raises(Refused, match="settings it is not built from"):
        check_repository(TASK, *listing(reuse_repository(**{"config.json": json.dumps(config).encode()})))


def test_a_config_naming_a_generic_loader_is_refused():
    config = {**CONFIG, "auto_map": {"AutoModel": "models.SEMamba"}, "_class_name": "AutoModel"}
    with pytest.raises(Refused):
        check_repository(TASK, *listing(reuse_repository(**{"config.json": json.dumps(config).encode()})))


@pytest.fixture
def resynthesising(monkeypatch):
    """The task's list with its network said to re-synthesise the voice."""
    listed = copy.deepcopy(pytorch_builds.tasks())
    listed[TASK]["networks"]["SEMamba"]["resynthesises"] = True
    monkeypatch.setattr(pytorch_builds, "tasks", lambda: listed)


def test_a_network_that_resynthesises_is_fetched_with_its_watermark_or_refused(resynthesising):
    with pytest.raises(Refused, match="watermark/config.json"):
        check_repository(TASK, *listing(reuse_repository()))
    marked = reuse_repository(**{"watermark/config.json": json.dumps({"architecture": "audioseal_wm"}).encode(),
                                 "watermark/generator.safetensors": b"g" * 10})
    found = check_repository(TASK, *listing(marked))
    assert set(found.files) == {"config.json", "model.safetensors", "watermark/config.json",
                                "watermark/generator.safetensors"}
    assert pytorch_builds.network_marks(TASK, "SEMamba")


def test_reuse_is_admitted_as_a_denoiser_whose_answers_carry_no_mark():
    network = pytorch_builds.tasks()[TASK]["networks"]["SEMamba"]
    assert network["resynthesises"] is False and not pytorch_builds.network_marks(TASK, "SEMamba")


# --- the agent: what it fetches and plans ---

SPEC = {"engine": "pytorch", "task": TASK, "dtype": "float32",
        "weights": [{"hub": REPO, "revision": COMMIT, "include": None, "role": "main"}]}


async def test_an_enhancement_builds_plan_is_its_shape_and_mark_and_no_python_reaches_the_machine(tmp_path):
    engine = engine_for(tmp_path, hub=Hub(reuse_repository()), spec=SPEC)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    task = pytorch_builds.tasks()[TASK]
    assert "inputs" not in build, "no predict shape: the server's /v1/predict has nothing to take"
    assert build["enhancements"] == task["enhancements"]["inputs"]
    assert build["deadline_s"] == task["enhancements"]["deadline_s"] and build["marks"] is False
    assert build["pipeline"] == "SEMamba" and build["classes"] == {"pipelines": ["SEMamba"]}
    fetched = sorted(p.relative_to(build["path"]).as_posix() for p in Path(build["path"]).rglob("*") if p.is_file())
    assert [p for p in fetched if not p.startswith(".")] == ["config.json", "model.safetensors"]


@pytest.mark.parametrize("change", [{"dtype": "float16"}, {"variant": "fp16"}])
def test_an_enhancement_build_is_float32_of_no_variant(change):
    from gpm_agent.pytorch_engine import checked_spec

    with pytest.raises(ValueError, match="float32 and takes no variant"):
        checked_spec(TAG, {**SPEC, **change})


# --- the catalog and the pool's settings ---

CLEANER = {"tag": "cleaner", "engine": "pytorch", "task": TASK, "dtype": "float32",
           "weights": {"hub": "owner/enhance-model", "revision": COMMIT}}


def test_an_enhancement_build_serves_enhance_alone_and_takes_audio_unsaid():
    from test_pytorch_builds import config

    build = config(CLEANER).catalog["drawing"].variants[0]
    assert build.kinds() == frozenset({"enhance"}) and build.accepts() == frozenset({"audio"})
    assert config({**CLEANER, "serves": ["enhance"]}).catalog["drawing"].variants[0].kinds() == {"enhance"}


@pytest.mark.parametrize(("change", "said"), [
    ({"serves": ["predict"]}, "serves `\\[enhance\\]` alone"),
    ({"serves": ["enhance", "sound"]}, "pytorch text-to-audio build's|serves `\\[enhance\\]` alone"),
    ({"task": "text-to-audio", "serves": ["enhance"]}, "pytorch enhance-audio build's"),
    ({"dtype": "float16"}, "float32 and takes no `variant`"),
    ({"variant": "fp16"}, "float32 and takes no `variant`"),
])
def test_enhance_is_an_enhancement_builds_alone_in_float32(change, said):
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match=said):
        config({**CLEANER, **change})


def test_a_hosted_build_may_not_say_it_cleans_a_recording():
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match="pytorch enhance-audio build's"):
        config({"tag": "hosted:x", "serves": ["enhance"]})


def test_the_switch_is_off_by_default_and_says_which_setting_keeps_a_key_from_it():
    from gpm_server.config import EnhancementsConfig
    from test_pytorch_builds import config

    off = config(CLEANER).pool.enhancements
    assert (off.enabled, off.shared, off.workloads, off.max_seconds) == (False, False, [], 120.0)
    assert not off.allows(None) and off.why_off("notes") == "pool.enhancements.enabled is off"
    on = EnhancementsConfig(enabled=True, workloads=["notes"])
    assert on.allows("notes") and not on.allows(None) and not on.allows("other")
    assert "pool.enhancements.shared" in on.why_off(None) and "pool.enhancements.workloads" in on.why_off("other")


@pytest.mark.parametrize(("settings", "said"), [
    ({"max_seconds": 0.2}, "greater than or equal"), ({"max_seconds": 601}, "less than or equal"),
    ({"enabled": "maybe"}, "valid boolean"), ({"attest": True}, "Extra inputs"),
])
def test_the_pools_enhancement_settings_are_bounded(settings, said):
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match=said):
        config(CLEANER, pool={"name": "t", "model_set": ["chatter"], "models_per_host": "declared",
                              "enhancements": settings})
