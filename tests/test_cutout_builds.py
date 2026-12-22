"""A cutout build's repository and plan (D3XX).

A network whose code gpm-agent carries as its own copy is fetched as its safetensors weights
alone. Its repository's config.json — `auto_map` and all — is read by the check as data, to tell
the network by its `architectures`, and never fetched; its makers' scripts beside it are never
fetched. Every other task's repository holding a `.py` file or naming code in `auto_map` is
refused as before. No network, no PyTorch: the hub is `test_agent_pytorch`'s fake.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gpm_agent import pytorch_builds
from gpm_agent.pytorch_builds import Refused, check_repository, check_tree
from test_agent_pytorch import COMMIT, REPO, TAG, Hub, engine_for, pull

TASK = "image-matting"
CONFIG = {"_name_or_path": "owner/cutter", "architectures": ["BiRefNet"],
          "auto_map": {"AutoConfig": "BiRefNet_config.BiRefNetConfig", "AutoModelForImageSegmentation":
                       "birefnet.BiRefNet"},
          "custom_pipelines": {"image-segmentation": {"impl": "handler.Pipeline"}},
          "torch_dtype": "float32", "transformers_version": "4.39.1"}


def cutter_repository(**changes) -> dict[str, bytes]:
    """A repository shaped as BiRefNet's is: its config naming code, its weights, and its makers'
    scripts beside them."""
    files = {
        "config.json": json.dumps(CONFIG).encode(), "model.safetensors": b"w" * 40, "README.md": b"# cutter",
        "birefnet.py": b"import torch", "BiRefNet_config.py": b"class BiRefNetConfig: pass",
        "handler.py": b"import os", "requirements.txt": b"timm\nkornia\n", ".gitattributes": b"*.bin lfs",
    }
    files.update(changes)
    return {path: data for path, data in files.items() if data is not None}


def listing(files):
    return {path: len(data) for path, data in files.items()}, \
        {path: data.decode() for path, data in files.items() if path.endswith(".json")}


def test_a_cutters_repository_is_its_weights_alone_its_config_and_scripts_never_fetched():
    found = check_repository(TASK, *listing(cutter_repository()))
    assert found.task == TASK and found.class_name == "BiRefNet"
    assert found.files == ("model.safetensors",) and found.size_bytes == 40
    assert pytorch_builds.task_of(*listing(cutter_repository())) == (TASK, "BiRefNet")
    assert pytorch_builds.tolerates_code(TASK)


@pytest.mark.parametrize("other", ["text-to-image", "text-to-audio", "text-to-speech", "enhance-audio"])
def test_every_other_tasks_repository_holding_code_is_refused_as_before(other):
    with pytest.raises(Refused):
        check_repository(other, *listing(cutter_repository()))


def test_without_its_scripts_another_task_still_refuses_the_repository_for_its_task():
    files = cutter_repository(**{"birefnet.py": None, "BiRefNet_config.py": None, "handler.py": None})
    with pytest.raises(Refused, match="of the task image-matting"):
        check_repository("text-to-image", *listing(files))


def test_an_architecture_that_is_not_the_networks_is_refused_for_its_code():
    config = {**CONFIG, "architectures": ["SomethingElse"]}
    with pytest.raises(Refused, match="holds Python code"):
        check_repository(TASK, *listing(cutter_repository(**{"config.json": json.dumps(config).encode()})))


def test_an_enhancement_networks_config_naming_code_is_still_refused():
    from test_enhance_builds import CONFIG as ENHANCE_CONFIG
    from test_enhance_builds import listing as enhance_listing
    from test_enhance_builds import reuse_repository

    config = {**ENHANCE_CONFIG, "auto_map": {"AutoModel": "models.SEMamba"}}
    with pytest.raises(Refused):
        check_repository("enhance-audio", *enhance_listing(reuse_repository(
            **{"config.json": json.dumps(config).encode()})))


@pytest.mark.parametrize(("changes", "said"), [
    ({"model.safetensors": None}, "model.safetensors"),
    ({"model.safetensors": None, "pytorch_model.bin": b"p" * 40}, "model.safetensors|pickle"),
])
def test_weights_missing_or_as_a_pickle_are_refused(changes, said):
    with pytest.raises(Refused, match=said):
        check_repository(TASK, *listing(cutter_repository(**changes)))


@pytest.mark.parametrize(("variant", "include", "said"), [
    ("fp16", None, "takes no variant"), (None, ["config.json"], "config.json matches no file"),
    (None, ["*.py", "model.safetensors"], "matches no file"),
])
def test_a_variant_or_an_include_that_reaches_past_the_weights_is_refused(variant, include, said):
    with pytest.raises(Refused, match=said):
        check_repository(TASK, *listing(cutter_repository()), variant=variant, include=include)


# --- the tree on the machine: the weights, and nothing else ---

def tree(tmp_path: Path, files: dict[str, bytes]) -> Path:
    for path, data in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(data)
    return tmp_path


def test_the_fetched_tree_is_checked_as_the_cutters_weights(tmp_path):
    found = check_tree(TASK, tree(tmp_path, {"model.safetensors": b"w" * 40}))
    assert found.class_name == "BiRefNet" and found.files == ("model.safetensors",)


@pytest.mark.parametrize("extra", [{"birefnet.py": b"import os"}, {"notes.txt": b"x"}])
def test_a_tree_holding_anything_beside_the_weights_is_refused(tmp_path, extra):
    with pytest.raises(Refused):
        check_tree(TASK, tree(tmp_path, {"model.safetensors": b"w" * 40, **extra}))


def test_a_tree_of_the_weights_alone_is_no_other_tasks(tmp_path):
    with pytest.raises(Refused):
        check_tree("text-to-image", tree(tmp_path, {"model.safetensors": b"w" * 40}))


def test_a_tree_with_the_config_beside_the_weights_is_checked_as_a_repository_and_refused(tmp_path):
    with pytest.raises(Refused):
        check_tree(TASK, tree(tmp_path, {"model.safetensors": b"w" * 40, "config.json": json.dumps(CONFIG).encode()}))


# --- the agent: what it fetches and plans ---

SPEC = {"engine": "pytorch", "task": TASK, "dtype": "float32",
        "weights": [{"hub": REPO, "revision": COMMIT, "include": None, "role": "main"}]}


async def test_a_cutout_builds_plan_is_its_shape_and_only_the_weights_reach_the_machine(tmp_path):
    hub = Hub(cutter_repository())
    engine = engine_for(tmp_path, hub=hub, spec=SPEC)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    task = pytorch_builds.tasks()[TASK]
    assert "inputs" not in build, "no predict shape: the server's /v1/predict has nothing to take"
    assert build["cutouts"] == task["cutouts"]["inputs"] and build["deadline_s"] == task["cutouts"]["deadline_s"]
    assert build["pipeline"] == "BiRefNet"
    fetched = sorted(p.relative_to(build["path"]).as_posix() for p in Path(build["path"]).rglob("*") if p.is_file())
    assert [p for p in fetched if not p.startswith(".")] == ["model.safetensors"]
    assert not any(path.endswith(".py") for path in hub.fetched())


@pytest.mark.parametrize("change", [{"dtype": "float16"}, {"variant": "fp16"}])
def test_a_cutout_build_is_float32_of_no_variant(change):
    from gpm_agent.pytorch_engine import checked_spec

    with pytest.raises(ValueError, match="float32 and takes no variant"):
        checked_spec(TAG, {**SPEC, **change})


# --- the catalog and the pool's settings ---

CUTTER = {"tag": "cutter", "engine": "pytorch", "task": TASK, "dtype": "float32",
          "weights": {"hub": "owner/cutter", "revision": COMMIT}}


def test_a_cutout_build_serves_cutout_alone():
    from test_pytorch_builds import config

    build = config(CUTTER).catalog["drawing"].variants[0]
    assert build.kinds() == frozenset({"cutout"})
    assert config({**CUTTER, "serves": ["cutout"]}).catalog["drawing"].variants[0].kinds() == {"cutout"}


@pytest.mark.parametrize(("change", "said"), [
    ({"serves": ["predict"]}, "serves `\\[cutout\\]` alone"),
    ({"serves": ["cutout", "image"]}, "serves `\\[cutout\\]` alone|image"),
    ({"task": "text-to-image", "serves": ["cutout"]}, "pytorch image-matting build's"),
    ({"dtype": "float16"}, "float32 and takes no `variant`"),
    ({"variant": "fp16"}, "float32 and takes no `variant`"),
])
def test_cutout_is_a_cutout_builds_alone_in_float32(change, said):
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match=said):
        config({**CUTTER, **change})


def test_a_hosted_build_may_not_say_it_cuts_a_picture_out():
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match="pytorch image-matting build's"):
        config({"tag": "hosted:x", "serves": ["cutout"]})


def test_the_switch_is_off_by_default_and_says_which_setting_keeps_a_key_from_it():
    from gpm_server.config import CutoutsConfig
    from test_pytorch_builds import config

    off = config(CUTTER).pool.cutouts
    assert (off.enabled, off.shared, off.workloads, off.max_pixels) == (False, False, [], 16_000_000)
    assert not off.allows(None) and off.why_off("notes") == "pool.cutouts.enabled is off"
    on = CutoutsConfig(enabled=True, workloads=["notes"])
    assert on.allows("notes") and not on.allows(None) and not on.allows("other")
    assert "pool.cutouts.shared" in on.why_off(None) and "pool.cutouts.workloads" in on.why_off("other")


@pytest.mark.parametrize(("settings", "said"), [
    ({"max_pixels": 0}, "greater than or equal"), ({"max_pixels": 16_000_001}, "less than or equal"),
    ({"enabled": "maybe"}, "valid boolean"), ({"keep": True}, "Extra inputs"),
])
def test_the_pools_cutout_settings_are_bounded(settings, said):
    from test_pytorch_builds import config

    with pytest.raises(ValueError, match=said):
        config(CUTTER, pool={"name": "t", "model_set": ["chatter"], "models_per_host": "declared",
                             "cutouts": settings})
