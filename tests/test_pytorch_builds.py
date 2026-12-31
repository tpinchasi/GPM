"""The engine `pytorch` (D216), the pool's side: a build in the catalog, the checks a repository is
held to when one is added, the task list both packages carry, and the text-to-image predict shape.

No hub and no GPU: the repositories are fixtures shaped like real pipelines' listings and JSON files.
"""

import importlib.util
import json
import pathlib

import pytest
from gpm_server import pytorch_builds
from gpm_server.config import PoolConfig
from gpm_server.pytorch_builds import Refused, check_repository, task_of

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMIT = "0123456789abcdef0123456789abcdef01234567"
BUILD = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
         "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}


def config(*builds, hosts=(), **extra):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": list(builds), "workloads_only": True}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}, *hosts],
        **extra,
    })


# --- the catalog ---


def test_a_pytorch_build_is_a_task_a_precision_and_pinned_weights_and_serves_predict_and_pictures():
    loaded = config({**BUILD, "variant": "fp16",
                     "weights": {**BUILD["weights"], "include": ["unet/*", "model_index.json"]}})
    build = loaded.catalog["drawing"].variants[0]
    # A text-to-image build is asked on OpenAI's picture path too, translated to its predict (S21).
    assert build.kinds() == frozenset({"predict", "image"})
    said = loaded.trained_build_specs(["drawer"])["drawer"]
    assert said == {"engine": "pytorch", "task": "text-to-image", "dtype": "float16", "variant": "fp16",
                    "weights": [{"hub": "owner/drawing-model", "revision": COMMIT, "role": "main",
                                 "include": ["unet/*", "model_index.json"]}]}


def test_weights_may_be_a_list_of_repositories_each_with_its_role():
    loaded = config({**BUILD, "weights": [{"hub": "owner/drawing-model", "revision": COMMIT, "role": "main"}]})
    assert loaded.catalog["drawing"].variants[0].weights_said()[0]["role"] == "main"


@pytest.mark.parametrize(("change", "said"), [
    ({"weights": {"hub": "owner/drawing-model"}}, "names a `revision`"),
    ({"weights": {"hub": "owner/drawing-model", "revision": "main"}}, "all 40 hex digits"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT[:12]}}, "all 40 hex digits"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT.upper()}}, "all 40 hex digits"),
    ({"weights": None}, "names its `weights`"),
    ({"weights": []}, "names its `weights`"),
    ({"task": "text-to-music"}, "names its `task`"),
    ({"task": None}, "names its `task`"),
    ({"dtype": "int8"}, "dtype"),
    ({"dtype": None}, "`dtype`"),
    ({"variant": "bf16"}, "variant"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT, "role": "vocoder"}}, "not one text-to-image takes"),
    ({"weights": [{"hub": "owner/a", "revision": COMMIT}, {"hub": "owner/b", "revision": COMMIT}]}, "each role is one"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT, "include": ["unet/*.bin"]}}, "never fetches"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT, "include": ["*.py"]}}, "never fetches"),
    ({"weights": {"hub": "owner/drawing-model", "revision": COMMIT, "include": ["*.ckpt*"]}}, "never fetches"),
    ({"port": 8080}, "not a pytorch build's"),
    ({"spec": {"inputs": {"a": {"as": "tensor", "input": "a"}}, "outputs": {"b": {"as": "tensor", "output": "b"}}}},
     "not a pytorch build's"),
    ({"serves": ["chat"]}, "serves `predict` alone"),
])
def test_an_invalid_pytorch_build_is_refused_in_words(change, said):
    build = {k: v for k, v in {**BUILD, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=said):
        config(build)


def test_the_tag_is_a_plain_name():
    from gpm_server.engines import get_engine

    rule = get_engine("pytorch").build_tag
    assert rule.match("drawer") and rule.match("owner/drawer-xl.1")
    for bad in ("../escape", "a/b/c", "", "x" * 129, "a..b", "has space"):
        assert not rule.match(bad), bad


def test_task_dtype_and_variant_are_a_pytorch_builds_alone():
    with pytest.raises(ValueError, match="trained model's build"):
        config({"tag": "chatter:8b", "task": "text-to-image"})
    with pytest.raises(ValueError, match="are a pytorch build's"):
        config({"tag": "registry.example/me/drawer@sha256:" + "a" * 64, "engine": "container", "port": 8080,
                "dtype": "float16"}, containers={"enabled": True})


def test_a_container_builds_weights_are_unchanged():
    image = "registry.example/me/drawer@sha256:" + "a" * 64
    weights = {"hub": "owner/drawing-model", "include": ["model_index.json", "transformer/*"]}
    loaded = config({"tag": image, "engine": "container", "port": 8080, "weights": weights},
                    containers={"enabled": True})
    assert loaded.trained_build_specs([image])[image]["weights"] == weights
    assert type(loaded.catalog["drawing"].variants[0].weights).__name__ == "BuildWeights"
    for pinned in ({**weights, "revision": COMMIT}, [weights], {**weights, "role": "main"}):
        with pytest.raises(ValueError, match="are a pytorch build's"):
            config({"tag": image, "engine": "container", "port": 8080, "weights": pinned},
                   containers={"enabled": True})


# --- the memory a build needs loaded in turns, as the operator states it (D290) ---

CLIP_BUILD = {**BUILD, "tag": "clipper", "task": "text-to-video", "dtype": "bfloat16"}


def test_a_figure_stated_in_turns_is_a_number_of_gb_sent_to_the_agent_in_bytes():
    loaded = config({**CLIP_BUILD, "memory_in_turns_gb": 37.5})
    assert loaded.catalog["drawing"].variants[0].memory_in_turns_gb == 37.5
    said = loaded.trained_build_specs(["clipper"])["clipper"]
    assert said["memory_in_turns_bytes"] == 37_500_000_000 and isinstance(said["memory_in_turns_bytes"], int)
    assert "memory_in_turns_bytes" not in config(CLIP_BUILD).trained_build_specs(["clipper"])["clipper"], \
        "unset, nothing is sent: an agent is told what it always was"
    picture = config({**BUILD, "memory_in_turns_gb": 28}).trained_build_specs(["drawer"])["drawer"]
    assert picture["memory_in_turns_bytes"] == 28 * 10**9, "a text-to-image build may be loaded in turns too (D235)"


@pytest.mark.parametrize(("change", "said"), [
    ({"memory_in_turns_gb": 0}, "greater than or equal to 0.001"),
    ({"memory_in_turns_gb": -37.5}, "greater than or equal to 0.001"),
    ({"memory_in_turns_gb": 2_000_000}, "less than or equal to 1000000"),
    ({"memory_in_turns_gb": float("inf")}, "less than or equal to 1000000"),
    ({"memory_in_turns_gb": float("nan")}, "less than or equal to 1000000"),
    ({"memory_in_turns_gb": "37.5"}, "a number of GB, written as a number"),
    ({"memory_in_turns_gb": True}, "a number of GB, written as a number"),
    ({"memory_in_turns_gb": [37.5]}, "a number of GB, written as a number"),
    ({"task": "text-to-speech", "dtype": "float32", "memory_in_turns_gb": 12}, "a text-to-speech build never is"),
])
def test_a_figure_stated_in_turns_outside_its_shape_is_refused_in_words(change, said):
    with pytest.raises(ValueError, match=said):
        config({**CLIP_BUILD, **change})


def test_a_figure_stated_in_turns_is_a_pytorch_builds_alone():
    with pytest.raises(ValueError, match="trained model's build"):
        config({"tag": "chatter:8b", "memory_in_turns_gb": 12})
    with pytest.raises(ValueError, match="are a pytorch build's"):
        config({"tag": "registry.example/me/drawer@sha256:" + "a" * 64, "engine": "container", "port": 8080,
                "memory_in_turns_gb": 12}, containers={"enabled": True})


def test_two_names_for_one_pytorch_build_state_one_figure_in_turns():
    with pytest.raises(ValueError, match="declare it differently"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chatter"]}, "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"a": {"variants": [{**CLIP_BUILD, "memory_in_turns_gb": 37.5}], "workloads_only": True},
                        "b": {"variants": [{**CLIP_BUILD, "memory_in_turns_gb": 38}], "workloads_only": True},
                        "chatter": {"variants": [{"tag": "chatter:7b"}]}},
            "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        })


# --- the frame rate a clip's model makes (D296) ---


def clips_config(*variants, videos=None):
    """A pool whose model `clips` has the text-to-video builds given."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"], **({"videos": videos} if videos else {})},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"clips": {"variants": list(variants), "workloads_only": True},
                    "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
    })


def test_a_clips_model_states_its_own_frame_rate_and_one_that_states_none_takes_the_pools():
    loaded = clips_config({**CLIP_BUILD, "fps": 24}, videos={"fps": 16})
    assert loaded.video_fps("clips") == 24, "its own, past the pool's"
    assert clips_config(CLIP_BUILD, videos={"fps": 16}).video_fps("clips") == 16, "none stated: the pool's"
    assert loaded.video_fps("chatter") == 16 and loaded.video_fps("never-catalogued") == 16
    assert "fps" not in loaded.trained_build_specs(["clipper"])["clipper"], \
        "the agent is told nothing new: each job carries its frame rate in its inputs"


def test_a_clip_asked_of_a_build_by_its_tag_is_at_the_frame_rate_that_build_states():
    """A request may name a build's tag, as dispatch takes it (D143): it is served by that build,
    so it is asked at that build's rate — never the pool's, which would play it in slow motion."""
    loaded = clips_config({**CLIP_BUILD, "fps": 24}, videos={"fps": 16})
    assert (loaded.video_fps("clips"), loaded.video_fps("clipper")) == (24, 24)
    assert clips_config(CLIP_BUILD, videos={"fps": 16}).video_fps("clipper") == 16, "the build states none"
    # A catalogued name is resolved before a tag, as dispatch resolves it.
    shadowed = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"], "videos": {"fps": 16}}, "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"clips": {"variants": [{**CLIP_BUILD, "fps": 24}], "workloads_only": True},
                    "clipper": {"variants": [{**CLIP_BUILD, "tag": "clipper-8bit", "fps": 12}], "workloads_only": True},
                    "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
    })
    assert (shadowed.video_fps("clipper"), shadowed.video_fps("clipper-8bit")) == (12, 12)


@pytest.mark.parametrize(("change", "said"), [
    ({"fps": 0}, "greater than or equal to 1"),
    ({"fps": 121}, "less than or equal to 120"),
    ({"fps": 24.5}, "a whole number of frames a second, written as a number"),
    ({"fps": "24"}, "a whole number of frames a second, written as a number"),
    ({"fps": True}, "a whole number of frames a second, written as a number"),
    ({"task": "text-to-image", "dtype": "float16", "fps": 24}, "a text-to-image build makes no clip"),
])
def test_a_frame_rate_outside_its_shape_is_refused_in_words(change, said):
    with pytest.raises(ValueError, match=said):
        config({**CLIP_BUILD, **change})


def test_a_frame_rate_is_a_pytorch_clip_builds_alone():
    with pytest.raises(ValueError, match="trained model's build"):
        config({"tag": "chatter:8b", "fps": 24})
    with pytest.raises(ValueError, match="are a pytorch build's"):
        config({"tag": "registry.example/me/drawer@sha256:" + "a" * 64, "engine": "container", "port": 8080,
                "fps": 24}, containers={"enabled": True})


def test_every_clip_build_of_a_model_states_one_frame_rate_or_none_does():
    other = {**CLIP_BUILD, "tag": "clipper-8bit"}
    assert clips_config({**CLIP_BUILD, "fps": 24}, {**other, "fps": 24}).video_fps("clips") == 24
    with pytest.raises(ValueError, match=r"state different `fps` \(16, 24\)"):
        clips_config({**CLIP_BUILD, "fps": 24}, {**other, "fps": 16})
    with pytest.raises(ValueError, match=r"state different `fps` \(unset, 24\)"):
        clips_config({**CLIP_BUILD, "fps": 24}, other)


def test_a_models_frame_rate_holds_the_pools_default_length_within_its_most_frames():
    with pytest.raises(ValueError, match=r"videos.default_seconds \(4\) at it is 480 frames, past videos.max_frames"):
        clips_config({**CLIP_BUILD, "fps": 120})
    assert clips_config({**CLIP_BUILD, "fps": 120}, videos={"default_seconds": 2}).video_fps("clips") == 120


def test_two_names_for_one_clip_build_state_one_frame_rate():
    with pytest.raises(ValueError, match="declare it differently"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chatter"]}, "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"a": {"variants": [{**CLIP_BUILD, "fps": 24}], "workloads_only": True},
                        "b": {"variants": [{**CLIP_BUILD, "fps": 16}], "workloads_only": True},
                        "chatter": {"variants": [{"tag": "chatter:7b"}]}},
            "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        })


def test_two_names_for_one_pytorch_build_declare_it_alike():
    with pytest.raises(ValueError, match="declare it differently"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chatter"]}, "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"a": {"variants": [BUILD], "workloads_only": True},
                        "b": {"variants": [{**BUILD, "dtype": "bfloat16"}], "workloads_only": True},
                        "chatter": {"variants": [{"tag": "chatter:7b"}]}},
            "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        })


PYTORCH_HOST = {"id": "box", "kind": "local", "engine": "pytorch", "models": ["drawing"],
                "transport": {"type": "http", "base_url": "http://127.0.0.1:8192"},
                "agent": {"url": "http://127.0.0.1:8096", "bearer_env": "AGENT_KEY"}}


def serving(*hosts):
    """A pool whose set holds the drawing model, served by `hosts`."""
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter", "drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [BUILD]}, "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}, *hosts],
    })


def test_a_configured_host_with_an_agent_runs_pytorch_pinned_or_on_demand():
    """Stage 2 (D216): the agent's own server runs on a machine its owner set up — the refusal is
    lifted there, for either residency, since the server loads a build on its first request."""
    assert serving(PYTORCH_HOST).hosts[1].id == "box"
    assert serving({**PYTORCH_HOST, "residency": "on_demand"}).hosts[1].residency == "on_demand"


def test_a_pytorch_host_still_needs_its_agent_and_loopback_or_a_tunnel():
    without = {k: v for k, v in PYTORCH_HOST.items() if k != "agent"}
    with pytest.raises(ValueError, match="give the host an `agent`"):
        serving(without)
    with pytest.raises(ValueError, match="no authentication"):
        serving({**PYTORCH_HOST, "transport": {"type": "https", "base_url": "https://box.example:8192"}})


def test_a_rented_machine_may_run_pytorch():
    """D301: the refusal of S20's earlier stages is lifted — a rented machine starts from a plain
    Python image, and its agent installs PyTorch's locked set there (D300)."""
    loaded = config(BUILD)
    assert loaded._why_not_rented("pytorch") is None
    assert loaded.rented_image("pytorch") == "python:3.12.16-slim-bookworm"


RENTED = {"provider": "fake", "image": "registry.example/base:1",
          "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60}}
CHAT_BUILDS = {"variants": [{"tag": "chatter:7b"}, {"tag": "owner/chatter", "engine": "vllm"}]}


def renting(rented, drawing=None):
    """A pool renting as `rented` says; `drawing` a catalog entry of its own, if any."""
    catalog = {"chatter": CHAT_BUILDS, **({"drawing": drawing} if drawing else {})}
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]}, "catalog": catalog,
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        "rented": {**RENTED, **rented},
    })


DRAWING = {"variants": [BUILD], "workloads_only": True}


def test_the_shared_lease_may_rent_machines_on_pytorch_from_its_plain_image():
    loaded = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter", "drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"chatter": CHAT_BUILDS, "drawing": {"variants": [BUILD]}},
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        "rented": {**RENTED, "engine": "pytorch", "models": ["drawing"], "image": "latest"},
    })
    assert loaded.rented_engine() == "pytorch"
    assert loaded.rented_image() == "python:3.12.16-slim-bookworm"


def test_a_machine_may_be_rented_on_pytorch_by_an_engines_setup_or_a_profile():
    """D301: by an engine's setup, or a profile the shared lease rents — each from the engine's own
    plain image unless its setup names one."""
    assert renting({"engine": "ollama", "engine_setup": {"pytorch": {"image": "registry.example/base:1"}}}) \
        .rented_image("pytorch") == "registry.example/base:1"
    loaded = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter", "drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"chatter": CHAT_BUILDS, "drawing": {"variants": [BUILD]}},
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        "rented": {**RENTED, "engine": "ollama", "rent_profiles": ["chat", "draw"],
                   "model_profiles": {"draw": {"drawing": "drawer"}, "chat": {"chatter": "chatter:7b"}}},
    })
    assert loaded.profile_engine("draw") == "pytorch"
    assert loaded.rented_image(profile="draw") == "python:3.12.16-slim-bookworm"


def test_another_engine_may_still_start_from_a_pytorch_base_image():
    """The engine is known by "python", not "pytorch": a PyTorch base image is no clash for vLLM."""
    loaded = renting({"engine": "vllm", "image": "registry.example/pytorch:2.5-cuda",
                      "engine_start": "pip install vllm && vllm serve $MODEL"})
    assert loaded.rented_engines() == ["vllm"]


def test_a_rented_pytorch_machine_is_not_started_from_another_engines_image():
    with pytest.raises(ValueError, match="built for 'vllm'"):
        renting({"engine": "ollama", "engine_setup": {"pytorch": {"image": "vllm/vllm-openai:v0.21.0"}}})


def test_an_onnx_build_takes_no_task_dtype_or_variant():
    onnx = {"tag": "owner/pets/model.onnx", "engine": "onnx",
            "spec": {"inputs": {"a": {"as": "tensor", "input": "a"}}, "outputs": {"b": {"as": "tensor", "output": "b"}}}}
    for key, value in (("task", "text-to-image"), ("dtype", "float16"), ("variant", "fp16")):
        with pytest.raises(ValueError, match="are a pytorch build's"):
            config({**onnx, key: value})


def test_a_pytorch_build_beside_a_container_build_leaves_the_container_serving():
    image = "registry.example/me/drawer@sha256:" + "a" * 64
    loaded = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]}, "containers": {"enabled": True},
        "catalog": {"drawing": {"variants": [{"tag": image, "engine": "container", "port": 8080}, BUILD]}},
        "hosts": [{"id": "box", "kind": "local", "engine": "container", "models": ["drawing"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:8191"},
                   "agent": {"url": "http://127.0.0.1:8096", "bearer_env": "AGENT_KEY"}}],
    })
    assert [v.tag for v in loaded.builds_reachable("drawing")] == [image]


# --- the checks when a build is added ---


def model_index(pipeline, components):
    return json.dumps({"_class_name": pipeline, "_diffusers_version": "0.30.0", **components})


def unet_pipeline():
    """Shaped like a widely used two-encoder UNet pipeline's repository: components with both
    precisions, other frameworks' files beside them (.bin, .onnx, .msgpack), a single-file
    checkpoint at the root, and a folder no component names."""
    files = {
        "model_index.json": 609, "README.md": 8668, "01.png": 4608613,
        "single-file-checkpoint.safetensors": 6938078334, "scheduler/scheduler_config.json": 479,
        "tokenizer/merges.txt": 524619, "tokenizer/vocab.json": 1059962,
        "tokenizer/tokenizer_config.json": 737, "tokenizer/special_tokens_map.json": 472,
        "tokenizer_2/merges.txt": 524619, "tokenizer_2/vocab.json": 1059962,
        "tokenizer_2/tokenizer_config.json": 725, "tokenizer_2/special_tokens_map.json": 460,
        "vae_1_0/config.json": 607, "vae_1_0/diffusion_pytorch_model.safetensors": 334643268,
    }
    for folder, stem, full, half in (("text_encoder", "model", 492265168, 246144152),
                                     ("text_encoder_2", "model", 2778702264, 1389382176),
                                     ("unet", "diffusion_pytorch_model", 10270077736, 5135149760),
                                     ("vae", "diffusion_pytorch_model", 334643268, 167335342)):
        files.update({f"{folder}/config.json": 600, f"{folder}/{stem}.safetensors": full,
                      f"{folder}/{stem}.fp16.safetensors": half, f"{folder}/openvino_model.bin": full,
                      f"{folder}/model.onnx": 1000, f"{folder}/diffusion_flax_model.msgpack": full})
    texts = {
        "model_index.json": model_index("StableDiffusionXLPipeline", {
            "force_zeros_for_empty_prompt": True, "add_watermarker": None,
            "scheduler": ["diffusers", "EulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
            "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "CLIPTokenizer"],
            "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
            "image_encoder": [None, None]}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "EulerDiscreteScheduler", "trained_betas": None}),
        "text_encoder/config.json": json.dumps({"architectures": ["CLIPTextModel"], "model_type": "clip_text_model"}),
        "text_encoder_2/config.json": json.dumps({"architectures": ["CLIPTextModelWithProjection"]}),
        "unet/config.json": json.dumps({"_class_name": "UNet2DConditionModel", "sample_size": 128}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKL"}),
        "vae_1_0/config.json": json.dumps({"_class_name": "AnythingAtAll"}),
    }
    for folder in ("tokenizer", "tokenizer_2"):
        texts[f"{folder}/tokenizer_config.json"] = json.dumps({
            "bos_token": {"__type": "AddedToken", "content": "<|startoftext|>"}, "tokenizer_class": "CLIPTokenizer"})
        texts[f"{folder}/special_tokens_map.json"] = json.dumps({"pad_token": "<|endoftext|>"})
        texts[f"{folder}/vocab.json"] = json.dumps({"a": 0, "b": 1})
    return files, texts


def transformer_pipeline():
    """Shaped like a transformer pipeline's repository: a transformer in shards with its index, a T5
    encoder in shards, a sentencepiece tokenizer, single-file checkpoints at the root, no fp16 variant."""
    files = {
        "model_index.json": 536, "checkpoint.safetensors": 23782506688, "ae.safetensors": 335304388,
        "scheduler/scheduler_config.json": 274, "text_encoder/config.json": 613,
        "text_encoder/model.safetensors": 246144352, "text_encoder_2/config.json": 782,
        "text_encoder_2/model-00001-of-00002.safetensors": 4994582224,
        "text_encoder_2/model-00002-of-00002.safetensors": 4530066360,
        "text_encoder_2/model.safetensors.index.json": 19885,
        "tokenizer/merges.txt": 524619, "tokenizer/vocab.json": 1059962, "tokenizer/tokenizer_config.json": 705,
        "tokenizer_2/spiece.model": 791656, "tokenizer_2/tokenizer.json": 2424235,
        "tokenizer_2/tokenizer_config.json": 20817, "transformer/config.json": 321,
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 9962580296,
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": 9949328904,
        "transformer/diffusion_pytorch_model.safetensors.index.json": 120822,
        "vae/config.json": 774, "vae/diffusion_pytorch_model.safetensors": 167666902,
    }
    texts = {
        "model_index.json": model_index("FluxPipeline", {
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "FluxTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"}),
        "text_encoder/config.json": json.dumps({"architectures": ["CLIPTextModel"]}),
        "text_encoder_2/config.json": json.dumps({"architectures": ["T5EncoderModel"]}),
        "text_encoder_2/model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        "tokenizer/vocab.json": json.dumps({"a": 0}),
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "CLIPTokenizer"}),
        "tokenizer_2/tokenizer.json": json.dumps({"model": {"type": "Unigram"}}),
        "tokenizer_2/tokenizer_config.json": json.dumps({"tokenizer_class": "T5Tokenizer",
                                                         "added_tokens_decoder": {"0": {"content": "<pad>"}}}),
        "transformer/config.json": json.dumps({"_class_name": "FluxTransformer2DModel", "guidance_embeds": False}),
        "transformer/diffusion_pytorch_model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKL"}),
    }
    return files, texts


def test_a_unet_pipeline_is_text_to_image_and_its_full_precision_files_are_chosen():
    files, texts = unet_pipeline()
    found = check_repository("text-to-image", files, texts)
    assert found.task == "text-to-image" and found.class_name == "StableDiffusionXLPipeline"
    assert "unet/diffusion_pytorch_model.safetensors" in found.files
    assert not [f for f in found.files if f.endswith((".bin", ".onnx", ".msgpack", ".png", ".md"))
                or ".fp16." in f or f.startswith("vae_1_0/") or "/" not in f and f != "model_index.json"]
    assert {"tokenizer/merges.txt", "tokenizer_2/vocab.json", "scheduler/scheduler_config.json"} <= set(found.files)
    assert found.size_bytes == sum(files[f] for f in found.files)



def test_a_pipeline_that_may_be_loaded_in_turns_counts_its_text_encoders_apart():
    """D235: the agent sizes Flux's two halves from these figures; a pipeline not on the task's
    in-turns list counts none."""
    files, texts = transformer_pipeline()
    found = check_repository("text-to-image", files, texts)
    assert found.encoders == ("text_encoder", "text_encoder_2")
    assert found.encoder_bytes == sum(files[f] for f in found.files if f.startswith(("text_encoder/", "text_encoder_2/")))
    assert 0 < found.encoder_bytes < found.size_bytes
    files, texts = unet_pipeline()
    found = check_repository("text-to-image", files, texts)
    assert (found.encoders, found.encoder_bytes) == ((), 0), "SDXL is not on the in-turns list"

def test_the_fp16_variant_takes_only_the_fp16_safetensors():
    files, texts = unet_pipeline()
    found = check_repository("text-to-image", files, texts, variant="fp16")
    weights = [f for f in found.files if f.endswith(".safetensors")]
    assert weights == sorted(f"{d}/{s}.fp16.safetensors" for d, s in (
        ("text_encoder", "model"), ("text_encoder_2", "model"), ("unet", "diffusion_pytorch_model"),
        ("vae", "diffusion_pytorch_model")))
    assert found.size_bytes == sum(files[f] for f in found.files)
    assert found.size_bytes < check_repository("text-to-image", files, texts).size_bytes


def test_a_transformer_pipeline_takes_its_shards_and_sentencepiece_tokenizer():
    files, texts = transformer_pipeline()
    found = check_repository("text-to-image", files, texts)
    assert found.class_name == "FluxPipeline"
    assert {"transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "tokenizer_2/spiece.model",
            "text_encoder_2/model.safetensors.index.json"} <= set(found.files)
    assert "checkpoint.safetensors" not in found.files and "ae.safetensors" not in found.files
    assert found.size_bytes == sum(files[f] for f in found.files)
    with pytest.raises(Refused, match="has no fp16 safetensors"):
        check_repository("text-to-image", files, texts, variant="fp16")


def test_include_narrows_and_never_widens():
    files, texts = unet_pipeline()
    narrowed = check_repository("text-to-image", files, texts, include=[
        "model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*",
        "unet/*", "vae/*"])
    assert not [f for f in narrowed.files if f.endswith((".bin", ".onnx"))], "a pattern matching .bin takes none"
    with pytest.raises(Refused, match="leave out the weights of the component unet"):
        check_repository("text-to-image", files, texts, include=["model_index.json", "scheduler/*", "text_encoder*",
                                                                 "tokenizer*", "unet/config.json", "vae/*"])
    with pytest.raises(Refused, match="matches no file the task fetches"):
        check_repository("text-to-image", files, texts, include=["*", "unet/*.bin"])
    with pytest.raises(Refused, match="leave out model_index.json"):
        check_repository("text-to-image", files, texts, include=["*/*"])


def refused(files, texts, said, **kwargs):
    with pytest.raises(Refused, match=said) as caught:
        check_repository("text-to-image", files, texts, **kwargs)
    return str(caught.value)


@pytest.mark.parametrize("where", ["model_index.json", "unet/config.json", "tokenizer/tokenizer_config.json"])
def test_auto_map_anywhere_is_refused(where):
    files, texts = unet_pipeline()
    loaded = json.loads(texts[where])
    loaded["auto_map"] = {"AutoModel": "modeling_evil.EvilModel"}
    refused(files, {**texts, where: json.dumps(loaded)}, r"custom code \(auto_map\)")


def test_auto_map_nested_deep_in_a_file_is_refused():
    files, texts = unet_pipeline()
    texts["text_encoder/config.json"] = json.dumps({"architectures": ["CLIPTextModel"],
                                                    "text_config": {"auto_map": {"a": "b.C"}}})
    refused(files, texts, "auto_map")


def test_a_quantization_config_in_a_component_is_refused():
    files, texts = transformer_pipeline()
    texts["text_encoder_2/config.json"] = json.dumps({"architectures": ["T5EncoderModel"],
                                                      "quantization_config": {"quant_method": "bitsandbytes"}})
    refused(files, texts, "quantised build")


def test_a_python_file_anywhere_is_refused():
    files, texts = unet_pipeline()
    refused({**files, "pipeline.py": 1200}, texts, r"Python code \(a \.py file\)")
    refused({**files, "unet/Modeling.PY": 1200}, texts, r"Python code")


def test_an_adapter_configuration_is_refused():
    files, texts = unet_pipeline()
    texts["text_encoder/adapter_config.json"] = json.dumps({"base_model_name_or_path": "someone/else"})
    refused({**files, "text_encoder/adapter_config.json": 300}, texts, "adapter's configuration")


def test_deeply_nested_json_is_refused_not_a_crash():
    files, texts = unet_pipeline()
    for depth in (100, 1200, 10000):
        refused(files, {**texts, "unet/config.json": "[" * depth + "]" * depth}, "nests deeper|not JSON")


def test_include_may_not_drop_what_a_component_needs():
    files, texts = unet_pipeline()
    everything = ["model_index.json", "scheduler/*", "text_encoder*/*", "tokenizer*/*", "unet/*", "vae/*"]
    without_config = [*everything[:-2], "unet/*.safetensors", "vae/*"]
    refused(files, texts, "leaves out unet/config.json", include=without_config)
    refused(files, texts, "leaves out tokenizer/merges.txt",
            include=[*everything[:3], "tokenizer/*.json", "tokenizer_2/*", "unet/*", "vae/*"])
    files, texts = transformer_pipeline()
    refused(files, texts, "shards", include=["model_index.json", "scheduler/*", "text_encoder*/*", "tokenizer*/*",
                                             "transformer/*.json", "transformer/*-00001-*", "vae/*"])


def test_a_shards_index_must_name_shards_that_are_chosen():
    files, texts = transformer_pipeline()
    texts["transformer/diffusion_pytorch_model.safetensors.index.json"] = json.dumps(
        {"weight_map": {"a": "../elsewhere.safetensors"}})
    refused(files, texts, "shards")


def test_only_the_variants_shard_index_is_taken():
    files, texts = unet_pipeline()
    for variant_name in ("", ".fp16"):
        path = f"unet/diffusion_pytorch_model.safetensors.index{variant_name}.json"
        files[path] = 100
        shard = "diffusion_pytorch_model.fp16.safetensors" if variant_name else "diffusion_pytorch_model.safetensors"
        texts[path] = json.dumps({"weight_map": {"a": shard}})
    plain = check_repository("text-to-image", files, texts)
    half = check_repository("text-to-image", files, texts, variant="fp16")
    assert "unet/diffusion_pytorch_model.safetensors.index.json" in plain.files
    assert "unet/diffusion_pytorch_model.safetensors.index.fp16.json" not in plain.files
    assert "unet/diffusion_pytorch_model.safetensors.index.fp16.json" in half.files
    assert "unet/diffusion_pytorch_model.safetensors.index.json" not in half.files


def test_a_pipeline_with_a_safety_checker_and_feature_extractor_is_accepted():
    """A UNet pipeline whose index names a component by a diffusers pipeline module (`stable_diffusion`)."""
    files = {"model_index.json": 541, "scheduler/scheduler_config.json": 300,
             "feature_extractor/preprocessor_config.json": 342, "safety_checker/config.json": 4000,
             "safety_checker/model.safetensors": 1215981830, "safety_checker/pytorch_model.bin": 1216064769,
             "text_encoder/config.json": 600, "text_encoder/model.safetensors": 492265168,
             "tokenizer/merges.txt": 524619, "tokenizer/vocab.json": 1059962, "tokenizer/tokenizer_config.json": 800,
             "unet/config.json": 900, "unet/diffusion_pytorch_model.safetensors": 3438167536,
             "vae/config.json": 600, "vae/diffusion_pytorch_model.safetensors": 334643268}
    texts = {
        "model_index.json": model_index("StableDiffusionPipeline", {
            "feature_extractor": ["transformers", "CLIPImageProcessor"],
            "safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"],
            "scheduler": ["diffusers", "PNDMScheduler"], "text_encoder": ["transformers", "CLIPTextModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"], "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"]}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "PNDMScheduler"}),
        "feature_extractor/preprocessor_config.json": json.dumps({"feature_extractor_type": "CLIPFeatureExtractor"}),
        "safety_checker/config.json": json.dumps({"architectures": ["StableDiffusionSafetyChecker"],
                                                  "text_config": {"architectures": None}}),
        "text_encoder/config.json": json.dumps({"architectures": ["CLIPTextModel"]}),
        "tokenizer/vocab.json": json.dumps({"a": 0}),
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "CLIPTokenizer"}),
        "unet/config.json": json.dumps({"_class_name": "UNet2DConditionModel"}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKL"}),
    }
    found = check_repository("text-to-image", files, texts)
    assert found.class_name == "StableDiffusionPipeline"
    assert "safety_checker/model.safetensors" in found.files and "safety_checker/pytorch_model.bin" not in found.files
    # An older repository names its feature extractor by the name diffusers loads another class for.
    index = json.loads(texts["model_index.json"])
    index["feature_extractor"] = ["transformers", "CLIPFeatureExtractor"]
    texts["model_index.json"] = json.dumps(index)
    assert ("transformers", "CLIPFeatureExtractor") in check_repository("text-to-image", files, texts).components


def test_pickle_only_weights_are_refused():
    files, texts = unet_pipeline()
    only_pickles = {p: s for p, s in files.items() if not p.startswith("unet/") or p.endswith(".json")}
    only_pickles["unet/diffusion_pytorch_model.bin"] = 10270077736
    refused(only_pickles, texts, "pickle weights only")
    for name in ("diffusion_pytorch_model.ckpt", "diffusion_pytorch_model.pt", "model.pkl"):
        refused({**{p: s for p, s in only_pickles.items() if p != "unet/diffusion_pytorch_model.bin"},
                 f"unet/{name}": 1}, texts, "pickle weights only")


def test_weights_in_another_frameworks_format_only_are_refused():
    files, texts = unet_pipeline()
    files = {p: s for p, s in files.items() if not (p.startswith("unet/") and (p.endswith((".safetensors", ".bin"))))}
    refused(files, texts, "no safetensors weights")


def test_an_unknown_pipeline_class_is_refused_by_name():
    files, texts = unet_pipeline()
    texts["model_index.json"] = model_index("SomeoneElsesPipeline", {"unet": ["diffusers", "UNet2DConditionModel"]})
    assert "SomeoneElsesPipeline" in refused(files, texts, "on no task's list")


def test_a_community_pipeline_named_by_a_list_is_refused():
    files, texts = unet_pipeline()
    texts["model_index.json"] = json.dumps({"_class_name": ["their_module", "StableDiffusionXLPipeline"]})
    refused(files, texts, "not one class name")


def test_an_unknown_component_class_is_refused():
    files, texts = unet_pipeline()
    index = json.loads(texts["model_index.json"])
    index["unet"] = ["diffusers", "UNet2DConditionModelWithSurprises"]
    refused(files, {**texts, "model_index.json": json.dumps(index)}, "component class")
    index["unet"] = ["their_library", "UNet2DConditionModel"]
    refused(files, {**texts, "model_index.json": json.dumps(index)}, "component class")


@pytest.mark.parametrize(("path", "field"), [
    ("unet/config.json", "_class_name"), ("text_encoder/config.json", "architectures"),
    ("tokenizer/tokenizer_config.json", "tokenizer_class"), ("tokenizer/tokenizer_config.json", "processor_class"),
    ("tokenizer/tokenizer_config.json", "image_processor_type"),
    ("tokenizer/tokenizer_config.json", "feature_extractor_type"),
])
def test_a_generic_loader_in_any_named_field_is_refused(path, field):
    files, texts = unet_pipeline()
    loaded = json.loads(texts[path])
    loaded[field] = ["AutoModel"] if field == "architectures" else "AutoTokenizer"
    refused(files, {**texts, path: json.dumps(loaded)}, "generic loader")


def test_a_class_name_the_libraries_do_not_ship_is_inert_and_let_through():
    """D236: a field can make the libraries load only a class they ship; a name they do not ship
    loads nothing."""
    files, texts = unet_pipeline()
    assert "RetiredFeatureExtractor" not in {c for names in pytorch_builds.library()["classes"].values() for c in names}
    texts["tokenizer/tokenizer_config.json"] = json.dumps({"tokenizer_class": "CLIPTokenizer",
                                                           "feature_extractor_type": "RetiredFeatureExtractor"})
    assert check_repository("text-to-image", files, texts).class_name == "StableDiffusionXLPipeline"


def test_repository_text_is_never_echoed_unless_it_is_a_plain_name():
    files, texts = unet_pipeline()
    texts["unet/config.json"] = json.dumps({"_class_name": "<script>alert(1)</script>"})
    message = refused(files, texts, "is not a class name")
    assert "<script>" not in message
    texts["unet/config.json"] = json.dumps({"_class_name": "AutoModel"})
    assert "AutoModel" in refused(files, texts, "generic loader")


def test_a_json_file_naming_a_key_twice_is_refused():
    files, texts = unet_pipeline()
    texts["vae/config.json"] = '{"_class_name": "AutoencoderKL", "_class_name": "Evil"}'
    refused(files, texts, "names a key twice")


def test_every_json_file_chosen_must_be_read():
    files, texts = unet_pipeline()
    del texts["unet/config.json"]
    refused(files, texts, "was not read")


def test_a_path_a_machine_would_not_write_is_refused():
    files, texts = unet_pipeline()
    refused({**files, "unet/../../etc/x.json": 1}, texts, "would not write")


def test_an_unknown_task_or_a_repository_with_no_index_is_refused():
    files, texts = unet_pipeline()
    with pytest.raises(Refused, match="not on the engine's list"):
        check_repository("text-to-music", files, texts)
    no_index = {p: s for p, s in files.items() if p != "model_index.json"}
    refused(no_index, texts, "neither model_index.json nor config.json")


def test_a_variant_only_component_needs_the_variant_named():
    files, texts = unet_pipeline()
    del files["unet/diffusion_pytorch_model.safetensors"]
    refused(files, texts, "only a variant's safetensors")


# --- one list, two packages ---


def test_the_agent_carries_the_same_task_list_and_the_same_check():
    """The two packages depend on neither, so each has its copy of the list and of the check
    (D216): held equal here, byte for byte, and each package reads its own."""
    server = ROOT / "server" / "src" / "gpm_server"
    agent = ROOT / "agent" / "src" / "gpm_agent"
    for name in ("pytorch_tasks.json", "pytorch_classes.json", "pytorch_builds.py"):
        assert (server / name).read_bytes() == (agent / name).read_bytes(), name
    from gpm_agent import pytorch_builds as agents_copy

    assert agents_copy.tasks() == pytorch_builds.tasks()
    own = json.loads((server / "pytorch_tasks.json").read_text())["tasks"]
    assert set(pytorch_builds.tasks()) == set(own)
    for name, task in pytorch_builds.tasks().items():
        assert {k: v for k, v in task.items() if k not in ("pipelines", "classes", "files", "modular")} == \
            {k: v for k, v in own[name].items() if k not in ("files", "pipelines")}
        assert task["files"][:len(own[name]["files"])] == own[name]["files"]
        # A task its library registers no pipelines for names its own (D262); one it does, never; and
        # a model package's task (D265) names its model classes in its `packages`, never pipelines.
        if "packages" in own[name]:
            assert "pipelines" not in own[name] and task["pipelines"] == [], name
            continue
        registered = "pipelines" in pytorch_builds.library()["tasks"].get(name, {})
        assert ("pipelines" in own[name]) is not registered, name
        if not registered:
            assert task["pipelines"] == own[name]["pipelines"]


def test_a_clip_task_is_on_the_list_with_its_own_deadline_pipelines_and_bounds():
    """D262: `text-to-video` names its pipelines — Wan's, and Kandinsky 6's (D297); diffusers
    registers no video pipelines — its own deadline, the pipelines that start from a picture, and
    every input bounded."""
    task = pytorch_builds.tasks()["text-to-video"]
    assert task["pipelines"] == ["WanPipeline", "WanImageToVideoPipeline", "WanVACEPipeline", "Kandinsky6TI2VAPipeline"]
    assert task["deadline_s"] == 24 * 3600 and task["in_turns"]["always"] is True, "D293: a clip of hours"
    # A speech-driven pipeline (D338) is a modular one: it starts from its picture too.
    assert set(task["start_picture"]["pipelines"]) <= set(task["pipelines"]) | set(task["speech_driven"]["pipelines"])
    assert set(task["reference_pictures"]["pipelines"]) <= set(task["in_turns"]["pipelines"]), \
        "a build that takes reference pictures is one loaded in turns (D284)"
    inputs = task["predict"]["inputs"]
    assert set(inputs) == {"prompt", "negative_prompt", "image", "images", "width", "height", "frames", "fps",
                           "steps", "guidance", "seed", "audio", "sound"}
    assert inputs["sound"] == {"type": "boolean"}, "a clip with no sound track, asked (D376)"
    for name, rule in inputs.items():
        if rule["type"] in ("integer", "number"):
            assert rule.get("min") is not None and rule.get("max") is not None, name
        elif rule["type"] == "text":
            assert rule.get("max_length", 4000) <= 4000, name
    assert inputs["image"] == {"type": "picture", "max_bytes": 4 * 1024 * 1024}, "one picture, D242's bound"
    assert inputs["images"] == {"type": "pictures", "max": 3, "max_bytes": 4 * 1024 * 1024, "min_side": 16}, \
        "reference pictures, each held as one (D284)"
    assert all(inputs[n]["required"] for n in ("prompt", "width", "height", "frames")), \
        "a clip names its size, so its memory is counted before it runs"
    # A clip's repository is found to be one by its pipeline's name.
    files, texts = wan_pipeline()
    checked = check_repository("text-to-video", files, texts)
    assert checked.task == "text-to-video" and checked.class_name == "WanPipeline"
    assert checked.encoders == ("text_encoder",), "its text encoder is what is loaded in turns"
    assert task_of(files, texts) == ("text-to-video", "WanPipeline")


def test_a_clip_repository_that_draws_from_reference_pictures_is_found_to_be_one_by_its_pipeline():
    """D284: a repository of the pipeline that draws what reference pictures show — its own transformer
    class among the libraries' — is a clip's, its text encoder what is loaded in turns, and it builds
    no pipeline to start from a picture."""
    files, texts = wan_pipeline()
    index = {"_class_name": "WanVACEPipeline", "_diffusers_version": "0.34.0.dev0",
             "scheduler": ["diffusers", "UniPCMultistepScheduler"],
             "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
             "transformer": ["diffusers", "WanVACETransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]}
    texts = {**texts, "model_index.json": json.dumps(index),
             "transformer/config.json": json.dumps({"_class_name": "WanVACETransformer3DModel"})}
    checked = check_repository("text-to-video", files, texts)
    assert checked.class_name == "WanVACEPipeline" and checked.encoders == ("text_encoder",)
    assert checked.picture_pipeline is None
    assert task_of(files, texts) == ("text-to-video", "WanVACEPipeline")
    assert "WanVACEPipeline" in pytorch_builds.tasks()["text-to-video"]["reference_pictures"]["pipelines"]


def test_a_text_to_video_build_whose_model_takes_a_picture_as_its_first_frame_starts_from_one_too():
    """D282: a build of a pipeline on `start_picture.built_from`, whose model_index.json and named
    configs hold each setting asked — Wan 2.2 TI2V-5B's `expand_timesteps`, a transformer with no
    image embedding — is told the pipeline built from it for a clip from a picture. Any other is not."""
    files, texts = wan_pipeline()
    assert check_repository("text-to-video", files, texts).picture_pipeline == "WanImageToVideoPipeline"
    # Settings left out of a file are read as null: a transformer that names no image_dim takes none.
    with_dim = {**texts, "transformer/config.json": json.dumps({"_class_name": "WanTransformer3DModel",
                                                                 "image_dim": None})}
    assert check_repository("text-to-video", files, with_dim).picture_pipeline == "WanImageToVideoPipeline"
    index = json.loads(texts["model_index.json"])
    for changed, why in (({**index, "expand_timesteps": False}, "a model that takes the picture as extra channels"),
                         ({k: v for k, v in index.items() if k != "expand_timesteps"}, "a setting left out is null")):
        assert check_repository("text-to-video", files, {**texts, "model_index.json": json.dumps(changed)}
                                ).picture_pipeline is None, why
    image_model = {**texts, "transformer/config.json": json.dumps({"_class_name": "WanTransformer3DModel",
                                                                    "image_dim": 1280})}
    assert check_repository("text-to-video", files, image_model).picture_pipeline is None, \
        "a transformer that takes an image embedding would need an image encoder the build lacks"
    own = {**texts, "model_index.json": json.dumps({**index, "_class_name": "WanImageToVideoPipeline"})}
    assert check_repository("text-to-video", files, own).picture_pipeline is None, \
        "a pipeline that starts from a picture itself needs none built from it"
    task = pytorch_builds.tasks()["text-to-video"]
    built_from = task["start_picture"]["built_from"]["pipelines"]
    assert set(built_from) <= set(task["pipelines"])
    assert {rule["pipeline"] for rule in built_from.values()} <= set(task["start_picture"]["pipelines"])
    assert all(c in json.loads(texts["model_index.json"]) for rule in built_from.values() for c in rule["configs"]), \
        "each component a rule reads is one the build has"


def kandinsky6_pipeline(transformer=None):
    """A Kandinsky 6 TI2VA repository's listing and the class fields of its JSON files, as its
    diffusers repository lays one out: Qwen2.5-VL in five shards and CLIP as its text encoders, a
    video and an audio VAE, a vocoder, the distilled PiflowScheduler — and pictures and a README
    beside them, which no machine fetches."""
    index = {"_class_name": "Kandinsky6TI2VAPipeline", "_diffusers_version": "0.40.0.dev0",
             "transformer": ["diffusers", "Kandinsky6Transformer3DModel"],
             "vae": ["diffusers", "AutoencoderKLHunyuanVideo"], "scheduler": ["diffusers", "PiflowScheduler"],
             "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
             "tokenizer": ["transformers", "Qwen2_5_VLProcessor"], "text_encoder_2": ["transformers", "CLIPTextModel"],
             "tokenizer_2": ["transformers", "CLIPTokenizer"],
             "_kandinsky6": {"format_version": 1, "processor": "tokenizer"},
             "audio_vae": ["diffusers", "MMAudioVAE"], "vocoder": ["diffusers", "MMAudioVocoder"]}
    shards = [f"model-0000{n}-of-00005.safetensors" for n in range(1, 6)]
    files = {"model_index.json": 995, "README.md": 11884, "assets/promo.webp": 11737244,
             "scheduler/scheduler_config.json": 580,
             **{f"text_encoder/{shard}": 3_864_726_320 for shard in shards},
             "text_encoder/model.safetensors.index.json": 57619, "text_encoder/config.json": 1374,
             "text_encoder/generation_config.json": 216, "text_encoder/chat_template.json": 1050,
             "text_encoder/preprocessor_config.json": 350, "text_encoder/tokenizer.json": 7031645,
             "text_encoder/tokenizer_config.json": 5702, "text_encoder/vocab.json": 2776833,
             "text_encoder/merges.txt": 1671839, "text_encoder/README.md": 18574,
             "text_encoder_2/config.json": 944, "text_encoder_2/model.safetensors": 492263008,
             "tokenizer/chat_template.jinja": 1017, "tokenizer/processor_config.json": 1262,
             "tokenizer/tokenizer.json": 11421892, "tokenizer/tokenizer_config.json": 736,
             "tokenizer_2/tokenizer.json": 3642073, "tokenizer_2/tokenizer_config.json": 349,
             "transformer/config.json": 720, "transformer/diffusion_pytorch_model.safetensors": 6381599096,
             "vae/config.json": 718, "vae/diffusion_pytorch_model.safetensors": 985943868,
             "audio_vae/config.json": 826, "audio_vae/diffusion_pytorch_model.safetensors": 1711158920,
             "vocoder/config.json": 483, "vocoder/diffusion_pytorch_model.safetensors": 488692656}
    if transformer is None:
        transformer = {"in_visual_dim": 16, "out_visual_dim": 160, "visual_cond": True,
                       "visual_token_type_num_embeddings": 2, "text_token_padding": True}
    processor = {"processor_class": "Qwen2_5_VLProcessor",
                 "image_processor": {"image_processor_type": "Qwen2VLImageProcessor"},
                 "video_processor": {"video_processor_type": "Qwen2VLVideoProcessor"}}
    texts = {"model_index.json": json.dumps(index),
             "scheduler/scheduler_config.json": json.dumps({"_class_name": "PiflowScheduler", "n_grid": 10}),
             "text_encoder/model.safetensors.index.json": json.dumps(
                 {"metadata": {}, "weight_map": {f"layer.{n}": shard for n, shard in enumerate(shards)}}),
             "text_encoder/config.json": json.dumps({"architectures": ["Qwen2_5_VLForConditionalGeneration"]}),
             "text_encoder/generation_config.json": "{}", "text_encoder/chat_template.json": "{}",
             "text_encoder/preprocessor_config.json": json.dumps({"image_processor_type": "Qwen2VLImageProcessor",
                                                                  "processor_class": "Qwen2_5_VLProcessor"}),
             "text_encoder/tokenizer.json": "{}", "text_encoder/vocab.json": "{}",
             "text_encoder/tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer"}),
             "text_encoder_2/config.json": json.dumps({"architectures": ["CLIPTextModel"]}),
             "tokenizer/processor_config.json": json.dumps(processor), "tokenizer/tokenizer.json": "{}",
             "tokenizer/tokenizer_config.json": json.dumps({"processor_class": "Qwen2_5_VLProcessor",
                                                            "tokenizer_class": "Qwen2Tokenizer"}),
             "tokenizer_2/tokenizer.json": "{}", "tokenizer_2/tokenizer_config.json": "{}",
             "transformer/config.json": json.dumps(transformer),
             "vae/config.json": json.dumps({"_class_name": "AutoencoderKLHunyuanVideo", "temporal_compression_ratio": 4}),
             "audio_vae/config.json": json.dumps({"_class_name": "MMAudioVAE", "sample_rate": 44100}),
             "vocoder/config.json": json.dumps({"_class_name": "MMAudioVocoder"})}
    return files, texts


def test_a_clip_build_that_makes_sound_is_checked_with_both_its_text_encoders_and_its_picture_its_own():
    """D297: a Kandinsky 6 TI2VA repository is a text-to-video build by its pipeline's name, every
    class it names on the libraries' lists; both its text encoders are its text half; its own pipeline
    takes a picture or none where its transformer takes the picture as its first frame."""
    files, texts = kandinsky6_pipeline()
    checked = check_repository("text-to-video", files, texts)
    assert task_of(files, texts) == ("text-to-video", "Kandinsky6TI2VAPipeline")
    assert checked.class_name == "Kandinsky6TI2VAPipeline"
    assert checked.encoders == ("text_encoder", "text_encoder_2"), "Qwen2.5-VL and CLIP: loaded in turns"
    assert checked.encoder_bytes == sum(size for path, size in files.items()
                                        if path.startswith(("text_encoder/", "text_encoder_2/"))
                                        and not path.endswith("README.md"))
    assert ("diffusers", "PiflowScheduler") in checked.components and ("diffusers", "MMAudioVocoder") in checked.components
    assert not any(path.startswith("assets/") or path.endswith("README.md") for path in checked.files)
    assert "tokenizer/chat_template.jinja" in checked.files and "text_encoder/merges.txt" in checked.files
    assert checked.optional_picture is True and checked.picture_pipeline is None, "its own pipeline takes the picture"
    for transformer, why in (({"visual_cond": False, "visual_token_type_num_embeddings": 2}, "no picture channels"),
                             ({"visual_cond": True, "visual_token_type_num_embeddings": 0}, "no picture frame type"),
                             ({"visual_cond": True}, "a setting left out is null")):
        files, texts = kandinsky6_pipeline(transformer)
        assert check_repository("text-to-video", files, texts).optional_picture is False, why
    wan_files, wan_texts = wan_pipeline()
    assert check_repository("text-to-video", wan_files, wan_texts).optional_picture is False
    task = pytorch_builds.tasks()["text-to-video"]
    optional = task["start_picture"]["optional"]["pipelines"]
    assert set(optional) <= set(task["pipelines"]) and not set(optional) & set(task["start_picture"]["pipelines"])
    assert set(task["sound"]["pipelines"]) <= set(task["pipelines"])
    assert all(name in task["classes"]["diffusers"] for name in task["unguided"]["schedulers"]), \
        "each scheduler on the list is one the library ships"


@pytest.mark.parametrize("left_out", [("audio_vae",), ("vocoder",), ("audio_vae", "vocoder")])
def test_a_clip_build_whose_pipeline_makes_sound_is_refused_without_the_components_it_makes_it_with(left_out):
    """Its library holds them optional — `[null, null]` loads the pipeline and fails its first clip —
    so a build of a pipeline on the task's `sound` list must name each component the list says."""
    files, texts = kandinsky6_pipeline()
    index = json.loads(texts["model_index.json"])
    for name in left_out:
        index[name] = [None, None]
        files = {path: size for path, size in files.items() if not path.startswith(f"{name}/")}
        texts = {path: text for path, text in texts.items() if not path.startswith(f"{name}/")}
    texts["model_index.json"] = json.dumps(index)
    with pytest.raises(Refused, match=f"makes a clip's sound with its {', '.join(left_out)}, which model_index"):
        check_repository("text-to-video", files, texts)
    task = pytorch_builds.tasks()["text-to-video"]
    for name, rule in task["sound"]["pipelines"].items():
        assert set(rule) == {"components"} and rule["components"], name


def wan_pipeline():
    """A Wan text-to-video repository's listing and JSON files, as diffusers lays one out."""
    index = {"_class_name": "WanPipeline", "_diffusers_version": "0.35.0", "boundary_ratio": None,
             "expand_timesteps": True, "scheduler": ["diffusers", "UniPCMultistepScheduler"],
             "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
             "transformer": ["diffusers", "WanTransformer3DModel"], "transformer_2": [None, None],
             "vae": ["diffusers", "AutoencoderKLWan"]}
    files = {"model_index.json": 400, "scheduler/scheduler_config.json": 300,
             "text_encoder/config.json": 800, "text_encoder/model.safetensors": 11 * 10**9,
             "tokenizer/tokenizer_config.json": 2000, "tokenizer/tokenizer.json": 16 * 10**6,
             "transformer/config.json": 700, "transformer/diffusion_pytorch_model.safetensors": 10 * 10**9,
             "vae/config.json": 900, "vae/diffusion_pytorch_model.safetensors": 3 * 10**9}
    texts = {"model_index.json": json.dumps(index),
             "scheduler/scheduler_config.json": json.dumps({"_class_name": "UniPCMultistepScheduler"}),
             "text_encoder/config.json": json.dumps({"architectures": ["UMT5EncoderModel"]}),
             "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "T5Tokenizer"}),
             "tokenizer/tokenizer.json": "{}",
             "transformer/config.json": json.dumps({"_class_name": "WanTransformer3DModel"}),
             "vae/config.json": json.dumps({"_class_name": "AutoencoderKLWan"})}
    return files, texts


def test_the_list_is_well_formed():
    for name, task in pytorch_builds.tasks().items():
        packages = task.get("packages") or {}
        networks = task.get("networks") or {}
        # A model package's task (S24, D265): its library is the package each of its models is. A
        # task of networks GPM's server carries (D360): its library is `gpm`, and nothing else.
        assert task["library"] in ("diffusers", "transformers") or \
            {p["package"] for p in packages.values()} == {task["library"]} or \
            (task["library"] == "gpm" and networks and not packages and not task["pipelines"] + task["models"]), name
        assert {p["model"] for p in packages.values()} <= set(task["models"])
        assert all(w.endswith(".safetensors") for p in packages.values() for w in p["weights"])
        assert task["roles"] and task["pipelines"] + task["models"] + list(networks), name
        every = [*task["pipelines"], *task["models"], *networks,
                 *(c for names in task["classes"].values() for c in names)]
        assert all(pytorch_builds._IDENTIFIER.match(c) for c in every)
        assert not [c for c in every if pytorch_builds.NEVER.match(c)], "never a generic loader"
        assert not [c for c in every if c.endswith("Mixin")], "never an abstract base"
        never = pytorch_builds.PICKLE_SUFFIXES + pytorch_builds.CODE_SUFFIXES + pytorch_builds.OTHER_WEIGHTS + (".npy",)
        assert not [p for p in task["files"] if p.lower().endswith(never)]
        assert all(set(f) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") for f in task["files"]
                   if "*" not in f), "a tokenizer's file is a plain name"
        turns = task.get("in_turns") or {"encoders": [], "pipelines": []}
        for encoder in turns["encoders"]:
            assert encoder in task["classes"]["transformers"], "a class loaded in turns is one the libraries ship"
        assert set(turns["pipelines"]) <= set(task["pipelines"])


# --- what the libraries ship (D236) ---


def test_the_class_file_is_of_the_locked_libraries():
    """The file is written by tools/pytorch-classes from the locked versions; a lock that moves
    diffusers or transformers without running it again is caught here."""
    shipped = pytorch_builds.library()
    sets = [json.loads(p.read_text()) for p in sorted((ROOT / "agent" / "src" / "gpm_agent" / "pytorch_sets").glob("*.json"))]
    assert sets
    key = lambda s: tuple(int(n) for n in str(s.get("release") or s["torch"]).split("."))  # noqa: E731
    newest = [s for s in sets if key(s) == max(map(key, sets))]
    for locked in newest:
        assert {k: locked["versions"].get(k) for k in ("diffusers", "transformers", "torchvision")} == \
            shipped["libraries"], "D240: written from an engine of the newest release, torchvision included"
    for locked in sets:
        assert {k: locked["versions"][k] for k in ("diffusers", "transformers")} == \
            {k: shipped["libraries"][k] for k in ("diffusers", "transformers")}


def test_the_builds_the_pool_already_serves_are_still_accepted():
    """Every pipeline and class the hand-kept list held (D216 to D235) is in what the libraries ship —
    `CLIPFeatureExtractor`, which transformers 5 no longer has, by diffusers' own table of renamed
    classes, which loads `CLIPImageProcessor` in its place."""
    task = pytorch_builds.tasks()["text-to-image"]
    assert {"StableDiffusionPipeline", "StableDiffusionXLPipeline", "StableDiffusion3Pipeline",
            "FluxPipeline"} <= set(task["pipelines"])
    assert {"AutoencoderKL", "UNet2DConditionModel", "SD3Transformer2DModel", "FluxTransformer2DModel",
            "EulerDiscreteScheduler", "FlowMatchEulerDiscreteScheduler"} <= set(task["classes"]["diffusers"])
    assert {"CLIPTextModel", "CLIPTextModelWithProjection", "T5EncoderModel", "CLIPTokenizer", "CLIPTokenizerFast",
            "T5Tokenizer", "T5TokenizerFast", "CLIPImageProcessor", "CLIPFeatureExtractor"} <= set(task["classes"]["transformers"])
    assert not [c for c in task["classes"]["transformers"] if c.endswith("PreTrainedModel") or c.startswith("Base")], \
        "no abstract base"
    assert "StableDiffusionSafetyChecker" in task["classes"]["stable_diffusion"]
    assert {"merges.txt", "spiece.model", "vocab.json", "tokenizer.json", "chat_template.jinja"} <= set(task["files"])


def flux2_klein():
    """Shaped like FLUX.2 [klein] 4B's repository (2026-12-02): a Qwen3 text encoder in shards, its
    tokenizer with a chat template of its own, a single-file checkpoint at the root."""
    files = {
        "model_index.json": 446, "flux-2-klein-4b.safetensors": 7751105712, "LICENSE.md": 9584, "README.md": 9991,
        "realism.jpg": 2855711, "scheduler/scheduler_config.json": 486, "text_encoder/config.json": 1536,
        "text_encoder/generation_config.json": 214, "text_encoder/model-00001-of-00002.safetensors": 4967215360,
        "text_encoder/model-00002-of-00002.safetensors": 3077766632, "text_encoder/model.safetensors.index.json": 32855,
        "tokenizer/added_tokens.json": 707, "tokenizer/chat_template.jinja": 4168, "tokenizer/merges.txt": 1671853,
        "tokenizer/special_tokens_map.json": 613, "tokenizer/tokenizer.json": 11422654,
        "tokenizer/tokenizer_config.json": 5404, "tokenizer/vocab.json": 2776833, "transformer/config.json": 541,
        "transformer/diffusion_pytorch_model.safetensors": 7751109744, "vae/config.json": 821,
        "vae/diffusion_pytorch_model.safetensors": 168120878,
    }
    texts = {
        "model_index.json": model_index("Flux2KleinPipeline", {
            "is_distilled": True, "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2TokenizerFast"],
            "transformer": ["diffusers", "Flux2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"}),
        "text_encoder/config.json": json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}),
        "text_encoder/generation_config.json": json.dumps({"bos_token_id": 151643}),
        "text_encoder/model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        "tokenizer/added_tokens.json": json.dumps({"<think>": 151667}),
        "tokenizer/special_tokens_map.json": json.dumps({"eos_token": "<|im_end|>"}),
        "tokenizer/tokenizer.json": json.dumps({"model": {"type": "BPE"}}),
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer"}),
        "tokenizer/vocab.json": json.dumps({"a": 0}),
        "transformer/config.json": json.dumps({"_class_name": "Flux2Transformer2DModel"}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKLFlux2"}),
    }
    return files, texts


def test_a_pipeline_the_libraries_register_is_accepted_with_no_change_to_gpm():
    """D236: FLUX.2 [klein] was on no hand-kept list; diffusers registers it for text-to-image, and
    its classes and its tokenizer's files are the libraries' own."""
    files, texts = flux2_klein()
    found = check_repository("text-to-image", files, texts)
    assert found.class_name == "Flux2KleinPipeline"
    assert "tokenizer/chat_template.jinja" in found.files, "its prompt is put in its chat template"
    assert "flux-2-klein-4b.safetensors" not in found.files and "realism.jpg" not in found.files
    assert found.components == (("diffusers", "AutoencoderKLFlux2"), ("diffusers", "FlowMatchEulerDiscreteScheduler"),
                                ("diffusers", "Flux2Transformer2DModel"), ("transformers", "Qwen2TokenizerFast"),
                                ("transformers", "Qwen3ForCausalLM"))
    # D237: on the in-turns list, its Qwen3 text encoder counted apart.
    assert found.encoders == ("text_encoder",)
    assert found.encoder_bytes == sum(files[f] for f in found.files if f.startswith("text_encoder/"))
    assert found.size_bytes == sum(files[f] for f in found.files)


def test_a_pipeline_diffusers_does_not_register_for_the_task_is_refused():
    """A pipeline diffusers ships, but not as text-to-image (it needs a picture to start from)."""
    files, texts = flux2_klein()
    assert "FluxImg2ImgPipeline" not in pytorch_builds.tasks()["text-to-image"]["pipelines"]
    components = {k: v for k, v in json.loads(texts["model_index.json"]).items() if not k.startswith("_")}
    texts["model_index.json"] = model_index("FluxImg2ImgPipeline", components)
    refused(files, texts, "on no task's list")


def test_a_template_is_fetched_only_by_its_own_name():
    files, texts = flux2_klein()
    files["tokenizer/other.jinja"] = 100
    assert "tokenizer/other.jinja" not in check_repository("text-to-image", files, texts).files


# --- the text-to-image predict shape ---


def live_check_server():
    path = ROOT / "examples" / "live-checks" / "text-to-image-server" / "server.py"
    spec = importlib.util.spec_from_file_location("text_to_image_live_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_text_to_image_shape_is_the_live_check_servers():
    """So an application does not change when a build moves from a container to pytorch (D216 (4))."""
    server = live_check_server()
    shape = pytorch_builds.tasks()["text-to-image"]["predict"]
    inputs = shape["inputs"]
    # What the container server takes, and the pictures a pytorch build may also draw from (D242):
    # a request the container answers is one a pytorch build answers.
    assert set(inputs) == {"prompt", "negative_prompt", "steps", "width", "height", "guidance", "seed", "images"}
    with pytest.raises(ValueError, match="unknown inputs"):
        server.checked({"prompt": "a", "images": ["aGk="]})
    with pytest.raises(ValueError, match="unknown inputs"):
        server.checked({"prompt": "a", "strength": 1})
    assert inputs["prompt"]["max_length"] == server.MAX_PROMPT and inputs["prompt"]["required"]
    for side in ("width", "height"):
        assert (inputs[side]["min"], inputs[side]["max"], inputs[side]["multiple_of"]) == (*server.SIDES, 16)
    assert (inputs["steps"]["min"], inputs["steps"]["max"]) == server.STEPS
    assert (inputs["guidance"]["min"], inputs["guidance"]["max"]) == (0, 50)
    assert (inputs["seed"]["min"], inputs["seed"]["max"]) == (0, 2**63 - 1)
    for value, ok in ((2**63 - 1, True), (2**63, False), (-1, False)):
        try:
            server.checked({"prompt": "a", "seed": value})
            assert ok, value
        except ValueError:
            assert not ok, value
    assert set(shape["outputs"]) == {"image", "seed", "width", "height", "steps", "seconds"}


# --- tools/pytorch-classes: what it reads of the libraries (D236) ---


def classes_tool():
    import importlib.machinery

    path = ROOT / "tools" / "pytorch-classes"
    loader = importlib.machinery.SourceFileLoader("pytorch_classes_tool", str(path))
    spec = importlib.util.spec_from_loader("pytorch_classes_tool", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def stand_in_libraries():
    """Two small libraries shaped like diffusers and transformers: classes found by what they are."""
    import types

    class ModelMixin: ...
    class SchedulerMixin: ...
    class DiffusionPipeline: ...
    class UNetThing(ModelMixin): ...
    class StepScheduler(SchedulerMixin): ...
    class StepOutput: ...
    class PreTrainedModel: ...
    class PreTrainedTokenizerBase: ...
    class ProcessorMixin: ...
    class ImageProcessingMixin: ...
    class FeatureExtractionMixin: ...

    class DrawingPipeline(DiffusionPipeline): ...
    class TextEncoder(PreTrainedModel): ...
    class WordTokenizer(PreTrainedTokenizerBase):
        vocab_files_names = {"vocab_file": "words.txt", "pickled": "words.pkl", "code": "load.py",
                             "odd": "../escape.txt", "merges": "merges.txt"}
    class PictureProcessor(ImageProcessingMixin): ...
    class AutoModel(PreTrainedModel): ...
    class TextPreTrainedModel(PreTrainedModel): ...
    class Helper: ...
    class SafetyChecker(PreTrainedModel): ...

    def failing(name):
        raise ImportError(name)

    transformers = types.SimpleNamespace(
        PreTrainedModel=PreTrainedModel, PreTrainedTokenizerBase=PreTrainedTokenizerBase, ProcessorMixin=ProcessorMixin,
        ImageProcessingMixin=ImageProcessingMixin, FeatureExtractionMixin=FeatureExtractionMixin,
        TextEncoder=TextEncoder, WordTokenizer=WordTokenizer, PictureProcessor=PictureProcessor, AutoModel=AutoModel,
        Helper=Helper, WordTokenizerFast=WordTokenizer, TextPreTrainedModel=TextPreTrainedModel, __version__="9.9.9",
        utils=types.SimpleNamespace(CHAT_TEMPLATE_FILE="chat_template.jinja"),
        _class_to_module={n: "m" for n in ("TextEncoder", "WordTokenizer", "PictureProcessor", "AutoModel", "Helper",
                                           "TextPreTrainedModel",
                                           "PreTrainedModel", "TFTextEncoder", "NeedsAnotherLibrary")})

    class Lazy(types.SimpleNamespace):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return failing(name)

    transformers = Lazy(**vars(transformers))
    diffusers = types.SimpleNamespace(
        ModelMixin=ModelMixin, SchedulerMixin=SchedulerMixin, DiffusionPipeline=DiffusionPipeline, __version__="1.2.3",
        UNetThing=UNetThing, StepScheduler=StepScheduler, StepOutput=StepOutput, attention_backend=lambda: None,
        _import_structure={"models": ["UNetThing", "ModelMixin", "attention_backend", "Missing"],
                           "schedulers": ["StepScheduler", "StepOutput"], "pipelines": ["DrawingPipeline"]})
    modules = {"stable_diffusion": {"SafetyChecker": SafetyChecker, "DrawingPipeline": DrawingPipeline,
                                    "Helper": Helper, "Renamed": SafetyChecker}}
    return diffusers, transformers, [DrawingPipeline], modules


def test_the_tool_reads_each_class_by_what_it_is():
    tool = classes_tool()
    diffusers, transformers, text_to_image, modules = stand_in_libraries()
    step = {"name": "encode", "components": ["text_encoder"], "gives": ["prompt_embeds"], "requires_without": []}
    modular = {
        "DrawModularPipeline": {"blocks": "DrawBlocks", "outputs": ["images"], "inputs": ["prompt", "height"],
                                "required": ["prompt"], "made": ["scheduler"], "steps": [step]},
        "FilmModularPipeline": {"blocks": "FilmBlocks", "outputs": ["videos"], "inputs": ["prompt"],
                                "required": [], "steps": [step]},
        "EditModularPipeline": {"blocks": "EditBlocks", "outputs": ["images"], "inputs": ["prompt", "image"],
                                "required": ["image", "prompt"], "steps": [step]},
        "SilentModularPipeline": {"blocks": "SilentBlocks", "outputs": ["images"], "inputs": ["image"],
                                  "required": [], "steps": [step]},
        "SpeakModularPipeline": {"blocks": "SpeakBlocks", "outputs": ["videos"], "inputs": ["prompt", "image", "audio"],
                                 "required": ["audio", "image"], "made": ["video_processor"], "steps": [step]},
        "DubModularPipeline": {"blocks": "DubBlocks", "outputs": ["videos"], "inputs": ["video", "audio"],
                               "required": ["audio", "video"], "steps": [step]},
        "SoundFilmModularPipeline": {"blocks": "SoundFilmBlocks", "outputs": ["videos", "audio"], "inputs": ["prompt", "image"],
                                     "required": ["prompt"], "steps": [step], "workflows": {
                                         "words": {"required": ["prompt"], "steps": [step]}}},
    }
    class SoundPipeline: ...
    class SpeakingPipeline: ...
    class AutoSoundPipeline: ...

    found = tool.describe(diffusers, transformers, text_to_image, modules,
                          {"OldPictureExtractor": "PictureProcessor", "Gone": None, "Elsewhere": "NotShipped"}, modular,
                          [SpeakingPipeline, SoundPipeline, AutoSoundPipeline])
    assert found["libraries"] == {"diffusers": "1.2.3", "transformers": "9.9.9",
                                  "torchvision": tool.installed("torchvision")}
    assert found["tasks"].pop("text-to-audio") == {"registry": ["SoundPipeline", "SpeakingPipeline"]}, \
        "D347: the text-to-audio registry recorded whole, as `registry` — never taken as `pipelines` — " \
        "a generic loader left out"
    assert found["tasks"] == {"text-to-image": {"pipelines": ["DrawingPipeline"], "modular": {
        "DrawModularPipeline": {"blocks": "DrawBlocks", "inputs": ["height", "prompt"], "made": ["scheduler"],
                                "steps": [step]}}},
        "text-to-video": {"modular": {
            "SpeakModularPipeline": {"blocks": "SpeakBlocks", "inputs": ["audio", "image", "prompt"],
                                     "required": ["audio", "image"], "made": ["video_processor"], "steps": [step]},
            "SoundFilmModularPipeline": {
                "blocks": "SoundFilmBlocks", "inputs": ["image", "prompt"], "required": ["prompt"], "made": [],
                "steps": [step], "workflows": {"words": {"required": ["prompt"], "steps": [
                    {"name": "encode", "components": ["text_encoder"]}]}}}}}}, \
        "D239: a modular pipeline that gives pictures from a prompt alone; not one of film, nor one that needs a " \
        "picture — and D338: one that gives a clip from a picture and a speech track, not from a clip " \
        "— and D390: one that gives a clip and its sound from a prompt, with its workflows"
    assert found["classes"]["diffusers"] == {"StepScheduler": "scheduler", "UNetThing": "model"}, \
        "models and schedulers by what they are"
    assert found["classes"]["transformers"] == {"OldPictureExtractor": "image", "PictureProcessor": "image",
                                                "TextEncoder": "model", "WordTokenizer": "vocab",
                                                "WordTokenizerFast": "vocab"}, \
        "no generic loader, no base, nothing that is not a model, tokenizer or processor; older names kept " \
        "where the library, or diffusers' table, loads a listed class for them"
    assert found["classes"]["stable_diffusion"] == {"SafetyChecker": "model"}, "a module's model, by its own name, no pipeline"
    assert found["tokenizer_files"] == ["chat_template.jinja", "merges.txt", "words.txt"], \
        "never a pickle, code or a path"


def test_the_tool_refuses_libraries_other_than_the_locked_ones(monkeypatch, capsys):
    tool = classes_tool()
    assert tool.locked_versions() == {tuple(pytorch_builds.library()["libraries"][k]
                                            for k in ("diffusers", "transformers", "torchvision"))}
    diffusers, transformers, _, _ = stand_in_libraries()
    import sys

    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    written = []
    monkeypatch.setattr(tool, "OUTPUTS", ())
    monkeypatch.setattr(tool.Path, "write_text", lambda *a, **k: written.append(a))
    assert tool.main([]) == 1
    assert "locked sets hold" in capsys.readouterr().err and not written


# --- what weights take loaded (D238) ---


def test_a_header_is_counted_at_the_precision_the_build_loads_in():
    header = json.dumps({"__metadata__": {"format": "pt"}, "a": {"dtype": "F32", "shape": [10, 10], "data_offsets": [0, 400]},
                         "b": {"dtype": "I64", "shape": [3], "data_offsets": [400, 424]},
                         "c": {"dtype": "BF16", "shape": [], "data_offsets": [424, 426]}})
    assert pytorch_builds.loaded_bytes(header, "bfloat16") == 100 * 2 + 3 * 8 + 2
    assert pytorch_builds.loaded_bytes(header, "float32") == 100 * 4 + 3 * 8 + 4, "a smaller type is widened too"
    assert pytorch_builds.loaded_bytes(header, "int8") is None


@pytest.mark.parametrize("header", [
    "not json", "[]", json.dumps({"a": "F32"}), json.dumps({"a": {"dtype": "F99", "shape": [1]}}),
    json.dumps({"a": {"dtype": "F32", "shape": [-1]}}), json.dumps({"a": {"dtype": "F32", "shape": [1.5]}}),
    json.dumps({"a": {"dtype": "F32", "shape": [True]}}), json.dumps({"a": {"dtype": "F32", "shape": [1] * 17}}),
])
def test_a_header_this_does_not_read_counts_for_nothing_here(header):
    """The caller then counts the file at the most it may take (`stored_bound`)."""
    assert pytorch_builds.loaded_bytes(header, "bfloat16") is None


def test_a_headers_length_is_bounded():
    assert pytorch_builds.header_length((1234).to_bytes(8, "little")) == 1234
    assert pytorch_builds.header_length((0).to_bytes(8, "little")) is None
    assert pytorch_builds.header_length((pytorch_builds.MAX_HEADER_BYTES + 1).to_bytes(8, "little")) is None
    assert pytorch_builds.header_length(b"short") is None


def test_a_file_whose_header_was_not_read_counts_at_the_most_it_may_take():
    assert pytorch_builds.stored_bound(1000, "bfloat16") == 1000 and pytorch_builds.stored_bound(1000, "float16") == 1000
    assert pytorch_builds.stored_bound(1000, "float32") == 2000, "half-precision files widen in float32"


# --- 8-bit builds (D292) ---


def int8_header(**tensors) -> str:
    """A safetensors header: each tensor by name, (type, shape)."""
    return json.dumps({"__metadata__": {"format": "pt"},
                       **{name.replace("__", "."): {"dtype": kind, "shape": shape, "data_offsets": [0, 0]}
                          for name, (kind, shape) in tensors.items()}})


EIGHT_BIT = {"blocks__0__to_q__weight": ("I8", [64, 32]), "blocks__0__to_q__weight_scale": ("F32", [64]),
             "blocks__0__to_q__bias": ("BF16", [64]), "norm__weight": ("BF16", [32])}


def test_a_quantized_build_is_int8_on_a_diffusers_task_in_half_precision_and_sent_to_the_agent():
    loaded = config({**CLIP_BUILD, "quantized": "int8"})
    assert loaded.catalog["drawing"].variants[0].quantized == "int8"
    assert loaded.trained_build_specs(["clipper"])["clipper"]["quantized"] == "int8"
    assert "quantized" not in config(CLIP_BUILD).trained_build_specs(["clipper"])["clipper"], \
        "unset, nothing is sent: an agent is told what it always was"
    assert config({**BUILD, "quantized": "int8"}).trained_build_specs(["drawer"])["drawer"]["quantized"] == "int8"


@pytest.mark.parametrize(("change", "said"), [
    ({"quantized": "int4"}, "quantized"),
    ({"quantized": True}, "quantized"),
    ({"dtype": "float32", "quantized": "int8"}, "loads in bfloat16 or float16"),
    ({"variant": "fp16", "dtype": "float16", "quantized": "int8"}, "takes no `variant`"),
    ({"task": "text-to-speech", "dtype": "float32", "quantized": "int8"}, "a text-to-speech build is not one"),
])
def test_a_quantized_build_outside_its_shape_is_refused_in_words(change, said):
    with pytest.raises(ValueError, match=said):
        config({**CLIP_BUILD, **change})


def test_quantized_is_a_pytorch_builds_alone_and_two_names_for_one_build_say_the_same():
    with pytest.raises(ValueError, match="trained model's build"):
        config({"tag": "chatter:8b", "quantized": "int8"})
    with pytest.raises(ValueError, match="are a pytorch build's"):
        config({"tag": "registry.example/me/drawer@sha256:" + "a" * 64, "engine": "container", "port": 8080,
                "quantized": "int8"}, containers={"enabled": True})
    with pytest.raises(ValueError, match="declare it differently"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chatter"]}, "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"a": {"variants": [{**CLIP_BUILD, "quantized": "int8"}], "workloads_only": True},
                        "b": {"variants": [CLIP_BUILD], "workloads_only": True},
                        "chatter": {"variants": [{"tag": "chatter:7b"}]}},
            "hosts": [{"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        })


def test_the_agent_takes_what_the_pool_sends_for_a_quantized_build():
    from gpm_agent.pytorch_engine import checked_spec

    said = config({**CLIP_BUILD, "quantized": "int8"}).trained_build_specs(["clipper"])["clipper"]
    assert checked_spec("clipper", said)["quantized"] == "int8"


def test_a_files_8bit_weights_are_counted_and_other_i8_tensors_left_alone():
    assert pytorch_builds.int8_layout(int8_header(**EIGHT_BIT)) == 1
    assert pytorch_builds.int8_layout(int8_header(norm__weight=("BF16", [32]))) == 0
    assert pytorch_builds.int8_layout(int8_header(mask=("I8", [4]), ids__weight=("I64", [4, 4]))) == 0, \
        "an I8 tensor not named as a weight is no 8-bit weight; a weight of another type neither"
    assert pytorch_builds.int8_layout("not json") is None and pytorch_builds.int8_layout("[]") is None


@pytest.mark.parametrize(("change", "said"), [
    ({"blocks__0__to_q__weight": ("I8", [64])}, "is not two-dimensional"),
    ({"blocks__0__to_q__weight": ("I8", [64, 0])}, "is not two-dimensional"),
    ({"blocks__0__to_q__weight": ("I8", [64, 32, 1])}, "is not two-dimensional"),
    ({"blocks__0__to_q__weight_scale": None}, "has no scale beside it"),
    ({"blocks__0__to_q__weight_scale": ("BF16", [64])}, "not float32 with one value a row"),
    ({"blocks__0__to_q__weight_scale": ("F32", [32])}, "not float32 with one value a row"),
    ({"blocks__0__to_q__weight_scale": ("F32", [64, 1])}, "not float32 with one value a row"),
])
def test_an_8bit_weight_not_in_the_format_is_refused_naming_it(change, said):
    tensors = {k: v for k, v in {**EIGHT_BIT, **change}.items() if v is not None}
    with pytest.raises(Refused, match=said) as refused:
        pytorch_builds.int8_layout(int8_header(**tensors))
    assert "blocks.0.to_q.weight" in str(refused.value)


def test_a_builds_quantized_must_agree_with_its_files():
    check = pytorch_builds.check_quantized
    check(None, {"a.safetensors": 0, "b.safetensors": None}, every_read=True)
    check("int8", {"a.safetensors": 3, "b.safetensors": 0}, every_read=True)
    with pytest.raises(Refused, match="does not say `quantized: int8`"):
        check(None, {"a.safetensors": 3}, every_read=False)
    with pytest.raises(Refused, match="none of its files holds an 8-bit weight"):
        check("int8", {"a.safetensors": 0, "b.safetensors": 0}, every_read=False)
    check("int8", {"a.safetensors": 0, "b.safetensors": None}, every_read=False)  # before download: not yet known
    with pytest.raises(Refused, match="header of b.safetensors could not be read"):
        check("int8", {"a.safetensors": 3, "b.safetensors": None}, every_read=True)
    with pytest.raises(Refused, match="not one the engine takes"):
        check("int4", {"a.safetensors": 3}, every_read=True)
    with pytest.raises(Refused, match="a modular pipeline's build takes no 8-bit layers"):
        check("int8", {"a.safetensors": 3}, every_read=False, modular=True)
    check(None, {"a.safetensors": 0}, every_read=True, modular=True)  # a modular build as before


def test_an_8bit_weight_counts_a_byte_an_element_and_its_scale_at_the_precision():
    """D238 already counted I8 at a byte; the float32 scale is a floating tensor like any other."""
    header = int8_header(**EIGHT_BIT)
    assert pytorch_builds.loaded_bytes(header, "bfloat16") == 64 * 32 + 64 * 2 + 64 * 2 + 32 * 2
    assert pytorch_builds.loaded_bytes(header, "float16") == pytorch_builds.loaded_bytes(header, "bfloat16")


def test_the_quantized_forms_and_their_precisions_are_the_agents_and_its_servers():
    from gpm_agent import pytorch_builds as agents
    from gpm_agent import pytorch_server

    assert pytorch_builds.QUANTIZED == agents.QUANTIZED == pytorch_server.QUANTIZED_FORMS == ("int8",)
    assert pytorch_builds.QUANTIZED_PRECISIONS == ("bfloat16", "float16")
    assert (pytorch_builds.WEIGHT_SUFFIX, pytorch_builds.SCALE_SUFFIX) == \
        (pytorch_server.INT8_WEIGHT_SUFFIX, pytorch_server.INT8_SCALE_SUFFIX)
    assert pytorch_builds.MAX_HEADER_BYTES == pytorch_server.MAX_HEADER_BYTES


# --- a modular pipeline from one repository (D239) ---

FLUX3 = "black-forest-labs/flux-3-image-klein"


def flux3():
    """Shaped like FLUX 3 Image Klein's repository (2026-12-02): a modular index whose prompt
    upsampler is another repository's, a whole-model checkpoint and quantised variants at the root."""
    def entry(library, name, folder, repository=FLUX3):
        return [library, name, {"pretrained_model_name_or_path": repository, "revision": None, "subfolder": folder,
                                "type_hint": [library, name], "variant": None}]

    files = {
        "modular_model_index.json": 2115, "model.safetensors": 11097404512, "ae.safetensors": 336211292,
        "config.json": 828, "manifest.json": 582, "README.md": 14807, "teaser.jpg": 3075038,
        "variants/fp8r/model.safetensors": 6270949144, "variants/fp8r/config.json": 830,
        "text_encoder/config.json": 1505, "text_encoder/chat_template.json": 5502, "text_encoder/merges.txt": 1671839,
        "text_encoder/model-00001-of-00002.safetensors": 4967229296,
        "text_encoder/model-00002-of-00002.safetensors": 3908490048,
        "text_encoder/model.safetensors.index.json": 64742, "text_encoder/preprocessor_config.json": 390,
        "text_encoder/tokenizer.json": 7032403, "text_encoder/tokenizer_config.json": 10868,
        "text_encoder/video_preprocessor_config.json": 385, "text_encoder/vocab.json": 2776833,
        "transformer/config.json": 436, "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 9907529352,
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": 1189878064,
        "transformer/diffusion_pytorch_model.safetensors.index.json": 37951,
        "vae/config.json": 808, "vae/diffusion_pytorch_model.safetensors": 336213556,
    }
    index = {"_blocks_class_name": "Flux3DistilledAutoBlocks", "_class_name": "Flux3DistilledModularPipeline",
             "_diffusers_version": "0.41.0.dev0",
             "text_encoder": entry("transformers", "Qwen3VLForConditionalGeneration", "text_encoder"),
             "tokenizer": entry("transformers", "Qwen3VLProcessor", "text_encoder"),
             "transformer": entry("diffusers", "Flux3Transformer2DModel", "transformer"),
             "vae": entry("diffusers", "AutoencoderKLFlux2", "vae"),
             "prompt_upsampler": entry("transformers", "Qwen3_5ForConditionalGeneration", "", FLUX3 + "-pup"),
             "prompt_upsampler_processor": entry("transformers", "AutoProcessor", "", FLUX3 + "-pup")}
    texts = {
        "modular_model_index.json": json.dumps(index), "config.json": json.dumps({"x": 1}),
        "manifest.json": json.dumps({"x": 1}), "variants/fp8r/config.json": json.dumps({"x": 1}),
        "text_encoder/config.json": json.dumps({"architectures": ["Qwen3VLForConditionalGeneration"]}),
        "text_encoder/chat_template.json": json.dumps({"chat_template": "{{ messages }}"}),
        "text_encoder/model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        "text_encoder/preprocessor_config.json": json.dumps({"image_processor_type": "Qwen2VLImageProcessorFast"}),
        "text_encoder/tokenizer.json": json.dumps({"model": {"type": "BPE"}}),
        "text_encoder/tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer",
                                                          "processor_class": "Qwen3VLProcessor"}),
        "text_encoder/video_preprocessor_config.json": json.dumps({"processor_class": "Qwen3VLProcessor"}),
        "text_encoder/vocab.json": json.dumps({"a": 0}),
        "transformer/config.json": json.dumps({"_class_name": "Flux3Transformer2DModel"}),
        "transformer/diffusion_pytorch_model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKLFlux2"}),
    }
    return files, texts, index


def test_a_modular_pipeline_keeps_its_own_components_and_leaves_out_another_repositorys_step():
    """D239: FLUX 3's prompt upsampler is another repository's; it is never fetched, and its step,
    which only rewrites the prompt, is left out."""
    files, texts, _ = flux3()
    assert "Flux3DistilledModularPipeline" in pytorch_builds.tasks()["text-to-image"]["modular"]
    found = check_repository("text-to-image", files, texts, repository=FLUX3)
    assert found.class_name == "Flux3DistilledModularPipeline"
    assert found.modular == {"blocks": "Flux3DistilledAutoBlocks", "drop": ["prompt_upsampler"], "components": {
        "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", "text_encoder"],
        "tokenizer": ["transformers", "Qwen3VLProcessor", "text_encoder"],
        "transformer": ["diffusers", "Flux3Transformer2DModel", "transformer"],
        "vae": ["diffusers", "AutoencoderKLFlux2", "vae"]}}
    assert "modular_model_index.json" in found.files
    assert not [f for f in found.files if "/" not in f and f != "modular_model_index.json"], "nothing at the root"
    assert not [f for f in found.files if f.startswith("variants/")], "no quantised variant"
    assert {"text_encoder/tokenizer.json", "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
            "vae/diffusion_pytorch_model.safetensors"} <= set(found.files)
    assert ("transformers", "AutoProcessor") not in found.components and found.size_bytes < 21 * 10**9


def test_a_modular_pipeline_is_refused_where_its_own_components_cannot_draw():
    files, texts, index = flux3()
    with pytest.raises(Refused, match="repository, which the check was not told"):
        check_repository("text-to-image", files, texts)
    own = json.loads(json.dumps(index))
    own["text_encoder"][2]["pretrained_model_name_or_path"] = "someone/else"
    with pytest.raises(Refused, match="step text_encoder needs a component from another repository"):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(own)}, repository=FLUX3)
    own = json.loads(json.dumps(index))
    own["tokenizer"] = ["transformers", "AutoProcessor", {**own["tokenizer"][2], "type_hint": ["transformers", "AutoProcessor"]}]
    with pytest.raises(Refused, match="component class AutoProcessor"):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(own)}, repository=FLUX3)
    own = {**index, "_blocks_class_name": "Flux3AutoBlocks"}
    with pytest.raises(Refused, match="other blocks"):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(own)}, repository=FLUX3)
    own = json.loads(json.dumps(index))
    own["vae"][2]["subfolder"] = "../vae"
    with pytest.raises(Refused, match="not a plain name"):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(own)}, repository=FLUX3)
    own = {**index, "_class_name": "Wan22ModularPipeline"}
    with pytest.raises(Refused, match="on no task's list"):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(own)}, repository=FLUX3)


def refused_modular(index, said, repository=FLUX3, **change):
    files, texts, _ = flux3()
    with pytest.raises(Refused, match=said):
        check_repository("text-to-image", files, {**texts, "modular_model_index.json": json.dumps(index)},
                         repository=repository, **change)


def test_a_modular_pipeline_whose_own_parts_cannot_draw_from_a_prompt_alone_is_refused():
    """From review: a text encoder from the base repository, as a modular fine-tune points to it,
    gives what the blocks also take — but then nothing would encode the prompt."""
    qwen = {"_blocks_class_name": "QwenImageAutoBlocks", "_class_name": "QwenImageModularPipeline",
            "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration",
                             {"pretrained_model_name_or_path": "Qwen/Qwen-Image", "revision": None,
                              "subfolder": "text_encoder", "type_hint": None, "variant": None}],
            "transformer": ["diffusers", "QwenImageTransformer2DModel",
                            {"pretrained_model_name_or_path": FLUX3, "revision": None, "subfolder": "transformer",
                             "type_hint": None, "variant": None}],
            "vae": ["diffusers", "AutoencoderKLQwenImage",
                    {"pretrained_model_name_or_path": FLUX3, "revision": None, "subfolder": "vae",
                     "type_hint": None, "variant": None}]}
    refused_modular(qwen, "cannot draw from a prompt alone")


def test_a_modular_pipeline_is_told_its_own_parts_by_the_repository_whatever_its_case_and_no_other_commit():
    files, texts, index = flux3()
    assert check_repository("text-to-image", files, texts, repository=FLUX3.upper()).modular["drop"] == ["prompt_upsampler"]
    other = json.loads(json.dumps(index))
    other["transformer"][2]["revision"] = "0123456789abcdef0123456789abcdef01234567"
    refused_modular(other, "step denoise needs a component from another repository")


@pytest.mark.parametrize(("change", "said"), [
    (lambda i: i["vae"][2].update(variant="fp16"), "of another variant"),
    (lambda i: i["vae"][2].update(type_hint=["diffusers", "AutoencoderKL"]), "by two classes"),
    (lambda i: i.update(vae=[None, None, {}]), "needs the component vae"),
    (lambda i: i.update(is_distilled=True), "incomplete entry"),
])
def test_a_modular_index_is_held_to_its_own_words(change, said):
    _, _, index = flux3()
    index = json.loads(json.dumps(index))
    change(index)
    refused_modular(index, said)


def test_a_component_of_its_own_no_remaining_step_needs_is_not_fetched():
    files, texts, index = flux3()
    index = json.loads(json.dumps(index))
    index["spare"] = ["diffusers", "AutoencoderKL", {"pretrained_model_name_or_path": FLUX3, "revision": None,
                                                     "subfolder": "spare", "type_hint": None, "variant": None}]
    files = {**files, "spare/config.json": 100, "spare/diffusion_pytorch_model.safetensors": 10**9}
    texts = {**texts, "spare/config.json": json.dumps({"_class_name": "AutoencoderKL"}),
             "modular_model_index.json": json.dumps(index)}
    found = check_repository("text-to-image", files, texts, repository=FLUX3)
    assert "spare" not in found.modular["components"] and not [f for f in found.files if f.startswith("spare/")]


def test_a_tokenizer_as_large_as_wan_22s_is_read_and_the_header_bound_stays_its_own(tmp_path):
    """Wan 2.2 TI2V-5B's text encoder (UMT5) carries a tokenizer.json of 16,837,459 bytes, past the
    16 MiB the check once read: the build was refused before it was fetched (2026-12-05)."""
    assert pytorch_builds.MAX_JSON_BYTES >= 16_837_459
    assert pytorch_builds.MAX_HEADER_BYTES == 16 * 2**20, "a safetensors header is bounded on its own"
    big = tmp_path / "tokenizer.json"
    big.write_bytes(b" " * (pytorch_builds.MAX_JSON_BYTES + 1))
    with pytest.raises(pytorch_builds.Refused, match="larger than a JSON file the check reads"):
        pytorch_builds.check_tree("text-to-image", tmp_path)


def test_the_json_files_read_together_are_bounded(tmp_path, monkeypatch):
    """Each JSON file is held in memory while the check runs: many near the bound are refused
    together before they are all read."""
    monkeypatch.setattr(pytorch_builds, "MAX_JSON_TOTAL_BYTES", 1000)
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.json").write_bytes(b" " * 400)
    with pytest.raises(pytorch_builds.Refused, match="JSON files hold more than the check reads"):
        pytorch_builds.check_tree("text-to-image", tmp_path)


# --- sound from words (S29, D347) ---


SOUND_BUILD = {"tag": "sounder", "engine": "pytorch", "task": "text-to-audio", "dtype": "float32",
               "weights": {"hub": "owner/sound-model", "revision": COMMIT}}


def stable_audio_pipeline():
    """Shaped like Stable Audio Open 1.0's repository (2026-12-11): a T5 encoder, its projection
    model, a DiT transformer and an Oobleck autoencoder, and single-file checkpoints at the root —
    a pickle among them, which is never fetched. Its scheduler is the one its own `model_index.json`
    names (read 2026-12-12), `CosineDPMSolverMultistepScheduler`, which diffusers exports only with
    torchsde installed — in every locked set since 2.15.0.4 (D356)."""
    files = {
        "model_index.json": 528, "model.ckpt": 4850997000, "model.safetensors": 4850000000, "README.md": 7000,
        "model_config.json": 3000, "projection_model/config.json": 300,
        "projection_model/diffusion_pytorch_model.safetensors": 2400000,
        "scheduler/scheduler_config.json": 400, "text_encoder/config.json": 1500,
        "text_encoder/model.safetensors": 438000000, "tokenizer/special_tokens_map.json": 2200,
        "tokenizer/spiece.model": 791656, "tokenizer/tokenizer.json": 2424064,
        "tokenizer/tokenizer_config.json": 20800, "transformer/config.json": 500,
        "transformer/diffusion_pytorch_model.safetensors": 4200000000, "vae/config.json": 700,
        "vae/diffusion_pytorch_model.safetensors": 625000000,
    }
    texts = {
        "model_index.json": model_index("StableAudioPipeline", {
            "projection_model": ["stable_audio", "StableAudioProjectionModel"],
            "scheduler": ["diffusers", "CosineDPMSolverMultistepScheduler"],
            "text_encoder": ["transformers", "T5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "StableAudioDiTModel"], "vae": ["diffusers", "AutoencoderOobleck"]}),
        "model_config.json": json.dumps({"model_type": "diffusion_cond", "sample_rate": 44100}),
        "projection_model/config.json": json.dumps({"_class_name": "StableAudioProjectionModel"}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "CosineDPMSolverMultistepScheduler"}),
        "text_encoder/config.json": json.dumps({"architectures": ["T5EncoderModel"], "model_type": "t5"}),
        "tokenizer/special_tokens_map.json": json.dumps({"eos_token": "</s>"}),
        "tokenizer/tokenizer.json": json.dumps({"model": {"type": "Unigram"}}),
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "T5Tokenizer"}),
        "transformer/config.json": json.dumps({"_class_name": "StableAudioDiTModel", "sample_size": 1024}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderOobleck", "sampling_rate": 44100,
                                       "audio_channels": 2}),
    }
    return files, texts


def test_the_sound_task_names_its_pipelines_and_its_registry_is_held_to_them():
    """D347: diffusers' text-to-audio registry holds a pipeline that speaks and one under a
    non-commercial licence, so the task names its own — Stable Audio Open's alone. Every pipeline the
    registry holds is either named or declined with its reason: a registry that gains one fails here,
    and the new one is a decision."""
    shipped = pytorch_builds.library()["tasks"]["text-to-audio"]["registry"]
    task = pytorch_builds.tasks()["text-to-audio"]
    assert task["pipelines"] == ["StableAudioPipeline"]
    assert set(task["declined"]) == {"AudioLDM2Pipeline", "StableAudio3Pipeline", "LongCatAudioDiTPipeline"}
    assert not set(task["pipelines"]) & set(task["declined"])
    assert set(shipped) == set(task["pipelines"]) | set(task["declined"]), \
        "diffusers' text-to-audio registry changed: name or decline each pipeline it holds (D347)"
    assert all(reason.strip() for reason in task["declined"].values())
    inputs = task["sounds"]["inputs"]
    assert set(inputs) == {"prompt", "negative_prompt", "seconds", "steps", "guidance", "seed", "format"}
    for name, rule in inputs.items():
        if rule["type"] in ("integer", "number"):
            assert rule.get("min") is not None and rule.get("max") is not None, name
    assert inputs["prompt"]["required"] and inputs["prompt"]["max_length"] == 2000
    assert set(inputs["format"]["of"]) == {"wav", "flac", "mp3", "opus"}
    assert "audio" not in inputs and "image" not in inputs, "text in only: no input takes a recording"


def test_a_named_pipeline_the_registry_no_longer_holds_is_dropped(monkeypatch):
    shipped = pytorch_builds.library()
    narrowed = {**shipped, "tasks": {**shipped["tasks"], "text-to-audio": {"registry": ["AudioLDM2Pipeline"]}}}
    monkeypatch.setattr(pytorch_builds, "library", lambda: narrowed)
    pytorch_builds.tasks.cache_clear()
    try:
        assert pytorch_builds.tasks()["text-to-audio"]["pipelines"] == []
    finally:
        monkeypatch.undo()
        pytorch_builds.tasks.cache_clear()


def test_a_stable_audio_repository_is_found_to_be_text_to_audio_and_its_pickle_left_behind():
    files, texts = stable_audio_pipeline()
    found = check_repository("text-to-audio", files, texts)
    assert found.class_name == "StableAudioPipeline"
    assert task_of(files, texts) == ("text-to-audio", "StableAudioPipeline")
    assert "model.ckpt" not in found.files and "model.safetensors" not in found.files
    assert {"vae/diffusion_pytorch_model.safetensors", "projection_model/diffusion_pytorch_model.safetensors",
            "tokenizer/spiece.model"} <= set(found.files)


@pytest.mark.parametrize("pipeline", ["AudioLDM2Pipeline", "LongCatAudioDiTPipeline", "StableAudio3Pipeline"])
def test_a_registered_pipeline_the_task_declines_is_refused(pipeline):
    files, texts = stable_audio_pipeline()
    components = {k: v for k, v in json.loads(texts["model_index.json"]).items() if not k.startswith("_")}
    texts["model_index.json"] = model_index(pipeline, components)
    with pytest.raises(Refused, match="on no task's list"):
        check_repository("text-to-audio", files, texts)


def test_a_text_to_audio_build_serves_sound_alone():
    loaded = config(SOUND_BUILD)
    build = loaded.catalog["drawing"].variants[0]
    assert build.kinds() == frozenset({"sound"})
    assert config({**SOUND_BUILD, "serves": ["sound"], "steps": 50}).catalog["drawing"].variants[0].steps == 50


@pytest.mark.parametrize(("change", "said"), [
    ({"serves": ["predict"]}, "serves `\\[sound\\]` alone"),
    ({"serves": ["sound", "predict"]}, "serves `\\[sound\\]` alone"),
    ({"task": "text-to-image", "serves": ["predict", "sound"]}, "pytorch text-to-audio build's"),
])
def test_sound_is_a_text_to_audio_builds_alone(change, said):
    with pytest.raises(ValueError, match=said):
        config({**SOUND_BUILD, **change})


def test_a_hosted_build_may_not_say_it_serves_sound():
    with pytest.raises(ValueError, match="pytorch text-to-audio build's"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["chatter"], "models_per_host": "declared"},
            "auth": {"app_keys": ["gpma_t"]},
            "catalog": {"chatter": {"variants": [{"tag": "chatter:7b", "serves": ["sound"]}]}},
            "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                       "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
        })


@pytest.mark.parametrize(("sounds", "said"), [
    ({"max_seconds": 0.2}, "greater than or equal"),
    ({"max_seconds": 601}, "less than or equal"),
    ({"max_seconds": 5, "default_seconds": 10}, "within sounds.max_seconds"),
    ({"longest": 5}, "Extra inputs"),
])
def test_the_pools_sound_settings_are_bounded(sounds, said):
    with pytest.raises(ValueError, match=said):
        config(SOUND_BUILD, pool={"name": "t", "model_set": ["chatter"], "models_per_host": "declared",
                                  "sounds": sounds})


def test_the_pools_sound_settings_default_to_thirty_seconds_at_most_and_ten_unsaid():
    sounds = config(SOUND_BUILD).pool.sounds
    assert (sounds.max_seconds, sounds.default_seconds) == (30.0, 10.0)
