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
from gpm_server.pytorch_builds import Refused, check_repository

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
    ({"task": "text-to-video"}, "names its `task`"),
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


def test_no_rented_machine_runs_pytorch_in_this_release():
    assert "rented machines for it come in a later release" in config(BUILD)._why_not_rented("pytorch")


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


@pytest.mark.parametrize(("rented", "drawing", "said"), [
    ({"engine": "pytorch", "models": ["drawing"]}, DRAWING, "rented.engine rents machines on pytorch"),
    ({"engine": "ollama", "engine_setup": {"pytorch": {"image": "registry.example/base:1"}}}, None,
     "rented.engine_setup.pytorch rents machines on pytorch"),
    ({"engine": "ollama", "model_profiles": {"draw": {"drawing": "drawer"}}}, DRAWING, "rented machines for it come in a later release"),
    ({"engine": "ollama", "model_profiles": {"draw": {"drawing": "drawer"}, "chat": {"chatter": "chatter:7b"}},
      "rent_profiles": ["chat", "draw"]}, DRAWING, "rented machines for it come in a later release"),
])
def test_no_machine_is_rented_on_pytorch_in_this_release(rented, drawing, said):
    """A shared lease or a workload renting for a pytorch build would pay for machines that never serve."""
    with pytest.raises(ValueError, match=said):
        renting(rented, drawing)


def test_another_engine_may_still_start_from_a_pytorch_base_image():
    """The engine has no rented images yet, so no image is taken to be built for it."""
    loaded = renting({"engine": "vllm", "image": "registry.example/pytorch:2.5-cuda",
                      "engine_start": "pip install vllm && vllm serve $MODEL"})
    assert loaded.rented_engines() == ["vllm"]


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
def test_a_class_off_the_list_in_any_named_field_is_refused(path, field):
    files, texts = unet_pipeline()
    loaded = json.loads(texts[path])
    loaded[field] = ["AutoModel"] if field == "architectures" else "AutoTokenizer"
    refused(files, {**texts, path: json.dumps(loaded)}, "not on the task's list")


def test_repository_text_is_never_echoed_unless_it_is_a_plain_name():
    files, texts = unet_pipeline()
    texts["unet/config.json"] = json.dumps({"_class_name": "<script>alert(1)</script>"})
    message = refused(files, texts, "not on the task's list")
    assert "<script>" not in message and "a name not shown" in message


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
        check_repository("text-to-video", files, texts)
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
    for name in ("pytorch_tasks.json", "pytorch_builds.py"):
        assert (server / name).read_bytes() == (agent / name).read_bytes(), name
    from gpm_agent import pytorch_builds as agents_copy

    assert agents_copy.tasks() == pytorch_builds.tasks()
    assert pytorch_builds.tasks() == json.loads((server / "pytorch_tasks.json").read_text())["tasks"]


def test_the_list_is_well_formed():
    for name, task in pytorch_builds.tasks().items():
        assert task["library"] in ("diffusers", "transformers"), name
        assert task["roles"] and task["pipelines"] + task["models"], name
        every = [*task["pipelines"], *task["models"], *(c for names in task["classes"].values() for c in names)]
        assert all(pytorch_builds._IDENTIFIER.match(c) for c in every)
        assert not [c for c in every if c.startswith("Auto") and c != "AutoencoderKL"], "never an Auto* class"
        assert "DiffusionPipeline" not in every
        assert not [p for p in task["files"] if p.endswith(pytorch_builds.PICKLE_SUFFIXES + pytorch_builds.CODE_SUFFIXES)]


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
    assert set(inputs) == {"prompt", "negative_prompt", "steps", "width", "height", "guidance", "seed"}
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
