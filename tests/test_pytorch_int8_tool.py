"""`tools/pytorch-int8`, the maker of a build's 8-bit copy in GPM's own format (D292).

No PyTorch here: the tool's arithmetic is numpy, held to its rules on random weights; what needs
PyTorch (building the model with no weights, reading and writing shards) was run by hand on a small
random model of a video family and is recorded in D292. Its refusals of what it is asked are read
before any of that starts.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import pathlib
import subprocess
import sys

import numpy
import pytest
from gpm_agent import pytorch_builds

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATH = ROOT / "tools" / "pytorch-int8"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def load_tool():
    spec = importlib.util.spec_from_loader("pytorch_int8", importlib.machinery.SourceFileLoader("pytorch_int8", str(PATH)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = load_tool()


def bfloat16_exact(values: numpy.ndarray) -> bool:
    return bool(numpy.all(values.astype(numpy.float32).view(numpy.uint32) & numpy.uint32(0xFFFF) == 0))


# --- the arithmetic ---


def test_a_scale_is_rounded_up_to_the_nearest_value_bfloat16_holds_and_an_exact_one_is_kept():
    exact = numpy.array([1.0, 0.5, 3.0, 2.0**-20, 0.0078125], dtype=numpy.float32)
    assert numpy.array_equal(TOOL.scale_up_to_bf16(exact), exact)
    values = numpy.random.default_rng(0).uniform(1e-6, 1.0, 10_000).astype(numpy.float32)
    up = TOOL.scale_up_to_bf16(values)
    assert bfloat16_exact(up) and numpy.all(up >= values)
    assert numpy.all((up - values) / values < 2.0**-7), "never more than one bfloat16 step above"


def test_a_layer_is_quantized_per_row_within_half_its_rows_scale_and_never_clipped():
    rng = numpy.random.default_rng(1)
    weight = (rng.standard_normal((64, 96)) * rng.uniform(1e-4, 1.0, (64, 1))).astype(numpy.float32)
    weight[3, 7] = -5.0  # a row whose largest magnitude is negative
    q, scale = TOOL.quantize_rows(weight)
    assert q.dtype == numpy.int8 and q.shape == weight.shape
    assert scale.dtype == numpy.float32 and scale.shape == (64,) and bfloat16_exact(scale)
    assert q.min() >= -127 and q.max() <= 127, "symmetric: -128 is never used"
    largest = numpy.abs(weight).max(axis=1)
    assert numpy.all(scale >= largest / 127), "rounded up, so the largest value is never clipped"
    error = numpy.abs(q.astype(numpy.float32) * scale[:, None] - weight)
    assert numpy.all(error <= scale[:, None] / 2 * (1 + 1e-5))
    assert q[3, 7] in (-127, -126), "a row's largest is its scale's 127, less what rounding the scale up took"


def test_a_row_of_zeros_is_scaled_by_one_and_what_is_not_a_layers_finite_weight_is_refused():
    weight = numpy.zeros((32, 32), dtype=numpy.float32)
    weight[1] = 0.25
    q, scale = TOOL.quantize_rows(weight)
    assert scale[0] == 1.0 and not q[0].any() and len(set(q[1].tolist())) == 1 and q[1, 0] in (126, 127)
    for bad in (numpy.zeros(32), numpy.zeros((0, 32)), numpy.zeros((2, 2, 2))):
        with pytest.raises(TOOL.ToolError, match="two-dimensional"):
            TOOL.quantize_rows(bad)
    weight[5, 5] = numpy.inf
    with pytest.raises(TOOL.ToolError, match="not finite"):
        TOOL.quantize_rows(weight)
    weight[5, 5] = numpy.nan
    with pytest.raises(TOOL.ToolError, match="not finite"):
        TOOL.quantize_rows(weight)


def test_only_the_linear_layers_inside_the_repeated_blocks_with_sides_multiples_of_32_are_chosen():
    linears = {"blocks.1.attn1.to_q": (64, 64), "blocks.10.attn1.to_q": (64, 64), "blocks.1.ffn.proj": (100, 64),
               "blocks.1.norm_out": (64, 48), "proj_out": (64, 64), "vace_blocks.0.proj_in": (64, 32),
               "blocks.1": (64, 64)}
    assert TOOL.selected(linears, ["blocks.1", "vace_blocks.0"]) == \
        ["blocks.1.attn1.to_q.weight", "vace_blocks.0.proj_in.weight"], \
        "blocks.10 is not inside blocks.1, and a block is not inside itself"
    assert TOOL.selected(linears, []) == []


def test_no_linear_layer_inside_a_module_the_model_keeps_in_float32_is_chosen():
    linears = {"blocks.0.attn1.to_q": (64, 64), "blocks.0.visual_modulation.out_layer": (64, 64),
               "blocks.0.modulation_extra.proj": (64, 64)}
    assert TOOL.selected(linears, ["blocks.0"], ["visual_modulation"]) == \
        ["blocks.0.attn1.to_q.weight", "blocks.0.modulation_extra.proj.weight"], \
        "a kept module is matched on a whole part of the path, as diffusers matches it"


def test_the_shards_are_those_the_index_names_and_a_variants_beside_them_are_left_alone():
    names = ["m-00001-of-00002.safetensors", "m-00002-of-00002.safetensors", "m-00001-of-00002.fp16.safetensors"]
    index = {"weight_map": {"a.weight": "m-00001-of-00002.safetensors", "b.weight": "m-00002-of-00002.safetensors"}}
    assert TOOL.shards_of(names, index) == ["m-00001-of-00002.safetensors", "m-00002-of-00002.safetensors"]
    assert TOOL.shards_of(["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"],
                          None) == ["diffusion_pytorch_model.safetensors"]
    with pytest.raises(TOOL.ToolError, match="not in the folder"):
        TOOL.shards_of(names[:1], index)
    with pytest.raises(TOOL.ToolError, match="names no shards"):
        TOOL.shards_of(names, {"weight_map": {}})
    with pytest.raises(TOOL.ToolError, match="neither a shards' index"):
        TOOL.shards_of(["diffusion_pytorch_model.fp16.safetensors"], None)


def test_the_shards_index_names_each_scales_shard_and_the_size_the_tensors_now_take():
    index = {"metadata": {"total_size": 1000, "kept": "yes"}, "weight_map": {"b.weight": "two", "a.weight": "one"}}
    made = TOOL.updated_index(index, {"a.weight_scale": "one"}, 640)
    assert made["metadata"] == {"total_size": 640, "kept": "yes"}
    assert list(made["weight_map"].items()) == [("a.weight", "one"), ("a.weight_scale", "one"), ("b.weight", "two")]
    assert index["weight_map"] == {"b.weight": "two", "a.weight": "one"}, "the source's index is not changed"


def test_the_copys_card_says_where_it_came_from_and_keeps_the_sources_front_matter_first():
    card = TOOL.readme("---\nlicense: apache-2.0\ntags: [video]\n---\n# The model\n\nIts own words.\n",
                       "owner/model", COMMIT, {"transformer": 400, "vace": 8})
    assert card.startswith("---\nlicense: apache-2.0\ntags: [video]\n---\n# 8-bit copy of owner/model\n")
    assert COMMIT in card and f"version {TOOL.TOOL_VERSION}" in card and TOOL.METHOD in card and "D292" in card
    assert "- `transformer`: 400 linear layers in 8-bit\n- `vace`: 8 linear layers in 8-bit" in card
    assert card.endswith("\n---\n\n# The model\n\nIts own words.\n"), "the source's card follows, whole"
    bare = TOOL.readme(None, "owner/model", COMMIT, {"transformer": 1})
    assert bare.startswith("# 8-bit copy of owner/model") and "\n---\n" not in bare
    assert TOOL.readme("# Card only\n", "owner/model", COMMIT, {}).startswith("# 8-bit copy")


def test_the_tool_writes_the_format_the_engine_reads():
    assert (TOOL.WEIGHT_SUFFIX, TOOL.SCALE_SUFFIX) == (pytorch_builds.WEIGHT_SUFFIX, pytorch_builds.SCALE_SUFFIX)


# --- what it is asked, refused before anything is read ---


def a_pipeline(root: pathlib.Path) -> pathlib.Path:
    source = root / "source"
    (source / "transformer").mkdir(parents=True)
    (source / "model_index.json").write_text('{"_class_name": "AnyPipeline", "transformer": ["diffusers", "M"]}')
    return source


@pytest.mark.parametrize(("args", "said"), [
    (["--repository", "owner/model", "--revision", "main"], "--revision the commit, all 40 hex digits"),
    (["--repository", "not a repository", "--revision", COMMIT], "--repository is owner/name"),
    (["--repository", "owner/model", "--revision", COMMIT, "--component", "../vae"], "no component folder '../vae'"),
    (["--repository", "owner/model", "--revision", COMMIT, "--component", "vae"], "no component folder 'vae'"),
])
def test_what_it_is_asked_is_refused_in_words_before_anything_is_written(tmp_path, capsys, args, said):
    source = a_pipeline(tmp_path)
    assert TOOL.main([str(source), str(tmp_path / "out"), *args]) == 1
    assert said in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_a_source_that_is_not_a_pipeline_or_an_output_that_exists_or_nests_is_refused(tmp_path, capsys):
    source = a_pipeline(tmp_path)
    asked = ["--repository", "owner/model", "--revision", COMMIT]
    (tmp_path / "plain").mkdir()
    assert TOOL.main([str(tmp_path / "plain"), str(tmp_path / "out"), *asked]) == 1
    assert "no model_index.json" in capsys.readouterr().err
    (tmp_path / "taken").mkdir()
    assert TOOL.main([str(source), str(tmp_path / "taken"), *asked]) == 1
    assert "exists already" in capsys.readouterr().err
    for nested in (source / "copy", tmp_path):
        assert TOOL.main([str(source), str(nested), *asked]) == 1
    assert TOOL.main([str(source), str(source / "copy"), *asked]) == 1
    assert "neither inside the source nor hold it" in capsys.readouterr().err
    assert not (source / "copy").exists()


def test_the_tool_runs_isolated_and_reads_no_network():
    shown = subprocess.run([sys.executable, "-I", str(PATH), "--help"], capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0 and "--revision" in shown.stdout and "--link" in shown.stdout
    text = PATH.read_text()
    for library in ("urllib", "httpx", "requests", "socket", "huggingface_hub"):
        assert f"import {library}" not in text and f"from {library}" not in text
