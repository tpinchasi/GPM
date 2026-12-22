"""gpm-agent's copy of BiRefNet's network (D3XX), held to the weights it is filled from.

`fixtures/birefnet_tensors.json` is every tensor the published `model.safetensors` holds, at the
pinned commit, by name, dtype and shape — read from the file's header alone. The copy built on
PyTorch's meta device (no memory, no weights) must name exactly those, each of that shape, so the
server's strict fill leaves nothing out and takes nothing it does not use. Where this environment
holds no PyTorch, only the file itself is checked: its licence kept and nothing imported from the
hub's code or from a package GPM does not depend on.
"""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = ROOT / "agent/src/gpm_agent/birefnet_network.py"
TENSORS = json.loads((pathlib.Path(__file__).parent / "fixtures/birefnet_tensors.json").read_text())["tensors"]


def test_the_copy_keeps_its_makers_licence_and_names_where_it_came_from():
    source = CODE.read_text()
    assert "Copyright (c) 2024 ZhengPeng" in source and "Copyright (c) 2021 Microsoft" in source
    assert "Permission is hereby granted, free of charge" in source
    assert "ee8863f3d5a45cee9a24359528309b5b8b8ced06" in source
    notice = (ROOT / "NOTICE").read_text()
    assert "BiRefNet" in notice and "birefnet_network.py" in notice


def test_the_copy_imports_torch_and_torchvision_alone():
    tree = ast.parse(CODE.read_text())
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"__future__", "math", "typing", "torch", "torchvision"}, imported


def test_the_fixture_is_the_published_files_whole_list():
    assert len(TENSORS) == 754
    assert sum(1 for dtype, _ in TENSORS.values() if dtype == "F16") == 687
    assert {name.rsplit(".", 1)[1] for name, (dtype, _) in TENSORS.items() if dtype == "I64"} == {
        "relative_position_index", "num_batches_tracked"}


def network_on_meta():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import importlib.util

    spec = importlib.util.spec_from_file_location("birefnet_network_under_test", CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.device("meta"):
        return torch, module, module.build()


def test_the_copy_names_every_published_tensor_and_no_other_each_of_its_shape():
    torch, module, network = network_on_meta()
    own = network.state_dict()
    assert sorted(own) == sorted(TENSORS), (sorted(set(TENSORS) - set(own))[:5], sorted(set(own) - set(TENSORS))[:5])
    for name, (dtype, shape) in TENSORS.items():
        assert list(own[name].shape) == shape, name
        assert (own[name].dtype == torch.int64) == (dtype == "I64"), name
    assert module.SIZE == 1024 and len(module.MEAN) == len(module.STD) == 3


def test_the_copy_answers_one_channel_of_logits_at_its_inputs_size():
    torch, module, _ = network_on_meta()
    torch.manual_seed(0)
    network = module.build().eval()
    with torch.inference_mode():
        out = network(torch.rand(1, 3, 256, 256))
    assert tuple(out.shape) == (1, 1, 256, 256) and bool(torch.isfinite(out).all())
