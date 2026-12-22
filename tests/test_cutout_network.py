"""The server's cutout build with its network's real package, `birefnet-torch` (D386, D363's rule),
held to the weights it is filled from; on the processor, random weights, no download.

`fixtures/birefnet_tensors.json` is every tensor the published `model.safetensors` holds at the
pinned commit, by name, dtype and shape — read from the file's header alone. The package's network
built on PyTorch's meta device must name exactly those, each of that shape, so the server's strict
fill leaves nothing out and takes nothing it does not use. Skipped where PyTorch or the package is
not installed — the pool's own environment holds neither; run it in an engine's environment that
holds both. The fixture's own shape is checked everywhere.
"""

from __future__ import annotations

import json
import pathlib
import types

import pytest
from gpm_agent import pytorch_server

TENSORS = json.loads((pathlib.Path(__file__).parent / "fixtures/birefnet_tensors.json").read_text())["tensors"]


def test_the_fixture_is_the_published_files_whole_list():
    assert len(TENSORS) == 754
    assert sum(1 for dtype, _ in TENSORS.values() if dtype == "F16") == 687
    assert {name.rsplit(".", 1)[1] for name, (dtype, _) in TENSORS.items() if dtype == "I64"} == {
        "relative_position_index", "num_batches_tracked"}


def the_package():
    torch = pytest.importorskip("torch")
    return torch, pytest.importorskip("birefnet_torch")


def test_the_packages_network_names_every_published_tensor_and_no_other_each_of_its_shape():
    torch, birefnet_torch = the_package()
    own = birefnet_torch.build(device="meta").state_dict()
    assert sorted(own) == sorted(TENSORS), (sorted(set(TENSORS) - set(own))[:5], sorted(set(own) - set(TENSORS))[:5])
    for name, (dtype, shape) in TENSORS.items():
        assert list(own[name].shape) == shape, name
        assert (own[name].dtype == torch.int64) == (dtype == "I64"), name
    assert birefnet_torch.INPUT_SIZE == pytorch_server.CUTOUT_SIZE


def test_the_server_loads_the_packages_network_and_cuts_a_picture_out(tmp_path):
    torch, birefnet_torch = the_package()
    from PIL import Image
    from safetensors.torch import save_file

    torch.manual_seed(0)
    network = birefnet_torch.build()
    save_file({k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in network.state_dict().items()},
              str(tmp_path / "model.safetensors"))
    del network
    cutter = pytorch_server.load_birefnet({"path": str(tmp_path)}, types.SimpleNamespace(device="cpu"))
    assert cutter.package is birefnet_torch and not cutter.network.training
    answer = pytorch_server.cut_out(cutter, {"image": Image.new("RGB", (64, 48), (10, 120, 200)), "output": "mask"},
                                    None, lambda *a: None)
    assert (answer["width"], answer["height"], answer["output"]) == (64, 48, "mask")
