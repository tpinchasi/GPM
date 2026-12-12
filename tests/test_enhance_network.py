"""The server's enhancement build with its network's real package, `semamba-torch` (D360,
DPH-SEMAMBA-OUT), on the processor: tiny random weights, no download.

Skipped where PyTorch or the package is not installed — the pool's own environment holds neither;
run it in an engine's environment that holds both. The network's own code (its scan held to
mamba-ssm's definition, its names, RE-USE's long-file loop) is tested in the package's repository.
"""

from __future__ import annotations

import json
import math
import types

import pytest
from gpm_agent import pytorch_server

torch = pytest.importorskip("torch")
semamba_torch = pytest.importorskip("semamba_torch")

TINY = {"hid_feature": 8, "num_tfmamba": 1, "d_state": 4, "d_conv": 4, "expand": 2, "input_channel": 2,
        "output_channel": 1, "inner_mamba_nlayer": 1}
CONFIG = {"model_cfg": {**TINY, "compress_factor": "relu_log1p", "nonlinear": "None", "mapping": True},
          "stft_cfg": {"sampling_rate": 8000, "n_fft": 320, "hop_size": 40, "win_size": 320, "sfi": True}}
RUNTIME = types.SimpleNamespace(device="cpu")


def a_build(folder, extra=None):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    network = semamba_torch.build_from_config(CONFIG)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    (folder / "config.json").write_text(json.dumps(CONFIG))
    save_file({**{k: v.contiguous() for k, v in network.state_dict().items()}, **(extra or {})},
              str(folder / "model.safetensors"))
    return network.eval()


def noisy(seconds, rate):
    torch.manual_seed(2)
    t = torch.arange(int(seconds * rate)) / rate
    return (0.3 * torch.sin(2 * math.pi * 220 * t) + 0.05 * torch.randn_like(t)).numpy()


def test_the_server_loads_the_packages_network_and_cleans_as_the_package_does(tmp_path):
    network = a_build(tmp_path)
    loaded = pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, RUNTIME)
    assert loaded.package is semamba_torch and not loaded.network.training
    samples = noisy(11.0, 16_000)
    got = loaded.clean(samples, 16_000, lambda: None)
    want = semamba_torch.enhance(network, samples, 16_000,
                                 max_window_samples=pytorch_server.ENHANCE_WINDOW_SAMPLES).numpy()
    assert got.shape == samples.shape and (got == want).all()
    assert loaded.window_s is not None, "a whole window of 80,000 samples was timed"


def test_the_server_refuses_weights_that_are_not_the_networks(tmp_path):
    a_build(tmp_path, extra={"extra.weight": torch.zeros(1)})
    with pytest.raises(pytorch_server.ModelFault, match="the model does not have"):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, RUNTIME)


def test_a_configuration_the_package_does_not_build_is_the_builds_fault(tmp_path):
    a_build(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**CONFIG, "model_cfg": {**CONFIG["model_cfg"], "d_conv": 9}}))
    with pytest.raises(pytorch_server.ModelFault, match="config.json: d_conv is outside"):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, RUNTIME)
