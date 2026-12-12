"""The network GPM's server carries for RE-USE (D360), run in plain PyTorch on the processor.

Skipped where PyTorch is not installed (the pool's own environment holds none); run it in an
engine's environment. Tiny random weights, no download: the scan is held to its own definition —
mamba-ssm's `selective_scan_ref`, written out step by step here — and the windows of a long
recording to RE-USE's long-file loop, transcribed.
"""

from __future__ import annotations

import math
import types

import pytest
from gpm_agent import pytorch_server

torch = pytest.importorskip("torch")

TINY = {"hid_feature": 8, "num_tfmamba": 1, "d_state": 4, "d_conv": 4, "expand": 2, "input_channel": 2,
        "output_channel": 1, "inner_mamba_nlayer": 1}
STFT = {"sampling_rate": 8000, "n_fft": 320, "hop_size": 40, "win_size": 320}


def scan_by_its_definition(u, delta, a, b, c, d, z, bias):
    """`selective_scan_ref`'s recurrence, one sequence, one channel and one step at a time."""
    delta = torch.nn.functional.softplus(delta + bias[None, :, None])
    batch, dim, length = u.shape
    y = torch.zeros_like(u)
    for row in range(batch):
        for channel in range(dim):
            state = torch.zeros(a.shape[1], dtype=u.dtype)
            for t in range(length):
                step = delta[row, channel, t]
                state = torch.exp(step * a[channel]) * state + step * b[row, :, t] * u[row, channel, t]
                y[row, channel, t] = (state * c[row, :, t]).sum() + d[channel] * u[row, channel, t]
    return y * torch.nn.functional.silu(z)


def network(seed=0):
    torch.manual_seed(seed)
    made = pytorch_server._semamba(torch)(TINY).float().eval()
    with torch.no_grad():
        for parameter in made.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    return made


def test_the_scan_is_its_definition():
    torch.manual_seed(1)
    batch, dim, length, n = 3, 5, 17, 4
    u, delta, z = (torch.randn(batch, dim, length) for _ in range(3))
    a = -torch.exp(torch.randn(dim, n))
    b, c = torch.randn(batch, n, length), torch.randn(batch, n, length)
    d, bias = torch.randn(dim), torch.randn(dim) * 0.1
    got = pytorch_server.selective_scan(torch, u, delta, a, b, c, d, z, bias)
    assert torch.allclose(got, scan_by_its_definition(u, delta, a, b, c, d, z, bias), atol=1e-5)


def test_a_mamba_block_is_mamba_ssms_own_slow_path():
    """mamba-ssm's `Mamba.forward` without its kernels: its projection, its convolution as a module,
    Δ, B and C from its input, the scan by its definition, its output projection."""
    block = network().TSMamba[0].time_mamba.forward_blocks
    hidden = torch.randn(3, 9, TINY["hid_feature"])
    functional = torch.nn.functional
    with torch.no_grad():
        x, z = block.in_proj(hidden).transpose(1, 2).chunk(2, dim=1)
        x = functional.silu(block.conv1d(x)[..., :9])
        delta, b, c = torch.split(block.x_proj(x.transpose(1, 2)), [block.rank, block.state, block.state], dim=-1)
        delta = (block.dt_proj.weight @ delta.transpose(1, 2))
        y = scan_by_its_definition(x, delta, -torch.exp(block.A_log), b.transpose(1, 2), c.transpose(1, 2), block.D,
                                   z, block.dt_proj.bias)
        assert torch.allclose(block(hidden), block.out_proj(y.transpose(1, 2)), atol=1e-5)


def test_a_mamba_block_run_a_slice_of_rows_at_a_time_is_the_same(monkeypatch):
    block = network().TSMamba[0].time_mamba.forward_blocks
    hidden = torch.randn(7, 11, TINY["hid_feature"])
    with torch.no_grad():
        whole = block(hidden)
        monkeypatch.setattr(pytorch_server, "MAMBA_ELEMENTS", 11 * block.inner * 2)
        sliced = block(hidden)
    assert torch.allclose(whole, sliced, atol=1e-6)


def test_the_networks_names_are_reuses_so_its_weights_load_by_name():
    names = set(network().state_dict())
    for name in ("dense_encoder.dense_conv_1.0.weight", "dense_encoder.dense_block.dense_block.3.0.weight",
                 "TSMamba.0.time_mamba.forward_blocks.A_log", "TSMamba.0.freq_mamba.backward_blocks.dt_proj.bias",
                 "TSMamba.0.time_mamba.output_proj.weight", "TSMamba.0.freq_mamba.norm.weight",
                 "mask_decoder.final_conv.weight", "phase_decoder.phase_conv_r.weight",
                 "phase_decoder.up_conv2.0.conv.weight"):
        assert name in names, name


def enhancer():
    return pytorch_server.Enhancer(network(), STFT, torch, "cpu", marks=False)


def noisy(seconds, rate):
    torch.manual_seed(2)
    t = torch.arange(int(seconds * rate)) / rate
    return (0.3 * torch.sin(2 * math.pi * 220 * t) + 0.05 * torch.randn_like(t)).numpy()


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100])
def test_a_short_recording_comes_back_its_own_length_at_any_rate(rate):
    out = enhancer().clean(noisy(0.7, rate), rate, lambda: None)
    assert out.shape == (int(0.7 * rate),) and torch.isfinite(torch.as_tensor(out)).all()


def test_a_long_recording_is_cleaned_in_windows_joined_as_reuses_long_file_loop_joins_them():
    cleaning = enhancer()
    samples = noisy(12.3, 8_000)
    step = lambda: None  # noqa: E731
    got = cleaning.clean(samples, 8_000, step)
    # inference_chunk.py's loop, transcribed: 5 s windows, half a window apart, the last one the
    # recording's last 5 s; each weighted by a Hann window clamped at 1e-7, the sum divided by theirs.
    held = torch.as_tensor(samples)
    chunk, hop = 40_000, 20_000
    window = torch.clamp(torch.hann_window(chunk), min=1e-7)
    total, weights = torch.zeros_like(held), torch.zeros_like(held)
    count = max(1, math.ceil((held.shape[0] - chunk) / hop) + 1)
    for i in range(count):
        start = i * hop if i < count - 1 else held.shape[0] - chunk
        total[start:start + chunk] += cleaning._one(held[start:start + chunk], 8_000, step) * window
        weights[start:start + chunk] += window
    assert got.shape == samples.shape and count == 4
    assert torch.allclose(torch.as_tensor(got), total / weights, atol=1e-6)


def test_the_loader_refuses_weights_that_are_not_the_networks(tmp_path):
    import json

    from safetensors.torch import save_file

    config = {"model_cfg": {**TINY, "compress_factor": "relu_log1p", "nonlinear": "None", "mapping": True},
              "stft_cfg": {**STFT, "sfi": True}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = {k: v.contiguous() for k, v in network().state_dict().items()}
    save_file(weights, str(tmp_path / "model.safetensors"))
    runtime = types.SimpleNamespace(device="cpu")
    loaded = pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, runtime)
    assert loaded.clean(noisy(0.6, 16_000), 16_000, lambda: None).shape == (9_600,)
    save_file({**weights, "extra.weight": torch.zeros(1)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(pytorch_server.ModelFault):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, runtime)
