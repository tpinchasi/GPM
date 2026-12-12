"""A recording made better on the `pytorch` engine's server (S29 (c): D358, D359, DPH-SEMAMBA-OUT).

No PyTorch, no model, no network: the build's network is a stand-in that answers a known transform
of what it is handed — half of each sample — at its own rate and length, and its package
(`semamba-torch`, which carries the network's code outside GPM) a stand-in module; `soundfile` is
`fakes.speech`'s. The server with the real package is held, where PyTorch and it are installed, by
`test_enhance_network`; the network itself by the package's own tests.
"""

from __future__ import annotations

import base64
import io
import json
import math
import pathlib
import sys
import threading
import types
import wave

import httpx
import numpy
import pytest
from fakes.speech import Mark, Runtime, speech_entry, stand_in_soundfile
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_server import BadInput, Server

GB = 10**9
TASK = "enhance-audio"
SHAPE = pytorch_builds.tasks()[TASK]["enhancements"]["inputs"]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def reuse_windows(frames, rate, *, window_s=5.0, max_window_samples=None, hop_share=0.5):
    """The package's windows, as RE-USE's long-file loop places them."""
    window = int(window_s * rate) if max_window_samples is None else min(int(window_s * rate), max_window_samples)
    if frames <= window:
        return [(0, frames)]
    hop = int(hop_share * window)
    count = max(1, math.ceil((frames - window) / hop) + 1)
    return [(i * hop if i < count - 1 else frames - window, window) for i in range(count)]


class Network:
    """An enhancement build, loaded: it halves each sample it is handed, and keeps what it was given."""

    def __init__(self, marks=False):
        self.calls: list[dict] = []
        self.marks = marks
        self.watermark = Mark() if marks else None

    def windows(self, frames, rate):
        return reuse_windows(frames, rate, max_window_samples=pytorch_server.ENHANCE_WINDOW_SAMPLES)

    def clean(self, samples, rate, step):
        step()
        self.calls.append({"samples": numpy.asarray(samples).copy(), "rate": rate})
        return numpy.asarray(samples, dtype="float32") * 0.5


def wav(seconds=2.0, rate=16_000, channels=2):
    """A recording whose channels are told apart: a rise on the left, a fall on the right."""
    count = int(seconds * rate)
    left = numpy.linspace(-0.5, 0.5, count)
    samples = (numpy.stack([left, -left * 0.5][:channels], axis=1) * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(samples.tobytes())
    return out.getvalue()


def b64(data):
    return base64.b64encode(data).decode()


def enhance_entry(**extra):
    """An enhancement build's plan entry as the agent writes it (D359)."""
    task = pytorch_builds.tasks()[TASK]
    entry = {"path": "/models/cleaner", "task": TASK, "dtype": "float32", "variant": None, "pipeline": "SEMamba",
             "classes": {"pipelines": ["SEMamba"]}, "reference_pictures": False, "memory_bytes": 1 * GB,
             "pinned": True, "enhancements": task["enhancements"]["inputs"],
             "deadline_s": task["enhancements"]["deadline_s"], "marks": False, **extra}
    return {k: v for k, v in entry.items() if v is not None or k == "variant"}


def a_server(loaded, marks=False):
    def load(entry, runtime):
        network = Network(marks=marks)
        loaded.append(network)
        return network

    return Server(None, runtime=Runtime(), loader=load, available=lambda: 40 * GB, total=lambda: 48 * GB,
                  settle_s=0.0)


def planned(made_server, **entry):
    made_server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"cleaner": enhance_entry(**entry)}}).encode())


@pytest.fixture(autouse=True)
def written(monkeypatch):
    return stand_in_soundfile(monkeypatch)


def frames_of(answer):
    with wave.open(io.BytesIO(base64.b64decode(answer["audio"]))) as reader:
        raw = reader.readframes(reader.getnframes())
        return reader.getnchannels(), reader.getframerate(), numpy.frombuffer(raw, dtype="<i2") / 32767


# --- the runner, through the server ---


def test_a_two_channel_recording_is_mixed_to_one_cleaned_and_answered_in_one(written):
    loaded = []
    server = a_server(loaded)
    planned(server)
    assert server.builds["cleaner"].loaded and not server.builds["cleaner"].fault
    assert loaded[0].calls[0]["rate"] == 16_000 and not loaded[0].calls[0]["samples"].any(), "warmed up on silence"
    out = server.predict("cleaner", {"audio": b64(wav(2.0, 22_050, 2))}, lambda: False, enhance=True)
    handed = loaded[0].calls[-1]
    assert handed["rate"] == 22_050 and handed["samples"].ndim == 1, "one channel, at the recording's own rate"
    left = numpy.linspace(-0.5, 0.5, 2 * 22_050)
    assert numpy.allclose(handed["samples"], (left - left * 0.5) / 2, atol=1e-3), "the two channels' mean"
    assert out["format"] == "wav" and out["channels"] == 1 and out["channels_in"] == 2
    assert out["audio_seconds"] == 2.0 and out["sample_rate"] == 22_050 and out["watermarked"] is False
    channels, rate, samples = frames_of(out)
    assert (channels, rate, len(samples)) == (1, 22_050, 2 * 22_050)
    assert numpy.allclose(samples, handed["samples"] * 0.5, atol=1e-3), "what the network answered, unmarked"


def test_a_one_channel_recording_is_handed_as_it_is():
    loaded = []
    server = a_server(loaded)
    planned(server)
    out = server.predict("cleaner", {"audio": b64(wav(1.0, 8_000, 1))}, lambda: False, enhance=True)
    assert numpy.allclose(loaded[0].calls[-1]["samples"], numpy.linspace(-0.5, 0.5, 8_000), atol=1e-3)
    assert out["channels_in"] == 1 and out["channels"] == 1


def test_a_network_that_resynthesises_marks_its_every_answer_and_a_denoiser_does_not():
    loaded = []
    server = a_server(loaded, marks=True)
    planned(server, marks=True)
    out = server.predict("cleaner", {"audio": b64(wav(1.0, 16_000, 1))}, lambda: False, enhance=True)
    assert out["watermarked"] is True and loaded[0].watermark.marked == 2, "the warm-up's and the request's"
    _, _, samples = frames_of(out)
    assert numpy.allclose(samples, numpy.clip(loaded[0].calls[-1]["samples"] * 0.5 + 0.25, -1, 1), atol=1e-3)


def test_a_build_that_resynthesises_is_never_loaded_without_its_watermark():
    with pytest.raises(pytorch_server.ModelFault, match="watermark"):
        pytorch_server.Enhancer(object(), StandInPackage(), "cpu", marks=True, watermark=None)


@pytest.mark.parametrize(("kind", "media"), [("flac", ("FLAC", "PCM_16", 16_000)),
                                             ("mp3", ("MP3", "MPEG_LAYER_III", 16_000)),
                                             ("opus", ("OGG", "OPUS", 48_000))])
def test_each_format_is_written_in_one_channel(written, monkeypatch, kind, media):
    monkeypatch.setattr(pytorch_server, "resample",
                        lambda samples, rate, to: numpy.zeros(len(samples) * to // rate, dtype="float32"))
    server = a_server([])
    planned(server)
    out = server.predict("cleaner", {"audio": b64(wav(1.0, 16_000, 2)), "format": kind}, lambda: False,
                         enhance=True)
    assert written[-1] == (*media, media[2]) and out["sample_rate"] == media[2] and out["channels"] == 1


def test_an_mp3_asked_of_a_rate_mp3_does_not_hold_is_written_at_48_khz(written, monkeypatch):
    asked = []

    def resample(samples, rate, to):
        asked.append((rate, to))
        return numpy.zeros(len(samples) * to // rate, dtype="float32")

    monkeypatch.setattr(pytorch_server, "resample", resample)
    server = a_server([])
    planned(server)
    out = server.predict("cleaner", {"audio": b64(wav(1.0, 37_000, 1)), "format": "mp3"}, lambda: False, enhance=True)
    assert asked == [(37_000, 48_000)] and out["sample_rate"] == 48_000 and out["audio_seconds"] == 1.0
    assert written[-1][:3] == ("MP3", "MPEG_LAYER_III", 48_000)


def test_a_recording_is_cleaned_until_its_caller_goes():
    server = a_server([])
    planned(server)
    gone = iter([False, False, True, True, True, True])
    with pytest.raises(pytorch_server.Cancelled):
        server.predict("cleaner", {"audio": b64(wav(1.0))}, lambda: next(gone, True), enhance=True)


def test_a_recording_that_could_not_be_cleaned_by_its_deadline_is_refused_before_it_starts():
    loaded = []
    server = a_server(loaded)
    planned(server)
    loaded[0].window_s = 400.0  # a whole window took this long here: two windows are past 600 s
    before = len(loaded[0].calls)
    with pytest.raises(BadInput, match="past the .* s its deadline leaves"):
        server.predict("cleaner", {"audio": b64(wav(7.0, 16_000, 1))}, lambda: False, enhance=True)
    assert len(loaded[0].calls) == before, "never started"
    out = server.predict("cleaner", {"audio": b64(wav(4.0, 16_000, 1))}, lambda: False, enhance=True)
    assert out["audio_seconds"] == 4.0, "one window, 400 s × 64,000 / 80,000: within it"


def test_what_cleaning_holds_beside_the_build_is_its_recording_decoded_and_three_copies():
    track = pytorch_server.checked_inputs({"audio": b64(wav(2.0, 48_000, 2))}, SHAPE, enhancing=True)["audio"]
    assert pytorch_server.enhance_beside(track) == track.decoded_bytes + 3 * (96_000 + 2304) * 4


# --- the path and the shape: refused before the build is loaded ---


@pytest.mark.parametrize("inputs", [{"audio": b64(wav(1.0))}, {"prompt": "x"}])
def test_predict_is_refused_for_an_enhancement_build_whatever_it_is_sent(inputs):
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match="/v1/predict is refused for it"):
        server.predict("cleaner", inputs, lambda: False)
    with pytest.raises(BadInput, match="cleans no recording|refused for it"):
        server.predict("cleaner", inputs, lambda: False, sound=True)
    assert loaded == [], "refused before the build is loaded"


@pytest.mark.parametrize(("inputs", "said"), [
    ({}, "audio"), ({"audio": "not base64!"}, "audio"), ({"audio": b64(b"OggS" + b"\0" * 64)}, "audio"),
    ({"audio": b64(wav(0.25))}, "audio"), ({"audio": b64(wav(1.0)), "format": "pcm"}, "format"),
    ({"audio": b64(wav(1.0)), "prompt": "louder"}, "prompt"), ({"audio": 7}, "audio"),
])
def test_an_enhancement_is_held_to_its_shape_before_its_build_is_loaded(inputs, said):
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match=said):
        server.predict("cleaner", inputs, lambda: False, enhance=True)
    assert loaded == []


def test_a_build_of_another_task_is_never_asked_on_the_enhancement_path():
    server = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                    total=lambda: 48 * GB)
    server.apply_plan(json.dumps({"builds": {"speaker": {**speech_entry(), "pinned": False}}}).encode())
    with pytest.raises(BadInput, match="cleans no recording"):
        server.predict("speaker", {"audio": b64(wav(1.0))}, lambda: False, enhance=True)


def test_a_recording_is_read_only_on_the_enhancement_path():
    with pytest.raises(pytorch_server.ModelFault, match="only the enhancement path reads"):
        pytorch_server.checked_inputs({"audio": b64(wav(1.0))}, SHAPE)
    read = pytorch_server.checked_inputs({"audio": b64(wav(1.0))}, SHAPE, enhancing=True)
    assert read["audio"].kind == "wav" and read["audio"].channels == 2


@pytest.mark.parametrize("change", [
    {"pipeline": "DeepFilterNet"}, {"dtype": "float16"}, {"variant": "fp16"}, {"turns": ["text_encoder"]},
    {"quantized": "int8"}, {"inputs": SHAPE}, {"enhancements": None}, {"enhancements": {}}, {"marks": "yes"},
    {"classes": {"pipelines": ["Other"]}},
])
def test_a_plan_entry_that_is_not_an_enhancement_builds_whole_shape_is_refused(change):
    server = a_server([])
    planned(server, **change)
    assert server.builds["cleaner"].fault and not server.builds["cleaner"].loaded


def test_only_an_enhancement_build_names_an_enhancement_shape_or_a_mark():
    for extra in ({"enhancements": SHAPE}, {"marks": False}):
        server = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                        total=lambda: 48 * GB)
        server.apply_plan(json.dumps({"builds": {"speaker": {**speech_entry(), **extra}}}).encode())
        assert "only an enhancement build" in server.builds["speaker"].fault


def test_the_http_server_answers_on_its_own_path_and_refuses_predict_and_progress():
    server = a_server([])
    planned(server)
    http = pytorch_server.serve(server, 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{http.server_address[1]}"
        said = httpx.post(f"{url}/v1/enhance", json={"model": "cleaner", "inputs": {"audio": b64(wav(1.0))}})
        assert said.status_code == 200 and said.json()["outputs"]["channels"] == 1, said.text
        refused = httpx.post(f"{url}/v1/predict", json={"model": "cleaner", "inputs": {"audio": b64(wav(1.0))}})
        assert refused.status_code == 400 and "refused for it" in refused.json()["error"]["message"]
        streamed = httpx.post(f"{url}/v1/enhance", json={"model": "cleaner", "inputs": {"audio": b64(wav(1.0))},
                                                         "progress": True})
        assert streamed.status_code == 400 and "answers whole" in streamed.json()["error"]["message"]
    finally:
        http.shutdown()
        http.server_close()


# --- the network's package (DPH-SEMAMBA-OUT): GPM carries none of its code ---


class Cleaned(list):
    """A cleaned window as the package answers it: a tensor, here a list that says it as an array."""

    def numpy(self):
        return numpy.asarray(self, dtype="float32")


class StandInPackage(types.ModuleType):
    """`semamba_torch` as the server calls it: it records what it is asked, halves what it cleans,
    calls `check` once a window and `on_window` with each window's length."""

    class ConfigError(ValueError):
        pass

    def __init__(self, name="stand_in_semamba", took=2.5):
        super().__init__(name)
        import importlib.machinery

        self.__spec__ = importlib.machinery.ModuleSpec(name, None)
        self.asked: list[tuple] = []
        self.took = took

    def windows(self, frames, rate, *, max_window_samples=None):
        self.asked.append(("windows", frames, rate, max_window_samples))
        return reuse_windows(frames, rate, max_window_samples=max_window_samples)

    def enhance(self, network, samples, rate, device, *, max_window_samples=None, check=None, on_window=None):
        self.asked.append(("enhance", network, rate, device, max_window_samples))
        held = numpy.asarray(samples, dtype="float32")
        for _, length in reuse_windows(len(held), rate, max_window_samples=max_window_samples):
            check()
            on_window(length, self.took)
        return Cleaned(held * 0.5)

    def read_config(self, config):
        if config.get("model_cfg", {}).get("hid_feature") != 8:
            raise self.ConfigError("hid_feature is outside what this package builds")
        return {"model": config["model_cfg"], "stft": config["stft_cfg"]}


def test_the_server_cleans_by_the_package_with_its_own_window_cap_and_times_a_whole_window():
    package = StandInPackage()
    enhancer = pytorch_server.Enhancer("the network", package, "mps", marks=False)
    steps = []
    out = enhancer.clean(numpy.ones(16_000 * 2), 16_000, lambda: steps.append(1))
    assert numpy.allclose(out, 0.5) and steps == [1], "one window: the package's check is the server's step"
    assert package.asked[-1] == ("enhance", "the network", 16_000, "mps", pytorch_server.ENHANCE_WINDOW_SAMPLES)
    assert enhancer.window_s is None, "a window shorter than a whole one is not timed"
    enhancer.clean(numpy.ones(48_000 * 4), 48_000, lambda: None)
    assert enhancer.window_s == 2.5, "a whole window of ENHANCE_WINDOW_SAMPLES is"
    assert enhancer.windows(48_000 * 10, 48_000)[-1] == (48_000 * 10 - 80_000, 80_000)
    assert package.asked[-1] == ("windows", 480_000, 48_000, pytorch_server.ENHANCE_WINDOW_SAMPLES)


def test_a_network_whose_package_this_engine_does_not_hold_is_refused_by_name(monkeypatch, tmp_path):
    monkeypatch.setitem(pytorch_server.ENHANCE_NETWORKS, "SEMamba", ("semamba-torch", "no_such_package_here"))
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(pytorch_server.ModelFault, match="package semamba-torch, which this engine's Python does not"):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, types.SimpleNamespace(device="cpu"))


def test_a_configuration_the_package_refuses_is_the_builds_fault_before_torch_is_imported(monkeypatch, tmp_path):
    package = StandInPackage()
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(pytorch_server.ENHANCE_NETWORKS, "SEMamba", ("semamba-torch", package.__name__))
    (tmp_path / "config.json").write_text(json.dumps({"model_cfg": {"hid_feature": 4}, "stft_cfg": {}}))
    with pytest.raises(pytorch_server.ModelFault, match="config.json: hid_feature is outside"):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, types.SimpleNamespace(device="cpu"))
    (tmp_path / "config.json").write_text(json.dumps({"model_cfg": {"hid_feature": 8}, "stft_cfg": {}}))
    with pytest.raises(pytorch_server.ModelFault, match="no model.safetensors"):
        pytorch_server.load_semamba({"path": str(tmp_path), "marks": False}, types.SimpleNamespace(device="cpu"))


def test_each_network_the_task_names_comes_from_the_package_the_server_imports_it_from():
    networks = pytorch_builds.tasks()[TASK]["networks"]
    assert {name: (n["package"], n["module"]) for name, n in networks.items()} == pytorch_server.ENHANCE_NETWORKS
    assert set(pytorch_server.ENHANCE_LOADERS) == set(networks)


def test_gpm_carries_no_networks_code_and_no_licence_of_one():
    """The owner's rule (DPH-SEMAMBA-OUT): a model's network code lives outside GPM."""
    source = (ROOT / "agent/src/gpm_agent/pytorch_server.py").read_text()
    for carried in ("class SEMamba", "def selective_scan", "class Mamba", "OPENMDW_1_1", "OpenMDW License"):
        assert carried not in source, carried
    assert "OpenMDW" not in (ROOT / "NOTICE").read_text()
