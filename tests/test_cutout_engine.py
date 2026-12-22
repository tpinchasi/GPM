"""A picture's foreground cut out on the `pytorch` engine's server (D386).

No PyTorch, no weights: the build's network is a stand-in whose mask is the left half of whatever
picture it is handed, and its package (`birefnet-torch`, which carries the network's code outside
GPM) a stand-in module. The pictures are real, read by Pillow as the server reads them. The server
with the real package, and the package's network against its published weights' names and shapes,
are held by `test_cutout_network` where PyTorch and the package are installed.
"""

from __future__ import annotations

import base64
import io
import json
import pathlib
import types

import httpx
import pytest
from fakes.serving import serve_in_thread
from fakes.speech import Runtime, speech_entry
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_server import BadInput, Server
from PIL import Image

GB = 10**9
TASK = "image-matting"
SHAPE = pytorch_builds.tasks()[TASK]["cutouts"]["inputs"]
ROOT = pathlib.Path(__file__).resolve().parents[1]


class Network:
    """A cutout build, loaded: its mask is the left half of the picture, and it keeps what it was given."""

    def __init__(self):
        self.seen: list[tuple[int, int]] = []

    def mask(self, picture, step):
        step()
        self.seen.append(picture.size)
        mask = Image.new("L", picture.size, 0)
        mask.paste(255, (0, 0, picture.width // 2, picture.height))
        return mask


def picture(width=40, height=30, *, format="PNG", mode="RGB", colour=(200, 30, 10), **save):
    made = Image.new(mode, (width, height), colour if mode != "RGBA" else (*colour, 0))
    out = io.BytesIO()
    made.save(out, format=format, **save)
    return out.getvalue()


def b64(data):
    return base64.b64encode(data).decode()


def cutout_entry(**extra):
    """A cutout build's plan entry as the agent writes it (D386)."""
    task = pytorch_builds.tasks()[TASK]
    entry = {"path": "/models/cutter", "task": TASK, "dtype": "float32", "variant": None, "pipeline": "BiRefNet",
             "classes": {"pipelines": ["BiRefNet"]}, "reference_pictures": False, "memory_bytes": 1 * GB,
             "pinned": True, "cutouts": task["cutouts"]["inputs"], "deadline_s": task["cutouts"]["deadline_s"],
             **extra}
    return {k: v for k, v in entry.items() if v is not None or k == "variant"}


def a_server(loaded):
    def load(entry, runtime):
        network = Network()
        loaded.append(network)
        return network

    return Server(None, runtime=Runtime(), loader=load, available=lambda: 40 * GB, total=lambda: 48 * GB,
                  settle_s=0.0)


def planned(made_server, **entry):
    made_server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"cutter": cutout_entry(**entry)}}).encode())


def png_of(answer):
    assert answer["format"] == "png"
    return Image.open(io.BytesIO(base64.b64decode(answer["image"])), formats=["PNG"])


# --- the runner, through the server ---


def test_a_picture_is_answered_at_its_own_size_with_the_mask_as_its_alpha():
    loaded = []
    server = a_server(loaded)
    planned(server)
    assert server.builds["cutter"].loaded and not server.builds["cutter"].fault
    assert loaded[0].seen == [(1024, 1024)], "warmed up on a picture of the network's own size"
    out = server.predict("cutter", {"image": b64(picture(40, 30))}, lambda: False, cutout=True)
    assert (out["output"], out["width"], out["height"]) == ("rgba", 40, 30)
    made = png_of(out)
    assert made.mode == "RGBA" and made.size == (40, 30)
    assert made.getpixel((5, 5)) == (200, 30, 10, 255) and made.getpixel((35, 5)) == (200, 30, 10, 0)
    assert loaded[0].seen[-1] == (40, 30), "handed at its own size"


def test_the_mask_alone_is_one_8_bit_channel_at_the_pictures_size():
    server = a_server([])
    planned(server)
    out = server.predict("cutter", {"image": b64(picture(41, 33, format="JPEG")), "output": "mask"}, lambda: False,
                         cutout=True)
    made = png_of(out)
    assert out["output"] == "mask" and made.mode == "L" and made.size == (41, 33)
    assert made.getpixel((2, 2)) == 255 and made.getpixel((40, 2)) == 0


def test_a_picture_is_turned_as_its_camera_says():
    server = a_server([])
    planned(server)
    exif = Image.Exif()
    exif[0x0112] = 6  # turned a quarter: its width and height trade places
    out = server.predict("cutter", {"image": b64(picture(40, 20, format="JPEG", exif=exif.tobytes()))},
                         lambda: False, cutout=True)
    assert (out["width"], out["height"]) == (20, 40) and png_of(out).size == (20, 40)


def test_a_transparent_picture_is_laid_on_white_before_it_is_cut_out():
    server = a_server([])
    planned(server)
    out = server.predict("cutter", {"image": b64(picture(20, 20, mode="RGBA", format="WEBP", lossless=True))},
                         lambda: False, cutout=True)
    assert png_of(out).getpixel((2, 2)) == (255, 255, 255, 255)


def grey(mode, values, *, format="PNG"):
    """A one-channel picture deeper than 8 bits, its pixels `values` across one row."""
    made = Image.new(mode, (len(values), 1))
    made.putdata(values)
    out = io.BytesIO()
    made.save(out, format=format)
    return out.getvalue()


@pytest.mark.parametrize("mode", ["I;16", "I;16B"])
def test_a_16_bit_greyscale_picture_is_scaled_to_8_bits_not_clipped_white(mode):
    sent = grey(mode, [0, 16384, 32768, 65535])
    assert Image.open(io.BytesIO(sent)).mode in pytorch_server.DEEP_GREY, "a deep picture as Pillow reads it"
    read = pytorch_server.checked_inputs({"image": b64(sent)}, SHAPE, cutting=True)["image"]
    assert read.mode == "RGB"
    assert [read.getpixel((x, 0))[0] for x in range(4)] == [0, 64, 128, 255]


@pytest.mark.parametrize(("mode", "values", "expected"), [
    ("I", [0, 100, 255], [0, 100, 255]),             # a 32-bit picture of 8-bit values keeps them
    ("I", [0, 1 << 20, 1 << 21], [0, 128, 255]),     # past 16 bits: from its brightest value
    ("F", [0.0, 0.5, 1.0], [0, 128, 255]),           # floating point in 0–1
    ("F", [0.0, 1000.0, 2000.0], [0, 4, 8]),         # past 1: by 16 bits, as an integer one
])
def test_a_deeper_picture_is_scaled_by_what_its_values_fit(mode, values, expected):
    made = Image.new(mode, (len(values), 1))
    made.putdata(values)
    scaled = pytorch_server.eight_bit_grey(made)
    assert scaled.mode == "L" and [scaled.getpixel((x, 0)) for x in range(len(values))] == expected


def test_what_cutting_holds_beside_the_build_is_the_picture_at_its_own_size_and_the_networks_input():
    sent = b64(picture(100, 50))
    read = pytorch_server.checked_inputs({"image": sent}, SHAPE, cutting=True)["image"]
    assert read.size == (100, 50)
    assert pytorch_server.CUTOUT_BYTES_A_PIXEL == 28
    assert pytorch_server.cutout_beside(read) == 100 * 50 * 28 + 1024 * 1024 * 3 * 5
    assert (pytorch_server.cutout_beside(read, len(sent))
            == 100 * 50 * 28 + len(sent) + len(sent) * 3 // 4 + 1024 * 1024 * 3 * 5), "the body it came in too"


# --- the path and the shape: refused before the build is loaded ---


def test_predict_is_refused_for_a_cutout_build_whatever_it_is_sent():
    inputs = {"image": b64(picture())}
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match="/v1/predict is refused for it"):
        server.predict("cutter", inputs, lambda: False)
    with pytest.raises(BadInput, match="cuts out no picture|refused for it"):
        server.predict("cutter", inputs, lambda: False, enhance=True)
    assert loaded == [], "refused before the build is loaded"


def gif():
    out = io.BytesIO()
    Image.new("RGB", (10, 10)).save(out, format="GIF")
    return out.getvalue()


@pytest.mark.parametrize(("inputs", "said"), [
    ({}, "image"), ({"image": "not base64!"}, "image"), ({"image": b64(b"\x89PNG\r\n\x1a\n" + b"\0" * 40)}, "image"),
    ({"image": b64(gif())}, "PNG, JPEG or WebP"), ({"image": b64(picture(90, 10))}, "times as long"),
    ({"image": b64(picture()), "output": "alpha"}, "output"), ({"image": b64(picture()), "prompt": "a cat"}, "prompt"),
    ({"image": 7}, "image"),
])
def test_a_cutout_is_held_to_its_shape_before_its_build_is_loaded(inputs, said):
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match=said):
        server.predict("cutter", inputs, lambda: False, cutout=True)
    assert loaded == []


def test_a_picture_past_its_pixels_is_refused_by_its_header_before_it_is_decoded():
    shape = {**SHAPE, "image": {**SHAPE["image"], "max_pixels": 1000}}
    with pytest.raises(BadInput, match="at most 1,000 pixels"):
        pytorch_server.checked_inputs({"image": b64(picture(40, 30))}, shape, cutting=True)


def test_a_build_of_another_task_is_never_asked_on_the_cutout_path():
    server = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                    total=lambda: 48 * GB)
    server.apply_plan(json.dumps({"builds": {"speaker": {**speech_entry(), "pinned": False}}}).encode())
    with pytest.raises(BadInput, match="cuts out no picture"):
        server.predict("speaker", {"image": b64(picture())}, lambda: False, cutout=True)


def test_a_picture_to_cut_out_is_read_only_on_the_cutout_path():
    with pytest.raises(pytorch_server.ModelFault, match="only the cutout path reads"):
        pytorch_server.checked_inputs({"image": b64(picture())}, SHAPE)


@pytest.mark.parametrize("change", [
    {"pipeline": "Other"}, {"dtype": "float16"}, {"variant": "fp16"}, {"turns": ["text_encoder"]},
    {"quantized": "int8"}, {"inputs": SHAPE}, {"cutouts": None}, {"cutouts": {}},
    {"classes": {"pipelines": ["Other"]}},
])
def test_a_plan_entry_that_is_not_a_cutout_builds_whole_shape_is_refused(change):
    server = a_server([])
    planned(server, **change)
    assert server.builds["cutter"].fault and not server.builds["cutter"].loaded


def test_only_a_cutout_build_names_a_cutout_shape():
    server = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                    total=lambda: 48 * GB)
    server.apply_plan(json.dumps({"builds": {"speaker": {**speech_entry(), "cutouts": SHAPE}}}).encode())
    assert "only a cutout build" in server.builds["speaker"].fault


def test_the_http_server_answers_on_its_own_path_and_refuses_predict_and_progress():
    server = a_server([])
    planned(server)
    http = pytorch_server.serve(server, 0)
    serve_in_thread(http)
    try:
        url = f"http://127.0.0.1:{http.server_address[1]}"
        body = {"model": "cutter", "inputs": {"image": b64(picture())}}
        said = httpx.post(f"{url}/v1/cutout", json=body)
        assert said.status_code == 200 and said.json()["outputs"]["width"] == 40, said.text
        refused = httpx.post(f"{url}/v1/predict", json=body)
        assert refused.status_code == 400 and "refused for it" in refused.json()["error"]["message"]
        streamed = httpx.post(f"{url}/v1/cutout", json={**body, "progress": True})
        assert streamed.status_code == 400 and "answers whole" in streamed.json()["error"]["message"]
    finally:
        http.shutdown()
        http.server_close()


# --- the network's package (D386, D363's rule): GPM carries none of its code ---


class StandInPackage(types.ModuleType):
    """`birefnet-torch`, as the server uses it: its size, and its recipe around the network."""

    INPUT_SIZE = 8

    def __init__(self):
        super().__init__("stand_in_birefnet_torch")
        self.asked = []

    def preprocess(self, pixels, size):
        self.asked.append(("preprocess", tuple(pixels.shape), size))
        return pixels

    def postprocess(self, logits, size):
        self.asked.append(("postprocess", size))
        return logits


def test_the_server_masks_a_picture_by_the_packages_recipe():
    numpy = pytest.importorskip("numpy")

    class Torch:
        """PyTorch as far as the cutter reaches it here: arrays carried through as they are."""

        @staticmethod
        def from_numpy(array):
            return Tensor(array)

        @staticmethod
        def inference_mode():
            import contextlib

            return contextlib.nullcontext()

    class Tensor:
        def __init__(self, array):
            self.array = array
            self.shape = array.shape

        def permute(self, *order):
            return Tensor(self.array.transpose(order))

        def to(self, device):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def __getitem__(self, index):
            return Tensor(self.array[index])

        def numpy(self):
            return self.array

    def network(batch):
        return Tensor(numpy.full((1, 1, 30, 40), 0.25))

    package = StandInPackage()
    steps = []
    cutter = pytorch_server.Cutter(network, package, Torch, "mps")
    made = cutter.mask(Image.new("RGB", (40, 30)), lambda: steps.append(1))
    assert package.asked == [("preprocess", (3, 8, 8), 8), ("postprocess", (30, 40))]
    assert made.mode == "L" and made.size == (40, 30) and made.getpixel((0, 0)) == 64 and steps == [1, 1]


def test_each_network_the_task_names_comes_from_the_package_the_server_imports_it_from():
    networks = pytorch_builds.tasks()[TASK]["networks"]
    assert {name: (n["package"], n["module"]) for name, n in networks.items()} == pytorch_server.CUTOUT_NETWORKS
    assert set(pytorch_server.CUTOUT_LOADERS) == set(networks)


def test_a_network_whose_package_this_engine_does_not_hold_is_refused_by_name(monkeypatch, tmp_path):
    monkeypatch.setitem(pytorch_server.CUTOUT_NETWORKS, "BiRefNet", ("birefnet-torch", "no_such_package_here"))
    (tmp_path / "model.safetensors").write_bytes(b"w")
    with pytest.raises(pytorch_server.ModelFault, match="package birefnet-torch, which this engine's Python does not"):
        pytorch_server.load_birefnet({"path": str(tmp_path)}, types.SimpleNamespace(device="cpu"))


def test_a_build_without_its_weights_is_refused_before_its_package_is_imported(monkeypatch, tmp_path):
    monkeypatch.setitem(pytorch_server.CUTOUT_NETWORKS, "BiRefNet", ("birefnet-torch", "no_such_package_here"))
    with pytest.raises(pytorch_server.ModelFault, match="no model.safetensors"):
        pytorch_server.load_birefnet({"path": str(tmp_path)}, types.SimpleNamespace(device="cpu"))


def test_gpm_carries_no_cutout_networks_code_and_no_licence_of_one():
    """D363's rule, kept for BiRefNet (D386): a model's network code lives outside GPM."""
    agent = ROOT / "agent/src/gpm_agent"
    for path in agent.glob("*.py"):
        source = path.read_text()
        for carried in ("class SwinTransformer", "class ASPPDeformable", "deform_conv2d", "Copyright (c) 2024 ZhengPeng"):
            assert carried not in source, (path.name, carried)
    assert "BiRefNet" not in (ROOT / "NOTICE").read_text()
