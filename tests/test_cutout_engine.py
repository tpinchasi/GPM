"""A picture's foreground cut out on the `pytorch` engine's server (D3XX).

No PyTorch, no weights: the build's network is a stand-in whose mask is the left half of whatever
picture it is handed. The pictures are real, read by Pillow as the server reads them. The network's
own code, gpm-agent's copy, is held against its published weights' names and shapes by
`test_cutout_network`, where PyTorch is installed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json

import httpx
import pytest
from fakes.serving import serve_in_thread
from fakes.speech import Runtime, speech_entry
from gpm_agent import pytorch_builds, pytorch_install, pytorch_server
from gpm_agent.pytorch_server import BadInput, Server
from PIL import Image

GB = 10**9
TASK = "image-matting"
SHAPE = pytorch_builds.tasks()[TASK]["cutouts"]["inputs"]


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
    """A cutout build's plan entry as the agent writes it (D3XX)."""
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


def test_what_cutting_holds_beside_the_build_is_the_picture_at_its_own_size_and_the_networks_input():
    read = pytorch_server.checked_inputs({"image": b64(picture(100, 50))}, SHAPE, cutting=True)["image"]
    assert read.size == (100, 50)
    assert pytorch_server.cutout_beside(read) == 100 * 50 * 12 + 2 * 1024 * 1024 * 3 * 4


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


# --- the network's code: gpm-agent's own copy, beside the server ---


def test_each_network_the_task_names_is_loaded_from_the_file_it_names():
    networks = pytorch_builds.tasks()[TASK]["networks"]
    assert {name: n["code"] for name, n in networks.items()} == pytorch_server.CUTOUT_NETWORKS
    assert set(pytorch_server.CUTOUT_LOADERS) == set(networks)
    assert set(pytorch_server.CUTOUT_NETWORKS.values()) <= set(pytorch_install.COMPANIONS)


def test_a_networks_code_is_read_from_beside_the_server_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(pytorch_server, "__file__", str(tmp_path / "pytorch_server.py"))
    with pytest.raises(pytorch_server.ModelFault, match="is not beside this server"):
        pytorch_server.network_copy("BiRefNet")
    (tmp_path / "birefnet_network.py").write_text("SIZE = 1024\n")
    assert pytorch_server.network_copy("BiRefNet").SIZE == 1024


def test_a_build_without_its_weights_is_refused_before_its_code_is_read(tmp_path):
    with pytest.raises(pytorch_server.ModelFault, match="no model.safetensors"):
        pytorch_server.load_birefnet({"path": str(tmp_path)}, None)


def test_the_agent_copies_the_networks_code_beside_the_server_and_its_digest_counts_it(tmp_path, monkeypatch):
    server = tmp_path / pytorch_install.SERVER
    server.write_bytes(pytorch_install.server_source())
    pytorch_install.write_companions(server)
    for name, source in pytorch_install.companion_sources().items():
        assert (tmp_path / name).read_bytes() == source
    assert pytorch_install.server_digest() != hashlib.sha256(pytorch_install.server_source()).hexdigest()
    before = pytorch_install.server_digest()
    changed = {**pytorch_install.companion_sources(), "birefnet_network.py": b"# another copy\n"}
    monkeypatch.setattr(pytorch_install, "companion_sources", lambda: changed)
    assert pytorch_install.server_digest() != before, "a change to the network's code starts the server again"
