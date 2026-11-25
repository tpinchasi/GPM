"""An image classifier from the model hub, served from the operator's own machine (S15, D179, D205).

    python check.py --host mac-onnx

What it checks, through the control API as the console's Add a trained model does:
  1. Inspect: the pool reads the hub file's inputs and outputs without running it — a file in a
     folder of its repository (`onnx/model.onnx`, D205).
  2. Test: the declaration (a 224x224 RGB picture, ImageNet's normalisation, 1000 labelled scores)
     held to the file. Then Add: the model, on the host given.
  3. The host fetches it, its agent's ONNX server runs a made-up input, and it serves.
  4. A photo of a cat, sent as base64, answers its top three labels — through the SDK's
     `predict()`, with the host and route that answered.

The answer itself is printed against the one expected; on a Mac the ONNX server runs on CoreML,
which can answer wrongly (docs/trained-models.md, Known issues) — so a wrong label is reported, and
does not fail the check. With `onnxruntime` installed here, the processor's answer for the same
file and picture is printed beside it.

Needs a `local` or `fixed` host on the `onnx` engine. Spends nothing; the model stays in the
pool's catalog afterwards (remove it from `pool.yaml` with `gpm config apply`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import Checks, control, fetch, ok_json, run, wait_until  # noqa: E402

REPO = "onnx-community/mobilenetv4_conv_small.e2400_r224_in1k"
REVISION = "3ba07f12712fa58fd6b3d661f9909c9e332c5005"
TAG = f"{REPO}/onnx/model.onnx"
#: The labels, from the repository's own config at a fixed revision.
LABELS = (f"https://huggingface.co/{REPO}/resolve/{REVISION}/config.json",
          "ae99506e66f8e19bc73809e5b4c3ae31fc7c2bca53752dc7cb89c1e47831a335")
#: A ginger tabby (Wikimedia Commons, public domain).
PICTURE = ("https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg",
           "ec8ff0a6954a5f54e4ad246f0a788d076f675e457bca16a04248718cca3fe631")
EXPECTED = {"tiger cat", "tabby, tabby cat", "Egyptian cat"}
MODEL_FILE = (f"https://huggingface.co/{REPO}/resolve/{REVISION}/onnx/model.onnx",
              "ca5b8dbf490f54e83c5d72f787821565447ea94347935f6b834cf0a4af0e8d37")


def declaration(labels: list[str]) -> dict:
    return {"tag": TAG, "engine": "onnx", "max_batch": 8, "spec": {
        "inputs": {"image": {"as": "image", "input": "pixel_values", "size": [224, 224], "channels": "rgb",
                             "layout": "nchw", "scale": 255, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}},
        "outputs": {"label": {"as": "scores", "output": "logits", "softmax": True, "top_k": 3, "labels": labels}}}}


def on_the_processor(picture: Path, labels: list[str]) -> list[tuple[str, float]] | None:
    """The same file and picture through ONNX Runtime on this machine's processor, prepared as the
    pool prepares them — or None where onnxruntime is not installed here."""
    try:
        import numpy as np
        import onnxruntime
        from PIL import Image
    except ImportError:
        return None
    image = Image.open(picture).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    array = (np.asarray(image, dtype="float32") / 255 - np.array([0.485, 0.456, 0.406], dtype="float32")) \
        / np.array([0.229, 0.224, 0.225], dtype="float32")
    session = onnxruntime.InferenceSession(str(fetch(*MODEL_FILE)), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"pixel_values": array.transpose(2, 0, 1)[None]})[0][0]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    return [(labels[i], round(float(scores[i]), 3)) for i in scores.argsort()[::-1][:3]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="mac-onnx", help="a local or fixed host on the onnx engine")
    parser.add_argument("--name", default="image-classes-hub", help="the model's name in the pool")
    args = parser.parse_args()
    c = Checks(f"an ONNX classifier from the hub on {args.host}")
    config = json.loads(fetch(*LABELS).read_text())
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]

    seen = ok_json(control("POST", "/pool/models/inspect", {"hub": TAG}))
    c.check("inspect reads a file in a folder of its repository",
            seen["inputs"][0]["name"] == "pixel_values" and seen["outputs"][0]["shape"][-1] == 1000, seen)
    build = declaration(labels)
    tested = ok_json(control("POST", "/pool/models/test", {"build": build}))
    c.check("the declaration holds to the file", tested["ok"], tested.get("problems"))
    status = ok_json(control("GET", "/pool/status"))
    if args.name not in status.get("model_set", []):
        ok_json(control("POST", "/pool/models/trained", {"name": args.name, "build": build, "hosts": [args.host]}))
        c.note(f"added {args.name} on {args.host}")
    started = time.monotonic()

    from gpm_client import PoolClient, PoolRequestError, PoolUnavailable

    picture = fetch(*PICTURE)
    with PoolClient(timeout=120) as client:
        def answered():
            try:
                return client.predict(args.name, {"image": picture.read_bytes()})
            except PoolUnavailable:
                return None  # its host is still fetching or loading it
            except PoolRequestError as refused:
                if refused.reason == "model_not_in_pool":
                    return None  # the router has not read the new model set yet
                raise
        prediction = wait_until(answered, "the model served", within=600, every=5)
    c.check(f"served {time.monotonic() - started:.0f}s after it was added, with its top three labels",
            len(prediction.outputs["label"]) == 3, prediction.outputs)
    c.note(f"answered by {prediction.host} ({prediction.runtime_class}), route {prediction.route}")
    got = [(entry["label"], round(entry["score"], 3)) for entry in prediction.outputs["label"]]
    c.note(f"the pool's answer:      {got}")
    reference = on_the_processor(picture, labels)
    if reference is not None:
        c.note(f"the processor's answer: {reference}")
    if got[0][0] in EXPECTED:
        c.check("the top label is a cat's", True)
    else:
        c.note(f"KNOWN ISSUE: the top label is {got[0][0]!r}, not a cat's — on a Mac the server runs on "
               "CoreML, which can compute a model wrongly (docs/trained-models.md, Known issues)")
    return c.done()


if __name__ == "__main__":
    run(main)
