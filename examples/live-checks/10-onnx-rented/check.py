"""An ONNX classifier from the model hub on a rented machine with a card (S16, D179, D205).

    python check.py --model image-classes-hub --spend-up-to 0.5

The pool rents a machine from a plain Python image, its agent installs ONNX Runtime's CUDA set for
the card it finds, fetches the model from the hub, runs a made-up input, and the machine serves.
What it checks: the plan prices one machine; the workload serves; a photo of a cat answers its top
three labels from the rented machine (`steady/rented`, a CUDA runtime) — and the top label is a
cat's; ending it releases the machine; what it spent, against the cap.

Needs the pool's rented section to rent ONNX machines for this model:

    rented:
      engine: onnx
      models: [image-classes-hub]

(see ../09-onnx-classifier for the model's declaration). Spends one small rented machine, capped at
--spend-up-to by the workload's lease.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "09-onnx-classifier")]
from live import Checks, control, fetch, fresh, needs_a_cap, ok_json, run, wait_until  # noqa: E402

PICTURE = ("https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg",
           "ec8ff0a6954a5f54e4ad246f0a788d076f675e457bca16a04248718cca3fe631")
EXPECTED = {"tiger cat", "tabby, tabby cat", "Egyptian cat"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="image-classes-hub", help="an ONNX model in the pool's rented models")
    parser.add_argument("--name", default=fresh("live-onnx-rented"))
    needs_a_cap(parser)
    args = parser.parse_args()
    c = Checks(f"an ONNX model on a rented machine ({args.model}, cap ${args.spend_up_to:g})")
    body = {"name": args.name, "hours": 1, "model": args.model, "latency_s": 10, "parallel": 1,
            "max_spend": args.spend_up_to, "serve": {"until_ready": ["shared"]}}
    planned = ok_json(control("POST", "/pool/workloads/plan", body))["plan"]
    if planned.get("refused"):
        c.check("the pool can start it", False, planned["refused"])
        return c.done()
    c.note(f"first host: {planned['first_host']['hardware']} at ${planned['first_host']['hourly']:.3f}/h")
    created = ok_json(control("POST", "/pool/workloads", body), 201)
    key, lease_id = created["connection"]["api_key"], created["workload"]["lease"]["lease_id"]
    started = time.monotonic()

    def machines() -> list[dict]:
        return [h for h in ok_json(control("GET", "/pool/status")).get("rented") or [] if h.get("lease_id") == lease_id]

    from gpm_client import PoolClient

    try:
        wait_until(lambda: ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]["state"] == "serving",
                   "the rented machine ready", within=40 * 60, every=15)
        c.note(f"ready after {(time.monotonic() - started) / 60:.1f} min on {machines()[0].get('hardware')}")
        with PoolClient(api_key=key, timeout=120) as client:
            prediction = client.predict(args.model, {"image": fetch(*PICTURE).read_bytes()})
        c.note(f"answered by {prediction.host} ({prediction.runtime_class}), route {prediction.route}")
        got = [(e["label"], round(e["score"], 3)) for e in prediction.outputs["label"]]
        c.note(f"its answer: {got}")
        c.check("answered by its rented machine", prediction.route == "steady/rented", prediction.route)
        c.check("the top label is a cat's", got[0][0] in EXPECTED, got)
    finally:
        ok_json(control("POST", f"/pool/workloads/{args.name}/end"))
    wait_until(lambda: not machines(), "its machine gone", within=20 * 60, every=15)
    lease = next(e for e in ok_json(control("GET", "/pool/leases"))["leases"] if e["lease_id"] == lease_id)
    c.note(f"spent ${lease.get('spent_enforced_on', 0):.3f}")
    c.check("within the cap", lease.get("spent_enforced_on", 0) <= args.spend_up_to, lease)
    return c.done()


if __name__ == "__main__":
    run(main)
