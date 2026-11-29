"""A text-to-image model on a rented machine with a card: its image from a registry by digest, its
weights from the hub through the pool's agent (S16, D183, D208).

    python check.py --model flux-schnell --spend-up-to 2

An on-demand machine by default: its image takes many minutes to download, and an interruptible
one outbid while it downloads starts again from nothing (seen in the live check).

What it checks: the plan prices one machine big enough; the provider pulls the private image with
the operator's pull-only registry login; the pool installs its agent before the server can answer,
and the agent fetches the weights from the hub (resuming a cut transfer); the pool's start-up
script runs the build's `start` once they are all there; the machine serves once the image's
/health answers (its weights on the card);
a 1024x1024 picture in 4 steps comes back as a PNG through `/v1/predict` (timed, and saved to
./out); two at once are answered one after the other; ending it releases the machine; what it
spent, against the cap.

Needs, in the pool (see README.md): containers on; the server image in the catalog by digest as a
`container` build with its `port`, `start` and `weights`; the rented section renting it
(`engine: container`, the model alone in `models`), on a search for a card that holds it; a
pull-only login for its registry; and the hub's read-only token, for a gated repository. Spends one rented machine — its download included — capped at
--spend-up-to by the workload's lease.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from live import Checks, control, fresh, needs_a_cap, ok_json, run, wait_until  # noqa: E402

PROMPT = "A lighthouse on a rocky coast at dusk, warm light in its window, waves below, photograph"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="flux-schnell", help="the container build in the pool's rented models")
    parser.add_argument("--name", default=fresh("live-text-to-image"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--kind", choices=("on_demand", "roi", "interruptible"), default="on_demand",
                        help="the machines it may rent; roi may bid for interruptible ones")
    needs_a_cap(parser)
    args = parser.parse_args()
    c = Checks(f"a text-to-image image on a rented machine ({args.model}, cap ${args.spend_up_to:g})")
    status = ok_json(control("GET", "/pool/status"))
    c.check("containers are on", status.get("containers_enabled"))
    body = {"name": args.name, "hours": 1, "model": args.model, "latency_s": 120, "parallel": 1,
            "max_spend": args.spend_up_to, "kind": args.kind, "serve": {"until_ready": ["shared"]}}
    planned = ok_json(control("POST", "/pool/workloads/plan", body))["plan"]
    if planned.get("refused"):
        c.check("the pool can start it", False, planned["refused"])
        return c.done()
    c.note(f"first host: {planned['first_host']['hardware']} ({planned['first_host']['kind']}) at "
           f"${planned['first_host']['hourly']:.3f}/h; the plan says {planned.get('minutes_to_serve')} min to serve")
    created = ok_json(control("POST", "/pool/workloads", body), 201)
    key, lease_id = created["connection"]["api_key"], created["workload"]["lease"]["lease_id"]
    started = time.monotonic()

    def machines() -> list[dict]:
        return [h for h in ok_json(control("GET", "/pool/status")).get("rented") or [] if h.get("lease_id") == lease_id]

    from gpm_client import PoolClient
    from PIL import Image

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    try:
        wait_until(lambda: ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]["state"] == "serving",
                   "the rented machine ready", within=60 * 60, every=20)
        held = machines()
        c.note(f"ready after {(time.monotonic() - started) / 60:.1f} min on {held[0].get('hardware') if held else '?'}")
        with PoolClient(api_key=key, timeout=600) as client:
            t0 = time.monotonic()
            made = client.predict(args.model, {"prompt": PROMPT, "steps": args.steps, "width": 1024, "height": 1024,
                                               "seed": 42})
            took = time.monotonic() - t0
            png = base64.b64decode(made.outputs["image"])
            (out / "lighthouse.png").write_bytes(png)
            picture = Image.open(io.BytesIO(png))
            c.check("a 1024x1024 PNG comes back", picture.format == "PNG" and picture.size == (1024, 1024), picture.size)
            c.note(f"{made.outputs['seconds']}s to make on {made.host} ({made.runtime_class}), {took:.1f}s in all, "
                   f"{len(png) / 1e6:.1f} MB; saved to out/lighthouse.png")
            c.check("answered by its rented machine", made.route == "steady/rented", made.route)
            done: list[float] = []
            t0 = time.monotonic()

            def one(seed: int) -> None:
                client.predict(args.model, {"prompt": PROMPT, "steps": args.steps, "seed": seed})
                done.append(time.monotonic() - t0)
            threads = [threading.Thread(target=one, args=(s,)) for s in (1, 2)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            done.sort()
            c.check("two at once are answered one after the other", len(done) == 2 and done[1] > done[0] * 1.5, done)
    finally:
        ok_json(control("POST", f"/pool/workloads/{args.name}/end"))
    wait_until(lambda: not machines(), "its machine gone", within=20 * 60, every=15)
    lease = next(e for e in ok_json(control("GET", "/pool/leases"))["leases"] if e["lease_id"] == lease_id)
    c.note(f"spent ${lease.get('spent_enforced_on', 0):.3f}")
    c.check("within the cap", lease.get("spent_enforced_on", 0) <= args.spend_up_to, lease)
    return c.done()


if __name__ == "__main__":
    run(main)
