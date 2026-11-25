"""A text-to-image model in a container image, run by the agent of the operator's own machine (S15, D180).

    python check.py --image 127.0.0.1:5005/gpm/text-to-image@sha256:<digest> --host mac-container

The image is ../text-to-image-server, built with Dockerfile.cpu: on a machine without a card it
loads a tiny public test pipeline (hf-internal-testing/tiny-flux-pipe). What it checks:
  1. Containers are on, the build is tested (an image by digest; a tag alone is refused) and added
     on the host given.
  2. The agent pulls the image, runs it, and the host serves once the image's /health answers.
  3. A prompt gives a PNG through `/v1/predict`, base64 in the answer; the same seed gives the same
     picture; two at once are answered one after the other; a bad input is the image's own 400.
  4. How the agent ran it (with `docker` here): not privileged, no new privileges, no capability
     added, no directory of the machine mounted, its port on loopback only, its memory limited.

Needs containers turned on (`PATCH /pool/containers` with the pool's name, or the console) and a
host on the `container` engine. Spends nothing. Pictures are written to ./out.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from live import Checks, control, ok_json, run, wait_until  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="registry/owner/image@sha256:<digest>")
    parser.add_argument("--host", default="mac-container", help="a local or fixed host on the container engine")
    parser.add_argument("--name", default="text-to-image-tiny", help="the model's name in the pool")
    parser.add_argument("--memory-gb", type=float, default=4)
    args = parser.parse_args()
    c = Checks(f"a container on {args.host}")
    status = ok_json(control("GET", "/pool/status"))
    if not c.check("containers are on", status.get("containers_enabled"),
                   "turn them on: PATCH /pool/containers {enabled: true, confirm: <the pool's name>}"):
        return c.done()

    build = {"tag": args.image, "engine": "container", "port": 8080, "needs": {"memory_gb": args.memory_gb}}
    tested = ok_json(control("POST", "/pool/models/test", {"build": build}))
    c.check("the build is accepted", tested["ok"], tested.get("problems"))
    moved = dict(build, tag=args.image.split("@")[0] + ":latest")
    refused = ok_json(control("POST", "/pool/models/test", {"build": moved}), 200, 400)
    c.check("a tag alone is refused", not refused.get("ok", False), refused)
    if args.name not in status.get("model_set", []):
        ok_json(control("POST", "/pool/models/trained", {"name": args.name, "build": build, "hosts": [args.host]}))
        c.note(f"added {args.name} on {args.host}")

    from gpm_client import PoolClient, PoolRequestError, PoolUnavailable

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    with PoolClient(timeout=300) as client:
        def make(prompt: str, **extra):
            return client.predict(args.name, {"prompt": prompt, "steps": 2, **extra})

        def served():
            try:
                return make("a lighthouse at dusk", seed=7)
            except PoolUnavailable:
                return None
            except PoolRequestError as refused:
                if refused.reason == "model_not_in_pool":
                    return None
                raise
        first = wait_until(served, "the image served", within=900, every=5)
        c.check(f"served {time.monotonic() - started:.0f}s after it was added", True)
        png = base64.b64decode(first.outputs["image"])
        (out / "lighthouse.png").write_bytes(png)
        from PIL import Image
        picture = Image.open(io.BytesIO(png))
        c.check("a PNG of the size asked for comes back", picture.format == "PNG" and picture.size == (
            first.outputs["width"], first.outputs["height"]), (picture.format, picture.size))
        c.note(f"answered by {first.host} ({first.runtime_class}), route {first.route}, "
               f"{first.outputs['seconds']}s to make, {len(png)} bytes")
        again = make("a lighthouse at dusk", seed=7)
        c.check("the same seed gives the same picture",
                hashlib.sha256(again.outputs["image"].encode()).digest() == hashlib.sha256(first.outputs["image"].encode()).digest())
        done: dict[int, float] = {}
        t0 = time.monotonic()

        def one(i: int) -> None:
            make(f"picture {i}", width=512, height=512)
            done[i] = time.monotonic() - t0
        threads = [threading.Thread(target=one, args=(i,)) for i in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        times = sorted(done.values())
        c.check("two at once are answered one after the other", len(times) == 2 and times[1] > times[0] * 1.5, times)
        try:
            make("")
            c.check("a bad input is refused", False, "answered")
        except PoolRequestError as bad:
            c.check("a bad input is the image's own 400", bad.status_code == 400, f"{bad.status_code} {bad}")

    docker = shutil.which("docker")
    if docker is None:
        c.note("no docker here: how the agent ran it is not checked")
        return c.done()
    found = subprocess.run([docker, "ps", "--filter", f"ancestor={args.image}", "--format", "{{.ID}}"],
                           capture_output=True, text=True).stdout.split()
    if not c.check("the agent's container is running here", found, "none found"):
        return c.done()
    spec = json.loads(subprocess.run([docker, "inspect", found[0]], capture_output=True, text=True).stdout)[0]
    host = spec["HostConfig"]
    c.check("not privileged", host.get("Privileged") is False)
    c.check("no new privileges", any("no-new-privileges" in o for o in host.get("SecurityOpt") or []), host.get("SecurityOpt"))
    c.check("no capability added", not host.get("CapAdd"), host.get("CapAdd"))
    c.check("no directory of the machine mounted", not host.get("Binds") and not spec.get("Mounts"), spec.get("Mounts"))
    ports = [b for bindings in (host.get("PortBindings") or {}).values() for b in bindings or []]
    c.check("its port on loopback only", ports and all(b.get("HostIp") == "127.0.0.1" for b in ports), ports)
    c.check(f"its memory limited to {args.memory_gb:g} GB", host.get("Memory") == int(args.memory_gb * 2**30), host.get("Memory"))
    return c.done()


if __name__ == "__main__":
    run(main)
