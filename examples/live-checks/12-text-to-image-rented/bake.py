"""Bake a diffusers model's weights into a private container image, for a rented container build.

    python bake.py --image ghcr.io/<you>/text-to-image --repo black-forest-labs/FLUX.1-schnell

Why baked in: a container build on a rented machine runs no agent and is handed no hub token
(D183, D184), so it cannot fetch a gated model's weights itself. The weights go in the image, and
the image is pulled with a pull-only registry login the pool hands to the provider.

What it does, all from this machine:
  1. Downloads the parts of the repository the pipeline loads, with your own hub login
     (`hf auth login`; a gated model needs its terms accepted on the hub first).
  2. Builds ../text-to-image-server/Dockerfile for NVIDIA cards (linux/amd64) and pushes it.
  3. Appends the weights to it in the registry with `crane`, one layer per large file (a registry
     may refuse a layer over 10 GB), so no local Docker ever holds the whole image; sets
     HF_HUB_OFFLINE=1; and prints the image by digest — what the catalog names.

Needs: `hf`, `docker` (with buildx) and `crane`, logged in to the registry with a token that may
push (`docker login ghcr.io`). Uploads the weights once: about 34 GB for FLUX.1-schnell.
"""

from __future__ import annotations

import argparse
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "text-to-image-server"
#: What a diffusers pipeline loads: its index and these folders (not the single-file copies).
PARTS = ("model_index.json", "scheduler", "tokenizer", "tokenizer_2", "text_encoder", "vae", "text_encoder_2",
         "transformer")
BIG = 1 << 30  # files from 1 GB get a layer each


def sh(*command: str) -> str:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()


def layers(weights: Path) -> list[list[Path]]:
    """The files, grouped into layers: the small ones together, each large one alone."""
    small: list[Path] = []
    big: list[list[Path]] = []
    for part in PARTS:
        path = weights / part
        for f in [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file()):
            if f.stat().st_size >= BIG:
                big.append([f])
            else:
                small.append(f)
    return [small, *big]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="where to push, without a tag: registry/owner/name")
    parser.add_argument("--repo", default="black-forest-labs/FLUX.1-schnell", help="the hub repository")
    parser.add_argument("--weights", type=Path, help="where to download to (default: a cache in your home)")
    args = parser.parse_args()
    weights = args.weights or Path.home() / ".cache" / "gpm-live-checks" / "weights" / args.repo.replace("/", "__")

    patterns = [p if p.endswith(".json") else f"{p}/*" for p in PARTS]
    sh("hf", "download", args.repo, "--local-dir", str(weights),
       *[arg for pattern in patterns for arg in ("--include", pattern)])  # one --include per pattern
    server = f"{args.image}:server"
    sh("docker", "buildx", "build", "--platform", "linux/amd64", "--provenance=false", "--sbom=false",
       "-f", str(SERVER / "Dockerfile"), "-t", server, "--push", str(SERVER))
    building, base = f"{args.image}:baking", server
    with tempfile.TemporaryDirectory() as tmp:
        for n, group in enumerate(layers(weights)):
            layer = Path(tmp) / f"layer-{n}.tar"
            with tarfile.open(layer, "w") as tar:
                for f in group:
                    tar.add(f, arcname=f"weights/{f.relative_to(weights)}")
            sh("crane", "append", "--platform", "linux/amd64", "-b", base, "-f", str(layer), "-t", building)
            layer.unlink()
            base = building
    final = f"{args.image}:{args.repo.rsplit('/', 1)[-1].lower()}"
    sh("crane", "mutate", building, "--env", "HF_HUB_OFFLINE=1", "--env", "MODEL=/weights", "-t", final)
    digest = sh("crane", "digest", final)
    print(f"\nThe image, by digest — what the catalog names:\n  {args.image}@{digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
