"""Print the `start` for a FLUX build that runs on a public PyTorch image (D208).

    python start_line.py > start.json

The image carries PyTorch; `start` adds the server's few libraries (pinned, from the server's
requirements.txt) and the server itself. The server travels inside the command: zlib-compressed,
base64, split into words of at most 4096 characters, and put back together on the machine. So the
machine fetches no code from anywhere at start, and what runs is exactly this repository's
`text-to-image-server/server.py`. It then serves the weights the pool's agent put at `$GPM_WEIGHTS`.

`--python` names the image's own interpreter: `/venv/main/bin/python` in Vast's `vastai/pytorch`.
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "text-to-image-server"
WORD = 4096  # the longest word a build's `start` may hold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", default="/venv/main/bin/python")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    pins = " ".join(line.strip() for line in (SERVER / "requirements.txt").read_text().splitlines()
                    if line.strip() and not line.startswith("#"))
    packed = base64.b64encode(zlib.compress((SERVER / "server.py").read_bytes(), 9)).decode()
    parts = [packed[i:i + WORD] for i in range(0, len(packed), WORD)]
    joined = "".join("${" + str(i + 1) + "}" for i in range(len(parts)))
    script = (f"set -e; PY={args.python}; "
              f"$PY -m pip install --no-cache-dir {pins} || uv pip install --python $PY {pins}; "
              f"printf %s \"{joined}\" | $PY -c 'import base64,sys,zlib; "
              "sys.stdout.buffer.write(zlib.decompress(base64.b64decode(sys.stdin.read())))' > /tmp/gpm-server.py; "
              f"exec $PY /tmp/gpm-server.py --model \"$GPM_WEIGHTS\" --port {args.port}")
    start = ["sh", "-c", script, "gpm-server", *parts]
    assert all(len(word) <= WORD for word in start)
    print(json.dumps(start))


if __name__ == "__main__":
    main()
