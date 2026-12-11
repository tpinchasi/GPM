#!/usr/bin/env python3
"""Write the `hosts:` section of a pool's file from a data center's inventory — an example to adapt.

The inventory is a CSV your own tooling exports, one GPU server per line; `engine` and `workers`
may be left empty for the defaults:

    id,address,engine,workers
    gpu-r12-07,gpu-r12-07.dc.example,ollama,8
    gpu-r12-08,gpu-r12-08.dc.example,,

Each server becomes a `fixed-remote` host reached over an SSH tunnel, its agent through a second
forward, and its agent's key read from an environment variable on the pool's machine named after
the host (`AGENT_KEY_GPU_R12_07`). Nothing here holds or writes a key.

    python hosts-from-inventory.py inventory.csv > hosts.yaml

Then put the section into a copy of pool.yaml, see what it changes with `gpm config plan -f`,
and apply it with `gpm config apply -f`. docs/on-prem.md says what else a data center sets.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys

#: A host id as this example writes it: lower-case letters, digits and dashes.
HOST_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
#: A server's address: a DNS name or an IPv4 address.
ADDRESS = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
ENGINES = ("auto", "ollama", "vllm", "whisper-cpp", "onnx", "pytorch")


def quoted(text: str) -> str:
    """A YAML string: JSON's quoting is valid YAML, so nothing in a value can change the file's shape."""
    return json.dumps(text)


def key_variable(host_id: str) -> str:
    return "AGENT_KEY_" + host_id.upper().replace("-", "_")


def host_entry(row: dict[str, str], args: argparse.Namespace) -> str:
    host_id, address = (row.get("id") or "").strip(), (row.get("address") or "").strip()
    engine = (row.get("engine") or "").strip() or args.engine
    workers = (row.get("workers") or "").strip() or str(args.workers)
    if not HOST_ID.fullmatch(host_id):
        raise ValueError(f"id {host_id!r} is not lower-case letters, digits and dashes")
    if not ADDRESS.fullmatch(address):
        raise ValueError(f"{host_id}: address {address!r} is not a DNS name or an IPv4 address")
    if engine not in ENGINES:
        raise ValueError(f"{host_id}: engine {engine!r} is not one of {', '.join(ENGINES)}")
    if not workers.isdigit() or int(workers) < 1:
        raise ValueError(f"{host_id}: workers {workers!r} is not a whole number above 0")
    return "\n".join([
        f"  - id: {quoted(host_id)}",
        "    kind: fixed-remote",
        f"    engine: {quoted(engine)}",
        f"    workers: {int(workers)}",
        f"    transport: {{type: tunnel, ssh_host: {quoted(address)}, ssh_user: {quoted(args.ssh_user)},",
        f"                 ssh_key: {quoted(args.ssh_key)}, remote_port: {args.engine_port}}}",
        f"    agent: {{remote_port: {args.agent_port}, bearer_env: {key_variable(host_id)}}}",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inventory", help="the inventory's CSV file: id,address[,engine][,workers]")
    parser.add_argument("--engine", default="auto", help="each server's engine where its line names none")
    parser.add_argument("--workers", type=int, default=4, help="each server's workers where its line names none")
    parser.add_argument("--ssh-user", default="gpm")
    parser.add_argument("--ssh-key", default="~/.ssh/gpm_pool")
    parser.add_argument("--engine-port", type=int, default=11434, help="where each engine listens on its server")
    parser.add_argument("--agent-port", type=int, default=8095, help="where each agent listens on its server")
    args = parser.parse_args(argv)
    with open(args.inventory, newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen: set[str] = set()
    entries = []
    try:
        for row in rows:
            entry = host_entry(row, args)
            host_id = row["id"].strip()
            if host_id in seen:
                raise ValueError(f"{host_id} is listed twice")
            seen.add(host_id)
            entries.append(entry)
    except ValueError as problem:
        print(f"{args.inventory}: {problem}; nothing was written", file=sys.stderr)
        return 1
    print("# Written by hosts-from-inventory.py; each agent's key is read from the variable its host names.")
    print("hosts:")
    print("\n".join(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
