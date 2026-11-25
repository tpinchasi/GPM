"""A request's options on the shared pool, and the route that answered (S19, D201).

    python check.py --machine-model gemma-4-e4b --rentable-model gemma4:31b --hosted-model claude-haiku

What it checks:
  - `X-GPM-Priority: batch` and `X-GPM-Keep-On: owned` are honoured on a model the operator's own
    machines serve, and every answer says where it went (`X-GPM-Route`).
  - A request whose options leave it no source is refused at once, `503 no_allowed_source`: a model
    only hosted APIs and rented machines serve (nothing rented now) with `keep_on: no_hosted` or
    `priority: batch`; a model only hosted APIs serve with `keep_on: owned`.
  - An option the pool does not know is `400 unknown_option`, and `/pool/status` lists the options.
  - The stats split requests by route, priority and keep_on.

Spends nothing: the only answers come from the operator's machines; the rest are refused before
any source is asked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import ROUTER, Checks, app_key, chat, control, ok_json, route, run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--machine-model", default="gemma-4-e4b", help="served by the operator's own machines")
    parser.add_argument("--rentable-model", default="gemma4:31b", help="served by hosted APIs or rented machines only")
    parser.add_argument("--hosted-model", default="claude-haiku", help="served by hosted APIs alone")
    args = parser.parse_args()
    c = Checks("request options")

    status = httpx.get(f"{ROUTER}/pool/status", headers={"Authorization": f"Bearer {app_key()}"}, timeout=30).json()
    c.check("the pool lists the options it honours", status.get("options", {}).get("keep_on"), status.get("options"))

    for headers in ({"X-GPM-Priority": "batch"}, {"X-GPM-Keep-On": "owned"}, {}):
        answer, took = chat(args.machine_model, "Say ok.", headers=headers, max_tokens=4)
        c.check(f"{headers or 'no options'}: answered by the operator's machine, and says where",
                answer.status_code == 200 and route(answer).startswith("steady/"), f"{route(answer)} in {took:.2f}s")

    for model, headers in ((args.rentable_model, {"X-GPM-Keep-On": "no_hosted"}),
                           (args.rentable_model, {"X-GPM-Priority": "batch"}),
                           (args.hosted_model, {"X-GPM-Keep-On": "owned"})):
        answer, took = chat(model, "Say ok.", headers=headers, max_tokens=4)
        c.check(f"{model} with {headers}: refused at once, no source left",
                route(answer) == "503 no_allowed_source" and took < 2, f"{route(answer)} in {took:.2f}s")

    answer, _ = chat(args.machine_model, "Say ok.", headers={"X-GPM-Keep-On": "anywhere"}, max_tokens=4)
    c.check("an unknown option is refused", route(answer) == "400 unknown_option", route(answer))

    try:
        for by in ("route", "priority", "keep_on"):
            stats = ok_json(control("GET", f"/pool/stats?by={by}&bucket=hour"))
            c.check(f"the stats split by {by}", stats.get("series") is not None, list(stats))
    except SystemExit as no_admin:  # an app key alone cannot read the stats
        c.note(f"stats not checked: {no_admin}")
    return c.done()


if __name__ == "__main__":
    run(main)
