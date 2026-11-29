"""A workload on workers reserved on the operator's own machines (S19, D199): nothing rented.

    python check.py --model gemma-4-e4b

What it checks:
  - The plan check says it rents nothing and can spend $0; the command line prints such a plan.
  - It is created serving, and still serves after several supervisor passes (before gpm-server
    0.59.0 it ended on the next pass: its lease has no dollar cap).
  - Its key works at once (before 0.59.0, not until the router's next poll).
  - Its requests go to `steady/local`; with the worker busy, its request goes before a shared
    request that was queued first; a shared request uses the worker while it is idle.
  - Its Now line; changing its plan (a default) while it runs; ending it.

Needs one chat model on a `local` host. Spends nothing.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import Checks, chat, control, fresh, ok_json, route, run, wait_until  # noqa: E402

PLAN = {"steady": "local", "reserve": {"local": 1}, "defaults": {"keep_on": "owned"}}
STORY = "Write a long story about a lighthouse keeper."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma-4-e4b", help="a chat model on the operator's local machines")
    parser.add_argument("--name", default=fresh("live-reserved"))
    args = parser.parse_args()
    c = Checks(f"reserved workers ({args.model})")
    body = {"name": args.name, "hours": 1, "model": args.model, "latency_s": 30, "parallel": 1, "serve": PLAN}

    planned = ok_json(control("POST", "/pool/workloads/plan", body))["plan"]
    c.check("the plan rents nothing and can spend $0",
            planned["first_host"] is None and planned["serving"]["most_it_can_spend"]["total"] == 0,
            planned["serving"]["most_it_can_spend"])
    created = ok_json(control("POST", "/pool/workloads", body), 201)
    key = created["connection"]["api_key"]
    try:
        answer, took = chat(args.model, "Say ok.", key=key, max_tokens=4)
        c.check("its key works at once, and its request goes to steady/local",
                route(answer) == "steady/local", f"{route(answer)} in {took:.2f}s")
        time.sleep(30)  # several supervisor passes
        view = ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]
        c.check("it still serves after the supervisor's passes", view["state"] == "serving", view["state"])
        c.note(f"Now: {view['now']['said']}")

        done: dict[str, float] = {}
        t0 = time.monotonic()

        def go(name, request_key, tokens, delay):
            time.sleep(delay)
            chat(args.model, STORY, key=request_key, max_tokens=tokens)
            done[name] = time.monotonic() - t0
        from live import app_key
        threads = [threading.Thread(target=go, args=a) for a in
                   (("shared, running", app_key(), 250, 0), ("shared, queued first", app_key(), 60, 0.5),
                    ("workload, queued second", key, 60, 1.0))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        order = sorted(done, key=done.get)
        c.note(f"finished in this order: {order}")
        c.check("its request goes before the shared one queued first; nothing running was stopped",
                order == ["shared, running", "workload, queued second", "shared, queued first"], done)

        changed = ok_json(control("POST", f"/pool/workloads/{args.name}/policy",
                                  {"serve": dict(PLAN, defaults={"keep_on": "any"})}))["workload"]
        c.check("its plan can be changed while it runs", changed["policy"]["serve"]["defaults"] == {"keep_on": "any"})
    finally:
        ok_json(control("POST", f"/pool/workloads/{args.name}/end"))
    wait_until(lambda: ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]["state"] == "ended",
               "ended", within=120, every=3)
    c.check("it ends", True)
    return c.done()


if __name__ == "__main__":
    run(main)
