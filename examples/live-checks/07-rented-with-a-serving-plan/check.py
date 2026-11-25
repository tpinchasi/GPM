"""A workload on one rented machine, with a serving plan that uses most of S19 while it runs.

    python check.py --spend-up-to 2

What it checks, in order:
  1. The plan read back before anything is rented: its timeline, its conditions, the most it can spend.
  2. While the machine is prepared: requests are covered by hosted APIs (`until_ready/cover`); one
     kept on the operator's machines (`X-GPM-Keep-On: owned`) is answered by the substitute model
     after `after_s`, and says so; one that also refuses a substitute waits for its own model.
  3. The cover's budget: once half of it is spent, a rule keeps requests off it; they wait, then
     the substitute answers them.
  4. Once the machine is ready: requests go to it (`steady/rented`); when every worker is busy, the
     hosted burst takes the overflow after its wait (`when_full/burst`).
  5. The plan changed while it runs: a time window that keeps requests off the burst; the overflow
     then waits for the machine or the substitute, never the burst.
  6. The Now line at each step; the real time to ready against the plan's; ending it releases the
     machine; what it spent, against the cap.

Needs a model the pool can rent that also has a hosted build, and a second, smaller chat model on
the operator's own machines for the substitute. Spends: the rented machine (its lease capped at
--spend-up-to less the hosted budgets) and at most the two hosted budgets ($0.004 + $0.02 a day).
"""

from __future__ import annotations

import argparse
import datetime
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx  # noqa: E402
from live import (  # noqa: E402
    ROUTER,
    Checks,
    chat,
    control,
    dump,
    fresh,
    needs_a_cap,
    ok_json,
    route,
    run,
    wait_until,
)

COVER_PER_DAY, BURST_PER_DAY = 0.004, 0.02
LONG = "Write a detailed, 600-word essay on the history of lighthouses."


def plan_of(substitute: str, after_s: float) -> dict:
    return {
        "until_ready": ["shared", {"name": "cover", "hosted": {"budget": {"per_day": COVER_PER_DAY}}}],
        "when_full": [{"name": "burst", "hosted": {"after_s": 5, "budget": {"per_day": BURST_PER_DAY}}}],
        "substitute": [{"model": substitute, "after_s": after_s}],
        "rules": [{"name": "cover half spent",
                   "when": {"spent_over": {"budget": "cover", "period": "day", "share": 0.5}},
                   "then": {"never_use": ["cover"]}}],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4:31b", help="rentable, with a hosted build too")
    parser.add_argument("--substitute", default="gemma-4-e4b", help="a chat model on the operator's machines")
    parser.add_argument("--after-s", type=float, default=10, help="the substitute's wait; below the pool's queue timeout")
    parser.add_argument("--name", default=fresh("live-serving-plan"))
    parser.add_argument("--hours", type=float, default=1.5)
    parser.add_argument("--parallel", type=int, default=1, help="answers at once: 1 fits one machine of any size")
    needs_a_cap(parser)
    args = parser.parse_args()
    lease_cap = round(args.spend_up_to - COVER_PER_DAY - BURST_PER_DAY, 2)
    if lease_cap <= 0.2:
        raise SystemExit("--spend-up-to leaves too little for a rented machine")
    c = Checks(f"a rented workload with a serving plan ({args.model}, cap ${args.spend_up_to:g})")
    body = {"name": args.name, "hours": args.hours, "model": args.model, "latency_s": 60, "parallel": args.parallel,
            "max_spend": lease_cap, "serve": plan_of(args.substitute, args.after_s)}

    # 1. Read back before anything is rented.
    planned = ok_json(control("POST", "/pool/workloads/plan", body))["plan"]
    if planned.get("refused"):
        c.check("the pool can start it", False, planned["refused"])
        return c.done()
    serving = planned["serving"]
    for line in serving["readback"]:
        c.note(line)
    c.check("the plan is read back with its timeline", serving["timeline"] and serving["readback"])
    c.check("the most it can spend is the lease's cap plus both hosted budgets",
            abs(serving["most_it_can_spend"]["total"] - (lease_cap + COVER_PER_DAY + BURST_PER_DAY)) < 0.01,
            serving["most_it_can_spend"])
    preparing = next((t.get("minutes") for t in serving["timeline"] if t["phase"] == "preparing"), None) or {}
    expected_min = f"{preparing.get('median')} ({'measured' if preparing.get('measured') else 'estimated'})"
    c.note(f"first host: {planned['first_host']['hardware']} at ${planned['first_host']['hourly']:.3f}/h; "
           f"ready expected in about {expected_min} min")

    created = ok_json(control("POST", "/pool/workloads", body), 201)
    key = created["connection"]["api_key"]
    started = time.monotonic()
    # A pool before gpm-server 0.56.0 refuses a new key until its router's next poll (up to 2 s).
    wait_until(lambda: httpx.get(f"{ROUTER}/w/{args.name}/pool/status", timeout=10,
                                 headers={"Authorization": f"Bearer {key}"}).status_code != 401,
               "the workload's key known to the router", within=30, every=0.5)
    spent_hosted = 0.0
    try:
        def view() -> dict:
            return ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]

        def now() -> str:
            said = view()["now"]["said"]
            c.note(f"Now: {said}")
            return said

        def ask(headers=None, max_tokens=24, text="Say ok."):
            nonlocal spent_hosted
            response, took = chat(args.model, text, key=key, headers=headers, max_tokens=max_tokens)
            spent_hosted += float(response.headers.get("x-gpm-cost-usd") or 0)
            return response, took

        # 2. While it is prepared.
        c.check("it starts preparing", view()["state"] == "preparing", view()["state"])
        now()
        answer, took = ask()
        c.check("a request is covered by the hosted cover while it prepares",
                route(answer) == "until_ready/cover", f"{route(answer)} in {took:.1f}s")
        answer, took = ask({"X-GPM-Keep-On": "owned"})
        c.check(f"one kept on the operator's machines is answered by {args.substitute} after ~{args.after_s:g}s",
                route(answer) == f"substitute/{args.substitute}"
                and answer.headers.get("x-gpm-substituted-for") == args.model and took >= args.after_s,
                f"{route(answer)} in {took:.1f}s, substituted for {answer.headers.get('x-gpm-substituted-for')}")
        answer, took = ask({"X-GPM-Keep-On": "owned", "X-GPM-Substitute": "never"})
        c.check("one that also refuses a substitute waits, and is never answered by it",
                "x-gpm-substituted-for" not in answer.headers, f"{route(answer)} in {took:.1f}s")
        c.note(f"(it ended {route(answer)} after {took:.1f}s)")

        # 3. Spend half the cover; the rule keeps requests off it.
        def armed() -> bool:
            return "cover half spent" in view()["now"]["said"]
        for _ in range(20):
            if armed() or view()["state"] != "preparing":
                break
            threads = [threading.Thread(target=ask, kwargs={"max_tokens": 900, "text": LONG}) for _ in range(3)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            time.sleep(12)  # a supervisor pass judges the rule
        if view()["state"] == "preparing":
            c.check("the spend rule is in force once half the cover is spent", armed(), now())
            answer, took = ask()
            c.check("with the cover ruled out, a request is answered by the substitute",
                    route(answer) == f"substitute/{args.substitute}", f"{route(answer)} in {took:.1f}s")
        else:
            c.note("the machine was ready before half the cover was spent: the spend rule was not reached")

        # 4. Ready: its own machine, and the burst for the overflow.
        wait_until(lambda: view()["state"] == "serving", "the rented machine ready", within=45 * 60, every=15)
        ready_min = (time.monotonic() - started) / 60
        c.note(f"ready after {ready_min:.1f} min (the plan said about {expected_min})")
        now()
        answer, took = ask()
        c.check("once ready, requests go to its own machine", route(answer) == "steady/rented", route(answer))
        routes: list[str] = []

        def flood(n: int) -> None:
            def one():
                r, _ = ask(max_tokens=400, text=LONG)
                routes.append(route(r))
            threads = [threading.Thread(target=one) for _ in range(n)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        flood(6)
        c.note(f"six at once: {sorted(routes)}")
        c.check("when every worker is busy, the overflow goes to the burst", "when_full/burst" in routes, routes)

        # 5. A time window added while it runs keeps the overflow off the burst.
        start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
        window = f"{start:%H:%M}-{start + datetime.timedelta(minutes=45):%H:%M}"
        changed = dict(body["serve"], tz="UTC", rules=[*body["serve"]["rules"], {
            "name": "quiet hours", "when": {"between": window}, "then": {"never_use": ["burst"]}}])
        ok_json(control("POST", f"/pool/workloads/{args.name}/policy", {"serve": changed}))
        wait_until(lambda: "quiet hours" in view()["now"]["said"], "the window in force", within=120, every=5)
        now()
        routes.clear()
        flood(6)
        c.note(f"six at once in the window: {sorted(routes)}")
        c.check("in the window, nothing goes to the burst", "when_full/burst" not in routes, routes)
    finally:
        ok_json(control("POST", f"/pool/workloads/{args.name}/end"))
        c.note("ended; its machine is released")

    # 6. Released, and what it spent.
    def lease() -> dict:
        leases = ok_json(control("GET", "/pool/leases"))["leases"]
        return next(entry for entry in leases if entry["workload"] == args.name)
    lease_id = created["workload"]["lease"]["lease_id"]
    wait_until(lambda: not [h for h in ok_json(control("GET", "/pool/status")).get("rented") or []
                            if h.get("lease_id") == lease_id], "its machine gone", within=15 * 60, every=15)
    c.check("its machine is gone", True)
    spent = lease().get("spent_enforced_on", 0.0)
    c.note(f"spent: ${spent:.3f} on the machine, ${spent_hosted:.4f} on hosted APIs")
    c.check("within the cap", spent + spent_hosted <= args.spend_up_to, dump(lease()))
    replanned = ok_json(control("POST", "/pool/workloads/plan", dict(body, name=f"{args.name}-again")))["plan"]
    ready = next((t for t in replanned["serving"]["timeline"] if t["phase"] == "preparing"), {})
    c.note(f"the plan's preparing step now: {ready.get('said')}")
    return c.done()


if __name__ == "__main__":
    run(main)
