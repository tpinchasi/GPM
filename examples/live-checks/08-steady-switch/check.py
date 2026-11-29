"""A rule that switches where a workload runs, make-before-break (S19 stage 5b, D200).

    python check.py --spend-up-to 1.5

The workload starts on an interruptible machine (a bid). Its plan has one rule: in a time window
that opens --opens-in minutes after creation, run on an on-demand machine instead. What it checks:
  1. The plan is read back with the switch, priced with its overlap (two machines at once).
  2. The base is rented interruptible and serves.
  3. When the window opens, an on-demand machine is rented beside it; requests keep being answered
     through the hand-over (one every 10 s, each counted); the interruptible machine is given up
     only once the on-demand one is ready.
  4. Ending it releases the machines; what it spent, against the cap.

Needs a model the pool can rent, on a provider that rents both kinds. Spends: two rented machines,
for a while at once — capped at --spend-up-to by the workload's lease.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import Checks, chat, control, fresh, needs_a_cap, ok_json, route, run, wait_until  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4:31b", help="a model the pool can rent")
    parser.add_argument("--opens-in", type=float, default=40,
                        help="minutes from creation to the window: after the base is ready")
    parser.add_argument("--name", default=fresh("live-steady-switch"))
    needs_a_cap(parser)
    args = parser.parse_args()
    c = Checks(f"a steady switch, make-before-break ({args.model}, cap ${args.spend_up_to:g})")
    opens = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=args.opens_in)
    window = f"{opens:%H:%M}-{opens + datetime.timedelta(hours=2):%H:%M}"
    serve = {"until_ready": ["shared"], "tz": "UTC", "rules": [{
        "name": "on demand later", "when": {"between": window},
        "then": {"steady": {"rented": {"kind": "on_demand"}}}, "until": "window_end"}]}
    body = {"name": args.name, "hours": 2, "model": args.model, "latency_s": 60, "parallel": 1,
            "kind": "interruptible", "max_spend": args.spend_up_to, "serve": serve}

    planned = ok_json(control("POST", "/pool/workloads/plan", body))["plan"]
    if planned.get("refused"):
        c.check("the pool can start it", False, planned["refused"])
        return c.done()
    for line in planned["serving"]["readback"]:
        c.note(line)
    c.check("the switch is read back", any("on demand later" in line for line in planned["serving"]["readback"]))
    c.note(f"most it can spend: {planned['serving']['most_it_can_spend']['said']}")

    created = ok_json(control("POST", "/pool/workloads", body), 201)
    key, lease_id = created["connection"]["api_key"], created["workload"]["lease"]["lease_id"]

    def machines() -> list[dict]:
        return [h for h in ok_json(control("GET", "/pool/status")).get("rented") or [] if h.get("lease_id") == lease_id]

    def view() -> dict:
        return ok_json(control("GET", f"/pool/workloads/{args.name}"))["workload"]

    answers: list[str] = []
    stop = threading.Event()
    try:
        wait_until(lambda: view()["state"] == "serving", "the base ready", within=45 * 60, every=15)
        if datetime.datetime.now(datetime.timezone.utc) >= opens:
            # The market was slow (an eviction, a machine that never started): the switch came while
            # the base was still preparing, and was made at once, with nothing to hand over.
            c.check("the base was ready before the window opened", False, "rerun with a larger --opens-in")
            return c.done()
        base = [h for h in machines() if h.get("state") == "ready"]
        c.check("the base is an interruptible machine", base and base[0].get("interruptible") is True, base)
        c.note(f"base: {base[0].get('host_id')} {base[0].get('hardware')} at ${base[0].get('bid_hourly')}/h")

        def keep_asking() -> None:
            while not stop.is_set():
                answer, _ = chat(args.model, "Say ok.", key=key, max_tokens=4, timeout=120)
                answers.append(route(answer))
                stop.wait(10)
        asker = threading.Thread(target=keep_asking, daemon=True)
        asker.start()

        wait_until(lambda: any(h.get("interruptible") is False for h in machines()),
                   "an on-demand machine rented beside it", within=(args.opens_in + 30) * 60, every=15)
        both = machines()
        c.check("an on-demand machine is rented beside the base", len(both) >= 2, both)
        c.note(f"Now: {view()['now']['said']}")
        wait_until(lambda: [h for h in machines() if h.get("interruptible") is False and h.get("state") == "ready"],
                   "the on-demand machine ready", within=45 * 60, every=15)
        handed = wait_until(lambda: all(h.get("interruptible") is False for h in machines()),
                            "the base given up", within=20 * 60, every=10)
        c.check("the base is given up once the on-demand machine is ready", handed)
        c.note(f"Now: {view()['now']['said']}")
        stop.set()
        asker.join(timeout=150)
        failed = [r for r in answers if not r.startswith("steady/")]
        c.check(f"every request through the hand-over was answered ({len(answers)} asked)", not failed, failed)
    finally:
        stop.set()
        ok_json(control("POST", f"/pool/workloads/{args.name}/end"))
    wait_until(lambda: not machines(), "its machines gone", within=20 * 60, every=15)
    lease = next(entry for entry in ok_json(control("GET", "/pool/leases"))["leases"] if entry["lease_id"] == lease_id)
    c.note(f"spent ${lease.get('spent_enforced_on', 0):.3f}")
    c.check("within the cap", lease.get("spent_enforced_on", 0) <= args.spend_up_to, lease)
    return c.done()


if __name__ == "__main__":
    run(main)
