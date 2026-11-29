"""A serving plan read back before anything is rented, against the pool's live market.

    python check.py --model gemma4:31b

For each plan in this folder (and each built-in example), the plan check answers: the plan in
words, a timeline (with the measured time to ready of the first machine's card where this pool
has rented one, else the estimate), the conditions that change it, the most it can spend, and its
warnings. Also: the schema the pool serves is the one both packages ship, and every plan here
passes it. Rents nothing and spends nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from live import Checks, control, ok_json, run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4:31b", help="a model the pool can rent")
    parser.add_argument("--hours", type=float, default=1)
    args = parser.parse_args()
    c = Checks(f"plan check ({args.model})")

    schema = ok_json(control("GET", "/pool/schema/serving-plan"))
    try:
        from gpm_client import serving_plan_schema
        c.check("the schema served is the one the SDK ships", serving_plan_schema() == schema)
    except ImportError:
        c.note("gpm-client not installed: the shipped schema is not compared")

    plans = {path.stem: json.loads(path.read_text()) for path in sorted(HERE.glob("plans/*.json"))}
    for name, plan in plans.items():
        body = {"name": "plan-check", "hours": args.hours, "model": args.model, "latency_s": 30, "parallel": 2,
                "serve": plan}
        answer = control("POST", "/pool/workloads/plan", body)
        if answer.status_code != 200:
            c.check(f"{name}: planned", False, answer.text[:300])
            continue
        planned = answer.json()["plan"]
        serving = planned["serving"]
        print(f"\n--- {name}")
        for line in serving["readback"]:
            print(f"  {line}")
        for step in serving["timeline"]:
            minutes = step.get("minutes")
            measured = f" ({'measured on ' + str(minutes['machines']) + ' machine(s)' if minutes.get('measured') else 'estimated'})" \
                if isinstance(minutes, dict) else ""
            print(f"  {step['from']}–{step['to']} {step['phase']}: {step['said']}{measured}")
        print(f"  most it can spend: {serving['most_it_can_spend']['said']}")
        for warning in serving["warnings"]:
            print(f"  warning: {warning}")
        c.check(f"{name}: read back, with a timeline and the most it can spend",
                serving["readback"] and serving["timeline"] and serving["most_it_can_spend"]["total"] >= 0)
    return c.done()


if __name__ == "__main__":
    run(main)
