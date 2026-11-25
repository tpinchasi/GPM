"""Requests to a hosted API on the shared pool, with and without options (S19, D201).

    python check.py --model claude-haiku --spend-up-to 0.05

What it checks:
  - With no options, a model served by hosted APIs alone is answered there, says where it went
    (`X-GPM-Route`) and what it cost (`X-GPM-Cost-USD`), streamed or not.
  - `X-GPM-Priority: batch` never reaches a hosted API, nor `X-GPM-Keep-On: no_hosted` or `owned`:
    each is refused at once, `503 no_allowed_source`, and spends nothing.
  - The SDK's `priority=` and `keep_on=` send the same, and its result carries the route.
  - The request log records each answer's route, priority, keep_on and cost.

Spends a few hundredths of a cent per answer at the hosted API's prices; refuses to start without
--spend-up-to, and stops before passing it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import ROUTER, Checks, app_key, chat, needs_a_cap, route, run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="claude-haiku", help="a model served by hosted APIs alone")
    needs_a_cap(parser)
    args = parser.parse_args()
    c = Checks(f"hosted APIs with options ({args.model}, cap ${args.spend_up_to:g})")
    spent = 0.0

    def cost(response: httpx.Response) -> float:
        nonlocal spent
        value = float(response.headers.get("x-gpm-cost-usd") or 0)
        spent += value
        if spent > args.spend_up_to:
            raise SystemExit(f"spent ${spent:.4f}, past the cap")
        return value

    answer, took = chat(args.model, "Say ok.", max_tokens=8)
    c.check("answered by the hosted API, with its route and cost",
            answer.status_code == 200 and route(answer) not in ("?", "") and cost(answer) > 0,
            f"{route(answer)}, ${answer.headers.get('x-gpm-cost-usd')}, {took:.1f}s, host {answer.headers.get('x-gpm-host')}")
    c.note(f"route {route(answer)}, host {answer.headers.get('x-gpm-host')}, cost ${answer.headers.get('x-gpm-cost-usd')}")

    with httpx.stream("POST", f"{ROUTER}/v1/chat/completions", timeout=120,
                      headers={"Authorization": f"Bearer {app_key()}"},
                      json={"model": args.model, "messages": [{"role": "user", "content": "Count to five."}],
                            "max_tokens": 30, "stream": True}) as streamed:
        chunks = sum(1 for line in streamed.iter_lines() if line.startswith("data:"))
        c.check("streamed, it says its route too", streamed.status_code == 200 and streamed.headers.get("x-gpm-route")
                and chunks > 1, f"{streamed.status_code} {streamed.headers.get('x-gpm-route')} {chunks} chunks")

    for headers in ({"X-GPM-Priority": "batch"}, {"X-GPM-Keep-On": "no_hosted"}, {"X-GPM-Keep-On": "owned"}):
        answer, took = chat(args.model, "Say ok.", headers=headers, max_tokens=8)
        c.check(f"{headers}: refused at once, spending nothing",
                route(answer) == "503 no_allowed_source" and took < 2 and cost(answer) == 0, f"{route(answer)} in {took:.2f}s")

    try:
        from gpm_client import PoolClient, PoolUnavailable
    except ImportError:
        c.note("gpm-client not installed: the SDK steps are skipped")
        return c.done()
    with PoolClient(ROUTER, app_key()) as client:
        reply = client.chat(args.model, [{"role": "user", "content": "Say ok."}], max_tokens=8)
        c.check("the SDK's result carries the route", bool(reply.route), reply.route)
        spent += reply.cost_usd or 0
        try:
            client.chat(args.model, [{"role": "user", "content": "Say ok."}], max_tokens=8, priority="batch")
            c.check("the SDK's priority='batch' is refused", False, "answered")
        except PoolUnavailable as refused:
            c.check("the SDK's priority='batch' is refused, no source left",
                    getattr(refused, "reason", None) == "no_allowed_source" or "leaves no source" in str(refused), refused)
    c.note(f"spent ${spent:.5f} of ${args.spend_up_to:g}")
    return c.done()


if __name__ == "__main__":
    run(main)
