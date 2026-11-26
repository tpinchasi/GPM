# A rule that switches where a workload runs, make-before-break (S19 stage 5b, D200)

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

| | |
|---|---|
| Spends | Two rented machines, for a while at once |
| Needs | `limits.max_rented_hosts` of 2 or more, and a provider that rents both kinds |

```sh
python check.py --spend-up-to 1.5
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), Vast: 5 passed, 1 failed, $0.244. The switch came on time; the on-demand machine was rented beside the interruptible one, and every request was answered by the old machine through 8 minutes of hand-over — then Vast outbid the old machine before the new was ready, and for 2–3 minutes the workload had none: this plan's stop-gap (shared machines, none holding the model) could not cover, and its requests were `503 workload_preparing`. A plan with a hosted stop-gap covers that gap. Its first run had its window open before the base was ready (an eviction and a machine that never started): the check now says so and stops. It needs `limits.max_rented_hosts` of 2; at 1 the switch can never happen, which the plan check now says.
