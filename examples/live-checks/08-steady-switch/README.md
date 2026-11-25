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

_Filled in from the live check before the release._
