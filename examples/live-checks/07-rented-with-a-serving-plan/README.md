# A workload on one rented machine, with a serving plan that uses most of S19 while it runs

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

| | |
|---|---|
| Spends | One rented machine for about half an hour, and a few tenths of a cent on hosted APIs (about $0.12 on the owner's pool) |
| Needs | a rentable model with a hosted build, and a smaller chat model on the operator's machines |

```sh
python check.py --spend-up-to 2
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), Vast (a 2x RTX 3090 bid, outbid once and won back): 13 passed. Ready after 9.1 min. Spent $0.099 on the machine and $0.0032 on hosted APIs. Its first run, on 0.55.0, found that a starting workload's requests went to its when_full burst once a rule had kept its stop-gap's hosted API out — fixed in 0.59.0.
