# A workload on workers reserved on the operator's own machines (S19, D199): nothing rented

What it checks:
  - The plan check says it rents nothing and can spend $0; the command line prints such a plan.
  - It is created serving, and still serves after several supervisor passes (before gpm-server
    0.59.0 it ended on the next pass: its lease has no dollar cap).
  - Its key works at once (before 0.59.0, not until the router's next poll).
  - Its requests go to `steady/local`; with the worker busy, its request goes before a shared
    request that was queued first; a shared request uses the worker while it is idle.
  - Its Now line; changing its plan (a default) while it runs; ending it.

Needs one chat model on a `local` host. Spends nothing.

| | |
|---|---|
| Spends | Nothing |
| Needs | the control API; a chat model on a `local` host |

```sh
python check.py --model gemma-4-e4b
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207): 6 passed. Before 0.59.0 the workload ended on the supervisor's next pass, and its key was refused for up to 2 s — both found by this check.
