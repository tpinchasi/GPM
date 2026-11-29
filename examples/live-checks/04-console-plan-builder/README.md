# The console's serving plan builder, driven in a headless browser (S19 stage 7, D204)

What it checks: New workload… opens the builder; the toggles write a plan; the JSON tab edits the
same plan both ways; the Code tab writes the SDK, command-line and HTTP versions; Plan reads it back
against the live market (it never presses Create); Change serving plan… on a running workload shows
current and proposed, and saves. Screenshots go to ./shots.

Runs from a checkout of the repository (it uses the tests' browser helper) with Chrome or Chromium
installed. Give it a temporary admin key — `gpm key create --role admin --label console-check`, then
`gpm key revoke` — since it is typed into the console's sign-in form. Spends nothing: the one
workload it creates, for the change step, runs on reserved workers of the operator's machines.

| | |
|---|---|
| Spends | Nothing |
| Needs | a checkout of the repository, Chrome or Chromium, a temporary admin key |

```sh
python check.py --model gemma4:31b --local-model gemma-4-e4b
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207): 9 passed.
