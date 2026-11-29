# A serving plan read back before anything is rented, against the pool's live market

For each plan in this folder (and each built-in example), the plan check answers: the plan in
words, a timeline (with the measured time to ready of the first machine's card where this pool
has rented one, else the estimate), the conditions that change it, the most it can spend, and its
warnings. Also: the schema the pool serves is the one both packages ship, and every plan here
passes it. Rents nothing and spends nothing.

| | |
|---|---|
| Spends | Nothing |
| Needs | the control API |

```sh
python check.py --model gemma4:31b
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), the owner's laptop pool with Vast, RunPod and Verda: 6 passed. Every plan read back against the live market (a 2x RTX 3090 bid at $0.20/h). The time to ready was the estimate (3 min) where the machines measured 9-10 min: the history had no time to ready at all — fixed in 0.59.0 (`host_ready`).
