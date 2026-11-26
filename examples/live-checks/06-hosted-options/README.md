# Requests to a hosted API on the shared pool, with and without options (S19, D201)

What it checks:
  - With no options, a model served by hosted APIs alone is answered there, says where it went
    (`X-GPM-Route`) and what it cost (`X-GPM-Cost-USD`), streamed or not.
  - `X-GPM-Priority: batch` never reaches a hosted API, nor `X-GPM-Keep-On: no_hosted` or `owned`:
    each is refused at once, `503 no_allowed_source`, and spends nothing.
  - The SDK's `priority=` and `keep_on=` send the same, and its result carries the route.
  - The request log records each answer's route, priority, keep_on and cost.

Spends a few hundredths of a cent per answer at the hosted API's prices; refuses to start without
--spend-up-to, and stops before passing it.

| | |
|---|---|
| Spends | A few hundredths of a cent |
| Needs | a model served by hosted APIs alone |

```sh
python check.py --model claude-haiku --spend-up-to 0.05
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), Claude Haiku through Anthropic's API: 7 passed, for $0.00001.
