# A request's options on the shared pool, and the route that answered (S19, D201)

What it checks:
  - `X-GPM-Priority: batch` and `X-GPM-Keep-On: owned` are honoured on a model the operator's own
    machines serve, and every answer says where it went (`X-GPM-Route`).
  - A request whose options leave it no source is refused at once, `503 no_allowed_source`: a model
    only hosted APIs and rented machines serve (nothing rented now) with `keep_on: no_hosted` or
    `priority: batch`; a model only hosted APIs serve with `keep_on: owned`.
  - An option the pool does not know is `400 unknown_option`, and `/pool/status` lists the options.
  - The stats split requests by route, priority and keep_on.

Spends nothing: the only answers come from the operator's machines; the rest are refused before
any source is asked.

| | |
|---|---|
| Spends | Nothing |
| Needs | an app key, and the control API for the stats |

```sh
python check.py --machine-model gemma-4-e4b --rentable-model gemma4:31b --hosted-model claude-haiku
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207): 11 passed. Refusals came in about 1 ms.
