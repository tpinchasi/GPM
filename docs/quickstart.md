# Quick start — a pool over hosts you already have

This gets you a working pool over **one local engine and one remote machine you own**, with
nothing rented and nothing able to spend money. That is deliberate: the framework should be
useful before it is trusted with a credit card. Renting comes next, in
[quickstart-renting.md](quickstart-renting.md).

You need Python 3.11 or newer and an [Ollama](https://ollama.com) running somewhere you can
reach.

## 1. Install

The packages are attached to each [GitHub release](https://github.com/tpinchasi/GPM/releases)
(not PyPI). Install the server and the agent from the newest one, into an environment of their
own:

```sh
python3 -m venv ~/gpm && ~/gpm/bin/pip install \
  https://github.com/tpinchasi/GPM/releases/download/v0.165.0/gpm_server-0.165.0-py3-none-any.whl \
  https://github.com/tpinchasi/GPM/releases/download/v0.165.0/gpm_agent-0.87.0-py3-none-any.whl
export PATH="$HOME/gpm/bin:$PATH"
gpm --version
```

`gpm-server` is the router, the supervisor, the console and the `gpm` command; `gpm-agent` is the
optional host agent, which the server also installs on hosts it rents. Your application depends
only on `gpm-client` (step 7).

From a clone instead (`git clone https://github.com/tpinchasi/GPM.git && cd GPM && uv sync`, with
[uv](https://docs.astral.sh/uv/)), put `uv run` before each `gpm` command below.

## 2. Load the models on every host

A pool declares the set of models it serves, and **every host must be able to serve all of
them**. The pool *verifies* this; it never configures someone else's engine, and no request can
ever trigger a download. On each machine that will serve:

```sh
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

Then decide, per host, how it holds them — its `residency`:

- **`pinned`** (the default) — the host is routable only while **the whole set is loaded**, and
  a model found evicted takes it out of routing. For a machine dedicated to serving. Keep the
  models resident rather than letting the engine unload them after a few minutes:

  ```sh
  curl http://127.0.0.1:11434/api/generate -d '{"model":"qwen2.5:7b-instruct","keep_alive":-1}'
  curl http://127.0.0.1:11434/api/embed    -d '{"model":"nomic-embed-text","input":["warm"],"keep_alive":-1}'
  ```

- **`on_demand`** — the host is routable once **the whole set is on disk**; the engine loads a
  model on first use and may evict it when the memory is wanted elsewhere. For a laptop that
  is also used for other work. The request that finds a model cold pays its load time — tens
  of seconds for a large model — so this is something to choose, not the default. Set it on
  the host in the configuration below: `residency: on_demand`.

Or skip the pulling altogether: run [`gpm-agent`](../agent/README.md) on the machine, name it on
the host as `agent:`, and the pool fetches what its model set needs and holds it as `residency`
says — after a plan has told you how many gigabytes that is.

Either way a host that does not hold the whole set stays out of routing, and the console says
which model is missing and whether it is missing from memory or from disk. That is the intended
behaviour, not a failure.

## 3. Write a configuration

Save this as `pool.yaml`:

```yaml
pool:
  name: default
  model_set:
    - qwen2.5:7b-instruct
    - nomic-embed-text

listen:  { host: 127.0.0.1, port: 8080 }   # the app-facing router
control: { host: 127.0.0.1, port: 8081 }   # the control API and the console

auth:
  app_keys_file:   ~/.config/gpm/default.app-keys
  admin_keys_file: ~/.config/gpm/default.admin-keys

engine: ollama

hosts:
  - id: laptop
    kind: local
    workers: 3
    transport: { type: http, base_url: "http://127.0.0.1:11434" }

  # A machine you own. `tunnel` keeps its engine off the network entirely: the pool holds an
  # SSH forward and dials its own loopback port.
  - id: workstation
    kind: fixed-remote
    workers: 4
    capabilities: [cuda]
    transport:
      type: tunnel
      ssh_host: workstation.local
      ssh_user: you
      ssh_key: ~/.ssh/id_ed25519
      remote_port: 11434
    # Optional: with gpm-agent running there (on its loopback), the pool learns what the machine
    # is and fetches the models itself. Forwarded over the same SSH connection.
    # agent: { remote_port: 8095, bearer_env: WORKSTATION_AGENT_KEY }
```

There is no `rented:` section, so **this pool has no way to spend money at all.**

## 4. Make two keys

```sh
gpm key create --role app -c pool.yaml      # for your applications
gpm key create --role admin -c pool.yaml    # for the console and the control API
```

Each key is printed once and stored only as a hash. The two roles are never interchangeable: an
application that can request a completion cannot open a lease or release a host. The app key is
required even on loopback, because any web page open in your browser can post to `127.0.0.1`.

## 5. Start it

```sh
gpm serve -c pool.yaml
```

That runs the router in this process and the supervisor beside it in its own. They share a
SQLite file and never call each other, so if the supervisor stops, routing carries on.

```sh
export GPM_ADMIN_KEY=<the admin key>
gpm status
```

Each host should reach `ready`. If one says `preparing`, it is reachable but does not hold the
whole model set yet — `gpm host-test http://host:11434 --workers 4` will tell you exactly
which step fails, including whether the engine is really serving requests in parallel.

## 6. Open the console

**http://127.0.0.1:8081/ui** — paste the admin key when it asks. It is held in the tab's memory
and sent as a header; nothing is written to storage or a cookie.

Everything the console does is also a CLI verb, so anything you can click you can script.

## 7. Point an application at it

The application installs the client, whose only dependency is `httpx`:

```sh
pip install "gpm-client @ https://github.com/tpinchasi/GPM/releases/download/v0.165.0/gpm_client-0.35.0-py3-none-any.whl"
```

```python
from gpm_client import PoolClient

pool = PoolClient()            # GPM_URL and GPM_API_KEY from the environment
reply = pool.chat("qwen2.5:7b-instruct", [{"role": "user", "content": "hello"}])
print(reply.content, "served by", reply.host, "as", reply.served_model)
```

```sh
export GPM_URL=http://127.0.0.1:8080
export GPM_API_KEY=<the app key>
```

`GPM_URL` is the pool's root. The `/v1` address works too, from gpm-client 0.8.1.

An application already written with OpenAI's or Anthropic's client keeps it: point it at the
pool and give it the pool's transport, and it waits and retries for capacity like the SDK does:

```python
import httpx
from openai import OpenAI
from gpm_client import pool_transport

client = OpenAI(base_url=f"{GPM_URL}/v1", api_key=GPM_API_KEY, max_retries=0,
                http_client=httpx.Client(transport=pool_transport()))
```

The pool speaks OpenAI's API and Anthropic's (`/v1/messages`), and passes requests through
untouched wherever the host speaks the same format. It adds only a few headers: which build
actually served the request, which host, how long it waited for a worker and, from a hosted
API, what it cost. [client/README.md](../client/README.md) has the rest.

## What you have now

- One endpoint and one key in front of every GPU you own, with strict priority: local first,
  then your remote machines.
- Applications that pause and resume instead of failing when everything is busy.
- A record of every request — which host, which build, how long it queued — holding no prompt
  or completion text.
- Nothing that can spend money.

## A pool with no machines

A pool need not hold a machine at all. With only hosted model APIs it is one URL and one key in
front of several providers, paid per token from one budget, and apps written against it keep
working unchanged once machines are added. [`server/examples/pool-hosted-only.yaml`](../server/examples/pool-hosted-only.yaml)
is such a pool, complete: OpenAI, Anthropic and Google Gemini as hosts of kind `hosted`, and
models for chat, structured output, pictures in a chat, pictures made from a prompt, speech,
transcription and clips.

```sh
export OPENAI_API_KEY=… ANTHROPIC_API_KEY=… GEMINI_API_KEY=…   # each provider's own key, never written in the file
gpm key create --role app -c pool-hosted-only.yaml
gpm key create --role admin -c pool-hosted-only.yaml
gpm serve -c pool-hosted-only.yaml
```

Put your providers' own model ids and prices in its catalog first: the file's are placeholders.
The console's *Providers → Add provider* writes the same entries for you, testing each key and
proposing each model's price.

What holds in such a pool:

- **Nothing is rented.** There is no `rented:` section, so there is no provider account and
  nothing that could rent; no lease is ever opened.
- **Every answer is paid from `pool.bursts.hosted.budget`** — at most `per_request` for one
  answer, `per_day` and `per_month` over time. Each request is held at its worst case before it
  goes, so the budget is never overrun; once it is spent, requests are answered
  `503 hosted_budget_spent` until the next day or month. At `alert_at` of a day's or month's
  limit, and at the limit, the pool records an event (`gpm events`, the console's event list).
- **`after_s: 0`.** A model no machine serves is sent to its provider at once anyway; with
  machines added later, `after_s` is how long a request first waits for one of them.
- **`pool.best`** names the model an app should use for chat, pictures, speech, transcription
  and clips — and, with `he:`, for Hebrew — which apps read from `GET /pool/status`
  ([spec/hosts-routing-capacity.md](spec/hosts-routing-capacity.md) §3.2).
- **What an app sends reaches the provider that answers it.** Keep data that must stay on your
  own machines away from such a pool.

## Next

- [hosted-apis.md](hosted-apis.md) — adding hosted model APIs (Anthropic, OpenAI, Ollama's cloud
  and others) for models you do not run, or as overflow, each paid from a budget you set.
- [quickstart-renting.md](quickstart-renting.md) — adding a marketplace provider, written
  around leases and caps first.
- [spec/app-contract.md](spec/app-contract.md) — everything an application can rely on.
- [threat-model.md](threat-model.md) — in particular, that the operator of a rented marketplace
  host can read everything sent to it.
