# GPM — GPU Hosts Pool Management

A layer that **serves inference to applications without the applications knowing where the
GPU is**. It keeps a pool of model-serving hosts — the local machine, fixed remote machines,
instances rented on GPU marketplaces (Vast.ai, RunPod, Verda), and hosted model APIs paid per
token — routes each request to a free worker on the best available host, and does the renting,
bidding, recovery and tear-down itself, inside spending limits an operator sets.

**Status:** released as a reusable framework under Apache-2.0; the newest release is on the
[Releases page](https://github.com/tpinchasi/GPM/releases). It has run against real marketplaces
and hosted APIs: capped live runs have rented hosts, served through the router, recovered from
real evictions unattended, spilled a burst to a hosted API and torn everything down. See
[STATUS.md](STATUS.md) for exactly where things stand and what has not been checked live.

## Install

Needs Python 3.11 or newer. Three packages: the server (`gpm-server`: the router, the
supervisor, the console and the `gpm` command), the client SDK (`gpm-client`), and the host
agent (`gpm-agent`, which the server also installs on rented hosts). They are attached to each
[GitHub release](https://github.com/tpinchasi/GPM/releases) with a `SHA256SUMS` file, and are not
on PyPI.

**To run a pool**, install the server and the agent from the newest release into a virtual
environment of their own:

```sh
python3 -m venv ~/gpm && ~/gpm/bin/pip install \
  https://github.com/tpinchasi/GPM/releases/download/v0.170.0/gpm_server-0.170.0-py3-none-any.whl \
  https://github.com/tpinchasi/GPM/releases/download/v0.170.0/gpm_agent-0.91.0-py3-none-any.whl
~/gpm/bin/gpm --version
```

Or from a clone, with [uv](https://docs.astral.sh/uv/) — the way to work on GPM itself, and what
[`deploy/gpm-deploy`](#deploy) builds a spending pool's release from:

```sh
git clone https://github.com/tpinchasi/GPM.git && cd GPM
uv sync                                        # everything, including the dev tools
uv run gpm --help
```

**An app only needs the client**, which depends on `httpx` and nothing else:

```sh
pip install "gpm-client @ https://github.com/tpinchasi/GPM/releases/download/v0.170.0/gpm_client-0.35.0-py3-none-any.whl"
```

Step by step, from nothing to a working pool: [docs/quickstart.md](docs/quickstart.md).

## Configure

One file describes the pool. Start from the example and edit it:

```sh
cp server/examples/pool.yaml pool.yaml
```

The parts that matter, and what each decides:

| Block | What it sets |
|---|---|
| `pool.model_set` | The models **every** host must hold before it is used. A request for anything else is refused, never loaded on demand |
| `catalog` | Logical names (`my-model:7b`) and the per-capability builds they resolve to, so one request serves an Apple-silicon build on the laptop and a CUDA build on a rented host |
| `hosts` | The machines you already have — local, or remote over `http`, `https` or an SSH `tunnel` — and hosted model APIs (`kind: hosted`) |
| `pool.bursts.hosted` | When requests may go to a hosted API, and the budget they are paid from: per request, per day, per month ([docs/hosted-apis.md](docs/hosted-apis.md)) |
| `listen` / `control` | Where the app-facing router and the operator control API listen. Loopback unless you give TLS — in the file, or at startup with `--tls-certfile`/`--tls-keyfile` or `GPM_TLS_CERTFILE`/`GPM_TLS_KEYFILE` ([§1.1](docs/spec/console-and-control-api.md#11-https-on-the-router-and-the-control-api)) |
| `auth` | Where the hashed key files live (below) |
| `rented` | Everything about renting: the provider accounts, the engine (and an image, to pin one), the offer policy, bidding ceilings, teardown timings, and the opt-in features — `allocation: dynamic`, `workers_auto`, `agent_on_rented_hosts` |
| `limits` | Pool-wide ceilings: how many rented hosts at once, and optionally an overall hourly burn |

Most of it can be set from the console instead — Providers, Rented capacity, Configuration —
which writes the same file through the same check. Check a change before it takes effect —
`plan` says what would differ, and loosening a ceiling has to be typed again:

```sh
uv run gpm config validate -f pool.yaml
uv run gpm config plan -f pool.yaml
uv run gpm config apply -f pool.yaml
```

### Keys

Three roles, never interchangeable. **Only hashes are stored**; each key is shown once, when it
is created.

| Key | Who holds it | What it opens | Where the pool reads it |
|---|---|---|---|
| **App key** (`gpma_…`) | Every application | The router: inference, and nothing else. **Required, loopback included** | `auth.app_keys_file` |
| **Admin key** (`gpmx_…`) | The operator | The control API and console: leases, renting, configuration. **Never reaches an app**, and an app key is refused here | `auth.admin_keys_file` |
| **Agent key** (`gpmg_…`) | One host's agent | That host's agent, and only from the pool | Named by `agent.bearer_env` on that host |

```sh
uv run gpm key create --role app                 # give this to an application
uv run gpm key create --role admin               # keep this to yourself
uv run gpm key list                              # fingerprints and when each was made
uv run gpm key revoke <fingerprint>
```

A provider account's credential, and a hosted API's key, are **never** written in configuration
and never placed on a rented machine. Type them into the console (*Providers → Add provider*),
where the supervisor keeps them in an owner-only file and sends each only to the address it was
saved for, or put them in the supervisor's environment: `VAST_API_KEY`, `RUNPOD_API_KEY`,
`VERDA_CREDENTIAL` (as `CLIENT_ID:CLIENT_SECRET`). What a rented host carries is the provider's
instance-scoped credential, which can only end that one instance.

## Run it

```sh
uv run gpm serve -c pool.yaml                  # the router, and the supervisor beside it
uv run gpm status                              # what the pool sees
```

`gpm serve` runs the router in this process and the supervisor in its own, sharing one SQLite
file. They never call each other: if the supervisor stops, the router keeps serving from the
last table it published.

Then open **http://127.0.0.1:8081/ui** for the console: hosts by tier, the provider accounts
and hosted APIs, leases with their burn-down, hosted spending against each budget, the live
market through your own offer policy, and every decision with the numbers behind it. Nearly
everything it does is also a CLI verb — `gpm lease`, `gpm host`, `gpm workload`, `gpm config`,
`gpm market`, `gpm spending`, `gpm plan`, `gpm down --all`.

### Deploy

**A pool that spends money runs a tagged release, not a working tree.** Build one, check it,
then point `current` at it:

```sh
deploy/gpm-deploy v0.170.0               # build it: git archive of the tag, its own venv
deploy/gpm-deploy v0.170.0 --activate    # and make it current
~/.local/share/gpm/releases/current/venv/bin/gpm --version
```

A release is a directory with its own virtual environment, installed **non-editable** from the
tag — so editing your checkout cannot change what is running. `--activate` is one symlink swap,
and rolling back is activating the previous tag, still sitting on disk beside it. A build that
fails to identify itself as its tag, or to pack its agent, is deleted rather than activated.

`gpm --version` tells you which release a process is running, or says plainly that it is a
development tree. Three live failures — a stale agent shipped to hosts, and twice a fix that
was committed but not running — all came from that state, and each was found only by a rented
host failing.

Then two processes, one directory, no services to install:

```sh
RELEASE=~/.local/share/gpm/releases/current/venv/bin
$RELEASE/gpm serve -c pool.yaml                  # both halves
$RELEASE/gpm supervise -c pool.yaml              # or: the supervisor alone, on its own machine
$RELEASE/gpm serve -c pool.yaml --router-only    # and the router alone, reading the same database
$RELEASE/gpm forwarder -c pool.yaml              # the SSH forwards, when forwarder.enabled (started by the supervisor by default)
```

During development, `uv run gpm serve -c pool.yaml` runs the working tree instead — convenient,
and it will tell you that is what it is doing.

- **Keep the database and `pool.yaml` together**, and back up the database: it holds the host
  table, the leases, the spend ledger and the decision log.
- **Only one supervisor may run per pool.** A second refuses to start, by a lock in the
  database, and says which process holds it.
- **The listeners are loopback by default.** Off loopback, the router needs TLS; a plain-HTTP
  listener with a key travelling over it is refused at load.
- **Restart when nothing is rented** where you can: a restart takes back its hosts, but the
  SSH tunnels to them are re-opened as it starts. Changes to the configuration, provider
  accounts and keys need no restart: the supervisor and the router follow the file. The
  listen addresses and TLS are the exception.

**Nothing rents until you say so.** A lease is the only thing that can spend, and one that may
rent cannot be opened without a dollar cap:

```sh
uv run gpm lease open --workers 4 --max-hours 2 --max-spend 5.00 --allow-rent
uv run gpm host prepare --max-spend 3 --max-hours 3 --when-ready join   # or one host, now
uv run gpm down --all                                                   # the panic button
```

## Use it from an application

An app knows one URL and one key:

```sh
export GPM_URL=http://127.0.0.1:8080
export GPM_API_KEY=gpma_…
```

```python
from gpm_client import PoolClient

pool = PoolClient()                            # reads GPM_URL and GPM_API_KEY
reply = pool.chat("my-model:7b", [{"role": "user", "content": "hello"}])
reply.content, reply.served_model              # what came back, and which build served it
```

The pool speaks OpenAI's API (`/v1/chat/completions` and the rest) and Anthropic's
(`/v1/messages`), so OpenAI's and Anthropic's own clients work against it too, with any model in
the pool. An answer from a hosted API says what it cost (`reply.cost_usd`).

The SDK waits and retries for capacity by default, and raises rather than waiting where waiting
cannot help. [client/README.md](client/README.md) covers the transport, the retry policy, the
errors, streaming, the other clients, workloads and their budgets, and what each answer tells
you.

Every model in the pool's set must already be loaded on a host before that host is used: the
pool verifies a host's engine, it never configures it, and no request ever triggers a pull.

### Tests

```sh
uv run pytest                                  # the default suite: no GPU, no cloud account
uv run pytest -m simulation                    # whole-pool scenarios against a moving market
uv run pytest -m integration                   # opt-in, needs a local Ollama holding the models
```

The **[simulation](docs/simulation.md)** runs the real router and supervisor against a market
that moves under them — load that climbs and stops, machines that come and go, hosts taken away
mid-answer, a provider that goes quiet, a supervisor restarted under traffic. It is the merge
gate for a change to renting, allocation or recovery: CI runs it on a pull request that carries
the `simulation` label, and on every supported Python weekly and on request. Every pull request
gets the default suite, lint, the version check, the secret scan and the dependency audit;
one that changes only documentation gets the secret scan and the version check (and the simulation,
if labelled).

## Layout

| Path | What it is |
|---|---|
| [client/](client/) | `gpm_client` — the SDK an app depends on. One dependency: `httpx`. **[How to use it](client/README.md)** |
| [agent/](agent/) | `gpm_agent` — the optional host agent: tells the pool what a machine is. [Design](docs/spec/host-agent.md) |
| [mcp-server/](mcp-server/) | `gpm_mcp` — an MCP server over stdio that gives an agent the pool's abilities as tools, with one URL and one app key. **[How to use it](mcp-server/README.md)** |
| [examples/](examples/) | Small programs against a pool: a question about a picture, speech to text, ranking, the OpenAI client with the pool's waiting |
| [server/](server/) | `gpm_server` — the router, the engine adapters, the `pool` command |
| [tests/](tests/) | The default suite against a fake engine and a fake provider, the opt-in suite against a real Ollama, and [the simulation](docs/simulation.md) |

## Licence

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions need a Developer
Certificate of Origin sign-off (`git commit -s`); see [CONTRIBUTING.md](CONTRIBUTING.md).
Security reports go through [SECURITY.md](SECURITY.md), never a public issue.

## Docs

Start with the overview, then the quick start. The specification is generic and names no
adopter.

| Doc | What it is |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | Install, configure and start a pool over machines you already have — nothing able to spend |
| [docs/quickstart-renting.md](docs/quickstart-renting.md) | Adding rented capacity: provider accounts, limits first, the market, one host, then unattended |
| [docs/hosted-apis.md](docs/hosted-apis.md) | Adding hosted model APIs, their prices and the budgets they are paid from |
| [docs/on-prem.md](docs/on-prem.md) | A pool over GPU servers you own, on a network without internet: hosts from an inventory, the pool's lookups off, each agent's internal mirrors |
| [docs/trained-models.md](docs/trained-models.md) | Serving models you trained — an ONNX file or a container image — with their inputs and outputs declared |
| [client/README.md](client/README.md) | The client SDK, for application developers |
| [mcp-server/README.md](mcp-server/README.md) | The MCP server: the pool's abilities as tools for an agent, and how to register it |
| [STATUS.md](STATUS.md) | Where the project stands, what is decided, what is open, what to do next, session log |
| [docs/overview.md](docs/overview.md) | The concepts in one read: pool, hosts, workers, model set, routing priority, leases, the two processes, the SDK, the console |
| [docs/models-beyond-chat.md](docs/models-beyond-chat.md) | Speech to text, pictures in chat and ranking: which engine serves what, setting each up — whisper.cpp on a Mac included — and what an operator is told when a configuration cannot work |
| [docs/spec/app-contract.md](docs/spec/app-contract.md) | What an app relies on: the engine API plus a small pool dialect, keys, the client SDK and its default wait-and-retry, the time budget |
| [docs/spec/mcp-server.md](docs/spec/mcp-server.md) | The MCP server, `gpm-mcp`: its tools, settings, the key's rules, files in and out, errors and waiting |
| [docs/spec/hosts-routing-capacity.md](docs/spec/hosts-routing-capacity.md) | Host kinds, transports and states; workers per host; the pool's model set; logical model names resolved by host capability; runtime classes; routing |
| [docs/spec/supervisor.md](docs/spec/supervisor.md) | Process layout, leases, cost controls and spend reconciliation, renting, bidding, evictions, the dead-man timer, preparing a host on request, tear-down, configuration sketch |
| [docs/spec/plugin-interfaces.md](docs/spec/plugin-interfaces.md) | The three extension points — provider, engine, strategy — with guarantees, declared capabilities and the fake provider |
| [docs/spec/console-and-control-api.md](docs/spec/console-and-control-api.md) | The operator console's rules and screens, test-connection, live market preview, the control API |
| [docs/simulation.md](docs/simulation.md) | The whole-pool simulation: what it runs, the thirteen scenarios, what every run must hold to, and the faults it has already found |
| [docs/stories/README.md](docs/stories/README.md) | The planned features, one story each: the evidence behind them, the design, what each gives up |
| [docs/roadmap.md](docs/roadmap.md) | v1 scope, the four build phases and their exit criteria, deferred requirements, open questions |
| [docs/decisions.md](docs/decisions.md) | Every decision, numbered: what, why, what was rejected; verified facts and unverified assumptions |
| [docs/threat-model.md](docs/threat-model.md) | Assets, actors, threats with mitigations and residual risk, deliberate non-goals |
| [docs/release-checklist.md](docs/release-checklist.md) | What must be true before the first public commit, and at every release |
| [docs/build-or-adopt.md](docs/build-or-adopt.md) | The comparison with existing routers and orchestrators that GPM was built on (D25) |
| [docs/adopters/](docs/adopters/README.md) | Writing an adopter guide — kept in the adopter's own repository |
