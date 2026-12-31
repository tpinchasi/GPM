# Specification — Hosts, Capacity, Model Resolution and Routing

> Reasons for each rule are in [../decisions.md](../decisions.md) (D2, D4–D6, D9, D13, D22, D23).

## 1. Hosts

### 1.1 Host record

| Field | Meaning |
|---|---|
| `host_id` | Stable name within the pool |
| `kind` | `local` / `fixed-remote` / `rented-interruptible` / `rented-on-demand` |
| `provider_ref` | The provider's own identifiers, for rented hosts (instance, machine, offer) |
| `transport` | How it is reached: `tunnel`, `http` or `https` (§1.3), and the resulting URL and auth headers the router dials |
| `capabilities` | What the host can run — a set of labels such as `apple-silicon`, `cuda`, `fp8` — and how each was learned (§4.2) |
| `variants` | Per logical model: which build this host serves, its runtime class, whether it enforces structured-output schemas |
| `priority` | Routing tier; lower is used first. Defaults by kind: `local` 0, `fixed-remote` 10, `rented-interruptible` 20. Overridable per host |
| `workers` | The host's workers and their states (§2) |
| `state` | §1.4 |
| `cost` | Hourly rate, estimated spend, provider-reported spend, the lease it is charged to |
| `measured` | Rolling throughput, latency, failure and corrupt-output counts |

### 1.2 Kinds

| | `local` | `fixed-remote` | `rented-interruptible` |
|---|---|---|---|
| Exists because | it is configured | it is configured | a lease needed capacity, or an operator prepared it |
| Pool creates / destroys it | no | no (optional start / stop / restart commands) | yes |
| Pool configures its engine | no — verified, not set | no — verified, not set | yes, at creation |
| Can disappear without notice | rarely | rarely | yes — outbid at any time |
| Treated as always up for routing | yes, but still probed | no | no |

**Both rented kinds are supported** (D52), chosen by `rented.mode`: `interruptible` bids and
can be outbid; `on_demand` pays the listed price and cannot be; `cheaper` — the default, where
the file names none (D320) — looks at both and lets ranking decide, so the pool rents whichever
is expected to cost least, within the same caps and ceilings. A fixed price is never bid down
— above a ceiling it is refused, because offering a marketplace less than it asks does not rent
the machine — and a non-interruptible host that stops was not outbid, so it is released rather
than re-bid on. A provider that sells
none of the listings the mode searches for — one declaring no interruptible offers, under
`interruptible` — is not asked, and the market view, the decision log and the plan say so; a
file in which no enabled provider sells them is warned of (D317).

**The mode is a default, not a fence** (D55). It governs what the pool rents by itself — overflow
under a lease, recovery after an eviction. An operator preparing a host may name a `kind`, or
one particular offer from the market view, whatever the mode; so one pool can hold on-demand
hosts and bid hosts together, and each reports which it is (`interruptible`). A chosen offer
goes through every filter, ceiling and cap any other offer does, and if it cannot be rented —
gone, outbid, or no longer passing — nothing is rented instead.

**A hosted model API is a host of kind `hosted`** (D164): OpenAI, Anthropic's OpenAI-compatible
endpoint, Together, Ollama's cloud, or any other that serves the OpenAI-shaped `/v1` paths, reached
with an API key. It is written with the fields every host has: an `https` transport whose
`base_url` is the provider's whole OpenAI base (`…/v1`, or Groq's `…/openai/v1`), and `workers` —
its rate limit, as requests in flight. Its key is typed into the console's Providers screen and
kept in the credential store, bound to that `base_url` (providers.md §10, D171) — or, where the
transport names `bearer_env`, read from that variable instead. Its engine is `openai-api`, the same for every provider; it has no agent, no tunnel and no
`residency`. Nothing is pulled, loaded, rented or released on it; the supervisor asks its
`/v1/models` for health and its models, which spends nothing. Each catalog variant for it names the
provider's name for the model, the kinds it serves there, and its price (§4.1); it holds only such
variants (`engine: openai-api`) — one that names no engine is a machine's, never a provider's.
A chat request to OpenAI's own API (`base_url: https://api.openai.com/v1`) has its `max_tokens`
sent as `max_completion_tokens`, which every OpenAI chat model takes and its newer and reasoning
models require, so an app need not know which OpenAI model a pool name stands for; where the
request names both, `max_completion_tokens` is kept and `max_tokens` dropped. Other providers are
sent the field as the app wrote it (D381).

**A hosted API speaking Anthropic's Messages format is `engine: anthropic-api`** (D169, D170) —
Claude, at `https://api.anthropic.com/v1`, and any provider serving `/v1/messages` the same way. A
provider that speaks both formats is two hosts, one per engine. Claude is reached only so:
Anthropic's OpenAI-compatible layer does not cache at all, and is retired. The pool asks for
Anthropic's 5-minute prompt cache on every request that carries no cache mark of its own — one
top-level `cache_control`, renewed free on each use — unless the host says `cache_prompts: false`;
its builds carry `price.cache_write` (and `cached_input`, a cache read).

```yaml
  - id: anthropic
    kind: hosted
    engine: anthropic-api
    workers: 8
    transport: {type: https, base_url: https://api.anthropic.com/v1, bearer_env: ANTHROPIC_API_KEY}
# catalog: the provider's name for the model, and its prices per million tokens, from its price page
  chat-large:
    variants:
      - {tag: <provider model id>, engine: anthropic-api,
         price: {input: <in>, cached_input: <cache read>, cache_write: <5-minute write>, output: <out>}}
```

**A pool may hold hosted hosts alone** (D373): no machine of its own and no `rented:` section, so nothing
that could rent and no lease. Every answer is then a hosted API's, paid from the hosted budget (`pool.bursts.hosted`, or a
workload's); every rule below that speaks of machines holds over none of them. `server/examples/pool-hosted-only.yaml` is
such a pool.

**Ollama's cloud is reached only this way** (D168): a host at `https://ollama.com/v1`, priced like
any other. A machine's build, or a model in the set with no catalog entry, naming a `:cloud` or
`-cloud` tag is refused by the configuration — a signed-in Ollama would bill it to its account
with no budget counting it. Every Ollama the pool starts runs with `OLLAMA_NO_CLOUD=1` (the agent's,
and a rented machine's), and from any Ollama — one an owner runs signed in too — a cloud model it
lists is never taken for one on its disk, so no request is routed to it. Where several
providers serve one model, each variant names its provider in `requires` and each hosted host
says which it is in `capabilities` (§4.4).

```yaml
  - id: together
    kind: hosted
    workers: 8
    capabilities: [together]
    transport: {type: https, base_url: https://api.together.ai/v1, bearer_env: TOGETHER_API_KEY}
    models: [llama-3.3-70b]
```

What the router does with a provider's refusal, request by request: **busy** (429, 502, 503, 529;
a 429 whose `status` is `RESOURCE_EXHAUSTED` is busy though it says "quota" and "billing", D223 —
unless its limit is nothing, `limit: 0` or a `QuotaFailure` of `quotaValue` 0: then the request is
tried on another host and that host is not cooled, D229) cools that host until its `retry-after` (5 s where it gives none) and the request waits for it or
takes another worker; **out of money** takes the host out of routing — never retried as busy —
until the operator says its money is back (**Money is back** on the console, `gpm host
funds-restored <id>`, `POST /pool/hosts/{id}/funds-restored`): the router publishes what the
provider said with its counters, the supervisor publishes the operator's word in the host table,
and the router routes to the host again on reading a word newer than the refusal. A refusal after
that takes it out again; a refusal is charged nothing. Where only hosts out of money could serve a request, its `503` says so, and is said `final` where nothing else — no machine of the pool, no hosted API with money — could ever serve it (D380; app-contract.md, its status codes). A router restarted forgets the mark, and
tries the provider once more. **A balance at $0** (D188, providers.md §12) takes it out the same way:
the supervisor writes it in the host table and clears it when the balance is above $0 again; the
operator's word newer than it wins, and a router restarted reads it again. **A refusal on content
grounds** — the provider's safety system would not make a picture (D383) — is the request's own and
final: answered `422 content_refused` (app-contract.md, its status codes), never tried on another host,
and nothing is marked on the host — no cooling, no failure, no out-of-money mark. Anything else is the request's own, returned to the app as the
provider said it and charged nothing.

### 1.3 Transports

Transport is a property of the host, independent of its kind. The router only ever sees a URL
and optional headers.

| Transport | How the router reaches the engine | Auth | Typical use |
|---|---|---|---|
| `tunnel` | A supervised SSH local forward on a local port fixed for the host's life, re-resolved from the provider on every reconnect — kept by the supervisor, or, with `forwarder.enabled`, by `gpm forwarder`, which outlives it (D110) | SSH key | Default for rented hosts; the engine is never exposed |
| `http` | Direct URL | Optional bearer / basic header | Private network or VPN |
| `https` | Direct URL, TLS verified by default; private CA file and client certificate supported | Bearer / basic header, or mutual TLS | An engine behind a reverse proxy |

- Inference engines generally have no authentication of their own. A plain-`http` host on a
  public address with no auth header is **refused at configuration load** unless that host sets
  `allow_insecure: true` — a visible, deliberate choice, never an accident.
- Secrets are referenced by environment variable or file path, never written in pool
  configuration, and never sent to a browser.
- Failures are classified identically across transports, so host states do not depend on which
  is used. For `tunnel`, "tunnel down" and "host gone" are told apart by asking the provider.
- For `tunnel`, a host's SSH key is recorded on first connection and checked on every later one,
  in a known-hosts file the pool owns; the address always comes from the provider's
  authenticated API, never from the host itself. The forward is the `ssh` client run and
  supervised as a child process, reconnecting with back-off on a local port that is fixed for
  the host's lifetime, and it binds loopback only. The back-off is forgiven only once a forward
  has held for 30 s (D60): one that comes up and dies at once would otherwise reconnect every
  second, and a provider answers that by throttling authentication.
- For rented hosts on `http` / `https`, the start-up script must put an authenticating proxy in
  front of the engine. `tunnel` needs none of that, which is why it is the default.

### 1.4 Host states

```mermaid
stateDiagram-v2
    [*] --> requested: lease overflow, or operator "prepare"
    requested --> scheduling: bid placed
    scheduling --> released: bid lost
    scheduling --> preparing: instance running
    preparing --> ready: a model it can serve — loaded (pinned) or on disk (on-demand); a rented host, its whole set
    ready --> unreachable: probe fails N times
    unreachable --> ready: probe recovers
    unreachable --> recovering: provider reports outbid / stopped
    recovering --> preparing: back on the same machine, disk kept
    recovering --> released: replaced by another host
    ready --> quarantined: corrupt output, or a resident model evicted (pinned hosts)
    quarantined --> preparing: engine restarted, set reloaded
    quarantined --> released: did not clear
    ready --> draining: idle, overflow gone, lease ended, operator
    draining --> parked: stop and keep the disk
    draining --> released: destroy
    parked --> scheduling: restarted for a lease
    parked --> released: park limit reached, or destroyed
    ready --> disabled: operator
    disabled --> ready: operator
    released --> [*]
```

`local` and `fixed-remote` hosts move only among `ready`, `unreachable`, `quarantined`,
`draining` and `disabled`. Only `ready` hosts receive requests, and each request only where its
model can be served (§3, D277). `parked` means stopped by the
pool with disk and models kept: not routable, billing storage only.

**`disabled` — out of service — gives the machine's memory back** (D306). Routing to it stops at once; the
requests already on it finish. Once the router can send it nothing more and none is on it, its agent
unloads every model it holds for the pool and keeps each on disk, and keeps its engine from loading
one until the host returns — through an agent restart too. An operator returning it gets its pinned
models loaded again and its engine started at once, whatever had stopped it. A host with no agent,
or one whose agent does not manage its models, keeps what it holds, and says so
([supervisor.md](supervisor.md) §3.4).

## 2. Workers

A **worker** belongs to one host and serves one request at a time. It is a first-class object —
`<host>/w3` — with a state (`idle`, `busy`, `draining`, `disabled`), the request it is serving,
and its own counters.

- **Dispatch is a pull.** A request goes to an idle worker on the highest-priority eligible tier
  (§5). If none is idle it queues, and the next worker to free up takes the oldest request it is
  eligible for. Priority and queueing are one mechanism.
- **Resizing is graceful.** Reducing a host's worker count marks the surplus `draining`; they
  finish their current request and stop.
- **Every worker is visible** in the console with what it is doing.

*(A pool worker is serving capacity on a host. It is unrelated to any "worker" processes an app
may run for its own concurrency, and distinct from the engine's internal parallel slots, which
are the mechanism a worker maps onto.)*

### 2.1 How many workers a host has

The count is the smallest of three numbers — the hardware class's ceiling is an upper bound,
not a target:

```
workers(host) = min( capacity profile maximum   — what this hardware class can usefully run
                   , memory ceiling             — what fits, for the pool's model set and context
                   , operator override )        — an explicit lower number, if any
```

1. **Capacity profile** — a table matched on what the host reports (chip, or accelerator name
   and memory). First match wins; a host may name a profile outright. *Illustrative:* a
   laptop-class Apple-silicon machine → up to 3; an ~80 GB datacentre card → up to 6.
   A profile matches **either** way (D88):
   - `match.hardware` — the market's whole string, e.g. `"2x RTX PRO 6000 WS"`, compared whole
     and case-insensitively. `max_workers` is that machine's total.
   - `match.gpu` — the **card**, e.g. `"RTX PRO 6000 WS"`, whatever the machine holds of it.
     `max_workers` is then **per card**, multiplied by how many there are and held at 64 per
     host: two cards run twice the work, and a second card left idle is what its price was not
     paid for. Naming a card in `hardware` matches nothing, silently — which is why `gpu`
     exists.
2. **Memory ceiling** — engines typically reserve worst-case context memory for every parallel
   slot and evict a model when the *predicted* total exceeds memory, regardless of actual use.
   The ceiling therefore depends on the model set and context length, not only the card:

   `ceiling = (usable memory − fixed overhead) / (memory per worker at the pool's context length)`

   operated at a fraction below the ceiling (default two-thirds), because beyond a knee extra
   concurrency adds latency without throughput. The constants are **calibration entries keyed by
   model set**, since they are only valid for the set they were measured on.
3. **No profile and no calibration → 1 worker**, flagged in the console. The pool does not guess
   upward.

**Built for hosts the pool rents (D45).** A profile matches on the *offer* — its hardware as the
market lists it, compared whole (so two of a card is not one of it), its memory, the rented
capabilities — and is decided **before the bid**, so the engine is launched with that
parallelism and the number is real. The number is then stored with the host and survives a
supervisor restart; editing the profiles later does not reach a host already running. It changes
only when an operator resizes that host (§2.3). With no match, a rented host runs `rented.workers`
**per card** — times the cards the offer lists, held at 64, like a profile that names the card
(D107) — marked as the default wherever it is shown. The market preview shows what each offer
would run. For vLLM the launcher runs a copy of every model on each card, so the number is real
for every model. **For Ollama too** (D190, D329): a machine with more than one NVIDIA card,
or more than one AMD card of one product, runs an Ollama server on each card behind the agent's
router, each given its share of the host's workers, where the models it holds fit one card (D191 —
on a rented host, as the pool judges from every model's known size and the cards its agent counts
for the host's platform); where they do not, or AMD's cards are of more than one product — a
processor's own graphics among them — one server spans every card, as Ollama always ran.

Worker counts are recomputed when the pool's model set or context length changes — never per
request.

### 2.2 Keeping the engine in step

A worker is only real if the engine can run that many requests at once.

- **Hosts the pool creates**: engine parallelism and context length are set at creation to match,
  and stay in step afterwards — a resize relaunches the engine rather than changing the count
  alone (§2.3). Every restart of such a host's engine the pool asks for — the start once its
  weights are on disk, a resize, Ollama's start per card — carries the pool's
  `rented.context_length`, the length it was created with: the agent writes the engine's numbers
  afresh, and an engine given no length starts at the model's own, which on a long-context model
  needs more cache than the card has.
- **Hosts the pool does not create**: the pool cannot set engine parallelism and engines often do
  not report it. Left at a lower default, extra requests silently queue *inside the engine* and
  every latency figure lies. So **test connection** includes a concurrency check — *n* short
  generations at once, wall time compared with one; near *n*× means the engine is serialising —
  and tells the operator what to set.
- **Step down on evidence, never up.** If a resident model is seen evicted, or latency climbs
  with concurrency while throughput stays flat, the supervisor removes one worker and logs why.
  Raising a ceiling is an operator decision. *(Evidence-based step-down and calibration runs are
  post-v1; v1 uses profiles, the formula and overrides.)*

### 2.3 Resizing a host that is already running (D56)

An operator may change a rented host's worker count without replacing the host. The two
directions are not symmetric, because only one of them needs the engine to change:

- **Lowering** takes effect immediately. The surplus workers go `draining`, finish what they are
  serving and stop (§2). The engine keeps its larger parallelism; the pool simply stops using it.
  Nothing in flight is disturbed. This is also how an operator steers traffic away from a host
  that is serving badly without giving it up.
- **Raising** relaunches the engine, because parallelism is fixed when the engine starts. The
  host drains first, so no request in flight is failed; the engine is relaunched with the new
  numbers; the pinned model set is loaded again from the host's own disk — no download — and the
  host returns to `ready`. It is out of service for roughly a minute — longer for a large model —
  reported as a stage like any other preparation.

  The relaunch is made once the host's agent has run its restart with the new numbers, whether or
  not the engine answers by the time the agent stops waiting for it (`restart_timeout_s`, which
  may be shorter than a large model's load). From then the host runs the new count: it is stored
  as what the engine was launched for, the host goes `preparing` — its clock to be ready starting at the
  relaunch — and the readiness probe returns it to `ready` at the new count once the engine holds
  its model set again, or it is given up at `max_preparing_minutes` like any host that does not
  get ready. Its lease's caps apply throughout. A relaunch **not** made — the agent refusing or
  busy, unreachable, the pool's wait for its answer running out, or the restart failing on the
  machine — changes nothing: the host keeps its count and what its engine was launched for, and
  the operator is told why.

What reaches the host is a closed set of bounded whole numbers — `workers`, `models_held`, and
`context` (the pool's `rented.context_length`, §3.1) — exactly as for a delegated host (D41). The relaunch is performed by the
start-up script the pool installed when it created the host; the pool never sends a command, a
path or a URL. The operator asks with `gpm host resize <id> --workers N`; a **raise** relaunches
that host's engine, so the host id is typed again, and the host holds its model set once more
before anything is routed to it. A host with no agent can be lowered but not raised, and says so.

The new number is bounded by the memory ceiling of §2.1 and stored with the host, so an
adoption after a supervisor restart restores what the engine was actually started with. It is an
operator's act and never the supervisor's own pass: a relaunch stops a host serving, and
evidence-based resizing stays post-v1 (§2.2).

### 2.4 Automatic adjustment (D67, D68, D75)

Opt-in: `rented.workers_auto`. A host **starts** at its capacity profile's number — **six where no
profile matches** — and finds its own from there, in both directions.

The engine is launched at the most the machine can really hold: the memory ceiling of §2.1, or
`workers_auto.max` (default 16) where that is lower. The pool uses that many workers or fewer, so
workers stay real — they never exceed what the engine runs — and every adjustment is a change of
router slots: instant, graceful, no restart.

A host that is far worse value than the rest is **given up rather than shrunk** (D75). Its cost per
unit of work is its hourly price all-in over the tokens a second it serves *while serving* — the
tokens of the model it served most in the window, over the time it had one of those answers in
hand, counting only answers that generated tokens and did not fail — so a host the router simply
sent less work, or one ready only late in the window, is not taken for a slow one. It is compared
with the **median of the other ready hosts serving the same model for the same demand**: a larger
model is slower everywhere, a workload sending long prompts for short answers serves fewer tokens
on any machine, and a dear market has no bad host, only dear ones. A host is judged only once its
worker count has stood unchanged, and it has been ready, for `replace_after_s`: one still being
raised runs fewer answers at once and serves fewer tokens a second for that alone — until then it
is a yardstick for the others, not a candidate. A host holding several models is not judged.

Where a host stays worse than `replace_above_factor` (3×) of that median for `replace_after_s`
(600 s), judged on `replace_min_requests` (20) answers or more, it is drained and its machine
avoided for the rest of its lease's hours — remembered across a restart, from the event log; not
where the provider's id names a class of machine rather than one, which would bar the good hosts
of that class too. The ordinary allocation path rents a replacement *when the demand needs one*:
if the hosts left carry the load, none is rented. Bounds: one at a time — none while another is
draining or a host of its demand is coming up, and none on a lease until a host on it has become
ready since the last; at most two on one lease; never the last ready host of its demand; never
without a lease open for renting whose budget left (after the cap's margin) and hours cover the
replacement's download and the time it takes to become ready. On while `workers_auto` is
(`workers_auto.replace_bad_value`, default on); each host given up is said in the event feed as
`replaced_for_value`, with its ratio.

A host steps **up** by one when it is saturated, requests are waiting, and its last step up raised
throughput by `min_gain`. It steps **down** by one when throughput stayed flat after its last step
up, when a resident model was evicted, or when its service time is far above the pool's median
for the same model. One change per host per window; never above the launch bound, never below
one. A profile's number is therefore a starting point and the evidence for it, not a cap; an
operator who wants a hard limit sets `workers_auto.max`. What a host settles on is kept in the
machine history, so that machine's next rental starts from evidence. This replaces §2.2's "never
up" for pools that enable it.

**What it measures**, all of it written by the router on the request path's edges: the tokens the
engine reports it generated, per host and per window; the host's median service time for the model
it served most, against *the pool's* median for that same model — a pool where everything is slow
has no slow host, only slower hardware; whether a model the pool requires was seen to leave
memory; and whether requests are waiting anywhere, since raising a host nobody queues for buys
nothing. A host already at one worker that still struggles is not lowered further: that it may
not be worth keeping is the tear-down's decision, not this one.

## 3. The pool's model set

A pool declares **the set of models it serves**. How that set is spread over its hosts is
`pool.models_per_host` (D89):

| `models_per_host` | What each host holds | For |
|---|---|---|
| `all` (default) | The pool's whole set. Any ready host serving a model can take its requests | The original rule (D23). One engine process holding everything, nothing ever swapped |
| `declared` | The models that host declares — `models:` on a configured host, `rented.models` for hosts the pool buys. **A host may declare several**; absent, it holds the first model in the set it can serve | An engine that serves **one model per process**; and keeping a 0.3 GB embedding model off a card rented for a 26 B one |

Both keep the property the original rule was bought for: **a host holds its models permanently
and nothing is ever swapped out.** What `declared` changes is only that the set is whole across
the pool rather than on every machine.

With `declared`, `rented.models` is the set the pool may rent **for**, and each machine it buys
is given **one** of them where its engine serves one model per process — whichever model has the
fewest hosts serving it, ties going to the order the operator listed them (D94). A host is
prepared only for what it was bought for, and **ready when it holds that** — not the whole rented
set, which no host holds when each is bought for one model (D97); one bought before the pool
assigned models keeps the whole rented set.

A host *asked* for more models than its engine can hold at once is refused at load, whether that
comes from `all` or from naming several in a host's own `models` — **unless the machine runs a
router in front of several engine processes** (`rented.engine_proxy`, D96). That is the other
shape: every model on one machine, each in its own process, one port for the pool to dial. It
costs what it sounds like: the accelerator's memory is split between the processes at launch, so
the largest model gets a fraction of the cache it would have had to itself.

Which model a new rented host is bought for (D95): a model **no host serves at all** first —
availability before capacity, since no throughput elsewhere makes up for a model that cannot be
served — then, among covered models, the one whose requests are queueing most. A host that is
the only one serving one of its models is **never torn down** — except where its only such
models are ones no machine of the operator's in service holds: such a host goes once unused, and the model's next request
rents a machine back (D315, [supervisor.md](supervisor.md) §5.2).

With `declared`, the pool **refuses at load** any configuration where some model in its set would
be held by no host — the only other symptom would be a 503 for that one model, long after the pool
looked healthy, with nothing saying why. A disabled host covers nothing.

### 3.1 Model profiles (D111)

What a rented machine holds is said with **model profiles**: a named set of models, each with
the build a machine fetches for it.

```yaml
rented:
  model_profiles:
    chat:      { gemma4:26b: nvidia/Gemma-4-26B-A4B-NVFP4 }
    chat-fp8:  { gemma4:26b: RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic }
    small-mix: { gemma4:e4b: google/gemma-4-E4B-it, nomic-embed-text:latest: nomic-ai/nomic-embed-text-v2-moe }
  rent_profiles: [chat, small-mix]      # what the pool may rent hosts as, in preference order
  split_across_cards: { chat-fp8: 2 }   # cards each copy spans (D114); unnamed profiles: 1
  profile_accelerators: { small-mix: [rocm] }   # the platforms a profile's machines are searched on; unnamed: the pool's
  profile_images:                       # a profile's own image, pinned by digest; unnamed: its engine's
    big-moe: { image: "vllm/vllm-openai:custom-moe@sha256:<64 hex>", capabilities: [] }
  profile_engine_options: { big-moe: [expert_parallel] }   # beside engine_options, for its machines alone
  profile_offer_policy:                 # a profile's own offer-policy values; what it does not name is the pool's
    small-mix: { max_all_in_hourly: 0.25 }
    big-moe:   { max_all_in_hourly: 4.00, min_download_mbps: 800, allowed_countries: [EU] }
```

- **Each machine is bought as exactly one profile**, and holds exactly its builds — whatever the
  catalog lists first for that model. Which one: a profile holding a model no host serves first
  (the first such model, in the order profiles are listed), then the profile whose models'
  requests are waiting most, then the one with the fewest hosts. The same model may have a
  different build in different profiles. A host on its way counts as serving its models; where the
  shared lease rents one machine at a time, a profile with a machine on its way is passed over while
  another has none (unless requests wait only for profiles with one on its way), so machines of
  different profiles come up side by side (D213, supervisor.md §5). A machine rented for a model
  asked for that only a rented machine serves is bought as the first profile holding that model,
  in the order listed, that a machine can be rented as (D315, supervisor.md §5.2).
- **A profile of one model is a host per model; a profile of several puts them on one machine**,
  each in its own process behind the machine's router where the engine serves one model per
  process (D96) — decided per machine by what it holds, not by a switch for the whole pool.
- **What a profile holds sets the least card and disk searched for** (supervisor.md §6.1).
- **A profile may be split across cards** (D114): `split_across_cards` gives it N — 1, 2, 4 or 8 —
  and a machine bought as it runs one copy of its models per group of N cards, each model split
  across the group by the engine (vLLM's tensor parallelism), each card holding 1/N of every model.
  This is how a model larger than any one card is served. The search asks for whole groups of N
  and the card a 1/N share needs. Refused at load for an engine that cannot split a model on
  request, and beside an operator's own `engine_start`. A small model in a split profile is split
  too; give a large model a profile of its own to avoid that.
- The file refuses: a rented profile that is not defined; a profile holding a model outside the
  set; a build the catalog does not list for that model, or one its profile's engine cannot run; naming
  `rented.models` beside `rent_profiles`; and a model in the set held by no configured host and
  no rented profile.
- **A profile may list its models alone** (D211): `chat: [gemma4]`, where each model has exactly one
  build a rented machine can run (a build naming no engine counts; a hosted API's, or one for an
  engine whose server a machine's own agent starts (D148), does not). The file
  is read as if each model's build were written. A model with several such builds needs the build
  said, and listing it alone is refused with the builds to choose from; one with none is refused.
  Both forms may sit in one file.
- **A profile's engine is its builds'** (D211): the one engine its builds name. A build naming no
  engine is any machine engine's and goes with the others; a profile none of whose builds names one
  runs `rented.engine`. Where renting is set up (D172), a profile whose builds name two engines is
  refused — a machine runs one engine — as is one whose engine no rented machine runs (a hosted
  API, `auto`, an engine started by a machine's own agent). While renting is not set up, the file
  is read as before, by `rented.engine` alone. Machines of an
  engine other than `rented.engine` start as `rented.engine_setup.<engine>` says (`image`, `images`,
  `engine_start`, `engine_options`, `engine_port`, each as its top-level namesake), or with that
  engine's defaults where it has no entry; the top-level fields are `rented.engine`'s setup, so
  naming `rented.engine` under `engine_setup` too is refused, as are `auto`, a hosted API, `container`
  (its build carries its image and start) and an engine not installed. Each engine's setup is held
  to that engine as `rented.engine`'s is: its options, its images' words, its start's words, what its
  builds need of the image.
- **Profiles on several engines are rented side by side** (D211). Each machine is searched for,
  imaged, started and recorded with its profile's engine: the card and disk its builds need, its
  engine's image (a container profile's build is its image, D183) and least driver, that engine's
  start, options and port, and the agent and weights its engine needs. What a host runs is kept in
  its record (`engine`, `engine_port`, D93), so a restarted supervisor, a restart, and the router's
  host table follow the machine, not what the pool buys now. A workload group's machine runs the
  engine its builds name the same way; a workload without a profile is given `rented.engine`'s
  builds, and rents that engine's machines. `rented.engine_proxy` is `rented.engine`'s setting: a
  machine of another engine runs the router in front of one process per model only where it holds
  several models under an engine that serves one per process (D96, D111). Several container
  images are several profiles, one model each, whatever `rented.engine` is: each machine starts
  from its own profile's build, with its start, port and registry login. Where the pool rents by
  profile, the router counts a rented machine as a possible holder of a model only as some defined
  profile names it (a workload may name any), or as a workload without a profile would rent it —
  the build a workload's own rule chooses (`rented.engine`'s first build of the model that engine
  serves, from an image listed as carrying what it needs) — matched by model and build.
- **A profile may have its own accelerator platforms** (D328): `profile_accelerators`
  gives it a list of `cuda` and `rocm`, which narrows the platforms the shared lease's machines of
  it are searched for on beside `rented.capabilities` and the search in force's `accelerators`
  (supervisor.md §6.1) — so one profile's machines may be AMD's while another's are NVIDIA's. A
  platform one of its builds' `requires` rules out is left out for it. The file refuses a list
  for a profile not defined, an empty one, one that leaves the profile no platform its builds run
  on, one that leaves none together with the pool's list, and lists that leave it only platforms
  one of its builds' `requires` rules out. The console's profile save keeps each profile's list,
  and drops a removed or renamed profile's. A workload renting as the profile is searched for on
  the platform its plan priced, not by this list.
- **A profile may have its own image and engine options** (D366): `profile_images`
  gives the machines of it — the shared lease's, and a workload's created naming it
  (D369) — one image, pinned by digest (`repo:tag@sha256:…` or
  `repo@sha256:…`), with optional `capabilities` — for a model whose architecture the engine's
  tracked release does not load yet; every other profile keeps its engine's image, the tracked
  release still tracked. `profile_engine_options` gives its machines named options of the engine's
  start besides `engine_options`, from the engine's closed list (vLLM's `expert_parallel`). The file
  refuses either for a profile not defined; an image not named by digest, one for a container profile
  or an engine its agent installs, one whose profile's builds need of it what it does not say it
  carries (D146), and one for a profile searched for first on a platform whose image the engine
  names apart (it says no platform, D309); an option the engine does not offer, an empty or repeated
  list, and options beside the engine's `engine_start`. The profile's image is the operator's word:
  it is never checked against its builds' architectures (plugin-interfaces.md §"Choosing the build
  per machine"); where the engine's own image would now load them, the pool says once that it may
  be removed, and never removes it. The console's Profiles tab shows both, and its save keeps them
  for the profiles still there, dropping a removed or renamed profile's. A workload's machines start
  from their engine's image and options.
- **A profile may state its own offer-policy values** (D393): `profile_offer_policy` gives it any
  fields of `offer_policy` (supervisor.md §6.1) but `accelerators`, which are its
  `profile_accelerators`. Those it names replace the pool-wide ones, whichever search is in force,
  for every machine bought as the profile — the shared lease's, and a workload's created naming it —
  in what the provider is asked, what is refused and why, the disk rented, the bid, a re-bid, a
  restart from a park and a spot price that moves; the rest are inherited, and every other machine
  is held to the pool-wide policy. **The countries are never replaced** (D392): the pool-wide limit
  always holds, and a profile's own narrows it — a machine must be within both, whether the shared
  lease, a workload or a provisioning key names the profile; `null` is nothing of its own. **A limit
  stated only on a profile does not bind its models**: a workload for the same model naming another
  profile, or none, is held to the pool-wide policy, so a limit that must always hold belongs in
  `offer_policy` — the countries there hold for every machine, any other limit for every machine but
  those of a profile given its own. **A provisioning grant limits dollars, not an hourly price**:
  raising a profile's ceiling raises what any key granted a model it holds can rent at. What the
  profile's builds need still raises the least card memory and disk. The pool's hourly burn, host,
  daily and lease caps bound its machines as any; the worst case shown is counted at the highest
  ceiling any profile states, which is also the most a lease may be given as its own. The file
  refuses values for a profile not defined, an entry that states none, a ceiling or a disk taken
  away, and values no machine could pass with those inherited — two country limits that leave no
  country among them — over every saved search. Raising a
  profile's ceiling, or widening its countries, is loosening and confirmed as the pool-wide one is;
  the plan says it reaches workloads created naming the profile.
  The console's Profiles tab shows them; its save keeps them for the profiles still there. They are
  edited in the file.
- **Every build of a profile is one its engine fetches as written** (D211; the owner's choice,
  2026-11-29): its engine's own tag rule where it states one, a repository `owner/name` for an
  engine that builds from the hub, anything for Ollama. Where renting is set up, a profile holding
  a build its engine cannot fetch — `gemma4:31b` in a vLLM pool's profile — is refused, naming the
  profile, the build and what the engine expects; a profile holding a build no rented machine runs (a hosted API's)
  is refused saying so.
- With `rent_profiles` empty the pool rents as it did before profiles: `rented.models` and
  `pool.models_per_host` decide, and `rented.engine_proxy` puts the router on every machine.
  `models_per_host` still says what *configured* hosts hold.

What a rented host was bought as — its models, profile, builds, cards per copy and disk — is kept in the host
table, so a restarted supervisor asks it for exactly what it holds.

How a host holds what it was given is its **residency** policy, set per host:

| `residency` | A model is servable when | A model found evicted | For |
|---|---|---|---|
| `pinned` (default) | Each model is **loaded**, in one engine process, kept indefinitely — or on disk while its agent loads it, where the engine loads on first use (D283) | Takes that model out of routing, the event logged; the host leaves `ready` only when it can serve none of its models (D277). Where the engine loads on first use and the agent reports it held pinned, it stays routed while the agent loads it again, and a request that finds it cold pays the load (D283) | A machine dedicated to serving: nothing is swapped while its pinned models fit together |
| `on_demand` | Each model is **on disk**; the engine loads a model on first use and may evict it when memory is wanted elsewhere | Nothing: the next request for it pays the load again | A machine also used for other work — a laptop — where keeping tens of gigabytes resident is not acceptable |

Hosts the pool creates are always `pinned`: it configures them, so it sets this at creation.
On the others the policy is verified by test-connection and every probe.

**A model may say its own residency (D272).** Where a host names its models (`models_per_host:
declared`), an entry is a model's name or `{name, residency}`; a model whose entry says none is held
as the host's `residency` says, so a file of plain names reads as it always did (one build that two
of a host's models name, held two ways, is held pinned):

```yaml
- id: mac-pytorch
  residency: on_demand          # the default for its models
  models:
    - name: flux-3-image-klein  # pinned: loaded and kept, never unloaded for room
      residency: pinned
    - voxcpm2                   # on demand, as the host says
```

Each build is then held, verified and routed by its own residency: a request is routed to the host
for a pinned build only while that build is loaded, for an on-demand one while it is on disk; and the agent loads
and pins the pinned builds and leaves the others to the engine. A pinned build on disk that its agent
is still loading — just pinned, or released by the engine and being loaded again — is routed meanwhile
as an on-demand one, where the host's engine loads a model on first use (Ollama, the `pytorch` server;
not vLLM, ONNX, whisper.cpp or a container), and its agent's report lists the build held pinned, with
no failure (D283): the request that finds it cold pays the load, and the agent is still told to pin it. The host
table publishes, beside the host's `residency`, the builds routed otherwise (`model_residency`, by tag:
held otherwise, or pinned and being loaded), which the router reads. An
engine that cannot load a model on first use (whisper.cpp, ONNX, a container — D148) takes no model
on demand, as it takes no host on demand. Where every host holds the whole set (`all`) a host names no
models, and its residency is its models'.

**A model may say its longest run on the host (D321).** An entry may also say `max_run_s` — seconds
above 0 and at most 604,800, or `unlimited` — `{name, residency, max_run_s}`, each but the name
optional. On that host, for that model, it wins over the model's own run limit (its workload's
`max_run_s`; `pool.max_run_s` for the shared one, D314): a run there past it is ended as D314 ends
one, a stream's and a clip job's included, and the router waits that long for the model's whole
answer there (§5 rule 7). The entry is the model that runs there — a substitute's own (D202). `unlimited` lifts the model's limit on that host and leaves the wait to what is learned. A
model leaving the host's list takes its entry with it; the console's and the control API's edits of
a machine's models keep what each entry says, and `gpm config plan` says a change of it:

```yaml
- id: mac-pytorch
  models:
    - name: wan-2.2-ti2v-5b
      max_run_s: 3600           # one run of it here may take an hour, whatever the pool's file says
    - flux-3-image-klein        # its own limit, or its wait learned here
```

**Room across the engines of one machine (D273).** Several hosts may share one machine — on a Mac,
Ollama, whisper.cpp and the `pytorch` engine, each with its own agent — and each engine unloads only
its own models. When one of them refuses a request `does_not_fit`, the supervisor unloads idle
on-demand models of the machine's other hosts until the refusal's shortfall is covered (supervisor
§3.3). Only an on-demand model is ever unloaded for room: pinning a model is how an operator keeps
it out of this.

On a machine running **one Ollama server per card** (D190, D192), what the pool reads — loaded, on
disk, healthy — is the router's answer for the machine: a model is loaded only once **every** server
holds it, and the host answers only while every server does. Under `pinned` the agent pins each
model on every server; under `on_demand` each server loads and unloads by itself.

- The model set belongs to the pool, with its hosts, key and budget. **Leases do not name models.**
- **A model a host cannot hold is not routed to it** — not loaded where it is pinned (unless its
  agent is loading it, on an engine that loads on first use — D283), not on disk where it is on demand. Under `all` a host is asked for the whole set; under `declared`, for the
  models it declares. **A machine of the operator's own is `ready` while any of its models can be
  served** (D277): one still downloading, loading or failed leaves the others serving, and is said
  per model — `models_not_ready` in the host's status, a line under its state in the console, an
  event `model_not_servable` when it drops out and `model_servable` when it is back — while the
  host's `last_error` stays clear. A host that can serve none of its models stays `preparing`. Two
  kinds still join only on the whole set: **a host the pool rents** (it is delivered, and paid for,
  as what it was bought for — supervisor §8), and **a host whose engine takes a model only by
  restarting** what serves the others (vLLM, D160; ONNX, whose one server holds the whole set). The
  pool's capacity — measured against a lease's demand, and read before a rented host is torn down as
  surplus — counts a configured host only while it serves its whole set. The console says which
  host fails and by how much. The set, the context length and the smallest host have to agree.
- **A request for a model outside the set is refused** (`404 model_not_in_pool`), never loaded.
  Adding a model is a configuration change: the hosts given it fetch it, and serve it once it is ready.
- **Nothing is ever downloaded because a request asked**, on either policy. A tag that is not
  on disk keeps that model out of routing on the host until the operator pulls it. A load into memory on an
  on-demand host is the engine's own behaviour, for a tag the operator listed and put there;
  the request that finds a model cold pays its load time, and `X-GPM-Wait-S` does not include
  it — that is generation from the pool's point of view.

**In the console's Profiles tab**, each build shows what it does — chat, chat that sees pictures,
chat on text only, speech to text, ranking, embeddings only — and the operator can change it; a
build found on the hub starts from the hub's task (`automatic-speech-recognition` is speech to
text, `text-ranking` ranking, `image-text-to-text` pictures; `text-classification` says nothing).
A build whose kind the rented engine cannot serve — Whisper on Ollama hosts — says so beside it,
and saving is refused by the configuration's own check (D147). Each vLLM image has a *decodes
audio* box (`audio-decoding`), and a profile holding speech with no image ticked says so.

### 3.2 The best model per operation and language (D350, D351, D362)

The operator may name, for each operation, the model an app should use — **advice, never a
substitution**: a request still names its model, and the router serves the one it names.

```yaml
pool:
  model_set: [big-chat, chat-model, picture-model, voice-model, voice-model-he, listener, listener-he,
              clip-model, still-clip-model, sound-for-clips]
  best:                                  # the shared workload's: app keys read it
    chat: [big-chat, chat-model]         # the first ready one: the big one while its machine serves
    image: picture-model                 # its build says `languages: [en]`
    speech: { default: voice-model, he: [voice-model-he, voice-model] }
    transcribe: { he: listener-he, default: listener }
    video:                               # by what a clip starts from (or one value for every input)
      text: clip-model
      image: [still-clip-model, clip-model]
      source_video: sound-for-clips
workloads:
  best:                                  # by workload name: that workload's key reads it
    research: { chat: research-chat }
```

- **The operations** are the kinds a build may serve (`serves`, §4.4): `chat`, `embed`,
  `transcribe`, `rerank`, `predict`, `image`, `speech`, `realtime`, `video`, and any added there.
  Each names a model's name — the same for every language — or a table by language: ISO 639-1
  codes, lower case (`he`, `en`, `ar`, …), and `default` for every language without its own.
  A table without `default` serves only the languages it names.
- **An ordered list** may stand wherever a name does, in a table by language too
  (`{default: [a, b], he: [c, b]}`): **its first ready model is the answer** — ready as a model's
  `ready` in the status says (a ready machine or hosted API the key may use holds it now, never a
  hosted API marked out of money, D382). Where
  none of the list is ready, **the first is the answer**, so a request for it still wakes a machine
  or rents one by the pool's own rules (a lease, its caps). A list names each model once.
- **Video may be chosen by what a clip starts from**: `video: {text, image, reference_images,
  speech_track, source_video}` — the prompt alone, a picture brought to life, reference pictures, a
  speech track its frames follow, a finished clip given sound — each a name, a list or a table by
  language. A plain value means every input; an input the map leaves out has no best model. A job
  carrying several is matched by the last of that order it carries (a speech track over the
  picture it starts from). Inputs and languages are not mixed at one level, and no other operation
  is chosen by input.
- **Checked when the file loads**, each entry refused with its place, model, operation and
  workload named: an operation that is not a kind; a language that is not an ISO 639-1 code; for
  `pool.best`, a model not in `model_set`; for `workloads.best`, a model neither in the set nor a
  `workloads_only` entry, or a name that is not a workload's; a model none of whose builds this
  pool could hold serves the operation; a model named for a language its builds do not take,
  where every build says which it takes (`languages`, §4.1); a model named twice in one list; and
  a model named for what a clip starts from that no build of it takes, by the catalog's word — a
  clip given sound (`task: video-to-audio`) takes its source alone and only it does; any other build
  is refused only what its entry's `inputs` leave out — for a clip, `image` covers a start picture
  and reference pictures alike (D388) — since what else it takes, and a speech track, are its
  engine's word (§4.1). Every model of a list is checked.
- **A workload's own entry** replaces the pool's whole entry for each operation it names — every
  language with it; an operation it does not name keeps the pool's, where the workload serves that
  model. Its models are known only once it exists, so **creating a workload whose name has an entry
  naming a model it would not serve is refused** — any model of a list — naming the model, the
  operation and the workload. A best model the key cannot use (the file changed under a running workload) is left
  out of what its key is told.
- **A model leaving the shared set** through the console takes its `pool.best` entries, and the
  `workloads.best` entries naming it, with it in the same write, as its run limit (D314); a
  workloads-only model never was in the set, and keeps its.
- **What a key is told** (app contract §3): of each list, the model that is the answer now.
  `GET /pool/status`'s `models` gives it `best_for: {operation: [language or "default"]}` (for
  video by input, `{video: {input: [language, …]}}`), and `best` says per operation — and for video
  by input, per input — which languages have a model of their own and whether a default does: what
  each takes, whether it is ready and its place in the list, never its name.

## 4. Model resolution

### 4.1 Logical names and the catalog

An app asks for a model by its **logical name**; the pool serves the build that suits the host.
**Only names listed in the catalog are ever resolved.** Anything else is passed through exactly
as requested: no substitution, no guessed names, no pull. (A convention that downloads
artifacts by a guessed name is a supply-chain risk, a silent substitution nobody wrote down,
and an unrequested multi-gigabyte download.)

A catalog entry lists variants in preference order. Each variant states the **host capabilities
it requires**, its runtime class, and whether it enforces structured-output schemas:

```yaml
models:
  my-model:7b:
    variants:                                   # first variant whose requirements the host meets wins
      - tag: my-model:7b-mlx
        requires: [apple-silicon]
        runtime_class: apple-mlx
        enforces_schema: false                  # true / false / omitted, see below
      - tag: my-model:7b-fp8
        requires: [cuda, fp8]
        runtime_class: cuda-fp8
      - tag: my-model:7b                        # no requirements: the fallback everywhere
        runtime_class: by-platform              # e.g. apple-gguf on Apple silicon, cuda-gguf on CUDA
  my-embedder:
    variants:
      - tag: my-embedder
```

"Apple-optimised build on a Mac, standard build elsewhere" is one instance of this. The same
mechanism covers quantisation formats, reduced-precision builds for cards that support them,
and anything else where the right artifact depends on the machine.

**Per request:** the router picks a host (§5), looks up the variant recorded for that
(host, logical model), rewrites the request's model field, and forwards. The response body is
left untouched — it names the tag that really ran — and the router adds `X-GPM-Served-Model`.

- **An explicit variant tag is taken literally** and is eligible only where that tag is resident.
  A client may also switch resolution off for a call.
- **A request carrying a structured-output schema never resolves to a variant declared not to
  enforce one.** Some engine back-ends accept a schema and ignore it; silently routing a
  schema-constrained call there turns guaranteed-valid output into best-effort output.
  `enforces_schema` is **three-valued** — `true`, `false`, and unstated. For a
  schema-carrying request the router uses the host's first `true` variant **if it is
  resident**, then any unstated one; a `false` variant is never used, and a host with nothing
  usable is ineligible, so the request moves down the priority order. A model with no catalog
  entry has no declaration and is passed through as it would be to a bare engine.
  Holding both builds costs memory; where they do not both fit, that host simply does not take
  schema-constrained requests.
- **A chat build may say whether it thinks before answering**, `thinking: on | off` (D187), for a
  request that does not say. Unset, the engine's own default stands. The router adds the engine's
  own switch to a chat request naming none — Ollama's API `think`; the OpenAI-shaped path
  `reasoning_effort` (`none`, or `medium` for on), or for vLLM `chat_template_kwargs.enable_thinking`;
  Anthropic's `thinking` (`disabled`, or `adaptive` for on, on `anthropic-api` alone) — as one
  member put in after the opening brace, every other byte as the app sent it. A request that says
  anything of its own (`think`, `reasoning_effort`, `reasoning`, `chat_template_kwargs`,
  `thinking`) is never changed — checked on the path the request arrived on too, so a field a
  translation dropped still counts. One build tag under two names has one default. `off` is
  accepted by Ollama whatever the build; a hosted model that takes no `reasoning_effort` refuses
  it, and `on` is refused by a build that cannot think — set it where the build is known to take
  it.
- **A build may say the languages its input is in** (D351), `languages: [en]` — a
  picture model prompted in English alone, a speech-to-text model trained on one language — as
  ISO 639-1 codes, lower case, each once. Optional; unset says nothing. Nothing is refused for it at
  request time: an app reads it in `GET /pool/status` (a model's `languages`, where every build of
  it says, and a best entry's `input_languages`) and writes its request accordingly; a best model
  named for a language its builds do not take is refused when the file loads (§3.2).

**A hosted build carries its price** (D164): `price: {input, cached_input, output}` in dollars per
million tokens, `per_minute` for transcription — and, for what its kind is held at (D225): a picture
model `per_image` (its dearest picture), with `per_image_in`, `image_input` and `image_output` where
the provider prices so, and `per_image_by_size` where it prices sizes apart (D384): dollars for one
picture in each size tier by its longest side — `1K` up to 1024 pixels, `2K` up to 2048, `4K` longer
(`{1K: 0.135, 2K: 0.202}`), each the dearest quality at that size — each more than 0 and none above
`per_image`, which stays required; a request whose `size` falls in a tier listed is held at that
figure, never under the tier's most image tokens (1 120 at 1K, 1 680 at 2K, 2 520 at 4K) at
`image_output`, and charged at it where its answer counts nothing; any other at `per_image` (an unsaid
size at the tier its engine draws when sent none, Gemini's 1K). The console's price screen drops it, as
it drops `video_per_second`: a price saved there is held at `per_image`; a voice `per_million_characters` or `per_second`; a live session `audio_input`
and `audio_output` beside `input` and `output` (and `cached_audio_input`); a clip model
`video_per_second` — dollars a second of clip, by the clip's shorter side in pixels (`{720: 0.0695,
1080: 0.1043}`), a size it names no rate for refused — beside `input` and `output`, which its prompt,
pictures and thinking are charged at (D340) — or `plan: true` — paid by the provider's plan, with
no charge per token (D176): its answers cost nothing against a budget, and the plan's own limit is
the cap, met as any provider's "out of money" is. A hosted variant without one is refused, since
the budget that pays for it could not be counted (D166); a provider with peak and off-peak rates is
priced at its peak. The price in the file is the one the operator saved; the console proposes it
from the provider's API or a public price list (providers.md §8), and nothing is priced unseen. A model whose
variants are all hosted is **hosted-only** (D165): never placed on, rented for or planned onto a
machine, and never in a machine's model set.

### 4.2 Learning a host's capabilities

Capabilities are settled by the cheapest available evidence, in order, and the source recorded:

| # | Evidence | Applies to | In v1 |
|---|---|---|---|
| 1 | Declared in configuration | any host | yes |
| 2 | Implied by how the pool created it (the provider offer's hardware, the image used) | rented hosts | yes |
| 3 | Inspected over an existing SSH connection, or locally | `tunnel` hosts, `local` | yes |
| 4 | **Behavioural probe** — try the preferred variant with a short generation and a schema-constrained call; on success record the capability, on failure record its absence and never retry. Re-examined only when the engine version or host identity changes, or on operator request | hosts reachable only over `http` / `https` and still unknown | **post-v1** |

**A rented host's accelerator platform is its offer's** (D303): `cuda` where the offer said
NVIDIA's cards, `rocm` where it said AMD's — the offer the machine was bid on, fixed at the rent
and kept with the host — and never a label typed for every rented machine alike. Its other labels are
`rented.capabilities`, less any platform label there, which narrows the search instead
(supervisor §6.1). The builds a rented host is given, the tags it must hold, its published
capabilities and a capacity profile's `capability` all read that one set, so a build requiring
`cuda` resolves on a rented machine whose offer said so, and its runtime class (§4.3) is
`cuda-<engine>` where the catalog types none — `rocm-<engine>` for a machine of AMD's cards
(Ollama's: `rocm-ollama`, D309; a container build's built for them: `rocm-container`). The
platform is the offer's however the machine came to be searched for on it — a profile's own list,
or a search after the first found no offer that passes (D328). A host rented before its platform was recorded
keeps `rented.capabilities` exactly as typed — the builds it was rented with, and the runtime
class it had — until it is replaced.

Hosts the pool rents are **never probed by download**: pulling a multi-gigabyte variant onto a
host that bills per gigabyte, to learn something the offer already stated, is pure cost. An
unknown capability never blocks a request — the host serves its no-requirements variant.

A (host, model) pair whose preferred variant later fails or corrupts is demoted to the next
variant for that pair only, with an event logged.

### 4.3 Runtime class

Different builds of the "same" model are not output-equivalent, and the same build behaves
differently across back-ends. Every (host, served variant) pair therefore has a **runtime
class**, derived from the variant and the host's platform, never typed in by hand.

- A request may **pin** the classes it accepts (`X-GPM-Runtime-Class`). Pinning is eligibility,
  applied before priority. It states a requirement on the output, not on where the GPU is.
- **Unpinned is the default**, and with local-first routing an unpinned workload is served by
  several classes — including, because each call is routed independently, **within one
  multi-call session**. This is accepted, and handled by recording rather than preventing:

  1. The pool records *(model requested, model served, runtime class, host)* for every call. The
     model name alone is not enough: a model with a single build runs under the same tag on
     different platforms.
  2. The record must be joinable onto whatever the adopter analyses — by session id and
     timestamp from the pool's request log at minimum.
  3. The adopter's first real run includes a **per-class comparison** of whatever behaviour
     matters to them. Random per-call assignment makes this a sound equivalence test.
  4. If classes differ materially, switch on `session_build_consistency`: the class that served
     a session's first call becomes an eligibility filter for the rest of that session. This is
     not host affinity — any host of the same class may serve any call, so priority and failover
     keep working.

  Recording detects mixing; it cannot repair a mixed dataset. The remedy is to switch the option
  on and regenerate. *(The switch is post-v1; pinning is in v1.)*

### 4.4 What a request asks for, and what a build accepts (D142, D143)

A request's path is its **kind** — chat, embeddings, transcription, ranking, prediction — and a build serves
the kinds its catalog variant lists in `serves` (unset: chat and embeddings). A request carrying a
picture or sound goes to a build whose `inputs` list it, else to one that states nothing; a build
whose list leaves it out is never used. That is the structured-output guard's three-valued rule
(§4.1), for every input. On hosts whose engine can say what a build accepts — Ollama, per version;
the `pytorch` engine's text-to-video builds, whose server says through the agent, from the plan it
applied, whether each takes a picture to start a clip from (D282, D297) and reference pictures to draw from
(`reference_images`, D284) — dispatch narrows the declaration by what the host reports. A video job
carrying a picture or reference pictures that no ready machine's build of its model takes — all it
carries, on one build — where no machine the pool could rent would take them, is refused `400
input_not_accepted` when it is asked for rather than queued; a job no machine takes for now waits in
the queue as any job does, and is dispatched only to a build that takes what it carries.

**A clip build's entry may say it takes pictures** (D388). A `pytorch` text-to-video build may list
`inputs: [image]` (or `[]`, nothing but words) — and `audio` (D389), that it follows a speech track,
which the status says and no route reads: whether a job's speech track goes to it, and a clip without
sound, stay its engine's word (D337, D376); any other value is refused at load. For a clip, a catalog's
`image` covers **both** a picture to start from and reference pictures to draw from (`reference_images`),
for any build that makes clips — a hosted API's (`serves: [video]`) as well; an engine still tells the
two apart, so a host whose engine says its build takes a start picture alone is not sent reference
pictures. A list that leaves `image` out refuses a job carrying either, as any list refuses what it
leaves out. What a job carries that an engine alone may say — a speech track, no sound — is never
judged by the list: a build listing `[image]` takes them wherever its engine says it does, as before.
Two limits follow. The catalog cannot keep a hosted clip model to a start picture without references:
the hosted API's own limits (`takes`, `most_references`) say what every model of it takes, and a
model narrower than them is refused by the provider, not the pool. And where a host's engine says
nothing of a build (an agent too old to report its builds' inputs), a build listing `[image]` counts
as taking reference pictures, ahead of a build that says nothing; agents that report every build
they load (0.47.0 on) are not affected.
Unset says nothing, as ever. `GET /pool/status` then says `image` among the model's `inputs` (D345):
what the catalog says the pool could serve, never what a host's engine reported. The status says
more than this list (D389) — `text` where a build takes words, and what its kind takes by itself (a
cutout's picture, a transcription's recording) — but a request is routed by the list alone.

**Guidance is carried as a picture is** (D326). A build distilled to draw without guidance
(D297) takes neither a `guidance` over 1 nor a `negative_prompt`. A video job naming either carries
guidance, and so does a picture request (`/v1/images/generations`, `/v1/images/edits`) naming a
`negative_prompt` — the picture paths send a build no `guidance` (D228). A build refuses guidance
where its catalog entry says `unguided: true` (below), or where its engine says so: the `pytorch`
engine's agent says it of a text-to-video build whose plan draws without guidance (`unguided: true`
beside the build's `inputs`). A build of which neither says it is read as taking guidance — so is one
whose agent reports `inputs` and nothing of guidance, an agent older than the release that says it,
whose engine then refuses a guided job as before. A request or job carrying guidance goes to a build
that takes it — on a host holding a distilled and a guided build of one model, to the guided one — and
where no build would, it is refused `400 input_not_accepted` as a picture is, its detail naming the
guidance. A ready host's engine's word that a build draws without guidance is read as true of that
build on any machine — the agent reads it from the build's own files at its pinned commit — so a
machine the pool could rent for it is not counted as one that would take guidance; nothing else an
engine says is carried to another machine. `/v1/predict` reads no inputs, so nothing there is routed
by guidance: a clip's build's own server refuses it where its plan draws without guidance (D297),
while the catalog's `unguided` on a picture's build is a routing filter on the picture paths only —
its server has no such word, and draws a `negative_prompt` sent on `/v1/predict` as before.

**A clip a chat asks about** (`video`, D334) is the one input sent only where **both** words
say so: a catalog variant whose `inputs` list `video`, on a host whose engine says the build reads
one — never to a build that states nothing, nor to an engine that has said nothing (an older agent).
Only a `pytorch` text-to-image build that serves `chat` (D243) may list it, beside `image`; its
server says `["image", "video"]` for a build whose plan bounds a clip and whose environment holds
PyAV. A clip no build of the model could take is refused `400 input_not_accepted` at once; one whose
holding hosts are ready and none of whose engines says it, too. No machine is rented for a clip, nor
counted as one that would read it (none reads one off a Mac in this release).

**A speech track a video job's clip follows** (`speech_track`, D337) is an input only
an **engine** may say a build takes: a catalog entry never states it — `inputs` does not list it — so
no operator's word can send a track to a build that would ignore it. The `pytorch` engine's agent says
it of a speech-driven build (host-agent §2.1, D338). A job carrying one goes only to a build
whose ready host's engine says it; where none does, it is refused `400 input_not_accepted` when it
is asked for, nothing written. **No machine is rented for one in this release**: a machine the pool
could rent never counts as one that would follow a track, and a queued job carrying one — its row
records an attestation — asks the shared lease for no machine (D315), since the supervisor reads the
catalog, which never says it. A build whose agent reports nothing of what it takes (an older agent)
is never judged to take a track.

**A clip asked for without sound** (`no_sound`, a job's `sound: false`, D376) is the
other input only an engine may say a build takes: the `pytorch` engine's server says it of every
text-to-video build but a speech-driven one, from the release that adds it (host-agent §2.1). A job
asking it goes only to a build whose ready host's engine says it; where none does, it is refused
`400 input_not_accepted` when it is asked for, nothing written, and an older agent — which would
refuse an input it does not know — is never sent it. **As for a track, no machine is rented for
one**: a machine the pool could rent never counts as one that would take it (a rented host kept or
started again keeps the agent it was set up with, and the catalog cannot say a build is
speech-driven), and a queued job carrying it asks the shared lease for none (D315).

**A finished clip a video job gives sound** (`source_video`, D354) is the one input only a
build's **catalog entry** says it takes, whatever its engine says: a container build of `task:
video-to-audio` takes it and nothing else (its `inputs` are not written — its task says it), and
every other build refuses it. A model with such a build has no other build, so the model a job names
decides whether it must carry one. The shared lease rents a machine for a queued job carrying one
(D315) only where every machine it could rent for the model holds a build that takes it; the
supervisor counts such jobs without reading the clip in their rows.

```yaml
catalog:
  my-speech-model:
    variants:
      - { tag: "owner/my-speech-model", engine: "vllm", serves: [transcribe] }
      - { tag: "owner/my-speech-model-ggml/model-q5_0.bin", engine: "whisper-cpp", serves: [transcribe] }
  my-vision-model:
    variants:
      - { tag: "owner/my-vision-model", engine: "vllm", inputs: [image] }
      - { tag: "my-vision-model:7b" }        # Ollama: what it accepts is read from the host
```

**Trained models** (D178–D180, D216) are builds that serve `predict`, on the engine `onnx`,
`container` or `pytorch` — but for a container build of `task: video-to-audio`, which serves `video`
(below) — and say what they take in and give back. A host kind other than `hosted` may hold
them; rented machines hold them as profiles hold any build.

```yaml
containers: { enabled: false }          # D180: off by default; changeable from the console
catalog:
  my-classifier:
    variants:
      - tag: "owner/my-classifier/model.onnx"     # a hub file, at the root or in folders (D205) — or upload/<sha256> (D182)
        engine: onnx
        serves: [predict]
        max_batch: 16
        needs: { memory_gb: 1, card: false }
        spec:
          inputs:
            image: { as: image, input: "pixel_values", size: [224, 224], channels: rgb,
                     layout: nchw, scale: 255, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] }
          outputs:
            label: { as: scores, output: "logits", softmax: true, top_k: 3, labels: [cat, dog, bird] }
  my-detector:
    variants:
      - tag: "registry.example/me/detector@sha256:…"   # a container image, by digest only
        engine: container
        serves: [predict]
        port: 8080
        needs: { memory_gb: 6, card: true }
        # Optional (D208): weights from the hub, fetched by the host's agent and given to the
        # container read-only at /gpm/weights (GPM_WEIGHTS), rather than carried in the image.
        weights: { hub: "owner/detector-weights", include: ["config.json", "weights/*"] }
        # Optional (D328): the accelerator platforms the image is built for, any of them —
        # what a rented machine for it is searched for on. Unset: [cuda].
        accelerators: [rocm]
        # Optional (D331): one input a rented machine answers before it is ready.
        example: { image: "<base64 of a small JPEG>" }
```

A trained build's `needs` say what it needs of a machine: `card`, whether it needs a card at all,
and `memory_gb` (a container's or a `pytorch` build's, never an ONNX build's). On a machine of the
operator's own `memory_gb` is the container's memory limit (D180). For a rented machine, a build that
needs a card is never searched for on a card with less memory than its `memory_gb` — a floor beside
what its size or a measurement says, the larger standing (supervisor §6.1, D364); a build
that needs no card sizes no card by it. A container build whose weights are in its image sizes its
card so: its `size_gb` would also size the disk, in place of the image its registry sized.

A container build's `accelerators` say what its own image is built for — `cuda` (NVIDIA's cards),
`rocm` (AMD's) or both — which no other engine's build says (its engine's image says it, and the
field is refused there). It is read for rented machines: a machine for the build is searched for
on those platforms (supervisor §6.1) and starts from the build's own image on either. A
`requires` naming a platform it leaves out is refused, as is a pool's list that leaves it none.
It is not read for routing: what a build needs of a machine to be served there is `requires`.

A container build's `weights` (D208) name a hub repository and, in `include`, shell-style patterns
matched against each file's whole path in it (`*` crosses folders); unset, the agent takes its
usual choice (everything but documentation, one weight format). A pattern matching nothing is
refused. Large weights belong here rather than in an image: a provider's Docker pulls each layer in
one request, and a registry's signed link can expire before a large layer arrives (seen live).

A container build's `example` (D331) is one JSON object, the `inputs` of a predict request,
at most 64 KB written as JSON; it is a container build's only, refused on another engine. A rented
machine of the build is ready only once its server has answered it with `outputs` (supervisor §8);
it is never sent to an owned machine, nor to the host's agent. The image itself is checked against
its registry at the console's Test and Add, and in `gpm config validate` and `plan`
([console-and-control-api.md](console-and-control-api.md), `POST /pool/models/test`).

**A container build that gives a finished clip sound** (D355) says `task: video-to-audio`
— a container build's one task — and serves `video` alone (`serves: [video]`, or unset): never
`predict`, so no app reaches it on `/v1/predict`. It is asked only by the router's job runner, for a
video job naming its source clip (`source_video`, D354; app-contract §2): `POST
/v1/predict` with `{"model": <its tag>, "inputs": {"video": <the source clip, base64>, "format": "mp4"
| "webm" | "mov", "prompt"?, "seed"?, "steps"?}}`, answered whole with `{"outputs": {"video": <the
finished clip, base64>}}` — the same clip, its video stream copied, with sound that fits what it shows,
in its source's container. The pool checks only what it can without parsing it: at most
`videos.foley.max_mb`, and its first bytes its source's container (ISO base media, `ftyp` at the fifth
byte, for an MP4 or MOV; an EBML header naming `webm` for a WebM); it never decodes it, and D334's
fence is not involved — the container decodes. It is sealed and kept as every clip. Its agent is told
it as any container build (the task is not sent). It takes a source clip and nothing else, and a model
with such a build has no other build. Every other container rule holds — by digest, `containers.enabled`,
`start` and a registry login for a rented machine (D183), `example`, `accelerators`, `weights`. GPM
names no model for it and ships no image:

```yaml
  clip-sound:
    variants:
      - tag: "registry.example/owner/video-to-audio@sha256:…"   # the operator's own image, by digest
        engine: container
        task: video-to-audio
        serves: [video]
        port: 8080
        needs: { memory_gb: 24, card: true }
        start: ["python3", "-m", "serve", "--port", "8080"]       # for a rented machine (D183)
```

```yaml
pool:
  videos:
    foley:
      max_seconds: 15     # the longest source clip, by the length its job asked
      max_mb: 32          # the largest clip back; a source is at most this and 16 MB
```

**A `pytorch` build** (D216) is a hub model Ollama and vLLM do not serve, run by the agent's own
PyTorch server for one task from the engine's closed list. Its tag is a name of the operator's
choosing (`my-model` or `owner/my-model`); what it is comes from its fields:

```yaml
catalog:
  my-drawings:
    variants:
      - tag: my-drawings-xl
        engine: pytorch
        task: text-to-image             # from the engine's list: text-to-image, text-to-video, text-to-speech, text-to-audio, enhance-audio or image-matting
        dtype: float16                  # float16, bfloat16 or float32: the precision it loads in
        variant: fp16                   # optional: fetch the *.fp16.safetensors files only
        weights:                        # one repository, or a list of them, each named by its role
          hub: owner/drawing-model
          revision: 0123456789abcdef0123456789abcdef01234567   # the commit, all 40 hex digits
          include: ["model_index.json", "unet/*", "vae/*", "text_encoder*/*", "tokenizer*/*", "scheduler/*"]
```

- **`task`** is one of the engine's tasks, a closed list both packages carry
  (`pytorch_tasks.json`, the agent's copy the authority, the pool's held equal by a test). Each task
  fixes its library, its file patterns, the roles of its repositories, the pipelines it may load in
  turns and its predict shape; a task is added by a decision and a release. **What a task accepts is
  what its locked libraries ship** (D236): `pytorch_classes.json`, in both packages, written by
  `tools/pytorch-classes` from the locked diffusers and transformers and never by hand — the
  pipelines diffusers registers for the task, the model, scheduler, tokenizer and processor classes
  the two libraries export, and the files their tokenizers read. A model those libraries run needs
  only a catalog entry; a newer library is taken by locking it and running the tool again.
- **`text-to-speech`** (S24, D265 to D269) is a task of a **model package** the locked set holds,
  each admitted by its own decision: its `packages` name, by the `architecture` a repository's root
  `config.json` gives, the package's model class, the safetensors files it loads and its built-in
  voices (VoxCPM2: `voxcpm`, voice `default`). A speech build is **one repository at one commit**:
  the package's files at its root, and beside them the task's **parts**, each a folder of its
  `config.json`, safetensors weights and the data files it names, loaded by the server's own classes:
  `watermark/` (AudioSeal's generator, `norm: none`; **required** — a build without it is refused,
  and every answer is marked, D266) and `hebrew/` (Phonikud's model — vowels, stress, spoken shva —
  and its `tokenizer.json`; optional — an `include` that leaves it out turns the Hebrew step off,
  D267; the step points the words an app left unpointed and keeps those it pointed, D279, and hands
  the model Hebrew as Latin letters with no stress mark, D275, D291; an operator who builds
  it attributes Dicta's base model, CC-BY-4.0, and Phonikud, with a visible link to the Phonikud
  project, in the repository's card, and keeps the repository private until Phonikud's authors give
  its weights an explicit licence). A part is taken whole
  or not at all: an `include` that keeps half of one is refused, naming it. A package's weights that
  are a pickle are refused by name. Such a build is loaded in float32 and takes no `variant`.
  **It serves `speech` alone** (`serves`, if given, is `[speech]`): asked on OpenAI's
  `/v1/audio/speech` by translation (app contract §2), never on `/v1/predict`, which its server
  refuses for it — so no app hands the build the recording it speaks in; the router sets one from a
  voice the key registered (D268), or from the sample the request carried once it has checked it
  (D319). Its inputs: `text` (≤ 500 characters), `voice`, `speed` (0.25–4), `seed`,
  `format` (`mp3`, `opus`, `wav`, `flac`, `pcm`), and the router's `voice_sample` (WAV, FLAC or MP3,
  ≤ 16 MB, 1–60 s, bounded from its header before it is decoded) with its transcript. A request runs
  to the task's 300 s; what the build holds and what a request takes are measured per build (D233).
  A request asked with `"read_as": true` is answered with the text the build would hand its model
  and runs its Hebrew step alone, waiting on no generation (D280).
- **`text-to-audio`** (S29, D347) makes sound that is not speech from words. **Its
  pipelines are named on the task, each a decision** — a departure from D236's rule for this task:
  `StableAudioPipeline` alone. Every other pipeline diffusers registers for text-to-audio is listed
  under `declined` with its reason (`AudioLDM2Pipeline`: non-commercial weights;
  `StableAudio3Pipeline`: no weights in the library's format; `LongCatAudioDiTPipeline`: it speaks);
  `tools/pytorch-classes` records the registry beside the task, a named pipeline it no longer holds
  is dropped, and a test fails when it holds one neither named nor declined. **Text in only**: no
  input takes a recording, and the pipeline's own recording argument is never given. A sound build
  is one repository at one commit, loaded whole (no `quantized`, nothing in turns), in the `dtype`
  it names (Stable Audio's documentation asks float32 on Apple's MPS); `steps` may be stated
  (D327). **It serves `sound` alone** (`serves`, if given, is `[sound]`): asked on the pool's
  `/v1/audio/generations` by translation (app contract §2), never on `/v1/predict`, which its
  server refuses for it. Its inputs: `prompt` (≤ 2,000 characters), `negative_prompt`, `seconds`
  (0.5–600, held to the pool's `sounds.max_seconds` by the router and to the model's own longest by
  the server), `steps` (1–100), `guidance` (0–50), `seed` and `format` (`wav`, `flac`, `mp3`,
  `opus`). A request runs to the task's 600 s.

  ```yaml
  - tag: sound-open
    engine: pytorch
    task: text-to-audio
    dtype: float32
    steps: 100
    weights: { hub: owner/sound-model, revision: 0123456789abcdef0123456789abcdef01234567 }
  ```
- **`enhance-audio`** (S29, D359) makes a recording better. **Its networks are named on the
  task, each a decision, each from a package of its own that the locked PyTorch set pins** —
  GPM carries no network's code (D360, D363: RE-USE's `SEMamba`, NVIDIA's, OpenMDW-1.1,
  from `semamba-torch`); each says whether it **re-synthesises** the voice —
  one that does is fetched with the speech watermark (`watermark/`, D266) and marks every answer, a
  denoiser's answers carry no mark (RE-USE is a denoiser). A build is one repository at one commit
  whose root holds the network's `config.json` and safetensors weights — the only files fetched; for
  this task alone a repository holding its makers' `.py` scripts beside them is a build, since none is
  fetched. `dtype` is `float32`, no `variant`. **It serves `enhance` alone** (`serves`, if given, is
  `[enhance]`), taking audio unsaid: asked on the pool's `/v1/audio/enhancements` by translation (app
  contract §2) behind `pool.enhancements` (off by default), never on `/v1/predict`. A request runs to
  the task's deadline.

  ```yaml
  - tag: cleaner
    engine: pytorch
    task: enhance-audio
    dtype: float32
    weights: { hub: owner/enhance-model, revision: 0123456789abcdef0123456789abcdef01234567 }
  ```
- **`image-matting`** (D386) cuts a picture's foreground out. **Its networks are named on the task,
  each a decision, each from a package of its own that the locked PyTorch set pins** — GPM carries
  no network's code (D363; D386: BiRefNet, ZhengPeng7's, MIT, on a Swin-L backbone, from
  `birefnet-torch`, which PyTorch 2.15.0.6 and later pin). A build
  is one repository at one commit whose `config.json` names the network among its `architectures`
  — read by the check into memory, as data, never written to the machine — and **whose safetensors
  weights at the root are the only file fetched**, their tensors held by their header to the
  network's names and shapes (the task's `layout`), so a variant of another layout is refused; for
  this task too a repository holding its makers' `.py` scripts is a build,
  since none is fetched, and its `auto_map` names code nothing imports. `dtype` is `float32`, no
  `variant`. **It serves `cutout` alone** (`serves`, if given, is `[cutout]`): asked on the pool's
  `/v1/images/cutout` by translation (app contract §2) behind `pool.cutouts` (off by default), never
  on `/v1/predict`. A request runs to the task's deadline.

  ```yaml
  - tag: cutter
    engine: pytorch
    task: image-matting
    dtype: float32
    weights: { hub: owner/matting-model, revision: 0123456789abcdef0123456789abcdef01234567 }
  ```
- **`weights`** is one `{hub, revision, include, role}` or a list of them. `revision` is required:
  the repository's full commit, so what was checked is what a machine fetches. `role` names the part
  a repository is, from the task's roles; unset, `main`. Text to image takes one repository
  (`main`). `include` narrows the task's files and never widens them: every pattern is intersected
  with the task's choice below, and a pattern ending in a pickle's or code's suffix (`.bin`, `.pt`,
  `.pth`, `.ckpt`, `.pkl`, `.py`) is refused at load as a mistake. A container build's `weights` stay
  one `{hub, include}`, following the hub's `main` (D208); `revision`, `role` and a list are
  refused there.
- **`dtype`** is required; **`variant`** is optional and only `fp16`. `port`, `start`, `spec` and
  `max_batch` are not a `pytorch` build's: the server prepares inputs from the task. `needs` is as
  for a container's.
- **`inputs`** is a `pytorch` build's only on a text-to-image build that serves `chat` (`image`,
  `video`: D243, D334) and on a text-to-video build (`image`, or `[]`: D388 — a picture to
  start a clip from and reference pictures, §4.4; and `audio`, D389 — a speech track it follows, said
  in the status and read by no route). On every other task it is refused.
- **`memory_in_turns_gb`** is optional (D290): what the build needs loaded **in turns** — the half it
  holds and what a request takes beside it, its text turn within it — in GB (10⁹ bytes), a number
  from 0.001 to 1,000,000 written as one (`true` or a quoted string is refused). Only on a `pytorch`
  build of a task whose builds may be loaded in turns (a task with an `in_turns` list: `text-to-image`,
  `text-to-video`); on another task or engine it is refused, and two entries naming one build must
  state the same. Of a picture's builds, only a pipeline on the list (FLUX's) is ever loaded in turns:
  on another (SDXL) the figure is accepted and ignored. The pool sends it to the agent as `memory_in_turns_bytes`
  beside `memory_bytes`, which stays the whole build's. Where the agent weighs the build for turns
  (host-agent §2.1), the half it holds is counted at this figure instead of D207's estimate and its
  margin — never below that half's weights as they load, nor below its text half's estimate — and
  what the machine measured it to need in turns raises it; a build loaded whole is counted as before,
  and a pipeline its task never loads in turns (SDXL) ignores it. Where the agent weighs the build
  for turns and the figure is over the machine's budget less its reserve, the build is refused before
  download — a clip's build even where it would fit whole (a picture's build that fits whole loads
  whole, whatever its figure). Until the agent has read Metal's working set from its running
  pytorch server, its budget is three quarters of the machine's memory: a figure between the two is
  refused until then, and for good on a machine where no other `pytorch` build keeps that server
  running, unless the reserve is lowered (D290's named limits). Unset, the estimate. A figure too
  low is corrected only by a measurement, after a run (D290's named limits). Needs gpm-agent 0.53.0
  on the host: an older agent refuses the set's declarations.

  ```yaml
  - tag: clips-vace
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    weights: { hub: owner/vace-model, revision: <the commit, 40 hex digits> }
    memory_in_turns_gb: 37.5          # its video half held, and a clip's work beside it
  ```
- **`quantized`** is optional (D292): `int8` says the build's files hold some of its diffusers
  models' linear layers in GPM's own 8-bit format — `X.weight` of type I8 `[out, in]` with
  `X.weight_scale`, float32, one value a row, beside it in the same file; no quantiser's settings,
  no other file type — which the agent's own server loads by its own code (host-agent §2.1), at about
  half a half-precision build's memory. Only on a `pytorch` build of a diffusers task (`text-to-image`,
  `text-to-video`), with `dtype` `bfloat16` or `float16` and no `variant`; elsewhere it is refused, and
  two entries naming one build must say the same. The pool sends it to the agent as `quantized`; the
  agent refuses a build whose files and field disagree — 8-bit weights without the field, the field
  with none, or one not in the format — from the hub's headers before any weights move and from the
  files on the machine before they load. The files are made once, outside the pool, by
  `tools/pytorch-int8` from a pinned copy of the pipeline (the linear layers of the model's repeated
  blocks, per row), published as a repository of their own and catalogued by its commit. Needs
  gpm-agent 0.54.0 on the host: an older agent refuses the set's declarations.

  ```yaml
  - tag: clips-8bit
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    quantized: int8                   # its transformer's block linears in 8-bit
    weights: { hub: owner/video-model-int8, revision: <the commit, 40 hex digits> }
  ```
- **`fps`** is optional (D296): the frames a second the build's model makes clips at, a
  whole number from 1 to 120 written as one (`true`, `24.5` or `"24"` is refused). Only on a
  `pytorch` build of `text-to-video`; elsewhere it is refused. A job for the model asks its `seconds`
  at this rate — held to `videos.max_frames` — and its clip is encoded at it, and so does a job
  naming the build by its tag (a catalogued name is resolved first, then a tag, as dispatch resolves
  a name); a model that states none is asked at the pool's `videos.fps`. A job's frames are counted when it is accepted, before a
  build is chosen, so every text-to-video build of one model states the same `fps` or none does (a
  model whose builds differ is refused), two entries naming one build must state the same, and
  `videos.default_seconds` at the model's rate must be within `videos.max_frames`. It is not sent to
  the agent: each job carries its rate in its inputs (`fps`), so any agent takes the build.

  ```yaml
  - tag: clips-5b
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    fps: 24                           # a 24 fps model, in a pool whose videos.fps is another's
    weights: { hub: owner/video-model, revision: <the commit, 40 hex digits> }
  ```
- **`steps`** is optional (D327): the steps a picture or clip the build draws is asked at
  where the request or job names none — a distilled build's few, where its pipeline's own default is a
  guided one's — a whole number from 1 to 100 written as one (`true`, `10.5` or `"10"` is refused).
  Only on a `pytorch` build of `text-to-image` or `text-to-video`; elsewhere it is refused, and two
  entries naming one build must state the same. It is the build's, not the model's: it is added when
  the build is chosen — to a video job's inputs as it is sent, to a picture request (`/v1/images/…`)
  as it is translated — so builds of one model may state different steps, each drawing at its own. A
  request's or job's own `steps` always win; `/v1/predict` is passed as sent. It is not sent to the
  agent; a build that states none draws at its pipeline's default.
- **`unguided`** is optional (D326): `true` says the build is distilled to draw without
  guidance, so the pool sends it no request or job carrying guidance (above) — it steers one to a build
  of the model that takes it, or refuses it `400 input_not_accepted`. Said only as `true` (leave it
  out otherwise: an engine's word only narrows the catalog's), only on a `pytorch` build of
  `text-to-image` or `text-to-video`, and two entries naming one build must say the same. The agent
  says the same of a text-to-video build from its plan, so the entry is needed for a picture's build,
  or to have the pool know it before the build's host reports. It changes nothing the build draws: it
  is not sent to the agent, and the pool adds no `guidance` to a request — a picture's build said
  `unguided` still draws at its pipeline's own default guidance, guided where that default is over
  1; the entry only keeps negative prompts away from it.

  ```yaml
  - tag: clips-distilled
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    steps: 10                         # drawn at 10 steps where a job names none
    unguided: true                    # a job asking for guidance goes to another build, or is refused
    weights: { hub: owner/video-model-distilled, revision: <the commit, 40 hex digits> }
  ```
- **`decode_in_tiles`** is optional (D338, D377): how the build's decoder decodes a
  clip. **Unset, the default**: in tiles wherever its decoder can — a lower peak for that pass, at
  the cost of faint seams — and whole where it cannot, never refused for it; the agent's engine applies
  it, and says on its models report which it found (host-agent §2.1). `true`: in tiles, and a decoder
  that cannot fails the build's load. `false`: whole. Only on a `pytorch` build of `text-to-video`;
  elsewhere either value is refused, and two entries naming one build must say the same. It changes
  what the engine does, so it is sent to the agent — only where set, so an older agent is sent nothing
  new for a build that leaves it unset (and decodes it whole, as it always did), and an agent too old
  to know a value refuses the set's declarations rather than decode a clip otherwise than said —
  `false` needs gpm-agent 0.86.0 or newer (older agents refuse it), so upgrade the agent first.

  A picture made to speak (S27): Kandinsky S2V's Lite distilled build — every component in its one
  repository (MIT), its speech encoder hearing at most 300 s, a clip drawn 125 frames (5 s) at a
  time. Whether a build follows a speech track is never stated here: its engine says so.

  ```yaml
  - tag: talking-lite
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    fps: 25                           # the model's own rate: a track's seconds at 25 frames a second
    steps: 16                         # the distilled build's own
    unguided: true                    # distilled: a job asking for guidance is refused or steered
    decode_in_tiles: true             # in tiles, or the build fails (unset: in tiles where it can)
    weights: { hub: kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers, revision: <the commit, 40 hex digits> }
  ```

  The jobs that carry a track are the operator's to allow, apart from voices (D337), in
  the pool's file:

  ```yaml
  pool:
    videos:
      speech_driven:
        enabled: false                # off unless turned on: a track is refused 403 speech_driven_off
        shared: false                 # the app key and the named app keys may send one
        max_seconds: 20               # the longest track, and so clip; no ceiling of the pool's
        max_audio_mb: 12              # with a 4 MiB picture, as base64, within pool.max_request_mb
        max_per_day: 100              # per app and UTC day: past it, 429 video_limit
  ```
  A clip with its sound from a modular pipeline (D390): MiniMax H3, whose
  repository holds more than this build fetches, so its size is stated. It makes 5 to 14 whole seconds;
  a job past `videos.max_seconds` or `videos.max_frames` (10 s, 241 frames by default) needs those raised.
  Its sides are multiples of 32.

  ```yaml
  - tag: minimax-h3
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    fps: 24                           # its only rate
    steps: 50                         # its pipeline's own default: 49 passes of its model
    unguided: true                    # its blocks take no guidance
    makes_sound: true
    inputs: [image]                   # a picture to start from, or none
    size_gb: 144.1                    # what is fetched, of the 498 GB the repository holds
    memory_in_turns_gb: 78            # estimated, not measured: its drawing half is 72.5 GB loaded
    weights: { hub: MiniMaxAI/MiniMax-H3, revision: 12253298adb81e36757eabebb81d2ba1c0cc70cc }
  ```
- **`makes_sound`** is optional (D389): whether the clips the build makes carry sound — `true` or
  `false`, written as one (`"true"` is refused). A **description only**: `GET /pool/status` says the
  model gives back `video_with_sound` where it is `true`, and `video` where it is `false` or unset
  (app-contract §3); nothing that routes reads it — a job's `sound: false` still goes only to a build
  whose engine says it takes it (D376). Only on a build that makes clips: a `pytorch` build of
  `text-to-video`, a hosted build that serves `video` (D340), and a container build of `task:
  video-to-audio` (D355), whose clips always carry sound — there `true` alone, and unset says the
  same; on any other build it is refused at load. Builds of one model may differ: the status then
  says both.

  ```yaml
  - tag: clips-with-sound
    engine: pytorch
    task: text-to-video
    dtype: bfloat16
    makes_sound: true                 # the status says video_with_sound
    weights: { hub: owner/video-and-audio-model, revision: <the commit, 40 hex digits> }
  ```
- **The check of a repository** (`pytorch_builds.check_repository`) holds a repository's file list
  and JSON files to the task. It is pure, with no network of its own: its caller reads the hub. In
  this release the pool does not call it yet: it is what the console's card (D217) will run when a
  build is added. The agent runs the same code (the file is in both packages, byte for byte) on the
  repository's JSON files before it fetches any weights, and on the fetched tree before anything
  loads (host-agent §2.1). It reads pipelines' repositories: the task is the one whose
  registry holds `model_index.json`'s `_class_name`, and it must be the build's `task`. Refused, in
  fixed words:
  - any `.py` file in the repository;
  - a component whose weights are pickles only, or in another framework's format only;
  - an `adapter_config.json` in a component (it names another model to load);
  - any `auto_map` or `quantization_config`, at any depth of any JSON file chosen; a JSON key named
    twice; a JSON file over 64 MB, JSON files over 256 MB together, or one nested deeper than 64 levels;
  - a pipeline the task's registry does not hold, or a list-valued `_class_name`;
  - a (library, class) pair of `model_index.json` that is not among the classes the libraries ship
    (`[null, null]` is an optional component left out): diffusers' models and schedulers,
    transformers' models, tokenizers and processors, or a model or tokenizer of one of diffusers'
    pipeline modules (`["stable_diffusion", "StableDiffusionSafetyChecker"]`);
  - a generic loader — `DiffusionPipeline`, `pipeline`, an `Auto*` class but `Autoencoder*` — named
    in `_class_name`, `architectures`, `tokenizer_class`, `processor_class`, `image_processor_type` or
    `feature_extractor_type` anywhere. Any other name there is let through: the libraries load only
    a class they ship, and one they do not ship loads nothing.

  **A modular pipeline** (D239) is read from `modular_model_index.json` where there is no
  `model_index.json`, or where that names a pipeline that is modular alone (D390): its `_class_name` on the task's modular list (pipelines whose blocks give
  pictures from a prompt alone), its `_blocks_class_name` the one diffusers builds it from. The check
  is told the build's repository: a component the index names from it (and no other commit) is kept —
  a plain folder, a class the libraries ship, of the build's variant — and one from another repository
  is left out, never fetched, with the one step that needs it, where that step only rewrites the
  prompt and the pipeline without it still needs a prompt alone; every component a remaining step
  needs must be kept or made by the library, and a kept one no remaining step needs is not fetched.
  Otherwise the build is refused. An index carrying settings of its own is refused. The files chosen
  are the kept components' folders' and the index.

  The files chosen are those in the folders `model_index.json` names, plus `model_index.json`,
  whose names match the task's patterns (`*.safetensors`, `*.json`) or are a file the libraries'
  tokenizers read (`merges.txt`, `spiece.model`, `tokenizer.model`, `vocab.txt`,
  `chat_template.jinja` and the rest of `tokenizer_files`). Weights and shards' indexes are taken of the
  build's variant only: with `variant: fp16`, only `*.fp16.safetensors` (and their shards, and
  `*.safetensors.index.fp16.json`); without, only those of no variant. Then `include` narrows them:
  a pattern of it matching none is refused, and so is one that leaves out anything but weights, a
  component with nothing left, a component with weights and none of them left, or a shard a chosen
  index names. Single-file checkpoints at the root, `.bin`, `.onnx` and `.msgpack` files beside the
  safetensors, pictures and documentation are never chosen. The build's size is the chosen files'
  sizes summed. Only a class name matching an identifier's pattern, or a path of plain characters,
  is ever repeated in a refusal.
- **Text to image** takes the shape of the container server it replaces, so an application's code
  does not change: inputs `prompt` (1 to 4,000 characters, required), `negative_prompt` (text),
  `steps` (1–100), `width` and `height` (64–2048, multiples of 16), `guidance` (0–50) and `seed`
  (0 to 2⁶³−1); any other input refused. Outputs `image` (a base64 PNG), `seed`, `width`, `height`,
  `steps` and `seconds`. The router reads a predict request's model field only and passes `inputs`
  through, as for every trained model: the agent's server checks them, so no slow or per-task work
  is on the request path.
- **Where it runs: a configured host with an agent, or a rented machine** (S20 stages 2 and 8). A host
  whose engine is `pytorch` is held to what every engine whose server the agent starts is held to
  (D148): it has an `agent` that manages its models, and is reached on loopback or through a
  `tunnel`. Unlike those, it may be `residency: on_demand` (D219): the agent's server loads a build on its
  first request, within its own fit check, so such a host is routable once its set is on disk (D39).
  The agent installs the engine from its locked set on an Apple-silicon Mac, or on Linux with an
  NVIDIA card its set runs on (host-agent §2.3, D294) — or, on x86_64, an AMD card its ROCm set runs
  on (D335); on any other machine it says why in its facts
  and the host never becomes ready. **A machine is rented for it** as for any engine — a shared
  lease, an engine's setup or a model profile on `pytorch` — from a plain Python image its agent
  installs the locked CUDA set on (D300), searched for and sized by the one card its server runs on
  (D301, supervisor §6.1). The console's **Add model** takes ONNX and container builds; a `pytorch`
  build is written in the file.
- **The memory a build needs** (D215 (2)) is sent to the agent with its declarations, a whole
  number of bytes (`memory_bytes` in the *set models* body): what a host of the same platform as
  the machine told — a Mac's (`macos-aarch64-mps`), Linux with an NVIDIA card's
  (`linux-x86_64-cuda`, `linux-aarch64-cuda`) or with AMD's alone (`linux-x86_64-rocm`), read from
  the agents' facts (D299, D335) — measured that
  very build — its tag at its commit — to take loaded; else D207's estimate, its weights plus a tenth plus 3 GiB,
  from the catalog's `size_gb` or the size a host measured its files to be; else nothing, and the
  agent estimates from the files it fetched by the same rule (`sizing.memory_estimate_bytes`, held
  equal to the agent's by a test). The agent's own measurement of the build counts where it is
  more than the pool's figure (D219 (4)): the most it was seen to need, its load and warm-up or any
  request's peak (D220), which the pool keeps by commit and sends back. A build loaded in turns is
  counted otherwise (D235, D262): by what its entry states it needs in turns, `memory_in_turns_gb`,
  sent beside the pool's figure as `memory_in_turns_bytes` (D290), else by the estimate of the half
  it holds — never by the pool's whole figure. A build whose figure is over
  a machine's budget less its reserve, as the host's agent says them, can never load there: the
  agent refuses it before its weights move, and the configuration plan says so on its download
  line (D220) — by its figure in turns where its entry states one: a clip's build always, a
  picture's where that is the smaller. A build the machine's memory cannot take now is the host's reason while it waits,
  in the agent's words with the numbers (`does_not_fit: needs …`), and an event,
  `agent_model_does_not_fit`.

**Refused or waited for.** When no build of the model that any configured host, rented profile or
rented engine could hold would take the request, the answer is `400 kind_not_served` or `400
input_not_accepted`, at once — computed when the configuration loads. A name is read as dispatch
reads it: a catalogued model first, then a build tag. When such a build exists but no ready host
holds one, it is `503 no_eligible_host`, as for a schema requirement — unless what the request
carries is the only thing in the way: every configured host that could hold an accepting build is
ready and either does not hold it or reports through its engine that it does not take the input,
no host the pool could rent would, and no host has failed this request already. That is `400
input_not_accepted`. A host that is not ready, or one the request failed on, may be the one that
takes it, so either is a `503`.

**Waited for, or an operator's to act on.** A `503` with an app key is `no_lease` — which the SDK
does not wait out — when no host the request may be served from holds the model and nothing will
come to: no configured machine of the pool's lists it (a host out of service does not count: it
is back only by an operator's hand); no hosted API holds it that the request may reach through
`bursts.hosted`; no rented machine holds it, nor would one the pool rents for the shared workload
(its rented profiles' models, or the set's), while a shared lease that may rent is open and within
its hours. Read from the router's own copy of the host and lease tables, refreshed on its poll —
and, before it says so where an open lease could change the answer (the pool rents machines
that would hold the model, or a rented machine of the shared workload holds it), the lease table
once more by a read begun after the request arrived (at most one every quarter second, off the
request's event loop, shared by the requests waiting for it), so a lease opened before the
request is never answered `no_lease`; a read that fails answers as before. A change to the
configuration — a host back in service, renting set up, a profile added — is seen at the router's
next read of the file, as for everything else it serves under. A rented machine counts only
while such a lease is open: without one it is parked or leaving, and nothing restarts it. Every
other case is answered as before (`preparing`, `hosts_unreachable`, `no_eligible_host`) — but one.

**A machine being rented for it.** Where such a lease *is* open, a request with an app key for a
model that only a machine the pool rents could serve — no configured machine in service holds it
(`models_only_rented`, computed from the configuration alone), and no hosted API the request may
reach does — that every machine the lease could rent for it would serve (its path's engine, its
kind, what it carries, a schema or runtime class asked for: `rented_machines_for`), and that no
ready machine serves is answered `503 machine_starting` (`Retry-After` 30 s),
the detail saying a machine is being rented for it or naming the rented machine on its way (D315).
Never to a workload's key, nor to a request kept off rented machines; nor for a model no machine is
rented for because its build's repository is gated or private and the pool holds no read token (D395):
that is `no_lease`, saying so without the repository's name, from what the supervisor published. The request's log row carries
that reason, and the supervisor counts those rows — the last minute's — as asking for a machine for
the model ([supervisor.md](supervisor.md) §5.2): read from the router's own snapshot, nothing added
to the request's path but that.

A host whose agent installs its engine (S9) takes `engine_version`: `latest` (the default) or a
pinned version, which the agent installs and the supervisor switches to when the host is idle
and drained ([supervisor.md](supervisor.md) §3.1). Ignored, and said so in plan, for a host whose
agent's owner has not allowed installs.

Such a host may also name **`engine: auto`** (D161): its agent runs vLLM on Linux with an NVIDIA
card of compute capability 8.0 or higher (Ampere onward) and the driver vLLM's locked set needs,
and Ollama anywhere else, and the pool routes to it as the engine it chose
([supervisor.md](supervisor.md) §3.2). A model the chosen engine cannot hold on that card — its
build's precision beyond the card's generation, or the set beyond its memory — is shown as a
configuration problem, as for any host. Each model an `auto` host holds needs a build for both
engines in the catalog, or the configuration is refused naming the model; `auto` on a host whose
agent does not install engines is refused too, since nothing on the machine could act on it. Its `engine_version` is `latest` only: a pinned number names no engine until the agent has chosen one, and the same number can be a version of either.

A **whisper.cpp host** holds the one build it declares, has one worker, and is reached on loopback
or through a tunnel; it must carry an agent that manages its models, which fetches the build and
runs the server (D148), and its residency is `pinned` — the server cannot load a build on first
use. The server cannot say what it holds, so the host is ready when the server answers **and** its
agent reports it started with the build; while the agent is fetching or starting it the host is
`preparing`, with the agent's progress or error as the reason. Test connection, before the host is
saved, does not expect the server to answer yet.

## 5. Routing

**The request's workload comes first** ([workloads.md](workloads.md) §4, D115): a workload's
request may only reach that workload's hosts — and, while none of them holding the requested model
is ready (per model, D118), a bounded share of the shared workload's, behind the shared
workload's own requests. A workload host holding several models takes at most its share of each at
once (workloads.md §12). Everything below is within
what the workload allows. A workload's serving plan (workloads.md §14, D198) replaces the fixed
tiers for its requests with its own order — steady, then `until_ready`, then `when_full`, then a
substitute — judged by the router from the plan and what the supervisor writes for it (the gaps
it marks, the rules in force, where a switched steady serves).

Strict tiers. A lower tier is touched only when every eligible worker above it is busy.

| Tier | Kind | Why |
|---|---|---|
| 0 — first | `local` | Free, and treated as always up (still probed; an unreachable local engine is skipped, not fed) |
| 10 | `fixed-remote` | Steady capacity that exists whether or not it is used |
| 20 | `rented-interruptible`, `rented-on-demand` | Brought up and down on demand, and may vanish mid-run |
| 30 — last | `hosted` | Paid per token from the app's own budget, and only after a request has waited `bursts.hosted.after_s` for a worker above it — or at once for a model no machine serves (D165) |

Per request:

1. **Eligible hosts** = state `ready` (everything that host holds loaded on a pinned host, on
   disk on an on-demand one); a usable variant of the requested model for this request (§4.1, including
   the schema rule) — one that is loaded, or on disk where it is held on demand or its agent is
   loading it (D283); runtime class
   acceptable if the request pinned one. Priority only orders eligible hosts.
2. Take the **highest-priority tier with an idle worker**.
3. Within that tier, the machine that last answered the request's session for this model, where
   the request names a session (`X-GPM-Session`) and that machine is one of the tier with a free
   worker (D244) — the engine there still holds what it read of the conversation; otherwise the host
   with the lowest `busy / total` workers, ties broken by the host's id. The session's host is
   remembered by who asks (workload and app), for `session_affinity_idle_s` after its last request,
   in the router's memory alone. Never a wait and never across a tier; a hosted API is never
   remembered. `session_affinity: off` turns it off; `across_tiers` is not built.
4. All eligible workers busy → queue, **first come, first served**, bounded by the queue
   timeout. No separate lane for short calls: an embedding request waits its turn like any other.
   A request's options (`X-GPM-Priority`, `X-GPM-Keep-On`, `X-GPM-Substitute`, D201) only narrow
   the eligible hosts and its wait; they never move it ahead in the queue (request priority is
   not the host field `priority` above). No eligible `ready` host at all → `503` with a reason —
   unless its workload's plan names a substitute some eligible host holds, which it waits for
   (workloads.md §14.5).
5. If the chosen host fails before the first response byte, retry **once** on the next eligible
   host in the same order. A failure mid-stream is surfaced unchanged.
6. **Its model's run limit** (D314; app-contract.md §5 rule 6): the request's workload's `max_run_s`
   for the model it asked for — the shared workload's from `pool.max_run_s` — read from what the
   router already holds. Counted from the request's send to its engine, each attempt its own. It is
   the timeout of the waits the router already makes — for the engine's headers, for an answer it
   holds — and bounds each read of a stream by what is left; no task is added, and a request with no
   limit is not wrapped. A request naming one of the model's builds by its tag is held to the model's
   limit. Past it, the router cancels the wait, which closes the engine's
   connection (D312), frees the worker, and answers `504 run_limit_exceeded` — or, a stream begun,
   closes the app's connection before the stream's end. Not run again, and not counted as the
   host's failure. `X-GPM-Deadline` plays no part once a request is sent. On a host whose entry for
   the model it runs sets `max_run_s` (§3, D321), that is the limit there instead; read once the
   host is chosen, for each attempt.
7. **The wait for a whole answer, per model and host** (D321; app-contract.md §5 rule 7). A request
   not asked as a stream is sent with a read timeout of its own, read once its host is chosen: the
   run limit of rule 6 where one is set (and 5 s past it, so the limit's own answer is the one
   given); else 3× the slowest recent whole answer of the build on that host; else, never run there,
   3× its slowest on any host — each never under `pool.upstream_read_timeout_s`; else, never run
   anywhere, `pool.first_run_wait_s` (3,600 s). *Recent* is the last 30 days, at most each pair's
   newest 200 runs (`whole_answer.RECENT_S`, `RECENT_RUNS`). The router reads these from the
   `whole_answer_runs` table the supervisor publishes (supervisor.md §4.3) with the host table —
   a lookup, never the request log. Past it: `504 generation_timeout`, not run again, not the host's
   failure, its detail naming the build, the host, the wait and where it came from. A stream keeps
   the host client's read time, `pool.upstream_read_timeout_s`: the longest it may stay silent,
   before its first byte and between its pieces — never a learned total. On a machine whose agent's
   router stands in front of several engines (host-agent.md §2.2, D96), that router waits as long
   as the pool's does: it sets no read limit of its own, and ends the engine's request when the
   pool's router gives up and closes its connection (D322; an agent before gpm-agent 0.68.0 cut an
   answer there at an hour, `502 upstream_unavailable`). **The engine is told the same end** (D324):
   every request the router sends a host that is not a hosted API carries `X-GPM-Run-Limit-S`, beside
   `X-GPM-Model` — the run limit of rule 6 where one is set, a stream's too, else a whole answer's
   wait above, each and 5 s more, in whole seconds rounded up; `none`, the engine's longest (7 days),
   where that would reach 604,800 s or the wait has no end, and for a stream with no limit set, which
   the router bounds by its silence alone. The router so gives up first and answers as above, and its
   close ends the engine's run (D312); an engine with a deadline of its own — the `pytorch` engine's 10
   minutes for a picture, 300 s for speech — takes the header in its place and keeps its own only
   behind a pool that sends none (host-agent.md, the `pytorch` server). The agent's router in front of
   several engines passes it on. Never sent to a hosted API. A clip job carries the job runner's own
   (§5.1). A `/v1/predict` asking its steps (`progress`, the job runner's field, outside the app's
   contract) is answered by the `pytorch` engine line by line, a keep-alive every 15 s, so the read
   never runs out and the engine's told end ends it; it is never learned as a whole answer.

Two consequences of routing to rented hosts last:

- **Rented hosts go idle first**, so idle release lands on exactly the hosts that cost money.
- **What to rent is the overflow** — demand the higher tiers cannot absorb — and rented hosts
  are released in reverse priority order.

One cost to know: strict priority keeps the slowest local engine permanently busy. It adds
throughput but makes per-request latency uneven. The serving host is recorded per call, so the
effect is visible.

### 5.1 Jobs: the router's job runner (S25, D257)

A video (app-contract.md §2) is not a request the router holds while the app waits: it is written to
the `video_jobs` table when it is accepted and answered at once. A **job runner**, a task of each
router's process, looks every `videos.poll_s`, and while it runs fewer than `videos.max_running` on
machines (a hosted API's clips have their own room, below):

1. **Claims** the oldest queued job no runner holds, in one guarded update — a job runs once,
   whichever router asks first — and takes a worker for it through the same dispatch as any request
   (§5): the shared workload's ready machines whose build makes clips, never a hosted API, waiting at
   most 30 s at a time — or, for a workload's job (D394, [workloads.md](workloads.md) §15), claimed
   only when a ready machine of that workload has nothing in hand, one job a machine, apart from
   `videos.max_running`, and never failed `no_capacity`. None free, the job goes back to the queue untried and is looked at again in a
   while; one that has waited `videos.max_queued_s` since it last went into the queue fails
   `no_capacity`. Where no machine takes it, the rule its creation was held to (§4.4) is asked
   again: a job whose every build the catalog says refuses what it carries, or which every ready
   machine holding a build of its model says it does not take and none the pool could rent would,
   fails `input_not_accepted` at once — one accepted before its machines said so does not wait
   out its queue time asking for a machine (D326). A job queued for a model only a machine the pool rents could serve asks the
   shared lease for a machine for it, as a refused request does, where every machine it could rent
   for the model makes clips and takes what the job carries, by its build's entry (D315, D326, [supervisor.md](supervisor.md)
   §5.2).
2. **Runs** it as one `predict` on that build's engine, its step events read as they come
   (host-agent.md §2.1), and holds the worker until the clip is back — minutes, or hours on a Mac.
   A run's limit is its model's on the host's entry where that sets one (§3, D321), else its model's
   in `pool.max_run_s` where the pool's file sets one (D314) — seconds,
   longer or shorter than the defaults, or `unlimited` — sent to the engine as `X-GPM-Run-Limit-S`
   (`none` for unlimited) and, where it is a number, as the body's `deadline_s` too; unset, the
   defaults as before: the shorter of `videos.max_run_s` and the task's own deadline, sent as
   `deadline_s` alone. The runner waits that and a minute more; with no limit it sets no timer, and
   the engine's own most (7 days) ends the run. Past it the job fails `deadline`, not run again.
3. **Keeps** the clip sealed to the job's public key (D258) in the clip store (D259), and
   completes the job in the same transaction that names the file.

Every few seconds it says it still runs its jobs (`heartbeat_at`); a job it no longer holds —
removed, or queued again by another router — it stops, closing its engine's connection. A machine
lost mid-job (a connection cut, a `5xx`, silence past `videos.event_timeout_s`, an answer with no
clip) queues the job again, until `videos.max_attempts` runs, then fails it `host_lost` — a
workload's job whose machine was taken away or destroyed has that run uncounted, three times at most
(D394). A router
that stops gives its jobs back at once; one that dies is found quiet after 30 s by any runner, which
queues them again. A run that breaks off on anything unforeseen gives its job back the same way, and
at each look the runner gives back any job its router holds with no run of its own: no job is held by
a run that is gone. Once its engine has answered, a run is not cut off midway — keeping the clip,
giving the worker back and the log row finish, keeping nothing for a job removed meanwhile. Each run
is a row of the request log (§6), kind `video`. Once a minute the runner also removes jobs past their
time with their clips, and any file in the store no job keeps. A clip is opened whole to be served,
so a router opens and sends at most 4 at once.

**A clip a hosted API makes** (D340). A model's clip builds are all hosted — on one engine
that makes clips, `gemini-api` today — or all the pool's machines' (§4.1 refuses a mix): a job is
read against the engine's own sizes, lengths and frame rate when it is accepted (`video_limits`), and
a hosted API is never a machine's overflow for clips. It is refused there too, `503
no_allowed_source`, where the shared workload has no hosted budget or its worst case is past the
budget's `per_request`, `per_day` or `per_month` — a hold no day or month could take; one only past
what is left of today waits. Such jobs run apart from the machines': at most
`videos.max_hosted_running` (4) at once per router, never counted against `videos.max_running`, which
is the machines' alone — the claim itself chooses which kind it has room for, so jobs of one kind
queued ahead never keep the other's out. For such a job the runner:

1. **Starts it.** It takes a worker of a hosted host that serves the model through the same
   dispatch, with the job's worst case held against the shared workload's hosted budget
   (`pool.bursts.hosted`, D166): its seconds at its size's `video_per_second`, its prompt (a token for
   every 3 bytes) and each picture (10 000 tokens) at the input price, and 8 192 tokens of thinking at
   the output price. **Before it sends anything** it writes the job `in_progress`, one attempt more,
   its operation `STARTING` and what is held (`provider_job`, `provider_at`, `held_usd`). It sends the
   engine's start (`video_start`: for `gemini-api`, `POST interactions` with `background: true`) —
   shielded, so a router stopping meanwhile still learns the answer — writes the operation's name in
   place of `STARTING` (tried again, four times, where the database is busy; never written, the
   operation is cancelled and removed there by the name the run holds, and the job fails
   `provider_lost`, charged as held), and lets the worker go. No worker is held while the clip is
   made.
2. **Reads it by its name** (`video_path`) until it ends, or the job's run limit — counted from
   `provider_at`, by the same rule as a machine's run — passes: then it is cancelled at the provider
   (`video_cancel_path`) and fails `deadline`. Reads are 10 s apart; one the provider does not answer
   (the connection, a `5xx`, a rate limit) is read again after as long as its `retry-after` asks, else
   twice the last wait, up to 120 s — never at once.
3. **Keeps** a made clip exactly as a machine's, and charges it: the seconds asked — what the
   provider bills, for the `duration` it was asked, whatever length the file says — at its size's
   rate, and its input and thinking at what the provider's usage says — the whole hold where nothing
   is known. **No charge passes its hold** (the hold is `capped`). Once the job has ended here, the
   operation is removed from the provider's store (`DELETE`) — stopped first where it ended in a
   status no clip's does; a run broken off before (keeping the clip failed, say) leaves it there for
   the next runner to read and keep.

**The provider's pace.** Each router sends one hosted host's clip operations at most
`videos.hosted_requests_per_minute` (6, below the lowest paid tier's 8) requests a minute, across all
its clips there: reads book their turns and wait for them; a start goes at once where no other start
went to that host in the last turn's time, else back to the queue untried until it may — never holding
a worker while it waits — and, like a cancel or a removal, takes the next read's turn. Routers do not
share a pace: two routers on one key may send twice it.

What the provider refuses at the start, or says when the operation fails (`video_refusal`,
`video_failure`), decides the rest: **any `5xx` to the start** (a gateway's, or the provider's own
after it made the operation) — it may have started it, exactly as when its answer is lost: the job
fails `provider_lost`, charged as held, and is never sent again; **busy** (a `429`) — the job goes
back to the queue untried (its first
`queued_at` still counting toward `max_queued_s`), the host not cooled, since the limit is the clip
model's; **out of money** — the host is taken out (D164) and the job waits for another; **no access**
— the job fails `no_access`, and the router says it once per host and build as an event
`hosted_no_access`, until a clip of that build is made; **an operation the provider failed by its own
fault** — run again as a lost host's job is; **anything else** — the job's own (`engine_refused`, `engine_failed`: its app
reads the provider's words, the operator only the code, D259 (4)). Everywhere else the job and the
event say it in the pool's words, naming at most the provider's status and error code. A start whose
answer was lost after it was sent fails `provider_lost`, charged as held, and is not started again.

**Never started twice.** A router that stops, goes quiet or whose run breaks off leaves such a job
`in_progress`, its claim let go. The next runner to claim it reads it by its name and holds its hold
again — nothing checked, since the provider is making it — never starting it a second time nor
counting an attempt; one still `STARTING` — its start sent, its name never written — is failed
`provider_lost`, charged as held, and never started again. Writing `STARTING`, sending the start and
writing its name are one shielded piece, waited for however often the run is told to stop.
**Each operation is charged once, by the transition that ends it.** A run charges nothing itself:
the job's write that ends its operation charges it in the same transaction — the clip kept (the
seconds asked, never past its hold), the job failed (as held where what was made is not known;
nothing where no start was sent or the provider refused it), started over or lost (what the
provider says was made), or **removed by its app or the operator — whichever router holds it, or
none** (its hold). That transaction marks the job charged (`charged_at`, `charged_usd`) and writes
the request log's row that says so; a write that finds the job charged already, taken, ended or
removed charges nothing. A run's hold in its router's budget is settled at what its own writes
charged and let go otherwise; the router an app removed the job through counts the removal's charge
at once, and every other router counts any charge from the log at its next start — a router does not
see another's charges until then. A run that leaves its operation for another (stopping, or broken
off with the job still being made) logs `router_stopped` or `runner_error`, charging nothing; **a
run whose write finds the job held by another runner** — its own went quiet, and the job was taken
over — logs `job_taken`, charging nothing, and neither cancels nor removes at the provider what that
runner reads (one whose name only it knew it does stop). A job removed while a run reads it is
cancelled and removed at the provider by that run; one removed while no runner holds it is not
cancelled there. A stopping router waits at most 60 s for its runs; one still writing then is left,
and whatever ends its job charges it. A charge is counted only once its transaction has committed.
An ending write is tried again while the database is busy (five times), so a provider's definite "nothing
made" is charged nothing; one never written leaves the job `STARTING` for the next runner, which
fails it charged as held. A transition given no charge charges a started operation its hold. The
start's request is built before the job is written `STARTING`; what stops it before it leaves the
pool (its client closed, the connection refused, no connection free in time) sends the job back
untried and charges nothing. An answer the pool cannot read as an operation fails the job
`bad_output`.

## 6. Request log

Every request is recorded: time, session id if sent, host, worker, model requested, model
served, runtime class, its kind and its body's size (D145), queue wait, latency, token counts,
outcome, the workload it was for, and — for a named app key on the shared pool — its app's name
(`app`, D193; empty for the configured app key and for a workload's key, whose workload names
it). Measures built on output tokens read only the kinds that produce them. It is the source for the
console, for idle detection, for corrupt-output counters, and for the offline join described in
§4.3. It contains **no prompt or completion text**.

**What the app attributed it to** (D370): `tag`, the `X-GPM-Tag` it sent (app-contract.md
§2), NULL where none. A video job keeps its tag on its row, and every log row of the job — its
runs and the charge of a clip a hosted API made — carries it. Nothing that routes, keeps an answer,
holds a budget or admits a request reads it; the stats and `GET /pool/spending` group by it.

**A run stopped at its model's limit** (D314) is `failed`, reason `run_limit_exceeded`: status
`504`, or the status a stream was sent with where one was cut. Its host's failures are not counted.

**Whether a host was asked for its answer whole** (D321): `whole` is 1 where the app asked for no
stream, 0 for a stream — and for a `/v1/predict` asking `progress`, whose end may be its engine's
(D324) — on each row that names a host — NULL where none was asked, and on rows
written before it. The supervisor learns the wait for a whole answer from the `ok` rows marked 1
(§5 rule 7), through a partial index of them (`request_log_whole`). A whole answer cut at its wait
is `failed`, reason `generation_timeout`, its `detail` the wait and where it came from in figures
(`waited 900 s: learned, 12 run(s), slowest 300.0 s`).

**Why an engine refused** (D261): where an engine answers `4xx` or `5xx` with a JSON error, the
router keeps its code as `reason` where it is one (lowercase letters and `_`, at most 40) and, where
the error carries memory figures (`error.memory`, the `pytorch` engine's `does_not_fit`), writes them
as `detail` itself from the numbers alone — `needs 13.44 GB; available 8.64 GB; reserved 2.00 GB; kept
for other requests 0.00 GB`. The engine's own words are never kept: they may repeat what the app sent.
At most 64 KB of the refusal is read for it.

The router only writes it, off its request path. **The supervisor folds it into hourly stats**
(D194, [supervisor.md](supervisor.md) §4.1) — per app, model, host, provider and kind — and
**prunes it** after `stats.keep_requests_days` (default 30, D195), never a row not yet folded and
never, within 32 days, a row that carries a hosted cost, which the budgets read. The measures
that read the newest rows whatever their age — a build's latency at a card (D156) and the
machine record (D69) — keep theirs: the prune spares the newest 20 000 rows each reads.
