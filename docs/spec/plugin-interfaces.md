# Specification — Plug-in Interfaces

> The three places the framework is meant to be extended without forking: **providers**,
> **engines** and **strategies**. Each interface is versioned; a plug-in declares the interface
> version it implements and the pool refuses one it does not support. v1 ships one
> implementation of each, plus a fake provider. Signatures below are illustrative Python; the
> normative part is the operations, their guarantees, and the declared capabilities.

The split matters. A single "host kind" interface mixed two unrelated concerns — *how a machine
is obtained* and *what is running on it*. They vary independently: the same marketplace can run
any engine, and the same engine runs on a laptop, a leased server or a marketplace instance.

| Interface | Answers | Varies with |
|---|---|---|
| **Provider** | How is a machine obtained, priced, kept and given back? | The marketplace or cloud |
| **Engine** | What is serving on the machine, and how do I ask it things? | The inference server |
| **Strategy** | Given the facts, what should the pool do? | The operator's policy |

`local` and `fixed-remote` hosts have **no provider** — nothing obtains or returns them. They
have an engine like any other host.

---

## 1. Provider interface (v2)

A provider is an **HTTP API client** with typed errors, timeouts and retries — never a wrapper
around a command-line tool. Output formats of CLIs change between versions, interactive prompts
need workarounds, errors arrive as text, and a CLI drags in a runtime to install; none of that
is acceptable in an unattended service that spends money.

```python
class Provider(Protocol):
    interface_version: ClassVar[str] = "1"
    capabilities: ProviderCapabilities

    def list_instances(self, label_prefix: str) -> list[Instance]: ...
    def search_offers(self, query: OfferQuery) -> list[Offer]: ...
    def create(self, offer: Offer, spec: InstanceSpec, bid: Money | None) -> Instance: ...
    def set_bid(self, instance: Instance, bid: Money) -> None: ...
    def start(self, instance: Instance) -> None: ...
    def stop(self, instance: Instance) -> None: ...            # keep the disk
    def destroy(self, instance: Instance) -> None: ...
    def status(self, instance: Instance) -> InstanceStatus: ...
    def connection(self, instance: Instance) -> ConnectionInfo: ...
    def reported_charges(self, instance: Instance) -> Charges | None: ...
    def account(self) -> AccountStatus: ...                    # credential valid, credit left
```

### Guarantees the pool requires

| Operation | Guarantee |
|---|---|
| `list_instances` | Returns **every** instance carrying the label prefix, in any state, including stopped ones that still bill storage. The orphan sweep and crash recovery rest on this |
| `create` | Either returns a running-or-scheduling instance, or raises and **leaves nothing behind**. A bid that loses must fail, not leave a parked instance. Its price is the bid for a bid offer; for a spot offer, the most the pool pays, which a provider that takes a maximum price holds the instance to (D132); none on demand. A provider that splits the disk into a part a stop wipes and a kept volume gives the former at least `InstanceSpec.outside_models_gb` — what lies outside the models directory: an engine the machine's agent installs there with the free disk the agent keeps beside it, and the models of an engine that keeps them in a store of its own — and room for the image, raising the total where it must (D300, D313). **Where the provider chooses the machine** after the request, an offer that says a country is created there or not at all (D392): the plug-in asks for it only by the provider's own documented field, reads back where the instance landed, and destroys one placed elsewhere or not said to be anywhere before raising `LandedElsewhere` with the `instance`, whose cost the pool then reads and charges to its lease; if it cannot be destroyed, the same with `still_there` set, and the pool ends it by its label. The provider's own name for the place is kept short and printable, and quoted, in the words. The `Instance` returned says its own `country`: the pool checks it again, and where the plug-in's machine ids name classes (`machine_ids_are_machines` false), None is refused while a limit is set |
| `destroy` | Idempotent. The pool verifies by calling `list_instances` again; it never trusts a return value |
| `status` | Distinguishes at least: running, scheduling, stopped-by-us, **outbid / stopped-by-provider**, gone. `country`, where the provider says it of the instance itself: one said to be in another country than its offer's, which the policy does not allow, is destroyed (D392). An instance the provider has decided not to run is stopped **whatever its container is doing** — outbid while still loading its image included (D109) |
| `search_offers` | Each `Offer` carries what ranking needs: hardware, memory, a throughput proxy, the current minimum bid, on-demand price if any, storage price, download price per gigabyte, download speed, reliability, provider verification flag, a stable machine identifier. Where the provider says them: the accelerator platform its cards run, from who made them (`accelerator`: `cuda` for NVIDIA's, `rocm` for AMD's — the agent's facts' words; `providers.base.accelerator_of`), the machine's accelerator driver (`driver_version`), a CUDA version its driver is known to run (`cuda_version`), its card's compute capability (`compute_capability`, `major.minor` — said by the provider, or known to its plug-in by the card's name from NVIDIA's own table) and its own memory (`ram_gb`) — a field left unset is one the pool does not guess: a card maker, a driver, a CUDA version, a capability or a machine's memory unknown where a filter on it applies is refused (D301). A provider that places an instance by CUDA version, not by machine, scopes its offers to `OfferQuery.min_cuda_version` where it is asked, says in `cuda_version` the least it would place at, and holds the `create` to `InstanceSpec.min_cuda_version` — and likewise by memory: `OfferQuery.min_ram_gb`, `ram_gb`, `InstanceSpec.min_ram_gb`; without a driver or a CUDA version, an offer is refused for an engine that needs one. An offer whose card is a slice of one (NVIDIA's MIG) says so (`card_slice`). `country` is where the machine is, an ISO 3166-1 alpha-2 code (`countries.country_code` reads one) or None where the provider does not say it, or not in a form the plug-in understands — never a guess (D392): while the policy limits countries, None is refused. `OfferQuery.allowed_countries` and `excluded_countries` carry that limit, the European Union as its member states, for a provider whose own API documents a filter for it. `OfferQuery` also carries `max_gpus`, `whole_cards` (no slice), `min_compute_capability`, `min_ram_gb` and `accelerators` — the platforms the cards must run, where the search is for one engine's machine — each a filter to apply only where it hides no offer the pool would take (D123). `accelerators` set means every offer returned may be left out unless its own `accelerator` is one of them, an empty one that nothing could pass and no market need be asked; unset — the search for a machine the pool already holds — means no maker is asked for. The pool applies the same condition to every offer whatever the provider left out, so a provider that cannot filter by maker returns what it has — but one whose offers say no `accelerator` at all rents nothing, for any engine, until they do (D303) |
| `reported_charges` | What the provider says the instance has cost so far, or `None` if it cannot say. Asked every pass while the pool holds the instance and, where `reports_charges` is declared, every 10 minutes for 48 hours after it was released (D323): it must answer for an instance it no longer lists — from the provider's billing where it can, else `None` — and then gets `instance_id`, `label` and `machine_id` alone. No figure is `None`, never zero; raise only when the read itself failed. Many instances may be asked in a row, so a provider that bills them in one list fetches it once and answers each from it. `Charges.final` set says the figure is the instance's whole charge, and the pool stops asking; left unset, it asks until the 48 hours end |
| Every operation | Bounded by a timeout; raises typed errors (`ProviderAuthError`, `ProviderRateLimited`, `ProviderUnavailable`, `OfferGone`, `BidLost`, and `LandedElsewhere`, an `OfferGone` whose class of machine is not asked for again for an hour at least by a search that limits countries, and which ends the round, D392); never blocks indefinitely. `OfferGone` and `BidLost` carry the provider's own answer as `response` where it gave one (`answer_of`, with the plug-in's credential taken out) |
| `BidLost` | Carries the provider's answer (`response`) and, where the attempt created an instance, that instance's state as read **before** it was destroyed (`instance_state`) — with every credential-named field replaced. The pool writes both into the `bid_failed` event, and replaces credentials once more before it does |

**`self_terminate_request(action)`** returns the call one instance makes to end itself — method,
URL, headers, optional body — never a command line (D71). Header values may name an environment
variable the provider injects; the account credential never appears. The host decides how to make
the call, because what a machine has to make it with is not the provider's business.

**Optional: `offer_for_machine(machine_id, gpus)`** — the current bid listing for one machine's
slice, asked of the machine itself whether or not anyone may rent it (D109). The ordinary search
lists rentable machines only, and a machine the pool was just outbid on is held by whoever
outbid it — so without this the pool has no price to re-bid against, and lets the host go. A
provider without it is not an error: an outbid host whose machine the search cannot see is
released.

**Optional in an instance's status: `startup_material`** — true, false, or unknown. A provider
that can tell whether an instance still carries the start-up material it was created with says
so, and the pool ends a host that lost it (D65). A provider that cannot leaves it unknown, and
the pool falls back to its give-up rule for hosts that never start.

**Optional in an instance's status: `reported`** — the provider's own words for the instance's
state, on one line (Vast's, for example: its actual, intended, current and next state and its
message). The pool keeps it with the event whenever it acts on a stopped instance, since the
machine is destroyed straight after and that line is the only account of why; a provider
without it is heard through its `detail`. The pool makes it one printable line of at most 300
characters before it keeps it anywhere: a provider's message may be relayed from the machine's
own operator (T7).

### Declared capabilities

A provider states what it can do; the pool adapts rather than assumes.

| Capability | If absent |
|---|---|
| `interruptible` — instances can be taken away: outbid, or reclaimed at a spot price. Each offer's `bidding` says whether the pool sets its price (a bid) or the provider does (a spot price, which may move while the instance runs; `status` reports it as `bid_hourly`) (D132) | Every offer is on demand; `create` takes no price; a search for bid and spot offers alone (`rented.mode: interruptible`) does not ask the provider, and says why (D317) |
| `interruption_notice` — the provider warns before taking an instance away, and `status` says `interrupting` | The pool learns of an interruption only when the instance stops |
| `parkable` — an instance can be stopped with its disk kept | "Park" is unavailable; tear-down is always destroy |
| `same_machine_rebid` — a stopped instance can be restarted by raising its bid | Eviction choice is "replace" only |
| `self_terminate` — an **instance-scoped** credential lets an instance end itself | No dead-man timer; the pool refuses leases longer than a short maximum on this provider. The start-up script still carries the pool's key and the engine's start, without the timer (D140) |
| `reports_charges` | Spend is estimate-only; what is spent on this provider is held back at its wide cap margin — its own, never another provider's (D318) — and the console says why |
| `reports_balance` — `account()`'s `credit_remaining` is the account's balance in dollars, as the provider's API documents it (D188) | The balance is never read on schedule or acted on; the operator may type one, which the pool counts down |
| `price_history` | Volatility-aware bidding relies on the pool's own samples only |
| `direct_port_mapping` — a public port can be mapped to the engine | `http` / `https` transports to rented hosts are unavailable; `tunnel` only |
| `needs_pool_ssh_key` — the provider puts none of the account's SSH keys on an instance, so the pool reaches one only with `rented.ssh_key`, whose public half the start-up script installs from the `.pub` beside it (D210). With it, a change that leaves the connection enabled without a usable key (unset, its private file missing, or no `.pub`) is refused however it arrives, and shown as refused in every preview; the connection is neither searched nor rented from while the key is unusable; the reason is shown with the provider's errors | The pool relies on the account's own keys where `rented.ssh_key` is not set |
| `accelerators` — the accelerator platforms whose machines it rents (`cuda`, `rocm`), where its start can hand a container that platform's cards (D328). A search for a machine of a platform it does not name does not call it, and says why, as one for listings it sells none of does (D317) | Asked for a machine of any platform; its offers' own `accelerator` still decides each |
| `private_images` — `create` also takes `registry_login=` (registry, user name, password), for the provider's own create call alone, never written down or put on the machine by the plug-in (D183) | An image whose registry needs a login is not rented from this provider; nothing else changes, and `create` is never handed a login |
| `volumes`, with their **reach** — `machine` (re-attaches only on the machine it was made on) or `data_center` (any later instance there can mount it at creation) (D116, D139). A volume is asked for at `create` in `InstanceSpec.volume` (`VolumeSpec`: an existing volume, or a new one of a size, labelled for the sweep, and the role it is mounted for — *fill* or *read*, at the agent's constant paths). A data-center volume places the instance in its data center or the create fails as `OfferGone`; the plug-in checks where the instance landed and gives it up if elsewhere. `Offer.locations` says where an offer can land now, and `Offer.volume_per_gb_hourly` what a volume costs there; `list_volumes` and `delete_volume` serve the sweep. A plug-in may state `volume_reach` without `volumes`, for storage the provider sells but the plug-in does not use, so the console can say why it is not offered | No volume: every host fetches. Only `data_center` is offered to the operator (D139) |

### Version 2: the credential handed in, and how it presents itself (D134)

Every member is optional, read where present, so a version-1 plug-in still loads and runs — it
reads its own credential, and the console says so and offers no field for one.

```python
    interface_version: ClassVar[str] = "2"
    display_name: ClassVar[str]               # "Vast.ai"; the entry-point name where absent
    icon: ClassVar[str | None]                # a small SVG (≤16 KB), drawn as an image, never markup
    icon_url: ClassVar[str | None]            # an https address of a logo: reported, never loaded by the console
    endpoint_settings: ClassVar[tuple[str, ...]]  # the settings that decide where the credential goes
    offered: ClassVar[bool] = True            # False keeps a test double off Add provider
    credential_env: str                       # the variable read when nothing else is given
    credential_format: ClassVar[str | None]   # what the credential is, where more than one key (≤200 chars)

    def set_credential(self, credential: str | None) -> None: ...
```

- **The supervisor hands the plug-in its credential** and the plug-in reads no environment itself
  (providers.md §5). A new credential takes effect from the next call; a client built with the
  old one is closed once its calls have finished.
- **A stored credential is bound to `endpoint_settings`**: a connection whose values for them
  change no longer gets it.
- **`credential_format`** is shown under the credential field: a provider whose credential is a
  client id and a secret (Verda) says how the two are written as one value.

### The fake provider

Ships with the framework and implements the full interface in memory. It can be scripted:
offers and floors over time, a bid lost between search and create, an instance parked by the
provider, an eviction at a chosen moment, a `destroy` that fails the first time, charges that
drift from the estimate. **The entire supervisor test suite runs against it; no test needs a
cloud account.**

---

## 2. Engine interface (v1)

An engine adapter tells the pool how to talk to one kind of inference server. The router
**passes requests through in the engine's own API wherever the chosen host speaks the request's
format** — an app written for engine X talks to a pool of engine-X hosts untouched. Only between
OpenAI's Chat Completions and Anthropic's Messages (D169), and only where the model is served by
hosts that speak the other, does it translate — by two closed mappings that refuse what they
cannot carry rather than lose it, since translation is where tool-calling and structured-output
fidelity get lost. Each engine's `inference_paths` is what it speaks natively; Anthropic's paths
are read by one shared module (`anthropic_api`), as OpenAI's are.

**A pool may run a different engine on each host** (D93) — `engine:` on a host, the pool's own
where a host says nothing, and `rented.engine` for the machines it buys, which is `vllm` unless
it says otherwise (D147). What makes this safe is that both
shipped engines serve one wire API (D89), so a request is read the same way wherever it goes:

- **The path chooses how a request is read**, not the host: it must be understood before the
  pool knows where it will go. Engines serving the same path read it identically, by
  construction — they share one module for it.
- **A request only reaches a host whose engine serves its path.** Ollama serves its own API
  beside the shared one and vLLM does not, so an `/api/*` request is eligible only on Ollama
  hosts. Without this the pool would hand a request to a machine that answers 404 to it.
- **A catalog variant may name the engine it is for**, and is then offered only to hosts running
  it — the same model is a plain tag to one engine and a model-hub repository to another. A
  variant naming no engine works anywhere, which is what every catalog written before this
  means.
- **A rented host keeps the engine it was rented with** (D103). Switching `rented.engine`
  changes what the pool rents next — image, start, port, download directory — and nothing about
  a machine already running: it is probed, dialled and prepared as what it is.

```python
class Engine(Protocol):
    interface_version: ClassVar[str] = "1"
    name: ClassVar[str]
    serves_one_model: ClassVar[bool] = False    # one process, one model?
    builds_on_hub: ClassVar[bool] = False       # are its builds model-hub repositories? (D100)
    options: ClassVar[dict[str, EngineOption]] = {}   # named options of its own start (D100)

    # --- used by the router, on the request path: must be cheap and never block ---
    def inference_paths(self) -> set[str]: ...                      # paths that take a worker
    def requested_model(self, path: str, body: bytes) -> str | None: ...
    def with_model(self, path: str, body: bytes, tag: str) -> bytes: ...   # rewrite the model field only
    def wants_schema(self, path: str, body: bytes) -> bool: ...     # structured output requested?
    def is_streaming(self, path: str, body: bytes) -> bool: ...

    # --- used by the supervisor ---
    async def health(self, conn: Connection) -> Health: ...
    async def models_present(self, conn: Connection) -> set[str]: ...
    async def models_resident(self, conn: Connection) -> set[str]: ...
    async def occupancy(self, conn: Connection) -> Occupancy | None: ...
    async def pull(self, conn: Connection, tag: str) -> AsyncIterator[PullProgress]: ...
    async def load_and_pin(self, conn: Connection, tags: list[str]) -> None: ...
    async def smoke_test(self, conn: Connection, tag: str, schema: bool) -> SmokeResult: ...
    def launch_settings(self, workers: int, context: int, n_models: int) -> dict[str, str]: ...
    def looks_corrupt(self, text: str) -> bool: ...
```

**`openai-api`, the engine of a hosted API** (D164, D166). It reads requests as the shared
OpenAI-shaped module does, and the router changes three things only: the model field (to the
provider's name for the build), the key (the app's stripped, the provider's added, D167), and — for
a streamed request — `stream_options: {include_usage: true}`, whose extra usage chunk is removed
from the stream where the app did not ask for it. One more, to OpenAI's own API alone (a host whose
`base_url` is the `openai` preset's, `https://api.openai.com/v1`): a `/v1/chat/completions`
request's `max_tokens` is sent as `max_completion_tokens`, which OpenAI takes on every chat model
and its newer and reasoning models require — dropped instead where the request names
`max_completion_tokens` too, the newer name winning (D381). Every other provider, the `openai-compatible`
preset's included, is sent `max_tokens` as the app wrote it. Its supervisor side asks `/v1/models`; it has no
pull, load or launch settings. It reads a provider's refusals into *busy*, *out of money* and *the
request's own* — an error given alone or wrapped in a list; a `402` or a code that means out of
money first, then words that mean it, except that in a `429` whose `status` is `RESOURCE_EXHAUSTED`
(looked for in the raw bytes too) "billing" and "quota exceeded" do not, being that rate limit's
own words (D223); then one whose limit is nothing (`limit: 0`, or a `QuotaFailure` with
`quotaValue` 0) is `no_quota` — tried on another host (D229); then the busy statuses. A code of
its safety system — `moderation_blocked`, `content_policy_violation`, read after out of money — is
*content refused* (D383): a picture request is answered the router's `422 content_refused`, never
tried elsewhere, nothing held against the host. An engine that translates may say a whole answer
refused for its content too (its translation's `content_refusal`: Gemini's picture answer with no
picture and a blocked prompt or a safety-family finish). An engine whose translation sends no picture
size where none is asked says the size tier its provider then draws (`picture_default_tier`: `1K` for
`gemini-api`), which a build priced by size is held at (D384). An answer's cost is its own counts at the catalog's
prices; one that generated is never charged for less output than `total_tokens` less the prompt,
since a provider that leaves thinking tokens out of `completion_tokens` still bills them (D223).
The request log's `tokens_out` stays `completion_tokens` as the provider said it.

### Guarantees the pool requires

| Operation | Guarantee |
|---|---|
| `requested_model` | Reads the model the engine will read. Raises `AmbiguousField` for a body in which a field the pool reads appears twice or in another letter case, when this engine's decoder could pick a different value than the pool's (D141) |
| `with_model` | Changes the top-level model field — the one `requested_model` read — and **nothing else**, byte-for-byte otherwise. The router relies on this to keep passthrough exact |
| `models_resident` | Reports what is loaded *now*. The "whole model set on every host" rule and eviction detection rest on it |
| `load_and_pin` | Loads all the tags and configures them to stay loaded; raises if they cannot all be resident together |
| `launch_settings` | Environment or flags that make the engine run `workers` requests in parallel at `context`, holding `n_models` models — used only on hosts the pool creates |
| `smoke_test` | A short fixed generation; with `schema=True`, reports whether a structured-output schema was actually **enforced**, not merely accepted |
| `looks_corrupt` | Engine-specific signs of a degraded back-end (reserved tokens leaking, repetition collapse); feeds quarantine |
| `occupancy` | Requests running, requests **waiting inside the engine**, and cache used — or `None` where the engine cannot say, which means "judge me by worker slots". Read by the supervisor on its own pass, never on the request path (D91) |
| `serves_one_model` | Declared, not inferred. `True` refuses a pool whose `models_per_host` is `all` **at load**, rather than after a machine has been rented that could never become ready (D89) |

### Version 2: kinds, inputs and uploads (D142–D144, D148)

Version 2 adds, every member optional so a version-1 plug-in still loads as one serving chat and
embeddings: On a path several engines share, the router reads requests with a version-2 engine's
reader where one is installed, so a version-1 plug-in never switches off what a version-2 one reads.

```python
    kinds: ClassVar[frozenset[str]]          # what it can serve: chat, embed, transcribe, rerank, predict,
                                             # image, speech, realtime (S21)
    def kind_of(self, path: str) -> str | None: ...                       # its own paths only
    def request_facts(self, path: str, content_type: str, body: bytes) -> RequestFacts: ...
    def rewrite_model(self, path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]: ...
    async def observed_inputs(self, conn: Connection, tags: set[str]) -> dict[str, set[str]] | None: ...
    default_image: ClassVar[str]             # the pinned image rented hosts start from (D147)
    image_needs: ClassVar[dict[str, str]]    # kind -> what the image must carry for it (D146)
    residency_from_agent: ClassVar[bool]     # what it holds is the host agent's to say (D148)
    max_workers: ClassVar[int | None]        # requests it serves at once, where it is bounded
    accelerators: ClassVar[tuple[str, ...]]  # the platforms its rented image runs on (D303)
    image_tag_suffix: ClassVar[dict[str, str]]  # its image's tag, per platform after the first (D309)
    image_repository: ClassVar[dict[str, str]]  # its image's own repository, per platform after the first
    single_card_platforms: ClassVar[tuple[str, ...]]  # where a rented machine is held to one card
```

| Member | Guarantee |
|---|---|
| `kinds`, `kind_of` | Declared, never inferred, and never inherited from a shared list: an engine that cannot run a kind does not claim it. Configuration load refuses a build whose `serves` its engine does not declare (D147). `openai-api` claims `image`, `speech` and `realtime` on their paths (D224); `pytorch` claims `image` too, served only by translation to its `predict` (D228) |
| `request_facts` | Model, stream, schema, kind and the inputs carried (`image`, `audio`), read **once** from a body the router has already bounded (D144). Raises `AmbiguousField` (D141), `MediaNotInline` for a link or an unknown part type (D143), `BadUpload` for a form it would have to guess about (D144) |
| `rewrite_model` | For JSON, `with_model`'s rule. For an upload, returns a **rebuilt** form — its own boundary, canonical part headers, the `model` part rewritten — and the new content type; every file's bytes untouched |
| `observed_inputs` | What each tag accepts on this host, where the engine can say (Ollama's capabilities); `None` where it cannot, and the catalog's declaration stands (D143) |
| `image_needs` | Per kind, an image capability a rented host holding such a build must start from (§"Choosing the build per machine") |
| `residency_from_agent` | The server cannot say what it holds: the host must carry an agent that manages its models, and the host is resident in what that agent reports loaded. Refused at load without one. Where such an engine has no `observed_inputs`, what each build takes besides text is what its agent says on the build's row (`inputs`), and a build it says nothing of is unknown (D282) |
| `max_workers` | A host running it is refused at load with more workers than this |
| `accelerators` | The accelerator platforms the image a rented host starts from runs on, in the agent's facts' words (`cuda`, `rocm`), the engine's own order. The pool searches for a machine of one at a time: the first that the operator's lists — `rented.capabilities`, the search's `accelerators` and a profile's own — leave, in this order, never the lists' (D309), and, where a list names a platform, the next only in a pass where that search found no offer that passes (D328); its builds are chosen for each. Declared, never inferred from an image's name: the pool rents for the engine only a machine whose offer says its cards are that platform's, and refuses one that says another or none (D303, supervisor §6.1). It covers every image the engine is started from — its tracked line, its shipped default, an operator's `rented.image` or `rented.images`, a container build's own — save for a platform whose image the engine names apart (`image_tag_suffix`, `image_repository`), for which an image the operator pins is refused. An engine that says none is taken to run on `cuda`, which is what an engine written before this was built for. An engine its agent installs from locked sets (`installed_by_agent`) is rented only on the platforms the agent package carries a set for (D335): another it says is never searched — not after the first either, where it is said not searched and why — and a list that leaves it only such a platform is refused in those words. Every shipped engine says `("cuda",)` but Ollama, vLLM, `pytorch` and `onnx`, `("cuda", "rocm")` |
| `image_tag_suffix` | For a platform after the first in `accelerators` whose image the engine publishes apart, what that image's tag adds: the same version built for that platform (Ollama's `{"rocm": "-rocm"}`: `ollama/ollama:0.40.15-rocm`). Such a machine starts from the engine's own image for it — the release followed for that platform's machines, a line of its own judged by them alone (D316), else its `default_image` — with this added; an image the operator pins is refused for it. A platform it names none for runs the same images as the first, pinned ones included (D303's meaning). Empty for an engine of one platform |
| `image_repository` | For a platform after the first in `accelerators` whose image the engine publishes in a repository of its own, that repository: the same release under the same tag there (vLLM's `{"rocm": "vllm/vllm-openai-rocm"}`: `vllm/vllm-openai-rocm:v0.33.0`). Such a platform's image is apart as one named by a suffix is — the engine's own, never one the operator pins — and its releases are a line of their own in the tracker's table, marked with the platform, never matched by driver, judged by that platform's machines alone (D316, D332). Only for an image of the engine's own repository (its `default_image`'s), whose tags that one repeats. Where an engine names a platform both here and in `image_tag_suffix`, the repository is taken and the suffix is not read. Empty for every shipped engine but vLLM |
| `single_card_platforms` | The platforms on which a machine rented for the engine is searched for with one card (`max_gpus: 1`, whatever the operator allowed), and on which a profile split across cards or a search for groups of cards is refused when the file loads (where the platform is searched first; searched after another, D328, it is not searched for such a machine): where the engine's start places its copies on its first platform's cards alone, another card would be paid for and never used. vLLM's `("rocm",)`: its launcher pins copies by `CUDA_VISIBLE_DEVICES`, counted with `nvidia-smi` (D107, D332). Empty for every other shipped engine |

The shipped engines: **Ollama** (chat, embeddings), **vLLM** (chat, embeddings, transcription,
ranking) and **whisper.cpp** (transcription; one model per server; its host must carry an agent,
D148), **`onnx`** (prediction: an ONNX file on the pool's own server, D179) and **`container`**
(prediction: an operator's image answering the predict contract, D180) — both run by the host's
agent, which every host holding them must carry.

**A hosted engine that makes clips** (D340) claims `video` in `kinds` and has these members,
which the router's job runner calls — never a request's path. Each is pure: it builds a path and a
body, or reads an answer; the runner sends them with the host's own client, under its base URL, and
follows no address a provider gives. `gemini-api` has them, over Google's Interactions API.

```python
    def video_limits(self) -> hosted_video.Limits: ...      # sizes, default size, least/most seconds, fps,
                                                            # fields it takes, reference pictures
    def video_start(self, tag, inputs, seconds, size) -> tuple[str, dict]: ...   # the path and body that start it
    def video_path(self, name) -> str | None: ...           # where it is read and removed; None: not a name
    def video_cancel_path(self, name) -> str | None: ...
    def video_read(self, answer) -> hosted_video.Operation: ...   # name, running/done/failed/cancelled/other,
                                                            # the clip as base64, its media type, usage, errors
    def video_refusal(self, status: int, body: bytes) -> str: ... # busy | out_of_funds | no_access |
    def video_failure(self, errors) -> str: ...             #   transient | refused | content_refused
```

| Member | Guarantee |
|---|---|
| `video_limits` | What a job for its builds may ask, read before the job is written: a job outside it is refused `400` and nothing is sent. Its frame rate is the provider's, never the pool's `videos.fps` |
| `video_start` | Starts the clip as an operation the provider runs on its own — answered at once with its name, not when the clip is made — so the runner holds a worker only for the start |
| `video_path`, `video_cancel_path` | None for a name that is not one: nothing a provider answers is put in a path unchecked (no `/`, no dot-only name) |
| `video_read` | Reads a start's answer and a read's alike. A clip named only by an address is no clip. Its usage says whether the provider gave its output by kind (`by_kind`): without that, no output is taken for words or thinking but the thinking said apart |
| `video_refusal`, `video_failure` | What a refused start, or a failed operation, means for the job: **busy** and **out of money** — nothing was made, the job is started again later, untried; **no access** — this key may never use this build as it stands (D229's rule); **transient** — the provider's own fault, run again as a lost host's job; **refused** — the job's own; **content refused** — the provider's safety system would not make it (D383): the job fails `content_refused`, final, nothing held against the host |

### Why occupancy exists

Worker slots are exact for an engine that serves one request per slot, and misleading for one
that batches. A batching engine admitted at a hundred slots is rarely *all* busy and queues the
overflow internally, so "all workers busy" — which drives queueing, scale-up and the
`$/h ÷ tokens per second` ranking — would read as headroom while requests piled up somewhere
the pool cannot see. An engine that knows says so; one that does not is judged as before.

### The wire API

Both shipped engines serve the **OpenAI-shaped `/v1` paths**, and the SDK speaks them by
default (D89). The router still never translates between APIs: these are the same paths and the
same bodies on both engines, which is what lets a pool of either answer the same request. Ollama
also serves its own native API, and those paths keep working; a request arrives on whichever
surface the app used and is passed through on that surface.

The first engine is Ollama. **The second is vLLM** (D90), which differs in three ways the
interface had to accommodate:

- **It serves one model per process.** `serves_one_model` is `True`, and such a pool spreads its
  set across hosts (`models_per_host: declared`).
- **It cannot fetch a model over its own API.** `pull` refuses, **unretryably** — weights arrive
  from a model hub before the engine starts, so a vLLM host is prepared through the pool's agent
  or by its owner. A retryable refusal would have the supervisor retry a download that cannot
  happen and give up on the host for the wrong reason.
- **It is launched with its model and holds it for the process's life**, so `load_and_pin`
  verifies rather than acts, and `models_resident` and `models_available` are the same set.

### Starting vLLM on a host the pool creates

An engine declares **`loads_by_restart`** when a downloaded model is served by starting it
again rather than by asking it to load (D97), and may offer a **`default_start_command`** for
hosts the pool creates. vLLM does both: with no `engine_start` configured, the pool's restart
script runs the agent's own launcher,

```
python3 /var/run/gpm/gpm-agent.pyz vllm-start --models-dir /opt/gpm/models --port 8000 [--proxy]
```

which does nothing at boot (no models yet), and once the pool asks for the restart starts vLLM on
what the agent fetched — reading numbers from the environment file the agent writes, and names
from the directories it made, so no text from the pool reaches a command (D41). An operator may
still set `engine_start`; one written for a *different* engine is refused at load.

### Named options of an engine's own start (D100)

An engine may declare **named options** — `EngineOption(label, families)` — that its own start
can switch on. vLLM offers three:

| Option | What an app gets | Families (`model_type`) |
|---|---|---|
| `tool_calling` | `tools` in a request, `tool_calls` in the reply | `gemma4`, `gpt_oss`, `qwen2`, `qwen3`, `qwen3_moe` |
| `reasoning` | a thinking model's reasoning apart from its answer | `gemma4`, `qwen3`, `qwen3_moe` |
| `expert_parallel` | a mixture-of-experts model's experts spread across the machine's cards (`--enable-expert-parallel`, no value; nothing for a model with no experts) | every family (`*`) |

`rented.engine_options` names the ones in force, and `rented.profile_engine_options.<profile>` more
for one profile's machines (D366), held to the same rules; a name the engine does not offer is refused at
load, and so is naming any beside an `engine_start` (which replaces the engine's own start). The
pool writes each **name** into the machine's start (`vllm-start … --option tool_calling`); the
agent's launcher holds the flags, and chooses them per model by the family in that model's own
`config.json`. A model whose family has no such option starts without it, and the launcher says
so. The two tables — the engine's families and the launcher's flags — are kept equal by a test.

### Finding builds on the model hub (D100)

An engine that declares **`builds_on_hub`** has builds that are model-hub repositories, and the
pool looks them up for the operator: `GET /pool/builds?model=` searches the hub for the pool's
name in both spellings publishers use, most downloaded first, and sorts the answer — the
**original** (carrying the searched name, the most linked-to first, with the same publisher's other
originals of the same family) and each one's **builds** (quantisations, by the hub's own link) offered; files for other
engines (GGUF, MLX, no safetensors) and different models (fine-tunes, merges, quantisations of
something else) left out and counted. Each build carries its precision, its weight files' size,
the cards it runs on and runs at full speed on, its family and the options that apply to it, and
whether a rented host can fetch it: a **gated** repository cannot be picked, because the hub is
asked — and a rented host fetches — with no account.

### Choosing the build per machine

An engine published once per accelerator generation is configured as a list, newest first, and
the pool takes the first build a machine's driver can run (D92):

```yaml
rented:
  images:
    - { image: "vastai/vllm:v0.29.0-cuda-13.0", min_driver: "580", capabilities: [audio-decoding] }
    - { image: "vastai/vllm:v0.29.0-cuda-12.9", min_driver: "550", capabilities: [audio-decoding] }
```

A machine whose offer reports no driver but says the CUDA version it runs (`Offer.cuda_version`) is
matched by that CUDA (D339): an image fits where the CUDA is at or above the least CUDA
major whose least driver is not below the image's `min_driver` (580 at 13.0; 550 at 13.0 too —
held to the next major, never looser). The search asks a provider that places machines by CUDA for
the least CUDA an image runs at, and the machine is created held to the CUDA its offer said. An
offer that says neither fits nothing.

With neither `images` nor `image` named — or `image: latest` — rented hosts start from **the
rented engine's newest release, kept current** (D177, `engine_images.py`): the supervisor asks
Docker Hub's tag list of the engine's official image every six hours, off every request's and
pass's way, and takes the highest release tag built for x86-64 — `ollama/ollama:X.Y.Z`,
`vllm/vllm-openai:vX.Y.Z` (CUDA 13, driver 580+). Never `latest`, a nightly, a release candidate or
another accelerator's build. **A line the engine no longer publishes is pinned**
(`engine_images.PINNED`, D341): its last release, named by tag and digest, listed after
the followed lines and matched per machine as `images` are — never asked about, on trial, dropped
or moved. vLLM's CUDA 12.9 build is one: a machine whose driver is 550 or later but below 580
starts from `vllm/vllm-openai:v0.32.0-cu129@sha256:bc0445dac61a…`, and serves only what vLLM 0.32
can — the pool does not judge which vLLM version a build needs, only what an image carries
(`image_needs`, D146), and the pinned image, vLLM's own, carries nothing said. A machine that says
no driver meets its 550 at CUDA 13.0 (D339), so is never given it. Until the registry first
answers, the shipped image (no driver floor) is taken first, as below.

**Each platform follows its own release** (D316): where a search may rent the engine's machines on a platform whose image it names apart (`image_tag_suffix`: Ollama's `-rocm`),
that image is a line of its own — the newest release whose image for the platform is listed for
x86-64 (`ollama/ollama:X.Y.Z-rocm`) — and the engine's first platform's line takes the newest
release of its own image, never waiting on another's. One listing serves every platform; the
registry is asked at once when a search for such a platform is put in the file (D309). An image
the engine publishes in a repository of its own (`image_repository`) is a line of that repository,
in the same table: vLLM's `vllm/vllm-openai-rocm:vX.Y.Z` — the plain release tag, vLLM's build on
its default ROCm for that release (the same digest as its `vX.Y.Z-rocm<N>`), never a `-rocm<N>`,
`-base` or candidate tag — asked about only while a search may rent vLLM's machines on `rocm`, and
otherwise kept, unasked and unshown, until one is again (D332).
A new release is **on trial** on each platform until a host of that platform started from it
serves; two such hosts whose engine never answered **drop** it for that platform's machines, for
good — they go back to the last release that served on them; where none has, to the release
before, still on trial; where there is none, to the engine's shipped version's image (with the
suffix), the registry asked again at once for the newest release not dropped. The other platform's
line is untouched, and a release proven on one maker's machines is on trial on the other's. **The
two makers' machines may therefore run different releases.** Running
hosts keep their image. Until the registry first answers, the engine's shipped `default_image` is
used (`ollama/ollama:0.40.15`, `vllm/vllm-openai:v0.33.0`). The Engine tab shows, for the first
platform (`platform`) and for each other platform a search may rent on (`platforms[]`), the image,
whether it is on trial, the one before and anything dropped — a platform's `image` null where its
machines start from the shipped version's, which its `shipped` names, its `repo` the repository its
line follows, and `same_release` false where they run another release than the first platform's
(`platform_images`: those followed; a line of a platform's own repository is listed under the
engine's first line alone, with `suffix` empty), and each pinned line (`pinned_lines`: `line`,
`image`, `min_driver`, `note`) once a release is followed; `GET /pool/status` carries it as
`renting.images`, `pinned_lines` always. Events `engine_image_new`, `engine_image_proven` and
`engine_image_dropped` name the platform (`numbers.platform`), and say what another platform's
machines start from where it is another release. Changing engine never leaves the other engine's image behind (D147).

**Ollama is started by the pool** on a rented host (D177): `ollama serve` in the background, on
loopback at the pool's port, through the restart script — since a provider's launch mode may skip
an image's own start. On a machine with more than one NVIDIA card, or more than one AMD card
(ROCm's `/dev/kfd` beside more than one render node), once the agent's archive is there, the same
script runs the agent's `ollama-start` instead: a server per card behind the router (D190,
D329, host-agent §2.4), or the one server where the models do not fit a card (D191) or AMD's
cards are not all one product. `rented.engine_start` replaces both.

An image's `capabilities` say what it carries beyond the engine — `audio-decoding` for vLLM's
audio extra. An engine names what its image must carry per kind (`image_needs`; vLLM:
`{transcribe: audio-decoding}`). The pool chooses, among the images carrying what a host's builds
need, the first whose driver floor the machine meets — refusing the offer before the bid when none
does — and refuses at load a configuration whose rented models need what no listed image carries
(`image:` alone carries nothing said). The host's agent verifies the claim: its facts' `engine.carries`
lists what the engine's installation was found to carry, and a host missing what its image was
chosen for is given up with the reason (D146).

A machine that can run none is refused **before it is bid on**. `image:` alone still means one
build for every machine, and the driver floor in the offer policy is then what keeps an unusable
machine out.

**A profile may name its own image** (`rented.profile_images.<profile>`, D366): the
shared lease's machines of that profile start from it instead of their engine's — the tracked line,
`image:` or `images:` — while every other profile keeps its engine's, the tracked release still
tracked. It is one image, **pinned by digest** (`repo:tag@sha256:<64 hex>` or `repo@sha256:…`; a
bare tag is refused at load), with optional `capabilities` said as `images:` says them and checked
by the host's agent alike (D146). It says no platform — it is taken for the engine's first, so a
profile whose machines are searched for first on a platform whose image the engine names apart is
refused at load, and a later such platform is not searched for it (D309) — and no driver floor:
the search's `min_driver_version` keeps unusable machines out. Refused for a container profile (its
build is its image) and for an engine whose agent installs it on the machine (no image of its own).
A workload created naming the profile starts its machines from it too, through the same chooser
(`plan.profile` keeps the name; D369); one naming none keeps its engine's image.
`rented.profile_engine_options.<profile>` adds named options of the engine's own start for that
profile's machines — a workload's naming it included — from the same closed list `engine_options`
takes and held to the same rules (refused beside an `engine_start`); vLLM offers
`expert_parallel` (`--enable-expert-parallel`, every model family: it does nothing for a model with
no experts). A rented host's record keeps the image it was started from, so a restarted supervisor
follows the machine, not the file.

**An image is not chosen for builds whose architecture it is known not to load**
(D366; vLLM's images). Two facts are read off every request path, by the supervisor:
what a build needs — the architectures its hub repository's configuration names (the hub's
`/api/models/<repo>?expand[]=config`, `config.architectures`), asked without a credential at the
directory's pace and kept by repository, read again after a week — and what an image loads — for an image whose tag names a
vLLM release (`vllm/vllm-openai:vX.Y.Z`, with `-cuNNN`, `vllm/vllm-openai-rocm:vX.Y.Z`, with
`-rocm…`; a digest after it allowed), the keys of the tables in vLLM's model registry at that
release's tag (`vllm/model_executor/models/registry.py` on GitHub's raw host, `architectures.REGISTRY_URL`),
read as text by a strict pattern within 2 MiB, never run, kept by release (a release's file never
changes). Both are read for the shared lease's rented builds and every workload's machines' builds,
only what is missing, at most every 15 minutes for what could not be read. **A build is lacking on
an image** only where the image's release lists none of the architectures its configuration names
(the engine loads the first it supports), each a generative class (`…ForCausalLM`,
`…ForConditionalGeneration`): the engine makes sequence classifiers, reward and pooling models from
those, so any other class, unlisted, is unknown. Among the images a machine could start from, one
known lacking a build is not chosen — the offer refused before its bid where none is left —
and where every candidate is such an image, the machine is not rented and no market is asked: the
refusal (*the vllm image this machine would start from (…) does not list …, which … needs; name an
image for its profile (rented.profile_images.<profile>) or wait for a vllm release that lists it*)
is the acquire step's `architecture`, the market view's `next_host.architecture`, a `rent_refused`
event when it changes, and the last refusal. **Unknown never refuses**: a gated, absent or
unreachable repository, a registry not reached, a text that does not read as one, or a tag naming
no release — a profile's own image always — leaves the choice as it was. `gpm config validate`,
`plan` and the hub models' Add say it as a warning, and say once what could not be checked
(*architecture not checked: …*), reading what is missing first for at most 8 s. An owned vLLM host is
not checked; and an architecture the engine loads through its Transformers fallback, not in its
registry, is refused — such a model is rented through a profile's own image.

**A profile's own image may become unneeded**: where the first image the engine would start the
profile's machines from is known to list every architecture of its builds, each known, the pool says
so once (event `profile_image_unneeded`; the profile's `image_unneeded` in `GET /pool/status`'s
`engine.profiles`, shown on the Profiles tab). It never removes the image.

**Every image is taken to be built for the platforms its engine says** (D303): the tracked line,
the shipped default, `image:` and each entry of `images:` alike — and a container build's own
image for those the build says (`accelerators`; unset, its engine's `cuda`, D328) — so none is started on a machine whose offer says another maker's cards or none — the search asks
for the one platform searched for, and the image is refused for such a machine again where it is
chosen. **A machine of a platform whose image the engine names apart** (`image_tag_suffix`,
`image_repository`) —
searched for where the operator's lists leave the engine's first out (D309), or after it in a
pass where it found no offer that passes (D328) —
starts from the engine's own image for it: the release followed for that platform's machines (its
own line, above) or the shipped one, with the suffix added (`ollama/ollama:0.40.15-rocm`) or in the platform's own
repository (`vllm/vllm-openai-rocm:v0.33.0`, D332). No driver
is matched for it: a line's `min_driver` is NVIDIA's numbering, and an AMD machine is held to
`offer_policy.min_rocm_driver_version` by the search. An image the operator pins says no platform
of its own yet and is taken for the engine's first, so a file that pins one while a search is for
such a platform is refused when it loads (*… a pinned image says no platform and is taken for the
engine's first, cuda — remove it (or write `latest`) so the pool starts the engine's own rocm image,
or search for cuda machines*), and again where the image is chosen. A build that needs something
of its image (`image_needs`: vLLM's speech, its audio extra) has no image on such a platform — only
a pinned image can say it carries it — and is refused in those words when the file loads, whether
or not an image is pinned, where a kind of machine holding it is searched for on such a platform
first; where the platform is searched only after the first found nothing that passes (D328),
it is not searched for that machine, as with an image pinned (D332).

**vLLM on AMD's cards** (D332) starts from `vllm/vllm-openai-rocm`, on one card
(`single_card_platforms`): its launcher sizes each model's share of the card from the card's
memory as the kernel's files state it, where `nvidia-smi` does not answer. What vLLM's ROCm build
does differently is vLLM's to refuse: a quantization it lacks fails the start with vLLM's own last
error line, relayed by the agent (`models_failed`), and the host is given up `failed_preparing` —
the pool keeps no table of them. No ROCm environment variable or attention backend is set by the
pool; the provider hands the container `/dev/kfd` and `/dev/dri` as it does for Ollama's ROCm
image (providers.md: Verda offers no AMD machine).

---

## 3. Strategy interface (v1)

Strategies are **pure functions** — no I/O, no clock, no randomness of their own. Everything
they need arrives as arguments; everything they decide is returned, together with the reasons.
That is what makes them unit-testable, replayable against recorded markets, and explainable in
the console's Decisions screen.

```python
class RentStrategy(Protocol):      # when, and how many
    def decide(self, demand: Demand, capacity: Capacity, lease: Lease, cfg: ScaleConfig) -> RentDecision: ...

class OfferStrategy(Protocol):     # which offers are acceptable, and in what order
    def reject_reasons(self, offer: Offer, need: HostNeed, cfg: OfferPolicy) -> list[str]: ...
    def score(self, offer: Offer, need: HostNeed, lease: Lease) -> float: ...

class BidStrategy(Protocol):       # how much
    def price(self, offer: Offer, market: MarketView, cfg: BidConfig) -> Bid: ...

class EvictionStrategy(Protocol):  # re-bid in place, replace, or (post-v1) wait
    def decide(self, host: Host, market: MarketView, lease: Lease, cfg: HoldConfig) -> EvictionDecision: ...

class TeardownStrategy(Protocol):  # who goes, and park or destroy
    def decide(self, hosts: list[Host], demand: Demand, lease: Lease | None, cfg: TeardownConfig) -> list[TeardownAction]: ...
```

Rules every strategy obeys:

- **Returns its reasons.** Every decision object carries the numbers and comparisons that
  produced it; the supervisor stores them verbatim.
- **Cannot exceed the ceilings.** The supervisor clamps every bid to the configured ceiling and
  the on-demand crossover *after* the strategy returns, and re-checks every cap before acting.
  A faulty or hostile strategy cannot spend past the limits.
- **Cannot relax a hard filter.** `reject_reasons` from the built-in offer policy are applied
  before any custom scoring sees an offer.

---

## 4. Versioning and loading

- Each interface has an integer major version. Adding an optional operation or capability is
  backwards-compatible; changing a guarantee is a new major version.
- Plug-ins are ordinary Python packages discovered by entry point; the pool's configuration
  names the ones in use. Nothing is loaded that configuration does not name, or that an
  operator did not choose on the console's Add provider: another package's plug-in is listed
  there from its package metadata alone (D134).
- A plug-in runs **inside the supervisor process with its full authority**, including the
  provider credential. Installing one is a trust decision equivalent to installing the
  framework itself — see [../threat-model.md](../threat-model.md).
