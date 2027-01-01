# Specification — Workloads

> Status: **built and deployed** (D115, D116, D117; 2026-09-29); **the serving plan (§14,
> D198–D204) decided 2026-11-24, not built**; **several models per workload
> built** (D118, §12; 2026-09-30), against the fake provider. The first
> provider (Vast) does not yet offer volumes or copies to the pool (§6): both stay off there until
> checked live. **Keeping models between hosts on a model volume** (D139, §6) is built against the fake provider
> and RunPod's API, and checked live on RunPod end to end (2026-10-07: filled, copied, served, deleted).

A **workload** is a named unit inside one pool that owns one to four models (§12), a lease, its own rented
hosts, its own key, and its own sizing and machine choice. Several workloads run side by side in
the one router and the one supervisor, and are kept apart by construction: a workload's key
reaches only that workload's hosts (and, while they prepare, a bounded share of the shared
ones); a workload's lease pays only for that workload's hosts; nothing a workload does can
loosen a cap of the pool's.

The pool as configured before workloads existed is the **shared workload**: the configured
hosts, the hosts rented under leases opened with `gpm lease open`, reached with the app keys.
It is always there, and it needs no change to keep working exactly as it did.

## 1. What a workload holds

| | |
|---|---|
| `name` | Plain, unique in the pool; part of the host labels and the log |
| `profile` | The model profile its hosts are bought as (hosts-routing-capacity.md §3.1): one build per model, all for the one engine its machines run (D211), and with several models the profile holds them all. Named on the create — by the operator (`--profile`, the console's *Profile*) or by a program (`profile=`, §11) — or made from the catalog's first build of each model for `rented.engine`. Kept in its plan (`plan.profile`): its machines start from the profile's own image with its engine options where it has them (`rented.profile_images`, `rented.profile_engine_options`), and its plan and rental are refused where every image they could start from is known not to load a build's architecture, as the shared lease's machines of the profile are (D366, D369). Where the operator states offer-policy values for the profile (`rented.profile_offer_policy`: a price ceiling, countries, a disk), its plan is priced and its machines are searched for, bid on and kept by them (D393); a workload naming no profile, or another one, is held to its own or the pool-wide policy, so a limit that must hold for a model always belongs in `offer_policy`, whose countries hold for every profile too, and whose other limits for every one not given its own; a request never carries such values. A country limit covers rented machines only: work a workload sends to shared, local, fixed or hosted sources is not bound by it |
| `models` | One to four, each with its own `latency_s` and `parallel` (§12, D118), and optionally `max_run_s`. With one, the rows below are that model's |
| `latency_s` | May be left out for a model that only makes clips (§15), where it sizes nothing. The whole answer, at p95, measured where the router hands the response to the app — after buffering, for a host that buffers (app-contract.md §5.1). Time to first byte is not a target: buffered delivery already makes it the whole generation |
| `parallel` | How many answers at once it must serve: the lease's `workers`, the ceiling of its scaling |
| `max_run_s` | The longest one run of the model may take (D314): seconds above 0, at most 604,800 (7 days), or `unlimited`; unset, no limit. Given on the create, and fixed for the workload's life: `--max-run`, `max_run_s` in `POST /pool/workloads` and the SDK's `workload()`, the console's *Longest run (s)*. Counted from when the router sends a request to an engine until its answer has all come back; past it the router ends the request to the engine — which stops it, as when a caller goes — and answers `504 run_limit_exceeded`, or cuts a stream already begun (app-contract.md §5 rule 6). Not run again. It is also how long the router waits for the model's whole answer, longer or shorter than `pool.upstream_read_timeout_s`; unset, that wait is learned (app-contract.md §5 rule 7, D321). A machine's `models` entry for the model may set its own, which wins on that machine (hosts-routing-capacity.md §3). **The shared workload's** are in the pool's file, `pool.max_run_s`: a model of `pool.model_set` to seconds or `unlimited` — a model it does not serve is refused there, and a model that leaves the set (off its last machine, say) takes its entry with it in the same write. A request naming one of a model's builds by its tag is held to the model's limit. For a clip job, a limit set there — or a number of seconds set here, for a workload's own (§15) — takes the place of the defaults, `videos.max_run_s` and the task's own deadline, longer or shorter, or none where the pool's file says `unlimited` (hosts-routing-capacity.md §5.1); unset, the defaults hold — for a workload's model, `unlimited` is the same as unset |
| `lease` | Its spending authority: `workers = parallel`, `max_hours`, `max_spend`, `allow_rent`, opened by the create command and bound to the workload. Every rule of supervisor.md §2 applies; a lease that can rent must carry a dollar cap |
| `key` | Its own bearer key, `gpmw_…`, minted at creation, stored hashed, valid while the lease is open |
| `ending` | Once it is over, why: `{code, at, message}` — `workload_ended`, `workload_time_up` or `workload_cap_reached` (§15) |
| `hosts` | The rented hosts bought for it. A workload owns no configured host; local and fixed hosts belong to the shared workload |
| `state` | `preparing` (some model without a ready host of its own; that model borrows) → `serving` → `ending` (lease closed or expired; draining) → `ended` |

## 2. Creating one

```
gpm workload plan   research-run --model gemma4:31b --latency 20 --parallel 16 --hours 6   # spends nothing
gpm workload create research-run --model gemma4:31b --latency 20 --parallel 16 --hours 6 \
                    [--max-run <seconds | unlimited>] \
                    [--max-spend 25.00 | --confirm-max-spend <the proposed one>] \
                    [--profile chat-fp8] [--kind roi|on_demand|interruptible] \
                    [--serve <file | ->]                                   # a serving plan, §14
```

Also `POST /pool/workloads` with the same fields, admin key only. The command does, and prints,
these steps — and does nothing until the budget is confirmed:

1. **The profile.** `--profile` names one, which must hold every model; otherwise a profile holding
   `--model` with the catalog's first build for `rented.engine`. Refused where no build exists
   (D98's rule); where a defined profile holds the model, the refusal names it ("name a profile
   that holds it: images"), and where profiles hold it but none holds every model of the
   workload, says so. The model is one
   of the pool's set, or a **workloads-only** catalog entry (`workloads_only: true`): outside the
   set, so the shared hosts never fetch it and an app key is told it is not in the pool (404),
   never that it exists. `POST /pool/config/models` adds one with `workloads_only: true`.
2. **Workers per host at the latency.** The most answers one host of a card class may serve at
   once and still meet `latency_s` at p95: read from the request log for that (hardware, model)
   where the pool has served it at that concurrency, else the card's capacity profile number with
   the target marked **unmeasured** in the plan. A concurrency that met the target is a floor,
   not a ceiling: only a level measured above it that missed the target caps the number, and
   otherwise the card's number is used, unmeasured beyond it (D156). It is what the host runs, and automatic
   adjustment (D67) does not climb past it.
3. **Hosts at the start** `= ceil(parallel ÷ workers per host)`.
4. **The budget.** `--max-spend` typed, or derived: hosts × hours × the hourly price of the first
   host the plan would rent × 1.25 — with several groups, the sum over them of each group's
   hosts × its first host's price, × hours × 1.25 (§12) — and, twice for each host, what its
   provider charges for downloading its models: its own, and one to spare for a host in its place
   should it be lost (`spare_download` in the plan, D394). Shown, and accepted only by sending it back
   (`--confirm-max-spend`, or typed again in the console), as every loosening is.
5. **The lease** is opened, bound to the workload. Its hosts are searched for with the profile's
   card and disk minimums (D111) and the reliability floor `workloads.min_reliability`; download
   speed enters through the rental-kind rule (§5), which prices a slow machine's replacement.
6. **The key** is minted and shown **once**, with what the app owner needs:

   ```
   base_url:  https://pool.example.net:8090/v1
   api_key:   gpmw_…              (shown once; `gpm workload rotate-key <name>` mints another)
   ```

   Where the listener's certificate is not a public one, the client must also be given its CA.

7. **The plan**: hosts at the start, their kind and price, the budget, and when the workload
   can serve — the time to ready of a host of that class, from the history where there is one.

A workload whose start would cross a pool cap — `max_rented_hosts`, `max_hourly_burn`,
`workloads.max_open` — is refused at creation with the numbers, not started and starved.

**Whole, or not at all** (D397): the workload, its lease, its key and the event that says so are one
write, with the answer to the program that asked (§11). Whatever fails on the way, no lease is left
that could rent for it, and its name is free.

## 3. The key and the entry point

- **One listener, the key picks the workload.** Every app dials the same URL. A `gpmw_` key is
  looked up by its hash in the `workload_keys` table (owned by the supervisor, read by the router
  as it reads the host table); the request is then that workload's. An app key is the shared
  workload's, as before — the configured one, or a named one (`app_keys`, D193), whose app's name
  the request log keeps so several apps on the shared workload are counted apart; a named key
  reaches exactly what the app key does. An unknown key, or a rotated-out one past its grace, is `401`.
- A path prefix `/w/<name>/v1/…` may be used and means the same; it is refused (`403`) when the
  key is another workload's, so a misconfigured client fails loudly rather than serves quietly.
- **The key reaches nothing else.** Not the control API, not the console, not the shared hosts
  beyond §4's borrowing. The admin key manages workloads; an app key cannot reach a workload's
  hosts. Off loopback the listener requires TLS, as always (app-contract.md §3). A client
  certificate per workload (mTLS) is a later option, not a requirement: most chat front-ends
  cannot carry one, every one can carry `base_url` + `api_key`.
- `gpm workload rotate-key <name>` mints a second key; the old one is valid for
  `workloads.rotation_grace_minutes` (default 30), so a running app is switched without a gap.
- From the lease's end — its time run out, whether or not the supervisor has noticed yet — or
  once the workload is `ending`, requests are refused `503 workload_ended`, with no
  `Retry-After`, and the app is told so in words. The key still identifies the workload so that
  it can say so — and so that the clips the workload finished can be read, fetched and removed with
  it until they expire (§15): that alone, and nothing new started.
- `GET /pool/status` with a workload key reports **that workload's** view — its hosts, its models,
  the delivery policy (the SDK sizes its budget from it, unchanged), its state and whether it is
  borrowing — never the whole pool. Its `models` and `best` (app contract §3, D345, D350)
  are its own models' and **its own best model per operation and language**: `workloads.best.<name>`
  in the pool's file, each operation it names replacing the pool's whole entry, the pool's
  (`pool.best`) kept for the others where the workload serves that model
  (hosts-routing-capacity.md §3.2). A workload whose entry names a model it would not serve is
  refused when it is created — any model of an ordered list (D362) — naming the model, the
  operation and the workload. The key decides
  which models an app may use; the operator's best says which it should, and a request still names
  its model.

The client SDK needs no change: a workload is `PoolClient(base_url, api_key)`.

## 4. Routing and borrowing

Routing (hosts-routing-capacity.md §5) gains one step before the tiers: **the request's
workload decides which hosts are eligible at all.**

- A workload's request goes to that workload's `ready` hosts that hold the model. They are all
  rented, so they sit in one tier; the least-loaded takes it; all busy → the queue, first come
  first served, as before.
- **Borrowing, only while preparing.** While the workload has no ready host of its own holding the
  requested model (per model, §12), requests for that model may go to the shared workload's ready
  hosts that serve the model — after the shared
  workload's own requests, never before them, and never more than `borrow_share` (default 0.25)
  of the shared workload's ready workers at once — **for every borrowing workload together**, so
  three workloads starting at once cannot take three quarters — rounded down, at least one where
  the share rounds to nothing. A borrower does not take a shared worker that a queued shared
  request could use; a shared request that stops waiting (served, timed out, gone) wakes the
  borrowers it held back. The shared workload does not scale up for lent work: a host's borrowed
  workers are published apart from its own, and a workload's request never asks the shared lease
  for a machine for a model only a rented machine serves — only the shared workload's own requests
  and clip jobs do (D315, [supervisor.md](supervisor.md) §5.2). The moment one host of the workload holding the model is
  ready, borrowing for that model stops and its requests queue on the workload's own hosts: a
  workload that could always borrow would have no reason to be sized.
- **A serving plan's `until_ready`** (§14, D198) generalises borrowing: a workload
  that declares one may use it also while an evicted host is replaced and, where the plan says
  so, while a scale-up rents.
- The shared workload never borrows. Two workloads never see each other's hosts.
- **A video job never borrows**, nor goes to a hosted API: it waits for the workload's own machine
  (§15).
- Every request is logged with its workload; the borrowed ones are marked, so the shared
  workload's operator sees what was lent and the workload's owner sees what was borrowed.

## 5. Sizing, scale-up and the machine choice

**Start, and a floor.** A workload's `hosts at the start` is a floor for its whole lease: while
it has fewer (at creation, after an eviction, after one is given up) the gap is rented at once,
each host through the whole offer pipeline and re-checked against every cap on its own
(supervisor.md §6.1). No traffic is needed for this — a workload with no host has none to show.
Idle hosts are never reaped below the floor. This amends D66's "the first round is one host"
for workloads; the shared workload is unchanged.

**Scale-up** is dynamic allocation (supervisor.md §5.1) inside the workload's lease: measured
load — its own hosts' busy workers and its own requests that waited — above the floor, then the
ramp, up to `parallel` workers and the lease's dollars and hours — beyond `parallel` only through
a rented burst (§13). A workload host's workers are
fixed at what meets the latency on its class of machine: automatic adjustment (D67) does not
climb past it. The number is worked out per offer when a host is rented; the one the plan shows
is for the first host's class.

**The machine choice** is the offer pipeline per workload, with one added, deterministic stage
between the rule ranking and the advisor (D69's order, D70's place): **the rental-kind rule**.
For each machine the rules accepted it computes, for the hours left in the lease `H`:

```
cost_on_demand = on_demand_all_in × H
cost_bid       = bid_all_in × H  +  P_evict(H) × (time_to_ready × bid_all_in + lost_work)
```

- `P_evict(H)` is the machine's eviction rate per rented hour from the machine history (D69),
  or `workloads.eviction_prior_per_hour` where the machine has none;
- `time_to_ready` is measured for the machine or the class where the history has it, else the
  model's size over the offer's download speed (as measured, D208) plus the engine's load time;
- `lost_work` is the answers in flight on one host, priced at their mean generation time — a
  host with siblings loses a share of the workload's throughput, a lone host loses all of it.

An offer is known by its id *and* its kind: a provider may list one machine's bid and its fixed
price under one id (D127). It chooses the cheaper kind and **returns its reasons** — both numbers and every input — and
the supervisor clamps and re-checks as it does for every strategy. `--kind on_demand` or
`interruptible` at creation fixes the kind instead; `roi` is the default. The owner's rule of
thumb — on-demand for the first host, bids for the scale-up — is what the numbers usually
give, not a rule of its own: the first host carries the whole run and nothing shares its work.

The advisor (S3), when it exists, chooses among the same candidates after this stage, with the
same reasons in hand, and may decline them all inside its bounds. Nothing here changes it.

## 6. The models on a new host (D116)

Preparing a host means getting its models onto its disk. Three ways, tried in this order, each a
provider capability the fake provider implements and each recording what it did and how long
it took, so the history shows what each saved:

1. **A model volume** (D139). Where the operator has turned on **Keep models between hosts** for
   a provider account (providers.md §1) — offered only by a provider whose storage reaches a data
   center — the pool creates a volume with a workload's first host there, in that host's data
   center, labelled with the pool and workload (`gpm/<pool>/<workload>/models`; with several
   groups, one per group, `…/models-<n>`, holding that group's builds — §12). It is the workload's
   own: its storage is spend, estimated into the lease's ledger at the provider's rate while it
   exists and counted when a budget is checked, and it is deleted when the workload ends (the sweep
   deletes any volume under the pool's label whose workload is gone).
   - **The engine never runs from it.** Every host keeps its models on its own disk. The first host
     is ready as soon as its own fetch ends, and fills the volume behind that, while it serves; the
     volume is ready once its agent says the fill is done. It fills by copying its verified files up into a fresh directory
     that is renamed into place, named by its *build* — a digest of the hub's file list with each
     file's hash, so a repository changed upstream is a new build that replaces the old; only one host
     fills at a time, and another is named only once the provider shows the first gone. Every later
     host copies from the volume **by the hub's file list, each file checked against the hash the hub
     publishes**, and fetches from the hub whatever is missing or does not match (host-agent.md
     §2.1). The volume is a cache never trusted: a host that wrote junk into it harms no other host.
     A build is never changed in place: a new one is filled into a directory of its own, and the
     filler clears the older one first — a host still copying it takes those files from the hub.
     Hosts that start together never wait for it: while one fills it, the others are created without
     it and fetch from the hub at once — only a host created once it is ready copies from it.
   - **The ranking** prefers an offer that lands in the volume's data center by no more than the
     download it saves, priced at the offer's hourly rate — from the pool's own times for the two
     ways, an estimate until it has them. A data center with nothing that fits is passed over, and
     those hosts fetch from the hub; nothing waits for it. A volume that no longer holds the hub's
     current build — its hosts report every file missing — is marked stale: not preferred, and the
     next host there fills the new build. A file that did not match marks it stale the same way.
   - **With a volume, a host is released, not parked**: the models outlive it anyway.
   - **The workload's plan says it before anything is spent**, in the workload's own hours and
     budget, not per month: *“keeps a 40 GB model volume at runpod, in the first host's data center —
     $0.0039/h, $0.02 over 6 h, in the budget; deleted when the workload ends”*.
   - **Each host records where its models came from and how long it took** — from the volume, from
     the hub, or both with how many files did not match — on the host, in the feed and summed on the
     workload, so the operator can see whether the volume pays.
   - A provider whose volumes are bound to one machine (Vast) is not offered this: the machine is
     rarely free again, and the volume bills the whole time. D116's warm machine and
     `keep_models_on_machine` are retired (D139); the plug-in interface keeps the machine-bound kind.
2. **A copy from a sibling.** With a ready host of the workload, the provider copies the models
   directory from it to the new instance before the agent is asked to fetch. The agent's fetch
   then finds every file and the complete marker already there and holds the model at once.
   **The agent's protocol is unchanged**: the pool still names hub repositories, never a URL or a
   path; the copy is the provider's own operation between two of its instances, asked of the
   provider's API, with the pool's per-host key and never an account credential on any host.
3. **The hub**, as today.

A way that fails falls through to the next, with the failure in the event log. A copy that does
not finish within `workloads.copy_timeout_s` (at most half the preparing window) gives its host up
instead: a copy the provider may still be running is never raced by a fetch into the same place. Which way to
try is per workload (`workloads.model_sources`, default `[volume, sibling, hub]`; `warm` is read as
`volume`).

## 7. Lifecycle

| Command | |
|---|---|
| `gpm workload list` / `show <name>` | State, hosts, borrowing, spend against the cap, p95 against the target, hours left |
| `gpm workload extend <name> [--hours N] [--max-spend M] --confirm <the raised value>` | A raise of the lease, typed twice as D49 requires; the hold on every host follows |
| `gpm workload end <name>` | Closes the lease: hosts drain (`teardown.drain_timeout_s`) and are destroyed — at once, undrained, where every model on them only makes clips (§15); volumes deleted; the key starts nothing from now |
| `gpm workload rotate-key <name>` | §3 |

The lease expiring is the same as `end`. A supervisor restart adopts a workload's hosts from the
host table as it adopts any rented host (D50); what each belongs to is in its record. **Any
host whose lease is not open** — however it closed: its caps, its time, an operator, a workload
ended, or closed while no supervisor ran — **is released on the next pass**: drained where it is
serving (but for a workload's machine that only makes clips, §15), destroyed where it has nothing in flight. Its spend is recorded under its own lease until
it is gone. An ended workload's keys still identify it, so its app is told `workload_ended`
rather than "unknown key", and can fetch the clips it finished (§15).

**Machines failing alike stop its renting (D313, supervisor §8).** Where two
machines in a row rented for one of its groups were released, never having served, for the same
failure in their agent's or engine's words — or for downloading too slowly or not being ready in
time, which count as one (D394) — nothing more is rented for that group until the
workload is extended, made again, or the pool's configuration applied: its view's
`renting_stopped` gives each such group (`group`, `failures`, `words`, `since`, `resumes_when`,
`said`), and its Now line says it.

## 8. Caps, across workloads

The pool's `max_rented_hosts` and `max_hourly_burn` bound the whole pool, every workload
counted, volumes' storage included; each workload's lease bounds itself; `workloads.max_open`
bounds how many run at once. The hosts a starting workload has yet to rent are **reserved**: the
shared workload may not take them, nor a workload created later; a workload never waits on one
created after it. Two creations at once are taken one after the other. A workload's lease is
changed only through the workload (`extend`, `end`): the generic lease API refuses it.
A machine rented by one workload is on every other's avoid list (D59). When the pool's caps
leave room for less than a workload's next host, that workload waits and says so; the shared
workload is not starved for a workload, nor a workload for the shared one: the room left is
taken in the order the leases were opened.

## 9. Configuration sketch

```yaml
workloads:
  max_open: 3
  borrow_share: 0.25              # of the shared workload's ready workers, while preparing
  rotation_grace_minutes: 30
  min_reliability: 0.95
  eviction_prior_per_hour: 0.10   # until a machine has a history of its own
  model_sources: [volume, sibling, hub]   # the volume where the provider account keeps models (D139)
  best:                           # by workload name: its best model per operation (D350)
    research-run: { chat: gemma4:31b }
```

## 10. What is refused

- A workload without a dollar cap; one naming no profile whose model has no build for
  `rented.engine` (the refusal names the profiles that hold it); one naming a profile that is not
  defined or does not hold every model it names.
- A workload key on the control API, the console, or another workload's path prefix.
- A latency target the pool cannot measure is **accepted** and marked unmeasured — a target
  is a wish until there is a log — but a `--parallel` above `limits.max_rented_hosts ×` the
  card's workers is refused with the arithmetic.
- Borrowing from anything but the shared workload; the shared workload borrowing at all.
- A workload's start that would cross a pool cap.

## 11. Workloads a program creates (D117)

A program holding a **provisioning key** creates its own workloads through the SDK, within a grant
an operator set (`gpm provisioner create`, or the console's Programs section):

```python
from gpm_client import WorkloadProvisioner

with WorkloadProvisioner(url, os.environ["GPM_PROVISIONING_KEY"]) as pool:
    with pool.workload("gemma4:31b", latency_s=20, parallel=16, hours=6, max_spend=25) as w:
        reply = w.client.chat("gemma4:31b", [...])
```

- **Four calls under `/pool/provisioning/`** on the router's listener: `POST requests` (a plan or a
  create), `GET requests/{id}`, `GET workloads/{name}`, `POST workloads/{name}/end`. The router only
  records a request; the supervisor answers it within `provisioning.request_poll_s` (a watcher, not
  a pass), one request per hold of the lock and a few per look, so a pass never waits behind a
  queue of them. The two processes never call each other.
- **One request at a time per key**, and at most 20 a minute (`429`): each may cost a market
  search the whole pool waits on. A create is refused before its search when the pool has no room
  for another workload at all.
- **A profile** (`profile=` on `workload()` and `plan_workload()`, `profile` in the request) is
  named as the operator names one (§2 step 1): it picks the build of each model, and so the engine
  its machines run (D211). The grant does not list profiles: a profile chooses only which build of
  a model the grant already allows is fetched, and the money is bounded as for any workload — the
  plan sizes and prices the profile's builds (card, disk, cards per copy), the budget is typed and
  within the grant, the lease caps it, and the pool's caps hold. A grant limits dollars, not an hourly
  price: a price ceiling the operator states for a profile (D393) is what any key granted a model it
  holds can rent at, naming it. The operator defines the profiles
  and their builds, a container build's image by digest included; a program only names one — any
  defined profile, ticked in `rent_profiles` or not, as the operator may (a profile kept for
  workloads alone is one the shared hosts never rent as). Anything but a name of up to 64
  characters is refused before it is looked up, and an unknown name is told only the profiles
  holding the models the request names.
- **The workload's key is made in the program**; only its SHA-256 is sent, and it is the create's
  identity: sent twice — its answer lost — it is one workload, and the SDK sends it again until it
  hears. A hash another key already sent is refused (`409 key_hash_taken`).
- **A create answered `refused` made nothing and rents nothing**, whatever its `detail`, "could not be
  answered" included: its answer is written with the workload or not at all (§2, D397). It stays
  refused: to ask again, make a new key. One still `pending` when the supervisor stops is answered by
  the next, and made once.
- **What it has spent** (D397): `GET /pool/provisioning/workloads/{name}`, or `w.spending()`, says
  `max_spend`, its cap as it stands now; `spent_usd`, the figure that cap is enforced on — for each
  machine and volume the higher of the pool's estimate and its provider's report
  ([supervisor.md](supervisor.md) §4); and `spent_final`. While `spent_final` is false the figure can
  still change, and the most it may come to is the cap, or a little over where a provider's bill does.
  It is true once the workload is `ended` and nothing of its lease is open: no machine, no volume, no
  released machine whose charge the provider is still asked for, which takes up to 48 hours while the
  supervisor runs (D323). It is what the pool counted, not the provider's invoice.
  It is the figure the key's day counts for an ended workload (D125). Hosted APIs are not in it: they
  are in `budgets` (§13).
- **Bounded twice**: by the key's grant — workloads at once (ending ones count), dollars per
  workload, dollars committed in any 24 hours (the budgets of the workloads it made in that time or
  still has open, not what has been recorded; one that has ended counts what it spent — D125), hours, models, kinds of machine, whether it may borrow, its idle cutoff's maximum,
  an expiry, and hosted-API dollars a day and a month (§13) — and by `provisioning.max_spend_per_day`
  (and `max_hosted_per_day`) across every key. A budget is always typed.
- **A host the budget cannot carry is never rented** (D124), and a workload whose budget carries none of
  the offers a round found stops searching until a host leaves or its lease is raised (D126) —
  or, while it has none, for 10 minutes at a time: what a host costs to the end falls as the hours
  do. The rule: what the workload's hosts burn, with the new
  one at its price, over the hours its lease has left, and what its provider charges for downloading
  its models, must fit the dollars it has left.
- **Nor one that could not be ready in time** (D394): within `rented.teardown.max_preparing_minutes`,
  and within the hours the workload has left. A plan none of whose offers could is refused, naming
  the quickest, the setting and the speed it would need; where only the market changed since, the
  workload waits, rents nothing and says so (§15).
- **Hours** stay within what the provider's dead-man timer covers (`max_hours_without_deadman`
  where it has none): a grant, a plan and an extension past it are refused, as for any lease.
- **Idle-end**: a program's workload that is serving and has had no request for its cutoff — 15
  minutes unless the create says otherwise, never above the grant's maximum — is ended. A video job
  queued or running is use, however long it waits (§15). The clock
  starts at the later of its last request and the moment it began serving: a program waiting on a
  slow preparation is not idle. One that dies while its workload prepares is bounded by its lease.
- **Client certificates**: with `certs: required` on the grant, the SDK sends a signing request
  (`certs=True`, the `gpm-client[certs]` extra), the supervisor signs its public key only with the
  pool's client CA (`gpm ca create`; the key in `provisioning.client_ca_keyfile`, read by the
  supervisor alone), and the router — asking every client for a certificate against
  `listen.client_ca_certfile`, which must name the same CA, checked at start — refuses the
  workload's requests unless the connection presented the certificate whose fingerprint the
  workload holds. A CA key file others can read stops the start. The certificate is signed for the
  workload's hours — with a model that only makes clips, for as long after them as a clip is kept
  (`videos.keep_s`) — so hours are not added to such a workload. The private key stays on the
  program's machine: the SDK writes it to a file only its user can read (Python's TLS loads a
  certificate from a file), in a temporary directory removed when the workload ends; a killed
  program leaves it behind.
- A program's workload key is never rotated by the pool, which never had it; the program creates a
  new workload. Revoking a key stops new workloads at once; revoking it with `--end-workloads`
  (the console's "Revoke and end") also ends the ones it made.

## 12. Several models in one workload (D118)

A workload names one to four models (`workloads.max_models`), each with its own `latency_s` and
`parallel`; hours, budget, kind of machine, borrowing, the idle cutoff, the lease and the key are
the workload's.

```
gpm workload create research --hours 6 --max-spend 25 \
    --model gemma4:31b --latency 20 --parallel 16 \
    --model embed-small --latency 2 --parallel 4 [--placement auto|together|apart]
```

`POST /pool/workloads` takes `models: [{model, latency_s, parallel, max_run_s}, …]` and `placement` in
place of `model`, `latency_s`, `parallel`, `max_run_s`; the SDK takes `models={name: {latency_s,
parallel, max_run_s}}`. `max_run_s` is optional for each model; on the command line `--max-run` is
given once for each `--model`, in the same order, or not at all — `unlimited` for a model with none.

- **Each model's run limit** (§1, D314) is its own: a model of the workload with none runs on while
  another is stopped at its own. The plan says it with each model ("a run ended past 120s"), and
  `workload show` carries it in each model's `targets`.

- **Groups.** A workload's hosts are divided into groups: a set of models every one of its hosts
  holds. *Together* is one group of every model; *apart* is one group per model. A host's group is
  the set of models it was bought for. A group is what scales — its own floor (its hosts at the
  start), its load and waiting requests (for its models only), its ceiling (its models' answers at
  once), its reservation, its parked hosts, its model volume and its sibling copies. The lease's
  `workers` is every model's answers at once together.
- **Placement.** `auto` prices both from one market search, re-priced and ranked per group, by the
  rental-kind rule (§5): the cheaper expected cost over the hours is kept; within 1% they are equal
  and together is kept. The plan shows both, and why. `together` or `apart` forces one; together
  is refused where no card on offer holds every model within its target.
- **The split.** A together host runs a fixed share of each model. With `w_m` how many answers of
  model *m* alone one host of that card serves within *m*'s target (§5), the plan takes the fewest
  hosts `H` for which caps `k_m = ceil(parallel_m / H)` keep `Σ k_m / w_m ≤ 1`; every host runs
  `Σ k_m` workers, and an offer whose card cannot hold the split is not rented for it. The router
  takes at most `k_m` answers of *m* on one host at once: a request past its model's share waits for
  one to finish, as a request waits for any busy worker; it is never refused for it. Load that moves
  from one model to another is not absorbed by the other's share.
- **Short of its hosts** (D128). While a group has fewer ready hosts than it planned, its shares are
  each model's target spread over the hosts it has — or, where that is more than a card holds, the
  card filled in the proportion the models asked for — never past what the hosts' engines were
  launched for; a host is launched with room for its card's whole split, so this restarts nothing.
  The planned shares return when its hosts do (`workload_resplit` in the decision log).
- **Measuring.** A model's latency curve is built from answers served with nothing else on the
  host — the request log records, beside the concurrency, how many of those answers were of the
  same model. Automatic worker adjustment leaves a split host alone.
- **Routing.** The key reaches the workload's hosts; the model picks among them. A model outside
  the workload is `404`, naming its models. A model whose group has no ready host yet borrows a
  shared host that serves it, where the workload may borrow, or is refused `503 workload_preparing`
  — even while another group serves.
- **State.** `serving` once every group has a ready host; until then the models without one borrow.
  The idle cutoff (§11) counts from then: a workload whose groups do not all come up is bounded by
  its lease.

## 13. The app's spending policy: steady, and bursts to hosted APIs or rented machines (D165)

A workload may say how it is to be served as its demand rises and falls — the app knows its
pattern; the pool carries it out. Every part is optional, and any mix is allowed.

```python
pool.workload(
    "llama-3.3-70b", latency_s=4, parallel=48, hours=24, max_spend=400,   # steady: 48 at once
    bursts={
        "hosted": {"after_s": 5, "budget": {"per_day": 20, "per_month": 300}},
        "rented": {"after_min": 10, "max_hosts": 4, "budget": {"per_day": 60}},
    },
)
```

- **Steady** is the workload's `parallel` at its `latency_s`, as it always was (§2, §5): the pool
  works out the hosts that meet it — two of 24 each, where the card serves 24 within 4 s — and
  keeps them for the lease. There is no separate `steady` field here; one sent is refused in words.
  (A serving plan's `steady` says where the base runs, never how much: §14.1.)
- **`bursts.hosted`**: a request that finds no free worker waits `after_s` (default 5) for one, then
  goes to a hosted API (hosts-routing-capacity §5, tier 30) if its budget has room — in dollars per
  request, per day and/or per month, any of them. A model no machine serves goes at once.
- **`bursts.rented`** — `after_min` (default 10), `max_hosts` (required), `budget` (`per_day`
  and/or `per_month`; `per_request` is refused, a machine being paid by the hour):
  - **When.** Only once every base host is serving and its load — busy workers and requests that
    waited, a request spilled to a hosted API among them — has stayed above them for `after_min`
    minutes, measured from the moment the whole base served and still fell short. Before then,
    more load is the base's to meet. Then the ramp (§5, D66) adds hosts, at most `max_hosts`
    beyond the base for each group of its hosts (one, unless its models are placed apart, §12).
  - **Burst hosts are not the base.** They never count towards the hosts it keeps: a base host
    lost is rented again at once, beside them. When the load falls they are the surplus, given up
    first, after the scale-down window and idle cutoff; while one is held, what the load wants —
    never less than the base — is what decides surplus.
  - **Paid from the lease**, the only spending authority: its `budget` is a limit inside it. A
    derived budget (§2 step 4) carries the burst — the less of `max_hosts` hosts at the first
    host's price for every hour, and the budget over every UTC day and month the hours touch, shown
    as `rented_burst.in_the_budget` in the plan; a typed one must hold it. D124's rule counts a
    burst host only to what its budget lets it cost, and the base to the lease's end.
  - **Within its budget.** A burst host is rented only where the budget has an hour left of every
    burst host with it — else said once (`workload_burst_bound`) and not searched for again until
    the day, its burst hosts, its policy or its lease change. What burst hosts cost (the ledger's
    running totals, released hosts too) reaching the day's or the month's limit less the safety
    margins a lease's cap is enforced with — each provider's on what was spent there (D318) —
    drains them all (`workload_burst_ended`); the base is
    untouched. A policy that no longer has a rented burst drains them at once. The workload's
    view shows `rented_burst`: spent today and this month, and burst hosts held.
- **A budget spent** stops that kind of burst for the rest of its period — UTC days and months —
  and the request is answered 503 `hosted_budget_spent` where no machine frees in time; the other
  kind, or the queue, takes over. No request is sent beyond a budget (D166). What is left is in
  `GET /pool/status` under `budgets`. The refusal is said **`final`** (D378) where no
  machine of the pool could ever serve the model — none of the workload's own machine hosts in any
  state but out of service, none of the shared workload's it may use (all of them, for a shared
  request; those it may borrow or reserves, for a workload's — with a serving plan, of every kind
  its plan reserves or its stop-gap borrows, ready or not), none of the operator's configured
  machines that could hold it (shared requests), and none the pool could rent for it (the shared
  workload's rented models, whether or not a lease is open now; a workload's own models served on
  machines), counting no rented machine for a request kept off them. Final, its `Retry-After` is the
  seconds until the request could first fit — the latest start of a UTC day or month among the
  limits it is over — or 30 where it never can (app contract §2). Where a machine could serve it, which limit refused it changes nothing.
- **A hosted budget nearly spent, and spent, is an event** (D375). Each supervisor
  pass reads what each hosted budget's workload — the shared one's `pool.bursts.hosted`, and each
  preparing or serving workload's own — has spent this UTC day and month (the request log's
  costs), and records in the event log, for each of its `per_day` and `per_month`, one
  `hosted_budget_alert` when that first reaches the budget's `alert_at` share of the limit
  (above 0 and at most 1; 0.8 where it names none), and one `hosted_budget_reached` when it
  reaches the limit. Each is said once a period for each limit — the event log is what says it
  was, so a restarted supervisor says nothing twice — and a share passed together with the limit
  is said once, as the limit. Its `numbers`: `workload` (null for the shared one), `limit`,
  `period` (`2026-12-17`, `2026-12`), `limit_usd`, `spent_usd`, `share`, `alert_at`. The router
  holds each request's worst case, so a limit stops requests before what was spent reaches it
  exactly: a limit is also **reached by refusal** once the router has refused a request of that
  workload by that exact limit in its period. The router records the refusing limit on the
  request log's refused row (`budget_limit`: `per_request`, `per_day`, `per_month`, or
  `<source>/<limit>` for a serving plan's named source; the reason stays `hosted_budget_spent`),
  read through a partial index; a `per_request` refusal never counts (it is one request's size),
  and a row with no limit counts for nothing. A `hosted_budget_reached` also says `refused`
  (those refusals in the period) and `by_refusal` (whether they, not spending, made it). Both
  event kinds are kept by statistics pruning as long as costed request rows are (about a month),
  so a month's event is never said twice. They are read from
  `GET /pool/events?kind=…` and the console's event list; **the pool calls nothing** — no webhook,
  no message to an app (the pool never calls into an app). A rented burst's budget takes no
  `alert_at`: its spending is its lease's.
- **The shared workload** — requests made with the app key alone — takes its hosted burst from
  the configuration's `pool.bursts.hosted` (`after_s`, `budget`, and `reserve_max_tokens`: the
  output a request naming no `max_tokens` is reserved for, default 4096). Without it, the shared
  workload never reaches a hosted API.
- **A budget bounds time**: `per_day` or `per_month`, or both; `per_request` is an extra limit on
  one answer, never a budget alone. A hosted burst is refused where no hosted API in the pool
  serves any of the workload's models.
- **A hosted API is the pool's, reached on the workload's own budget — never borrowing** (§4): its
  workers are not the shared workload's to lend and do not count in `borrow_share`. A workload
  still starting that may borrow takes a shared machine first; one that may not, or finds none,
  goes to its hosted burst at once, there being no machine of its own to wait for.
- **Who sets it:** the app, through the SDK with its provisioning key (§11, D117) —
  `pool.workload(..., bursts={"hosted": {...}})`, and `w.set_bursts({...})` while it runs
  (`POST /pool/provisioning/workloads/{name}/policy`, a request the supervisor answers like a
  create) — or its operator: `bursts` in `POST /pool/workloads`, `POST /pool/workloads/{name}/policy`,
  or `gpm workload create|policy <name> --hosted-per-day … [--hosted-per-month …]
  [--hosted-per-request …] [--hosted-after …]` (`--no-hosted` takes it away). A change takes
  effect at the router's next look at the workload table; what was spent today and this month
  still counts against the new budget. `GET /pool/status` with the workload's key, and the
  program's `GET /pool/provisioning/workloads/{name}` (`w.hosted_budget()`), say what is left.
- **A program's budget is bounded twice**, as its renting is: by its key's grant —
  `hosted_per_day` (0, the default: none of its workloads reaches a hosted API) and
  `hosted_per_month` — and by `provisioning.max_hosted_per_day` across every program (0 by
  default). What is counted is **committed**, as for renting (D125): a running workload its
  budget's most in a day (its day's limit, or its month's where lower) and in a month (its month's,
  else 31 of its days); one ending or ended — its key refused from then — what it really spent in
  the last day and 30 days, so ending a workload and making another buys no fresh budget. An
  operator's own workload is bounded by the budget the operator typed.
- **Changed while it runs**: the policy sent replaces the one it had (the command line keeps a
  burst its flags do not name: `gpm workload policy <name> --rent-max-hosts 2 --rent-per-day 30
  [--rent-per-month …] [--rent-after …]`, `--no-rented`). A raised hosted budget is not typed
  twice: it is a cap in itself, not a lease's spending authority (D165). A rented burst draws on what the lease
  has left; more money is the lease's to give (`gpm workload extend`, typed twice, D49).
- **Served by hosted APIs alone: `parallel` 0.** A model asked for with `parallel: 0` (and no
  `latency_s`, which would say nothing) gets no machine: none is planned, rented or borrowed for
  it — not even while its workload prepares and may borrow — and its requests go to the pool's
  hosted APIs on the workload's hosted budget from the first. It needs a hosted burst, and a
  hosted API serving it; the burst cannot then be taken away while it runs. Its waiting is no
  machine's to meet: it never counts towards a group's load.
- **A workload whose every model is so rents nothing**: no market search, no hosts, no
  `max_spend` (refused, and a program sends none) — its hosted burst's budget, within the grant's
  `hosted_per_day`, is what it spends. Its lease cannot rent and carries only its hours; it serves
  from creation; its hours end it though no fleet looks at a lease that rents nothing (a pool
  without rented capacity may make one). A rented burst is refused for it.
- **Mixed**: machine-run models are planned, grouped and rented as §12 says; the plan names the
  others in `hosted_alone`.

**A hosted-only model** (D165) — one whose catalog lists hosted builds only, as for Claude or GPT,
which no machine can run — goes to hosted APIs from the first request. The pool never rents,
prepares or plans a machine for it; a workload asks for it with `parallel: 0` and a hosted burst,
and `parallel` above 0 for it is refused, saying the model has no build a machine runs. A hosted
API holds only builds named for its engine (`engine: openai-api`, priced): a build naming no
engine is a machine's. A workload of several
models (§12) may mix machine-run and hosted-only models: each follows the part of the policy that
can serve it.

| The app says | What happens |
|---|---|
| `steady` + `hosted` + `rented` | base on machines; short bursts to tokens; long bursts rent |
| `steady` + `hosted` | every burst to tokens; nothing rented |
| `steady` + `rented` | bursts wait for rented machines, as before; no tokens |
| `hosted` alone (`parallel` 0) | everything to hosted APIs; no machine |
| `steady` alone | the base, then the queue |

The whole of this section is shorthand for a serving plan (§14, D198): the base is its steady
source, the bursts its `when_full`, and borrowing then the hosted burst its `until_ready` during
the start (§14.1).

## 14. The serving plan (D198–D204)

> Decided 2026-11-24 (S19), revised after two rounds of architecture and UX review (the second
> 2026-11-25). **Stage 1 built** (gpm-server 0.46.0): `serve` with `until_ready` (start and
> replacement, `max_min`) and `when_full`, one hosted and one rented source, the shorthand, a
> program's grant `sources`, and the replacement gaps of the routing order (14.7). **Stage 2
> built** (gpm-server 0.47.0): the request options `priority` and `keep_on` with a plan's
> `defaults` (14.4), `X-GPM-Route`, and stats by priority and by route. **Stage 3 built**
> (gpm-server 0.48.0): several hosted sources, each with its own budget under one hosted total,
> `providers`, a rented source's `kind`, and covering a scale-up where `during` lists it. **Stage 4
> built** (gpm-server 0.49.0): reserved workers (`reserve`) and `steady: local|fixed`. **Stage 5
> built** (gpm-server 0.50.0): rules and `tz`, with every condition and the effects `use_only`,
> `never_use` and `after_s`. **Stage 5b built** (gpm-server 0.51.0): a rule's `steady` switch
> and its `until`. **Stage 6 built** (gpm-server 0.52.0, gpm-client 0.12.0): the plan check's
> readback, timeline and limit, the schema, the CLI's `--serve`, `w.budgets()` and the Now line.
> **Stage 7 built** (gpm-server 0.53.0): the console's plan builder. **Stage 8 built** (gpm-server
> 0.54.0): its chat. **Stage 9 built** (gpm-server 0.55.0, gpm-client 0.13.0): a substitute
> model. Every part of the plan is built.

A workload's serving plan, `serve`, says **where its requests go and when**. How much it must
serve stays in `parallel`, `latency_s`, the kind of machine (`machines=` in the SDK, `kind` in the
API: `roi`, the default, may rent interruptible machines; `on_demand` never does) and, for
several models, `models=` (§12).

```python
# The stop-gap: rented machines, covered by a free shared machine, then a hosted API, until
# they serve. `shared` works with today's grants; `local` needs the operator to grant it.
provisioner.workload("llama-3.3-70b", latency_s=4, parallel=32, hours=24,
                     max_spend=200,          # machines only; hosted budgets come on top
                     serve={"until_ready": ["shared", {"hosted": {"budget": {"per_day": 10}}}]})
```

```python
# Rented, never interruptible: the kind is the workload's, and every rented source follows it.
provisioner.workload("llama-3.3-70b", latency_s=4, parallel=32, hours=24, max_spend=300,
                     machines="on_demand",
                     serve={"when_full": [{"rented": {"after_min": 10, "max_hosts": 4,
                                                      "budget": {"per_day": 60}}}]})
```

```python
provisioner.workload("llama-3.3-70b", latency_s=4, parallel=32, hours=24, max_spend=300,
                     machines="interruptible", serve={
    "until_ready": [
        "shared",
        {"name": "hosted-cover", "hosted": {"providers": ["hosted-a", "hosted-b"],
                                            "budget": {"per_day": 10}}},
    ],
    "when_full": [
        {"name": "hosted-burst", "hosted": {"after_s": 5,
                                            "budget": {"per_day": 20, "per_month": 300}}},
        {"name": "rented-burst", "rented": {"after_min": 10, "max_hosts": 4,
                                            "budget": {"per_day": 60}}},
    ],
    "substitute": [{"model": "llama-3.1-8b", "after_s": 20}],
    "tz": "America/New_York",
    "rules": [
        {"name": "interactive at once",
         "when": {"priority": "interactive"}, "then": {"after_s": {"hosted-burst": 0}}},
        {"name": "careful spending",
         "when": {"spent_over": {"budget": "hosted-burst", "period": "month", "share": 0.8}},
         "then": {"never_use": ["hosted-burst"]}},
        {"name": "on-demand after evictions",
         "when": {"evictions": {"count": 3, "within_h": 24}},
         "then": {"steady": {"rented": {"kind": "on_demand"}}, "until": "end_of_day"}},
    ],
})
```

```sh
# The operator's own machines first, rented ones only when they are full (operator only).
gpm workload create night-batch --model llama-3.3-70b --latency 20 --parallel 8 --hours 12 \
    --serve - <<'EOF'
{"steady": "local", "reserve": {"local": 8},
 "when_full": [{"rented": {"after_min": 10, "max_hosts": 2, "budget": {"per_day": 40}}}]}
EOF
```

### 14.1 The roles, in one order

A request tries, in order: **steady** → **until_ready** → **when_full** → a **substitute**
(14.5) → the queue. Within a role, the first source with a free worker takes it. A source's wait
(`after_s`) counts from the request's arrival, and only while an earlier machine source in the
order holds the request's model; where none does, the source is tried at once (D165's rule, made
general).

| Role | Used | Ends |
|---|---|---|
| `steady` | Always: where the workload runs, sized by `parallel` and `latency_s` (§2, §5). `rented` (the workload's own rented machines) unless the plan says `"local"` or `"fixed"`, which need a reservation (14.2) | When a rule switches it (14.3) |
| `until_ready` | Only while a machine of the workload is being prepared, `during` any of `start` and `replacement` (an evicted or failed host being replaced) — both by default — and `scale_up` (hosts rented for load above the ready workers) only where the plan lists it. A gap runs from the moment the ready workers fell short, once per shortfall, not per rental attempt; it lasts at most `max_min` (60). An ordered list | Per model, as soon as the router sees the machines it covered for ready, or at `max_min` |
| `when_full` | Once steady's workers are all busy, or steady has no ready host and no gap is open. While a start or a replacement leaves the model no ready host of the workload's own, never — until_ready covers, or the request waits; a stale supervisor's start keeps when_full as §13 had it, so the shorthand routes as before (D198). An ordered list: a hosted source after its `after_s` (default 5), a rented one after its `after_min` (§13's rules, unchanged) | As §13 |

| Source type | `steady` | `until_ready` | `when_full` |
|---|---|---|---|
| `rented` | yes (the default) | refused: it is what is being prepared | yes |
| `local`, `fixed` | with a reservation | yes | refused: borrowing past the start (D115) |
| `shared` | refused | yes | refused: as above |
| `hosted` | refused | yes | yes |

- **A role left out of a plan is empty**: `serve={"when_full": [...]}` has no stop-gap, and the
  readback says so ("no stop-gap: you did not set until_ready"). Steady left out is `rented`.
- **With no `serve` at all**, a workload has the plan its fields mean, and is shown with it:
  - until_ready is `shared`, where it may borrow, then its hosted burst, `during: [start]`, with
    no `max_min`;
  - when_full is its bursts.

  The hosted burst is **one source** in both roles, with one budget (`bursts.hosted`). This is
  exactly §4 and §13 as they run today, proven by a test that routes every existing policy shape
  the same before and after. A workload with no `serve` is routed from its own fields by the
  router, as today, whether or not a routing order exists (14.7).
- `bursts` and `serve` together are refused, in words.
- **One plan per workload**, applied to each of its models. A model served by hosted APIs alone
  (`parallel` 0) keeps §13's path.

### 14.2 Sources

| Source | What | Bounds |
|---|---|---|
| `local` | The computer the pool runs on (host kind `local`) | `borrow_share` (§4), or a reservation |
| `fixed` | Machines the operator declares at a fixed address — their own elsewhere, such as on-prem servers, or a server they lease (host kind `fixed-remote`) | `borrow_share`, or a reservation |
| `shared` | Any machine of the shared workload — local, fixed or rented: today's borrowing | `borrow_share` |
| `rented` | Machines rented for the workload. Its `kind` (`roi`, `on_demand`, `interruptible`) where it names one; otherwise **the kind steady rents in force**: the workload's `machines=`, or the kind a rule switched steady to (14.3) | The lease (§5, §8); in `when_full`, `max_hosts` and a budget |
| `hosted` | The pool's hosted APIs, in the order `providers` gives (hosted host ids); with none, every hosted host serving the model, in the pool's order (hosts-routing-capacity §5). The next is tried on 429 or out of money | Its budget, required: `per_day` and/or `per_month`, and optionally `per_request` (§13) |

- **Names.** A source may carry a `name`: unique in the plan, never a source type's word, never
  containing `/`. A source with no name is called by its type, numbered from the second of that
  type in the same role (`hosted`, `hosted-2`). A role may list, by name, a source another role
  defines: the same source, with the same budget.
- **Budgets.** Every spending source's budget has an id: its name, or `<role>/<type>` for an
  unnamed one (`until_ready/hosted`). The steady rented source is paid from the lease and has no
  budget of its own. Budgets are kept per (workload, budget id, period); the request log records
  which budget paid (`budget`; empty for a workload without a plan, whose one budget counts
  everything it spends, and for every row from before budgets had ids — counted in the total).
  Days and months are UTC, as today (D166). A hosted answer is paid by the first source of a role
  in force — until_ready's while covered, then when_full's — whose `providers` include the hosted
  API, whose `after_s` has passed (or at once, where no machine could serve the request), and
  whose budget and the total both hold its worst case; that source is the answer's route.
  `GET /pool/status` shows the total under `budgets.hosted` and each source's under
  `budgets.sources`. Machine sources (`local`, `fixed`, `shared`) are listed at most once a role.
- **One hosted total.** Besides each source's own budget, the workload's hosted spending in a day
  and in a month is capped at the sum of its hosted sources' budgets for that period, counting
  everything spent in it under any id. A source with no budget for that period counts its
  `per_month` toward a day, or its `per_day` × the days in the month toward a month. So a plan
  change that renames or replaces a budget gives nothing back.
- **A program's committed hosted spend** (§11, D125) is, for a running workload, the larger of
  the sum of its hosted budgets and what it has spent this period plus what those budgets have
  left.
- **Reserved workers** (`reserve: {local: 4}`, or `{fixed: …}`) give the workload the first call
  on that many of the operator's own machines' workers:
  - its requests take them before a waiting shared request;
  - shared requests use them while it leaves them idle;
  - nothing running is stopped.
- **Steady on the operator's machines.** `steady: "local"` (or `"fixed"`) needs a reservation
  of that kind, and runs the workload there, renting nothing: it serves from the start, its
  lease opens no rentals, and its requests take at most its reserved workers, waiting beyond
  them (never borrowing past them). Until rules arrive (stage 5) such a plan has no until_ready
  (nothing rented is being prepared) and no rented burst; when_full may use hosted APIs. Where
  a workload runs is set at creation: a policy change that would move it is refused.
- **Reserved workers in a stop-gap.** A reservation of a kind until_ready lists (or `shared`)
  is used while the workload is covered, within the reservation and ahead of shared requests;
  past it, borrowing's rules apply.
- **Only the operator reserves**, never a program's key. Reservations stay within
  `workloads.max_reserved_share` (0.5) of the ready workers of each kind, across workloads, and
  are scaled down pro rata whenever fewer are ready. At creation the cap is counted against the
  configured workers of that kind (so a reservation can be made before every machine is up);
  the router scales by the ready ones on every request.
- **A reservation never makes the shared workload rent for another workload.** A shared request
  waiting behind one counts as the shared workload's load only beyond what its unreserved workers
  can take (supervisor.md §5.1): the shared lease rents for its own demand, never for the
  reservation.
- **A provider must be a hosted API of the pool that serves one of the workload's models**,
  refused in words otherwise. A rented source's `kind` is passed to the market search for its
  burst hosts only; the base keeps the workload's `machines=`. For a program it must be one of
  its grant's `kinds`, as `machines=` is. A request naming no `max_tokens` is held at the largest
  `reserve_max_tokens` of the plan's hosted sources (what a translation writes for it), and looks
  again at each source's wait, not only the first. A plan's `providers` order ranks hosted APIs
  ahead of their configured priority.
- **Warnings in the plan check**: a `local`, `fixed` or `shared` source that holds none of the
  workload's models (a `workloads_only` model, say); a `max_min` shorter than the 90th-percentile
  time to ready of the machines it covers ("the stop-gap ends at 60 min; these machines are
  usually ready in 75").

### 14.3 Rules

`{"name", "when": {...}, "then": {...}}`, at most 16. The supervisor evaluates them in order on
every pass. Conditions on a request's options are applied by the router, from the order the
supervisor wrote. Times are in the plan's `tz` (IANA, default UTC); a time a DST change skips
takes effect at the first minute after it, and one it repeats, at the first occurrence.

| `when` | |
|---|---|
| `priority`, `keep_on` | The request's options (14.4) |
| `between` | `"HH:MM-HH:MM"` (may cross midnight), optional `days` (`mon`…`sun`) |
| `spent_over` | `{budget: <budget id> \| lease, period: day \| month, share}`; the budget must have a limit for that period. For the lease, the share of its cap spent |
| `evictions` | `{count, within_h}`: the workload's rented hosts lost to eviction, bursts included |

| `then` | |
|---|---|
| `use_only`, `never_use` | Source names, or source types (`hosted`: every hosted source). They only narrow, and add up across every matching rule |
| `after_s` | `{<source name>: seconds}`: a shorter wait only |
| `steady` | Switch to `"local"`, `"fixed"` or `{"rented": {"kind": …}}`, with an optional `parallel`; held `until` `window_end` or `end_of_day`. The last matching rule's switch wins |
| `substitute: false` | No substitute for matching requests |

- **Refused, in words:**
  - an effect naming a source or budget the plan does not have;
  - a longer wait;
  - a 17th rule;
  - a condition or effect not listed;
  - a narrowing that removes the steady source in force without switching it;
  - a `steady` switch to what steady already is;
  - a `local` or `fixed` switch without a reservation;
  - `steady` on a rule whose `when` names a request option (renting is per workload, not per
    request).
- **A steady switch is make-before-break.** The new steady source is rented or reserved at once,
  and the old one keeps serving until the new one is ready. The old hosts then become surplus,
  given up by the scale-down window and the idle cutoff. D124 counts them only until their
  expected release.
- **A switch is paid for before it is allowed.** The lease's `workers` is the largest `parallel`
  any reachable steady state has. The derived budget (§2 step 4) is priced hour by hour at the
  dearest state the rules can reach, **plus the overlap** of each reachable switch (both sets of
  hosts for the 90th-percentile time to ready); a typed budget must hold that, without the downloads a derived one holds (§2), and the pool caps
  checked at creation (§2) count it. A switch the caps have no room for when it comes due waits,
  and the Now line says why.
- **Time windows** take effect at the first pass after their boundary, never before.
- **A steady switch, as built.** The supervisor writes, per workload, what the rules want and
  where steady is served (`plan_rules.steady`, a `workload_steady` event on each change); the
  router follows the second. To the operator's machines: served there once one of that kind
  holding every model is ready, then the rented hosts are given up and nothing is rented while it
  lasts (the rented burst included); meanwhile it is serving and no replacement gap opens. To
  rented machines of another kind: the fleet rents a new base of that kind beside the old, and
  gives an old host up as each new one is ready in its place — never leaving the group fewer
  ready than it planned — and an old one still being prepared at once; so a cap with room for one
  more host still lets the switch finish, a host at a time. While it hands over, the scale-down
  keeps the hosts of the kind in force. A rented source with no `kind` follows the switch. Back
  again the same way, whether the rule ended or was removed: a workload served on the operator's
  machines stays there until its rented base is ready. Only a workload created on rented machines
  switches; `parallel` in a switch, and a switch from steady `local` or `fixed`, wait for a
  decision. At creation the switch is checked (a kind it rents already, an own machine holding its
  models) and priced: the base at the dearest kind any switch reaches for every hour, plus each
  switch to another rented kind both ways — the old base while the new is prepared, the new while
  the old kind is prepared again — for every time its rule can begin within the hours (once a day
  for a window, an end-of-day hold or a day's spending, once per eviction window); a typed budget
  below it is refused. A switch is set when the workload is created: a policy change may remove
  one, never add one. A program's switch is held to its grant's `kinds`.
- **How they are applied.** The supervisor writes, per workload, the rules whose conditions on
  the pass all hold (`plan_rules`), only on a change, with a `workload_rules` event; a rule with
  only conditions on a request's options is never written — the router judges it on every
  request. For each request the router applies every rule in force whose request conditions
  match, in order: `use_only` sets intersect, `never_use` sets add, `after_s` takes the shortest;
  a source a rule keeps out is out of that request's plan entirely (its hold, its wait, its
  route). Where the rules in force for every request keep the rented burst out, the supervisor
  rents no burst host and drains those it has, as for a burst the policy no longer has; for a
  rule on a request's options, the router keeps those requests off the burst hosts. A supervisor
  that stops leaves the last rules it wrote in force. A request the rules and its options leave
  no source is `503 no_allowed_source`, naming the rules in force.
- `spent_over` on a hosted source reads the request log's spend under that budget id; on a rented
  burst, what its hosts cost; on `lease`, the lease's spend against its cap. `evictions` counts
  the workload's lease's eviction events within the hours.
- A rule names a source by its type (every source of it), its name, or its budget id (an unnamed
  rented burst is `when_full/rented`); an `after_s` shortens every hosted source so called whose
  wait is longer. **A rule on a request's options cannot keep the rented burst out**, refused in
  words: the burst is sized from every request's load, so it would be rented for load it may not
  serve. A model served by hosted APIs alone keeps §13's path, and the rules in force that keep
  every hosted source out keep it off hosted APIs too.

### 14.4 Request options (D201)

| Header | SDK | Values |
|---|---|---|
| `X-GPM-Priority` | `priority=` | `interactive`, `batch` |
| `X-GPM-Keep-On` | `keep_on=` | `no_hosted` (never a hosted API); `owned` (only `local` and `fixed`: machines the operator declared, never rented by the hour or hosted); `any` (whatever the plan allows) |
| `X-GPM-Substitute` | `substitute=` | `never` (14.5) |

- **Request priority** chooses which sources a plan's rules let a request use. **It never moves
  a request ahead in the queue.** `batch` never reaches a hosted API, and is queued like any
  other request, never held back.
- **Defaults, per option.** Each option a request does not send takes the plan's default for that
  option (`"defaults": {"keep_on": "no_hosted"}`); `PoolClient(priority=…, keep_on=…)` sets them
  for every call of one client. `keep_on: any` lifts the plan's default and nothing more: never
  past what the plan allows.
- **Refusals.** A value not on its list is `400 unknown_option`. A request that no source its
  options and the plan's rules allow can serve is `503 no_allowed_source`, whose `detail` names
  the option or rule; waiting cannot help, so the SDK raises `PoolUnavailable` at once.
- **They hold by construction**, on every workload and on the shared workload. The router
  removes the hosts they exclude when it chooses eligible hosts, so retries, failover,
  translation and substitutes all pass through the same check. A plan's rules may narrow
  further; only `any` lifts a default, and nothing widens past the plan.
- **`no_hosted` still reaches rented machines**, whose operators can read what reaches them (T7);
  `owned` does not, though a `fixed` machine is only as private as whoever runs it.
- **With none sent and no plan default**, a request is `interactive` and `any`.
- **What "allowed" means.** `no_hosted` and `batch` remove hosted APIs; `owned` removes hosted
  APIs and every rented machine, the workload's own included. The router looks, as the request
  arrives, at every host the request could ever reach — its workload's own in any state, the
  shared workload's of a kind it may borrow now or that its plan's stop-gap could borrow in a
  replacement, a hosted API where it has a hosted burst — and where hosts exist and the options
  remove them all, answers `503 no_allowed_source` at once, naming the option, whether it was
  the plan's default, and whether lifting it alone would help.
- **A default that could never be served is refused** when the plan is set: `keep_on: owned`
  while steady is rented machines (until reserved workers arrive), and a default that keeps
  requests off hosted APIs for a model served by hosted APIs alone.
- **Logging and stats.** The request log keeps `priority`, `keep_on` and `route`; `GET
  /pool/stats` takes `by=priority`, `by=keep_on` and `by=route`, from an hourly table of their own
  (`stats_options_hourly`, by workload, app, model and kind; a host or provider filter with them
  is refused, `400`). `GET /pool/status` lists the options the pool honours, and the SDK refuses
  to send one a pool does not list (`PoolOptionNotHonoured`, nothing sent; a pool that lists none
  is asked again on the next call, so an upgrade is seen).

### 14.5 A substitute model (D202)

`substitute: [{model, after_s}]`, opt-in. A request that has waited `after_s` with no source of
its own model able to take it goes to the first substitute that can.

- **Where it may come from:** only the plan's own sources holding the substitute — a shared
  machine (within `borrow_share`, as borrowing is), a reserved one, a hosted API, or the
  workload's own hosts where they hold it — with the request's options and the plan's budgets.
- **What may substitute:** a catalogued model of the same model kind (chat, transcription …).
  Never where the request carries what its build does not accept, and never while session
  consistency (D13) is on.
- **What the answer says:** it carries `X-GPM-Substituted-For: <model asked for>` and
  `X-GPM-Route: substitute/<model>`. The SDK gives `reply.substituted_for` and logs a warning once
  per client.
- **How an app refuses one:** `substitute=False` on a call, or `X-GPM-Substitute: never`; any
  other value is `400 unknown_option`.
- **Where it is counted:** left out of the workload's latency figures, and counted in the
  request log and stats.
- **As built** (stage 9). The dispatcher tries a substitute once its moment has passed and no
  worker of the request's own model is free, through the request's own eligible hosts — its
  options, its plan's sources, its kind and inputs — with no per-model cap; a request whose own
  model has no eligible host at all waits for the substitute rather than being refused. A rule's
  `then.substitute: false` keeps the requests it matches from it; `X-GPM-Session` never gets one.
  The answer is logged with route `substitute/<model>`, which the workload's latency figures
  leave out; a card's measured latency per build keeps it. A program's substitute is one of its
  grant's models.

### 14.6 Seeing a plan, and who may write one (D203)

The plan check — `POST /pool/workloads/plan` with `serve`, or `gpm workload plan … --serve
<file | ->` — answers with:

- **a readback** in plain words, from a fixed template, naming every role left empty;
- **a timeline** over the lease's hours, in clock time in the plan's `tz`: each phase with its
  sources, workers, expected minutes (each card class's median and 90th-percentile time to
  ready, D69) and dollars an hour;
- **the conditions that can change it**, each with its effect;
- **the most it can spend**: the lease's cap (`max_spend`, which pays for every rented machine,
  bursts included) plus every hosted budget over each day and month the lease's hours touch — a
  24-hour lease that crosses midnight UTC touches two days — as one total;
- **a warning for each request option that reaches different sources** — "requests with no
  options keep off hosted APIs here: while the rented machines start they use shared, then
  wait";
- the hosted host ids that serve the workload's models, for `providers`;
- every refusal, in words.

`--json` gives the same as data. `--serve-example <name>` prints a starting plan.
`gpm workload create … --serve <file | ->` creates one.

- **The JSON Schema** is `GET /pool/schema/serving-plan` (admin key), and ships in both
  packages.
- **A program's grant** (§11) gains `sources`: which of `local`, `fixed`, `shared`, `rented` and
  `hosted` its plans may name. An existing grant gets what it allows today: `rented`; `shared`
  where it may borrow; `hosted` where its hosted allowance is above 0. A program never reserves.
  Each source is checked against the grant from the build stage that introduces it, and so is
  what a workload's `bursts` mean (the shorthand). A grant that may not borrow cannot allow
  `local`, `fixed` or `shared`; one that names its sources without any of them never borrows.
- **The SDK** takes `serve=` on `workload()`, and `w.set_serve()` while it runs (a provisioning
  request, answered like a create). `w.set_serve()` on a workload made with `bursts` replaces its
  bursts with the plan; `w.set_bursts()` on a workload with a plan is refused in words.
  `w.budgets()` gives each budget against its limits; `w.hosted_budget()` gives the hosted total.
- **A change replaces the whole plan**, and the answer says so. It takes effect at the router's
  next read of the routing order; money already spent still counts (14.2).
- **The Now line**, on the workload's page and in `gpm workload show`: which role serves, where
  the next request would go, how far preparation is and how long the stop-gap has left, each
  budget against its limit, and the rules in force. For example: "Covering until ready: 0 of 2
  rented machines ready (about 6 min; stop-gap 54 min left). Next request: shared. shared 3 of 4
  busy; hosted-cover $2.10 of $10 today. Rules in force: none." A refusal or a long wait names
  the rule behind it.
- **As built** (stage 6). The plan check answers `plan.serving`: `readback` (sentences),
  `timeline` (phases with `from`/`to` in the plan's `tz`, `sources`, `workers`, `minutes` —
  median and 90th percentile over the machines of the first host's card class in the machine
  record, `measured: false` with the download estimate where there are none — and `hourly_usd`;
  serving is split where a rule whose only conditions are `between`/`days` opens or closes),
  `conditions` (`{condition, effect, rule}`), `most_it_can_spend` (`lease_cap`, `hosted` per
  budget, `total`, `said`), `warnings`, `providers`, and `plan` (the plan as stored, or null for a
  workload with no `serve`, whose fields are read back as the plan they mean). None of it is
  stored with the workload. The schema ships as `serving-plan.schema.json` in both packages
  (`gpm_client.serving_plan_schema()`); `--serve-example` names `stop-gap`, `bursts`,
  `operators-machines`, `careful-spending` and `on-demand-after-evictions`. `w.budgets()` gives
  each hosted budget by its id (a workload with `bursts` has one, `hosted`); a rented burst's
  budget is in the Now line. The Now line is the workload view's `now` (`said`, `role`, `next`,
  `budgets`, `rules`), read from what the supervisor last wrote for the router; busy workers per
  source are the router's, and are not in it yet.

### 14.7 The routing order

- **Written by the supervisor, read by the router.** Each pass, the supervisor writes each plan's
  order, per model and per request option, into SQLite only when it changes, with a version and
  the end time of any open until_ready gap (its `max_min`) and what it covers: a `replacement`
  (base hosts fewer than planned), or a `scale_up` (a host rented for load being prepared while
  the base is whole), each only where `during` lists it. A heartbeat it refreshes every pass
  gives the orders their `valid_until` (three passes ahead, and never sooner than the 60 seconds
  after which the pool's status calls the supervisor stopped). The router reads both in the
  background, never on a request's path.
- **Judged live by the router.** The router decides for itself whether each machine is ready,
  whether a worker is free, whether a reservation applies and whether a budget has room. It ends
  an until_ready gap itself the moment a host holding the model is ready that was not as the gap
  opened (the gap records them), or at the gap's end time, without waiting for a pass. A request
  already waiting is judged again each time it looks for a worker, so a gap that opens or ends
  while it waits reaches it.
- **A stale order fails narrow, and keeps serving.** An order past `valid_until`, or of a version
  the router does not know, is read as: steady and when_full as last written (their budgets are
  the router's own, D166); until_ready only for its sources that spend nothing (`local`, `fixed`,
  `shared`) and only while the workload has no ready host of its own for the model, as borrowing
  is judged today; every narrowing in force at the last write kept; no steady switch. A pool whose
  supervisor stopped never opens a paid stop-gap or a new time window, and never stops a workload
  that serves.
- Every answer carries `X-GPM-Route: <role>/<source name>` (`steady/rented`,
  `until_ready/shared`, `when_full/hosted-burst`, `substitute/<model>`); the SDK gives
  `reply.route`. A workload with no plan is labelled by the plan its fields mean; a request on the
  app key alone is `steady/shared` on the shared workload's machines and `when_full/hosted` on
  the pool's hosted burst. A rented host bought for a burst is `when_full/<its source>`: the
  supervisor publishes which hosts were (`hosts.burst`).

## 15. Clips in a workload (D394)

A workload's key reaches every video path of the app contract (app-contract.md §2) — `POST` and `GET
/v1/videos`, `GET` and `DELETE /v1/videos/{id}`, `GET /v1/videos/{id}/content`, and the same under
`/w/<name>` — for that workload's own models and its own jobs. A program that wants 5 to 30 clips
made creates a workload for the clip model, sends the jobs all at once, collects the clips and ends
it. The pool knows of no batch: only a workload and its jobs.

**Creating it.** As any workload (§2, §11), with the lease, the hours and the dollar cap.
`latency_s` may be left out where the build the workload would run makes clips and nothing else.
**A machine makes one clip at a time**, so `parallel` is how many machines there are: 1 gives one.
Models placed together must fit one machine at once, so a clip model is never placed with another
(`apart`, one machine each).

**Where a job runs.** On a ready machine rented for this workload, and nowhere else: not a borrowed
shared machine, a hosted API or another workload's — and no other key's job runs there. A model that
is not the workload's is `404 model_not_in_pool`; one no machine is rented for (`parallel` 0, a steady
source of the operator's) is `400 kind_not_served`. A rule that switches steady to the operator's
machines (§14.3) takes the clip machines away while it holds; the jobs wait. A clip is asked for as a
job alone: `POST /v1/predict` for such a model is `400 kind_not_served` with a workload's key.

**What it may carry.** What the one build this workload runs of the model takes (`builds` in its
plan), whatever another build of it would: a picture or guidance that build does not take is `400
input_not_accepted`. Where the catalog does not say, the build's own engine does once a machine is
ready, and a job queued until then fails `input_not_accepted` instead of waiting for a machine that
would take it.

**Whose it is.** The workload's: every key of it sees and removes its jobs, and no other key does
(`404`). A clip opens with the key that started its job, and with any key minted for the workload
before the clip was finished; with a key minted later it is `409 video_sealed_to_another_key`, and is
kept for the earlier key while that works. A program's own key is never rotated (§11). A clip damaged
in the pool's store opens with none: `404 video_gone`, and it cannot be recovered.

**Limits.** `videos.max_jobs_per_workload` queued and running, and `videos.max_clips_per_workload`
finished clips kept: 50 each, past which a start is `429 video_limit` (`limit: jobs_per_workload` or
`clips_per_workload`). A shared key's limits, and the shared runner's `videos.max_running`, are apart
from these. What one job may ask — frames, sizes, pictures — is as for any key; a speech track is
refused (`403 speech_driven_off`).

**Waiting.** A job stays `queued`, untried, until a machine of the workload's has nothing in hand —
whichever router looks — for as long as the workload lives: `videos.max_queued_s` does not apply. A
queued or running job is use, so the idle cutoff never ends a workload with work in it. While queued
it says why, in `waiting: {code, since, message}`, and so does the workload's status for each model,
in `machines`: `[{model, code, since, message}]`:

| `code` | |
|---|---|
| `machine_starting` | A machine is found and coming up: starting, or fetching the model — one that serves another model of the workload already, and is being given the token this one needs (D395), too. `since` is this machine's; where others were given up before it, never having served, `message` says how many |
| `no_machine_available` | None that suits the workload, within its budget and the pool's limits, can be rented at present — `since` when. The pool keeps looking. `message` says so where the reason is the workload's own: no machine could be ready within its hours left, every one on offer would take longer to fetch the model than the pool gives a machine, or its dollars left do not pay for one (the pool looks again every 10 minutes) — or the pool's own: it is at a limit of its own, which this workload cannot change |
| `renting_stopped` | Its machines failed one after another the same way — never starting and not being ready in time among them — and the pool rents no more for it until it is extended or made again (§7, D313). It can lift with no act of the program's: the operator applies a configuration, or the pool's supervisor restarts. A program need not wait for that, and may end the workload on it |
| `waiting_turn` | On a job alone: its machines serve, and are making other clips |
| `ready` | On the status alone: a machine of its own serves the model |

Once the workload is over (`ending` is set), `machines` is `[]`.

They change nothing: a program that will not wait ends the workload and goes elsewhere. Written by
the supervisor at the end of a pass where they changed, so up to a pass late; kept across its restart.

**A machine taken away** while it makes a clip — by its provider, an interruptible one stopped or any
one gone, or destroyed by the pool or its operator while it served: the job is queued again, that run
not counted, behind those waiting then and before any sent later, and the next machine makes it. A
job gets that 3 times; the fourth, it is `host_lost`: what takes its machines down may be the job. A run lost in
any other way — the engine stopped answering, a machine rented on demand stopped, a machine given up
once it no longer served, the router stopped — is counted, the job queued again in the same way, up to `videos.max_attempts`, then `host_lost`.

**Its end.** When the workload is over, every job not finished is `failed` with why, in the same
transaction, and its machines are destroyed on the same pass (the next, where a program or an operator
ended it), not drained. A clip is `completed` only if it was whole and kept before that. The cap closes the lease
at the cap less each provider's margin, as any lease (supervisor.md §4). With no supervisor running,
each router fails the jobs of a workload past its hours by its own clock.

| `error.code` | Why the job ended | Worth starting elsewhere? |
|---|---|---|
| `workload_ended` | The workload was ended: by its program or the operator, or unused | Yes — nothing is wrong with the job |
| `workload_time_up` | Its hours ran out | Yes |
| `workload_cap_reached` | It reached its dollar cap | Yes, with money for it |
| `host_lost` | Lost `videos.max_attempts` times with a machine that was not taken away, or its machine taken away or destroyed a fourth time | Yes; a job that keeps ending so may be too much for its machine |
| `store_full`, `store_unwritable` | The pool's store of clips had no room, or could not be written | Yes; for `store_full`, or here once clips are removed |
| `deadline` | The clip took longer than one may (§1, `max_run_s`) | Only with a longer limit, or a smaller clip |
| `engine_failed`, `bad_output`, `clip_too_large` | The clip itself failed | Perhaps: another seed or a smaller clip |
| `engine_refused`, `input_not_accepted` | The engine will not make what was asked | No: the same job is refused again |

**Afterwards.** The key goes on reading, fetching and removing the workload's jobs until each expires
(`expires_at`, `videos.keep_s` after it finished), and starts nothing: `503 workload_ended`.

### 15.1 A worked example

Over HTTP; `PROV` is the provisioning key, `KEY` one the program made (`gpmw_…`), whose SHA-256 it
sends. The model `clips` is one of the grant's.

1. **Create.** `POST /pool/provisioning/requests` with `PROV`:

   ```json
   {"kind": "create", "key_hash": "<sha256 of KEY, hex>", "model": "clips", "parallel": 1,
    "hours": 2, "max_spend": 3.0}
   ```

   `202 {"request_id": "pr-07b7…", "new": true}`. `GET /pool/provisioning/requests/pr-07b7…` until
   `state` is `done` (or `refused`, `answer.detail` saying why): `answer` is `{"workload":
   "clips-c9e3db", "state": "preparing", "ends_at": 1798730997.6, "max_spend": 3.0, …}`.

2. **Send**, with `KEY`, once per clip, all at once — nothing need be ready.
   `POST /v1/videos {"model": "clips", "prompt": "…", "seconds": "5", "size": "832x480", "client_ref":
   "clip-01"}`:

   ```json
   {"id": "video_d638…", "object": "video", "status": "queued", "progress": 0, "error": null,
    "client_ref": "clip-01", "waiting": {"code": "machine_starting", "since": 1798723797,
    "message": "a machine for this workload is starting; the job runs once it is ready"}, "…": "…"}
   ```

3. **Starting.** `GET /v1/videos` lists them all, each as above. `GET
   /pool/provisioning/workloads/clips-c9e3db` with `PROV`, or `GET /pool/status` with `KEY`:

   ```json
   {"workload": "clips-c9e3db", "state": "preparing", "ending": null,
    "machines": [{"model": "clips", "code": "machine_starting", "since": 1798723797, "message": "…"}], "…": "…"}
   ```

4. **Nothing to rent.** The same calls, `queued` still, with `"code": "no_machine_available", "since":
   1798724100`. Wait, or end the workload (step 7) and go elsewhere.

5. **Running.** One job is `in_progress` with its `progress`; the others are `queued` with `"code":
   "waiting_turn"`; `machines` says `ready`. A job `completed` has `expires_at`, and
   `GET /v1/videos/{id}/content` is its clip.

6. **Cap reached** (or its time up). Unfinished jobs are `"status": "failed", "error": {"code":
   "workload_cap_reached", "message": "its workload reached its spending cap before the clip was
   made"}`; the workload's status is `"state": "ending"`, then `ended`, with `"ending": {"code": "workload_cap_reached",
   "at": 1798727000, "message": "…"}` and `"machines": []`; its machine is gone.

7. **End.** `POST /pool/provisioning/workloads/clips-c9e3db/end {}` with `PROV`: `202 {"request_id":
   "…"}`. Answered in about a second: jobs not finished are `failed`, `workload_ended`, and the machine
   is destroyed on the next pass. What it cost is on the same status, `"max_spend": 3.0, "spent_usd":
   0.84, "spent_final": false`, and final once the provider's charge has been read (§11).

8. **Afterwards**, with `KEY`: `GET /v1/videos/{id}/content` and `DELETE /v1/videos/{id}` as before
   until `expires_at`; `POST /v1/videos` is `503 {"error": "workload_ended", …}`.

The same with the SDK:

```python
from gpm_client import VideoFailed, WorkloadProvisioner

with WorkloadProvisioner(url, provisioning_key) as pool:
    with pool.workload("clips", parallel=1, hours=2, max_spend=3) as w:              # 1
        jobs = [w.client.create_video("clips", prompt, seconds=5, size="832x480",     # 2
                                      client_ref=f"clip-{n:02}") for n, prompt in enumerate(prompts)]

        for job in w.client.list_videos():                                            # 3, 4
            print(job.status, job.waiting_code, job.waiting and job.waiting["since"])
        print(w.state()["machines"])

        made = []
        for job in jobs:                                                              # 5
            try:
                made.append(w.client.wait_for_video(job))
            except VideoFailed as failed:                                             # 6
                print(failed.code)      # workload_cap_reached, workload_time_up, engine_failed, …

        w.end(keep_client=True)                                                       # 7
        for job in made:                                                              # 8
            w.client.video_content(job).save("clips/")
```

Leaving the inner block closes the client. A program that fetches each clip as it completes needs no
`keep_client`: leaving the block ends the workload.

### 15.2 Upgrading a pool, and going back

A router and a supervisor from before D394 know nothing of whose a job is: such a router claims a
workload's job as a shared one and runs it on a shared machine.

- **Going to it**: every old router and the old supervisor have **exited** — a draining router still
  claims — before the new ones start.
- **Going back**: end every workload with clips first, and wait until its jobs are finished or
  failed; then stop the new router and supervisor before the old ones start. A clip a workload had
  finished can no longer be fetched with its key there.
- A key minted for a workload before the upgrade starts jobs and opens the clips it started, not those
  another key of the workload starts; one minted after it opens every clip finished from then on.
