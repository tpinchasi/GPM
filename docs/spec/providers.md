# Specification — Several Providers

> Status: **designed; steps 1–3 built** (D129–D136; 2026-10-07) — the connections'
> configuration, every record naming its connection, the supervisor renting through several at
> once, spot prices, credentials typed in once and the Providers screen (§9). The market across
> providers (step 4) and the second real provider (step 5) are not built. Reasons are in
> [../decisions.md](../decisions.md). The second real
> provider is **RunPod** (its v2 API), chosen by the owner on 2026-10-07 from a comparison of
> candidates' APIs against [plugin-interfaces.md](plugin-interfaces.md) §1.

A pool may rent from several GPU providers at once, bidding or fixed-price, each through its
own **connection**, on demand or interruptible — bid for, or at the provider's spot price. The operator manages the connections in the console. One market view shows
every enabled provider's offers together, and the pool chooses among them by one rule.

## 1. Connections

```yaml
rented:
  providers:
    vast:   { type: vast,   enabled: true,  settings: {} }
    runpod: { type: runpod, enabled: false, keep_models: true, settings: {} }
```

- **A connection** — a *provider account*, in the console — has a name (the key), a `type` (an
  installed `gpm.providers` plug-in), `enabled`, and the plug-in's own `settings`. **A pool has at
  most one connection per provider** (D133): two connections of one type could be one account,
  each sweeping the other's hosts as strays.
- **The old shape still loads.** `rented.provider: vast` with `provider_settings` is read as one
  connection named after its type; naming both shapes is refused. At least one connection must
  be enabled. The console writes the new shape the first time it saves.
- **A provider that puts no account key on its machines needs the pool's own** (D210). Where a
  plug-in declares `capabilities.needs_pool_ssh_key` (RunPod's does), enabling its connection
  requires `rented.ssh_key`, its private file and the `.pub` beside it. A change that leaves such a
  connection enabled without them is refused, and previews say so; a pool already in that state takes
  other edits, and the connection is neither searched nor rented from until the key is usable.
  The console sets the path on the Providers screen (*The pool's SSH key*), through
  `PATCH /pool/config/rented` `{ssh_key}`, showing the plan or the refusal before it writes.
- **Disabled** means no new search and no new rental on that connection. Its hosts stay until
  they are released, and are still monitored, charged, swept and bound by the dead-man timer.
- **Removing** a provider is refused by the configuration plan while the pool holds a host, a
  parked disk or a kept volume there, with the reason. Renaming a connection is not removing it:
  its records are found by its provider. A host whose provider is no longer configured — the
  file edited while the supervisor was stopped — is kept, never dropped, and nothing is done to it
  until the provider is configured again.
- **Turning a connection on** is a loosening, typed again like any (`requires_retype`).
- **Adding, turning on or off, and removing take effect at once** (D135), from the console or the
  file: a connection added is searched from the next pass, one turned off is not — the pool's first
  as well, its renting machinery built as the file gains it (D173). A connection
  removed while the pool holds anything there is kept — watched, charged and released as usual,
  never searched — until it holds nothing. **A change to its settings or credential source, or a
  rename, takes effect at once too** (D174) — but its address, which is fixed (D175): the plug-in is built again between passes and handed
  its credential by the rules in force (§5), and a renamed one carries on under its new name — its
  search state and the day's search use with it, records under the old name resolving to it (D133).
  A plug-in that cannot be built with its new settings leaves the running one as it was, not rented
  through, and its card says why. The one case left to a restart: a version-1 plug-in, which reads
  its own credential, given new settings — whoever starts the supervisor builds it, never the admin
  key.
- **Keep models between hosts** (`keep_models`, D139; off unless set) — each workload renting on
  this account gets a model volume in its first host's data center, which its later hosts copy
  their models from (workloads.md §6). Offered only where the plug-in declares volumes that reach a
  data center; set on any other connection it is refused with the reason. Turning it on or off
  takes effect at once for hosts not yet created: turned off, no volume is made, and each one
  already made is deleted once no host has it attached — the plan says which.
- **Limits are the pool's** (D129). Leases, the most rented hosts and the hourly burn cap hold
  across every connection together. A connection has no limits of its own in this version.
- **Cap margins are each connection's** (D318): `cap_safety_margin` and
  `margin_without_reported_charges` on a connection's entry (each at least 0 and below 1) set
  the share of a lease's cap held back for what is spent there — the first once its plug-in
  reports charges and it has reported one, the second until then; unset, `rented.spend`'s. A
  provider that reports no charges holds back its own spend's share at its wide margin, never
  another's ([supervisor.md](supervisor.md) §4).

## 2. Interruptible: a bid, or the provider's spot price (D132)

The two kinds stay what they are today: **on demand** (fixed price, never taken away) and
**interruptible** (cheaper, and can be taken away). An interruptible offer's price is set in one
of two ways:
- **by the pool, as a bid**, within its ceilings, and raised in place where the provider allows.
  Example: Vast.ai.
- **by the provider, as a spot price**: the listed price is paid, and nothing is bid. Examples:
  AWS EC2 Spot, Google Cloud Spot VMs, Azure Spot VMs.

The rest follows from that:
- **An offer says whether its price can be bid**, and the capability splits into
  `interruptible` (a host can be taken away) and `bidding` (the pool sets the price). Bid
  strategies and re-bidding apply only where the pool sets the price; a spot offer's "bid" is
  its listed price.
- **Bid and spot compete on the same terms.** The §6 rule compares them by expected cost per
  worker-hour, so a bid that would cost more than a spot price loses to it. They differ only
  where their interruption rates do, and the decision says so.
- **The all-in ceiling holds for spot as for a bid.** Where the provider takes a maximum price,
  the ceiling is sent as that maximum, and the provider stops the host above it. Where it does
  not, and the spot price can move while the host runs, the pool reads the current price each
  pass and drains and releases a host whose price has passed the ceiling.
- **A spot host's spend** is estimated at its current price, and the provider's reported charges
  reconcile it, as for any host. A price that moves within the ceiling still answers to the hourly
  burn cap and the lease's budget, as a re-bid does: past either, the host is released.
- **An interruption notice**, where a provider gives one (a capability), drains the host at once,
  so the answers in flight finish or are redispatched before it goes.
- **`rented.mode` is unchanged**: `interruptible` takes bids and spot, `on_demand` takes fixed
  prices, `cheaper` — the default (D320) — both. A connection that declares no `interruptible`
  capability sells fixed prices alone, so `interruptible` never asks it — and says so (D317,
  supervisor §6.1).

## 3. Every record names its connection

Each offer, host, instance, spend row, decision-log event, machine-history row and search-usage
counter carries the connection's name. An offer is known by its connection, its id and its kind
together: an operator's chosen offer names its connection, and one id listed by two providers is
not guessed at. A decision-log event about a host names that host's connection.

Machine identifiers are each provider's own, and with one connection per provider (D133) the
machine history and the avoid list are kept by machine identifier: a collision would need two
providers to number a machine alike, and would at worst skip or rate that machine on the other.
Warm volumes and the stray sweep are kept per connection.

A record written before connections names none. It belongs to the **legacy connection**: the
one the pool's configuration became the first time a version with connections ran, kept in
`pool_meta` so a later rename or a second connection does not reassign it. The day's search
use counted before is carried into the per-connection counter once, under that name.

## 4. The supervisor with several connections

- **Searching** asks every enabled connection at once. Each has its own back-off, its own
  rate-limit handling and its own daily quota counter. A connection that errors or is out of
  quota is reported beside the results, and the others are still used. The same question asked
  of a connection again within 30 seconds is answered from its last search for the same
  accelerator platform — each platform searched keeps its own (D328) — unless the question
  is a price about to be bid on; a rental tried there, or a search that fails, forgets them (D206). Vast asks each listing
  for its best 25 offers by `dlperf_per_dphtotal` (setting `offers_per_listing`, 1–1000).
- **Every operation on a host goes to the host's own connection**: create, bid, start, stop,
  destroy, status, connection details, charges and the dead-man timer.
- **The stray-instance sweep and crash recovery** list instances on every connection, enabled
  or not. A connection that cannot be asked at a restart holds back only its own hosts — their
  records are kept, never deleted, it is not swept, and it is asked again each pass until it
  answers — while the others carry on. A held-back host still counts against the pool's host
  limit and hourly burn cap, at its last known price, and its demand is not rented again
  elsewhere until its provider answers: it may still be serving, and billing. One whose provider
  is no longer configured is not asked about again. Only when no connection can be asked does the
  pass wait, as before (D61). A name once one provider's cannot be reused for another: the supervisor refuses
  to start, since that name's records are the first provider's (D133).
- **Capabilities are per connection.** A host on a connection that cannot be parked is always
  destroyed. A connection without an instance-scoped credential serves only short leases: a
  lease longer than `max_hours_without_deadman` is not rented from it — nor restarted from a park,
  nor priced in a plan — and a lease is refused that long only when no enabled connection can arm
  a timer. The rule is also held on the host itself: a host there is released once it has run
  that long, however its lease came to be longer (extended, amended). Bidding applies only to
  bid offers (§2).
- **One plug-in's failure stays its own**: a search that raises anything leaves the other
  connections' offers standing, and says why beside them; on the Providers screen a plug-in that
  fails in its own way shows as a failed step or an unreachable account, never as a broken page.
- **Adding, turning on or off, removing and renaming connections, and changing their settings or
  credential source, take effect at once** (D135, D174, §1).
- **Spend** is reconciled per connection, against each one's reported charges where it has them —
  for 48 hours after a machine's release too, where a provider's billing lags its use (D323).
  A lease's caps hold on the sum, each connection's spend grossed up by its own margin (D318,
  [supervisor.md](supervisor.md) §4).

## 5. Credentials, typed in once (D130)

- **Entered in the console, write-only.** The add and edit flows have a credential field. Its
  value is sent once to the control API, with the admin key and the usual `Host`/`Origin`
  checks. A credential sent over plain HTTP from anywhere but loopback is refused.
- **Stored by the supervisor** in an owner-only file per connection, in a secrets directory
  beside the pool's state. It is never in the configuration file, its versions or its plan; never
  in a response, an event, a log or the database; and never sent to a rented host. The router
  never reads a rented account's credential — only a hosted API's key, which it sends (§10).
- **Shown only as a state**: *set on <date>, valid, credit $X*, *set, refused by the provider*,
  or *missing*. It is never shown again, in whole or in part. **Replace** and **Remove** are the
  only actions.
- **An environment variable still works**: `credential_env: NAME` on the connection takes the
  credential from the supervisor's environment instead, as today, for an operator who keeps
  secrets out of the pool's machine state.
- **A new credential takes effect without a restart**, on the supervisor's next pass, after a
  test against the provider's account call.

How it is built (D130, D134, D136):
- **Resolved in one order**: the connection's `credential_env`, when it names one, always; else one
  typed into the console, if it was saved for the endpoint the connection now uses; else the
  plug-in's own variable (`VAST_API_KEY`). The plug-in is handed it (`set_credential`) and reads
  nothing itself. A version-1 plug-in still reads its own, and the console says so.
- **Kept per provider**, in `rented.credentials_dir` (default: `provider-credentials` beside the
  database), one file each: with one connection per provider (D133), a rename keeps it.
- **Tested before it is kept**: the provider's account call must accept it. A **replacement**,
  while the pool holds anything at that connection, must also see every instance and volume it
  holds there, or it is another account's and refused (D136); removing a typed-in credential is
  refused there outright.
- **A credential from the environment goes only to the plug-in's own default endpoint.** A
  connection whose settings name an endpoint takes a credential typed in, bound to that endpoint,
  or none — live, at a restart, and after any edit of the file alike: the file is the admin key's
  to write, so an endpoint it names could be anyone's, and the admin key must never steer one of
  the supervisor's secrets there. Test connection of an unsaved account uses only a credential
  typed in, or the plug-in's own variable with no settings. *Accepted:* a `credential_env` can
  name another variable, which is then sent to the provider's own endpoint — a third party the
  admin does not control.
- **A connection whose change could not be applied is not rented through** meanwhile: its hosts
  would otherwise land on a plug-in the file no longer describes.
- **An account's address is fixed once it is added** (D175): a change to the settings its plug-in
  names as deciding where requests go (`endpoint_settings` — Vast's and Verda's `base_url`,
  RunPod's `base_url` and `graphql_url`) is refused for a running connection, holding anything or
  not, however it arrives — the plan and the console, before the file is written; a raw save; a
  rollback; a file edit the supervisor follows, which is not applied. Another address is another
  account: remove the account and add it again. A file edited while the supervisor is stopped is
  read at the start as written, and a credential typed in for the old address is deleted, never
  sent (D130).
- **A connection holding hosts or volumes is not pointed elsewhere**: a change to its settings or
  credential source is refused however it arrives — the plan, a raw save, a rollback — and a file
  edit the supervisor follows is not applied (the running configuration is kept) — another endpoint or
  credential could be another account, where its hosts would read as gone while they bill.
- **Renaming a connection** takes effect at a restart, its records then found by their provider
  (D133); until then the old name's plug-in goes on watching its hosts — never two plug-ins on one
  account.
- **A pool holding nothing** at an enabled connection with no usable credential starts, says so,
  and waits for one; holding something, it does not start (D61).
- **Test connection** reports four steps — the credential (and credit), one search of a single
  row, the instances already under the pool's label (a **warning** for a connection not yet
  saved: they would be swept as strays), the declared capabilities. A saved connection is tested
  with its own settings and credential; a new one with the credential typed, or the environment.

The threat model's asset table, T16 and T26–T29 follow: the credential *passes through the
browser once, typed in*, and is never sent back. Found by the architecture review, and built:
- **The credential is bound to where it is sent.** A change to a connection's endpoint settings
  (a `base_url`) clears a typed-in one; **Test connection** sends a stored
  credential only to the endpoint it was saved with, and fetches no URL it is given.
- **Replacing a credential cannot switch accounts** while the connection holds hosts or volumes,
  where the provider can say which account a key is.
- **Nothing echoes it**: a refused request answers without the submitted value (validation errors
  included), and a test proves it is never logged.
- **The file** lives in an owner-only directory, written atomically without following links,
  checked at start like the pool's other secrets (T19) — on Windows, where permission bits mean
  nothing, by being under the user's profile (D163) — and kept out of configuration versions.
- **A plug-in is handed its credential** rather than reading the environment itself — a versioned
  change to the provider interface (plugin-interfaces.md §1), made before the second provider.
- **Threat-model rows** for the credential in the browser's memory, an endpoint redirect through
  settings, a replacement to another account, and the test call fetching what it is told.

## 6. One choice across providers (D131)

Every rental, shared pool and workloads alike, is chosen among **all enabled connections' offers
by expected cost per worker-hour** over the hours the lease has left. This is the rental-kind
rule of D115 (workloads.md §5), extended to every offer:
- **the price**: a bid plus storage, a spot price, or the fixed all-in price — its storage for the
  disk rented, never below the least the provider bills (`Offer.storage_least_gb`), and for any
  disk it gives on top (`Offer.storage_beside_gb`); a parked host's storage is what a stopped
  machine is billed, where the provider says it differs (`Offer.parked_storage_hourly`);
- **for an interruptible offer, the expected interruptions**: from the machine's own history on its
  connection (for spot, the instance type's in that region), else that connection's prior for
  that kind (`interruption_prior_per_hour` per connection and kind, since providers differ);
- **what the machine serves**: the workers its card runs within the target, from the
  capacity profile or measurement;
- **what it costs to get ready**: the download size over its speed, and its download price —
  once, so it weighs most on a short lease;
- **the machine's own record here** (D69): one that failed to come up or served slowly costs
  more per worker-hour than its price says, one that served fast less.

The score's rough throughput proxy is not weighed: what a card serves comes from its capacity
profile and measured latency. The score still decides what passes the filters, and the market
preview lists offers in the order the pool rents them, each with its expected cost per
worker-hour.

`rented.mode` still says which kinds may be rented at all. A field one provider does not report
(reliability, download speed or price) takes a stated default from the connection's settings, and
the offer carries it in `assumed` (D138): the market marks it (download speed as *≈*), and the
rental's event names what was assumed. RunPod's are `assumed_download_mbps` (1000) and
`assumed_reliability` (0.99); *verified* there means its Secure Cloud.

**Who made an offer's cards is never assumed** (D301, D303). Every offer says the platform its
cards run (`Offer.accelerator`: `cuda` for NVIDIA's, `rocm` for AMD's) from the maker its provider
names — RunPod's catalog row's `manufacturer`, Verda's instance type's `manufacturer`, Vast's
`gpu_arch` — never from a card's name; where the provider names none, the offer says none. Every
search for a machine to rent names the one platform its engine's image runs on (supervisor §6.1),
so an offer of another maker's cards, or of no maker said, is refused whatever the engine. The
search asks the provider too (`OfferQuery.accelerators`, D123's rule): Vast's search is asked for
those makers by `gpu_arch`, so rows the pool would refuse are not returned against its quota;
RunPod's and Verda's plug-ins leave out types of another maker and types of none said; an empty
list asks no provider anything. The pool checks every offer returned again, and the host rented is
of the platform its offer said. What the source filter costs: an offer left out by the provider is
never counted among the rejected, so a row that did not say its maker — or spelled it as the
condition does not — is passed over unseen rather than refused in words (on Vast every row of the
searches checked said it, 192 of 192: decisions, Verified facts). A provider plug-in whose offers
say no `accelerator` rents nothing for any engine until they do.

**Where a machine is, each plug-in says in a country's code or not at all** (D392,
`Offer.country`). It matters only where the policy limits countries (supervisor §6.1): an offer that
says none is then refused, so what a provider cannot say it does not rent.

- **Vast** lists machines: the code its row's `geolocation` ends in. Its search is asked the same
  limit by `geolocation`, so rows the pool would refuse are not returned against its quota.
- **Verda** places a machine in the location asked for: that location's `country_code`, from
  `GET /locations`, kept an hour and read when a machine is asked after too. While it cannot be read every offer says no
  country.
- **RunPod** sells a class of card and chooses the machine itself. Its data centers carry no country
  field, so the country is read from a data center's name in the two forms its names take
  (`US-KS-2`, `EU-RO-1`); another form says none. Where a limit is set, an allow list is asked of the
  catalog by `countryCodes`; a type is offered once for each allowed country it is in stock in; and
  the pod is created with that country's data centers as `dataCenterIds`, which RunPod calls
  preferred. So the pod is then read for the data center it was given: in another country, or not
  said within five reads two seconds apart, it is destroyed and the rental ends as `LandedElsewhere` — as it does where the pod could not be
  destroyed, for the pool to end by its label.
  A type that lists no data center in stock is refused while a limit is set. A kept volume (D139)
  in another country than the offer's is not used for it: the offer is refused.

**AMD's cards are rented for an engine or a container build whose image runs on them** (Ollama,
D309; vLLM, from its own ROCm repository's image, one card a machine, D332; a container
build that says `accelerators: [rocm]`), where the operator's lists leave `rocm`
alone — the pool's, or a profile's own — or name it after another, searched in a pass where the
other found no offer that passes (supervisor §6.1). **A provider says the platforms it rents**
(`ProviderCapabilities.accelerators`: Vast and RunPod `cuda` and `rocm`, Verda `cuda` alone; unsaid,
asked for any): a search for a machine of a platform it rents none of does not call it — no quota
row is spent (D121) — and says so as D317 says a provider not asked for its listings (*X was not
asked: it rents no rocm machines — its plug-in rents cuda machines alone*); where none of those
searched rents the next platform a machine may be searched for on, it is not searched at all.
Nothing else is asked of the provider, and nothing differs by engine: a ROCm container needs
`/dev/kfd` and `/dev/dri`, which RunPod's AMD pods hand it with no flag of the pool's (seen with
Ollama's ROCm image) and Vast's are taken to:
RunPod's search is the same catalog asked for AMD's types (its MI300X and MI350X), and its pod is
created by the same request, the GPU type from the offer, with no CUDA asked; Vast's is asked
`gpu_arch: amd`, a value no row has been seen to carry yet. Verda's plug-in offers no AMD type: it
starts its host container with NVIDIA's runtime (`--gpus all`), which hands it no AMD card (none is
in its catalog today). An offer's `driver_version` is in its
cards' maker's own numbering, and each maker's is judged by its own floor
(`offer_policy.min_driver_version` for NVIDIA's, `min_rocm_driver_version` for AMD's) — never one
maker's number against the other's. RunPod reports no driver, so AMD's floor, where set, refuses
every RunPod AMD offer as not saying one; unset — the default — nothing holds an AMD pod's driver
before the bid, and the engine's check after it (D81) does. An NVIDIA machine's driver RunPod
states by the CUDA its host runs instead (D339): every search for a machine of NVIDIA's
cards whose image needs a driver — an image's `min_driver`, a followed line's, or
`min_driver_version` — asks for the least CUDA an image runs at (`OfferQuery.min_cuda_version`),
the catalog is scoped to it, each offer says the least CUDA free at or above it, a driver floor is
met by that CUDA where it is at or above the floor's (580 at 13.0), and the pod is created held to
the CUDA its offer said (`gpu.minCudaVersion`). A provider that reports each machine's driver does
not read the CUDA asked: its machines are judged by their driver.

**A download speed is the one measured** (D208). An advertised speed has been twenty-five times the
truth, so each rental's download is measured and recorded (`download_measured`), and an offer is
judged by that machine's median measured speed where there is one and the provider's identifier
names one machine (RunPod's names a class of cards), else by its advertised figure scaled down by
the median shortfall measured on that connection (three distinct machines or more, each once, never
above the figure), else as advertised. Only time while bytes move is measured. The offer keeps the advertised figure in
`advertised_download_mbps` and says what the speed used rests on in `download_basis`.

## 7. Console

### 7.1 Provider accounts (on the Providers screen, beside hosted APIs) — built

The accounts are listed on the **Providers** screen, in one list with the hosted model APIs (§10),
under one **Add provider** whose first step offers both kinds; Rented capacity no longer has a tab
of its own for them (S13). **A pool that rents nothing yet** is no dead end (S13, D171): Rented
capacity points to Providers, where the first account is added. **The account is only an
account** (D172): it writes a `rented:` section with `providers` alone, and the pool rents nothing
until renting is set up — on Rented capacity, which until then shows only a **Set up renting**
panel: the disk each machine is rented with and the most one may cost an hour, all-in
(`offer_policy.min_disk_gb`, `max_all_in_hourly`, D108), the engine rented machines run, and the
models they are rented for — only models that engine has a build of are offered, and each other is
listed with why (no build for it, or something the engine cannot serve). Saving it is a loosening,
typed again. Until both ceilings are set no lease that may rent opens. **The first account is in use
at once** (D173): the supervisor builds the renting machinery as the file gains its `rented`
section, as it does at a start, so the account is listed as soon as it is saved. Where that cannot
happen — a plug-in that fails to build, records it cannot claim — the pool runs on as it was, the
event `renting_refused` and `problem` on `GET /pool/providers` and `GET /pool/renting` say why, and
the next change to the file or the next start tries again. `POST /pool/providers` still takes `first` (both ceilings,
the engine, the models) to do both in one request.

A summary across accounts (how many, how many searching, hosts held, burn) with **Add provider**
and **Check every account**, then a card per connection, every card laid out alike so two read
side by side — the provider's **icon** beside its name, at the size of the text (its plug-in's own SVG; else the
provider's own mark, carried with the console in `provider-icons.js` by plug-in type and hosted preset;
else a lettermark in a circle — nothing is loaded from another site, D276), its name and connection, and one status badge, the most pressing
first (*needs a credential*, *credential refused*, *cannot be reached*, *off*, *search quota
used up*, *searches failing*, *searching*):
- its type, and what it can do: on demand; interruptible, by bid or spot price; park; dead-man
  timer; interruption notice; reports charges;
- a **Keep models between hosts** checkbox (D139), with its cost per GB-month and how many model
  volumes it holds now. Where the provider cannot do it the box is greyed, and its tooltip says
  why in the provider's terms — for Vast: *“Vast keeps a volume on one machine only. It would help
  only when that same machine is free again, which is rare, and it is billed the whole time.”*;
  for a provider with no volumes: *“This provider keeps no storage between hosts.”*;
- its credential's state and the credit left;
- **its balance** (§12): provider-reported, typed or unknown, as of when, counted down by what the
  pool spent there since, with **Type it** / **Change**; and, where the account would not cover an
  hour of what the pool would run there, *not renting* with why;
- the day's search use against its quota;
- what is rented on it and burning;
- **Test connection**, **Edit**, **Disable/Enable**.

**Add provider**, in this order:
1. Choose a type, from the installed plug-ins with their capabilities.
2. Name the connection.
3. Enter the credential (§5).
4. **Test connection.** Each step shows passed or failed, with the provider's error:
   - the credential is accepted, and the credit left;
   - one search of a single row;
   - any instances already carrying the pool's label;
   - the declared capabilities.
5. **Save.** The usual validate → plan → apply, with the plan saying what changes ("searches
   will now also ask runpod; no host affected").

Another package's plug-in is listed by its name and package, and loaded only once chosen
(D134, T14). A credential is typed only into a dialog; every field it was typed into is emptied as
the dialog closes, however it closes.

Not built yet: one connection's own page — its status history, its hosts and spend, and its slice
of the decision log.

### 7.2 The market, across providers (Rented capacity → Finding machines) — built

- **Choosing what to search.** A chip per enabled connection and per kind (on demand, interruptible) narrows
  the search. A search still happens only when **Search the market** is pressed (D120).
- **A line per connection**: rows returned, rows that pass, its quota use, or why it was not
  asked or failed. A connection whose capabilities sell none of the listings the search is for
  is not asked (D317): its line says so — what it sells, and the `rented.mode` or kinds that
  would ask it — and with one connection, where there is no table of lines, the same stands above
  the offers.
- **One table of offers.**
  - Each row shows its connection, hardware, kind, price, all-in, download and reliability.
    A value a connection does not report shows as "—" with the default used.
  - **"Would rent"** marks the row the §6 rule picks, across connections.
  - **Rent** on a row rents that offer from that connection.
- **Rejections by reason**, with a column per connection.
- **What the providers were asked for only** names the cards' platform (*cuda cards only*, D303);
  an offer of another maker's cards a provider returned anyway is counted under `accelerator`.
  Where no platform is left to search for — a list of `accelerators` sent with a preview request
  (`POST /pool/market/preview`; this form carries none) that leaves out the one the next machine
  is searched for on; the same list in the file is refused when it loads — no provider is asked,
  searched or not, and the reason stands in place of the offers. Where the next machine may be
  of more than one platform, each is listed in the order searched — searched or not, what it saw
  and passed, and why — and the offers shown are the last searched's (`platform`).
- **The offer policy stays one, pool-wide**, and is edited beside the market as now; a profile
  narrows its own machines' platforms only (`rented.profile_accelerators`).

### 7.3 Elsewhere

- **Rented hosts.** A connection column, burn per connection, and Prepare a host from the best
  across connections or a chosen one.
- **Overview.** Hosts and burn per connection. **Release all rented** releases on every
  connection.
- **Workloads and provisioning grants.** An optional "providers allowed", all enabled by
  default; the plan names the first host's connection.
- **Leases.** Estimated and reported spend per connection.
- **Decisions.** A filter by connection.

## 8. Control API

| Endpoint | Purpose |
|---|---|
| `GET /pool/providers` | Every connection: type, enabled, capabilities, icon, credential state (never its value), credit, quota use, hosts and burn; and the installed plug-ins (`fresh=true` asks each account now). Where the pool has a `rented` section, `pool_ssh_key`: `path` (`rented.ssh_key`), `problem` (what keeps it from reaching a machine, or null) `needed_by` and `needed_by_off` (the enabled and the turned-off connections whose plug-in declares `needs_pool_ssh_key`) — never the key (D210) |
| `GET /pool/providers/plugins/{type}` | Load the plug-in an operator chose on Add provider, and how it presents itself |
| `GET /pool/renting` | Whether renting is set up and what it lacks; the current ceilings, engine and models; for each rented engine, which of the pool's models it has a build of and why each other is left out (D172) |
| `POST /pool/renting/setup` | Set up renting: `min_disk_gb`, `max_all_in_hourly`, `engine` (vllm, ollama), `models` (where hosts declare their models), and optionally `max_download_per_gb` (the console proposes $0.01: unset, a provider's per-GB download charge is paid whatever it is); `plan_only`; typed again (D172) |
| `POST /pool/providers/test` | Test an unsaved connection, credential included; saves nothing |
| `POST /pool/providers`, `PATCH /pool/providers/{name}` | Add or change a connection through validate → plan → apply; enabling is retyped like any loosening |
| `PUT /pool/providers/{name}/credential`, `DELETE …/credential` | Set or replace, or remove, the credential; answers with its state only |
| `DELETE /pool/providers/{name}` | Remove; refused while it holds a host, a parked disk or a volume |
| `GET /pool/balances`, `POST /pool/balances/read`, `PUT`/`DELETE /pool/balances/{hosted\|rented}/{id}` | Every account's balance; ask the providers that state one now; type or clear one (§12, D188) |
| `GET /pool/hosted`, `POST /pool/hosted/test`, `POST /pool/hosted`, `PATCH`/`DELETE /pool/hosted/{id}`, `PUT`/`DELETE /pool/hosted/{id}/credential`, `PATCH /pool/hosted-budget` | Hosted model APIs (§10) |
| `GET /pool/market/preview` | Gains `providers=` to narrow the search; each row carries its connection |

## 10. Hosted model APIs on the console (S13, D171)

A hosted model API (D164) is added, changed and removed on the **Providers** screen, in one list
with the rented accounts, and what is saved is what an operator would write by hand: a `kind:
hosted` host and catalog builds.

- **Choosing one.** **Add provider** lists both kinds on its first step — *Rent GPU machines*,
  paid by the hour, and *Hosted model APIs*, paid per token; choosing one of either goes on with
  that kind's steps. Among the hosted: a short list of known APIs — each only an address, a
  format and words saying where its key comes from (`hosted_presets.py`; Google Gemini through
  its own API, apps asking in OpenAI's format, D231 (D223 had it through its OpenAI-compatible API),
  and OpenAI shown as ChatGPT's, D223), and where its provider serves one
  of the pool's paths elsewhere, that path (OpenRouter's pictures at `/images`, D224 (4)), read back
  from the saved address — and *another OpenAI-format API* and *another Anthropic-format API* with
  an address of the operator's. The address is https, or http on the pool's own machine only.
- **The key.** Typed into a dialog, sent once (§5's transport rules), **tested against the
  provider's `/models`** — which spends nothing — and kept by the supervisor in
  `<credentials_dir>/hosted/<host id>.json`, owner-only, with the server it was saved for (its scheme, host and port, D232).
  It is used in one order: the host's `bearer_env` (or `basic_env`) when the file names one; else
  the typed key, **only while the host's `base_url` is on the server it was saved for** — the same
  scheme, host and port (D232; D171 bound it to the whole address); else none, and
  the host waits for one ("needs a key"). The supervisor writes it; **both processes read it** —
  the router sends the requests — so a new or removed key takes effect without a restart: the
  supervisor builds the host's client again as it saves or removes the key, and the router at each
  read of the host table, comparing the key its client holds with the store (never with an
  earlier look at the store, which a key saved during a reload can make out of date). Never in the file, an answer, a log, an
  event or the database. An unsaved address is tested only with a key typed for it.
- **Its models.** After the test, each id the provider offers can be ticked, given the name apps
  ask for (the id by default) and its price per million tokens — `input`, `cached_input`,
  `output`, and for Anthropic's format `cache_write` (D170). **The prices are the provider's, and
  are proposed, not typed** (D176): from the provider's own `/models` where it says them
  (OpenRouter, Together AI), else from its own pricing page where its preset names one the pool
  can read (Ollama's cloud: its table of model, input, cached input and output; the peak row, an id
  matched by itself or its name before the tag, read only with exactly those headings), else from
  the public price list at `pool.price_list_url` — LiteLLM's
  community-kept model cost map by default, fetched when models are listed, kept six hours, refused
  past 32 MB, matched by the preset's provider and its `mode` (`chat`, or a picture, speech or
  realtime mode, S21) — else typed. Each proposed price
  is shown with where it came from and is saved only as the operator leaves it; a number that is
  not a finite dollar amount under $10,000 per million tokens is dropped, never guessed at. Or the
  operator ticks **paid by plan** — for a provider sold as a subscription with its own limit — and
  each model is saved as `price: {plan: true}`. The picker lists one line per model — its id, what it does,
  its listed price — grouped by what it does, with a filter; ticking one opens its panel. **What
  each model does** — chat, embeddings, pictures, speech, live voice, transcription, ranking (S21,
  D224, D230) — is ticked there, as many as it does: filled as saved, else from the list's `mode`
  (`chat` and `responses` as chat alone, `embedding`, `image_generation` or `image_edit`,
  `audio_speech`, `realtime`, `audio_transcription`, `rerank`), else chat and embeddings; and the fields shown are every ticked kind's, each figure
  once — those its kinds are held at (D225): a picture model's `per_image` — its dearest picture,
  which the list gives for some models and the operator for the rest — with `per_image_in`, `input`,
  `image_input` and `image_output`; a voice's `per_million_characters` or `per_second`; a live
  session's text and audio prices in and out. A save writes what was ticked, nothing where it is
  chat and embeddings (what a build that says nothing serves). The fields are labelled as the provider's
  prices: budgets are each app's, on its workload (D165), and the pool's, below. Each becomes a catalog build
  `{tag, engine, requires: [hosted:<id>], price}` and the host gains the capability
  `hosted:<id>`, so a model id two providers offer is sent and priced as each says; the name
  joins the model set. A name offered by two APIs is one catalog entry with a build for each.
- **Its card**: status (*serving*, *needs a key*, *key saved for another server*, *key refused*,
  *out of money* with **Money is back**, *cannot be reached*, *out of service*), address, the
  key's source and when it was set, requests at once, spend today and this month, its balance
  (§12), its models and prices. **Test**, **Type in / Replace key** (and **Remove key**), **Settings** (requests at once,
  1–1000, in effect at once; for Anthropic's format whether prompts are cached), **Models and prices** (the same
  picker; unticking removes the build, and an entry left with none leaves the catalog and the
  model set), **Take out of service / Return**, **Remove** (typed again; removes its builds and its
  key).
- **The hosted budget** — `pool.bursts.hosted`: wait for a machine, dollars per request, day and
  month, and the share of a limit at which an event is recorded (`alert_at`, D375) —
  is set from the same screen's endpoint (`PATCH /pool/hosted-budget`).
- **What it does not do**: ship prices, or price anything the operator has not saved (D164, D176);
  change a host's address (a different address is another host, added anew); edit a build written
  by hand without a pin (shown, left alone).

## 11. Trained models on rented machines (S15, S16, D179–D185)

- **An ONNX build** rents as any build does, with `rented.engine: onnx`: the machine starts from a
  plain Python image (`python:3.12.16-slim-bookworm` by default, pinned), its agent is installed
  with `--install-engines` and told `latest`, installs ONNX Runtime for the card it finds from the
  locked set it carries — on an AMD card its ROCm set, with AMD's MIGraphX provider (D336), and takes each build from the hub or from the pool through the machine's
  tunnel (D182). The pool installs the agent before the engine answers — only the agent can start
  it — asks it to hold nothing until the runtime it installs runs, releasing the machine at once
  if that install fails (D304, supervisor §8), and reads what the server loaded from the agent, as
  for whisper.cpp.
- **A `pytorch` build** (D300, D301) rents the same way from the same plain Python image, by default:
  its agent is installed with `--install-engines` and `--models-path /opt/gpm/models` — the disk the
  machine was sized for, a provider's kept volume where it has one — told `latest`, and installs
  PyTorch's locked CUDA 13 set from PyPI (about 3.2 GB) — on a machine searched for on AMD's cards,
  its ROCm set, from PyPI and PyTorch's ROCm index (D335) — before it fetches the builds — on RunPod's
  container disk. The pool tells the provider what of the disk lies outside the models directory
  (`InstanceSpec.outside_models_gb`, D313): an install the agent makes there and the
  free disk it keeps there (23 GB for PyTorch's: its installer's 12.9 GB and the agent's 10 GB
  floor), and the models of an engine that keeps them in a store of its own, which on RunPod lies
  on the container disk too (Ollama's, ONNX Runtime's, with its install). RunPod's container disk
  is never below `container_disk_gb` (20 GB) nor below that part and 2 GB of room for the image,
  the total raised rather than that disk shrunk. For every engine, RunPod's kept volume, at
  `volume_path` — which must be where the pool's models directory is, never an engine's own store —
  is the disk asked for less that part, never below
  10 GB, and the container disk is given on top of it — for an engine whose models all lie outside
  (Ollama's, ONNX Runtime's, a container build whose weights are in its image), no volume at all,
  since nothing would land on one (D365); an offer is priced with both (`Offer.storage_least_gb`,
  `Offer.storage_beside_gb`, the latter never below 12 GB, so a disk all outside is never priced
  below its bill; `Offer.priced_for` applies them), never below the storage billed — and a stopped
  pod by its volume alone at the stopped rate
  (`Offer.parked_storage_hourly`), what a parked host is counted to spend. The machine is
  searched for with one NVIDIA card (`cuda`), at CUDA 13 and the card's compute capability
  (supervisor §6.1), which each provider says its own way. Every offer says the platform its cards
  run (`Offer.accelerator`: `cuda`, `rocm`) from who made them — RunPod's catalog row's
  `manufacturer`, Verda's instance type's `manufacturer`, Vast's `gpu_arch`; the fake provider's
  offers say `cuda` — and an offer that says no maker is refused, for these builds as for every
  engine's (§6, D303). **Vast** reports each machine's driver, which the pool judges, and
  its card's capability and memory, which its search is asked for (`compute_cap`, `cpu_ram`,
  `num_gpus`); **RunPod** reports no driver, so a search at a least CUDA scopes its catalog to it
  (`minCudaVersion`), keeps a GPU type only where it is NVIDIA's and one of its `cudaVersions` at
  or above it is in stock — a type that lists none, as the catalog's AMD and `unknown` rows do, is
  never offered at a CUDA, whatever its stock was scoped to — says the least in the offer
  (`cuda_version`), and creates the pod held to it (`gpu.minCudaVersion`, from
  `InstanceSpec.min_cuda_version`, the CUDA the offer said, D339). A clip's floor on the machine's own memory is held the same
  way: the catalog asked per card (`minRamPerGpu`), the offer saying the least the pod would get
  (`ram_gb`), the pod created held to it (`gpu.minRamPerGpu`, from `InstanceSpec.min_ram_gb`); with
  no floor, a RunPod offer says no memory. Its catalog says no card's compute capability either: the
  plug-in reads it from NVIDIA's published table by the GPU type's id, a slice's its card's, and a
  type not in the table has none — not offered where a capability is asked, and refused by the pool
  if it were. A type the catalog names as a slice of a card (` MIG ` and its profile) says so
  (`Offer.card_slice`) and is left out of a whole-card search, as these builds' is. A provider
  whose offers say neither a
  driver nor a CUDA version — Verda's, whose machines boot an image of its own choosing — has every
  offer refused for these builds, in the same words each search.
- **A container build** rents with `rented.engine: container` and its one model in `rented.models`
  (D183): the machine is the build's image, started by the build's `start` (an argument list) after
  the dead-man timer, on the build's `port`; no agent is put on it, and it is ready when
  `GET /health` answers, `GET /v1/models` lists a model and, where the build gives an `example`,
  one `/v1/predict` with it answers (D331). A plug-in's status words that say the
  machine's Docker was refused the image (a manifest unknown, pull access denied, no linux/amd64
  manifest) end the machine and remember the image as failed (supervisor §8); a plug-in that
  relays no such words leaves it to the start-up limit. `rented.image`, `engine_start`, `engine_port` and `engine_options` are
  refused beside it. A **private image**'s registry login — saved by registry in the supervisor's
  credential store — goes only into the create call of a plug-in declaring
  `capabilities.private_images` (`registry_login=`); an offer from any other is refused for that
  image. Vast takes it as `image_login`; RunPod keeps it as a registry credential, saved once per
  login under a random name and named on each pod. A provider's error text is scrubbed of the
  password before it is recorded; an unreadable store stops renting. On a marketplace the machine's
  own Docker pulls, so the login should be a pull-only token. A build that names `weights` (D208) is
  rented the same way, its image without them: the agent is installed first (`--in-place`) and
  fetches them, and the start-up script starts the server once they are complete, with
  `GPM_WEIGHTS` naming them.
- **A hub file's read-only token** (D184): on a machine one of whose builds its agent fetches from a
  gated or private repository, or one the hub never said of (D395, supervisor §6), the supervisor's read-only token (never the write token) is copied over the SSH session
  that installs the agent, as an owner-only file read into the agent's environment as `HF_TOKEN`
  (and the hub it was checked against as `HF_ENDPOINT`).
  It is never in the instance spec, which carries nothing secret; where it went, and for which
  repository, is an event — and so is that a machine was given none.
- Leases, caps and the dead-man timer are unchanged.

## 12. What is left in each account (D188)

Every account the pool spends through — a hosted API (`hosted:<host id>`), a rented account
(`rented:<connection>`) — has a **balance**, always said with its source and its moment:

- **provider-reported** — read from the provider's own API, where its reference states one:
  - a hosted preset names the address and how its answer reads (`hosted_presets.py`
    `balance_url`, `balance_format`): OpenRouter `GET /api/v1/credits`, `total_credits` less
    `total_usage` (answered only to a management key: with an ordinary one the card says so and the
    balance is typed); DeepSeek `GET /user/balance`, the `USD` entry's `total_balance`. Only a host
    at exactly the preset's address is read; the address is on the same scheme, host and port as
    the host's `base_url`, and is sent the host's own key — its own provider, nothing else;
  - a rented plug-in declares `capabilities.reports_balance` when `account()`'s
    `credit_remaining` is the account's balance in dollars as its API documents it (RunPod,
    Verda). A figure from a plug-in that does not declare it is shown as credit, never acted on —
    Vast's, until a live check confirms what its `credit` is;
- **typed** — what the operator types on the card ("$64 as of now"), for a provider whose API says
  none (Anthropic, Ollama's cloud, any other) or where they know better;
- **unknown**.

The supervisor reads every 15 minutes, in the background so a slow provider never holds a pass,
and when the operator asks (**Check every account**, `POST /pool/balances/read`), at most once a
minute per account — never the router, never on a request's way. A failed read keeps the last
figure and says why in the pool's own words; a figure in another currency is no balance. What is
kept (`provider_balances`) is the number, its moment and those words.

**The countdown.** A typed figure stands until the operator clears it: while one is set, the
provider's reading is shown beside it and not acted on; clearing it returns to the provider's. The
one in force is counted down by the pool's
own records since its moment — a hosted API's answers' costs from the request log; a rented
account's hosts' and volumes' running estimates from the spend ledger — every 30 seconds (a page is served the last count), and
shown as *about $63.20 left — $64.00 set on 8 Nov, less $0.80 spent here since*. It is an
estimate: another user of the same key or account is not counted, and a top-up is not seen until
it is typed again or read.

**At $0.** A hosted API whose balance is at or below $0 is taken out of routing through the
out-of-money state it already has (D164): the supervisor writes `balance_out` and its moment in
the host table, never through the routine publish; the router reads it with the table and treats
it as its provider's refusal, until the supervisor clears it (a balance above $0 again) or the
operator's word is newer. **Money is back** clears a typed balance at $0 (or asks the provider
again for a reported one), and a new balance typed above $0 is the operator's word too. A refusal
the provider itself gave stays until the operator's word, as before.

**A rented account** rents nothing new once its balance would not cover an hour of everything the
pool would run there with the machine in question — no new rental, no parked host restarted, no
outbid host won back (it stopped when outbid; its re-bid is new spending) — said in a `rent_refused`
event at most every 15 minutes per account and on its card. An account that would not cover even
what runs there is not searched, nor is the market asked to restart a parked host there.
**Machines already running are never stopped for it**: a running spot host whose price moves is held
to its ceilings, the burn cap and its lease as before — never to the balance.

**One account, one balance.** Removing a hosted API or a rented connection removes its balance; a
hosted API whose address, format or key changes, or a connection whose plug-in, settings or
credential source changes, is taken for another account under the same name and starts with
nothing known.

## 9. Build order

Each step ships on its own and keeps a single-provider pool working as it does today.
1. The connections' configuration shape, and the connection's name on every record.
2. Interruptible offers priced by bid or spot (§2), and a supervisor with several connections, tested against
   **fake providers** with different capabilities: one that takes bids; one that offers spot at a
   price it changes, with an interruption notice; and one fixed-price only that cannot park.
3. Credentials typed in once (§5), and the Providers screen. **Built** (0.31.0).
4. The market across providers, then the connection columns everywhere else. **Built** (0.32.0).
5. The second real provider plug-in, **RunPod** (on demand, with park), built on its v2 API and
   checked live on the smallest case with the owner's go-ahead. **Plug-in built (D138)**; checked live
   2026-10-07 on one pod: it offers no spot; its pod-scoped key ends its own pod, so its hosts get the
   dead-man timer; and the plug-in's start-up brings up the SSH daemon RunPod does not. Then end to end
   through a scratch pool: two hosts rented, prepared, served and released, a model volume filled and
   copied from (D139).
6. More providers, in the owner's order (D140): **Verda**, then **Shadeform**, then **Lambda Cloud**.
   **Verda's plug-in built** (D140), not yet checked live: spot at the provider's price and on demand,
   GPU virtual machines whose start-up script runs the engine image as the one container that is the
   host, with only its SSH daemon published; no dead-man timer, so short leases only; never parked;
   no model volumes yet.
