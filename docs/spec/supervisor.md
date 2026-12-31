# Specification — The Supervisor: Processes, Leases, Money, Rented Hosts

> Reasons for each rule are in [../decisions.md](../decisions.md) (D7, D14, D18–D21, D24).
> Items marked *post-v1* are specified here so the shape is known; v1 scope is in
> [../roadmap.md](../roadmap.md).

## 1. Process layout

The pool is **two processes**, because its halves have opposite needs.

| | Router | Supervisor |
|---|---|---|
| Job | In the path of every request | Rents, bids, tunnels, probes, recovers, tears down |
| Must | Never stall — its latency is the app's latency | Do slow, blocking, failure-prone work |
| Serves | The app-facing engine endpoint | The control API and the console |
| If it dies | Apps get transport errors; the SDK retries | **Routing continues** on the last published host table; local and fixed hosts are unaffected; rented hosts serve until they actually fail |

They share one **SQLite database (WAL mode)** and never call each other. The supervisor publishes
the host table, leases and decisions; the router reads the table and writes the request log and
per-host counters, which is how the supervisor learns about idleness and corrupt output. One
command starts both; each can be restarted alone. Exactly one supervisor runs per pool, enforced
by a lock. Its heartbeat is refreshed at the top of every loop — so a pass that fails cannot let
the lock go stale under a live supervisor — and a supervisor that finds the lock is no longer
its own stops rather than act beside the one that took it (D78). Configuration stays a human-editable file; state is the database. Key files, any
configuration that references secrets, and the database are created owner-readable only, and
the pool refuses to start if they are group- or world-readable.

**On Windows** (D163) the same two processes run, under an embeddable Python as under `pythonw`.
The router starts the supervisor, and the supervisor the forwarder, with the interpreter and import
path it runs with itself, so a Python whose path was set as it ran — packages installed with `pip
--target`, which `PYTHONPATH` cannot reach there — starts a child that can import the pool. With no
console to share, the supervisor writes to `gpm-supervisor.log` beside the database, and its last
lines are said with its exit. Whether a process is alive is asked of Windows itself, and its
command line read from Windows' record of it; the supervisor takes no signal handlers there, the
router ending it outright. The key files and credentials must lie under the user's profile, where
Windows keeps them the user's alone, since their permission bits mean nothing there.

**A host whose agent fails** (D163) says why for as long as it fails: its `last_error` is the
agent's own reason, with how often it has tried and when it tries next, until the host is ready,
when it is cleared — the same in `GET /pool/status`. A configured host serving its other models is
ready (D277): the failure is said on that model, in the status's `models_not_ready`, never as the
host's `last_error`. The decision log says the failure once when it
begins or what it says changes, again at its 5th, 10th, 20th, 30th and 50th attempt and every 25th
after (`agent_model_still_failing`), and once when it works again (`agent_model_recovered`). A
build the machine's memory cannot take now (D215: the `pytorch` server's `does_not_fit`, with its
numbers) begins as `agent_model_does_not_fit` rather than `agent_model_failed`. The pool asks the
agent on every pass; the agent's own backoff decides when an attempt is made.

**A supervisor that stops** on its own is started again by the router that started it (`gpm
serve`): after 5 seconds, then twice as long after each stop in a row, up to 5 minutes, and back to
5 seconds once one has run 10 minutes; each stop is logged with its exit code and, without a
console, its last words (D163). `GET /pool/status` says whether a supervisor is there — from the
heartbeat it writes to its lock — however it was started. **It stops with that router**: on a stop
signal the router stops it before exiting (it is not left running, holding the pool's lock), and a
router that is killed outright, running no shutdown of its own, is noticed by its supervisor within
seconds (`--exit-with`, the router's process id), which then stops itself. A supervisor started on
its own (`gpm supervise`) has no such tie.

### 1.1 What is running is a release, not a tree (D79)

A pool that spends money runs a **tagged release**: `deploy/gpm-deploy <tag>` builds one from
`git archive` of that tag into its own directory with its own virtual environment, installed
non-editable, and `current` is a symlink swapped in one step once the build has proved it can
name its own tag and pack its agent. Rolling back is activating the previous tag, which is
still on disk. The packed agent a rented host receives comes from that same install, so the
agent on a host always matches the release that put it there.

`gpm --version` says which release this is — or says plainly that it is a development tree,
where every edit changes the running pool. Three separate live failures came from that state
and none of them announced itself.

### 1.1 Stopping is explicit — exiting destroys nothing

| What happened | Command | Rented hosts |
|---|---|---|
| Operator is finished | `gpm stop --release` | Drained, destroyed, verified |
| Restart for a configuration or code change | `gpm restart` / `gpm stop` | **Kept**, re-adopted on start |
| Crash, power loss, machine asleep | — nothing runs | The on-host dead-man timer (§7), then lease expiry, then the orphan sweep at next start |

There is no release-on-exit. It cannot be made reliable — a crash runs no exit code — and when
it does run it is usually wrong.

### 1.1 The forwarder: SSH forwards that outlive the supervisor (D110)

With `forwarder.enabled`, a third process — **`gpm forwarder`** — keeps the pool's SSH forwards,
so a supervisor restart cuts nothing in flight. It never talks to the supervisor: the supervisor
writes each forward it wants to the `forwards` table (the forward's fields and a local port fixed
for the host's life) and removes the row when the host is released; the forwarder runs one
`ssh -N -L` per row, restarts a dropped one with a back-off, closes one whose row is gone, and
writes back how each is doing. A supervisor that is only shutting down leaves its rows, and the
next finds each forward still up on the same port — the port the router has been dialling all
along. An adopted host whose forward survived keeps `ready`, and the pass's probe re-checks it as
it re-checks every host every pass (§1.2, D50).

| `forwarder.on_restart` | A restart of the forwarder itself |
|---|---|
| `reattach` (default) | Each `ssh` runs in a session of its own and outlives the forwarder; the next takes back each one that is still exactly the recorded process — its pid, its command line, its port answering — so nothing is cut |
| `close` | The forwards end with the forwarder and the next opens them afresh; one left by a `reattach` run is ended, not taken back |

With `forwarder.start_automatically` (default), the supervisor starts the forwarder, detached,
whenever none is running. A deploy restarts the supervisor and the router; the forwarder only
when its own code changed. What no mode can save is an answer in flight when an `ssh` itself dies
— a dropped link, a host rebooting; that is buffered delivery's case (D62).

### 1.2 Source of truth

**The provider is the source of truth for what exists; the database is the source of truth for
what was intended.** On start the supervisor lists the provider's instances carrying this
pool's label first, then adopts those it intended and sweeps those it did not. A crash can
never leave a billing host that nothing knows about.

**An unanswered question is not the answer "nothing" (D61).** If the provider cannot be asked at
start-up, every rented host's record is kept exactly as found; adoption is retried on each pass,
and until it succeeds nothing is swept, rented or pruned. If rented capacity is configured and
the provider refuses the credential, or the process has none, the supervisor does not start: it
could neither adopt its hosts nor verify a destroy, and says what to set instead.

## 2. Leases — the only thing that can spend

```
gpm lease open --workers 12 --max-hours 8 --max-spend 5.00 --allow-rent
                # optional, tighten only:  --max-all-in-hourly 0.40
```

A lease is the unit of demand and of spending authority: wanted workers, a time limit, a dollar
limit. A lease belongs to a workload ([workloads.md](workloads.md), D115): one opened this way
belongs to the shared workload; `gpm workload create` opens one bound to the workload it makes. The models are the pool's own set. `--allow-rent` is what permits money to be spent;
without it the lease is served by local and fixed hosts only. **A lease that can rent must carry
a dollar cap.** Inside an open lease the supervisor may bid, recover and replace unattended;
with no lease, or a lease exhausted, rented hosts are drained and released. Right before a provider is
asked for a machine the lease is read again: one closed since the rental began rents nothing (D396). A lease may tighten
the pool's configured limits, never loosen them. An abandoned lease expires by its time limit.

**A rented host is watched while it comes up** (D54). `teardown.max_starting_minutes`: its
engine has never answered — stuck scheduling or starting — so it is ended early rather than
billed for the whole preparing window. `teardown.min_pull_mbps` over `slow_pull_grace_s`: its
download is far below what the offer advertised — over the engine's API or through the host's agent
alike (D208), a wait the hub's rate limit asked for (`hub_busy`, D395) not counted (`max_preparing_minutes` still counts it, §8). `teardown.max_pull_retrying_minutes` (D209): its provider reports the image download
retrying with no layer finishing (Docker's `Retrying in N seconds`, as Vast relays it), so it is
given up with the provider's words (`image_pull_stuck`) rather than left to the start limit. A container build's image its provider could not pull for a reason that is the image's — Docker's `manifest unknown`, `manifest for … not found`, `pull access denied`, `repository does not exist`, `requested access to the resource is denied`, `unauthorized: authentication required` or `no matching manifest for linux/amd64`, in the words the provider relays while the host starts — gives the host up at once, its machine not avoided, and the image is remembered (§8, *An image that failed*; D331). Only the provider's status is read so: a machine's own boot output is never acted on (D78). Each rental's download speed is measured and recorded once (`download_measured`), and
read back as the machine's history. Either way, and on a download that fails for
good, the **machine** is skipped for `avoid_failed_machine_minutes`, or the best-ranked offer —
the machine that just failed — is simply rented again.

**An open lease can be changed while it runs** (D49): tightened freely, or **raised** — more
hours for a host worth keeping, more dollars to pay for them, more workers — with the raise
confirmed by typing the new value again, as loosening is everywhere else. Extending the hours
also pushes out the hold on a host prepared under that lease, so the lease cannot outlive the
host it was extended for. A lease still cannot loosen a pool-level ceiling, and a closed lease
is never reopened: open a new one.

## 3. Control loop

Every pass (default 15 s):

1. **Observe** — list provider instances; probe every host (health, models resident); read
   provider status so "outbid" is told apart from "connection dropped"; read provider-reported
   charges.
2. **Update host states** ([hosts-routing-capacity.md](hosts-routing-capacity.md) §1.4).
3. **Compare** lease demand with ready and pending capacity.
4. **Act**, in strict order: release what should not exist → recover what is broken → acquire
   what is missing. Acquisition is refused when any cap would be crossed.
5. **Record** every decision as an event **with the numbers that produced it**.

`gpm plan` prints what the supervisor would do and spends nothing.

### 3.1 Upgrading an engine the agent installed (S9, D153)

For a configured host whose agent installs its engine (`engine.install.allowed` in its facts), the
pass sends the host's `engine_version` — `latest` unless pinned — with each agent call, and the
agent stages a newer version while the host serves; each version staged, and each error the agent
reports, is an event once. The target is the staged version on `latest`; with a pinned version it
is that version alone, once the agent has it on disk (staged or kept as the previous one) — a pin
both holds a host back and brings it back, and *Roll back* is refused on a pinned host.

When there is a target, the pass waits for the host to have nothing in flight and to have started
no request for `pool.engine_upgrade_idle_s` (600 s) — counted from the supervisor's start when the
router has seen none — or for an operator's *Upgrade now*; then it takes the host out of routing
(`preparing`: *upgrading Ollama 0.40.11 → 0.40.12*), waits for its requests in flight to end, up to
`pool.engine_upgrade_drain_s` (300 s; after that it puts the host back and tries at the next quiet
moment), and asks the agent to switch — a switch the agent carries out in the background, so the
pass never waits on it. The switch is waited on for as long as the agent says one switch of its
engine may take (`switch_bound_s` in `engine.install`) and a minute more — at least five minutes,
at most four hours, and five minutes where the agent does not say: a vLLM loads for many minutes,
an Ollama for seconds. Within `pool.engine_upgrade_check_s` (600 s) the engine must answer and the
host hold what it held before of its own model set — its resident set when pinned, the models on
its disk when on demand; a model loaded by hand is not counted. Otherwise the version is recorded
as one this host does not take again (a newer release is tried as usual), and the host stays out of
routing while the pass asks the agent for the previous version, again on each pass, until it runs —
or, after the same wait as a switch, says it could not be brought back.

**A build waiting for the target** (D367). Where the agent says in
`engine.install.needed` that builds the host holds wait for the target — the version running cannot
serve them and the target can (host-agent.md §2.3) — the pass does not wait for the idle period:
it starts as soon as the host has nothing in flight, the event naming those builds. Everything else
above stands — the drain, the switch's wait, the check and the rollback, one host at a time, the
pin, and a version this host does not take again. Meanwhile the agent reports those builds not on
disk with its words (`waiting`), which the pass publishes in the hosts table for the router's `503`
(app-contract.md, *Status codes an app will see*) and says in the host's status (`waiting`) and its event.

One host upgrades at a time, except where an operator asked. A host that leaves the pool, is taken
out of service or loses its agent drops what was in progress for it; one whose agent stops
answering about its versions ends a drain at once and any later step once its window passes, so a
host that serves is never kept out of routing for good. An operator's ask while one is pending or
an upgrade is running is refused. What is in progress is held in the supervisor's memory: a restart
mid-upgrade leaves the version that runs unchecked, and the host is then judged as any other —
ready when it holds its model set — with *Roll back* from the console. Every step is an event:
staged, draining, switching, switched, upgraded, rolling back, rolled back, put off, abandoned.
What the pass holds of a host's versions — refused, staged, asked for, in progress — is of one
engine: when the agent reports another (an `auto` host whose agent chose again, D161), it is
forgotten, and an upgrade in progress is given up and said so. A host whose engine the pool cannot
say — `auto` with no choice, or a choice that differs from the engine configured — is left out of
the pass, and its agent is told no version.

### 3.2 Engines on configured hosts: starting once on disk, and `auto` (S10, D160, D161)

**Starting an engine its owner installed** (D160). For a configured host whose agent has a restart
command — a vLLM its owner installed, started by the owner's script running `gpm-agent vllm-start`
— the pass asks the agent to restart the engine once every model the host holds is on disk and
waiting for a start (`awaiting_restart` in its facts), the host is in service and was not found
serving its set by this pass's probe, and nothing is in flight on it: once per set on disk. The
pool's settings go with the request only where the owner set an `engine_env_file`
(`allows.engine_settings`); otherwise it is a plain restart. A start refused, or whose command
exited other than 0, is an event in the agent's words and asked again after the retry interval (120
s), as for a host it rents (§8, D97); one whose outcome is not known — the engine not answering
yet, another restart under way there (`409 restart_in_progress`), or no answer within the pool's
wait — is asked again only after 30 minutes, and only if the models still wait. The pool's start
and an operator's restart take turns on a host; an operator's runs in the background, answered at
once, its outcome an event (D162). A host whose agent runs the engine itself (D150, D159) is never
asked: its agent starts it.

**An engine of `auto`** (D161). The host's engine is the one its agent chose and reports under
`engine.choice`; until the agent has said, the host is `preparing` (*choosing its engine*) and
holds nothing. The pass publishes the chosen engine in the host table (D93), so the router sends
the host only that engine's paths and builds, and the Hosts screen shows the choice with its
reasons. The choice is made when the agent starts, so one that changes — the agent started again on
a machine with another card — has already been carried out by the agent: it stopped the engine it
had started and started the other. The pool takes the new engine as it finds it, says so
(`engine_chosen`), and holds that engine's builds; until they are on the machine the host is
`preparing`. Nothing is held on an `auto` host before its agent has chosen: a set resolved without
an engine is empty, and an agent told to hold nothing may remove what it has. An agent that answers
with no choice was set up with an engine of its own: the host is `preparing`, saying which engine
its agent runs and that `gpm-agent init --engine auto --install-engines` there, or naming the
engine here, settles it; it holds nothing and is not upgraded. A host that names an engine whose
agent chose another (it is set to `auto` on the machine) is kept `preparing` and holds nothing
until the two agree (`engine_mismatch`). The choice is kept while the agent is silent — the Hosts
screen says it is the last one said — and through changes of configuration. So is each platform an
agent found, through answers that name none or another, until an answer says that platform's driver
is gone; and a host whose agent says it cannot read the NVIDIA
or AMD cards it has read on that machine before, with no platform known otherwise, is sent no set until it can
(`set_held_for_cards`, which says whose; host-agent spec §3, D289, D302): an answer of "none" during a driver fault would
otherwise narrow its set, and its agent delete the builds that need the cards.

### 3.3 Making room on a machine several hosts share (D273)

Several configured hosts may run on one machine, each engine with its own agent, and each engine
unloads only its own models (the `pytorch` server yields its own idle builds, D215; Ollama keeps a
model for its keep-alive). A request one engine refuses `does_not_fit` while another engine on the
machine holds an idle model would stay refused for as long as that model stays loaded. The
supervisor — never the router — frees the room:

- **What it reads.** Beside the pass, a watcher reads the request log every `make_room.look_every_s`
  (2 s) for new `does_not_fit` refusals and their figures (`needs`, `available`, `reserved`, `kept
  for other requests`, D261). The shortfall is what the request needs less what was free of the
  reserve and of what was kept, and less what the engine's own idle builds would give back (the
  `pytorch` server's `of which idle builds could yield`: their figures for a refused load, what they
  hold for a refused request, which it unloads itself once the rest is there; D305, D361); a refusal with no figures, or none short of free memory once that is
  counted, starts nothing — nor one whose engine's own budget would not have the request even with
  that engine's idle builds gone (the `pytorch` server's `budget`, `counted for loaded builds` and
  `of which idle builds could yield`), since no other engine's memory counts in it.
- **Which hosts.** The refusing host's machine is the `machine_id` its agent reports (host-agent
  §3): a hash, the same for every agent on one booted machine. The other hosts reporting
  the same identity, whose agents manage their models, are its siblings — a host out of service among
  them (D306): what it still holds counts until its agent has unloaded it (§3.4); once it holds
  nothing it is no sibling, and starts no round. A host whose agent reports
  no identity is never treated as sharing a machine; so are rented hosts in practice, which are
  pinned. Only a machine whose accelerator memory is one pool counts — every accelerator its agent
  reports `unified`, as on Apple silicon: on a machine with discrete cards, one engine on each,
  unloading one card's models frees nothing on the other, and no room is made there.
- **Busy, again.** The pool's count of requests in flight is read again before each unload, so a
  host that began serving after the candidates were chosen is passed over.
- **What it unloads.** Models a sibling holds loaded that are `on_demand` there (D272), on a host
  with no request in flight through the router, and that the supervisor did not see loaded within
  `make_room.recently_loaded_s` (120 s) — least recently used first, by the request log and the
  load the supervisor saw, until the size its agent answered freed covers the shortfall, and at
  most `make_room.max_unloads` (4) of them. An Ollama agent counts a model at its runner's physical
  footprint on a Mac, and elsewhere at its size on disk where Ollama's own figure is under half of
  it (host-agent §3, D288); a model whose agent answered
  no figure counts what its last facts said, and one with neither counts nothing. Each is asked of
  its agent through `POST /models/unload` (host-agent §7), which refuses again whatever is pinned, busy or not of the
  host's set. Nothing is deleted from disk: the model loads again on its next request.
- **Limits.** One round per refusal; after a round on a machine, none there for
  `make_room.cooldown_s` (60 s), so the refused app's retries do not start another; a refusal older
  than `make_room.refusal_max_age_s` (120 s) when first read is left alone.
- **What is said.** Each unload is an event, `model_unloaded_for_room`, naming the model, its size,
  when it was last used and the refusal it was for (host, time, tag, shortfall), and the same line
  in the supervisor's log — where the size is not the engine's own figure the line says which it
  is, its runner's physical footprint or its size on disk because its engine said under half of it,
  and the event carries `freed_from` (`footprint` or `disk`, D288); a round that
  frees less than the shortfall says what it left loaded and why (`room_not_made`: pinned, busy, loaded just now, or an engine that cannot unload one model
  alone).

**Timing.** The `pytorch` server writes its refusal only after unloading its own idle builds where that would make
room and waiting up to 30 s for room (D222, D361);
the watcher sees it within 2 s and the unload takes seconds more. The client SDK retries a 503
after about 1–3 s and again 2–6 s later: the first retry may be refused at once in the 5 s after a
refusal (D222), and the next enters the server's 30 s wait, which sees the freed memory. A client
that does not retry gets the 503 and can send again.

### 3.4 A host out of service gives its memory back (D306)

A configured host taken out of service (`disabled`) stops receiving requests at once, as ever; its
agent is still asked every pass. **When.** The router writes its count of each host's requests after
every look at the host table, with the time. The pass tells the agent only once a count written at
least two of the router's looks (`2 × pool.host_table_poll_s`) after the table first said the host
out of service shows no request on it — then the router has read the table and nothing is left on
the host. Until then the host is told nothing, and its status says what it waits for. **What.** The
same whole set it holds in service, said `out_of_service` (host-agent §7): the agent unloads every
model the pool put there and keeps each on disk, deletes nothing, fetches nothing, and keeps its
engine from loading one — after its own restart too — until a set comes without the word. Never a
smaller set: an agent deletes what it fetched once a set leaves it out (D289). Nothing else is asked
of the host meanwhile: no engine version, no upload, no restart. An agent older than the word —
its facts do not say `out_of_service` — would take such a set for one in service, so it is sent
nothing while its host is out, as before the word, and said `kept`.

**Said.** Each host out of service has `memory_out_of_service` in `/pool/status` — `given_back`
(none of its models loaded, once a give-back has run; its engine's server stopped, where it was;
its agent's words where its engine found none running — a container with no Docker running there, D308),
`giving_back`, `waiting`
(the router, or the requests on it), `unknown` (its agent does not answer: told once it does, with
how to bring an agent back, which the pool cannot — `gpm-agent serve`, `gpm-agent startup add`,
D154), `kept` (no agent, `manage_models: false`, an agent older than this, a set held back for its
engine or its cards, or every model still loaded one its agent cannot unload — the machine owner's
own pin, a vLLM its owner runs — each with why) — and plain words for it, under the host's state on
the Hosts screen. An event, `out_of_service_memory`, says each time it comes to be given back
or kept — not while it is being given back, so an agent that restarts while out, or stops
answering for a while, and gives it back again is not said again; never once per pass. With the router's counts older than its looks would make them, the wait says the
router may not be running. **Returned**, the pass sends the set as before; the agent loads its
pinned models again and starts its engine at once, whatever stopped it — beside a download from
before, never behind it. A host returned whose agent has not taken its set — not sent it (its
engine unsettled, its cards unread, `manage_models` switched off) or refusing it — says
`left_out`, with why: its agent keeps its models unloaded and its engine stopped until it takes it.
An agent whose state file cannot be written (a full disk) takes the change all the same; the
status says so in words (`agent.state_not_written`, and in its memory's words while out):
restarted before the file is written, it reads the word before, until the pool's next set. The agent says so at every look (`out_of_service` in its facts), so a
supervisor restarted meanwhile says it too. The plan of removing a host out of service, or its agent, or switching `manage_models` off
while it is out, says the same: its agent will not be told it is back.

### 3.5 A card that has slowed itself down (D396)

A card that runs too hot lowers its own clock, and work on it takes several times longer while every
health check passes. The pass already asks each machine's agent for its facts; what they say of each
card (host-agent.md §3) is checked — bounded, and dropped where it is not a figure a card can have —
and judged by a pure function that returns its reasons (`card_heat`). One look finds a card

- **slowed** where it is at least `busy_percent` (50) busy, its core clock is below `clock_below`
  (0.5) of its highest, **and** it is held there by heat or a hardware slowdown
  (`software_thermal_slowdown`, `hardware_thermal_slowdown`, `hardware_slowdown`,
  `hardware_power_brake`). A power cap or a set clock alone is not one. Where the maker's tool does
  not say what holds the clock, a card at `hot_c` (85 °C) or more is taken to be held by heat, and the
  reasons say that it was taken so;
- **not slowed** where it is as busy and not so;
- **not judged** where it is less busy — an idle card lowers its clock by design — or a figure is missing.

The looks add up to one figure for each card, in seconds, kept between 0 and `for_minutes` (5): a
look that finds it slowed adds the time since the look before, one that finds it not slowed takes the
same away, each a minute at most, and one that does not judge it changes nothing. The card counts as
slowed once the figure reaches the top, and no longer once it is back at 0 — so a card slowed for
most of its work is noticed though it recovers for a moment between two jobs, in as long as
slowed work takes to outweigh the rest by five minutes; one hot for moments is not, the work between
them taking away what they added. After no look has judged a card that does not count for longer than
`for_minutes` and a minute, its figure is 0 again. So a card that is always slowed, but works for less
than `for_minutes` at a time with longer gaps than that between, is not noticed. A card that counts
keeps its figure through any rest: healthy work ends the episode, in pieces however far apart, and a
card that only idles never ends it. The same look at the cards answered twice
(`cards_read_age_s`) is one. Nothing is asked more often than it was: the pass's own looks are the
samples. An AMD card that gives only its hottest point's temperature is not judged: `hot_c` is about
the edge, and its files give no reason.

**What follows.** One event an episode, `card_slowed`, with the figures and the reasons — said once
for the operator's hosts that share a machine (D273), and not again by a supervisor restarted
meanwhile, which takes the episode over with its cards still counted — and `card_slowed_over` once no card counts any
more. Both are kept when the log is pruned (§4.1). For a **rented** machine, the machine (never the
offer) is not rented again for `rented.teardown.avoid_slowed_machine_days` (7), by the avoid list
(§6.1): from when it was noticed, and from its release where a card still counts then. Where the
provider's id names a class of machine (`machine_ids_are_machines` false) it is not put aside, and
the event says so. A host whose card counts as slowed, or whose machine is put aside for one, is
released where it would be parked — by an operator's *Park* too, which then answers `release` — and one
already parked is released by the next pass, before the pass reads the leases it rents under: it would
come back to the same card, and parked it bills for its disk. One that is outbid is not bid for
again: it is released, and its lease rents another where it still needs one. As with any release, a
**prepared** host's lease closes with its last host, where parking would have kept it open.
**An operator has such machines back** by setting `avoid_slowed_machine_days` to 0: none is then
skipped, parked or not, those put aside before included; set above 0 again, those whose days are not
over are skipped again. These avoidances are kept apart from every other (`slowed_card` in the
event's numbers), so lifting them lifts no other, and neither shortens the other. **No machine is
given up for it**: its host serves on. On the operator's own machines it is an event only.

The host's detail and the console show each card's figures, what they were judged and why. An agent
that says none of this — an older one, an Apple card's — changes nothing. `pool.slowed_cards.enabled:
false` turns it off.

## 4. Cost controls

Ordered by value — idle time, not the hourly rate, dominates cost.

| Control | Rule |
|---|---|
| Idle release | A rented host with nothing routed for `idle_minutes` (default **2**, D58) is drained, then parked if a lease is still open, else destroyed |
| Lease expiry | Time or dollar limit reached → drain → destroy. The budget is a hard stop |
| **Spend is reconciled, not just estimated** | The pool's own figure is the time at the machine's price (its disk's while parked) and what the machine downloaded at its offer's price per gigabyte, counted as it arrives (D391, below the table); it misses provider rounding, and what the provider's own machine fetches — the engine's image. Each pass the supervisor also reads **provider-reported charges** and records both. Each host (and volume) counts at **whichever of its two figures is higher**, and a cap holds back a margin of it, so a lease stops *before* its limit (next row). A gap above a threshold is logged and shown in the console. A provider that cannot report charges must declare so. A read that fails is taken as no figure and said once per connection and words — again only after a pass has read every one of that connection's hosts — as a `charges_unreadable` event in the provider's words (D318). **A charge read after a release** (D323): a provider's billing can lag a machine's use (RunPod's records do), so once a rented machine is released — destroyed and verified, found gone during a pass, or found gone at a restart's adoption — its provider is still asked for its charge, where its plug-in declares `reports_charges`: every 10 minutes (`CHARGES_AFTER_RELEASE_EVERY_S`), until a figure the plug-in says is whole (`Charges.final`) has been read, or for 48 hours after the release (`CHARGES_AFTER_RELEASE_S`), read a last time then — a machine past its window goes only once it was asked in that turn, so one whose connection's turn a failure cut short is asked the next. What is awaited is kept in the database (`charges_awaited`), so a restart reads on. A release also writes the pool's estimate to the moment the machine went; both are written after the release's own bookkeeping (its `released` event, its prepare lease closed) and never in its way — a failure to write either is logged, and the release stands. A connection's machines are asked in a row, each turn starting at the next one, and its first failure ends its turn: a plug-in that bills every instance in one list (RunPod's, Vast's) is called once per connection each time, however many machines it awaits, and one machine whose read always fails holds back the others for a turn, never for good. A figure read is the machine's `reported` figure on its lease, as a live one is — the provider's figure less what was a lease before's (`charges_base`, kept through a restart) — written where it changed, as the running totals it would have been read as while the machine ran: what it adds to the last figure read is spread over the hours the machine's estimate rose in, in proportion, each row at that hour's last estimate and the last row the figure itself, each with `read_at`, when it was read. So an hour's and a day's spend (the stats, a burst's daily budget) count it when the machine ran, and a machine that ran across midnight is counted once. The connection has then reported a charge (next row): margins are worked out live, so every lease open on it is held back at the narrow margin at once, as after a live read, and may rent within its cap. The lease's spend takes the figure as any figure, and a lease still open is held to its cap by the same pass; a figure read after a release never itself starts a rental, and never reopens a closed lease. A figure above the pool's estimate by more than `drift_alert` of it and by more than a cent (`LATE_DRIFT_FLOOR_USD`), and above what was counted for the machine, is a `spend_drift` event in figures (`after_release: true`) — once per machine and lease, and again only once it has risen a further such step since it was said (the event log says what was, so a restart does not repeat it); a figure past a cap is recorded as charged — a cap bounds what the pool starts, not what a provider already charged. A read that fails is said once per connection and words (`charges_unreadable`, `after_release: true`), apart from the live reads', and asked again next time; a window that ends with no figure ever read for the machine is a `charges_not_reported` event, its lease keeping the estimate. A connection no longer configured, or whose plug-in no longer reports charges, is not asked: its machines wait out their window |
| **Each provider's own margin** (D318) | What is spent on a connection is held back at **its** margin: `cap_safety_margin` (default 10 %) once its plug-in declares `reports_charges` and it has actually reported a charge, else `margin_without_reported_charges` (default 25 %) — also while it is paused (D174), or for a record whose connection is no longer configured. Each may be set on the connection's entry (`rented.providers.<name>`, each at least 0 and below 1); unset, `rented.spend`'s. A connection has *reported* while its last figure is under 30 days old — one read since the supervisor started, or the spend ledger's newest `reported` row for it, by when it was read (a row naming no connection is the legacy one's): a restart keeps a margin earned, a rename while running keeps it too, and a provider whose reports stopped falls back to its wide margin 30 days after its last figure, whether or not the supervisor restarted. **A lease's cap** is reached once Σ over its connections of spend ÷ (1 − that connection's margin) is at `max_spend` — with one margin everywhere, spend at the cap less that margin. What it may still spend on a connection, in that provider's dollars, is (`max_spend` − that sum) × (1 − its margin): whether anything is left is the same answer everywhere; how much depends on where. A figure needed before a connection is chosen takes the widest margin among the connections searched. A burst's budget (D165) is held the same way. Opening a lease answers where it stops on each provider and why, in a sentence (`stops_at`, `stop_line`, [console-and-control-api.md](console-and-control-api.md) §4) |
| Orphan sweep | Any provider instance carrying this pool's label that the database does not know → alert, destroy after a grace period. Covers instances that bill storage while never running |
| Verified release | A release counts only once the provider's listing no longer shows the instance; retried with back-off |
| Rate caps | Maximum rented hosts at once; maximum hourly burn; per-offer bid, all-in and download-price ceilings |
| Driver floor | `offer_policy.min_driver_version`: a machine whose accelerator driver is below what the engine image needs is refused **before renting** (D81). Below it the engine finds the card unusable and serves from the CPU — at the accelerator's price, with every other filter passed. `offer_policy.min_cuda_version` says it as a CUDA version, judged by a reported driver or the CUDA an offer says it runs; the pool raises it for `pytorch` builds (§6.1, D301). **A machine that says no driver** (D339): an offer of NVIDIA's cards that reports no driver but says the CUDA it runs meets a driver floor — `min_driver_version`, or an image's `min_driver` — where that CUDA is at or above the floor's: the least CUDA major whose least driver is not below the floor (`cuda_for_driver`: 580 at 13.0, 550 at 13.0 too, never looser). The search for a machine of NVIDIA's cards asks for the least CUDA an image it may start from runs at (`placement_cuda_version`; none where the image needs no driver), so a provider that places machines by CUDA says in each offer the CUDA it would be placed at — not a hard filter: an offer that reports its driver is judged by it — and such a machine is created held to the CUDA its offer said (`InstanceSpec.min_cuda_version`), so it lands only where its image runs. **Each maker's driver by its own floor** (D309): `min_driver_version` is NVIDIA's numbering, judged on every offer but one of AMD's cards; `min_rocm_driver_version` is AMD's, judged on AMD's alone, in the same words with *on AMD's cards* added — a machine that does not say its driver is refused where its maker's floor is set. Unset by default: no provider seen reports an AMD machine's driver, so a floor the pool raised would rent none. Ollama's ROCm image needs AMD's ROCm v7 driver; vLLM's ROCm image's is not yet known (decisions, Unverified assumptions; D332) |
| Replace only when it is cheaper | Re-bidding in place beats replacing whenever the download cost of a new host exceeds the price difference over the hours left (§6) |
| Spend ledger | Append-only cost events per host and lease: each row a **running total** for its host, lease and source (`estimate`, `reported`), never an increment — a lease's spend is each host's newest figure, a burst's today and this month the rises of its totals dated since then, in the order written, as the stats' fold reads them — a total that went down was re-based and takes nothing back (D165, D323); each host's rows are read from the first dated in the period on, and the one before it (index `spend_period`), never its whole ledger. A provider's figure read after its machine was released is written as the running totals it would have been read as while the machine ran — spread over the hours its estimate rose in — with `read_at` when it was read (D323). A machine moved to another lease (`move_to_lease`) leaves the lease before what it downloaded until then (D391), and charges it the provider's figure last read and the estimate for the time since — or, where none was read on that lease, the share before and that lease's whole estimate; the share, what it has cost its current lease and from when, and the figure last read with the estimate then are kept through a restart |
| Account balance | What is left in each provider account — read from the provider where its API says it (every 15 minutes, in the background), else typed by the operator — counted down by the spend records since. Nothing new is rented on an account it would not cover an hour of what the pool would run there; running machines are never stopped for it. A hosted API at $0 leaves routing (D188, providers.md §12) |

**What a machine downloaded is in the pool's estimate (D391).** Each byte of a model seen arriving —
in the agent's report on each pass, or as the engine's own pull says it — adds its offer's download
price to what the machine has cost its lease, so a cap sees a large download while it runs, at most a
pass behind. It is counted by the furthest each model was seen to get: a pull cut and resumed, or a
model found still on disk after a restart or a parking, adds nothing, and one found gone and fetched
again is paid for again. It belongs to the lease open when it arrived; what is a lease before's
(`download_base`) and what of each model was seen are in the machine's record, so a pool started again
counts nothing twice. A machine whose record is from before this is charged once for the download it
names — or, where it had moved from another lease, not at all.

A rented machine is not trusted, so all its downloads together are bounded, whatever it reports, by the
disk it was rented with: once, and at most once more for everything it ever fetched again. That is the
disk the pool asked for, not its offer's, which may be all the machine has free; a record that does not
say it takes the search's `min_disk_gb`. A machine that lies can so add up to two rented disks' worth
of download to its lease's estimate, and no more.

Three things are not counted: the engine's image, which the provider's own machine fetches; the
libraries an agent installs an engine from on a rented machine (ONNX Runtime, PyTorch); and a partial
download that was lost and began again from nothing, which looks like one resumed. What parking or a
replacement is weighed against is what fetching its models once more would cost.

### 4.1 Stats kept, and what is pruned (D194, D195)

The supervisor — never the router — folds the request log and the spend ledger into hourly
tables, every `stats.rollup_interval_s` (60 s) in a thread beside the passes, on a database
connection of its own, and again before every `GET /pool/stats`:

- `stats_requests_hourly` — per UTC hour, workload, named app (D193), model, host, the host's kind
  (`owned`, `rented`, `hosted`) and provider (a rented host's connection, a hosted API itself) and
  kind: requests and how each ended, refusals for money, borrowed, tokens in and out, latency as a
  count, sum, largest and a fixed-bucket histogram (24 edges from 25 ms to 10 min, and one above),
  worker time, queue wait, hosted cost, and the answer cache's hits and misses (D248). A hit is a
  request answered, but no machine's time: it is in neither latency nor worker time nor queue.
- `stats_options_hourly` and `stats_tags_hourly` — the same counts again from the same rows, in
  the same transaction, per UTC hour, workload, named app, model and kind and, the first, the
  request's options and route (S19, D201), the second, the `X-GPM-Tag` its app sent (`''` none, as
  for every answer of a live voice session, which takes none; D370): what `by=priority`, `by=keep_on`, `by=route` and `by=tag` read, with no host or
  provider. Each is pruned with the other hourly tables.
- `stats_rented_hourly` — per UTC hour, host, lease and connection, with the lease's workload: what
  the ledger's running totals rose by in that hour, estimate and reported apart. A total that went
  down was re-based and takes nothing back. Readers count the higher of the two, as caps do. A
  charge read after its machine's release lands in the hours the machine ran, in proportion to its
  estimate (D323).

Each table follows a watermark in `pool_meta` (the last row folded), moved in the same
`BEGIN IMMEDIATE` transaction as the rows it made, after checking it is still the one read: a
fold run twice, or by two callers, counts each row once; a row logged late lands in its own hour.

**Pruning**, once an hour: what must stay is worked out once per prune by one grouped read per
table, then candidates are read 2 000 at a time behind an id cursor and deleted by id, under a
lock of the prune's own — folding and `GET /pool/stats` go on beside it:

| Table | Pruned after | Never pruned |
|---|---|---|
| `request_log` | `stats.keep_requests_days` (30, at least 7) | a row not yet folded; a row with a hosted cost younger than 32 days — the UTC month and a provisioner's rolling 30 days are read from them; per build, the newest 20 000 answers a latency curve is made of (D156), and the newest 20 000 chat answers the machine record folds (D69) — the readers' own predicates and limit (`stats.MEASURED_ROWS`); a hosted cost since the moment an account's balance in force was typed or read (D188) |
| `events` | `stats.keep_requests_days` | the machine record's kinds — `rented`, `prepared`, `eviction`, `released`, `host_gone` and the failures the history counts (D69), which sizing and burst spend read back; `replaced_for_value` and `machine_avoided`, from which a lease's replacements and avoid list are restored; `card_slowed` and `card_slowed_over`, which say whether an episode is still open (§3.5); any event of a lease still open |
| `spend` | `stats.keep_requests_days` | per lease, host and source: the newest row, the newest before the start of today and of this month (UTC), the newest already folded, and each row whose next is dated across one of those starts or is lower, or that is lower than the one before (a figure read after a release is dated back, a total may be re-based: D323) — every figure lease and burst enforcement reads, which read the same after a prune; and the newest before each moment an account's balance is counted down from (D188) |
| the hourly tables | `stats.keep_rollups_days` (400) | — |

`null` keeps a table for ever; `keep_rollups_days` is never shorter than `keep_requests_days`.

### 4.2 Voices whose key is gone (S24, D255)

Every 30 s, in a thread beside the passes and on a database connection of its own, the
supervisor removes each voice an app registered (app-contract.md §2) whose key no longer reaches
anything; sealed under that key, it could never be opened again. A key the database says is
gone — a named key revoked, a workload key past its time or of a workload ended — loses its voices
at once. A key that is only absent from the keys that reach something (the configured app keys,
the named app keys not revoked, the workload keys not past their time of workloads not ended) — a
key of the pool's file or environment — is marked, and its voices go once it has been found
absent for 10 minutes: the router may read the file a moment before the supervisor, and a key
found again is unmarked. Where any key store cannot be read, nothing is removed. The voice's
row stays, marked `key_revoked`; an event `voices_removed` lists them. The same sweep removes
files in the voices' folder that no kept voice owns, and marks `not_kept` a row older than 10
minutes whose file was never written. It runs whether registering is on or not.
Revoking a named app key on the control API removes its voices at once, without waiting for it.
The `voices` table is never pruned: its rows are who attested what. A sample sent with a speech
request instead (D319) is kept nowhere, so there is nothing of it to sweep; `inline_voice_days`,
the count of such requests per app and UTC day, keeps the last seven days, today's among them —
pruned by this sweep, and by the router as it counts.

### 4.3 How long a whole answer is waited for, learned (D321)

Every 60 s (`whole_answer.LEARN_EVERY_S`), in a thread beside the passes and on a database
connection of its own, the supervisor reads from the request log, for each build and host, its
slowest recent whole answer: the `ok` rows the router marked `whole` (an answer the app asked for
no stream, but a predict asking `progress`, D324), of the last 30 days and at most each pair's newest 200 (`RECENT_S`, `RECENT_RUNS`),
timed from when the router sent the request to the engine until its answer had come back — the
engine's own time, never the queue's. It publishes them in `whole_answer_runs` (build tag, host,
slowest in ms, how many runs, when learned), rewriting the table only when what it read changed.
The router reads that table when its revision moves, with the host table, and turns it into each
request's read timeout (hosts-routing-capacity.md §5 rule 7): 3× the slowest, never under
`pool.upstream_read_timeout_s`. The router never reads the request log for it, and the
supervisor never tells the router anything but through the table. A pool whose request log keeps
fewer days (`stats.keep_requests_days`, §4.1) learns from what it keeps. A failed read is
logged and leaves the table as it was.

## 5. Rented hosts — when to rent

Everything in §5–§9 applies only to rented hosts, inside a lease that allows renting. Each
behaviour is a named, swappable strategy ([plugin-interfaces.md](plugin-interfaces.md) §3).

**Demand is the lease.** `overflow = wanted workers − ready eligible workers in higher tiers`.
*(Scaling from observed queue depth is post-v1: a client that sizes itself from current capacity
never builds a queue, so the signal is circular unless clients size from the lease instead.)* A
model only a rented machine serves is the exception: what asks for it is a demand of its own,
weighed first (§5.2).

A host is rented when all of these hold:

| Check | Default | Why |
|---|---|---|
| Overflow has persisted | 120 s | A short burst is not worth a multi-gigabyte model download |
| The lease outlasts the start-up | ≥ 1 useful hour left after the estimated time to ready | A host ready as the run ends is pure cost |
| Caps allow it | hosts, hourly burn, lease dollars ≥ start-up cost + one hour of burn | §4 |
| Nothing is already on its way | no host `scheduling` or `preparing` — of the profile the next machine would be bought as, where machines are bought as several (D213) | **One at a time** — a bad market yields one failed bid, not five |

**One at a time, per profile (D213).** Where the shared lease's machines are bought as several
model profiles (hosts-routing-capacity.md §3.1), `scale.one_at_a_time` holds per profile: while a
machine of a profile is on its way no second one of it is rented, but a machine of another profile
may be, in the same pass — a machine of one profile never serves another's models, so waiting for
it gains nothing. Each machine's profile is chosen in turn by §3.1's order, with the machines on
their way counted, and a profile with one on its way passed over while another has none — unless
requests wait only for profiles with a machine on its way: then the next is the profile waited
for, and the pass waits for its machine rather than buy one nobody asks for. That choice is the
next machine wherever one is shown or bought: the plan, the offers preview, an operator's named
offer. The machines on their way count towards the lease: `overflow` then also subtracts the
workers they will bring, so ready and coming together never pass its `workers`, and every check
above and every cap is re-checked for each machine on its own. At most one machine of each profile
is rented in a pass. A pool renting without profiles, or as one, is unchanged; so is dynamic
allocation (§5.1), whose ramp decides how many at once.

### 5.1 Dynamic allocation (D66)

Opt-in: `rented.allocation: dynamic`. The lease stays the only spending authority and becomes
the ceiling; the **demand** is measured — the load signal of §9 — instead of read from the lease.

Hosts are added **gradually**. The first round adds one. If the load is still there once that
round's hosts are ready or given up, and `ramp_backoff_s` has passed, the next round adds
`ramp_factor` times as many — 1, 2, 4 … up to `max_round` — and the ramp resets when the load
clears. Waiting for the previous round matters: a host takes minutes to become ready, and
doubling before it has helped buys capacity the first round was about to supply. Every host in
every round is chosen by the offer rules of §6 and re-checked against every cap on its own; a
round that loses its bids does not grow the next. Shrinking is §9's pause-then-destroy.

**The demand is measured, not declared**: `wanted = (busy workers + waiting requests) ÷
target_utilisation`, clamped to the lease's `workers`. Waiting is counted from requests that
queued or were refused for queuing; saturation is watched beside the queue, because a client
that sizes itself to the capacity it can see never builds one. Load must *hold* for `window_s`
before the first round — a burst shorter than a model download is pure cost.

```yaml
rented:
  allocation: dynamic            # lease (default) | dynamic
  dynamic:
    target_utilisation: 0.75     # rent before saturation, not at it
    window_s: 120                # how long load must hold before the first round
    ramp_factor: 2               # each round asks for this many times the last
    ramp_backoff_s: 300          # and waits this long after the last round landed
    max_round: 8
    min_hosts: 0                 # a warm floor, kept while a lease is open
```

Count: `ceil(overflow / workers of the chosen offer)`. Each host must hold the pool's whole
model set. **Parked hosts are tried first** (§8).

### 5.2 A model only a rented machine serves, asked for (D315)

The overflow measures the pool, not a model: a pool whose own machines are idle has no overflow,
and a request for a model none of them holds never queues, so neither §5 nor §5.1 would ever rent
for it. The shared lease therefore has a **second demand, per model**, under both allocations and
weighed before the overflow or the ramp.

**Which models.** Those the shared lease rents for — its profiles' models, or the rented set —
that no machine of the operator's in service holds (`models_only_rented`; a host out of service
does not count, nor does a hosted API). Computed from the configuration alone, so the router and
the supervisor read one list; none while the pool rents nothing. A workload's own models are
rented by its own floor and ramp, unchanged.

**What asks.** The router answers the shared workload's request for such a model that no ready
machine serves `503 machine_starting` while a shared lease that may rent is open
([app-contract.md](app-contract.md) §2) — only where every machine the lease could rent for the
model would serve the request: its path's engine, its kind, what it carries, a schema or runtime
class asked for — and logs it with that reason. Each pass the supervisor counts, per model, those
refusals in the last minute and the clip jobs `queued` — a job only where every such machine makes
clips and, by its build's catalog entry, takes what the job carries (a picture, guidance: D143,
D326; what a job carries is read only for a model one of whose builds refuses some of it);
a model asked for
that no ready rented machine of the shared workload serves is rented for — a workload's own clip
jobs ask it for nothing (D394). Nothing passes between
the two processes but those rows.

A machine is rented for such a model when all of these hold:

| Check | Why |
|---|---|
| Something asks: a request refused `machine_starting` in the last 60 s, or a clip job queued | Only when asked: nothing is kept for a model nobody uses |
| A lease that may rent is open, with the useful hours a new host needs | §2: nothing rents without a lease |
| No machine holding the model is `scheduling` or `preparing` | **One at a time, per model** — the machine on its way is what was asked for |
| The shared workload's rented machines, ready or on their way, bring fewer than the lease's `workers` | The lease bounds these machines; the operator's own workers are not counted, since they are why the overflow was zero |
| Caps allow it | hosts, hourly burn, lease dollars after each provider's margin (§4), re-checked after the strategy; the offer search's own ceilings, sizing (D301), platform (D303) and stop (D313) after that |

There is **no persistence window**: the overflow's 120 s exists so that a burst the pool's
machines will absorb buys no download, and none will. A parked machine holding the model is
restarted first (§8). Models are weighed in turn, most asked first, each on its own: two models
asked for at once each get a machine in one pass where the lease's workers allow. A pass that
rents for a model weighs the lease's own demand on the next pass, with what it rented counted.

**What the machine is bought as.** The first rented profile holding the model, in the operator's
order, that a machine can be rented as — not one that cannot be sized, has no platform to search
for, or whose renting is stopped (which then rents nothing, and no other profile is bought in its
place) — holding that profile's models. Without profiles: the model alone where the engine serves
one model a host, else the rented set.

**Released when unused.** A machine alone serving such a model is never surplus to the overflow
(said once, `teardown_declined`); it goes by §9's idle limits, and the model's next request rents
one back — unless it is also the last rented machine serving a model the operator's machine holds,
which keeps it as before (hosts-routing-capacity.md §3).

**What is said.** The plan has a step per such model asked for: `acquire_for_model`, with the
model, `requests_refused`, `jobs_queued`, the `profile` and `models` a machine would hold,
`would_rent` and its `reasons`, and `would_restart` (a parked machine), `refused_by_caps` or
`renting_stopped` — asking no market. The `rented` event's numbers carry `for_model`. A refusal is
a `rent_refused` event naming the model and what asked (`for_model`), written when its reason
changes, its figures aside — not for a machine already on its way, nor with no lease, which the app was told.

## 6. Rented hosts — bidding, holding

### 6.1 Bidding pipeline

1. **Hard filters** — memory, memory-bandwidth band, provider verification, reliability,
   download speed, disk, excluded hardware, per-gigabyte download-price ceiling, all-in hourly
   ceiling, the cards' maker (below, D303), the country the machine is in (below, D392), "the
   model set fits at the pool's context length", the time it would take to be ready (below, D394),
   and the machine avoid list —
   which always includes every machine the pool already rents: it is still listed, to be outbid,
   and the tenant it would outbid is the pool (D59).
   **Never relaxed unattended** — an empty result means stay paused. The filters are also asked
   of the provider, as conditions they imply, so fewer offers are returned against its daily
   quota (D123); the pool still applies every filter itself, every offer it rejects carries its
   reason, and what the provider was asked is said beside the result — a market that merely
   *looks* empty teaches an operator nothing. A search for a machine already held asks broadly.
   A provider billed by the row returns only the best few by its own throughput per dollar —
   Vast 25 per listing, `offers_per_listing` in its settings — and the same question asked of
   the same connection within 30 seconds is answered from the last search for that accelerator
   platform (D206; each platform searched keeps its own, D328). A rental tried on a
   connection forgets its last answers there; winning back or restarting a machine already
   held asks the market fresh.
   **The filters are the policy of the machine wanted** (D393): the search in force, with the values
   its profile states for itself (`rented.profile_offer_policy`, hosts-routing-capacity.md §3.1) in
   place of the pool-wide ones, but for the countries, where both limits hold; a machine wanted for no
   profile is held to the search in force.
   **Where a machine may be** (D392): `offer_policy.allowed_countries` or
   `offer_policy.excluded_countries`, not both, in ISO 3166-1 alpha-2 codes and the one group `EU`,
   its member states — not their territories with codes of their own (`RE`, `GP`, `MQ`, `GF` …), which
   are named themselves; `UK` is read as `GB`. In YAML, Norway is written `"NO"`, in quotes. With either
   set, an offer whose provider does not say its country, or not in a form understood, is refused
   (reason `country`), so a provider that cannot say it for an offer rents nothing there. The
   supervisor checks it again after the strategy returns, before the bid; on the machine as created,
   by what its provider says of the machine itself — where the provider chose the machine and does
   not say where it is, that is a refusal; and each pass, by its status. A machine found elsewhere is
   out of service at once and destroyed (`country_refused`), again every pass until its provider lists
   it no more, through a restart too; and it, or its class where the provider sells classes, is not
   asked for again for an hour at least by a search that limits countries — any other may still rent
   it. Its start-up script may have run for the seconds before; no request ever reaches it, and what
   it cost is charged to its lease (D323). A change of the policy ends no running machine; a parked or outbid
   one it no longer allows is released, not restarted or bid for. **While a machine the pool has given
   up could not be ended**, for whatever reason it was given up, nothing new is rented on its
   connection: it is no host any cap counts. Said once to each lease it holds back (`rent_refused`)
   and in the shared lease's plan, it lifts when
   the provider no longer lists the machine. Other connections rent as before, and a parked machine
   there may still be restarted, one whose country is not known only once its provider has answered.
   This is where a provider says a machine is: the pool cannot verify it, and it settles nothing
   about a licence, a contract or a law.
   **Ready in time (D394)**: an offer whose machine is expected to take longer than
   `max_preparing_minutes` to be ready — the models' size at the offer's download speed, and
   `workloads.engine_load_s` — is rejected, its reason naming the setting and the speed it would
   need: it would be billed for that whole time, given up, and the next like it rented. Where the
   size or the speed is not known, or a workload's machine would copy its models from its volume or
   from another of its machines, nothing is judged. For a workload's, the hours it has left are a
   second bound.
   A bid that loses puts its machine aside for `avoid_lost_bid_minutes` and ends the round (D124);
   a create refused as gone that made an instance anyway (found under its label and destroyed)
   puts its machine aside for `avoid_failed_machine_minutes`. One whose card slowed itself down is
   put aside for `avoid_slowed_machine_days` (§3.5). Every machine put aside is read back
   from the event log after a restart, until its time is up. A refusal is recorded with the
   provider's own answer (`provider_response`), credential-named fields redacted, whichever
   provider gave it.
   A workload whose budget carries none of a round's offers is not searched for again until its
   hosts or its lease change (D126) — or, while it has none, for 10 minutes at a time (D394).
   A search that fails is said as such, never as an empty market (D44); one the provider refuses
   as too frequent is not asked again for a minute — after every refusal, a minute (D119).
   **A provider that sells none of the listings a search is for is not asked, and that is said
   where the empty answer is** (D317). What it sells is read from what it declares — bid and spot
   offers where its capabilities say `interruptible`, on demand always — never from its name; the
   listings are `rented.mode`'s for what the pool rents by itself (both, under `cheaper`, the
   default where the file names none — D320), or the search's own kinds (a
   preview's, an operator's `kind`, a workload's `kind`). Which providers a search did not ask,
   and why, travels with its answer, never in a field a search made meanwhile could overwrite.
   The market view's line for it is
   `asked: false`, its `why_not` *sells only on demand (fixed price); `rented.mode` is
   `interruptible`, which searches bid and spot offers only — `on_demand` or `cheaper` would search
   it* (for a search's own kinds: *…, and this search asks for bid and spot offers only
   (`interruptible`)*), before a search as after one; its `filtered_by_provider` and
   `provider_errors` are of the providers it asked only. The rental's refusal and the `no_offer`
   event (`numbers.not_asked`) name it after what they say — *nothing was searched; X was not
   asked: it sells only on demand …* where none was left to ask, else the usual words followed by
   *; X was not asked: it …* (several for one reason: *X, Y were not asked: each …*); beside one
   not asked, a provider that could not be asked is named in the refusal. So does every refusal
   built on it (§5.2's `rent_refused`, an operator's `nothing_prepared`). The event is written
   again, for each demand — its lease and what it rents for — only when what it says changes,
   which providers were not asked and why included (D82); another demand searching other
   listings is not news. The plan's acquire step carries `not_asked` and says it in
   `refused_by_caps`; a workload's plan counts such providers without naming them, since
   applications read it. `gpm config plan` and `gpm config validate` warn — never refuse — where
   renting is set up, `limits.max_rented_hosts` is above 0 and no enabled provider, all of whose
   capabilities are known, sells what `rented.mode` searches for: in `warnings`, of the file as it
   would stand, and as a `rents_nothing` line among the plan's changes only where this change
   causes it — *no enabled provider sells interruptible offers (X sells only on demand, at a
   fixed price): with `rented.mode: interruptible` the shared lease rents nothing, nor does a
   model asked for — set `on_demand` or `cheaper`; only a workload, or a host prepared, naming
   its own kind rents there (D317)*.
2. **Rank** by throughput proxy per run-dollar, **moved by what the machine has done for this
   pool** (D69): a machine whose rentals rarely ended up serving scores worse, one that served
   well scores better, and a machine nobody has tried is left alone — unknown and bad are
   different things. The adjustment is deterministic, bounded and explained in one line beside
   the offer. It changes the order only: it can never admit an offer the hard filters rejected,
   nor reject one they accepted. Run-dollars = bid + storage + model
   download amortised over the lease's expected hours. *(Post-v1: warm-disk bonus for machines
   holding a parked instance; per-machine memory of evictions and failed starts; avoid list.)*
3. **Price the bid** with a named strategy:

   | Strategy | Bid | In v1 |
   |---|---|---|
   | `floor_plus_premium` | market floor + an absolute premium. A multiplier is wrong here: floors span an order of magnitude or more, so any fixed multiple is either free or wasteful | **yes — default** |
   | `volatility_aware` | premium scaled by the observed swing of that machine's floor | post-v1 |
   | `fraction_of_on_demand` | a fixed fraction of the same offer's on-demand price | post-v1 |

   Every strategy is clamped by **two ceilings**: the search's `max_all_in_hourly` — the most a
   host may cost per hour, all-in, so the bid stops at it less the storage the host is billed
   beside the bid (D108); a profile's own where it states one (D393) — and `on_demand_crossover` (default 0.8) × the on-demand price of an
   equivalent offer. Past the second an interruptible host has the eviction risk without the
   discount. The same all-in maximum filters the market, holds every re-bid after an eviction,
   and times `max_rented_hosts` bounds the pool's hourly spend (the highest any profile states, D393): one number, not a search limit
   beside a separate bid limit that could disagree with it.

   **What is searched for is what is rented (D108).** Each offer is priced for the disk the host
   would be rented with — `min_disk_gb` of the search in force, which is also the least a machine
   must offer and the disk the rental asks for — so the all-in compared is the all-in billed. The
   models' size is not typed: it is read from the sizes of the builds the next host will fetch —
   the catalog's `size_gb` where the file states it, otherwise what a host measured that very
   build (its digest) to take on disk, otherwise its published size. A container build none of
   these sizes is counted, for the download and the disk the machine is rented with, at its
   image's `linux/amd64` layers as its registry said when it was checked (D331) — which
   leaves out weights the agent fetches from the hub (D208) — and never for the card searched for:
   an image's bytes are its libraries and its system, not what its model takes loaded. A volume
   holds no image and is sized without it. A build nobody has measured is named, not counted.

   **The pool's own builds' sizes are looked up, and measured where they run (D207).** For every
   build in the model set whose size the file does not state, the supervisor reads that build's
   own page: one Ollama tags page per model, or one hub repository's file listing. Cached, read
   again weekly (`hub_max_age_hours`), and after a failure not for six hours while the supervisor
   runs; never for a hosted build, a name Ollama's library does not list, a file inside a hub
   repository or a build uploaded to the pool; off with `directory.look_up_sizes: false`.
   The whole directory is still refreshed only when `refresh_hours` says. Each host agent reports
   every build's digest and, where loaded, what its engine says it takes in memory. The pool
   keeps one row per build and digest (`build_measurements`), with the most memory any host was
   seen to take for it. Only the engine's own figure is kept (D288): `reported_bytes` where the agent
   says which figure it counted (`size_from`), else `size_bytes` — never a Mac runner's physical
   footprint, which leaves out the weights it maps from the file and a card must hold, nor a size on
   disk the agent raised a figure to. Nor is an Ollama figure under half the build's size on disk,
   which leaves the weights out — that build is sized by the estimate — and such a figure kept
   before is dropped at the build's next report. A figure of half the files or more stays kept beside
   a raised one. A
   measured memory figure replaces the estimate for that model in the card memory below. Where the library shows another digest
   for the tag (pushed again), the measurement is set aside until a host holds the new build.
   **A `pytorch` build's figure is kept per platform (D299)**: the row is keyed by the platform the
   host's agent says in its facts (`os`, `arch`) — `macos-aarch64-mps` for an Apple-silicon Mac,
   `linux-x86_64-cuda` or `linux-aarch64-cuda` for Linux with an NVIDIA card, `linux-x86_64-rocm`
   for Linux on x86_64 whose engine runs PyTorch's ROCm set, as the engine's facts say
   (`accelerator`), or, where they do not say, with AMD's cards and none of NVIDIA's
   (D335), the targets of the
   agent's locked sets — and read only for a machine of that platform: a rented machine is sized
   from the figures of the platform it is searched for on (`linux-x86_64-cuda`, or
   `linux-x86_64-rocm` on AMD's cards), an owned machine from its own platform's, and a Mac's figure
   never sizes a card nor the reverse. A figure from a host whose platform is not one of those is
   not kept. Where its platform has none, the build is sized as one nobody has measured (D207's
   estimate, or its stated `memory_in_turns_gb` for a build loaded in turns, D290). Its files' size
   is the same everywhere and is read from any platform's row. Every other engine's row has no
   platform and is read as before. A file from before is made again once, as it is opened, in one
   transaction: its `pytorch` rows lose their figures, since where each was measured cannot be told
   (the agent runs the engine on Linux too, and the old key kept the largest figure of any host), so
   each build is sized as unmeasured until measured again; each keeps its files' size, with no
   platform and no figure, and one with no size either is dropped; every other row is kept, with no
   platform. A supervisor of an older release cannot write measurements to a converted file.

   **What the next host holds sets the least card and disk searched for (D111).** The pool
   decides what the next machine is bought as — which model profile, holding which builds —
   *before* it searches, and raises the search's `min_gpu_memory_gb` and `min_disk_gb` to what
   those builds need where the operator's are lower; never lowers them. Card memory is per card
   (each card runs a copy, D107): each model's weights plus a tenth, plus a 3 GiB cache reserve,
   within 90% of the card — the rule the machine's own launcher refuses to start without. A build
   that needs a card and states what memory it needs (`needs: {memory_gb, card: true}`, a container's
   or a `pytorch` build's) is never searched for on a card with less: that figure, rounded up to a
   whole GB, is a floor beside the estimate, the larger standing — and the one figure that sizes the
   card of a container build whose size nothing states (D364). Disk is
   the weights plus a tenth, plus 10 GB for the engine's image, logs and caches. The disk searched
   for is still the disk rented, so the host is rented with the raised figure.

   **The disk is placed on the volume each part of it lands on (D313)**, and each
   holds, beyond what lands there, the free disk the machine's agent keeps on it and refuses to
   fill (`min_free_disk_gb`, the agent's default, 10 GB — the pool sets no other on a machine it
   rents). The models directory (`/opt/gpm/models`, a provider's kept volume where it has one),
   for an engine whose builds land there (vLLM, `pytorch`, a container build whose weights the
   agent fetches): the weights, a tenth over, and the headroom, never below that floor. Beside it,
   where the agent installs engines: the install's own need, for an engine the agent installs
   there (`installed_by_agent`), and the floor again; and the weights, for an engine that keeps
   its models in a store of its own (Ollama's, ONNX Runtime's), sharing that volume's floor. Each
   part is rounded up and the disk is their sum; the provider is told the part outside the models
   directory (`InstanceSpec.outside_models_gb`, providers §11). The install's need and the floor
   are the agent's own figures, read from the agent package the pool packs and puts on the
   machine (D72): its installer's rule for the newest version it carries for
   `linux-x86_64-cuda` — four times the locked set's wheels (`UNPACKED_MARGIN`), 12.9 GB for
   PyTorch's, 6.3 GB for ONNX Runtime's — or, for a machine searched for on AMD's cards,
   `linux-x86_64-rocm`'s ROCm sets, its largest target's wheel counted (the more of those and the
   processor's set, where the engine falls back to it; D335) — so a set or a margin that
   changes moves the pool's figure with it. A machine for one 6.9 GB `pytorch` build is rented with 41 GB: 18 for the models
   directory, 23 beside it. An offer whose disk cannot hold it — a fixed disk, as Vast's offers
   are sold with, or a provider's most — is refused by the search in its usual words (*disk: 35GB
   below the 41GB this pool rents a host with*), and nothing is rented.

   **A machine's cards are the maker's its engine's image is built for (D301, D303, D328).** Every
   engine a machine is rented for says the accelerator platforms its rented image runs on
   (`accelerators` on its class: `cuda` for NVIDIA's cards, `rocm` for AMD's) — Ollama and vLLM
   say `cuda` and `rocm` (D309, D332), `pytorch` and `onnx` too (D335, D336), every
   other engine rented today `cuda` alone, and one that says none is taken to say `cuda`. An engine
   its agent installs from locked sets (`installed_by_agent`) is held to the platforms the agent
   package the pool puts on the machine carries a set for (`config.engine_accelerators`). The agent
   carries ROCm sets for `pytorch` and `onnx`, so both are rented on AMD's cards where the lists
   name `rocm`; an agent of a release that carries no ROCm set for an engine has it rented on
   NVIDIA's cards alone — a list naming `rocm` after `cuda` leaves AMD's out of the search, said in
   the market view and the plan as not searched because the agent has no locked set of the engine
   for them yet, and a list naming `rocm` alone is refused at load in the same words. Every search that leads to a rental names **one**
   platform in `accelerators` (rejection reason `accelerator`), never left unset. **The platforms
   a machine is searched for on** are those its builds run on — its engine's, or a container
   build's own (`accelerators` on the build; unset, `cuda`) — in the engine's own order, that the
   operator's lists leave: `rented.capabilities` where it names a platform, the search in force's
   `accelerators` (`offer_policy`, or the search profile in force) and, for the shared lease's
   machine of a profile, the profile's own (`rented.profile_accelerators.<profile>`) — each
   narrowing, never widening. **Where none of them names a platform, the first alone**; where any
   does, every one left, searched in turn: the first, and **the next in the same pass only where
   the search before found no offer that passes** and was answered — never where an offer
   passed, so a pass that finds an NVIDIA machine spends one search, as before. A machine's
   builds, disk, card and image are chosen for the platform each search is for, so builds and
   search move together. For Ollama and vLLM: no list searches NVIDIA's cards alone; `[rocm]` (or
   `rented.capabilities: [rocm]`) AMD's alone; `[cuda, rocm]` and `[rocm, cuda]` NVIDIA's, then
   AMD's in a pass where none of NVIDIA's passes. The lists' own order is never read. A platform
   is left out of a machine's search, with why, where a build the machine would hold requires
   another, where the catalog has no build of a model it holds that a machine of the platform
   can run, where the engine names that platform's image apart and the operator pinned an image (taken
   for the engine's first) or a build needs something of the image (vLLM's speech, D146), or
   where the engine runs one card a machine there (vLLM on AMD's cards, D332) and the
   machine's copies are split across cards or the search asks for groups of cards. A provider that rents none of a platform is not asked
   for it (providers §6), and where none of those searched rents the next platform, it is not
   searched. Each platform's search keeps its own answer for D206's reuse, so a second platform
   searched in every pass does not put the first's out of memory. A workload's machine is searched
   for on the first alone — the one its plan priced it on. An offer an operator names is looked
   for on the platform it is of: the pass ends where it is found among the offers of the platform
   searched. An operator's list names one platform at least, and one that leaves a kind of machine
   no platform its builds run on — the shared pool's engine or any profile's, a workload's
   included (`rented.offer_policy`, every search profile, since any may be put in force, and each
   profile's own list) — is refused at load, naming the list and the engine, the container build
   or the profile; two lists together leaving none is refused naming both, and lists that leave
   a profile only platforms its builds' `requires` rule out are refused naming the lists and the
   build. **A profile's own list
   is how one profile's machines are put on AMD's cards beside another's on NVIDIA's**: a
   pool-wide `[rocm]` is refused where another profile's engine runs on NVIDIA's alone, naming
   that profile — and puts Ollama's and vLLM's profiles on AMD's cards together (D332).
   **Which platforms were searched, and why** — where a machine could be of more
   than one — is said by the market view (`platform`, `platforms`, `platforms_said`), the plan's
   acquire step (`platforms`), the rental's refusal and the `no_offer` event (*searched for cuda
   machines (3 seen, none passed), then for rocm machines, as no cuda offer passed (2 seen, none
   passed)*, with `numbers.platforms`; the offers seen are counted once across the platforms, and
   each platform's refusals are kept, `numbers.rejected_by_platform`), and the reasons and
   `numbers.platforms` of the `rented` event of a machine rented after more than one search. So for every engine,
   and whichever way the machine's image is chosen (a followed line, one pinned image, a list by
   driver, a container build's own), an offer of another maker's card is refused by the list
   applied — *accelerator: rocm, not cuda* — and so is one whose provider does not say who made
   its cards (`Offer.accelerator`): *accelerator: this machine does not say who made its cards,
   and cuda is required*. The same refusal, in the same words — by the one platform the machine
   was searched for on, never another its engine also runs on — stands where the machine's image
   is chosen, before any way of choosing one. It holds for the shared pool's machines, a profile's (by its
   own engine), a workload's and its plan, a second machine, a replacement and an offer an
   operator names. A resume and a re-bid build no search — they are for the machine a host is
   on — and ask the market broadly, as before. The provider is asked for the platform too
   (`OfferQuery.accelerators`, providers §6), and what it was asked is said (*cuda cards only*).
   **Where no platform is left all the same** — a list the file's check never saw (one sent with
   a preview request, `POST /pool/market/preview`; the renting screen's own form carries none),
   or a build chosen for the machine that requires another, which no file that loads names —
   nothing is searched for: the rental is refused before any market is asked, and the refusal,
   the event log (`rent_refused`, once for each machine asked for until it changes), the plan's
   acquire step (`no_platform`), a workload's plan and the renting screen say *no machine is
   searched for: machines rented for X run on cuda, `offer_policy.accelerators` allows rocm — no
   accelerator platform is left to search for, and nothing is rented until they agree* (for an
   engine of two platforms it also says the one searched for: *run on cuda, rocm, one is searched
   for on cuda, …*). A preview's list narrows the search in force and never moves it to the
   engine's other platform behind the builds' back. A profile it holds for is passed over while
   another can be rented, as one that cannot be sized is. The plan's acquire step also says the
   platform searched for (`accelerators`). An image's platform is its engine's first: an operator
   who pins an image pins one for that maker, and a file that pins one while a kind of machine is
   searched for first on a platform whose image the engine names apart (a profile's own list
   included) is refused at load — a platform searched only after the first is left out of the
   search instead; a machine of that platform
   starts from the engine's own image for it — the release followed for that platform's machines,
   proven and dropped by them alone (D316), or shipped, with the engine's tag for that platform (`ollama/ollama:0.40.15-rocm`), or in the engine's own repository for it
   (`vllm/vllm-openai-rocm:v0.33.0`, D332; plugin-interfaces §2, "Choosing the build per machine"). **A container build starts from its
   own image on the platforms it says it is built for** (`accelerators: [rocm]`, any of them;
   unset, `cuda`), read for rented machines alone; one that requires `rocm` without saying its
   image is built for it has no rented machine (refused when the file loads). A build that needs
   something of its image (vLLM's speech) is refused at load where a kind of machine holding it
   is searched for on such a platform first, and that platform is not searched for it after
   another: only a pinned image can say it carries it. A platform per
   pinned image is not built. **A machine of AMD's cards for Ollama runs a server per card as
   NVIDIA's does** (D190, D329): the per-card choice (D191) counts the cards of the host's
   platform from its agent's facts — an NVIDIA machine's or an AMD machine's own — and sizes the
   set against the smallest; where AMD's cards are not all one product (their `device_id`s differ,
   a processor's graphics among them, or one was not read), it says once in the log (`engine_one_server`) that
   the host stays one server, as its agent would run it. **A machine of AMD's cards
   for vLLM has one card** (D332): its launcher pins a copy to each card by
   `CUDA_VISIBLE_DEVICES`, counted with `nvidia-smi` (D107) — Ollama's per-card pinning on AMD's
   (D329) is not vLLM's — so the search for it is held to
   `max_gpus` 1 (`cards`) whatever the operator allowed — the engine says so
   (`single_card_platforms`) — and a profile split across cards (`split_across_cards`, D114), or a
   search's `gpus_multiple_of` above 1, is refused at load where a kind of machine for vLLM — the
   pool's, or a profile's — is searched for on `rocm` first, naming it and the list that put it
   there; where `rocm` is searched only after NVIDIA's found nothing that passes (D328), such a
   machine is not searched for on it, and the market view and the plan say why.

   **A rented host's platform is its offer's (D303).** The platform its offer said its cards run
   is fixed at the rent — kept with the host's record (`platform`, beside its engine), read back
   when a restarted supervisor adopts it — and is what its builds are resolved against, with
   `rented.capabilities`' own labels: the capabilities and variants published for the router
   (hosts §4.2), the builds it must hold, the workers a capacity profile gives it by `capability`
   (§2.1). A build that requires `cuda` is never resolved on a `rocm` machine, nor the reverse.
   Before there is an offer — the builds a machine is searched and sized for, a workload's
   build — the platform is the one searched for. **A host rented before its platform was
   recorded keeps the builds it was rented with**: it stays resolved against
   `rented.capabilities` exactly as typed — what its builds were chosen and its disk sized by —
   until it is replaced, so an upgrade never sends a ready host back to pull another build. A
   platform typed in `rented.capabilities`
   makes no machine one: `cuda` or `rocm` there holds the search to it, `apple-silicon` is
   refused when the file loads, and a list that holds an engine's machines to a platform they
   never run on is refused at load once renting is set up — for every engine a machine may be
   rented for: the shared pool's, `rented.engine`'s beside rented profiles, and a profile only
   a workload rents as.

   **A machine for `pytorch` builds is searched for and sized by its one card (D301).** The engine's
   server runs on one card (D295), from a set built for CUDA 13 (D294), so the search for such a
   machine is raised, never lowered, on filters each a rejection reason of its own, beside the
   cards' maker above (on AMD's cards, D335, the one whole card alone: CUDA's floors are an
   NVIDIA card's, an offer says no LLVM target, and the agent's ROCm set refuses in words a card it
   has no libraries for; such a machine is sized as `linux-x86_64-rocm`, by figures measured on an
   AMD card):
   `max_gpus` 1 and `whole_cards` (`cards`) — never a slice of a card
   (MIG, `Offer.card_slice`), on which the card's memory the agent reads is not known to be the
   slice's; `min_cuda_version` 13.0 (`cuda`) — an offer's driver, where it
   reports one, against the least driver of that CUDA major (580.65.06 for 13, NVIDIA's
   minor-version rule), else the CUDA the offer says the machine runs, else refused: *this machine
   says neither its driver nor the CUDA it runs, and CUDA 13.0 is required*; `min_compute_capability`
   7.5, 8.0 where one of its builds is in bfloat16 (`compute capability`); and, for a clip's builds,
   `min_ram_gb` (`machine memory`): a clip at `pool.videos.default_size` and the most frames a job
   may ask for at the fastest frame rate among its clip builds (D296), and one more (D297), 32 bytes
   a pixel a frame, beyond a fifth of the machine's memory and at least 4 GB
   (D295 (3)). A card whose offer does not say its capability is refused, as an unknown driver is:
   *this card does not say its compute capability, and 7.5 is required*; and, where a floor on the
   machine's memory applies, a machine whose offer says none: *this machine does not say its memory,
   and N GB is required*.
   Card memory is one card holding every build at once, each at its figure — measured on
   `linux-x86_64-cuda` at its commit (D299), else its stated `memory_in_turns_gb`, else D207's
   estimate — plus the 1 GB its agent keeps on a card, with no share held back. A build whose files'
   size is not known — no `size_gb`, and no host has held it; a `pytorch` build's size is never read
   from the hub — leaves its disk unsized (and, with no figure, its card): nothing is rented for it,
   and the refusal, the plan (`cannot_size`), a workload's plan (`refused`) and the market preview
   say *the machine for X cannot be sized: …*, before any market is asked, until a `size_gb` is
   written or a host holds it; the event log says it (`rent_refused`) once for each machine asked
   for until it changes. The next machine's profile passes over such a profile while another can be
   sized, unless requests wait for it alone — by every rule, the fewest hosts included, so a
   lease's machines are bought as the other profiles' and it never stops them.
   Disk adds,
   beside the models directory, the agent's PyTorch install and the free disk it keeps there, as
   the rule above places it (D313). A provider that places a pod by CUDA and
   memory is told the least of each at create (`InstanceSpec.min_cuda_version`,
   `InstanceSpec.min_ram_gb`, providers §11). The agent is installed
   with `--install-engines` and `--models-path /opt/gpm/models`, is told each build's memory as an
   owned machine's agent is, for the platform its facts name, and is given the hub's read token where
   any machine whose agent fetches a hub build is (D184, D395: below).

   **The hub's read-only token goes only to a machine that needs it (D395)**: one that fetches at
   least one repository that is not open to anyone. Every repository its builds name counts, at the revision
   it is fetched at: an ONNX build's, a container build's `weights`, each of a `pytorch` build's. The pool asks the hub,
   **without the token**, for the repository's `gated` and `private` fields (`GET
   /api/models/<repo>/revision/<revision>`; redirects only on the hub's own host): its file listing
   says nothing, since the hub answers a gated repository's to anyone and refuses the files. A `401`
   or `403` is a repository that needs it. Asked in the background for every build rented machines
   may fetch, at the pool's pace for the hub, only while a read token is saved (without one, only of those last said
   to be closed); kept in the database;
   asked again after 6 hours, a question that failed after 15 minutes. The last answer stands while the hub cannot be
   asked; where it never answered, the token **is** placed and the event says why, since a private
   file refused would waste a machine already paid for. An agent whose machine waits for a first
   answer goes on at the pass after it, 2 minutes at most: its repositories are asked before the others
   waiting for a turn, and each question has a minute from when it is sent. No pass waits. Recorded as
   `hub_token_placed`, naming the repository, or `hub_token_not_placed`, and in the machine's detail
   (`agent.hub_token`). A machine given none that later needs it — its builds changed, or its agent
   could not fetch one and the hub, asked again then, says it is gated now — has its agent put on
   again with the token; where the hub still says anyone can read it, the machine is given up with
   the agent's words. Where the
   hub does not answer that question and the machine was refused a file (`401`, `403`), the earlier
   answer is dropped and the token placed, as where the hub never said. A try that did not stop
   the agent there (no SSH, a copy that failed) leaves it working. A machine still preparing has
   `rented.agent_attempts` tries, 30 s apart, and is then given up in words. `prepare_failed`, which
   counts against the machine in its history, is recorded only where it was not recovered so.

   **A machine that serves is not given up for want of the token.** The builds it does not hold and
   cannot fetch without it — and, while a try has left it without an agent, any it does not hold —
   are *set aside* there: not held against its readiness, not offered on it, shown with the reason in
   its detail (`set_aside`) and said once each as `build_unavailable`. What is set aside is worked out
   at each look from what the machine holds and what the hub last said, so a build that arrived, whose
   repository was opened to anyone, or that is no longer the machine's leaves it by itself. Tries to
   put the agent on again go on for as long as it serves: `rented.agent_attempts` of them 30 s apart,
   then one every 10 minutes. *Serves* means that it holds a build the catalog still lists for one of its
   models; with none, it is as one still preparing. A token given and refused still ends it, as before
   D395: a machine whose agent has the token, and is refused a file all the same, is given up with the
   agent's words, whatever it serves.

   What it holds is what its engine, or its agent for it, **last said**. An agent that does not answer has
   not said that it holds nothing: the machine is out of routing meanwhile, but what is set aside
   there stays so, and it is not asked for those builds. A build on its disk and not loaded is still
   there: a server started again answers before it has loaded any, and the machine is out of routing
   until it has. One that answers with none loaded and none on its disk has
   lost them, and is as one still preparing. One silent for good is given up as below.

   Where another build of the same model is there, it is what the machine is to hold in place of the one
   set aside (not on a machine bought with a profile's builds): the machine is not ready until it is loaded.

   A model whose build is set aside, no other build of it held, is **not served there** wherever the pool
   counts: a request for it is told that no machine serves it and asks for one (D315), and a
   workload's group is not ready by that machine. During the first tries it counts as on its way;
   once they are spent the machine counts for none of its lease's workers, so another may be
   rented under the lease's own caps, and it is the first to go once it is surplus. The new
   machine is given the token as its agent goes on, so it serves the model.

   **With no read token saved, and a repository known to be gated or private**, there is no try to wait
   for: a machine short of such a build counts so at once, and **no machine is rented to hold it**, under
   any lease — it would be refused the file and given up. No market is asked; the refusal names the
   repository and says that no token is saved (`rent_refused`, the plan and the market preview's
   `no_hub_token`, a workload's plan `refused`). Another profile holding the model without that build is
   bought instead where there is one. Requests for a model no machine can be rented for are answered `no_lease`,
   saying why without the repository's name, not `machine_starting`: the supervisor publishes those models (`pool_meta`), and
   the router reads them with the leases. Saving a token ends it at the next pass; so does the hub, asked
   again every 6 hours about those repositories alone, saying that one was opened. A repository nothing
   is known of refuses nothing.

   **A supervisor that restarts loses** what the machine was last seen to hold, its agent's key and
   the count of tries. Its agent is put on afresh, without the token where the machine served before: its
   agent says first what is left to fetch, and only then is the token given, if one of those needs it.
   Until that agent answers, a machine only its agent can speak for (ONNX, `pytorch`) is out of
   routing; if none can be put on, it is given up, whatever it serves.

   An engine whose builds only an agent can prepare (vLLM, ONNX, `pytorch`, a container's weights) is
   not prepared over its own API while an agent may still come. The wait ends with the machine given
   up: once `rented.agent_attempts` installs failed, or — SSH not getting through is not an attempt —
   at `max_preparing_minutes`. An ONNX or `pytorch` machine whose installed agent stops answering is
   given up after three preparations in a row it left unanswered, about a minute.
   vLLM's builds are fetched without a token on a rented machine, as before.

   **A profile split across cards searches for whole groups of them (D114).** With
   `rented.split_across_cards` giving the next host's profile N cards per copy, each card holds a
   1/N share of every model's weights (plus the reserve), so the card-memory minimum is that; the
   search's `gpus_multiple_of` is raised to N, the provider is asked for at least N cards (the one
   filter put in the provider's query — D33's exception, D114), and a
   machine whose cards are not a whole number of groups of N is rejected with the reason `cards`.
   The disk still holds each model once. The host keeps its N, and every engine restart the pool
   asks for carries it.
4. **Place and confirm** — ask the provider to fail rather than park a losing bid; label the
   instance `<pool>/<host_id>`; wait for running; if it sits stopped with nothing pending for
   60 s the bid lost — destroy and verify. The floor moving between search and create is normal:
   re-read the market and retry, up to three attempts.
5. **When nothing works**, in fixed order: next-best offer → wait and search again →
   *(post-v1: on-demand, only if the lease allows)* → answer requests `503 no_offer`, still
   re-checking the market.

### 6.2 On eviction

**Try to outbid; let it go if that fails (D109).** An eviction is noticed as soon as the
provider decides not to run the instance — outbid while its image is still loading included —
not only once its container has stopped.

| In order | What | When |
|---|---|---|
| 1 | **Re-bid in place** — same machine, disk and models kept: the machine's current floor plus the premium | whenever that bid fits the all-in maximum and the on-demand crossover. The floor is read from the market, or, where the machine is not listed because whoever outbid the pool holds it, asked of that machine (`offer_for_machine`) |
| 2 | **Release** it | the bid cannot fit the ceilings, the machine's price cannot be read, or a re-bid has not brought the instance back once the grace below has run out (`rebid_lost`). The `eviction` event says what follows — a prepared host's lease closes with it and nothing is rented in its place; an overflow lease is left to rent a replacement if it needs one — and keeps every step of the re-bid's reasoning (D113) |
| — | **Replace** | not an eviction response: a released host is a lease's missing capacity, and renting for it is the ordinary acquire path. A prepared host's lease closes with it. A host bought as a profile is replaced as that profile, on its engine (D211): its profile is held for its own lease's next search — after any model no host serves, which comes first, and before the choice by waiting requests — used up once a search for that lease's machine has asked a market — or answered from one asked a moment ago — whether or not it found an offer; not where none was asked (every connection waiting out a refusal, none reachable, no account able to pay); never by the rental of an offer the operator named; and dropped when the lease closes or after 30 minutes. The preview, the plan's sizing and the next machine's cards show the holds of the lease the shared pass rents under, without using them. The same holds for a host released after a lost re-bid or a re-bid past a ceiling, and for one given up for bad value |
| — | **Wait it out**, instance stopped, storage only, time-boxed | post-v1 |

A re-bid asks the provider to start the instance again, and the provider takes longer than a
pass to do it. For a grace period after the re-bid (`REBID_GRACE_S`, 120 s) a stopped instance
is that restart in flight, not a new eviction; the grace ends the moment the instance is seen
running, and a stop that outlasts it means the re-bid did not win: the host is released (D106,
D109). Outside that grace a host that reads stopped is no longer `ready` from the pass that reads it
so, whatever becomes of the bid: one that is refused, or a start that fails, is tried again on the
next pass, and no request or job is sent to it meanwhile (D394). Without this the machine's floor —
the pool's own bid, once it is the top bidder — plus the premium was bid again every pass.

An `eviction`, a `rebid_lost`, and a `host_stopped` for a host rented on demand (which nobody
outbids) each keep **what the provider said** about the instance (`provider_said`: its
`reported` state, else its `detail` — plugin-interfaces.md), as one printable line of at most
300 characters, and the supervisor's log too. The machine is destroyed straight after; that
line is the only account of why it was lost.

*(Also post-v1: sampling each rented machine's floor every pass, proactive re-bid before being
outbid, re-bidding downward once it is verified the provider charges the bid rather than a
clearing price, and a thrash guard per machine and per hardware class.)*

## 7. Dead-man timer

If the supervisor crashes, or its machine sleeps or loses its network, lease limits stop being
enforced while a rented instance keeps billing. So **every rented host carries its own dead-man
timer**, installed by the start-up script and independent of anything off-host.

- **Condition:** no supervisor heartbeat **and** no inference request for `deadman_minutes`
  (default 20). Both: because the router is a separate process, a host still serving requests
  while the supervisor restarts is doing useful work and is left alone.
- **Heartbeat:** the supervisor refreshes a timestamp on the host each pass over the connection
  it already holds; a small on-host loop compares it, and the engine's last-request time, with
  the clock.
- **Action:** `destroy` by default — with nobody watching, a stopped instance bills storage
  indefinitely, and re-downloading models costs far less than an unattended month. `stop` is
  available.
- **Credential:** the provider's **instance-scoped** credential — one that can only act on that
  instance. **The account credential is never placed on a rented machine.** This is a declared
  provider capability (`self_terminate`); on a provider without it the pool refuses leases
  longer than a short maximum.

Lease expiry and the orphan sweep at next start are the second and third lines of defence.


**The call, not a command (D71).** The provider returns the *request* its instance makes to end
itself — method, URL, headers, body — and the start-up script writes it to a file as JSON and
reads it back when it fires: nothing about a provider's URL or header can become shell on a
machine the pool does not trust. The script resolves an HTTP client **at arm time**, while the
pool is still watching: `curl`, else `wget`, else `python3`, else one quiet package install.
Where a machine has none, it records that it has none and the timer falls back to **stopping the
container** — the accelerator stops billing, the instance shows as stopped, and a live pool
destroys it on its next pass. The first engine image carries no HTTP client at all, so a timer
that named one would have armed, looked healthy, and failed only after the pool had died.

**The way in is put back, not merely put there (D76).** The start-up script writes the pool's
public key to the host's `authorized_keys`, and then goes on re-asserting it every ten seconds
for the first ten minutes, from a small background script beside the timer's own state. A
provider's boot runs after the start-up script and may rewrite that file or move the directory
containing it; a host this happens to refuses the pool for its whole life, and the pool can
neither probe it, install an agent, nor end it early — it bills until the giving-up window
closes. Writing the key once is a guess about boot ordering on somebody else's image; putting
it back for as long as the machine is still settling is not. The loop ends on its own, so a
long-lived host carries nothing extra.

**Its login opens no terminal (D391).** Some machines' logins open a terminal multiplexer for every
sign-in, a command's too, and the command fails with *open terminal failed: not a terminal*. Before
the key goes in, the start-up script writes the empty file that turns this off, `.no_auto_tmux` in the
login user's home, on every provider; elsewhere nothing reads it. A machine still answering so while
its agent is installed has not run its script that far: it is asked again on a later pass, and no
attempt at the agent is used up. One that never stops is ended by `max_starting_minutes`, where only
an agent can prepare it.

## 8. Preparing a rented host on request

Overflow-driven renting answers "demand exceeded what I have". **Prepare a host** answers "get
one ready before I start" and "keep one warm between runs". Available from the console, the
control API and the CLI (`gpm host prepare`).

**It is its own small lease**: it cannot start without a price ceiling, a total dollar cap and a
time limit, and its confirmation states the worst case. It borrows no authority from any other
open lease.

**Inputs:** provider; models (the pool's full set by default, resolved to the right variants
for that provider's hardware); context length; offer policy (pre-filled, editable for this
preparation); offer selection — *best by policy* or *picked from the live market list*; caps;
what to do when ready.

**Shown before anything is spent:** download size × that host's price per gigabyte; time to
ready from its download speed as measured (D208), or as advertised where nothing was; hourly rate while preparing; storage rate if parked.

| Step | What the operator sees |
|---|---|
| Bid | Offer chosen, bid placed, won or lost; a lost bid retries within the caps |
| Instance up | Image pulled, engine answering, dead-man timer armed. A host the provider reports as having come up **without its start-up material** is ended in the same pass and its machine avoided (D65): it has no timer and no way in |
| Engine | On a machine whose agent installs its engine (`installed_by_agent`: ONNX Runtime, PyTorch), each pass tells the agent `latest` and reads where the install stands from its answer (`engine.install`). While no version runs and an install is under way or about to start, nothing is held — the step is shown, *its agent is installing pytorch 2.15.0.3 — downloading, 3.2 GB* — and the set is held once a version runs. An install that failed with nothing trying it now, or an agent that may not install (`403 installs_not_allowed`, `allowed: false`), releases the machine at once in the agent's words (`prepare_failed`). Where no answer comes, the ask is made again with the hold's patience (five tries, two seconds apart); an answer still unread after them is read from the facts the same pass read — an install in hand there is waited for, one failed there releases the machine — and otherwise the set is held as before (D304). The builds' download waits for the install meanwhile |
| Models | Per-model download progress, gigabytes so far, download cost so far against the estimate. **Each model is loaded and pinned as soon as its own download finishes, while the rest are still downloading** (D57), so the loading of one overlaps the download of the next |
| Verify | Every model loads; all resident **together**; a short clean generation per model. Readiness is unchanged by D57: a host joins on the whole set, never on a partial one — kept by D277 for the hosts the pool rents, while a machine of the operator's own serves what it can |
| Serves (a container build) | A rented container machine whose server answers `GET /health` and holds its build is ready only once its server shows it serves (D331): `GET /v1/models` answers the list form (`{"data": [{"id": …}]}`) naming a model — one image a machine, so whatever name it lists — and, where the build gives an `example` input, `POST /v1/predict` with it (`model` the build's image, as the router sends) answers `200` with an `outputs` object. Asked off the pass, every 15 s while not yet, the stage saying what it waits for (*checking it serves: GET /v1/models answered 503*). Not yet — asked again, within `max_preparing_minutes`: not answering, `503`, `429`, `408` or `425`, a list naming nothing, the example not answered within 300 s. **The image's fault, whatever the example** — `/v1/models` answered `404`, `405` or `501`, or in another form; the example answered `501`: the machine is released in those words, counted as *Failing alike* counts it, and the image remembered by its digest (below). **The image's or the example's** — the example answered with another status under `500`, or without `outputs`: the same, the image remembered by its digest **and that example**, so a corrected example is tried afresh. **The machine's, or the image's** — the example answered with a server error (`500` or over, but `501` and `503`): the first machine to say it is released and avoided, the image not blamed (`image_suspected`); a second, other machine saying it for the same image and example remembers the image (by digest and example). The first is kept in memory: a restart forgets it. A machine that serves clears whatever was remembered of its image (`image_cleared`, `numbers.by: served`). A machine that served before (adopted after a restart) is not asked again |
| An image that failed | A container build's image a rented machine could not pull (§2) or that did not serve (above) is remembered **by its digest** — and, where it failed on the build's example input, by that example's hash (`example`) — in `failed_images`, kept across a restart: the same bytes fail the same way on every machine, so no machine is rented for it — under any lease, as any profile, for any workload or model asked for (D315) — until the build names another digest (or, for a failure on its example, another example or none), a machine serves it (above), or the operator clears it, whatever example it failed on (`DELETE /pool/containers/failed-images?image=…`; Models → *Images not rented for*). Said once as it is remembered (`image_failed`, with the machine's or the provider's words) and once for each demand whose rental it refuses (`rent_refused`, `numbers.failed_image`: *no machine is rented for m: its image … failed on a rented machine (…) — nothing is rented for it until the build names another digest or the image is cleared …*); in the plan's acquire steps (`failed_image`), the market view's next host (`next_host.failed_image`), a workload's plan (refused, the market not asked) and `/pool/status` (`failed_images`). A profile whose image failed is passed over for the next machine while another can be rented. No machine is avoided for it, but for a server error's first (above). A clear is said once (`image_cleared`, `numbers.by`: `operator` or `served`). The provider's words are kept with the registry login's password taken out (D183): a provider may echo the `docker login` it ran |
| An image that cannot load a build | A vLLM machine is never started from an image whose release's model registry is known to list none of the architectures one of its builds' configurations names, each a generative class (`…ForCausalLM`, `…ForConditionalGeneration`; any other class unlisted is unknown) (D366; plugin-interfaces.md §"Choosing the build per machine"): the chooser passes such an image over, refusing the offer before its bid where none is left (`offer_refused`, *architecture: …*), and where every image the machine could start from is such a one — the tracked lines, `image:`, `images:`, or a platform's own — no machine is rented and no market asked: said once for each demand until it changes (`rent_refused`, `numbers.architecture`: *no machine is rented for m: the vllm image this machine would start from (vllm/vllm-openai:v0.35.0) does not list ExampleMoeForCausalLM, which example/big-moe needs; name an image for its profile (rented.profile_images.p) or wait for a vllm release that lists it*), in the plan's acquire steps (`architecture`), the market view's next host (`next_host.architecture`) and a workload's plan (refused, the market not asked). A profile with no such image is chosen for the next machine while another cannot be rented. A profile's own image (`rented.profile_images`) is never checked, and **unknown never refuses** — a build whose configuration or a release whose registry was not read, or a tag naming no release. The supervisor reads what is missing — for the shared lease's builds and every workload's — in the background, at most once a minute, the hub at the directory's pace, a build's configuration again after a week; and says once (`profile_image_unneeded`) where a profile's own image may go, the engine's first image now listing every architecture of its builds. An owned vLLM host is not checked |
| Size | Worker count for this hardware and model set; engine parallelism set to match |
| Failing alike | A machine released never having served, for a failure its agent or engine said — an install that failed or may not be made (D304), no agent where only one can prepare it, an image that does not carry what its builds need (D146), models that could not be served, a build its engine will not pull (not a link cut or found too slow), a set that would not stay resident — is counted for what it was rented for: its lease and its workload's group (D118), or on the shared lease the model profile it was bought as (D111), else the models it was bought for (D94). **The second in a row to fail the same way stops renting for it** (`SAME_FAILURE_STOPS_AFTER`, D313): the same way is the same words once each machine's own names (its host, instance, machine and offer ids) and every word holding a digit, with its unit, are taken out — *21.4 GB free*, *21.3 GB free* and *980 MB free* read alike — and, where an agent's long words were cut to their end (`…`), the same before the cut and in the six or more words after it both hold. In a row means one after another: a machine rented before the last one counted had failed is not counted again, so two rented together that meet one passing fault count once; nor is a machine that served, nor one twice. Said once — an event `renting_stopped` with the last machine's words — and while it holds, as the refusal of every rental for it (*renting stopped for workload w (m): 2 machines in a row failed their preparation the same way, the last saying: … — another would fail so too, and nothing is rented for it until …*), in the plan's acquire step (`renting_stopped`), in `/pool/status` under each open lease (`renting_stopped`) and in the workload's view and its Now line. A profile stopped — or, on the shared lease's machine per model, a model — is passed over for the next machine while another can be rented. No machine is avoided for it (D304): it stops across machines. A release not in the machine's words — idle, evicted — neither counts nor clears the count; nor does the shared lease's for an engine that never started, a download too slow, an image download that kept retrying or not being ready in time, while **a workload's for any of these counts, as one failure alike (D394)**: a program sees one unbroken wait while machine after machine is paid for; a machine of the same demand that becomes ready clears it. **It resumes on the operator's act**, said once (`renting_resumed`): the lease's dollars or hours raised (`gpm workload extend`, a lease extended), the pool's configuration applied, or another lease or the workload made again — another demand. There is no cool-down. The count and the stop are the supervisor's memory: a supervisor restarted rents again |
| Given up | A host whose engine never answers within `max_starting_minutes` is destroyed and its machine avoided; where the provider offers it, the event quotes what the machine's own boot output said (D78) — data, shown to the operator, never acted on. A workload's counts as *failing alike* above (D394) |
| Not ready in time | A host still `scheduling` or `preparing` after `max_preparing_minutes` is destroyed and its machine avoided. The clock starts each time the host enters those states — at rental, adoption (D50), a restart from parked, a resize that relaunches its engine (answering yet or not, hosts-routing-capacity §2.3), or a re-bid — never at creation, and a `draining` host is finishing its work and is never judged by it |
| Listen | The engine binds **loopback only** (D77). The pool dials it through a forward into the machine, never across the network, so it has no reason to accept a connection from anywhere else — and a provider image that publishes the engine's port would otherwise leave an unauthenticated engine on the open internet |
| Ready | Cost to date, hourly cost from here, storage cost if parked |

| When ready | Effect |
|---|---|
| **Join the pool** | A `ready` rented host at its normal priority, with a **hold-until** time from the preparation's limit — otherwise idle release would reap it minutes later for having no traffic yet |
| **Park it** | Stopped, disk and models kept, storage billed only. The console shows the break-even (`download cost ÷ storage cost per hour`); a parked host is destroyed automatically past `max_park_hours` — parking is never open-ended |
| **Destroy** | Ends all billing, verified |

**A paused host is woken before anything is bought (D73).** Waking one adds no host to the
pool, costs no download and takes seconds, so it is tried before the caps are consulted — a pool
at its host limit with every host paused would otherwise refuse the load it could serve at once.
A parked host is also left alone by the probe: its engine is stopped because the pool stopped it,
and probing it finds nothing answering, which once made the eviction handler destroy it seconds
after it was parked.

**Parked hosts are used first.** When a lease needs rented capacity the supervisor first tries
restarting a parked host that already holds the models: no download, minutes instead of tens of
minutes. It must still win the auction on that machine within the lease's ceilings; if it
cannot, the supervisor bids on a fresh offer and the parked host stays parked until its limit.
It is restarted only where its demand rents its kind now, and looked for in its own listing
alone (D317): a workload's host by the kind the workload's steady rents in force — its burst's
where its serving plan names one — as its rental is; the shared lease's by `rented.mode`. A
host of a kind its demand no longer rents is not searched for; it is given up as before.

## 9. Tearing down

| Trigger | Action |
|---|---|
| Unused for `idle_minutes` (2) | **paused** — parked where the provider can park; elsewhere it runs on (D64) |
| Still unused `destroy_idle_minutes` (5) after its last request | destroy. Unset, this limit follows `idle_minutes` at the same ratio |
| Load returns while a host is paused | it is restarted **at once** — no scale-up window, since a restart buys no download |
| Overflow gone for 600 s | same, one host at a time. Deliberately slower than the 120 s scale-up, so capacity does not flap. Not a host alone serving a model only a rented machine serves (§5.2): the overflow says nothing of that model, so it goes only by the idle limits above |
| Lease closed or expired | drain all rented hosts → destroy. A workload's machine that only makes clips: destroy, its jobs having failed with the workload (D394, [workloads.md](workloads.md) §15) |
| Lease budget nearly spent | stop admitting requests to rented hosts while the remaining dollars still cover the drain window, then drain → destroy |
| Evicted and not worth holding | destroy, so storage stops billing |
| Unhealthy and quarantine did not clear it | destroy; replace if the overflow remains |
| Park limit reached | destroy |
| Operator: `gpm release <host>` | drain → destroy |
| Operator: `gpm down --all` | the panic button — destroy everything now, no drain, verified |
| Operator: `gpm stop --release` | drain → destroy everything, then stop |

**The lease says what may be spent, not that it must be (D64).** Once a host has been given up
for being unused, the lease's standing demand does not bring capacity back by itself; *measured
load* does — every ready worker busy on two passes running, or a request that waited, or was
refused for waiting, in the last half minute — and so does a request or clip job asking for a
model only a rented machine serves (§5.2), for that model's machine. A prepared host's hold (§8) stops it being reaped as
surplus; it does not shelter a host nobody is using. A host the pool parked is stopped on purpose
and is never read as an eviction.

**Order:** reverse routing priority, then highest cost per worker, then fewest busy workers.

**Drain:** stop routing to the host; let busy workers finish for up to `drain_timeout_s`
(default 300); then release regardless — anything still running reaches its client as an
interrupted stream.

**Park or destroy:** destroy ends all billing and loses the disk. Parking keeps the models at
storage cost, so a restart needs no download but must win the auction again. A parked host is
kept no longer than `min(max_park_hours, break-even)`. At lease end it is always destroy.

### 6.3 What a machine has done here (D69)

Built from the logs the pool already writes — the decision log joined to the request log — so a
pool that has been running has this without collecting anything new. Per machine: how many times
it was rented, how many of those reached `ready`, how long that took, how often it was evicted
or failed, how many requests it served, its median service time, and its measured throughput
where the engine reported one.

`GET /pool/machines`, and `gpm machines`, show it. It is judged on its own before any model is
asked to advise on it (D69's order), and an advisor — when there is one — reads the same view
through `machine_history` (D70).

## 10. Strategies are tested without spending

Every strategy is a pure function of (market snapshot, host state, lease, configuration) →
decision. They are unit-tested against the **fake provider**, which can replay a scripted
market — floors spiking and returning, a bid lost between search and create, an instance parked
by the provider, an eviction mid-run. **No test needs a cloud account.** *(Post-v1: market
samples recorded by a running pool become a replay set for scoring candidate strategies on
dollars spent, evictions and capacity-hours delivered.)*

## 11. Configuration sketch

```yaml
pool:
  name: default
  models: [my-model:7b, my-embedder]          # every host holds all of these, loaded
  context_length: 32768
  max_run_s: { my-model:7b: 900 }              # D314: the longest one run of a shared model may take; unset, none
  upstream_read_timeout_s: 300                 # D321: the longest an engine may stay silent; the floor of a learned whole-answer wait
  first_run_wait_s: 3600                       # D321: the wait for a whole answer of a build that never answered whole anywhere
  app_keys_file:   ~/.config/gpm/default.app-keys      # hashed
  admin_keys_file: ~/.config/gpm/default.admin-keys   # owner-only; on Windows, under the profile (D163)
  make_room:                                   # §3.3, D273: room made on a machine several hosts share
    enabled: true
    look_every_s: 2                            # how often the request log is read for new refusals
    cooldown_s: 60                             # after a round on a machine, before another there
    recently_loaded_s: 120                     # a model loaded more lately is never unloaded
    refusal_max_age_s: 120                     # a refusal older than this when first read is left alone
    max_unloads: 4                             # the most models one round unloads
  slowed_cards:                                # §3.5, D396: a card held far below its clock by heat
    enabled: true
    busy_percent: 50                           # a card less busy is not judged
    clock_below: 0.5                           # of its highest core clock
    for_minutes: 5                             # of work, over many looks
    hot_c: 85                                  # taken for heat at this and over, where the tool gives no reason

router:
  listen: 127.0.0.1:11435
  queue_timeout_s: 30                          # must stay below the SDK's time to first byte
  retry_other_host: once
  session_affinity: within_tier                # within_tier | off (D244); across_tiers is not built
  session_affinity_idle_s: 1800                # how long a session's host is remembered after its last request
  answer_cache:                                # D245; off unless enabled: the one place the pool keeps what apps send and get
    enabled: false
    ttl_s: 14400                               # an answer's time, from when it was kept
    max_mb: 2048                               # the whole on disk; the oldest go first
    max_entry_mb: 16                           # the largest one answer kept
    directory: null                            # unsaid: `answer-cache/` beside the pool's database; entries go in a folder of the cache's own inside it
  voices:                                      # S24, D253–D255; off unless enabled: voices apps register, with consent
    enabled: false                             # registering, and speaking in a registered voice
    shared: false                              # the shared workload's app keys may register / send samples: named on its own
    workloads: []                              # and these workloads' keys
    max_per_app: 10                            # voices one app keeps at once
    max_mb_per_app: 64                         # what one app's voices take together
    max_registrations_per_day: 50              # per app, deleted ones counted: past it, 429
    max_mb: 1024                               # all of them; full is 507, nothing is ever evicted
    max_sample_mb: 16                          # one sample (5–60 s of WAV, FLAC or MP3); at most 16, a speech build's bound (D268)
    directory: null                            # an absolute path; unsaid: `voices/` beside the pool's database; sealed files in a folder of the store's own inside it
    inline_samples: false                      # D319: a speech request may carry its sample, kept nowhere — for the keys shared/workloads name; enabled aside
    max_inline_per_day: 500                    # per app and UTC day, speech requests carrying a sample: past it, 429
  sounds:                                      # S29, D346: sound from words, on /v1/audio/generations
    max_seconds: 30                            # the longest a request may ask (0.5–600); the model's own longest still holds
    default_seconds: 10                        # the length of a request that names none; at most max_seconds
  enhancements:                                # S29, D358: a recording made better, on /v1/audio/enhancements; off unless enabled
    enabled: false                             # it hands the recording to the engine's audio decoder
    shared: false                              # the shared workload's app keys may
    workloads: []                              # and these workloads' keys
    max_seconds: 120                           # the longest recording a request may send (0.5–600); nothing of one is kept
  cutouts:                                     # D386: a picture's foreground cut out, on /v1/images/cutout; off unless enabled
    enabled: false                             # it hands the picture to the engine's picture decoder at its own size
    shared: false                              # the shared workload's app keys may
    workloads: []                              # and these workloads' keys
    max_pixels: 16000000                       # the most pixels a picture may say it has (1–16,000,000); nothing of one is kept
  session_build_consistency: off               # post-v1

limits: { max_rented_hosts: 2, max_hourly_burn: 1.50 }

hosts:
  workstation:
    kind: local
    url: http://127.0.0.1:11434
    capabilities: [apple-silicon]              # declared; omit and it is inspected
    workers: auto                              # a number here can only lower the profile's ceiling
    # models: [{ name: my-model:7b, residency: pinned, max_run_s: 1800 }]
    #   where pool.models_per_host is `declared`: this host's models; an entry may say how it is held
    #   (D272) and the longest one run of it may take here, over the model's own (D321)
  lab-box:
    kind: fixed-remote
    transport: { type: tunnel, ssh: user@lab-box.internal }
    capabilities: [cuda]
    workers: 4
  office-gpu:
    kind: fixed-remote
    transport: { type: https, url: https://gpu.example.internal, auth: { bearer_env: OFFICE_GPU_TOKEN } }
    workers: auto

rented:
  marketplace:
    kind: rented-interruptible
    providers: { <connection name>: { type: <provider plug-in name> } }   # D129
    # each may set its own cap_safety_margin and margin_without_reported_charges (D318)
    mode: cheaper                              # the default (D320): bid, spot and on-demand offers, the
                                               # cheapest expected wins; interruptible · on_demand narrow it
    transport: { type: tunnel }
    image: <pinned engine image>               # never a floating tag
    # Until both min_disk_gb and max_all_in_hourly are named, renting is not set up and nothing
    # is rented (D172); search_profiles always name both.
    offer_policy: { min_vram_gb: 64, min_disk_gb: 60,          # the disk each host is rented with
                    max_all_in_hourly: 0.60,                   # the most per host-hour, all-in; bids stop here
                    max_download_per_gb: 0.01,
                    allowed_countries: [EU, US] }              # or excluded_countries (D392); unset: anywhere
    profile_offer_policy: { <profile>: { max_all_in_hourly: 1.20 } }   # its own values, the rest inherited (D393)
    scale:    { scale_up_after_s: 120, scale_down_after_s: 600, min_useful_hours: 1, one_at_a_time: true }
    bidding:  { strategy: floor_plus_premium, premium: 0.02,
                on_demand_crossover: 0.8, attempts: 3, retry_market_every_min: 10 }
    spend:    { cap_safety_margin: 0.10, margin_without_reported_charges: 0.25, drift_alert: 0.15 }  # a connection's own where set
    prepare:  { max_park_hours: 72, default_when_ready: join }
    teardown: { idle_minutes: 2, destroy_idle_minutes: 5, drain_timeout_s: 300, deadman_minutes: 20, deadman_action: destroy,
                avoid_slowed_machine_days: 7 }  # D396; 0 avoids none, and has back those put aside

capacity_profiles:                             # workers per hardware class; first match wins
  - match: { hardware: "1x RTX PRO 6000 Max-Q" }  # the offer's hardware, compared whole
    max_workers: 6
    note: "measured: latency flat from 4 to 6 in flight"   # the evidence, shown where it is used
  - { match: { capability: cuda, min_gpu_memory_gb: 80 }, max_workers: 4 }
  # no match → rented.workers

calibration:                                   # memory-ceiling constants, per model set
  "<model set>@32k": { fixed_gib: 10.0, per_worker_gib: 7.6, operate_at: 0.67 }

stats:                                         # D194, D195; null keeps for ever
  keep_requests_days: 30                       # request log, decisions, superseded spend rows (7 at least)
  keep_rollups_days: 400                       # the hourly stats the dashboards read
  rollup_interval_s: 60

console:
  plan_assistant:                              # D204; absent hides the console's plan chat
    model: "<a chat model of the pool>"        # served on the pool's own machines, never hosted-only
    max_tokens: 2048                           # 256 to 16384
    timeout_s: 120
  try_models:                                  # D241; absent: on where both listeners are on loopback, off elsewhere; false: off
    router_url: "https://pool.example:8443"    # the router, as the operator's browser reaches it
    console_origins: ["https://console.example:8444"]  # the console's address(es): the only origins the router answers a browser for
```

The numbers are illustrative defaults, not recommendations for any particular hardware.
