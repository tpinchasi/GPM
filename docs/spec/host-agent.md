# Specification — The Host Agent

> **Status: decided (D40). Built in the stages of §7; STATUS.md says which exist.**

A small process, `gpm-agent`, that runs **on a host** the operator adds to a pool. It tells the
pool what the machine is, makes the machine hold the pool's model set, and applies the host's
settings. It exists because the engine's API cannot say what hardware it runs on, how much
memory or disk is free, or change how the engine itself is run — and those are exactly the
things an operator otherwise does by hand, per host, and gets wrong.

## 1. What changes, and what does not

Until now: *the pool verifies an engine someone else runs; it never configures it.* With an
agent on the host, the operator has **delegated that host to the pool**, and the rule becomes:

| Host | Who configures the engine |
|---|---|
| Rented — the pool created it | The pool, as before |
| Configured, **with an agent** | The pool, through the agent, within §4's limits |
| Configured, **without an agent** | The operator. The pool verifies and reports, as before |

An agent is **optional per host**. A pool with no agents behaves exactly as it does today.

Unchanged, and not negotiable: the agent is **never on the request path** (the router dials the
engine directly); **no request ever causes a download**; the agent never holds the provider
credential, the admin key or an app key; apps cannot see or reach it.

## 2. Shape

```
supervisor ──(the host's own transport: http on loopback · https + bearer · ssh tunnel)──► gpm-agent ──► engine
   desired state  ─────────────────────────────────────────────►
   ◄───────────────────────────────────────────  facts + actual state
```

- **The pool dials the agent; the agent never dials the pool.** It is reached exactly as the
  engine is — same transport types, same rules (no unauthenticated listener off loopback, TLS
  off loopback, or the supervised SSH forward). Any host whose engine the pool can reach has a
  reachable agent by the same path, so nothing new listens on the pool's side and no host needs
  a route *to* the pool.
- **Only the supervisor talks to it**, on its control pass. The router never does.
- **Level-triggered.** Each pass the supervisor sends the host's whole *desired state* and reads
  back *facts* and *actual state*. There is no event the agent can miss: an agent that was down,
  restarted or reinstalled converges on the next pass. "The console broadcasts configuration to
  the agents" is this: the console changes configuration through validate → plan → apply, and
  the supervisor's next pass carries it to every agent.
- **The agent is all but stateless about the pool.** It persists its own settings and a few
  things more, in an owner-only file per engine beside them (`<settings>.state.<engine>.json`,
  §2.1): which models *it* pinned — or it would forget
  across its own restart and never release them — which models *it* fetched, the only ones it
  ever deletes without an operator's act, once the pool's set no longer names them (§4, D289),
  and whether it has read NVIDIA cards on this machine — and, apart from that, AMD cards — so a
  look that cannot read them is told for a fault (§3, D289 (7), D302); that is the machine's,
  written alike in every engine's file.
  A remembered pin the engine has since dropped is forgotten, not re-asserted; a fetched model
  found gone from the disk is forgotten too. Desired state lives in the pool's configuration, the
  single source of truth, and is said again every pass.

## 2.1 Engines the agent knows

The agent carries a small class per engine, named by its own settings — it installs on hosts
without the pool's server package, so it cannot share the pool's adapters.

**One agent runs one engine, or several** (D214). Its settings say which, in one of two shapes:

- **One engine** — `engine: <name>`, that engine's settings beside the machine's. Every agent set
  up before, every agent on a machine the pool rents (always one engine, §9), and every agent
  `gpm-agent init` writes. Its defaults are what they always were — Ollama's own store
  (`~/.ollama/models`), the engine's usual address — so an agent of this shape needs no change and
  fetches nothing again. **A machine may run an agent per engine** — Ollama in one, whisper.cpp in
  another, each with its own settings file, key, port and start-up entry — as a first-class way to
  run, not a deprecated one: it keeps each engine's key, restarts and upgrades apart, and the pool
  counts the memory such agents share by their machine's identity (D273).
- **Several engines** — `engines: {<name>: {<that engine's settings>}, …}`, beside the machine's
  own. `engine: auto` (D161) chooses one engine as the agent starts, so it is never written with
  `engines:`, nor `auto` named under it.

```json
{
  "key_hash": "…", "agent_id": "…", "host": "127.0.0.1", "port": 8095,
  "min_free_disk_gb": 20, "allow_delete": true, "reserve_memory_gb": 6,
  "models_root": "~/gpm-agent-models",
  "engines": {
    "ollama":  { "install_engines": true },
    "pytorch": { "install_engines": true },
    "whisper-cpp": { "engine_url": "http://127.0.0.1:8178", "models_path": "~/whisper-models",
                     "engine_binary": "/opt/homebrew/bin/whisper-server" }
  }
}
```

| An engine's own — under its name | The machine's — at the top level, shared by every engine |
|---|---|
| `engine_url`, `models_path`, `restart_command`, `restart_timeout_s`, `engine_env_file`, `engine_binary`, `install_engines`; and, in the engines directory, the versions it installed | the key, the listener (`host`, `port`) and its TLS, `allow_insecure`, `min_free_disk_gb`, `allow_delete`, `heartbeat_file`, `engines_path`, `run_containers`, `docker_socket`, `reserve_memory_gb` (one reserve and one budget for the machine, D215), `models_root`, `agent_id`, `hub_token_file` (the hub's token for every engine, D307), the sources `hub_endpoint`, `package_index`, `releases_api`, `ca_file`, `https_proxy` (§2.3, D333) |

An engine's setting written at the top level beside `engines:` is refused, as is a name not in the
agent's own list (`ollama`, `vllm`, `whisper-cpp`, `onnx`, `container`, `pytorch`) or a machine's
setting under an engine. Each engine's settings are checked as an agent of one engine's are — an
engine the agent starts on loopback, `install_engines` without the owner's own command, and so on —
each refusal naming the engine.

**Defaults under `engines:`, and only there.** An engine whose entry names no `engine_url` answers
on its band's first port (below). One that names no `models_path` keeps its models in
`<models_root>/<engine>` (`models_root` unset: `~/gpm-agent-models`) — but an Ollama the agent does
not start keeps Ollama's own store, which is where an Ollama its owner runs keeps them; an Ollama
the agent starts (`install_engines`) is started with `OLLAMA_MODELS` at its own directory. Two
engines never share a models directory, nor keep theirs inside another's, nor share an
`engine_env_file`: each would take the other's models, records or settings for its own.

**What an engine keeps is its own**: the pool's desired set for it, its state file, the task that
keeps its server running (§2.3), its installer and the versions it installed, the lock its
restarts take, its models path. **What the machine has is shared**: the key and the listener; the
disk floor, which holds because **one large write runs at a time on the machine** — a model's pull,
an engine's install, a file the pool sends, whichever engine's — each waiting for the one before and
finding the floor as it left it; the memory, with one reserve (D215); and the ports. A pull waits
its turn; a tag the pool drops from the set meanwhile is not pulled when the turn comes. An install
waits too, saying so (`working.step: waiting`, §2.3). A file the pool sends that cannot have the
turn within two seconds is refused (`409 busy`), and sent again on a later pass. **An agent of one
engine takes the turn for its pulls alone**, one at a time as ever: its install and a file the pool
sends go beside them, as they always have. The turn keeps different engines off the disk at once,
and such an agent has no other — holding its install behind its own models would only make a
machine the pool rents bill longer before it serves, and a file sent meanwhile wait out the pool's
retries. So that no stalled transfer holds a turn — or a half-written file — for ever, on any agent
each ends as a failure once it has moved no further for five minutes: no byte of a file from the
hub, of one the pool sends, of an installer's own download (pip, fetching a locked set's wheels,
gives up sooner on its own); for Ollama's pull, no answer to it at all, or no more bytes and no new
step — Ollama sends the same line every 60 ms while its download does not move, and tries a stalled
part again for as long as it takes. Once every byte is there, Ollama reads the whole model back to check its digest,
saying nothing until it is done: that step has 30 seconds more for each gigabyte of the model, so
only a disk that has stopped answering outlasts it (stopped then, the check goes on in Ollama, which
may keep the model as one this agent never recorded fetching). What arrived of a file from the hub
is kept, and the next attempt resumes it.

**Ports, from one table with a fixed band per engine.** Each engine has a hundred ports: Ollama
11434–11533 (beginning at Ollama's own), vLLM 18000–18099, whisper.cpp 18100–18199, ONNX
18200–18299, a container 18300–18399, `pytorch` 18400–18499 — clear of the pool's (8080, 8081) and
the agent's (8095) defaults, vLLM's own 8000 and the addresses `init` gives whisper.cpp, ONNX, a
container and `pytorch` in an agent of one engine (8178, 8190–8192). The servers an engine
starts above its own port — an Ollama server per card (§2.4), vLLM's process per model behind its
router (§2.2) — land in its band, from an engine on its band's first port. A port the machine's owner wrote is the owner's, and kept where it
is; refused only where it would collide: two engines on one port, an engine on the agent's own
port, an engine on a port in another of its engines' bands, or the agent listening in the band of
an engine it runs. An agent of one engine uses no band.

**Each engine's state file.** `<settings>.state.<engine>.json`, beside the settings, owner-only.
An agent from before kept one, `<settings>.state.json`; on the agent's first start it is carried
into its engine's — for an agent of `auto`, the engine it ran before — so no pin is forgotten and
no model it fetched is taken for someone else's. The engine's file is written whole — a draft,
flushed to the disk, renamed into place — before the old one is removed, so a stop at any step
leaves the old file, or both alike; a start that finds both alike finishes by removing the old.
The agent never writes the old file, so one found again beside its engine's, and different, was
written since by an agent from before — rolled back to, or still running: the engine's file is made
what both hold, every pin and fetched model either names (one the engine has since dropped, or gone
from the disk, is forgotten as ever) and each make's cards read where either read them (D302), then
the old removed, said in the log.
Settings that name several engines cannot say whose an old file is: such an agent refuses to start,
saying so, until its owner renames the file to its engine's (`<settings>.state.ollama.json`) or —
where that file is there already — starts the agent once with that engine alone, which merges the
two. An old file or an engine's that cannot be read is refused too, saying where it is. An agent
taken back below 0.57 reads no engine's file: it forgets its pins and fetched models until it is
upgraded again, when the old file it wrote meanwhile is merged in.

**Making agents of one engine into one.** Each engine moves with what it had: its `models_path`,
its `engine_url` (an engine the agent installed is known by its port, `<engines>/<engine>/<port>`),
its `engine_env_file` and `restart_command` — copied under its name. Left out, an engine takes the
defaults of `engines:`, which are not those of an agent of one engine: an Ollama the agent installed
would start on an empty store and pull every model again, and one it installed on another port
would be installed again. So an agent refuses to start where an engine names no `models_path`, its
state file holds models it pinned or fetched, and those were kept in another directory — until its
owner writes the old directory under its name, or the new one, to start afresh. Where they were
kept, the state file says: the agent writes the `models_path` it keeps them under with what the file
holds, and again as it starts, so the file names the directory its settings give now — that of an
agent of one engine whose owner moved its models included. Two names of one directory are one, as
the system finds them: through a link, or in another case where names ignore it (macOS, Windows). So
a restart, a reboot or a models directory deleted to free room is never refused. A file from before
that — carried over from an agent of one engine, or renamed by its owner — is refused only where the
directory it would now be given is not there, nor Ollama's own store. An engine whose models are not
files under its `models_path` — `container`, whose builds are images in Docker's own store — is never
refused; a build's weights, where it has any (D208), are fetched again into the new directory, and
the old copy is its owner's to remove. Three
agents set up by `gpm-agent init --install-engines`, for Ollama, whisper.cpp and `pytorch`, become:

```json
"engines": {
  "ollama":      { "install_engines": true, "engine_url": "http://127.0.0.1:11434", "models_path": "~/.ollama/models" },
  "whisper-cpp": { "install_engines": true, "engine_url": "http://127.0.0.1:8178",  "models_path": "~/gpm-whisper-models" },
  "pytorch":     { "install_engines": true, "engine_url": "http://127.0.0.1:8192",  "models_path": "~/gpm-pytorch-models" }
}
```

with the key of one of them (the pool's file names the one agent's key) and each engine's state file
renamed to `<settings>.state.<engine>.json` beside the one settings file. `gpm-agent merge` (D214
(8)) will write this; until it does, it is written by hand — and only for a pool that drives an
agent of several engines (§8).

**Its identity.** `gpm-agent init` mints an agent ID — 32 hex digits, not a secret — kept in its
settings and reported in its facts (`agent.id`), so a pool can tell two agents apart however it
reaches them. An agent set up before has none until `gpm-agent init --rotate`, which keeps an ID it
has and mints one it lacks.

| Engine | Fetching a model | Holding one |
|---|---|---|
| `ollama` | The engine's own pull, watched for progress — through the first server, where one runs per card (§2.4) | Loaded and pinned through the engine — on every server, where one runs per card (§2.4) |
| `vllm` | **The agent fetches it**, over plain HTTP from a model hub, into one directory per repository under the machine's models path (D90) | Nothing to do: the engine is started with its model and holds it for the life of the process |
| `onnx` (D179) | From a hub as vLLM's builds — one `.onnx` file, at the repository's root or in its folders up to 8 deep (`owner/repo/onnx/model.onnx`, D205) — or **sent by the pool** (`PUT /model-file`, D182), kept by its sha256 | The agent's own ONNX server, on loopback, holding every ONNX build the machine is told to hold, prepared as each build's declarations say; started again when that set changes. Run by the version the agent installed from a locked set (`tools/onnx-lock`: Linux x86_64 and aarch64 and Windows x86_64, CUDA or processor; Apple-silicon Macs — D185), or by the owner's Python (`engine_binary`) |
| `container` (D180) | **Pulled by digest** through the Docker Engine API on the machine's socket, with the machine's own registry login (D181) — then, for a build that names `weights` (D208), its weights **fetched from the hub** as vLLM's are, by pattern, into `weights-<24 hex of the declaration>` under the models path (a new image declaring the same weights reuses them; no `.gpm-*` file is fetched); on disk once both are | One build per machine, its port published at the agent's `engine_url` on loopback; no host network, not privileged, no new privileges, no added capability, no host directory but the build's own weights (read-only, at `/gpm/weights`, with `GPM_WEIGHTS` and `HF_HUB_OFFLINE=1` — D208), the build's memory as its limit, a card only where it needs one — only where the pool's `containers.enabled` is on and the machine's owner has not set `run_containers: never` (agent settings: `run_containers: follow|never`, `docker_socket`) |
| `pytorch` (D216, D218) | **The agent fetches it** from the hub **at the build's commit** (`revision`): the listing and every file are read at that commit, with the machine's own `HF_TOKEN` — or, where the agent's environment has none, the first line of the owner's `hub_token_file`, which an agent started with the machine needs for a gated repository (§2.3, D307) — sent to the hub's own host only — scheme, host and port those of `HF_ENDPOINT` — never on a redirect to another host (the hub hands large files to its storage with a signed address), never from https to plain http, at most 5 redirects. It reads the repository's JSON files first and holds them to the task's rules — the check the pool runs (`pytorch_builds.py`, in both packages byte for byte) — before any weights move; then it fetches only the files that check chooses: the task's patterns (`*.safetensors`, `*.json`, named tokenizer files; never `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl` or `.py`) in the folders `model_index.json` names, of the build's variant, narrowed by `include`. A JSON file read for the check and not chosen is removed. They land in `<owner>__<name>.<commit>.<12 hex of the files chosen>` under the models path (`~/gpm-pytorch-models` by default), which the agent marks as its own (`.gpm-pytorch`, written first): a new pin never finds the old files and counts them complete. A directory so marked that no build the pool names any more is removed at the end of the pool's pass — never before the pool has said its set, never one being fetched, never where the owner set `allow_delete: false`. **Before loading, the fetched tree is checked again on the machine** (`check_tree`), and again whenever anything in it changes (a file's name, size or time): every file listed; a link, a `.py` or a pickle refused wherever it is; every JSON file read and held to the rules; nothing beside the files the check chooses but the agent's markers and a `.DS_Store` macOS's Finder writes. **A build's `quantized` is held to its files** (D292), from each weights file's header — read from the hub before any weights move, then from every file on the machine: a build that does not say `quantized: int8` holds no 8-bit weight, one that says it holds at least one, and every 8-bit weight is in the engine's format (below); a modular pipeline's build that says it is refused; on the machine a file whose header cannot be read refuses a quantized build. A refusal is the build's error; nothing is started for it, and the build is not reported on disk — so an `on_demand` host is never routable for it | **The agent's own server** (`pytorch_server.py`, below), on loopback, holding every build of the set that is whole on disk and passed its check — on an Apple-silicon Mac's GPU (MPS), or on Linux on one NVIDIA card (D295). Run by the version the agent installed from a locked set (§2.3, D218), or by the owner's Python (`engine_binary`). Pinned builds are loaded at once; under `on_demand` — allowed for this engine — a build loads on its first request. Each load must fit the machine's memory (D215) |

**Every fetch from the hub** (vLLM's, ONNX's, whisper.cpp's, a container build's weights,
`pytorch`'s) follows its redirects itself (D219 (6)): the machine's hub token, where its owner set
one — `HF_TOKEN` in the agent's environment, else the owner's `hub_token_file` (§2.3, D307) — goes
only to the hub's own host — the scheme, host and port of `HF_ENDPOINT` — never on a
redirect to another host, never from https to plain http, and at most 5 redirects are followed.
A `429` — the hub was asked too often — is waited out and asked again, never a failed fetch
(D395): as long as `Retry-After` or the hub's `RateLimit` header says (1 s to 5 minutes; a minute
where neither does), 15 minutes in all for one request, then refused in words. Meanwhile the
model's `pulling` says `hub_busy: true`, so the pool does not take the wait for a slow download; `max_preparing_minutes` still counts it. What a
fetch can do without is not waited for: a weights file's header read ahead of it, and the check of
what the machine's token may do. A `401`
or `403` says a gated or private repository needs a token, or that the one sent was refused.

**A request whose caller goes stops on the machine too** (D312), not only at the pool's router,
which closes its connection (app contract §5 rule 1): the router on the machine closes its own to the
engine (§2.2), and the engine stops where it is. The agent's own servers stop within a step, a token,
a patch or a batch: `pytorch` as its server's section says (below); the ONNX server's handler looks
every 0.1 s, while its request waits, whether its caller has closed the connection, and gone, leaves
the request out of a batch not yet begun, or ends a running batch whose every request's caller has
gone by ONNX Runtime's own terminate flag, set on that batch's own run options — a batch with one
caller still there runs on for it — answering `504 cancelled`. The engines the agent runs but does
not write stop on a closed connection by their own code, unchanged: Ollama, and the llama.cpp server
it runs, streaming or not; vLLM, streaming or not; whisper.cpp's server after the encoder window or
decoder step it is in, though not while it receives an upload or converts it. A `container` build
stops as its own server does. A load and its warm-up always run to their end.

For vLLM the agent reports **models on disk and models served as different sets**, because they
are: weights present with the engine not yet serving them is the state a vLLM host spends its
whole preparation in, and folding them into one number would hide it (D97):

- It **fetches while the engine is not running** — on a machine that has just booted vLLM has
  nothing to serve and answers nothing, and waiting for it would wait for ever.
- A model is **on disk only once every file has landed**: the fetch writes a completion marker
  last and removes it when it starts. A download cut short is a failure the next attempt
  resumes, never a finished model.
- A model on disk and not yet served is reported **`awaiting_restart`** — not a failed hold —
  unless its start is still on its way: a model whose engine process the launcher started is still
  running, or that waits its turn on its card while the in-turn helper runs (D155), is reported in
  **`models_loading`** and is not awaiting a restart, so a pool that lost count — a supervisor
  restarted mid-start — does not ask for the start again (D160). A model whose process died after
  its start served is in `models_failed` as having exited after serving it.
- The engine is started by **`gpm-agent vllm-start`**, run by the machine's own restart script
  (never over the protocol) — or, on a machine whose agent installs vLLM, by the agent itself
  (§2.3, D159): one vLLM process on the engine port, or, with the router, one per
  model on the ports above it with the card's memory split by weight size (floored at a tenth,
  so a small model can still start) and the router on the engine port. The card's memory is
  `nvidia-smi`'s, the smallest card's; where it does not answer and the machine has nothing of
  NVIDIA's (its driver's file, a card of NVIDIA's on the PCI bus), the smallest of the AMD cards
  this machine was given, from the kernel's files as the facts read them (D302, D332: vLLM's
  ROCm image on a rented AMD machine), so each model there gets its weights and a cache reserve
  as on NVIDIA's; neither saying, the split by weight size above. It stops what it started
  last time first, so starting again is a restart. **The models on one card start one after
  another** (D155): the launcher starts the first on each card and hands the rest, on its
  standard input, to `gpm-agent vllm-in-turn`, which starts each once the one before answers
  `/health` or has exited — vLLM sizes its cache from the card's free memory measured across its
  own start, so a neighbour loading meanwhile would be counted as its own use. Separate cards
  start together. A model waiting its turn is not a failure while that helper runs; a restart
  stops the helper first, and the helper drops its own number from the record once it has
  started everything. Each start is marked in the engine's log, and a process that has exited
  without being reaped counts as gone. On a host the pool created, the pool asks
  for that restart once every model the host was bought for is on disk (§4), with the host's own
  numbers — its workers, its set, and the pool's context length, so vLLM is not started at the
  model's own.
- With the router, each model is given **its weights plus a cache reserve** of the card the driver
  reports, the rest spread by weight; a set that needs more than nine tenths of the card is
  **refused before anything starts**, and the refusal is reported for every model (D104). What
  was started is recorded beside the models directory, never in it (`<models>.gpm-state/`, with the
  process ids, logs and the router's map — D139); a process that has exited without ever
  serving its model is reported as that model's error, with the exception in its log that is
  the reason — never vLLM's closing `Engine core initialization failed. See root cause above.`,
  which only points at it — and the pool gives the host up saying so, never as "still
  preparing".
- It takes **named options** (`--option tool_calling`, `--option reasoning`, D100) from a closed
  list its command line enforces, and turns each into vLLM's flags per model, by the family in
  that model's own `config.json` — `gemma4` gets the `gemma4` parsers, `qwen3` the `hermes` tool
  parser and the `qwen3` reasoning parser. A family with no such option starts without it and
  the launcher says so; an unknown name is refused. The flags are written in the launcher and
  nowhere else, so the pool still sends no text that becomes part of a command (D41).
- **On a machine with several cards, every model runs once on each** (D107): a copy per card,
  pinned to it with `CUDA_VISIBLE_DEVICES`, planned against the smallest card, and given its share
  of the host's workers (`--max-num-seqs` divided by the copies, rounded up). The cards are those
  the machine's environment limits it to, or else every card the driver lists. The router is
  started whenever there is more than one process, even for one model. Each copy writes its own
  log, and a copy that dies is reported with its card.
- **A model too large for one card is split across a group of them** (D114): with
  `GPM_VLLM_CARDS_PER_COPY` set to N (written by the agent from the pool's `cards_per_copy`), every
  model runs once per group of N cards as one process with `--tensor-parallel-size N`, pinned to
  the group (`CUDA_VISIBLE_DEVICES=0,1`), and each card is planned for a 1/N share of every
  model's weights plus its own cache reserve. Refused before anything starts: cards that do not
  make whole groups of N (or none listed), and a model whose attention heads — `num_attention_heads`
  in its `config.json`, or under `text_config` — do not divide by N. A dead copy names its cards.

A model that fails — to be fetched, held, or started — is tried again ever less often: 30 seconds,
then twice as long after each failure in a row, up to 10 minutes, for as long as the pool asks for
it (D163). Its entry says how many attempts in a row have failed (`attempts`) and when the next is
(`retry_in_s`), beside the error; a success forgets them. A cause put right meanwhile is found at
the next attempt, with nothing restarted. A build its engine holds back while it moves to a version
that serves it (`engine.models_waiting`, D367) is no failure: its entry says
`on_disk: false` and `waiting` with the engine's words — so no pool routes to it — it is not loaded
meanwhile, a failure recorded for it before is forgotten, and a hold that finds it held back (the
engine's look and its plan a moment apart) is no failure either: it loads at the first pass after the
switch, with no wait to sit out. On Windows, a folder this user may not open adds how to
give it back: `icacls "<folder>" /reset /T` from a prompt run as administrator, or removing the
folder.

**A model volume** (D139), on a host the pool created with one, is mounted at one of two paths
that are the agent's own constants — one to *read*, one to *fill* — never named by the pool. The
engine never runs from it:

- **Reading.** Before the hub, the fetch copies the build's files from the volume to the models
  directory, **by the hub's own file list** — never by listing the volume, so nothing else comes
  across, and no link is followed — in parallel, **each checked against the hash the hub publishes**
  (Hugging Face: sha256 for large files, the git blob sha1 for small ones). A file missing,
  mismatched or with no published hash comes from the hub. Hashing runs off the event loop. For
  Ollama, blobs are copied into the engine's store only when they hash to the digest they are
  named by, and the engine's own pull then fetches the manifest and whatever is missing.
- **Filling.** After its own fetch — in the background, so the host is ready once its models are on
  its own disk, and its facts say `filling` until the copy ends — the host copies its verified files up into a fresh directory on
  the volume (created exclusively, no link followed), each checked against the hub's hash as it is
  copied, and renames it into place under its build's name — a digest of the hub's file list with
  each file's hash, which every host computes alike from the hub's listing. A filler that stops
  leaves a directory no one reads. A build already there, by its marker, is left as it is; anything
  else in the repository's directory — an older build, a stopped fill's draft, junk under the
  build's name — is cleared first, so a volume sized for one build never fills up for good. For Ollama the blobs are
  copied up under their own names.
- **The engine's own state** — process ids, start record, logs — is never kept in the models
  directory, so nothing of one host's engine reaches another through a volume.
- What it did, and how long it took, is in the agent's facts: files from the volume, files from the
  hub, files that did not match.

Three rules the hub fetch keeps:

- **The pool names a repository, never a path.** The agent decides what that means and where it
  lands; a name that is not `owner/name` is refused, so nothing the pool can say escapes the
  models directory.
- **An HTTP client, not a command.** No CLI, no subprocess — the agent ships as a zipapp with
  `httpx` and must work in whatever image the engine came in. It also yields real byte counts
  for progress, and resumes a cut transfer with a range request rather than starting a 19 GB
  file again.
- **A hub credential is the machine's.** Read from the environment its owner started it in;
  never accepted from the pool, written to disk, or returned in any answer.

### whisper.cpp (D148)

An agent whose settings name `engine: whisper-cpp` manages a **`whisper-server`** — the version the
agent built or installed itself where its owner allows installs (§2.3,
`<engines>/whisper-cpp/<version>/bin/whisper-server`), or otherwise the program on the machine,
found on the agent's `PATH` or at `engine_binary` in its settings (an absolute path; refused
together with `install_engines`); the pool never sends a path or a command. Its engine URL is
`http://127.0.0.1:<port>` or `http://localhost:<port>` (8178 by default), and its models live in
`~/gpm-whisper-models` unless set.

- **Fetching.** *Put models* names one build: a file at the root of a hub repository
  (`owner/repo/file.bin`), which the agent checks against the repository's listing and fetches,
  alone, into its own directory `owner__repo__file.bin/` under the models directory — resumably,
  as every fetch is — refusing a name that leaves it (D40). Each part starts with a letter or
  digit, holds letters, digits, dots, dashes and underscores, never ends in `_` or holds `__`
  (so the directory's name reads back as the tag), and the file ends in `.bin`. A desired set
  naming more than one build is refused (`400 one_model_only`): the server serves one file.
- **Holding.** Only under `pinned` residency, which the pool requires of such a host. The agent
  starts the server with exactly
  `whisper-server -m <file> --host 127.0.0.1 --port <port> --inference-path /v1/audio/transcriptions --convert --tmp-dir <state>/tmp -l auto`
  (`-l auto` because its default language is English), in its own session, given only the list of
  the agent's environment variables §2.3 names — never a credential; its record and its log are in the agent's state
  directory beside the models directory (`<state>`), never inside it. **Every recording it is
  sent lands in `<state>/tmp`**, its working directory and `--tmp-dir`, where whisper.cpp writes
  it for `ffmpeg` and leaves one it could not convert behind: the state directory and that one
  are this user's alone (0700, a link refused for the second), and the agent empties it — of
  regular files, following no link — before every start and after every stop. A port another
  program already answers on is refused. A server that stopped, or a build that changed, is
  started again on the pool's next pass, and a failed start — an error from the system included,
  such as a state directory the agent may not write — is tried again only after a pause. A
  server whose build has left the set, or a set gone `on_demand`, is stopped. Stopping signals
  the server's whole process group (ends its process tree, on Windows), so a wrapper script's
  real server stops with it. The server
  outlives an agent restart and is recognised when the agent comes back by running exactly the
  argument list recorded for it (behind a script's interpreter, as the system runs one), looked
  at again on every pass, and taken back if the agent lost hold of it (§2.3, D391).
- **Facts.** The program's version as its installation names it (1.9.2 has no version flag),
  where it was found, whether `ffmpeg` is present (`--convert` needs it: without it the server
  exits at start), the file on disk, whether `GET /` answers, the build loaded only when the
  agent's own server is running it and answers, and when it stopped, its exit code and the last
  line of its log naming an error — never a line it writes about a request, which carries the
  name a client gave its recording.

The agent starts it only with these fixed arguments — as it starts an engine it installed
(§2.3), and nothing else. One machine running Ollama and whisper.cpp runs both in one agent
(`engines:`, §2.1), or two agents, each with its own port and key.

### vLLM's audio extra and each model's length (D146)

On a vLLM host the agent checks, once per agent process and in the background — never delaying an
answer — that the interpreter named on the `vllm` command's `#!` line imports vLLM's audio extra
(`av`, `scipy.signal`, `soundfile`, `soxr`), run isolated (`-I`), as a fixed argument list. Its
facts say `engine.carries: ["audio-decoding"]` when it does, `carries: []` with `carries_detail`
(the import's last error line) when it does not, and neither while the answer is unknown. The pool
gives up a host whose image was chosen for carrying it and does not, with that reason.

The launcher starts each model with `--max-model-len` at the smaller of the pool's number and the
maximum vLLM derives from that model's own files — its configuration's text section, rotary
scaling, and for a model vLLM runs for pooling (a sentence-transformers model, or one whose
architecture ends `…ForSequenceClassification`, `…Model` and the like, never `…ForCausalLM`) with
absolute positions, its tokenizer's length — so Whisper starts at 448
beside a chat model at 8192. A model capped is in the facts: `engine.max_model_len_capped`,
`{model: {asked, applied}}`.

### The `pytorch` server and its fit check (D216, D215, D220)

The agent runs `pytorch_server.py` with the interpreter of the version it installed (or the owner's
`engine_binary`), isolated (`python -I`), on 127.0.0.1 at the engine URL's port, with one argument
beside the port: its **plan**, a file in the agent's own state directory beside the models
directory. The plan names each build to serve — its checked directory, its task, its precision,
variant and quantized form (D292), the concrete pipeline class `model_index.json` names (checked), the classes its
`model_index.json` names (checked against what the libraries ship, D236), the input shape of its
task from the agent's own `pytorch_tasks.json`, the memory it needs, and whether the
pool holds it pinned — and the owner's reserve. The agent rewrites it as the set changes, and a
hold rewrites it with an attempt number, so a build that failed is tried again only when the
agent's backoff says (D163); the server reads it again within half a second, with no restart: a
build left out is unloaded once no request is in it, a pinned one loaded (one that failed only when
the attempt number has changed). `GET /v1/models` says
the digest of the plan it has read, so a hold waits for that plan's outcome (up to 15 minutes):
loaded, or the server's reason. A server that dies takes its builds with it, said as each build's
error, until the agent starts it again on its next pass.

**Its environment** is the agent's list (§2.3) and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`DIFFUSERS_DISABLE_REMOTE_CODE=1` (diffusers 0.43.0, the locked version, reads it) and the
libraries' caches in the state directory; the server itself removes `TRUST_REMOTE_CODE`, `HF_TOKEN`
and diffusers' opt-in quantiser switch from its environment and sets the offline names again before
either library is imported. **Nothing is compiled** (D271): the server sets `TORCH_COMPILE_DISABLE=1`,
`TORCHDYNAMO_DISABLE=1` and AudioSeal's `NO_TORCH_COMPILE=1` before `torch` is imported, so a
library's `torch.compile` hands back the function eagerly. It needs no token: it reads nothing from the hub. Run by an owner's own
Python (`engine_binary`), it looks — without importing anything — for the libraries no set may hold
(D218: `kernels`, `bitsandbytes`, `peft`, a quantiser's) and, finding one, loads nothing and says why.

**Loading** (D216 (3), D236): the build's concrete pipeline class only — refused if it is not the
one its plan names or is `DiffusionPipeline`, an `Auto*` class or `pipeline` — from the local directory,
`use_safetensors=True`, `local_files_only=True`, `trust_remote_code=False`, in the build's
precision and variant. Each transformers model component `model_index.json` names (the text
encoders) is loaded first by its own class, one its plan names, with the same arguments and
`attn_implementation="sdpa"` — so a configuration cannot name another attention implementation,
or a kernel to fetch — and handed to the pipeline; tokenizers and schedulers are the pipeline's to
load, by the same named classes. A diffusers class `model_index.json` names that this Python holds only
as the library's stand-in — one diffusers exports only beside a package that is not installed, as its
SDE schedulers beside torchsde — refuses the build before anything loads, naming the class and what it
needs (D356); a modular build, read from its own index, is not checked so. Before any build
loads, an increment from one time to another asked of a torchsde tree halved at its midpoints (as
diffusers makes its trees) that is over no time once held to the tree's interval and rounded to its
tolerance — as torchsde holds and rounds it, but before its own check for an empty interval — is
answered zero, every other query left to torchsde: torchsde 0.2.6 otherwise recurses without end on
the last step of an SDE scheduler whose least sigma a 32-bit float holds just above the tree's start
(D356). Then the pipeline is moved to the GPU whole: **nothing is ever
offloaded** to the processor — on shared memory an offload keeps a second copy (the 2026-11-29
check) — and no device map is asked for. Loaded means answered: one made-up input (one step, 256×256)
is run before the build is served.

**8-bit weights** (D292): a build whose catalog entry says `quantized: int8` holds some of its
diffusers models' linear layers in GPM's own format, inside ordinary safetensors files and with no
quantiser's settings: a layer's weight `X.weight` of type I8, two-dimensional `[out, in]`, and beside
it in the same file `X.weight_scale`, float32, one value a row — the weight is each row's integers
times its scale. Its plan entry says `quantized`. For each diffusers model component whose files hold
an 8-bit weight (a transformers component that holds one is the build's fault), the server builds the
model by its own concrete class from its `config.json` with no weights (on the meta device, by
accelerate, which every set holds), replaces each linear layer its files hold 8-bit by its own layer
(`Int8Linear`: the int8 weight and the float32 scale as buffers, the bias in the build's precision),
and reads every tensor of the component's weights one at a time onto the GPU — only the files diffusers
would read (its index's shards, or `diffusion_pytorch_model.safetensors`; a variant's beside them never),
a tensor in two of them refused — floating
ones in the build's precision, or float32 for the modules the model keeps so
(`_keep_in_fp32_modules`, as diffusers loads them), scales in float32, the rest as stored — refused
where a tensor is not the model's (unless its class tells diffusers to pass it over,
`_keys_to_ignore_on_load_unexpected`) or not its shape, where one of the model's is left out, or where an
8-bit weight is not one of its linear layers. That model is handed to the pipeline as a component,
loaded otherwise as above; a build in turns loads it so at every turn. Each call of an 8-bit layer
makes its weight the input's precision, multiplies it by the scales in place and frees it after the
matmul: what the build holds is a byte an 8-bit weight, and what a call takes beside is one layer's
weight in the build's precision. A build of a modular pipeline takes no `quantized` — the agent
refuses it once the repository's index is read, before its weights move, and the server refuses such
a plan entry — nor does a model package's, whose task is not a diffusers one. The files are made
once, outside the pool, by `tools/pytorch-int8` from a pinned copy of the pipeline, and published as
a repository of their own; the pool never quantizes anything.

**A build's figure** (D215 (2), D219 (4), D220): the pool's figure from the *set models* body (§7),
else D207's estimate from its files — weights plus a tenth plus 3 GiB, the pool's own rule — or the
most this machine saw it need, where that is more; a build loaded in turns has its own figure (below:
*A build loaded in turns*, D235, D290). **The weights are counted as they load** (D238): each
safetensors file by its header — every floating tensor at the build's precision, every other at its own
type — read from the hub at the build's commit by two range requests of its first bytes (a header of
at most 16 MB) before any weights move, and from the file on the machine once it is there; kept by
directory and precision. A file whose header is not read so counts at its stored size, twice that for a
build loaded in float32. A transformer stored in float32 and loaded in bfloat16 counts half. Modules a
library keeps in float32 (`_keep_in_fp32_modules`) are counted at the precision, inside the 3 GiB; so is
an 8-bit weight's float32 scale (D292), while the 8-bit weight counts a byte an element, as it is held. The most it was seen to need is its load and
warm-up, or any request's peak, whichever is more: after each, the server reads Metal's
driver-allocated memory (after a synchronize, its cache included) before it empties the cache, and
the growth over what the process held before is the peak; what the build holds idle is read after
the cache is emptied. A reading is taken only from a load or request that ran with nothing else in
the process — no other load or request, no unload — since Metal's figure is the whole process's.
The agent keeps it by the build's directory and precision in its state directory, only ever raised,
and reports it as measured (`models_loaded_sizes`); the pool keeps the most by commit and sends it
back. A figure the server could not read is never reported as measured.

**A modular pipeline** (D239): the plan names its blocks, the steps left out and each component kept
(its library, class and folder). The server makes the blocks diffusers builds its pipeline class from,
takes out those steps, makes the pipeline from them with no repository, and loads each kept component
from its folder by its own class — models in the build's precision, safetensors only, local files
only, `trust_remote_code=False`, `attn_implementation="sdpa"`; tokenizers and processors from their
files — then moves it to the GPU whole. A request's steps, size, guidance and negative prompt go to the
blocks by the names they take (one they do not take is refused), and what it does not say is the
blocks' own default. **A request is checked once a step there too** (D310): modular
pipelines take no step callback, so for the length of one call the server puts its check on the
pipeline's own scheduler — its `step`, which each modular pipeline on the task's list calls once a
step, after the step's pass of the model that denoises and before the latents move — or, on a pipeline
that holds no scheduler, before each pass of that model (`transformer`, else `unet`) by a hook. Either is
set on that build's own component alone, which one request uses at a time (its worker) — the wrapped
`step` showing the step's own signature, which the library reads to hand it the request's generator
(D312) — and taken off
however the call ends — answered, stopped or failed — so nothing of a request outlives it. A call that
ends with no step checked (a pipeline with neither, or one whose loop steps another scheduler) is said
in the server's log. The stop is raised through the blocks as it was raised (each logs it, in its own
words, and raises it again) and answered as any other: `504 cancelled` or `504 deadline`.

**Reference pictures** (D242): the task's `images` input is one to four pictures, each base64 of at
most 4 MB. The server reads each, one at a time, before any build is loaded for the request: its length
held before it is decoded, PNG, JPEG or WebP by name and nothing else, at most 16 megapixels declared
and no side more than 8 times the other, one still picture, a JPEG decoded reduced where that still
holds the size wanted, turned as its camera says, flattened onto white, and scaled down — never up — to
a megapixel. A build takes them only where the agent's plan says so (`reference_pictures`): its pipeline
is on the task's list of those whose `image` is pictures to draw from (`pytorch_tasks.json`), and it is
loaded whole, not in turns. Any other build answers `400`, `this build takes no reference pictures`,
before it is loaded or its memory counted. The request is counted as one picture of its own pixels and
its references' together (each on the 16-pixel grid) — a request naming no size as the largest picture
seen, or a megapixel where that is less: at what that size takes within the sizes seen, and past the
largest seen as its picture alone and its references beside it — at the most per pixel references were
measured to take beyond their picture alone (D261) — from requests that named their size, whose picture's
size a picture alone was measured at or under, for up to twice the reference pixels each was measured
with and past that the higher of this and the count below — never below what a smaller picture or
request with references took; otherwise, at the
most a whole request with references was seen to take per pixel (before any was, a picture's), and
never below all its pixels at that rate nor what any size seen took (D252, D261) — where nothing was seen, the whole figure taken as a
megapixel's, scaled by pixels — which may be more than the build's whole figure. One that failed or ran
unguided is kept nowhere and does not raise the build's figure. What it took is kept apart from what a
picture's size takes, by the pixels of both (`by_total`) and by its picture's and its references' apart
(`by_split`, `"<picture>+<references>"`), across a restart in the same sizes file (D252, D261), and is
what the next such request of as many pixels is counted at. The server takes a body of 24 MB.

**A build that also answers in words** (D243): where a modular build keeps a component whose class the
task lists as answering (`answers.readers` in `pytorch_tasks.json`) and the processor that gives it its
messages, and is loaded whole, the plan names both (`answers`). `POST /v1/predict` with `"ask": "answer"`
then takes `messages` — 1 to 32, each `{role: system|user|assistant, content: text}`, a user's with the
`images` it shows; at most 16,000 characters and 16 pictures in all, read as reference pictures are and then held together to `max_pixels` (four of 1 MP, counted on the grid each is padded to), each scaled down alike where they pass it (D249); the
last the user's — and `max_tokens` (to 2048; 512 unsaid). The conversation is put through the processor's
own chat template and generated from without sampling; the answer is `text`, `prompt_tokens`,
`completion_tokens`, `stopped` (`stop` or `length`) and `seconds`. It runs in the build's one worker, so
it waits for a drawing and a drawing for it; it is stopped after any token when its caller goes or its
deadline comes. It is counted before it runs as a picture drawn — of the pixels it is shown, and for its
words, a token a character and every token it may generate, at the pixels of one token of a picture;
never less than 256x256 — and a conversation of more than 8,192 tokens once its template is applied is
refused; what it took is kept nowhere. A build with no such component answers `400`, `this build answers no
questions in words`, before it is loaded. A build's remembered figures are kept under a digest of the
fields that decide how it is loaded and of no other, so a new ability never forgets them.

**A clip, read as video** (D334). Where the build's reader is one the task lists as reading a
clip (`answers.video.readers`) and its processor's folder holds its video processor's settings
(`video_preprocessor_config.json`), the plan bounds a clip in `messages` (`video`: `max_bytes`
16,000,000, `max_seconds` 60, `max_frames` 120, `max_pixels` 4,194,304), and the server's row for the
build says `inputs: ["image", "video"]` where its environment holds PyAV **and the child below can
be fenced** (on a Mac alone in this release) — else the server logs why and the row says nothing of video. One user message
may then carry `video`, a clip as base64 — one a conversation, and no picture beside it; elsewhere
`400`, `this build reads no clip: send its frames as pictures`. The clip is never decoded in the
server's process: the server runs its own file again as a child (`python -I -B server.py
--read-clip`), one at a time in the server, in a process group of its own, with nothing of its
environment (two variables that keep a numerical library from starting threads), and hands it the
clip's bytes on its input, never a path. **Its fences:**

- **macOS, the one platform in this release**: inside `sandbox-exec`, with a profile built from
  `(deny default)`: its own interpreter started and nothing else run; read and mapped only its
  Python — the real folders of `sys.prefix` and `sys.base_prefix`, whole (a conda base's holds
  every environment made from it) — the server's file and the system's libraries; the names of the
  folders above them seen; of the system's settings, only the five `os.uname` reads. What
  `(deny default)` leaves open is refused by name: `process-info*` (another process's arguments
  and environment, its path, the list of processes), `iokit-get-properties` (the serial number)
  and `nvram*` (the firmware's variables). No network, no UNIX socket, no signal to another
  process, no file written, no process started, no service of the system's looked up (the
  pasteboard, the keychain, Launch Services), no other file read — not a request's temporary files,
  not the home folder. The child asks the system whether it is sandboxed and reads nothing if not.
  The server says a build reads clips only once one child, run in the sandbox and asked only that,
  said it was; where it did not, the server logs why and tries again after five minutes.
- **Linux: no clip is read in this release.** The server's log and a refusal say it needs a seccomp
  filter, not built: a namespace and Landlock alone leave pathname UNIX sockets (a user's systemd
  bus, which runs any command), signals and System V IPC open, and root steps out of a process
  limit. That stage's filter refuses at least `socket`/`connect`, `unshare` and `clone` with
  namespace flags, `ptrace`, `keyctl`, `bpf` and `io_uring`, and the reader refuses to run as root.
- **Everywhere**: no file grows past nothing, no core dump and no process started. The server kills
  the whole group past 20 s reading a header or 120 s decoding, past 1.5 GiB of memory (read every
  20 ms; a child whose memory cannot be read is stopped), past the bytes asked for, or when the
  caller goes or the deadline passes — and never waits on a pipe a process the child started may
  hold. What the child says is held to the bounds again, its first line read within 4 KiB, and why
  it would not read a clip is one name from a fixed list, which the server says in its own words.
  The fence is judged by what the child can read — nothing secret — not by what it can say: a
  compromised reader picks the pixels the model reads.

The child forces the container from the clip's first bytes (MP4/MOV or Matroska/WebM), refuses any
other file it would open, and reads only H.264, HEVC, VP8, VP9 and AV1, the decoder's name checked
before a frame is decoded, by slices of a frame (at most four threads) and never by frames in
flight; it answers a JSON line, then the frames' bytes. It runs **twice**: before the build is loaded, to read
the clip's header and count its frames from its packets — a clip it cannot read, or past the bounds
(a picture's size, D242; the seconds; 120 frames a second), refused `400` there — and, once the
request runs, to decode the frames the reader's own video processor samples (its own rate and most,
from the clip's frames and rate), thinned evenly to `max_frames` and scaled down alike so that
together they hold `max_pixels`, turned upright as the clip says it is shown. They are handed to the
processor as its video, with the metadata it writes their times from (`do_sample_frames: false`).
The request is counted as the pictures its frames are handed as: the most it may be, held to
`max_pixels` — and, where the machine's memory is the device's, the child's 1.5 GiB beside it. The clip's sound is never read: the answer says `dropped: ["audio"]` where it had any.

**A clip, for a video job** (D257, D262). The router's job runner asks one run of a job as
`POST /v1/predict` with `{"model", "inputs", "progress": true, "deadline_s"}`. The `text-to-video`
task's pipelines are named on its list — `WanPipeline`, `WanImageToVideoPipeline`, the one that
starts from a picture (`start_picture`), `WanVACEPipeline`, which draws from reference pictures
(`reference_pictures`, below), and `Kandinsky6TI2VAPipeline`, which makes the clip's sound with its
frames and starts from a picture or none (below); diffusers keeps no list of its video pipelines, so the task names them. Its inputs, each bounded by the task's shape: `prompt` (1 to 4,000 characters),
`negative_prompt`, `width` and `height` (64 to 1,920, multiples of 16), `frames` (1 to 241), `fps`
(1 to 120; 24 unsaid), `steps` (1 to 100), `guidance` (0 to 50), `seed`, and `image` — one picture,
read as a reference picture is (D242: at most 4 MB of base64, 16 megapixels declared, scaled down to a
megapixel), after every other input is checked and before the build is loaded; a build that takes no
picture answers `400` `this build takes no picture to start from`, and one whose own pipeline starts
from a picture answers `400` to a request without one (it is warmed up with a plain picture); and
`images`, the reference pictures a build that draws from them takes (below). The answer's
`outputs`: `video` (base64), `format` (`mp4`), `frames` (what the pipeline made — Wan rounds a count to
one more than a multiple of four), `fps`, `width`, `height`, `seed`, `steps`, `seconds` — and, only
for a clip with sound, `audio_rate` and `audio_channels`. **`sound`** (D376), a boolean: `false` hands back a clip with
no sound stream — a build whose pipeline makes sound and whose call takes `sample_audio` (diffusers
0.43.0's Kandinsky 6) is told `sample_audio=False` and draws none, its sound latents, audio VAE and
vocoder never run; one whose call has no such switch makes its sound and it is left out; any other
build's clip is as it always is. `true`, or none, is the build's own way. A speech-driven build
refuses `false` (`400`): its track is its clip's sound. A value not a boolean is `400`. The server's
`/v1/models` says `no_sound` among `inputs` on every text-to-video build's row but a speech-driven
one's, and the agent puts that on its models report — the word the pool reads that the engine takes
it; an older server refuses an input it does not know, and says nothing.

**A text-to-video build that also starts from a picture** (D282). Some text-to-video pipelines belong
to a family whose picture pipeline works with the very same components, where the model takes the
picture as its first frame rather than through components a text build lacks. The task's
`start_picture.built_from` names each such pipeline, the pipeline built from it, and the settings
that decide it — in the build's `model_index.json` (`index`) and in a named component's `config.json`
(`configs`), a setting left out read as null. The check (`pytorch_builds.py`, both packages) finds
them from the JSON it already reads, and the agent plans such a build with `start_picture: true` and
`picture_pipeline` (the class built from it); its own `pipeline`, `classes` and loading are unchanged,
so the class check holds and what its machine measured is kept. The server builds that pipeline only
from its own table (`PICTURE_PIPELINES`, held equal to the task's by a test) — a plan naming another
is the build's fault. Such a build takes a picture or none: from words it draws by its own pipeline
and is warmed up so; sent `image`, the picture pipeline is made for that clip from the loaded
pipeline's own `components` and settings — the same modules, nothing read from disk, nothing cast,
no memory more — in turns from the image half loaded for that turn, the prompts encoded by the text
half as always; loaded whole, the prompts encoded by the build's own pipeline. Either way the
picture pipeline is handed embeddings, never the text (its own prompt cleaning needs a library the
engine's set does not carry). The picture pipeline resizes the picture to exactly the clip's `width` × `height`,
so an app asks a size of the picture's own shape, in the multiples its model draws in (832×480 or
480×832 where that is 32); nothing crops it, and no code from the model's repository is run to.
A clip from a picture is counted and measured as any clip of its pixels and frames (D263). The
server's `/v1/models` says on each clip build's row what it takes besides text — `inputs`,
`["image"]` or `[]` — from the plan it applied, and the agent puts that on the build's row of its
models report; the pool reads it as the engine's word on what the build accepts (D143). It is never
read from the files alone: a server kept under a request while its file changed (D281) serves its
older plan, and a server before gpm-agent 0.47.0 says nothing, so nothing is said.

**A text-to-video build that draws from reference pictures** (D284). A pipeline on the task's
`reference_pictures` list draws what up to three pictures show — people, objects, a place — into a
clip of the prompt's scene. The agent plans such a build with `reference_pictures: true`, in turns as
every clip's build; it takes no picture to start from unless its pipeline does. Its input is
`images` (type `pictures`): 1 to 3 pictures, each read as a reference picture is (D242: at most 4 MB of
base64, 16 megapixels declared, 8:1, flattened onto white, scaled down to a megapixel) and at least 16
pixels on its shorter side (`min_side`: the pipeline rounds each side down to a multiple of 8), after
every other input. A JPEG carrying further images (MPF: a phone's gain map or depth map) is read by its
first, the picture itself, for every picture the server reads; an animated PNG or WebP is refused.
Any other build answers `400` `this build takes no reference pictures` before it is loaded or its
memory counted. The server hands the pictures to the pipeline as `reference_images` — never an empty
list — and the pipeline places each whole on a white canvas of the clip's size and draws it as frames
of its own ahead of the clip's, which it drops before decoding. **Memory**: the server's table
`CLIP_REFERENCES` (held equal to the task's list by a test) says how many frames each reference is
drawn as — 4 for the one pipeline on it: one latent frame, its decoder halving time twice — and a clip
with references is counted and measured on the GPU as a clip of that many more frames (D263's
figures, kept by the frames drawn; a size never measured runs alone), its frames handed back — the
server's own memory — as the clip's alone; a refusal says `(and N more drawn for its reference
pictures)`. **Its prompts**: the pipeline's own prompt encoding cleans text with a library the engine's
set does not carry, without checking it is there. The server's table `ENCODED_BY` names, for such a
pipeline, the pipeline of its family whose encoding is the same and checks first; each prompt is
encoded by that pipeline, built from the text half's own components — the same tokenizer and encoder,
nothing read from disk — at the build's own longest sequence, and the image half is handed the
embeddings and the pictures. A plan loading such a build whole is that build's fault. It is warmed up
with one plain reference of the warm-up's size, so what only references take runs once at load.
The server's `/v1/models` says on its row `inputs` `["reference_images"]` (after `"image"` where it
also takes a picture to start from), and the pool sends a job with reference pictures only to a
build that says so.

**A text-to-video build that makes sound** (D297). A pipeline on the task's `sound` list makes the
clip's sound with its frames, by the `components` the list names for it — which its library holds
optional, so the check refuses a build whose `model_index.json` leaves one out (for
`Kandinsky6TI2VAPipeline`, `audio_vae` and `vocoder`). The server's table `CLIP_SOUND` (held equal
to the list by a test) names, for each, the attribute of the loaded pipeline that says the rate of the sound it hands back — each
pipeline's own decision, since a pipeline may name another rate than its vocoder makes. Such a build is
given the clip's `fps` as `frame_rate`, which sets its sound's length; the first clip's `audio` is
read — one waveform, or one or two channels, every sample a number, clipped to −1 to 1, at a rate from
8 to 192 kHz, or the build's fault (`model_fault`, nothing handed back) — and encoded into the same
file as a stream of its own, by the sound encoder beside `CLIP_CODEC` (`CLIP_ENCODERS`' `audio`: AAC
in an MP4, Opus in a WebM, at its own rate where the encoder takes it, else the next it takes up —
Opus's 48 kHz — 128 kb/s a channel), cut to the frames' length (`frames × rate / fps` samples, the
tail a pipeline makes past its frames dropped) and never lengthened. It is fed to its encoder after
each frame, as far as the frames so far last, each piece stamped at its own sample, so the file holds
sound and frames side by side however long the clip — a muxer holds packets for a stream only up to
10 s, past which all the sound after all the frames would lie seconds apart. Any other build is never given a
frame rate nor read for sound, and its clip is as it was. **Its picture**: the task's
`start_picture.optional` names pipelines whose own call starts a clip from a picture or from none,
where each named component's `config.json` holds each `configs` setting (a setting left out read as
null) — for `Kandinsky6TI2VAPipeline`, a transformer with `visual_cond: true` and
`visual_token_type_num_embeddings: 2`, what its call requires of a picture. The check says so per
build (`optional_picture`) and the agent plans it `start_picture: true` with no `picture_pipeline`;
the server (its table `PICTURE_OR_NONE`, held equal to the list) takes a picture or none by the build's
own pipeline, warms it up from words, and counts and measures a clip from a picture as a clip of 4
frames more — the picture is drawn as one latent frame after the clip's. A build whose files say
otherwise refuses a picture before it is loaded. **Its prompts in turns**: Qwen2.5-VL and CLIP are its
text half (`in_turns.encoders`), loaded with their processor and tokenizer for each clip; the drawing
half holds the transformer, both VAEs and the vocoder. Its own encoding runs at its own longest
sequence; its call takes no padding mask with embeddings, so each is cut to its prompt's own tokens —
what the mask would have hidden from every attention — and a mask other than one prompt's tokens
first, then padding, is the build's fault. **A build distilled to draw without guidance**: the task's
`unguided.schedulers` lists the schedulers of such builds (`PiflowScheduler`); the agent plans a build
whose `model_index.json` names one `unguided: true`, and the server draws each of its clips at a
guidance of 1 — its warm-up too — answers `400` to a `guidance` over 1 (`this build is distilled to
draw without guidance`) or a `negative_prompt` before it is loaded, and measures its clips though
they run unguided. A plan saying `unguided` of anything but a clip's build, or as anything but true,
is the build's fault. **The pool is told** (D326): the server's `/v1/models` says
`unguided: true` on such a build's row, beside its `inputs` and from the same plan, and the agent puts
it on the build's row of its models report, beside `inputs`; the pool reads it as the engine's word
that the build takes no guidance, so the router refuses a job asking a `guidance` over 1 or a
`negative_prompt` when it is created where no build of the model would take it, and steers it to one
that would (hosts-routing-capacity §4.4). It is said only of a build whose row says `inputs`, and
only as true; a row without it is read as taking guidance. A server or agent older than the release
that says it says nothing, and such a job is sent, refused here, and fails `engine_refused`, not run
again — the engine's refusal stays the backstop either way, as for a picture sent to a build the
catalog says nothing of (D143).

**A picture made to speak** (D338). The task's `speech_driven` list names modular
pipelines whose clip follows a speech track — `KandinskyS2VModularPipeline` and
`KandinskyS2VDistilledModularPipeline` — each with the rate its speech encoder hears (16 kHz) and the
frames it draws at a time (125). They, and those that make a clip with its sound (D390, below), are the
task's only modular pipelines (D239's rule, widened to
blocks that give `videos` and require a picture and `audio`, read by `tools/pytorch-classes` into
`text-to-video.modular`), and on its `start_picture` list: a picture is required. The agent plans
such a build `speech_driven: true`, whole — they are not on the task's `in_turns` list, and a plan
saying turns, or `speech_driven` of anything else, is the build's fault — and `unguided: true`,
guided or distilled: neither pipeline's blocks take a guidance number (the guided one's guider
draws at its own), so the pool is told to send none (D326), and its negative prompt is not offered.
**Its input** is
`audio`, type `track`: base64 of a WAV, FLAC or MP3, at most 64 MB, 1 s to 24 hours by its header —
read as a voice sample is (D268 (2)), its kind, length, rate and channels, and **not decoded** until
its clip's memory is counted. With it `prompt` may be left out (the pipeline's own) and `frames`
passes 241 — the whole clip's frames. **The run**: refused `400` before the track is decoded where
its chunks (`ceil(frames / 125)` of 125 frames) pass the longest track the build's speech encoder
hears — read at load from the build's own processor (`processor_config.json` in its tokenizer's
folder: the feature extractor's `n_samples` at its `sampling_rate`; 300 s for Kandinsky S2V; a build
whose files do not say it is the build's fault) — where `frames` is not the track's seconds at the
clip's `fps` (one frame either way: the pipeline keeps `int(seconds × fps)`), where no `image` is
sent, or where `guidance` is over 1. Then decoded, its channels averaged, resampled to the model's
rate, clipped to −1 to 1 as float32 and handed to the pipeline with the picture; the pipeline is
called for its `videos` as numbers, and each step of each chunk is a step of progress — `steps` ×
chunks — and a point the request is checked, at its scheduler's `step` (D310). **Its sound** is the
track as sent — at its own rate and channels, encoded beside the frames as a build's own sound is
(D297), cut to the frames' length — and never marked: speech the pool made carries its own mark
(D266), and a recording an app brings is left as it is. The answer says `audio_rate` and
`audio_channels`. **Its memory** (D263): its decoder's last pass decodes the whole clip, so its GPU
figure is kept by pixels and the frames of one chunk (`min(frames, 125)`) only where it decodes in
tiles (below) — said `true`, or unset and its load found a decoder that tiles, read once it is
loaded — and by every frame otherwise; the frames handed back are counted for the whole clip,
and the track decoded beside them — its samples, read and turned, and one channel of it as it is
mixed, resampled, clipped and cast, float32.
It is warmed up with its picture and one second of silence at the model's rate. A track sent to any
other build is refused `400` (`this build takes no speech track`). **The pool is told**: the
server's `/v1/models` says `inputs` `["image", "speech_track"]` on such a build's row, and the agent
puts that on its models report — the only word the pool reads that a build follows a speech track
(hosts-routing-capacity §4.4).

**A clip and its sound from a modular pipeline** (D390; run live on a 96 GB card, 2026-12-30).
The task's `modular_clips` list names modular pipelines that make a clip's frames and sound together —
`MiniMaxH3ModularPipeline` — each with what was read of it in the library's source: the library's
workflow for a clip from words and for one from a picture, the steps that encode the prompt
(`text_steps`), those that make the sound (`sound_steps`), and the rate, frame counts, sides and steps
it draws at. The server's table (`MODULAR_CLIPS`) is held equal to it by a test. `tools/pytorch-classes`
records every modular pipeline of the library that gives `videos` and `audio` from a prompt, with the
steps and components of each of its workflows; only those the task names load.
**Its files**: the components the task's two workflows run, and no other — a repository may hold a
second transformer for a workflow GPM does not run, which is neither required nor fetched. Where a
repository holds both `model_index.json` and `modular_model_index.json` and the first names a pipeline
that is modular alone, the second is its index and the only one fetched. Such a repository may hold
`.py` files **in folders of no component of the build's**: they are never fetched, and nothing reads
them; one at the root or in a component's folder refuses the repository as ever, and a fetched tree
holding any is refused on the machine.
**In turns, always**: the text half is the components only the text steps need (its text encoder,
tokenizer and processor), the drawing half the rest (the transformer, both VAEs, both schedulers).
The need is the larger half's figure, by D235's and D290's rules, never the sum; a plan of such a build
whole, or not `unguided`, is the build's fault. For each clip the server runs the library's own blocks
of the workflow in two parts: the text steps on the text half — with a picture, put on the clip's
canvas there — then that half freed, the other loaded, and the rest of the steps run from the state the
first left. Each component goes to the device as it is loaded.
**What it draws**: a count of frames of `multiple_of` × n + `plus` between two bounds (17n + 5, 124 to
345, for H3), at one rate (24). A count asked is drawn at the next it can and **handed back cut to the
frames asked**, its sound with it — 5 s, 120 frames, is drawn as 124 — so a request may ask 108 to 345
frames; its plan's `frames` is bounded by the pipeline's most, not the task's 241. Another rate, a count
outside those bounds, a side that is no multiple of 32 or fewer than 2 steps is `400` before anything is
loaded, saying what it draws. Its steps are its schedule's points, the last with no pass of the model:
50 (its default) are 49 passes, which its progress counts. It takes no guidance and no negative prompt,
so it is planned `unguided: true` and refuses them as a distilled build does. **Its sound** is what its
blocks hand back, at the rate they say (H3: stereo, 32 kHz); `sound: false` leaves out the steps that
decode it — the frames and sound are drawn as one, so the drawing costs the same. **Its memory** is
counted by every frame drawn, a picture as 4 more; it is warmed up with its least clip, 256x256, in 2
steps. A request is checked, and stopped, once a step at its scheduler's `step` (D310). The server's
`/v1/models` says `inputs` `["image", "no_sound"]` and `unguided: true`.

**A decoder in tiles** (D338, D377): **every text-to-video build decodes its clips in
tiles by default** — its decoder's `enable_tiling()` called at load, a lower peak for the pass that
decodes a clip's frames at the cost of faint seams — wherever its decoder has one, and whole where
it has none, never refused for it. Every clip's decoder the engine loads today has one (Wan's
`AutoencoderKLWan`, Kandinsky 6's and S2V's `AutoencoderKLHunyuanVideo`, diffusers 0.43.0). It holds
for a build loaded whole, the image half of a build in turns (its text half holds no decoder) and a
speech-driven modular build alike; a picture's build is never tiled. A catalog entry's
`decode_in_tiles`, sent to the agent in `specs` and planned only where said, overrides it: `true`
tiles, and a decoder that cannot is the build's fault, never decoded whole in its place; `false`
decodes whole. Tiling also makes the decoder's encode path tile, so a start picture larger than a
tile is encoded in tiles too. The default is applied by the engine's own server where the plan says nothing, so a
pool of any release gets it. A plan saying it of anything but a clip's build, or as anything but true
or false, is the build's fault. It changes nothing the build holds on disk: its folder's name is
unchanged. **Said**: the server's `/v1/models` row of a loaded clip's build says `decode_in_tiles`,
true or false — as its entry says, else as its load found — beside its `inputs`, and the agent puts it
on the build's row of its models report, beside `inputs`. The pool reads nothing of it. **A clip's
measured figures are kept by how it was decoded** (D263): tiled clips' apart from whole ones', and a
clip is counted only by figures of its own decode. In the sizes file whole clips stay under
`by_clip`, which a server of gpm-agent 0.85.0 or older reads alone, and tiled ones go under
`by_clip_tiled`, written on every record with clip figures; a record without it was written before,
and its `by_clip` is read as tiled figures alone (a `true` build's may be tiled), an over-count where
they were whole.

It runs to **its task's own deadline**, `deadline_s` in `pytorch_tasks.json` (24 hours for
`text-to-video`, D293), never past the request's `deadline_s`; the router sends the shorter of
`videos.max_run_s` and that deadline, and waits a minute longer, so the engine's own is said. **The
pool's run limit** (D314, gpm-agent 0.67.0) takes the place of the task's or the server's own deadline
where the request carries it, longer as well as shorter: `X-GPM-Run-Limit-S: <seconds>` (above 0, at
most 7 days) or `none` (7 days, the most any request runs here); anything else is `400 bad_input`. The
body's `deadline_s` still only shortens it. Only the pool sends the header — its router drops an
application's `X-GPM-*` headers before a request reaches an engine — for a clip whose model has a
limit set (`pool.max_run_s`, or the host's entry), and on every other request its router sends here
(D324, gpm-server 0.125.0): 5 s past the router's own end for the model on this machine — its limit
where one is set, else a whole answer's wait, set or learned from its runs (D321) — so the router
gives up first and its close ends the run (a request asked with `progress` says it is there between
steps, so one that outlasts it ends here, its error the last line); `none` for a stream with no limit
set, or where it would reach 7 days. So the task's and
the server's own deadlines are the fallback behind a pool that says none. It is a header of the
request, not a verb. An engine before 0.67.0 ignores it, and stops at its task's own or the body's `deadline_s`. Asked with `progress`, it is answered
`application/x-ndjson`, chunked, one JSON object a line: `{"step": n, "steps": total}` before the first
step and after each, `{}` every 15 seconds meanwhile, and last `{"model", "outputs"}` or
`{"error": {"message", "type"}}`. The stream begins at its first line, so a request refused before
then — a bad input, a build it does not serve — is a plain answer with its status; one refused after
is an error line of the same `type`. The pool takes a `4xx` or an `error` line as the job failing — an
error of type `deadline` as `deadline`, and one of type `does_not_fit` or `not_loaded` as the `503` it
stands for, the job run again (a clip that cannot be handed back — frames of the wrong shape, over the
server's 1 GiB — is `model_fault`, the job's failure); a `5xx`, a connection cut, nothing said for `videos.event_timeout_s`
or an answer ending before its clip as the machine lost, and runs the job again elsewhere or later. A
whole JSON answer with no steps is taken too. **Its caller going away** — the app removed the job, or
the router stopped — stops it between two steps, or between two frames while they are encoded; **the
pipeline's last pass, which decodes its frames, is not stopped**, so a cancel may land only after it,
minutes later on a slow machine.

**A clip's memory** (D263): a clip's build is loaded at its whole figure, like a picture's. Before it
runs, the machine must have available, beyond the reserve and the working memory of other builds' running
requests, what the clip takes on the GPU and what its frames take in the server's own memory — 32 bytes
for each pixel of each frame, the most the frames take as the pipeline hands them back and as they are
encoded, which Metal's figure does not see, counted at one frame more than asked (D297): each pipeline
on the task's list rounds the count asked to one more than a multiple of its VAE's temporal factor from
below (`frames // 4 * 4 + 1`: 80 asked, 81 made), so it hands back at most one more. The clip, its
`frames` and its sound are what it handed back. What it takes on the GPU is kept by **pixels and frames**
— the frames asked, each size measured from what that count drew:
a size measured, at what it took; one with no more pixels and no more frames than a size measured, the
nearest such size's figure scaled down by pixels alone (not by frames), never below what a smaller clip
took, never above the build's working memory or the most a clip was measured to take. **A size never
measured here runs alone**: it waits — up to its deadline, its caller there — until no other load or
request runs in the server; from the moment it starts to wait until it ends, every other load and
picture request of another build is refused `does_not_fit` (`a clip of … runs alone`) rather than
queued, and another build's clip, loaded or not, waits for it up to its own deadline; it is counted at the
build's whole working memory and its frames, and what it took is then that size's figure, kept across
a restart in the sizes file (`by_clip`, keyed `pixels:frames`) under the same rules as a picture's —
what the process grew by from just before the run, kept whether or not the build's load was measured. A
clip that ran unguided — unless its build never draws with guidance (`unguided`, D297) — failed or was
cancelled is kept nowhere. A clip's build is always loaded in
turns (`in_turns.always`) where its halves fit, whichever is the larger — counted at the larger half's
figure, the half it holds at what its catalog entry states where it states one (D290) — its text encoder (UMT5) loaded alone for each clip: both prompts are encoded,
the encoder freed, and the frames drawn from the embeddings — so a Wan build in turns takes a
`negative_prompt`.

**A clip's encoding** (D264): the frames are encoded in the server's own process by PyAV, which the
engine's locked set carries, one frame at a time, to H.264 (`libx264`, quality 18, `yuv420p`) in an MP4
whose index is at its front, written to a temporary file of the server's own and read back; the codec
is one named constant (`CLIP_CODEC`; `libvpx-vp9` in WebM and `libsvtav1` in MP4 are the others it
knows), each with its sound encoder beside it for a build that makes sound (D297: AAC, or Opus in a
WebM). A clip over 1 GiB fails rather than being handed back. An environment without PyAV — an
owner's own Python — makes every clip build that build's error, before it is loaded.

**A build loaded in turns** (D235): a pipeline on the task's `in_turns` list whose estimate from all its
files could never fit the machine, but whose image half's (every file but its text encoders') and text
encoders' figures each could, and whose image half is the larger by those estimates, is planned with `turns` (its encoder
folders) and its image half's figure, or what this machine measured it to need in turns where that is more (kept apart, never
the pool's whole figure, and not reported to the pool). **The image half's figure** is what the build's catalog entry states it
needs in turns (`memory_in_turns_bytes`, D290) — that half held and a request's work beside it — never counted below
that half's weights as they load (D238), nor below the text half's estimate; where none is stated, D207's estimate of that
half. The text half is always its estimate, and which half is the larger is always asked of the two estimates. A build
with a stated figure whose figure in turns could never fit is counted whole at no less than it — a clip's build that
fits whole by its estimate is refused, never loaded whole below what its entry says it needs — and its refusal before
download says its figure in turns was over too. Whether a build is in turns is decided by its files, the budget and the
stated figure, never by a figure measured. A stated figure is not read for a build loaded whole, nor for a pipeline not
on its task's `in_turns` list. The server holds its image half; for each picture
it drops it, loads the text half alone, encodes the prompt with nothing recorded for gradients, frees it,
loads the image half again and draws from the embeddings. A request's peak is the most the process held at
any point of a turn that began with its image half held and ran to its end. A build in turns takes no
`negative_prompt`; what a request does not say is left to the pipeline's own defaults. The pipelines on the list are FLUX.1 (`FluxPipeline`: CLIP and T5 encoders) and FLUX.2
[klein] (`Flux2KleinPipeline`: a Qwen3 encoder, its prompt in its chat template, encoded from the layers
and at the length its pipeline's own call says; the empty prompt encoded too where the build is not
distilled, which guides with it) (D237).

**Its fit check** (D215 (1), (3), the server's share; D220): before a build loads, its figure must
fit both what is left of the budget — the working set Metal recommends for the process
(`torch.mps.recommended_max_memory()`, read before every load; until read, three quarters of the
machine's memory), less the owner's reserve and what this server's loaded builds are counted at —
and what the machine has available now (on macOS, the share of memory the kernel counts free,
`kern.memorystatus_level`, of the machine's total — what macOS can give by dropping its file cache
and compressing — less what this server's loaded builds hold idle and what a build loading now was
let in at, memory the kernel may take for free: it counts a build just loaded largely free, and one
it has compressed as used, which is then taken off twice — erring toward refusing (D305);
free, inactive and purgeable pages from `vm_stat` only where the level cannot be read (D251); the
facts read the same figures, nothing taken off) less the reserve and the working memory of the loaded
builds. **Each loaded build is counted at its figure, not at what it holds idle**, since any of them
may run a request at any moment; its working memory is its figure less what it holds idle, kept out
of what is available.
The reserve is `reserve_memory_gb` in the agent's settings; unset, a fifth of the machine's memory
and at least 4 GB. Where it does not fit, this server's builds that may yield are unloaded first,
least recently used first: only one the pool did not pin — the pool pins a build where its residency
is `pinned`, its own or the host's (D272) — never one serving a request (D215 (3));
each gives back its figure to the budget, its working memory, and what it holds to the machine.
Where what is available leaves this server's memory out — a card's free memory, `vm_stat`'s pages
— what it holds is counted given back at once, before the system shows it; with `vm_stat`'s pages
the next build is still unloaded only 30 s after the last unload (D361). Where it is the
kernel's level less what this server's builds hold, an unload gives back from nothing to all a
build holds beyond the level as read, since the level counts a build just loaded largely free and
one macOS has compressed as used (D305): builds are unloaded only where the build would fit were all
of what they hold given back beyond the level as read, one at a time, and after each the figure is
read again each second for up to 30 s (D222's wait; ended, `504 cancelled`, when its caller goes)
until the build fits — read afresh each time, never kept from before the wait; the next is unloaded
only once that wait ends, and none past the request's deadline — the wait counted from the last
unload by anyone, a request's included (D361). Meanwhile every other load waits. Nothing is unloaded for a build that would not fit even with every such build gone so
counted. Then, if it still does not fit, it is refused as `does_not_fit`, with the numbers — what
it needs (for a load sized by its picture, that picture's need, and the build's whole figure where
the budget, which is checked at it, is short too), what the budget has left, what is available
beyond the reserve and the loaded builds' working memory, what unloading the builds that may yield
would give back (their figure to the budget; their figure to what is available beyond the reserve,
up to what they hold more where the level is read), how many were unloaded for it first, and whether
the request's deadline came before more could be — as
the build's error, never loaded. Its `need_bytes` is that picture's need unless the budget would not
have the whole figure even with those builds gone, and `yielding_bytes` their figures (D273). PyTorch itself is held to
the same working set (`set_per_process_memory_fraction(1.0)`; its default lets allocations pass
it), so a load the check let through and that grows past it fails rather than swaps.

**On an NVIDIA card** (Linux, D295; one card a machine for now). The server takes PyTorch's Metal
backend where it is available, else CUDA on Linux, else loads nothing and says why — not a CUDA
build, no card seen (`torch.cuda.is_available()` false), a card below compute capability 7.5, or
a card this PyTorch has no kernels for (`torch.cuda.get_arch_list()`, where it can be read). On
CUDA every build runs on one card, `cuda:0`: the agent starts the server with
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<n>`, `n` the first card by PCI order
(`nvidia-smi`'s numbering), among those the owner leaves visible in the agent's own environment,
that its set runs on — compute capability at the set's floor (7.5 on x86_64, 8.0 on aarch64) and a
driver at its floor, by the installed version's set, else the newest the agent carries for the
processor (§3) — a number read from the machine, never text from the pool. The owner's
`CUDA_VISIBLE_DEVICES` is read as CUDA reads it: unset, every card; set and empty, none; else each
entry in turn — a number within the cards listed kept, a UUID (`GPU-…`, `MIG-…`) naming cards
otherwise, anything else where CUDA stops reading, the cards before it the visible ones. Its numbers
are `nvidia-smi`'s only under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, or on a machine of one card (CUDA's
own order is fastest first). Where the owner names cards otherwise — a UUID, or numbers in CUDA's
order — every card is looked at, the server is not pinned and the owner's setting stands: it runs on
the card CUDA puts first. The agent's facts say that card (`card`, null where none will do or the
server is not pinned), each other card it lists with why it is not used (`cards_not_used`: its
number, name and why — below the floor, hidden by `CUDA_VISIBLE_DEVICES`, its driver, or another
card used), and why the server is not pinned where it is not (`card_not_pinned`). **The budget** is
the card's whole memory (`torch.cuda.mem_get_info`; before the server runs, the agent takes
`nvidia-smi`'s figure for that card) and **what is available** the card's free memory, with nothing
taken off for the server's own builds: the card's free figure already leaves out what this process
holds there — of a build loading, only what it has allocated so far. The reserve, unset, is 1 GB. A run's peak — kept only for a load or a request
that ran alone — is the most PyTorch reserved on the card during it, its cache included: its peak
statistics reset as it begins alone (`torch.cuda.reset_peak_memory_stats`) and read after a
synchronize at its end (`torch.cuda.max_memory_reserved`, never below `memory_reserved`), before
`empty_cache` — not the reserved figure at its end, which falls below the peak when the allocator
frees its cache to retry at the limit; what the server holds now is `memory_reserved`. PyTorch's own limit is the card less the reserve
(`set_per_process_memory_fraction((budget − reserve) / total)`), set as the server starts and again
whenever the plan's reserve moves. Facts say `budget_from: "card"` and the card's `total_bytes`, and
refusals say *the card has*. **A clip's frames** (32 bytes a pixel a frame) are the machine's memory,
not the card's: they are counted against the machine's `MemAvailable` less a margin of a fifth of
its memory, at least 4 GB, and less other running clips' frames — apart from the card, which counts
only what the clip takes on it — and a clip must fit both, each refused in its own words. What a
load stages in the machine's memory before moving to the card is not checked. **A `bfloat16` build
on a card below compute capability 8.0** (which has no bfloat16 of its own) is refused: by the agent
before anything of it is fetched, from `nvidia-smi`'s capability of the server's card — and for one
already on disk as a refusal of the machine's check, so it is not reported on disk; by the server,
from `torch.cuda.get_device_capability`, as the build's fault when it reads the plan, before anything
loads.

**On an AMD card** (Linux on x86_64, D335; one card a machine for now). A ROCm build of
PyTorch answers `torch.cuda` for AMD's card, so the server runs there as on an NVIDIA card — the same
device, budget, available memory, peaks and limit — save that it refuses to start, in words, where
its PyTorch says no HIP, sees no card, or has no kernels for the card's LLVM target
(`gcnArchName` against `torch.cuda.get_arch_list()`), and no build is refused for bfloat16 (every
target the set lists has it). The server is **never pinned**: it runs on the card HIP puts first, of
those the owner leaves the agent (`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, read by HIP, not by
the agent) — the card the install's check proved the set runs on (§2.3). Until the server says its
own card's figures, the agent's budget is the least memory of the AMD cards the set runs on, the
reserve 1 GB; the facts say no `card`, `card_not_pinned` with why, and each card not used — its
target unknown, or one the set has no libraries for.

**Unloading one build when the pool asks** (D274): `POST /v1/unload` with `{model}` unloads that
build if it is loaded, idle and not pinned, and answers what it gave back (`freed_bytes`, what it
held idle); a build the plan pins is refused `409 pinned`, one serving a request or holding a request's
wait is refused `409 busy`, one the plan does not name `404`. Its files stay, it stays in the plan,
and its next request loads it again; no load or request running then is measured (D220).

**A build that could never fit is not fetched** (D220): before any weights move — after the JSON
check, when the files chosen and their sizes are known from the listing — a build whose figure is
over the machine's budget less the reserve is the build's error, `does_not_fit` with the numbers:
nothing fetched, nothing reported on disk, the host's reason and the event
`agent_model_does_not_fit` as for a refused load. The budget is Metal's working set once the server
has said it, else three quarters of the machine's memory — on an NVIDIA card the card's memory (D295). A build that would fit the machine empty
but not now is fetched; its load waits for room.

**Requests**: `POST /v1/predict` with the task's inputs, checked against its shape — a declared
name, of its type, within its bounds, the required ones there; text with no bound of its own held
to 4,000 characters; anything else `400` — and the predict contract's answer (D178): text to image
gives `image` (base64 PNG), `seed` (chosen when not given), `width`, `height`, `steps` (the
pipeline's own default where not given) and `seconds`. An input the build's pipeline does not take
is refused. **A speech build (D268) is asked on `POST /v1/speech` alone** and refused on
`/v1/predict` before it is loaded: its plan entry carries its task's speech shape, its `deadline_s`
(300; the fallback behind a pool that says no run limit of its own, D324), the parts its files hold (`watermark` always, `hebrew` where fetched) and its built-in
voices, and no predict shape. Its `voice_sample` (set only by the router) is read only as WAV, FLAC
or MP3 — kind, length, rate and channels from its header, bounded before it is decoded, then decoded
by libsndfile, refused unless it opened it as that kind, and no further than its header said (an
MP3 may decode up to four frames short: its encoder's delay and padding) — and written afresh for the
package to read; its transcript (`voice_sample_text`) has its Hebrew read as the text's is — in Latin
letters with no stress mark, the step run on it too, its whitespace kept (D287, D291). It answers `audio` (base64, in `format`), `format`, `sample_rate`,
`audio_seconds`, `seed`, `hebrew` (whether the Hebrew step read the text: each Hebrew word the app
wrote no mark on is pointed by Phonikud, with its stress and spoken shvas — run once, on the whole
text with the app's marks taken out, and not at all where the app pointed every word — while each
word the app pointed keeps its pointing, D267, D279; all handed to the model as Latin letters,
D275, D286, with no stress mark — the reading's acute accents are left out, while Latin the app
wrote itself keeps its own, D291), `watermarked` (always true: the AudioSeal mark is applied after
the speech and its speed, before it is encoded, and no input reaches it, D266) and `seconds`. Every
silence *inside* the speech longer than 0.35 s is shortened to 0.35 s before its speed and its mark —
its middle cut out, a 10 ms fade each side; the silence before the first sound and after the last, and
every shorter pause, are left as they are, and an answer with no sound is left whole (D285).
**A speech request is stopped** when its deadline passes or its caller goes (`504`): between its
stages, and inside the speaking once a generated patch — before the model's decoder of patches, which
the package's generation passes through once a patch, by a hook set for that call alone and taken off
however it ends (D312). The watermark, the speed change and the encoding of the finished speech
run to their end.
**Asked with `"read_as": true` among its inputs** (D280) it answers `{"read_as", "hebrew"}`
instead — the text it would hand its model, decided by the same code as its speech (so with no
stress mark, D291), and whether the Hebrew step read it — its other inputs held to the same shape and its voice to the build's; nothing
else is run, nothing marked. It is an input so that a server before it refuses it as one it does not
know, never speaking instead. It takes neither the build's worker nor any request's memory check: it
runs the Hebrew step alone, which takes turns only with a speech request's own pass through that
step; the step's model is part of what the build is counted at, and one pass over at most the task's
500 characters is not counted beside it. A pass begins and ends as a request does, so a load or a
request beside it keeps no measured figure, and gives the cache back after it; while a clip of a
size not yet measured runs alone it is refused `does_not_fit`, as every request is (D263). The build
is loaded for it — waiting for another load as any request does — only where its text needs the
step's model (Hebrew without marks, on a build with the step); any other text touches no device.
`read_as` other than `true` or `false`, or `true` with `ask`, is `400`; on `/v1/predict` it is an
input no task takes. Its sizes record names the task's packages' versions too (D265 (5)).
**A sound build (D347) is asked on `POST /v1/sound` alone** and refused on `/v1/predict`
before it is loaded, as a speech build is; a build of another task asked there is `400`. Its plan
entry carries its task's sound shape (`sounds`) and `deadline_s` (600), and no predict shape; its
pipeline is one the server makes sound with (`StableAudioPipeline`), loaded whole. It is given the
words alone — never the pipeline's own recording argument — the length asked as the pipeline's own
(`audio_end_in_s`), refused by name past the model's longest (its transformer's sample size × its
decoder's hop length ÷ its rate), and a seed drawn where none was asked; a `steps`, `guidance` or
`negative_prompt` its pipeline does not take is refused by name. It is stopped at the first step
after its caller goes or its deadline passes (D312's rule). It answers `audio` (base64, in
`format`: `wav`, `flac`, `mp3` or `opus`), `format`, `sample_rate`, `channels` (one or two, the
model's own), `audio_seconds`, `seed`, `steps` and `seconds`. The speech writer serves both: samples
in one channel or two, held `(frames, channels)`, each channel resampled along time where needed;
Opus always at 48 kHz. `progress` is refused on `/v1/sound`: a sound comes whole.

**An enhancement build (D359) is asked on `POST /v1/enhance` alone** and refused on every
other path before it is loaded; a build of another task asked there is `400`. Its task names its
networks, each from a package of its own that the locked set pins, named on the task with the
module it is imported as (D360, D363: RE-USE's `SEMamba` from `semamba-torch`) — GPM
carries no network's code; the server imports a network's package by its own closed table, held
equal to the task's, and an engine whose Python does not hold it refuses the build at its load, by
name — unless the agent holds the build back while the engine moves to a set that pins it (§2.3,
D367) — and the build is one repository at one commit
whose `config.json` and safetensors weights at the root are the only files fetched — its makers'
scripts beside them never are, and only for this task is a repository holding `.py` files a build; a
network that re-synthesises the voice is fetched with `watermark/` and never loaded without it.
Float32, no variant. The network's `config.json` is read as data, each field it is built from held to
bounds and nothing else allowed; its weights fill it by name, every tensor its own and every one of
its own there. Its plan entry carries an `enhancements` shape, `deadline_s` and `marks` (whether its
answers carry the watermark), and no predict shape. `audio` is a WAV, FLAC or MP3 file as base64 —
read from its header, 0.5 to 600 s, at most 54 MB — decoded as the kind its header says, mixed to one
channel, cleaned at its own rate and length (windows of 5 s, or 80,000 samples where fewer, half a
window apart, joined by a Hann window's weighted sum), marked where `marks`, and written in `format`
(`wav`, `flac`, `mp3` or `opus`) in one channel — Opus at 48 kHz, an MP3 at 48 kHz where MP3 holds no
such rate. It answers `audio`, `format`, `sample_rate`, `channels` (1), `channels_in`,
`audio_seconds`, `watermarked` and `seconds`; it is stopped between the network's blocks when its
caller goes or its deadline passes, and warmed up by a whole window of silence at 16 kHz, so what it
is measured at loading is the most a request's window takes. A recording it could not clean by its
deadline, its windows counted at what a whole window last took, is refused before it starts; the
recording decoded and three copies of its length are counted beside the build. A marked answer says
`watermarked: true`, which the pool says as `X-GPM-Watermarked`. `progress` is refused on `/v1/enhance`.

**A cutout build (D386) is asked on `POST /v1/cutout` alone** and refused on every other path
before it is loaded; a build of another task asked there is `400`. Its task names its networks, each
from a package of its own that the locked set pins, named on the task with the module it is imported
as (D386: BiRefNet's from `birefnet-torch`, MIT, which depends on PyTorch and torchvision alone) —
GPM carries no network's code (D363); the server imports a network's package by its own closed table
(`CUTOUT_NETWORKS`), held equal to the task's, and an engine whose Python does not hold it refuses the
build at its load, by name — unless the agent holds the build back while the engine moves to a set
that pins it (§2.3, D367). The build is one repository
at one commit whose `config.json` names the network among its `architectures`; the agent reads that
file into memory, as data, and never writes it to the build's folder or anywhere on the machine —
its `auto_map` names code nothing imports — and **its safetensors weights at the root are the only
file fetched**; the repository's scripts are never fetched, and only for a task of networks (this
one and `enhance-audio`) is a repository holding `.py` files a build. On the machine the build's
folder is held to exactly those weights. **The weights' tensors are held to the network's**: the
task says its `layout` (the count of its tensors and the sha256 of their sorted names and shapes,
their types aside), and the file's header is held to it before the weights move (a header the hub
does not give is let through there) and again on the machine, where one that cannot be read refuses
the build; a variant of another layout is refused by name. Float32, no variant. The package builds the network with no memory (PyTorch's meta device); the server makes it
on the device and fills it from the weights with its own filler, by name — every tensor its own and every one of its own there, nothing else allowed. Its plan entry
carries a `cutouts` shape and `deadline_s`, and no predict shape. `image` is a PNG, JPEG or WebP
file as base64 — at most 54 MB, its declared size at most 16 megapixels and no side more than eight
times the other, read before its pixels are, one still picture — turned as its camera says, laid on
white where transparent, resized to the network's square (1024 by 1024, Pillow's bilinear),
normalised by the package as the network was trained, and its mask — the logits' sigmoid, by the
package — resized back to the picture's own width and height. `output` is `rgba` (the default: the picture with the mask as its alpha) or `mask` (one
8-bit channel); both are answered as PNG. It answers `image` (base64), `format` (`png`), `output`,
`width`, `height` and `seconds`; it is warmed up by a white picture of the network's size, so what
it is measured at loading is what any request takes on the device. A greyscale picture deeper than
8 bits (a 16-bit PNG) is scaled to 8 bits, never clipped. Beside the build are counted 28 bytes a
pixel of the picture's own size (the picture decoded and turned, its mask in float32 and 8 bits,
the picture with its alpha, its PNG), the request's base64 and its decoded bytes, and the network's
input.
`progress` is refused on `/v1/cutout`.

**A load started by a request naming its picture's size** needs, of the machine's
available memory, the larger of the load's own peak and what the build holds plus what that size
takes, where both load figures were measured (kept in the sizes file); else, and always against the
GPU budget, its whole figure. A load that was not measured is taken to hold what an earlier load was
measured to hold, else its whole figure (D234). One worker per build: a second request to a build
waits for the first. **Before it
runs**, the machine must have available beyond the reserve what the request may take beyond what its
build holds (D233): for a picture size seen before, the most a request of that size took — one that
answered, ran alone and ran with guidance above 1; for a size never seen but smaller than one that
was, the nearest larger size's figure scaled down by pixels; either way never below what a smaller
size took; for a larger size, or a request naming no width and height, the build's whole working
memory. The figures are kept across a restart in `pytorch-plan.json.sizes.json` beside the plan,
for a build only while it is the same build loaded the same way on the same libraries' versions — what a request may ask of it (its inputs) is no part of that (D242). Beyond that, it must have the
working memory of every other build with a request running, counted whole, since what each has
taken cannot be told apart. Where it has not, this server's builds that may yield — the same as
for a load: loaded, not pinned by the pool (D272), no request in it, and never the build the request
is for — are unloaded, least recently used first, one at a time, where unloading all of them would
cover the shortfall: each gives back what it holds, up to twice that where what is available is the
kernel's level less what the builds hold (D305); where they would not cover it, none is (D361).
The figure is read again each second for up to 30 s (D222): macOS counts memory a load, a request or
an unload just gave back available only once it has aged those pages from active to inactive, some
20 seconds later. A reading taken before any unload — this server's, by any request, clip, load or
the pool — is read again before anything is decided on it; on memory the machine shares, no request,
clip or load unloads another build, nor is refused for want of one, until 30 s after the last unload
(never past its own deadline), so two callers short at once do not unload two builds where one does;
on a card, whose free memory shows an unload at once, nothing waits; past the request's deadline
nothing is unloaded. A clip's check unloads the same way where the device is
short (not for its frames on a card, which are the machine's memory). Only when the wait ends with no
room, or when the request's deadline comes, is it answered `503 does_not_fit` with the numbers rather
than run into swap — in words, saying how many idle builds were unloaded for it first and what
unloading those still loaded would give back, and as figures under `error.memory` (`need_bytes`,
`available_bytes`, `reserve_bytes`, `kept_bytes`, and `yielding_bytes` — what the idle builds that may
yield hold — where any may; a refused load adds `budget_bytes` and `counted_bytes`, its
`yielding_bytes` their figures), which the router writes into the request log (D261); a caller that
goes meanwhile ends the wait as `504 cancelled`. For 5 seconds after
a request was refused at the end of a whole wait, the requests queued behind it on the same build
are checked once and refused at once, not made to wait in turn, unless an idle build is unloaded for
one, which waits again for its room. A build with no request seen goes
by its load's figure or the plan's (D220). **After a request** — answered, failed or cancelled — its peak
is read, kept for its picture's size where it ran alone (D233), and the cache emptied, and emptied again once a failure's exception has been handled. Each
request
runs to the pool's run limit where its router says one (`X-GPM-Run-Limit-S`, above; on every request
since D324), else a deadline of 10 minutes, or its task's own where the task names one (a clip's,
above; speech's), the fallbacks behind a pool that says none — never
past a `deadline_s` the request sends (a positive number of seconds, else `400`) — its wait for another
build's load and for the worker included; a load once begun runs to its end — and is stopped
between steps, in every stage of its call, when the deadline passes or its caller has closed the
connection (`504`). **Where each step is checked is a rule read from what the call takes, not a list of
pipelines** (D312): its step callback (`callback_on_step_end`); else the library's older one
(`callback`, asked every step); else at its scheduler's `step`, as a modular pipeline is (D310, above);
else before each pass of its model that denoises. The first stage of a pipeline of two — its prior — is
checked by that stage's own callback (`prior_callback_on_step_end`), else at its `prior_scheduler`'s
`step`. What the server sets on the pipeline is set for that call alone and taken off however it ends;
a deep copy the pipeline makes of its scheduler during the call steps itself, checked; a call that ends with
no step checked is said in the server's log. At each of these — a picture's or a clip's step, of
either stage — the runner first waits for the work queued on the device (D311): on a Mac, PyTorch's
Metal backend queues a pipeline's steps without waiting for them, so the check is made where the GPU
is, not where the host got to; on an NVIDIA card, whose queue of launches is bounded, nothing is waited
for. A check that follows no work on the device (a clip's frame encoded, a voice's stage) does not
wait: the wait is the whole device's; nor does an answer's token or a voice's patch, whose generation
reads each one back on the host already. A step already on the device, and the decode after the last
step, run to their end. `404` for a build it does not serve, `503` for one that does not fit
(`does_not_fit`) or would not load, `413` for a body over 1 MB (the connection then closed).

## 2.2 The router in front of several engines (D96)

The agent's archive also carries a **router**: one endpoint on the machine in front of several
engine processes, so an engine that serves a single model per process can still hold a whole set
on one machine while the pool dials one URL.

**It is not the agent.** It runs as a separate process on its own port, started by the machine's
own start-up, and carries inference traffic and nothing else. The agent's protocol stays a closed
list of verbs and the agent stays off the request path; they share an archive because that
archive is already on every host the pool creates.

| | |
|---|---|
| Routes by | The `X-GPM-Model` header the pool's router sets to the build it chose (D144), so an upload is routed without its form being parsed; without it (an older router), the JSON body's `model` field. Against a file the machine's start-up wrote mapping model to its upstream, or to one per copy — re-read as it changes |
| Forwards | `POST` on these paths only, each by its exact name: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/rerank` (D142). Any other path is `404 path_not_served` and reaches no engine — including the engines' routes that load or unload models and adapters |
| Between copies | The one with the fewest requests in flight from the router; a copy that refuses the connection is passed over for the next, since it never saw the request (D107) |
| Translates | **Nothing.** The request leaves as it arrived, byte for byte, with only the upstream chosen; the pool's `X-GPM-*` headers end here but `X-GPM-Run-Limit-S`, how long the request may run, which is the engine's to read and goes on to it (D324, gpm-agent 0.69.0); the engines here, vLLM and Ollama, do not read it |
| Streams | A JSON request as its `stream` field says; an upload's answer always, with the engine's status and type, since whether it streams is a field of the form |
| A caller that goes | Until the engine's answer begins — a whole answer awaited, or a stream whose engine sends its headers only at its end (an upload's transcript; Ollama's) — the wait is raced against the caller's connection, and a caller that closes it ends the request to the engine at once, its connection closed, so the engine sees its own caller go (D312); answered `499`, to no one. Once an answer streams, the stream's end on the caller's going closes it the same way — and a relayed answer ends its request to the engine however it ends, listening for its caller's close whatever ASGI version its server speaks (D322) |
| Waits | For an inference answer, **as long as its caller does** (D322): no read limit of its own, whole or streamed, nor on the wait for a free connection to an engine. Its caller, the pool's router, bounds its own read — the wait for a whole answer per model and host (D321), `pool.upstream_read_timeout_s` for a stream's silence — and closes its connection when it gives up, which ends the engine's request (the row above). Connecting to an engine and sending it the body: an hour each. What it asks an engine for itself — `/health`, `/metrics`, `/v1/models`, and in front of Ollama `/api/version`, `/api/tags`, `/api/ps` — 5 s, `/api/show` 30 s |
| Bounds | A body over 65 MB — above the most `pool.max_request_mb` may be (64 MB), with room for what the pool adds when it rebuilds an upload's form to name the build — is `413 request_too_large`: refused on its declared length before it is read, and counted while it is read |
| Errors | `{"error": {"message", "type"}}` in fixed words — never the model, header or path a caller sent, nor an exception's text, which go to its log: `path_not_served` and `model_not_found` (404), `request_too_large` (413), `upstream_unavailable` (502) |
| `/health` | 200 only when **every** engine behind it answers — every copy of every model. A machine serving two models of three is not one the pool can call ready, nor one serving a model on one card of two |
| `/v1/models` | The union, so the pool sees one host holding a set; a model with copies once every copy answers |
| `/metrics` | Every engine's, labelled and concatenated — not summed, because a sum of cache fractions means nothing. The pool sums running and waiting across them and takes the fullest cache |

The pool names a model, in a header. It never names a port, a path or a command.

**In front of one Ollama server per card** (`proxy --engine ollama`, D190) the upstreams are whole
Ollama servers, each serving every model on the machine's disk, listed in the file whoever started
them wrote (`copies.json`, §2.4) — loopback URLs only. It differs from the above in these:

| | |
|---|---|
| Routes | To the server with the fewest requests in flight, whatever model a request names; one refusing the connection is passed over |
| Forwards | `POST` on `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses` and `/v1/messages` only, each by its exact name, every answer relayed as it comes. Never Ollama's `/api/pull`, `/api/delete`, `/api/create`, `/api/copy`, `/api/push` or `/api/blobs/…`: `404 path_not_served` |
| Answers itself | `GET /api/version` and `/` and `/health` only when every server answers, else `503` naming the card that did not; `GET /api/tags` and `/api/ps` with the models **every** server lists, each `/api/ps` entry as the server with the least of it on its card lists it (D192); `POST /api/show` from the first server, its body bounded at 64 KB |

## 2.3 Installing and running engines on the owner's machine (S9, D150–D154)

On a machine its owner gives it — `install_engines: true` in the agent's own settings, which
`gpm-agent init --install-engines` writes and the pool cannot change — the agent installs the
engine it manages (Ollama, whisper.cpp, and on Linux with an NVIDIA card vLLM), runs it, and keeps
it at the version the pool asks for. Hosts the pool rents run the engine their image carries,
except an engine only its agent installs — ONNX Runtime and PyTorch (providers §11) — whose agent
is set up so and installs it the same way; there the pool holds nothing until a version runs
(D304).

**It runs the engine itself**, as it runs whisper.cpp's server (D148): `ollama serve` on
loopback at the engine URL's port — or, on a machine with more than one NVIDIA card, one per card
behind the router (§2.4) — with the models directory and the pool's numbers (workers,
models held, context) as its environment, built here from integers. A restart or new settings
need no command from the owner. An engine on the port that the agent did not start is reported
(`engine.foreign`) and left alone: the agent never stops a program it did not start, so a
machine moving to an agent-run engine has its own copy quit first by its owner. Its own server is
known after an agent restart, and stopped, as whisper.cpp's is: by running exactly the argument
list recorded for it, on the port recorded for it (another agent's `ollama serve` on another port
runs the same command, and is not it), looked at again on every pass and afresh whenever the
agent decides whether to start it, and with its whole process group (process tree, on Windows).
On Windows, where a process number goes to the next program at once, the time Windows says the
process was created is recorded at its start and compared, in one call, instead of reading its
command line through PowerShell. A look that could not be made — a command that failed or ran out
of time — is no answer: the last one stands, and a server that cannot be looked at is neither
signalled nor forgotten — just after the agent restarts there is no last one, and the engine is then neither
loaded nor failed, nothing is started in its place, and the next look decides (D391). Only what the
command writes on its standard output is read, and a name in parentheses, which macOS's `ps` prints
for a process whose arguments it cannot read, is a look that could not be made.

**A server the agent lost hold of is taken back (D391).** A record whose process is gone — or whose
number is now a process this user may not signal, which is never one the agent started — is forgotten.
One whose process runs and reads as another's is not signalled; its record is kept, marked `disowned`,
and the agent's log says what was read, never the arguments. While the agent holds no server — before
it starts or stops one, and when its port is answered — it looks at the process recorded again, and holds it if
it reads as its own now; else it holds the one process of its user that runs exactly the recorded argument
list as the leader of a session of its own, as the agent starts them, where there is exactly one. Then
a restart asked for stops and starts it as any other, one no longer wanted is stopped, and a switch to
another version that finds it running still is not made, and is not held against the new version. While a
process recorded cannot be looked at, nothing is started, and the engine's error says so. Whatever else answers is another program's,
reported and left alone. `ollama serve` names no port and may be another agent's, so there — and on
Windows, where a number and a creation time name a process — only the process recorded is looked at.
vLLM is known by its launcher's list, in which a process that could not be looked at stays. Why a
server stopped is its exit code and the last line of its log naming an
error, never a line about a request. The log begins afresh at every start; the one before is kept
beside it (`ollama.log.1`, likewise `whisper-server.log.1`), its last 20 MB at most.

**Its environment is a list, never everything less a few.** A program the agent starts — Ollama,
whisper.cpp's server and its `--help` check, the build's `cmake`, pip, and the build's looks at
`xcode-select` and `nvidia-smi`, and the check whether a vLLM version's interpreter imports its
audio extra — is given of the agent's own environment only `PATH`, `HOME`, `USER`, `LOGNAME`,
`SHELL`, `LANG`, `LC_*`, `TMPDIR`, `TMP`, `TEMP` and `TZ` (on Windows also `SystemRoot`,
`SystemDrive`, `windir`, `LOCALAPPDATA`, `APPDATA`, `USERPROFILE`, `ProgramData`, `PATHEXT`,
`COMSPEC`, `NUMBER_OF_PROCESSORS` and `PROCESSOR_ARCHITECTURE`, in any case), and the cards' own
settings — `CUDA_*`, `NVIDIA_*`, `HIP_*`, `ROCM_*`, `ROCR_*`, `HSA_*`, `GPU_*` — as the owner set them; then
what the agent writes itself: the address, the models directory and the pool's numbers. So no
credential the agent was started with — a provider's key, a token — reaches a program it
downloaded, and no `OLLAMA_*` setting reaches Ollama but the ones the agent writes. The proxy and
CA file the agent's own fetches use (below) are given only where a program fetches: to the Ollama
server it runs, for its pulls, and to pip, as arguments. On Windows the commands the agent runs to manage its engine — `taskkill`, PowerShell, a
build or a check — open no console window: at logon it runs under `pythonw.exe`, which has none.

**Where it fetches from** (D333) is the machine administrator's word, never the
pool's: five settings of the machine's, each standing for a name the agent reads from its
environment — `hub_endpoint` (`HF_ENDPOINT`: every listing and file fetched from the hub),
`package_index` (`GPM_PYPI_INDEX`: an index, or the absolute path of a directory of wheels, for the
locked sets and whisper.cpp's cmake), `releases_api` (`GPM_GITHUB_API`: Ollama's and whisper.cpp's
releases and whisper.cpp's source), `ca_file` (`SSL_CERT_FILE`: the CA certificates every fetch
trusts, in place of the public authorities) and `https_proxy` (`HTTPS_PROXY`: the proxy every https
fetch goes through, but those to this machine's own addresses). Unset, the public source is used
and `as_file` leaves the setting out. A mirror and the index are https addresses — plain http only
on loopback — the proxy an http(s) address alone; none may carry a user name or password or a
query, and a CA file and a directory are absolute paths (`~` expanded), or the settings do not load.
As `gpm-agent serve` starts, each setting is put into the agent's own environment under its name
**where the environment holds none** — the environment wins, said in the log — and with a proxy,
`NO_PROXY` is set to this machine's loopback names where the environment names none; a CA file that
cannot be read as certificates stops the start. So the agent's own fetches (httpx) use them; pip is
given `--cert` and `--proxy` (not for an index on loopback, a directory, or a host the environment's
`NO_PROXY` exempts; a proxy address carrying a password is refused, since pip's command is logged);
the Ollama server the agent runs is given `HTTPS_PROXY`, `NO_PROXY` and `SSL_CERT_FILE`, for its pulls;
no other program it starts is given any, but the owner's `restart_command`, which runs with the
agent's environment as it always did. The checks do not change: a locked set's wheels against the
digests GPM's release recorded and the agent carries (`--require-hashes`), so an index can only
fail to serve; an engine's files against the digests its release listing gives, and a hub file
against the sizes and digests the hub's listing gives — listings the mirror serves, so a hub or
releases mirror is trusted as the public source is, and is sent the hub's or GitHub's token where
the agent has one. No verb carries a source. **At setup**, `gpm-agent init` checks every source named
on its command line (`--hub-endpoint`, `--package-index`, `--releases-api`, `--ca-file`,
`--https-proxy`) before anything is written: each answers over HTTP below 500, its certificate
verified against the CA file named (a mirror checked before a proxy or CA file was asked for is
checked again with it) — reached as an agent given only its settings would, never
through the shell's own environment. For a new agent at a terminal, or with `--check-sources`, it
also tries the public sources its engines need (the hub for every engine whose agent fetches
weights; the index and the releases for the engines it installs) and, where one cannot be reached,
asks at a terminal for a proxy and a CA file, tries again, then asks for the mirror, checking each
answer; without a terminal it refuses, naming what it could not reach and the options, and writes
nothing. It says, where Ollama's registry cannot be reached, that Ollama's models are placed on the
disk (no mirror is named for them). `gpm-agent sources` shows, checks (`--check`) and changes them
for an agent already set up (`""` unsets one), and starts again an agent that starts with the
machine. The guide is [docs/on-prem.md](../on-prem.md).

**The hub's token** (D307) is the machine owner's, never the pool's: `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) in the agent's environment, else the first line, stripped, of the file
the machine's setting `hub_token_file` names — an absolute path (`~` expanded), or the settings do
not load; unset, there is no file. The environment wins. The file is read at each use — each
request to the hub's own host in a listing or a fetch, and `pytorch`'s ask at start of what the
token may do — so a token rotated in it is used without a restart; and once as the agent starts,
to say what is wrong with it. A file that does not exist, is not a regular file (a pipe or a
device is never read, nor waited on) or cannot be read, or whose first line is empty or not one word of visible
ASCII, gives no token: said once in the log while it lasts, naming the path and never what it
holds, and a `401` or `403` from the hub's own host then says *needs HF_TOKEN in this machine's
environment, or a readable hub_token_file in the agent's settings* (where a token was sent, that it
was refused: expired, or its account not granted the repository). A file other users of the
machine can read or change (on Windows: one outside the profile) is used, and said once in the
log, with `chmod 600`. Its
token is never put into the agent's environment — so no program the agent starts could inherit it
— never logged, in the facts or any answer, or on a command line, and is sent only where
`HF_TOKEN` is (§2.1, "Every fetch from the hub"). It serves every engine whose agent fetches from
the hub — vLLM, whisper.cpp, ONNX, a container build's weights and `pytorch` — and is on no verb.

**Where from** (D152) — only the engine's official repository, through a table inside the agent:

| | macOS | Linux | Windows |
|---|---|---|---|
| Ollama | `ollama-darwin.tgz`, signed by team `3MU9H2V9Y9` | `ollama-linux-<arch>.tar.zst`, with `-rocm` on AMD | `ollama-windows-<arch>.zip`, with `-rocm` on AMD |
| whisper.cpp | Built from the tag's source: static, Metal | Built from the tag's source: static, CUDA where `nvcc` is, else CPU | The release's archive: CUDA 12.4 or 11.8 by the driver, else BLAS |
| vLLM (D157, D158) | — (Ollama under `auto`) | PyPI's wheels from the version's locked set, NVIDIA cards of compute capability 7.5 or higher | — (Ollama under `auto`) |
| `pytorch` (D216, D218, D294, D335) | PyPI's wheels from the version's locked set: PyTorch with its Metal backend, Apple silicon, macOS 14 or later | PyPI's wheels from the version's locked set: PyTorch with CUDA 13, its libraries as wheels, x86_64 and aarch64, one NVIDIA card at the set's compute capability (7.5 on x86_64, 8.0 on aarch64) and the set's driver; else, on x86_64, PyTorch's ROCm build from PyTorch's ROCm index and AMD's runtime as wheels, an AMD card of a target the set has libraries for | — (a later release) |
| ffmpeg | Homebrew, at `init` | apt or dnf, at `init` | winget, at `init` |

Every file is checked against its release's published digest; on macOS, every Mach-O program
and library — thin or universal, 32 or 64 bits — is also checked against one code requirement,
`codesign --verify --strict -R='anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6]
exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate
leaf[subject.OU] = "3MU9H2V9Y9"'`: a Developer ID Application certificate of the pinned team,
through Apple's Developer ID intermediate, anchored at Apple's root. Its exit code is the whole
answer — no output is read, so nothing a file's name prints can pass for a team — and the team is
taken only from the agent's table, in its own form (ten capitals and digits). An ad-hoc signature,
a certificate anyone made, and Apple's own programs all fail it. Archives unpack only into their
own directory (no absolute paths, `..`, links out, or control characters in a name); no install
script runs.

**Never past the owner's free-disk floor.** Before anything of a version is fetched, it must fit on
the engines' volume and leave `min_free_disk_gb` free: an archive counts four times its size —
itself, kept until the version is whole, and what it unpacks to, up to three times it — and a build
from source 2 GB, an estimate (its source, its build tree, about a gigabyte for CUDA's kernels, and
cmake from PyPI). Otherwise the version is refused, `error` saying the sizes. A version that could
not be fetched or staged — for room, a cut download, a check that failed — is tried again after
five minutes, then twice as long after each failure in a row of the same version asked for, up to
six hours; once one is staged, or another version is asked for, the wait starts again from five
minutes. A source build reads the tag's commit from the repository and fetches the archive of that
commit, with `cmake` from PyPI's official wheels where the machine has none, at low priority.

**Versions side by side** (D153). Each version lives in its own directory under the engines
directory — `~/Library/Application Support/gpm/engines/<engine>/<port>/<version>` on macOS,
`~/.local/share/gpm/engines/…` on Linux, `%LOCALAPPDATA%\gpm\engines\…` on Windows — beside the
agent's record of which is running, which is staged and which came before, and of the server it
started. By engine and by the engine URL's port, so two agents on one machine (two Ollamas, or two whisper.cpp
servers, one build each), or two engines of one agent, never share a record nor remove a version the other runs. The running
version and the previous one are kept; older ones are removed — in a thread, so the agent keeps
answering while gigabytes go. *Set engine version* names the version wanted; the agent resolves
`latest` from the repository at most every six hours, stages a newer version in the background
while the engine keeps serving, and switches only when asked to. One request is looked at at a
time, so two at once never start two jobs. Asked again without a switch while its job is in
hand, it answers with where the versions stand (`working` saying the step) and starts nothing: the
pool asks `latest` on every pass while a rented machine's engine installs (D304). Where the pool's
last word was `latest` for an engine whose versions the agent carries (D240) and the newest is not
on disk — a set newly added in the agent's own release — the agent stages it at its next look
(every 30 seconds, and as it starts), before the pool's next pass asks: the same ask, within every
bound of it (the engine its own, the free-disk floor, a version that did not start here, the wait
after a failure), and never a switch (D367). Switching stops the running server, starts the staged
one and waits for it to answer; a server that does not answer is stopped and the previous started
again, at once. A server that cannot be stopped — an error from the system — is a switch that did
not happen: said in `error`, the new version left staged, and the one before started again if it
stopped after all; a restart that cannot stop it says so too. A restart takes the version to start
only once nothing else can start or stop the server, so one that waited for a switch starts what
the switch left running.

**Forward, and back one step** (T35). A version older than the one running is refused — `409
older_than_running`, the reason also in `error` — unless it is the previous one, which is a
rollback. A `latest` older than the one running (a release withdrawn, or a version asked for by
name that is newer) is ignored, and `error` says so. Versions are compared by their numbers, part
by part (`0.9.0` before `0.10.0`), a pre-release before its release.

**whisper.cpp's build** (macOS, Linux) runs `cmake` configure and `cmake --build … --target
whisper-server -j <half the cores>` at low priority (`nice -n 10`), logging to
`<engines>/whisper-cpp/logs/build.log`, in a work directory removed afterwards; the program must
then answer `--help`. `cmake` is the machine's, or 4.4.4 from PyPI in a private environment under
`<engines>/.tools/`, installed with `--require-hashes`. A compiler is required — Xcode's
command-line tools, or `c++` and `make` — and its absence refuses the version, naming `gpm-agent
prerequisites`, before anything is fetched. Switching whisper.cpp keeps the model file it was
serving and starts the new program with it, with the same arguments and uploads directory
(§2.1), emptied as the server stops and before it starts; with no file held yet, the check is
`--help`.

**`pytorch`** (an Apple-silicon Mac, or Linux with an NVIDIA card; D216, D218, D294) is installed
as ONNX Runtime's and vLLM's are: a
private Python environment per version under `<engines>/pytorch/<port>/<version>/`, a version
named by its PyTorch version — or, where its set was revised after a release carried it, that and a
fourth number (`2.15.0.1`, D240), which a machine moves to as to a newer version — filled only from that version's locked set for the agent's Python
(3.11–3.14) — every wheel pinned with its sha256, one wheel to a pin, resolved from PyPI alone
(`tools/pytorch-lock`, run by GPM's release) — with `pip install --require-hashes --only-binary
:all: --no-deps --isolated`, from one index (`--index-url`; `GPM_PYPI_INDEX` as for vLLM), and the
pool's own server copied beside it. A set holds PyTorch, diffusers, transformers, safetensors and
accelerate, and what the tasks' classes need — scipy, sentencepiece, protobuf, Pillow, and
torchvision (transformers' video processors, which some text processors hold, D240), and torchsde
(without which diffusers does not export its SDE schedulers, `CosineDPMSolverMultistepScheduler`
among them: from 2.15.0.4, D356), and PyAV (`av`, a clip's encoder, D264) — with what those
depend on — and the **model packages** admitted each by its own decision (D265, D266: `voxcpm` from PyTorch 2.15.0.2, `audioseal` and PyAV from 2.15.0.3;
D363: `semamba-torch`, the `enhance-audio` task's network, from 2.15.0.5; D386: `birefnet-torch`, the
`image-matting` task's network, from 2.15.0.6), each without the
dependencies it declares and never imports (left out of the resolution; installed `--no-deps`);
**never** `kernels`, `bitsandbytes`, a quantiser or `peft` (D218): the tool
refuses a resolution that pulls one in. Sets are made for Linux on x86_64 and aarch64 too, with
CUDA 13 (D294): from PyPI alone, CUDA's libraries as wheels, at the oldest glibc every wheel is
published for, with the least NVIDIA driver the set's CUDA runtime needs written in (`glibc`,
`cuda_runtime`, `driver_floor`), and the least compute capability its PyTorch has kernels for
(`min_capability`: by PyTorch's own build table for the processor, 7.5 on x86_64 and 8.0 on aarch64).
A Linux set without its glibc, or a CUDA set without its driver floor or `min_capability`, is
refused as no set. Each is held to the Mac set of its release and Python
(`--keep-versions-from macos-aarch64-mps`): the libraries at that set's versions, and every package
the two hold alike at the version there — so `pytorch_classes.json` (D236) holds on both. A Linux
target is never resolved on its own, and a Linux set's revision is held to the Linux set it revises
as well, CUDA's packages and triton included (D240). A version
is kept only if its interpreter imports torch, diffusers, transformers, safetensors and Pillow — and
torchvision, PyAV, `voxcpm.model.voxcpm2`, `audioseal.builder`, torchsde and
`semamba_torch.inference` where its set holds them — and says the version; on Linux, too, only if its
PyTorch is a CUDA build (`torch.version.cuda` set) that sees a card (`torch.cuda.is_available()`)
and runs on the card its server will run on: checked pinned to that card as the server is, its
`torch.cuda.get_arch_list()` must hold kernels for the card's compute capability (a binary for its
major at or below its minor, or PTX at or below it) and a small kernel must run there and be waited
for; a version that sees no card is refused naming the driver, `CUDA_VISIBLE_DEVICES`, and a driver
library found only through `LD_LIBRARY_PATH`, which the agent does not pass on. It is refused,
saying why, before anything is fetched — not even the room asked for — on anything but an
Apple-silicon Mac with the set's macOS, or Linux on x86_64 or aarch64 with the set's glibc and an
NVIDIA card the set runs on: of those the owner leaves visible (`CUDA_VISIBLE_DEVICES`, read as
CUDA reads it, §2.1 — set and empty, none), one with its compute capability at the set's
`min_capability` and a driver at its `driver_floor`. One such
card is enough; the refusal names each card and why it will not do, and `gpm-agent prerequisites`;
`latest` is the newest version the agent has a set for. On Linux the server runs builds on one
card, the first that its set runs on (§2.1, D295): one card a machine for now.

**A build whose package the set running does not pin** (D367). What a build needs is
read from its task (`pytorch_tasks.json`: its network's `package`, its model package's and each of
that package's parts its files hold); what a set pins, from its requirements — names compared as
PyPI compares them. Where the set of the version running, for its accelerator, lacks one, the agent
looks at the version the pool asks for — the newest set carried here on `latest`, else the version
named. Where that one is newer, pins every missing package and is on its way — being installed,
installed and waiting for the switch, or about to be installed — the build **waits**: it is left out
of the server's plan, stays on disk and is never fetched again, is reported in
`engine.models_waiting` with its words (`it needs <package>, which PyTorch <running>, the set this
engine runs, does not pin: the engine is moving to PyTorch <version>, which pins it — <how that
stands>; ask again shortly`) and in the model report as `on_disk: false` with `waiting`; it is not
loaded meanwhile, and `engine.install.needed` names the version and the builds, for the pool to switch
once it is staged and no request runs (supervisor.md §3.1). Otherwise — the pool has not yet said
a version, holds the engine at a version without it, or that version does not pin it either; it did
not start here before, ran here and was switched away from (kept as the previous version), or a
switch to it did not happen (what ran could not be stopped, or something else took the port); a
rollback is under way; or its install failed and waits out its wait (five minutes, doubling to six
hours: never shortened) — the build is refused with that reason in
`models_failed`, stays planned, and the server refuses it at its load, by name, as before; it waits
again once the next attempt begins. An owner's own Python (`engine_binary`) has no set to read: the
server refuses such a build at its load, as before.

**On Linux on x86_64 with an AMD card** (D335) the version's ROCm set is taken where no NVIDIA
card runs its CUDA set (a refusal names both sets' reasons): made by `tools/rocm-lock`, it holds
PyTorch's own ROCm build — `torch`, torchvision and torchaudio carrying ROCm's local version
(`+rocm10.0`), and `triton-rocm` — every other package at the Mac set's version, and AMD's ROCm
runtime as wheels (`rocm-sdk-core`, `rocm-sdk-libraries`), each pinned with its sha256; and apart, in
`devices`, AMD's libraries for each LLVM target it runs on (`rocm-sdk-device-gfx942`, one wheel
each, with its size), of which only those of the cards here are installed. It says `rocm_runtime`
and `extra_indexes`, the https indexes searched beside the main one (`--extra-index-url`, none where
`GPM_PYPI_INDEX` is a directory; an address with a credential is no set), and no driver floor. A
card's target is the one AMD's `amd-smi` says, else the kernel's compute-driver topology's
(`/sys/class/kfd/kfd/topology/nodes/*/properties`: `gfx_target_version`, matched to the card by its
PCI address — the nodes D329 numbers cards by, read by `rocm_devices.targets`), so a plain image reads it; one card of a target the set has libraries for is enough,
and every other is said with why. The amdgpu driver is not judged before the install. A version is
kept only if its PyTorch is a ROCm build (`torch.version.hip` set) that sees a card, and the card
HIP puts first — the one the server runs on, never pinned — is of a target whose libraries were
installed and that `torch.cuda.get_arch_list()` holds, and runs a small kernel; a version that sees
no card is refused naming the driver, `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`, and the agent's
access to `/dev/kfd` and the card's render node. Each version records the set it was made from (its
`accelerator` file), which the engine reads its cards by. `gpm-agent prerequisites` checks for the
CUDA set alone. The agent carries ROCm sets of releases 2.15.0.3, 2.15.0.4 and 2.15.0.5 for each Python its CUDA sets are
for (3.11–3.14): ROCm 10.0's runtime, AMD's libraries for gfx908, gfx90a, gfx942, gfx950, gfx1030,
gfx1100–gfx1102, gfx1200 and gfx1201 (0.22 GB for gfx1102 to 1.6 GB for gfx942), about 4.5 GB with
the largest target's.

**ONNX Runtime on an AMD card** (D336): on Linux on x86_64 the `onnx` engine's ROCm set is taken
where no NVIDIA card runs the CUDA set and an AMD card is of a target it has libraries for, before the
processor's set — ONNX Runtime with AMD's MIGraphX provider (`onnxruntime-ep-migraphx`, a plugin
library), its libraries (`migraphx-libs`) and AMD's runtime as wheels, from AMD's indexes, the
targets apart as PyTorch's. AMD builds the provider for one ONNX Runtime release, so this set may be
of an older version than the others; a machine whose AMD card runs it, where no NVIDIA card runs the
newest CUDA set, takes that version as its `latest` — the processor's set held to that version on
such a machine, and the move from a processor's install of a newer version a move up, never a
downgrade (each version records its set in an `accelerator` file). The set holds ONNX Runtime
itself, so on a machine the pool does not rent a version is kept whether or not the provider runs
on the card: after the import check,
a second check runs the server's own code from the version — it registers the provider from its
wheel (`register_execution_provider_library`), takes the first device found for it
(`get_ep_devices`), and runs a session of one small graph there — and only where that answers right
does the version record the provider proved (`amd-provider-proved`); otherwise it serves on the
processor, said in the install log. On a machine the pool rents (its dead-man heartbeat file is set,
D63) a provider that runs no session is refused instead, nothing kept, so the pool releases the
machine rather than pay a card's price for the processor (D336 (3)). The server registers a proved provider only, runs the same
session as it starts, and runs every build's session on that one device; a build on it is not
batched (`max_batch` 1), since MIGraphX compiles for each input shape — per build, not per card,
and a request whose other dynamic dimensions differ from the warm-up's still compiles. The agent
carries a ROCm set of ONNX Runtime 1.29.0 for Python 3.11–3.14 — the provider 1.0.0, `migraphx-libs`
2.19.0 and ROCm 10.2's runtime, the same ten targets as PyTorch's (0.23 GB for gfx1102 to 2.05 GB for
gfx942), about 3 GB with the largest target's.

Since the agent carries both engines' ROCm sets, the pool rents AMD's cards for `pytorch` and
`onnx` where the operator's lists name `rocm` (D335 (6), D336 (5)).

**The server an installed version runs is always the agent's own** (D221, ONNX Runtime's and
PyTorch's): before the agent starts it, the version's copy is made the same as the server file the
agent carries — rewritten whole, a new file moved over the old, where it differs — and the start's
record keeps the digest of the file it ran. A running server whose record says another file than
the one the agent would start now — one an older agent started, or a record with no digest — is not
kept: it is stopped and started again, once, so an agent's upgrade reaches the server too — for
PyTorch's, only once no request is in it, as the server's `busy` says (every request in it, a
build a new plan set aside included): a clip or a picture running when the file changed is let
finish, the server handed no new plan meanwhile, and started again on a later pass; one slow to
list its builds is kept while it answers its health check within 15 s (D281). An
owner's own Python (`engine_binary`) runs the agent's file where it is, and nothing is copied.

**vLLM** (Linux with an NVIDIA card, D157–D159) is a private Python environment per version, made
with the agent's own interpreter (Python 3.11–3.14, not a free-threaded build: every set's wheels
are built for the regular ABI, so a free-threaded `3.13t` has none) under
`<engines>/vllm/<port>/<version>/`, filled only from that version's **locked set**: a list GPM's
release generates and the agent carries — every wheel, `vllm`'s and each dependency's, `torch` and
CUDA's libraries among them, with its sha256 — one wheel to a pin, the one pip takes there — for
each supported Python minor version and processor, with the audio extra, the oldest glibc its
wheels are published for, and the least NVIDIA driver the set's CUDA needs (`tools/vllm-lock`, run
by GPM's release). It is installed with `pip install --require-hashes --only-binary :all: --no-deps
--isolated --no-cache-dir` from PyPI, at low priority, with `PIP_CONFIG_FILE` naming the null
device — `--isolated` still reads the machine's `pip.conf` and the environment's own — so no source
distribution is built and no file differs from the one recorded; `GPM_PYPI_INDEX` — or the
setting `package_index`, which stands for it (above) — names another index, or a directory of wheels. An address with a user name or password in it is
refused, since pip's arguments are written to the install log. A directory must hold only the set's
own wheels: pip chooses among a directory's files by their tags before it checks a digest (from an
index, only among the files whose digest a pin names). `latest` is the newest vLLM the agent has a
set for. A version is kept only if its own `vllm --version` answers with the version and its
program's first line names the interpreter of the environment where it will live (paths taken
absolute, with no `..`, as Python names its interpreter); every set carries the audio extra, and
whether it imports is asked of the running version's program and said in the facts (§2.1, D146);
its programs are pointed at the version's directory before it is renamed into place. The free-disk
floor counts a version as four times its set's wheels: pip holds every wheel in its work directory
while it installs them, beside the environment they make and the `.pyc` it compiles — about 3.2
times at vLLM 0.32.0. A work directory left by an install stopped half-way is removed before the
room is asked for. It is refused, saying why, before anything is fetched, on anything but Linux on
x86_64 or aarch64 with the set's glibc, an NVIDIA card of compute capability 7.5 or higher and the
set's driver. **vLLM for AMD's cards is not installed** (D332): vLLM publishes its ROCm build
only on an index of its own, for one Python and with each card family's PyTorch in a package of its
own, and that index states no digest a locked set could check a file by. A machine whose cards are
AMD's alone — read from the kernel's files where `nvidia-smi` does not answer, with nothing of
NVIDIA's there: no driver's file, no card of NVIDIA's on the PCI bus — is refused in words
of its own, saying what serves its cards instead (vLLM's ROCm build run by its owner, with
`install_engines` off; or AMD machines rented, which start from vLLM's own ROCm image), and with
no pointer to `gpm-agent prerequisites`, whose needs are NVIDIA's. **The agent runs it** (D159): `gpm-agent vllm-start` with `--vllm` naming that
version's program — accepted only as an absolute path to a file named `vllm` inside the agent's
engines directory, links followed, which `--engines-dir` names — run as a program of its own
(`python -m gpm_agent.cli`), never imported by the agent that answers the pool (D63): the agent's
command line, which `serve` runs too, imports the launcher only for its own verbs, whose arguments
the launcher reads itself. It is started with the models the host holds, once every one is on disk
(§2.1's fetch) — never one on disk the pool no longer asks for, which would take its share of the
card; until then, or until the pool has said which, with what it ran last time and still holds,
while every one of those still is. The agent names them to the launcher in a file in its own engine
directory, `--models-from <engines>/vllm/<port>/models.json`: a JSON list of model repository ids,
each checked by the launcher as the fetch checks one (`owner/name` in letters, digits, dots, dashes
and underscores), any other content refusing the start; without the option — a rented host's
restart script — the launcher starts every complete model on disk, as before. It is started again
whenever that set changes (a model held that has landed, one no longer held, or one deleted), and
when every engine of a start that served has died while its router lives on; and stopped to switch
versions, by `gpm-agent vllm-stop`. The launcher, and the agent looking at what it started, know a
process only by the exact argument list the launcher starts it with, for this models directory — an
engine `<vllm> serve <a model directory in it>`, the router `proxy --upstreams <its map in the
launcher's state directory>`, the in-turn helper `vllm-in-turn --models-dir <it>` — and, on Linux,
only within the boot of the machine the launcher recorded (`/proc/sys/kernel/random/boot_id`): a
number recorded under another boot is never signalled, nor taken for running. Each is stopped with
its whole process group — vLLM's own workers are in it — and, once made to end, waited for up to 15
seconds until every process of the group has gone (one nobody reaps counting as gone), so the next
start does not size its cache from memory still held. The pool's numbers reach it as the
environment the launcher reads (`GPM_VLLM_*`), stored in the engine's directory as Ollama's are. A
start that began and in which a model does not serve is that model's failure, said for it
(`models_failed`, and in the answer to a restart), never the version's — whether the launcher
refused the set (it does not fit the card, or cannot be split as asked), started none of it, the
model's process exited, or the wait to serve ran out (30 minutes), after which its processes are
left running, since they may yet serve: the version answered its own `vllm --version` when it was
installed, and a model too large for the card and a version that cannot run on it look the same, of
which only the first is common. Where nothing served, the same models are not started again by that
version until they change or it is stopped or restarted. Only a start that could not begin is the
version's: its program missing, the launcher refusing `--vllm`, a record that cannot be written,
something else on the port. An upgrade that serves nothing is rolled back by the pool's check after
the switch ([supervisor.md](supervisor.md) §3.1). It runs, holding its share of the card, for as
long as the machine is in the pool and in service: taken out of service, its agent stops it once no
request is on it, and its keeper starts it again only once the pool returns the host — not after an
agent restart meanwhile, which would otherwise start what ran before (§4, D306). A vLLM the machine's
owner runs cannot be stopped by the agent, which says so.

**Known limits of vLLM run by the agent.** A restart because a model is no longer held, or was
deleted, stops the vLLM serving the others at once: the agent starts it again as soon as every
model held is on disk, with none of the drain an upgrade has, so requests in flight on the models
it keeps are cut off. Changing an agent's `engine` from `vllm` to another named engine leaves the
vLLM it started running — only an agent of `auto` hands over the engine it ran before; its owner
stops it with `gpm-agent vllm-stop --models-dir <models>`. A start cancelled while the launcher
runs (the agent stopped mid-start) can leave engines it had started but not yet recorded; nothing
stops them until the machine restarts or its owner does. A number from the launcher's record that has
gone to another user's process, which this agent's user may not signal, counts as gone, also where
`/proc` is mounted with `hidepid` and that process cannot be looked at (D391). Every NVIDIA
card the machine has must be one vLLM runs on: a card below compute capability 7.5 (8.0 under
`auto`) refuses the machine — under `auto`, chooses Ollama — even where its owner keeps that card
from vLLM with `CUDA_VISIBLE_DEVICES`.

**An engine of `auto`** (D161) is chosen by the agent each time it starts, from the machine alone:
vLLM on Linux on x86_64 or aarch64 with an NVIDIA card of compute capability 8.0 or higher (Ampere
onward, where the BF16, FP8 and FP4 builds catalogs carry for vLLM run) the locked set's driver, a
glibc at least the newest set's (RHEL 8's 2.28 is below vLLM 0.34.0's 2.31), and an interpreter the
agent carries a set for, named as the installer names it (a free-threaded `3.13t` has none); Ollama
anywhere else, a Turing card included — on a machine of AMD's cards alone, saying why the agent
installs no vLLM for them (D332). Where an NVIDIA driver is installed (`nvidia-smi` on the
PATH, or `/proc/driver/nvidia/version`) and its cards could not be read as the agent started — none
listed, or one without its compute capability or driver's version — it asks again, for up to 60
seconds in all; still unread, it keeps the engine recorded in `choice.json` at its last start, and
with none chooses Ollama, saying which and why in `engine.choice.reasons`. The facts say which, and
each reason against vLLM, under `engine.choice` (`{engine, reasons}`); the pool takes the host's
engine from them, and judges each model's build against the card as it does for any host. The
choice is recorded beside the engines (`auto/<port>/choice.json`); where it differs from the last,
the engine this agent started under the other choice is stopped by its own record before the chosen
one starts — never one it did not start — and asked again on each look until it is. Both engines
share the one models path, Ollama's by default: vLLM counts only directories its fetch marked
complete, so neither reads the other's files.

The **first** version is started as soon as it is staged — nothing runs to drain. A version that
fails to start is switched away from at once and not staged again by `latest` until a newer one is
released; one named explicitly is refused. Files come through the repository's API (`GPM_GITHUB_API`, or the
setting `releases_api`, names another; a `GITHUB_TOKEN` in the machine's environment is sent only to it), and a
cut download resumes. Linux's `.tar.zst` archives need Python 3.14 or the `zstandard` package.
`install_engines` excludes `restart_command` and `engine_env_file` — the agent runs the engine — and
needs a loopback engine URL with a port; `engines_path` moves the engines directory, and
`min_free_disk_gb` is the floor installs keep as pulls do.

**Facts** add, under `engine.install`: `allowed`, `engine`, `running`, `staged`, `previous`,
`latest` and `latest_checked_at`, `wanted`, `working` (`{step, version, done, total}` while
resolving, waiting its turn at the disk, downloading, verifying, unpacking, building or switching), `error`, `signature`
(`checked` or `not checked`), and `switch_bound_s`: the longest, in seconds, one switch or start of
the engine may take from its beginning until it has an outcome, sized for a switch that fails — the
version stopped, started and waited for, then stopped again and the one before started and waited
for — 2 × (stop + launch + serve) for vLLM (4340 s), and the same shape from Ollama's and
whisper.cpp's own stop grace and two-minute wait (whisper.cpp 335 s; 815 s on Windows, where
`taskkill` may take its whole two minutes); for Ollama with its stop in three steps — the router,
the servers per card, the one server — a start's own stop, and the one server's own wait where the servers per card did not start (§2.4:
867 s; 3027 s on Windows); `null` where installs are not allowed; `needed` where installs are allowed
— `{version, builds}`, the version the builds named wait for because the version running cannot
serve them and that one can, or `null` (D367; the pool then switches to it once it is staged without waiting
for the host to be idle); and `engine.foreign` when an engine the agent did not start holds its port.

**Running across reboots** (D154): `gpm-agent init --start-at-login` — or `gpm-agent startup
add|remove|status` for an agent already set up — makes the agent start with the machine, running
`<its interpreter> -I -m gpm_agent.cli --config <settings> serve` — on macOS and Linux with only
the owner's `PATH` copied; on Windows with `pythonw.exe` and `--log-file`, in the logon session's
own environment, where the engines it starts and the programs it reads facts with (`nvidia-smi`)
are given no console window. **An agent started with the machine is given only `PATH`** by the
definition written for it on macOS and Linux — so no credential of the owner's is ever written
there — and on Windows no variable a shell's profile sets: no `HF_TOKEN` exported in a shell
reaches it, nor an `HF_ENDPOINT` or a proxy: its sources are named in its settings (above). A
gated repository then needs `hub_token_file` in its settings (D307, above) — for
example the hub CLI's own token file, `~/.cache/huggingface/token` by default, which
`hf auth login` writes owner-only:

| | Where | How |
|---|---|---|
| macOS | `~/Library/LaunchAgents/<name>.plist` | `launchctl bootstrap gui/<uid>`; `RunAtLoad`, kept alive after a failure, `ProcessType=Interactive` |
| Linux | `~/.config/systemd/user/<name>.service` | `systemctl --user enable` and `restart`; `Restart=on-failure`, `KillMode=process` (engines outlive an agent restart); lingering checked, and enabled with `sudo` only under `--admin` at a terminal |
| Windows | a task definition beside the settings | `schtasks /Create /XML` at logon for this user: no time limit, runs on battery, restarted after a failure |

`<name>` follows the settings file, so two agents on one machine get two entries. Nothing else
holding that name is replaced or stopped — each refused before anything is written: a definition
for other settings; a launchd job by that label loaded from another file (`launchctl print` names
the file); a unit by that name that `systemctl --user show -p FragmentPath` finds in another
directory of the user search path, which ours would take the place of; a task Task Scheduler
holds for other settings. A task's settings file is read back from Task Scheduler itself
(`schtasks /Query /XML`), never from the definition beside the settings: its description names
the file, with a digest of it that survives the console's code page. macOS and Windows start it
at login, so an unattended machine logs its owner in automatically.

`add` says the agent was *started*, and `startup status` whether it answers on its port; when
something already answers there before one is set up — a `gpm-agent serve` started by hand — it
says so, since the agent started with the machine cannot listen until that one stops.
`init --rotate` starts again an agent set up to start with the machine, so the new key takes at
once. `startup remove` stops the agent and not its engine servers, which outlive it as they
outlive any restart of it (D148), and says so: they serve until the machine restarts or the owner
ends them.

A start from `uvx`'s cache is refused — a `CACHEDIR.TAG` *above* the agent's environment; uv tags
every environment it makes, the lasting one `uv tool install` makes too, so the environment's own
directory (the one with `pyvenv.cfg`) is passed over: install it with `uv tool install gpm-agent`.
`init --prerequisites` (or `gpm-agent prerequisites`) installs what the engine needs and is missing
— ffmpeg, and for whisper.cpp's build on Linux `c++`, `make` and `cmake` (with `python3-venv` on
apt, for cmake from PyPI); for vLLM, Python's `venv` for the agent's own interpreter
(`python3.<minor>-venv` on apt, looked at again once installed; dnf's Python carries it), and it
says, never installs, what only the owner or a release can change: a locked set for the agent's
Python, glibc at the newest set's floor, every NVIDIA card at compute capability 7.5 or higher, and
the driver at the set's floor — every reason the installer refuses a version for; for PyTorch on
Linux the same five, by PyTorch's sets and in its words (D294) — save that one card at the newest
set's compute capability is enough, of those `CUDA_VISIBLE_DEVICES` leaves visible where the command
runs, the others said as not used — and on a Mac nothing — with
administrator rights only under `--admin` at a terminal, and otherwise prints the exact commands;
`init` then ends non-zero while anything is still needed. The agent never asks for elevation
itself, and does not update itself.

**The Ollama the agent runs never reaches Ollama's cloud** (D168): it is started with
`OLLAMA_NO_CLOUD=1`, so a model the pool asks for is always one on this machine's disk, never a
`:cloud` tag billed to an account the pool cannot see. A desired set naming a `:cloud` or `-cloud`
tag is refused (`400 cloud_tag`), and the facts never list one — an Ollama the owner runs signed in
lists them beside its own (with Ollama's `remote_host` / `remote_model` mark), and none is on this
machine. Ollama's cloud is a hosted API (hosts-routing-capacity §1.2).

**On Windows** a file's permission bits mean nothing to Python and the standard library reads no
access control list, so the agent trusts a file by where it lives: its settings file, and the
programs they name for it to run (`engine_binary`, `engines_path`), must lie under the user's
profile (`%USERPROFILE%`, or `%LOCALAPPDATA%` where it is moved), links followed. Anything
elsewhere is refused with the reason: a folder made at a drive's root inherits a rule letting every
signed-in user change what is in it, and so what the agent runs as its owner. The folders the agent
makes for itself — its engines, their versions, logs and state — are made by that same rule: under
the profile, inheriting its permissions, never with `mode=0o700`, which since Python 3.12.4 gives a
folder an owner-only access list whose owner, for an agent run elevated, is the Administrators
group, leaving it unreadable to the same user afterwards (D163). An agent run with administrator
rights says so as it starts.

## 2.4 One Ollama server per card (D190–D192, D329)

On a machine with more than one NVIDIA card, or more than one AMD card of one product, Ollama runs
**once per card**: `ollama serve` pinned to its card — NVIDIA's with `CUDA_VISIBLE_DEVICES`, AMD's
with `ROCR_VISIBLE_DEVICES`, the variable Ollama pins its ROCm runner by on Linux — on its own
loopback port — the engine port plus one, plus two, and so on — with the router (§2.2,
`--engine ollama`) on the engine's port in front of them.

- **Which cards.** Those `nvidia-smi` lists, or those the environment limits the machine to
  (`CUDA_VISIBLE_DEVICES`). Where it lists none, AMD's cards the facts list (§3), on Linux: each
  pinned by its ROCm UUID (`GPU-` and the 16 hex digits of its compute node's `unique_id`), or,
  where its `unique_id` is 0, by its place in the ROCm runtime's own numbering — read from the
  kernel's compute nodes (`/sys/class/kfd/kfd/topology/nodes/<n>`, in the order of `n`) as the
  runtime reads it: processor nodes (`gpu_id` 0) left out; a card whose render node
  (`/dev/dri/renderD<drm_render_minor>`) the agent was not given — not there, or its opening
  refused with `EPERM`, as a container's device rules refuse it; the agent opens it for reading
  and writing, as ROCm does, and closes it at once — left out before anything is numbered; each node left with compute units
  numbered 0, 1, …, in that order; and each matched to
  a card of the facts by its `domain` and `location_id` (bus, slot and function packed as
  `bus << 8 | slot << 3 | function`). The servers are started in that order; a listed card with no
  compute node is one ROCm does not compute on, and gets none. A machine with any NVIDIA card is
  planned on NVIDIA's alone.
- **AMD's cards stay under one server**, saying why:
  - where the cards listed are not all one product (one PCI device id, every card's read): a
    processor's own graphics is listed as a card (§3) and is never given a server of its own —
    Ollama leaves most such graphics out, and its server would serve from the processor. The pool
    judges a rented machine's cards the same way;
  - where the servers' environment already sets `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
    `GPU_DEVICE_ORDINAL` or `CUDA_VISIBLE_DEVICES`: each narrows the cards ROCm shows, and a pin
    per card would undo the owner's choice;
  - where the numbering cannot be told for certain: a compute node at no listed card's address (a
    partition of a card after the first, whose address the kernel offsets by its number), a card
    with two nodes, a node's files unread, a render node that cannot be opened for any reason but
    `EPERM`, a processor's node with compute units of its own.
- None where neither maker's card is listed — an Apple-silicon Mac, the processor alone — and then,
  as on one card or more than 16, the one server as before.
- **Only where the models fit one card** (D191): the models held — the pool's set, on a machine the
  agent runs Ollama on (before the pool has said, every model in the store, and with none there the
  one server until it is told); every model on disk, on one the pool rents — as far as they are on disk,
  each its weights and a tenth plus a 3 GiB cache reserve, within nine tenths of the smallest card
  (vLLM's arithmetic, D104) — NVIDIA's memory as `nvidia-smi` says it, AMD's as the facts do
  (`memory_bytes`). Sizes come from Ollama's own manifests in the store. Otherwise the one server
  spans every card, and Ollama spreads a model too large for one across them itself.
- **One store.** Every server is given the same `OLLAMA_MODELS`. A model is pulled once, through the
  first server, which the agent dials directly (the router forwards no pull), and deleted through it;
  only the first prunes the store as it starts (`OLLAMA_NOPRUNE=1` on the others).
- **Each server's numbers.** The pool's `OLLAMA_NUM_PARALLEL` divided between the servers, rounded
  up; the rest as the one server's.
- **Held on each** (D192). Pinned: loaded with `keep_alive: -1` on every server, so the machine holds
  a model once all do — a server that lost one is pinned again on the next pass. Released only on
  the servers that hold it now. Under `on_demand`, each server loads a model on its first request and
  unloads it by its own keep-alive.
- **Recorded beside the models directory**, never in it: `<models>.gpm-state/ollama-<port>/` holds
  `copies.json` — the cards, each as it is pinned (an index, or an AMD card's UUID), a loopback URL
  each, and why this layout (`servers` empty where a choice
  was made against them) — and each server's and the router's record and log (`card-N/`, `router/`).
- **Facts** add `engine.layout` (`cards`, `servers`, `why`, `running`), `engine.copies` (each server: its
  card, whether it answers, what it holds) and `engine.models_loaded_anywhere`.
- **Trusted only while the router runs.** The record is on disk and can outlive the processes (a
  machine started again by its provider, D106): the agent dials the servers it lists only while the
  router it records is running — its process alive, running exactly its recorded command line —
  and says `running: false` otherwise. The one server's start removes the record.
- **Servers per card that do not start** — a card's port taken (asked by binding it), one that exits
  or does not answer in time — are stopped and the one server started instead, with a wait of its
  own, `why` saying so; that plan is not tried again until the cards or the models change.

**Who starts them.** Where the agent runs Ollama (§2.3), its own runner does, and starts them again
in the other layout when the models it holds stop or start fitting one card — never before the pool
has said what it holds, after the agent starts. On a machine the pool
rents, the pool's restart script runs **`gpm-agent ollama-start --port <port> --pinned`** from the
agent's archive (its verbs are the script's, never the protocol's: no verb is added, D40) where the
archive is there and `nvidia-smi -L` lists more than one card, or `/dev/kfd` is there with more than
one `renderD` node in `/dev/dri` — AMD's cards as a container is given them — else the one server, as
before (§9). The launcher reads the machine's cards as the agent's runner does, and runs the one
server itself where the cards are not to be split. It stops what it started last time, never an
Ollama it did not start (it then starts nothing,
says so, and the script's one server finds the port taken), gives each try 30 s and stops what it
started when it gives up, and gives its servers the start-up's
environment less the hub's token, the shared store, `OLLAMA_NO_CLOUD=1`, and with `--pinned`
`OLLAMA_KEEP_ALIVE=-1` where the environment has not said. `gpm-agent ollama-stop` stops them.

**Known limits.** A change of layout where the agent runs Ollama — a model landing that does not
fit one card — stops the servers at once, as a vLLM restart does, cutting requests in flight; the
pinned models are loaded again on the next pass. On a machine the pool rents, a card's server that
dies is not started again by itself: the router answers for the machine with `503`, naming the
card, until the host is given up as any whose engine stops answering. A server per card that puts
part of a model on the processor is seen as on the processor only where none of it is on its card
(D81) — which the fit of D191 is there to prevent.

## 3. What it reports — facts

Read-only, cheap, no privileges: operating system and architecture; accelerators (kind, name,
memory each; for an NVIDIA card its compute capability and the driver's version, for an AMD card
what **AMD cards** below lists); total and
available system memory; free disk where the engine keeps models; engine name, version and whether
it answers; models on disk with sizes; models loaded. For whisper.cpp, `engine.compute` says where
the running server computes, as it said when it started: on a card (`{gpu: true, backend:
"CUDA0"}`, or `Metal`, `Vulkan0`) or on the processor (`{gpu: false, backend: "CPU"}`, with the
CUDA library's own line where it gave one), and nothing until it has said — a build made with CUDA
can find no card it runs on.

**What a probe reads** (D330): every program a probe runs — `nvidia-smi`, AMD's tools,
`sysctl` — is a literal command with no input, started leading a process group of its own and
given its time limit (five seconds); at most 1 MiB of what it prints is read, as it comes and
without blocking, and a program past that or past its time is killed with everything it started,
its output closed, and its answer is none, as for a program that fails (a list cut short is not
the list); its error stream is not read. A command whose stopped run is still alive — one stuck
in the kernel does not die of a kill — is not started again, by its same arguments, until that run
dies; nothing else is held back. A run so withheld is no answer and is never taken for "no card":
Ollama's runner keeps the cards and memory of its last look (§2.4), as it does wherever
`nvidia-smi` is installed and gives no answer, and the patient re-ask of an agent of `auto` as it
starts waits for the run to die, within its sixty seconds. A probe's program leads a process group
of its own, so a group kill of the agent's does not reach it: the agent kills it itself. A system
file a probe reads is none where it is longer than 1 MiB or not text.

**The cards are looked at off the facts call** (D330). One look at the cards —
`accelerators`, and whether each maker's driver is here while that look read none of its cards
(`cards_unread_by_kind`, below) — runs in a thread of its own: begun as the agent starts and by each
facts call that finds no look under way, never two at once. A facts call waits for the look at most
2 s, then answers with the last whole look; the look goes on and a later call takes it. So a card
tool that is slow or hangs never costs the pool its answer, nor holds up the agent's other verbs.
An answer's cards and its flags always come from one look, judged together, however old:
`cards_read_age_s` says how long ago, in seconds to a tenth, that look ended — about 0 for one that
ended while this call waited for it. The agent's first look is waited for to its end, so no answer
says it could not tell the cards for want of time; a first look that fails fails the call, and a
later one that fails, or could not run a tool (above), leaves the last whole look standing, said
once in the agent's log — a tool withheld for five minutes no longer: the look is then said as it
is, that make's cards unread, so a card that died with its tool stuck is not hidden from the pool. The rest of the facts — memory, disk, each engine's part — is read at the
call, the engines' while the cards are looked at. Ollama's runner looks at the cards for its layout
(§2.4) in a thread as well. As the agent stops, the tools a look runs are killed and no other is
started.

**How each card runs now** (D396), on its entry in `accelerators`, each figure only where it was
read — one that was not is absent, never zero:

| Field | Of an NVIDIA card (`nvidia-smi`) | Of an AMD card (the kernel's files, in its device's directory) |
|---|---|---|
| `temperature_c` | `temperature.gpu` | `hwmon`'s sensor labelled `edge` |
| `junction_temperature_c` | — | `hwmon`'s sensor labelled `junction`, the card's hottest point, only where it gives no `edge` |
| `core_clock_mhz` | `clocks.current.graphics` | `hwmon`'s `sclk`, else the starred line of `pp_dpm_sclk` |
| `core_clock_max_mhz` | `clocks.max.graphics` | the highest of `pp_dpm_sclk` |
| `busy_percent` | `utilization.gpu` | `gpu_busy_percent` |
| `clock_held_by` | `clocks_event_reasons.active`, or `clocks_throttle_reasons.active`, its older name: a list of `idle`, `application_clocks`, `power_cap`, `hardware_slowdown`, `sync_boost`, `software_thermal_slowdown`, `hardware_thermal_slowdown`, `hardware_power_brake`, `display_clock`, `other`; empty where nothing holds it | — (the files read do not say) |

An Apple card has none of them. NVIDIA's are read in the same run of the tool as the compute
capability and the driver's version. The tool refuses a whole query for one field it does not know,
so it is asked with the new name for the reasons, then the old, then without them, and the form it
answered is kept for an hour; one that answers none is asked the capability and the driver as
before, and such a card says none of these. They are part of the look at the cards (above), so they
are as old as `cards_read_age_s` says, and only that look reads them: no engine's own look does.

**AMD cards** (D302), on Linux: every PCI device the kernel's `amdgpu` driver holds — a device
under `/sys/bus/pci/devices` whose `vendor` is `0x1002` and whose `driver` link ends in `amdgpu` —
that the agent was given is one accelerator of kind `rocm`. Nothing else decides: not a name, a
device id, a PCI class or an amount of memory, so a data-center card, a desktop card and a
processor's own graphics are each listed, with what the kernel says of them. A card the older
`radeon` driver holds, or no driver, is not listed, nor a card's sound device. On Windows and macOS
no AMD card is read.

**Given**: the kernel's files say what the whole machine holds, to a container as well, while a
program reaches a card only through the kernel's device nodes — `/dev/kfd`, the one ROCm computes
through, shared by every card, and the card's own render node, `/dev/dri/renderD<n>` — and a
container holds the nodes it was given. So no AMD card is listed where `/dev/kfd` is not there,
and a card is listed only where one of its render nodes is: the entries of `/sys/class/drm` named
`renderD<n>` whose directory lies below the card's (the nearest directory above it whose
`subsystem` is `pci`). A card the kernel's files name no render node for is not held to one. A
partitioned card is one PCI device and is listed once — and a container given only the render
node of a partition after the first may list no card: those nodes are believed to lie below
platform devices, not the card's (unverified; D302's named limit). A
container given an NVIDIA card on a machine whose processor has AMD graphics so reports NVIDIA's
card alone, as `nvidia-smi` in a container lists only the cards given to it.

Each entry:

| Field | Read from | Present |
|---|---|---|
| `kind` | — | always: `rocm` |
| `name` | `amd-smi`'s `asic.market_name`; else `rocm-smi`'s `Card Series` for the card's device id and revision; else the kernel's `product_name` (some server cards carry one); else `AMD card 1002:<device id>` (`AMD card` where the id could not be read) | always |
| `memory_bytes` | the device's `mem_info_vram_total`, in bytes | always; `null` where it could not be read |
| `unified` | — | always: `false` |
| `pci_address` | the device's name on the PCI bus, `0000:c1:00.0` | always |
| `device_id` | the device's `device` file, as `0x74a1` | where read |
| `memory_used_bytes` | the device's `mem_info_vram_used`, in bytes | where read |
| `driver` | `/sys/module/amdgpu/version` | only where the driver's module states a version: a packaged driver does, the kernel's own does not |
| `target` | `amd-smi`'s `asic.target_graphics_version` — the LLVM target, `gfx942`, `gfx1100` | only where `amd-smi` is installed and says one |

`name`, `memory_bytes`, `unified` and `driver` mean what they mean for an NVIDIA card; an AMD card
has no compute capability, and its `target` is never put in that field. A processor's graphics is
listed with the memory the kernel calls its own (`unified: false`): what it may borrow of the
machine's memory is not counted.

The kernel's files are read at every look at the cards, with no program and no privilege, so a machine
with none of AMD's tools — a container given a card — says the same of a card's memory. The tools
are asked only where the kernel lists a card, and only for what it does not say: `amd-smi static
--asic --bus --json`, each of its rows matched to a card by the row's PCI address (`bus.bdf`), and
`rocm-smi --showproductname --csv` only for a name still missing, matched by the card's device id
and revision together (`Card Model` and `Device Rev`, against the device's `device` and `revision`
files: AMD sells cards of different names under one device id), found by its header — never by a
row's place; a release that prints no revision names no card. What they said is kept while the
machine's cards are the same: an answer that names every card and its target is not asked for
again — neither changes while the machine runs — and what was learned of a card is not lost to a
later asking that failed. Where a card was left without a name or a target they are asked again
after one minute, and after twice as long each time nothing more is learned, up to an hour, and
only the tool that may yet say what is missing — so no program is started at most looks, and a
tool that hangs, or a card with no target to give, is not asked about every minute for ever. A
look that asks a slow tool is answered for by the look before it (above) until it ends. Their
output is another program's: a key that is missing,
renamed or of another shape, a value of `N/A`, an address given twice with different answers, or
output that is not JSON or not text yields nothing for that field — never an error, never a guess
— and what the kernel said stands.

**The cards' order** is that of their PCI addresses — domain, bus, slot and function, as numbers —
the same at every start. It is not said to be the ROCm runtime's numbering, which
`ROCR_VISIBLE_DEVICES` takes: that is read apart, from the kernel's compute nodes, where a card is
to be pinned (§2.4), and
nothing may choose a card for an engine by its place in this list. `pci_address` says which card
an entry is.

**The machine's, and each engine's.** `agent` says the agent's `version`, the `protocol` of this
answer, every protocol it speaks (`protocols`: `["1","2"]` for an agent of one engine, `["2"]` for
one of several) and its identity (`id`, §2.1; `null` until minted). In protocol 1 the machine and
its one engine stand side by side, as they always have: `disk`, `engine`, `allows`,
`engine_environment`, `engine_settings` and `out_of_service` — whether it keeps its models unloaded
as out of service (D306), said at every look so the pool tells an agent that knows the word from an
older one — beside the machine's. In protocol 2 the machine's are
said once — the system, memory, accelerators and capabilities, `cards_unread`,
`cards_unread_by_kind` and `cards_read_age_s`, `machine_id`,
`min_free_disk_bytes`, `allows.delete` — and each engine's under its name in `engines`: its
`disk`, `engine`, `allows`, `engine_environment`, `engine_settings` and `out_of_service`, as protocol 1
says them.
An engine whose facts cannot be read says so in its own section — `engine` as `{name, answers:
false, detail}`, the reason also in `error`, `disk` null — and the others' stand as they are, so one
engine's fault never takes the agent's answer, or the other engines, with it. An agent of one engine
answers protocol 1 as it always has.

**`machine_id`** (D273): a hash identifying the booted machine the agent runs on — the same for every
agent on one machine, so the pool can tell which of its hosts share memory. It is sha256 of a fixed
label, the operating system's own machine id (macOS's platform UUID, Linux's `/etc/machine-id`,
Windows' `MachineGuid`) and the current boot's id (macOS's boot session, Linux's `boot_id`), cut to 16
hex characters: never the id itself, of no use off the pool, and — on macOS and Linux — new after a
reboot, so two virtual machines cloned from one image are told apart once booted (Windows gives no boot
id the agent reads, so there it is the machine's alone). Where no id can be read it is `null`, read
again with the next facts, and the pool treats the host as alone on its machine. Two containers on one kernel read
the same boot id but usually different machine ids, and so as different machines: the pool then
frees no room between them, which errs toward doing nothing.

For Ollama (D207, D288): each model on disk with its size and digest as `/api/tags` gives them, and
`engine.models_loaded_sizes` — for each loaded model, what it holds at the context it was loaded
with. Ollama's `llama-server` runner leaves the weights out of its `/api/ps` figure for some builds
(under 0.40.21, 0.65 GB for a model of 5.2 GB on disk), so the agent counts it otherwise:

- **On a Mac, at its runner process's physical footprint**, read from the kernel
  (`proc_pid_rusage`, `RUSAGE_INFO_V2`'s `ri_phys_footprint`, through `ctypes`; no program is run).
  The runner is the process started with `--model` on the model's weights file — the store's
  `blobs/sha256-<hex>` named by the one model layer of the tag's manifest, compared by real path —
  among the children of the server this agent runs where its process is known, else among every
  process of this user. A model two runners hold is not read. The runner maps the weights from the
  file and macOS gives those pages back on demand, so the footprint (1.9 GB for that model) is what unloading
  the model gives back in the terms D251 counts available — not its files. Where no runner is found
  or the read fails, Ollama's figure is taken as said.
- **Elsewhere, at its size on disk where Ollama's figure is under half of it** (or absent): where a
  card has memory of its own the weights are copied into it, and a model holding its weights holds
  about its files. A figure of half the files or more is taken as said, since a runner may rightly
  hold less than a file it does not load whole (60% of its file said, and right, for one build).
  A raised figure still leaves out what the runner holds for its context beyond the weights.

Each row says which figure it gives: `size_bytes`, the figure counted; `size_from` — `footprint`,
`disk` where it was raised (or Ollama said nothing), `engine` where it is Ollama's own;
`reported_bytes`, Ollama's own figure whichever was counted, which is what the pool keeps (D207);
`vram_bytes`, Ollama's `size_vram` as said. With one server per card (§2.4) the row is one server's
copy, as the router in front of them answers it.

For `pytorch` (D215 (5), D220): `engine.memory` — the budget (`budget_bytes`, and `budget_from`:
`metal`, `card` or `three quarters of memory`), the owner's reserve, what is available, what its loaded
builds hold idle (`held_bytes`) and what the fit check counts them at (`counted_bytes`), and the
machine's total — on an NVIDIA card the card's memory, free and total (D295) — as the server counts them; with no server running, the budget, reserve and total
as the agent counts them. On a machine with NVIDIA cards, `engine.card` — the card the server is
pinned to — `engine.cards_not_used`, each other card with why, and `engine.card_not_pinned`, why
the server is not pinned where it is not (§2.1). `engine.models_loaded_sizes` — the most each loaded build was measured
to need (its load and warm-up, or a request's peak); and each build's commit as its `digest` in
`models_on_disk` and there, so the pool keeps the measurement by commit (D207) — and by the
platform its facts' `os` and `arch` name (D299), so a Mac's figure never sizes an NVIDIA card. A build refused by
the machine's check or by the fit check is in `models_failed` with the reason; one refused before
its fetch as one that could never fit is that model's `error` in the agent's answer, as a failed
pull is. `engine.models_waiting` — by tag, each build on disk held back while the engine moves to
a set that pins a package it needs, with the words (§2.3, D367); one refused for
such a package instead is in `models_failed` with the real reason.

From facts the pool **derives the host's capabilities** (`apple-silicon`, `cuda`, …) instead of
trusting what someone typed, and the console can say *before* a change is applied that a model
set does not fit this host's memory or disk, by how much.

**An answer of "no accelerator" is not taken for a change** (D289). A machine does not lose its
cards between two looks, but an `nvidia-smi` that fails — a driver fault, often until a reboot —
makes the agent's facts say `capabilities: []`; taken at its word, the pool would resolve the host's
set without the cards, and its agent would delete the builds that need them. So the pool keeps each
platform an answering agent found since the supervisor started, beside whatever its answer names
now, and gives one up on a single answer (D302): from Linux, where the agent says
`cards_unread: false` — no driver left whose cards it read and cannot now — and that platform's
driver is one the agent tells from none and does not give as there: each kind its
`cards_unread_by_kind` gives as `false`, and `cuda` alone from an agent that says no kind (before
D302 an AMD card was found through `rocm-smi`, whose failure such an agent does not tell from no
card). The driver was removed. **Each platform found is judged on its own, whatever else the answer
names**: another platform named neither takes the place of one found before nor keeps it — an
answer that names `rocm` and gives `cuda` as `false` gives `cuda` up; one that names `rocm` and
does not say `cuda`'s driver is gone keeps both; "none" after both makes from an agent that says no
kind gives `cuda` up and keeps `rocm`. An answer that could not tell (`capabilities: null`) changes
nothing, and an agent from before gpm-agent 0.50.0, or one away from Linux, says nothing that gives
a platform up: what the pool found from it stays until the supervisor is started again. And
`cards_unread: true` in the facts says that an NVIDIA driver is there (`nvidia-smi` on the PATH, or
`/proc/driver/nvidia/version`) whose cards this look could not read — the test the agent makes at
its start (D161), made on every facts call — though this agent has read NVIDIA cards on this
machine before (`cards_read`, remembered in its state file): a fault, not a machine with no card. A
driver installed on a machine where no card was ever read is not flagged, and that machine is given
the builds without a card. Where its agent says so, names no platform, and no platform is known
otherwise (typed in configuration, or found before), the pool sends that host no set until the cards
are read (`set_held_for_cards`, once, naming whose cards), and the plan names no deletion for it.

The same holds for AMD's cards (D302), by a flag of their own. `cards_unread_by_kind` — on Linux
`{"cuda": …, "rocm": …}`, anywhere else `{}` — says it for each make, and `cards_unread` is true
where either is. Each is one of three: `true`, the driver there, no card of it read by this look,
and one read here before — the fault; `false`, its cards read by this look, or its driver not
there — the only answer the pool takes for a driver removed; and `null`, the driver there, no
card of it read by this look, and none ever read by this agent — a driver installed on a machine
with no card, or, just after an upgrade, cards the agent before it read and this one cannot. The
agent cannot tell those two apart, so it flags neither (the machine is given the builds without a
card where the pool knows no platform for it) and the pool, where it found that platform before,
keeps it — whether the answer names another platform beside it or none. AMD's driver is there where an AMD card or its driver is — a device of AMD's on the
PCI bus whose `class` is a display controller's or a processing accelerator's (`0x03…`, `0x12…`)
and which no other driver holds; or the kernel's `amdgpu` module loaded (`/sys/module/amdgpu`); or
`amd-smi` or `rocm-smi` on the PATH; and it is unread — `true` — where this look read no AMD card
though this agent has read one on this machine before (`amd_cards_read`, remembered apart from
NVIDIA's). The card on the bus
is what tells a driver being loaded again, or one that would not load after an update, from a card
taken out: the module is gone in both. A card another driver has — one passed through to a virtual
machine, one only the older `radeon` drives — is not counted. So "none" after an AMD card is the
driver removed only once no such card is on the bus, the module is not loaded and neither tool is
installed. **Where one
make's cards are unread while another's were read, the agent says `capabilities: null`** — it
could not tell — and still lists the cards it read: on a machine with an NVIDIA card and a
processor's AMD graphics, an `nvidia-smi` that fails would otherwise leave `["rocm"]`, named as
all the machine has: a supervisor started during the fault would send it the set of a machine of
AMD alone, and one from before D302 would take the NVIDIA card for gone. This pool holds the same
line whatever an agent names (above), since a platform it found leaves only by an answer that says
its driver is gone: an agent from before D302 that names the make it could still read loses
nothing — neither where it says `cards_unread: true` of NVIDIA's, nor where its `rocm-smi` fails
beside an NVIDIA card it reads — and nor does an agent that says `null` of one make and names the
other.

An AMD card may also be left unused on purpose while it stays on the machine — a processor's own
graphics whose driver its owner unloads, a card a container is no longer given. To the agent that
is a driver that would not load: it says the card unread for as long as it is so, and there is no
driver to repair and no card to take out. The way out is the operator's: the host's `capabilities`
typed in the pool's configuration always stand, and the hold's own words say so; or the card made
no longer this driver's — bound to another driver, or turned off in the machine's firmware — with
the module unloaded and AMD's tools removed, which the agent then says as the driver gone.

**The cards are the machine's, whatever engines the agent runs** (D302). `cards_unread`,
`cards_unread_by_kind` and the `capabilities: null` above are in the machine's part of the facts,
said once in either protocol and the same for every engine. What the agent has read before —
`cards_read`, `amd_cards_read` — has no file of the machine's to be kept in, so it is written in
every engine's state file (§2.1), at every look, where that look read a card of the make or any
engine's file says one was read, and is true where any engine's file says so: an engine added to
the agent later — even while the cards cannot be read — takes the note at the agent's next look,
and an engine taken out of it, the one that first read them included, does not make the machine
forget its cards (an agent whose engines are all changed at once starts with none read, as one
newly installed does). An older single state file
carried into its engine's takes both with it as written, and two files merged keep each where
either says it.

A capability typed in configuration that the facts contradict is an error shown in plan, not a
silent override in either direction.

## 4. What it may do — and what it may not

| May, when the pool asks | Why it is bounded |
|---|---|
| **Pull a tag** | Only a tag the supervisor names, which is only ever a variant in the pool's catalog for this host's capabilities. Never from a request. Refused if free disk would fall below a floor. One pull at a time on the machine, across every engine its agent runs — and, on an agent of several engines, none beside an engine's install or a file the pool sends; one that moves no further for five minutes (Ollama's check of a model's digest: 30 s more per gigabyte) is stopped as a failure |
| **Load, pin, or unload a model** | To make `residency` true, model by model (D272): a `pinned` model is loaded and pinned; an `on_demand` one is left to the engine |
| **Unload one idle model when the pool asks** (D274) | Only a tag of the set the pool gave this host, only `on_demand` there, never one the agent or the machine's owner pinned, never one being pulled or loaded; on an engine that can unload one model alone. It frees memory and nothing else: no file is deleted, and the engine loads the model again on its next request |
| **Unload every model it holds for the pool, out of service** (D306) | Only when the pool's set says `out_of_service` — the same whole set, never a smaller one — and only the models the pool put there: its set, and any this agent pinned or fetched that has left it; never the machine owner's own, nor one Ollama holds for ever for its owner (said, with why, in `left_loaded`). Each engine through what it does when a model leaves what it holds: Ollama releases this agent's pins and unloads each (`keep_alive: 0`); an engine whose server the agent starts with what it holds is told to hold none, which stops it — whisper.cpp forgetting the build it served, a container removed and its image kept — where Docker's socket is not at its address (nor a link to one that is), no Docker runs here and none of its containers, so none is left to remove: given back, with why (`nothing_to_stop`, D308); a socket that refuses the connection, a Docker that does not answer in time or answers an error, refuses, as any engine; a container that outlives a daemon stopped cleanly (Docker's live-restore on Linux) is said given back until the first set after Docker answers again removes it — ONNX and `pytorch` planning no build, vLLM where the agent runs it stopped and not started by its keeper while the pool holds none. One whose engine could not be stopped yet (a vLLM still starting) is said in `left_loaded` too, and its memory not given back yet (`given_back: false`) until a later set stops it. A load under way when the word arrives finishes first and is given back with the rest. Nothing is fetched, loaded or deleted meanwhile, and no deletion wait runs. Remembered in its state file and told to each engine — whisper.cpp's keeper then holds no build, ONNX and `pytorch` plan none, vLLM's is held none — so neither its keeper nor an agent restarted starts an engine with a model before a set comes without the word, even where the give-back has not run yet; Ollama's servers per card keep their layout; then the waits earlier failures left start afresh, the engine is started at once, whatever stopped it, and each pinned model on disk is loaded at once — beside a download from before, which goes on, never behind it — by a look of its keeper begun then, once any begun while out has ended. A state file that cannot be written (a full disk) stops nothing: the change is taken, and said (`state_not_written`) until a write succeeds, tried again at every set; an agent restarted before then reads the file's older word, which the pool's next set corrects — it sends the word at every pass |
| **Report surplus models** | Models on disk that no pool configuration names are *listed*, with sizes and whether this agent fetched each (D289) |
| **Delete a model it fetched itself, once the pool's set no longer names it** (D289) | Only a tag in the agent's own record of what it fetched — a pull it finished, or a file the pool sent that was not on disk before — kept in its state file beside its settings, which survives its restarts; a pull whose model is on disk already when its turn comes is not made, nor recorded. Only once every set the pool sent this host has left it out for ten minutes (counted from the first such set since the agent started; a set that names it again ends the wait), and never before the pool has sent a set since the agent started; never one loaded (serving a request, held by the agent, or held for ever by the machine's owner — Ollama's `keep_alive: -1` — on any of its servers, and nothing while one of its servers per card does not say what it holds), starting (vLLM's `models_loading`; whisper.cpp's and ONNX's own delete stops or restarts their server without it first) or being pulled; through the engine's own delete (Ollama's `DELETE /api/delete`; the build's directory for the others, its complete marker first, so nothing reading the directory meanwhile takes it for a whole model), before the pass's fetches and again after its releases. Never a model on disk before the pool named it, one the machine's owner fetched by hand into a store it shares with the pool (Ollama's), or one fetched before gpm-agent 0.50.0, which kept no record: those are surplus. A tag found gone from the disk is forgotten. Per engine: Ollama, vLLM, whisper.cpp and ONNX keep the record; `pytorch` removes each weights directory it made that no build names, by its marker (D216 (2)); a `container` build is never deleted on its own — its image is in Docker's store, shared with everything on the machine, and the agent no longer knows its weights once the pool stops naming it. Refused altogether where `allow_delete: false` |
| **Delete any other model** | Only as an **explicit operator action in the console** — never by the supervisor's own reconciliation, so no configuration change, bug or pass can delete a model the agent did not fetch. The tag is typed again to confirm; a tag this pool requires on that host is refused; and the agent refuses all deletion when its own configuration says `allow_delete: false`, which the machine's owner sets and the pool cannot change |
| **Restart the engine, apply engine settings** (parallelism, keep-alive, models held at once) | Only through a command the **operator wrote into the agent's own configuration on that host** — or, for an engine the agent runs itself (§2.3), by restarting its own process with the pool's numbers. The pool can ask for it to be run; it cannot say what it is |
| **Install an engine, and switch its version** (§2.3) | Only where the machine's owner set `install_engines: true`. An engine name from the agent's own list and a version — never a URL, path or command; only from the engine's official repository, each file checked against its published digest and, where the platform has one, its pinned signature. Switched only when the pool asks, after draining the host; the previous version kept for going back |
| **Receive a model file** (D182) | Only bytes with their sha256, kept under the models directory by that hash and only if it matches; refused below the disk floor. Never a name, path or URL |
| **Run a container image** (D180) | Only an image by digest that a catalogued build names, only while the pool's `containers.enabled` is on, never where this machine's owner set `run_containers: never`; run narrowly (§2.1) |
| **Serve a `pytorch` build** (D216, D215) | Only a catalogued build of a task on the list the agent's own release carries, its repository pinned to a commit. It runs no code from the pool or the hub by construction: only safetensors and the task's data files are fetched, never a pickle or a `.py`; the repository's JSON files are held to the task's rules before any weights move, and the fetched tree again before loading — a `.py`, a pickle or a link anywhere, any `auto_map` or `quantization_config` in any JSON file, a pipeline or component class its libraries do not ship, a generic loader named in a class field of any JSON file, or a file the task does not fetch refuses it; the server loads the build's concrete classes only — those its libraries ship (D236), never an `Auto*` class or `pipeline()` — from the local directory, safetensors only, the hub offline, `trust_remote_code=False` passed explicitly and `TRUST_REMOTE_CODE` removed, diffusers' remote code switched off, `attn_implementation="sdpa"`. Only where the build fits the machine's memory (D215), refused with the numbers otherwise; never offloaded |

| May not, ever | |
|---|---|
| Run a command the pool supplies | The agent has no "run this" operation. Its verbs are the closed list above. A container image (D180) is the one way code chosen by the pool's operator runs on a machine, and only as above |
| Read or send request or response content | It is not on the request path and has no access to it |
| Update itself | Upgrades are the operator's package manager, like the pool's own |

The closed verb list is the security property: compromise of the pool's admin key lets an
attacker make a host download *catalogued* models, restart its engine and — where the machine's
owner has not switched it off — delete models that can be pulled again: from the console, or by
taking out of a host's set a model its agent fetched (D289). It never lets them read
traffic or reach anything that is not a model. **It lets them execute code only through a
container image (D180)**: the admin key can turn `containers.enabled` on and catalogue an image of
their choosing, which then runs on every machine whose owner has not set `run_containers: never`.
With the switch off — the default — no verb runs code the pool chose. The `pytorch` engine (D216)
keeps this without the switch: it loads weights as data, through classes the agent's release
fixes, so that nothing in a build or a repository can name code for it to import — §2.1 says how,
as built. Its remaining risk is a bug in a parser that reads those files — safetensors,
tokenizers, sentencepiece, image decoding — the same kind of risk ONNX Runtime's carries (threat
model T43). One more kind of untrusted input, a clip an app asks about (D334), is parsed
by FFmpeg's demuxers and decoders, and never in the server's own process: in a child given the
clip's bytes alone and nothing of the server's environment, its container and decoders forced from short lists,
sandboxed on macOS from nothing allowed (its own Python and the system's libraries read; no
network, no file written, no process started, no system service, other process or hardware
property reached) — not offered on Linux in this release, which needs a seccomp filter — and
killed with anything it started by the server past its time or memory. Its remaining risk is a bug
in those decoders that escapes the sandbox; and a compromised reader chooses what the model sees.

**Several engines change none of it** (D214). Each engine's verbs are the same closed list, scoped
by the engine's name — a name from the agent's own settings, never a path, a URL or a command — and
nothing the pool says can add an engine to an agent or move one engine's models into another's
directory. One agent answers to one key for every engine it runs: whoever holds it reaches each of
them within these bounds. An owner who wants an engine's key, restarts or upgrades apart from
another's runs an agent for each (§2.1).

## 5. Keys and enrolment

A third key role, **agent key** (`gpmg_…`), never interchangeable with the other two: the agent
refuses app and admin keys by name, and the control API and router refuse an agent key.

```sh
# on the host
uv tool install gpm-agent   # a lasting install; a start at login is refused from uvx's cache
gpm-agent init              # mints the key, prints it once, stores only its hash (0600 on
                            # macOS and Linux; on Windows, only under the user's profile, §2.3),
                            # and mints the agent's ID (§2.1)
gpm-agent serve             # loopback by default
```

The operator adds the host in the console with its agent address; the key goes where every
other host credential goes — an environment variable on the pool's machine, named in
configuration, shown in the console only as set ✓ / missing ✗. **Test connection** gains an
agent step: reach → authenticate → facts → what would be pulled, and how many gigabytes.

**On a host reached by SSH tunnel** the agent stays on loopback over there, exposed to nothing,
and configuration gives its port rather than a URL:

```yaml
transport: { type: tunnel, ssh_host: workstation.local, remote_port: 11434 }
agent:     { remote_port: 8095, bearer_env: WORKSTATION_AGENT_KEY }
```

The pool opens a **second supervised forward** for it, with the host's own SSH settings and
pinned host key. The two forwards are independent: adding, moving or removing an agent never
touches the one the engine's traffic is on.

## 6. In the console

**Hosts** gains, per host with an agent: derived capabilities, memory and disk, engine version,
agent version and last contact; and a progress line while a pull runs. **Models** shows fit
(set size against this host's memory and disk) and surplus — of each surplus model, whether its
agent downloaded it and when it is deleted (in about how many minutes, once no longer loaded, or
why it could not be), and a **Delete** button for an operator. Adding or changing a model set
shows in **plan** what each agent would download, in gigabytes, and (`agent_delete`, D289) what it
would delete — the models leaving its set that it fetched itself, with their sizes and the wait
its agent says — and what it keeps: one it did not fetch, or all of them where the machine's owner
forbids deleting, its engine deletes nothing on its own (a container build), or its agent is older
than 0.50.0. Read from what each agent last said; neither is said for a host out of service, whose
agent fetches and deletes nothing — or, older than the word, is sent no set (D306) — nor one whose
agent runs another engine than the configuration names, or cannot read its cards where the edit types
no platform for it, which is sent no set.

A host whose agent stops answering keeps serving: the engine is verified by the probe as it is
today. The console says the agent is unreachable, and how to bring it back — the pool only dials an
agent and cannot start one: `gpm-agent serve` on the machine, `gpm-agent startup add` to start it with
the machine (D154, D306); nothing is inferred from its silence.

## 7. The protocol

Eight verbs, all behind the agent key, in two versions of one protocol (D214 (4)). The list is
closed, and a test fails until it is edited on purpose to admit another.

| | Protocol 1 | Protocol 2 |
|---|---|---|
| The machine's: `GET /facts`, `POST /heartbeat` | `/agent/v1/…` | `/agent/v2/…` |
| An engine's: `PUT /models`, `DELETE /models`, `POST /models/unload`, `PUT /model-file`, `POST /engine`, `PUT /engine/version` | `/agent/v1/…`, for the agent's one engine | `/agent/v2/engines/{engine}/…` |

Protocol 2 is a scope and a version, not a verb: the same verbs, bodies and answers, each engine's
under its name. `{engine}` is one of the engines the agent's settings name — the closed list — and
anything else is `404 no_such_engine`, said only to the agent's key. **An agent of one engine
speaks both**: protocol 1 exactly as before, its facts saying `agent.protocol: "1"` — which a pool
that speaks only 1 requires — beside `agent.protocols: ["1","2"]`; and protocol 2 for that one
engine. **An agent of several engines speaks 2 alone**: every protocol 1 path is
`404 several_engines` but `GET /agent/v1/facts`, which still answers, with protocol 2's facts and
`agent.protocol: "2"` — so a pool that speaks only protocol 1 reads it and refuses the agent in its
own words (*the agent speaks protocol 2; this pool speaks 1*). A pool uses protocol 2 only where an
agent's `protocols` offer it; an agent from before says no `protocols`, and speaks 1.

The table below names each verb as protocol 1 does; in protocol 2 the engine's are under
`/agent/v2/engines/{engine}`.

| Verb | Body | Does |
|---|---|---|
| `GET /facts` | — | §3 |
| `PUT /models` | `{tags, residency, residency_of?, specs?, out_of_service?}` — `out_of_service`, `true` only while the host is out of service, else left out (D306): the agent unloads the set and keeps it on disk (§4), and says it back with `out_of_service`, while out `given_back` — whether a give-back has run since the word — and, where a model stays loaded, `left_loaded` — by tag, why; where its engine found nothing running to stop, `nothing_to_stop` — why (a container with no Docker running here, D308); `state_not_written`, why, while its state file cannot be written (a full disk) — what it was sent is taken all the same; anything but a boolean is `400 bad_request`; `residency_of`, by tag, a model's residency where it differs from `residency`, the host's (D272); each tag one of `tags`, each value `pinned` or `on_demand`, else `400 bad_residency`; `specs`, by tag, the declarations of `onnx` and `container` builds as data (D179): enumerations, bounded numbers, label strings, a port — and of `pytorch` builds (D216: `task`, `dtype`, `variant`, `weights` as a list of `{hub, revision, include, role}`, and `memory_bytes`, the memory the build needs loaded as a whole number of bytes — D215 (2), sent only where the pool knows it; and `memory_in_turns_bytes`, what it needs loaded in turns as its catalog entry states it — D290, a whole number of bytes, sent only where the entry states one, and refused for a task whose builds are never in turns; and `quantized`, `int8` for a build of GPM's own 8-bit linear layers — D292, sent only where the entry says it, and refused for a task of another library than diffusers, a precision other than `bfloat16` or `float16`, or with a `variant`; and `decode_in_tiles`, `true` for a clip's build whose decoder decodes in tiles — D338, sent only where the entry says it, and refused as anything but true or for another task than `text-to-video`; an agent of another engine is sent what it always was) — the **whole** desired state | Starts working toward it in the background, one pull at a time — deleting, in the same pass, each model it fetched itself that the state no longer names (§4, D289) — and answers at once with where each tag stands (on disk, loaded, pulling with bytes, last error, `fetched_by_agent`), free disk, the owner's floor, `deletes_what_it_fetched` (false where the owner set `allow_delete: false`, and for a container build), `deletes_after_s` (how long such a model is out of every set before it is deleted; 0 where its engine removes its own at once, `pytorch`), and the surplus, each with `fetched_by_agent`, while it waits out that time `delete_in_s`, and, where its automatic deletion failed, `delete_error`. `fetched_by_agent` is left out for an engine that keeps no record (a container build). A tag that failed is left alone for a minute, not retried every pass |
| `PUT /model-file` | The file's bytes; one header, `X-GPM-SHA256` (D182) | Writes it under the models directory as `upload/<sha256>`, kept only if the hash matches and the disk floor holds; answers where it stands. On an agent of several engines, refused `409 busy` while a pull or an install has the machine's disk past two seconds; on any agent, `408 upload_stalled` once nothing of the file has come for five minutes (§2.1) |
| `DELETE /models` | `{tag}` | §4's deletion by an operator, inside its bounds |
| `POST /models/unload` | `{tag}` and nothing else (D274) | Unloads that model from memory now, if it is loaded, and answers `{tag, unloaded, freed_bytes}` — `unloaded: false` where it was not loaded — and, from an Ollama agent, `freed_from`: `footprint` where `freed_bytes` is the runner's physical footprint on a Mac, `disk` where any server's copy was counted at the model's size on disk, Ollama's figure being under half of it, else `engine`, Ollama's own figure (D288, as in §3). Nothing is deleted. Refused: `400 bad_tag`; `404 not_in_set` (not a tag the pool gave this host); `409 model_pinned` (pinned by the pool's residency, by the agent, or by the machine's owner — an Ollama model kept for ever); `409 model_busy` (being pulled, the agent loading a model now, or — for the `pytorch` server — serving a request); `409 cannot_unload_alone`, with the engine's reason, for an engine that cannot unload one model alone; `502 engine_refused`. The supervisor asks it only for D273's room. Per engine: Ollama — a request with `keep_alive: 0` and no prompt, on every server of the machine (§2.4), which Ollama carries out once the model's running requests end; what each server's copy frees is counted as §3 counts it — on a Mac its runner's physical footprint, read before the model is let go and only where one server holds it, else its `/api/ps` figure; elsewhere that figure, or the model's size on disk by `/api/tags` where the figure is under half of it (`/api/tags` asked of the first server, at most 3 s; where it does not answer, Ollama's figures alone); `pytorch` — its server's `/v1/unload`; whisper.cpp — refused, one model is held for the life of the process; ONNX — refused, the server holds the whole set and would be restarted without it; vLLM and a container — refused, the model is the process |
| `POST /heartbeat` | — | Touches the dead-man timer's file on a host the pool created (D63). No body, and no other bound: it can only *postpone* a shutdown the pool could equally cause by going silent. A machine nobody rented carries no timer, and the verb says so |
| `PUT /engine/version` | `{version, switch}` and nothing else — `version` is `latest` or a version in the engine's own form; `switch` is a boolean (D151) | Works toward that version in the background — resolving, fetching or building, checking, staging — and answers **at once**, even to a switch, with `engine.install` (§2.3). `switch: true` starts the staged version, or the previous one when that is the version named — a rollback — in the background. Refused: `403 installs_not_allowed` unless the owner set `install_engines: true`; `409 busy` (a switch running), `not_staged`, `foreign_engine` (an engine it did not start holds the port), `older_than_running` (older than the version running, and not the one before it); `400` for anything else in the body |
| `POST /engine` | `{settings}` — `null`, or `{workers, models_held, context?, cards_per_copy?}` as bounded whole numbers; `cards_per_copy` is 1, 2, 4 or 8, and refused for an engine that cannot split a model (D114) | Writes the engine's start-up environment to the file the owner named, if it changed; runs the owner's restart command; waits for the engine to answer; reports the exit code, the tail of the output, and whether the engine came back — or, for an engine the agent runs itself (§2.3), stores the numbers beside its versions and restarts its own server with them |

A tag travels in a body, never a path, and must be a plain model tag — a name, optionally
namespaced and versioned. Anything with a scheme, a space, `..` or a leading dash is refused
before the engine sees it. `manage_models: false` on a host keeps its agent to `GET /facts`.

**Engine settings are numbers, the command is the owner's (D41).** The pool says how many requests
at once and how many models held; the agent's engine adapter turns those into the engine's own
variable names, so no name or text from the pool is ever written to a file or put in a process's
environment. Where they are written (`engine_env_file`) and what restarts the engine
(`restart_command`, an argument list, never a shell line) live in the agent's settings on that
machine; without them the verb is refused and the console says what the owner would add. A restart
drops whatever the engine is doing, so it is an operator's act — the host id typed again, answered
at once and carried out in the background (D162) — with one exception: the supervisor's pass asks
for one to start an engine its owner installed that serves none of the set it holds yet, once every
model is on disk, never while the host serves its set or has requests in flight (D160), and sends
the numbers only where the owner set `engine_env_file`. The agent reports the settings back as the
same numbers, so the console can show *what the pool needs* beside *what is set* without knowing
any engine's vocabulary.

A pull is stopped by closing its connection, which is how the engine cancels one; nothing is
left installed. The agent only ever releases a pin **it** set: a model the machine's owner keeps
loaded for their own reasons is not the pool's to unload.

## 8. Build order

1. Agent with facts only; supervisor reads them; console shows them; capabilities derived.
2. Pull and load/pin/unload to satisfy the model set and `residency`; plan shows the download.
3. Operator-defined restart and engine settings.
4. The agent behind an SSH tunnel.
5. The agent on hosts the pool rents (§9). **Built** — packed, pushed, started, asked for facts,
   the preparation path (delivering D57), its own heartbeat verb, and the worker count changed
   while the host runs (delivering D56).

Still not built, and still waiting on a package index: installing the agent over SSH onto a
*configured* host that someone else owns.

One agent for several engines (D214) is built in S20's stages: the agent's side — its settings
naming its engines, each engine's own and the machine's shared, protocol 2 beside 1 — in stage 3
(gpm-agent 0.57.0); the pool's side — its agents named once, several hosts on one agent, the pool's
ID — in stage 4; adding an engine from the console and `gpm-agent merge` in stage 6. Until stage 4
the pool speaks protocol 1 alone, so it drives an agent of one engine and refuses one of several.

Stages 1 to 4 are built. Every stage is tested against a real agent app and the fake engine: no GPU, no cloud account.

## 9. On hosts the pool rents (D63)

The offer does not state the facts that matter: machines with identical offers have differed
fourfold in throughput, for reasons visible only from the machine. So a rented host runs the same
agent, with the same closed verbs, and **the pool still dials**.

- **Put there by the pool, as a zipapp (D72).** Once the host's SSH answers, the pool copies a
  single `.pyz` — the agent and its pure-Python dependencies — and a key made for that host
  alone, and starts it with the host's own `python3` on the host's loopback. A host with no
  interpreter gets no agent, and joins without one. Nothing secret goes into the
  start-up script, which a provider stores and can read. The pool reaches the agent through a
  second forward on the SSH connection it already holds (stage 4). Each file is written beside its
  place and moved into it whole, so an agent running there never reads its archive half copied.
- **The one secret it may carry: the hub's read-only token** (D184), only where one of the host's
  builds — an ONNX file, a `pytorch` build, a container build's weights (D208) — is fetched from a
  repository that is gated or private (D395; how the pool knows, supervisor §6) — copied on that SSH connection's input as an owner-only
  file (`/var/run/gpm/hub.env`) and read into the agent's environment as `HF_TOKEN` when it
  starts; never on a command line, in its settings or the start-up script. Its engine's server is
  never given it. Before an agent is put on, the file an earlier one was given is removed, with what
  a copy cut short may have left beside it (`hub.env.new`). A hub of the operator's own (`HF_ENDPOINT`) goes in that file without the token too,
  while the pool holds a read token: that hub was the one asked. With none saved, the address is not
  sent.
- **What fetching without the token gives up** (D395): the hub holds a request without one to a
  lower limit, counted by the machine's address — which other customers of the same provider may
  share — so an agent there may have to wait out a `429` (§2.1) on a machine already billing.
- **A rented container host gets no agent** (D183): the machine is the build's image, whose server
  is the build's own; an agent there would look for a Docker to run images with — **unless its
  build names `weights`** (D208). Then the agent goes on first, as for ONNX, set up `--in-place`
  (`container_in_place`): it never runs Docker, fetches the weights into `/opt/gpm/models`, with the
  hub's read-only token where their repository needs it (D395), and reports the build on disk once they are complete and loaded once the
  server answers. The pool's start-up script starts the build's `start` only when the weights'
  complete marker is there. The server is not given the token, but runs as the same user, so the
  catalogued image could read the token's file.
  The agent runs on the image's own `python3`: an image without one cannot fetch its weights, and
  the host is given up once the agent's attempts are spent, saying so.
- **Packed once a run, never once a state directory.** The archive is built from the agent
  installed beside the supervisor, and an archive an *earlier* run left on disk is not reused:
  a pool running today's agent would otherwise ship a file packed weeks ago. Seen live — every
  rented host was given an agent whose `init` predated the options the pool had begun sending
  it, and each one joined agentless with `unrecognized arguments`, silently, because the file
  was present and presence was taken for currency. Packing costs about a second per run.
- **It is the preparation path.** `PUT /models` works toward the model set and loads each model
  **as its own download finishes, while the next one downloads** (D57, completed by D83 — one
  load at a time, so two large models never contend for accelerator memory) rather than pulling everything and then loading
  everything — which left the accelerator idle through the whole last phase of a billing host,
  measured live at 78 seconds. `POST /engine` changes the worker count (D56). Neither needed a
  new verb.
- **One new verb, and more facts.** `POST /heartbeat`, with no body, touches the dead-man timer's
  heartbeat file — it runs **beside** the pool's SSH heartbeat, not instead of it, until it has
  been seen working on a live host — it can only postpone a shutdown the pool could equally cause by going silent.
  `GET /facts` adds load average, accelerator utilisation and memory, and measured generation
  rate. The verb list stays closed; the test that guards it is edited for exactly this.
- **Ollama on several cards** (D190). The start-up script starts the one server at boot, before the
  agent's archive is there. Once the agent answers, before any model is pulled, the pool asks it
  once to start its engine again (`POST /engine` with the host's own numbers — its workers, its set,
  its context); the pool's restart script then finds the archive and runs `ollama-start` (§2.4). The
  pool asks only where every model the host is for has a known size and the set fits the smallest
  card by its own sizing (D191) — otherwise the one server stays (`engine_one_server`). A host whose
  facts already say what the launcher chose (`engine.layout`) is not asked; a restart that does not
  come back is said (`engine_per_card_failed`) and the host prepares on what serves. A router found
  not running (`engine.layout.running` false, the engine not answering) has the engine started again
  the same way, three times at most, two minutes apart (`engine_per_card_recovered`). The install
  stops an agent already running by a pattern anchored to the agent's own command line
  (`… gpm-agent.pyz -c <settings> serve`), never the router or the launcher from the same archive.
- **The restart command is the pool's here.** On a host the pool created, what restarts the
  engine comes from the pool's own start-up material — what the pool creates is the pool's to
  configure — fixed at installation and never sent over the protocol. On a delegated host it
  remains the owner's (D41), unchanged.

Three rules keep the agent from becoming a new way to lose money:

1. **The dead-man timer stays an independent script**, armed first, with the instance-scoped
   credential. If the agent dies, the timer still fires.
2. **No agent is never fatal.** A host whose agent has not answered within `agent_wait_s` is
   prepared over the engine's API as before, the reason is recorded, and it joins.
3. **Installing it overlaps the first model download**, so it adds nothing to the billed path.

