# gpm-agent

The optional host agent for a [GPM](../README.md) pool. Install it on a machine you add to a
pool and the pool learns **what the machine is** — accelerators, memory, free disk, engine
version, models on disk — instead of being told, and checked by nobody.

```sh
uv tool install gpm-agent   # a lasting install (`uvx` runs from a cache uv may clear)
gpm-agent init              # mints the agent key, prints it once, stores only its hash
gpm-agent serve             # loopback by default, port 8095
```

On a machine whose owner gives it the engine (S9): `gpm-agent init --install-engines
--start-at-login --prerequisites` — the agent then installs, runs and upgrades the engine,
starts with the machine, and installs ffmpeg and a compiler (on Linux with `make` and `cmake`)
where missing (`--admin` lets it use `sudo` where a platform needs it); `init` ends non-zero while
something is still needed. `gpm-agent startup status` shows whether the agent started with the
machine answers; `gpm-agent init --rotate` starts it again with the new key; `gpm-agent startup
remove` stops it, and leaves the engine it started serving until the machine restarts or you end
that process. On Windows the settings file, and any program or engines directory it names, must
be under your profile (`%USERPROFILE%`): a folder elsewhere is usually one every user of the
machine can change.

On a Linux machine with an NVIDIA card (S10), `--engine vllm` with `--install-engines` has the
agent install vLLM from PyPI — only the exact wheels, checked by hash, of the locked set it carries
for its Python (3.11–3.14) and processor — and run it once the models it holds are on disk.
vLLM 0.34.0 (and 0.33.0) needs NVIDIA driver 580.65.06 or later and a card of compute capability 7.5 or higher;
`--prerequisites` checks both and installs Python's `venv`. `--engine auto` lets the agent choose
each time it starts: vLLM on an Ampere or newer card with that driver, Ollama anywhere else, with
the reasons in its facts and on the pool's Hosts screen. **Not yet run on real hardware**: built
and tested against fakes only, so the first install on a real machine is also its first check —
see the story's [unverified list](../docs/stories/S10-vllm-on-owned-machines.md#unverified).

On the pool's machine, put the key in an environment variable and name it on the host:

```yaml
hosts:
  - id: workstation
    kind: fixed-remote
    transport: { type: https, base_url: "https://workstation.example:11434", bearer_env: WORKSTATION_KEY }
    agent:     { url: "https://workstation.example:8095", bearer_env: WORKSTATION_AGENT_KEY }
```

If the pool reaches this machine through an SSH tunnel, leave the agent on loopback and give
the pool its port instead — `agent: { remote_port: 8095, bearer_env: … }` — and it is forwarded
over the same SSH connection, exposed to nothing.

**What it can be asked to do is a closed list** of four: restart the engine with *your* command
(below); report facts; hold this set of model
tags (it pulls what is missing, pins or releases as the host's `residency` says, and deletes a
model it pulled itself once the pool has not named it for ten minutes and nothing holds it loaded —
never one you put there yourself); delete any other tag, when an operator presses the button for it. There is no operation that takes a
command, a path or a URL from the pool, and there never will be. The pool dials the agent; the agent never dials the pool, never sees a request
or a response, and never holds a pool or provider credential.

This machine's owner has the last word, in `~/.config/gpm-agent/agent.json`: `min_free_disk_gb`
(pulls stop before free disk falls under it; default 10), `allow_delete` (whether a model may
ever be deleted here — by the pool's operator, or by the agent once a model it pulled leaves the
pool's set) and `restart_command` (how the engine is
restarted — the pool may ask for it to run, never say what it is).

To let the pool restart the engine and set how it runs, add both to `agent.json` yourself:

```json
"restart_command": ["systemctl", "restart", "ollama"],
"engine_env_file": "/etc/ollama/gpm.env"
```

and point the engine's service at that file (systemd: `EnvironmentFile=/etc/ollama/gpm.env`). The
pool sends whole numbers — requests at once, models held — and the agent writes them under the
engine's own variable names. It never receives a variable name, a value as text, a path or a
command, and a restart happens only when an operator presses the button for it — or, for an engine
like vLLM that serves only what it was started with, when every model the pool asked for is on disk
and the engine serves none of them yet (D160). Without `engine_env_file`, that restart is your
command alone, with no numbers.

**One agent, or one for each engine.** An agent runs the engine `init` gave it. To run several
from one agent, name them in `agent.json` in place of `engine` and its settings — each engine's
own settings under its name, the key, listener, disk floor and `allow_delete` the machine's for
all of them:

```json
"engines": {
  "pytorch":     { "install_engines": true },
  "whisper-cpp": { "install_engines": true }
}
```

An engine named there without an address takes the first port of its own band, and its models go
under `~/gpm-agent-models/<engine>` (`models_root` changes the root; an Ollama you run yourself
keeps its own store). That suits an engine added new. **To make agents you already run into one**,
copy each engine's own settings from its file under its name — at least `models_path` and
`engine_url`, and `engine_env_file` and `restart_command` where it has them — or an Ollama the agent
installed would start empty and pull every model again:

```json
"engines": {
  "ollama":      { "install_engines": true, "engine_url": "http://127.0.0.1:11434", "models_path": "~/.ollama/models" },
  "whisper-cpp": { "install_engines": true, "engine_url": "http://127.0.0.1:8178",  "models_path": "~/gpm-whisper-models" }
}
```

and rename each engine's state file beside the settings to `agent.state.<engine>.json`. The agent
refuses to start, naming the directory, where an engine named without its `models_path` has models
its state file says were kept in another one — or, for a file from before that was recorded, where
the directory it would now be given is not there. A restart, a reboot or a deleted models directory
never is, nor an engine whose models are not files there (`container`).

One agent has one key for all its engines: to keep two engines apart, run an
agent for each, as before — still a first-class way to run, not a deprecated one. Until the pool
learns to drive several engines on one agent (S20 stage 4), an agent of several is refused by the
pool, which says so.

The full design: [docs/spec/host-agent.md](../docs/spec/host-agent.md).
