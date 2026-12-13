# GPM in an on-premises data center

A guide for running a pool over GPU servers you own — dozens to hundreds of Linux machines, NVIDIA
or AMD cards — on a network with no route to the internet, or one only through a proxy. It says
what works on the current release, how to write the pool's hosts from an inventory, how to turn
off what the pool's own machine would otherwise fetch from the internet, and how each server's
agent is pointed at your internal mirrors.

What is planned beyond this — host groups and labels, agents' keys in a file, certificates in
place of tunnels, confinement to your own machines, an internal rate per card-hour, Kubernetes as a
provider — is in [S26](stories/S26-on-prem-data-center.md), with its build stages.

## What works today

| Need | How |
|---|---|
| Each GPU server in the pool | A `fixed-remote` host: routed after `local` and before anything rented (D4). One `hosts:` entry per server — written from your inventory (below) |
| The engine installed and kept current | The server's agent installs and runs Ollama, vLLM, whisper.cpp, ONNX Runtime or `pytorch` where you allow it: `gpm-agent init --engine auto --install-engines --start-at-login` — vLLM on Linux with an NVIDIA card of compute capability 8.0 or higher, Ollama anywhere else, an AMD card included |
| Several cards per server | Automatic, from the agent's facts: a vLLM copy of each model per card (D107); an Ollama server per NVIDIA card where the models fit one card, else one across them all (D190, D191) |
| A secure path to each server | An SSH tunnel per host, its host key pinned (D30), the agent reached through a second forward; or `https` to an agent serving your CA's certificate (`tls_certfile`, `tls_keyfile` in its settings; `verify: /path/to/ca.pem` on the pool's side) |
| HTTPS for the apps, the console and the control API, with your CA's certificate | Given when the pool starts, beside or instead of the file: `gpm serve --tls-certfile /etc/gpm/pool.pem --tls-keyfile /etc/gpm/pool.key` (or `GPM_TLS_CERTFILE`, `GPM_TLS_KEYFILE`; an encrypted key's password from `--tls-keyfile-password-file`); both listeners serve it, the control API its own with `--control-tls-…`. Clients trust your CA with `GPM_CA_FILE`, `--ca-file` or the SDK's `verify=`. A renewed certificate is served from the next restart ([console-and-control-api.md](spec/console-and-control-api.md) §1.1) |
| No internet | The agent's sources in its settings (below), asked at setup; the pool's own lookups turned off (below) |
| Maintenance | Drain, out of service, return — one host at a time, from the console, `gpm` or the control API; the router follows the file without a restart (D113) |
| Several teams | A workload per team, with its key, lease, budget and latency target (D115); named app keys on the shared workload (D193); a team's program creating its own workloads within a grant (D117); reserved workers on your own machines (D199) |
| Data that must stay inside | `X-GPM-Keep-On: owned` on a request, or a workload's plan of `local` and `fixed` sources only (D201). Strongest: a pool with no `rented:` section and no hosted hosts cannot send anything out at all |

## The pool's hosts, from an inventory

[`examples/hosts-from-inventory.py`](../examples/hosts-from-inventory.py) turns a CSV your own
tooling exports — `id,address[,engine][,workers]`, one server per line — into the `hosts:` section
of the pool's file: each server a `fixed-remote` host over an SSH tunnel, its agent through a
second forward, its agent's key read from a variable named after the host. It is an example to
adapt (your SSH user, ports, workers), and it refuses a line it cannot write safely rather than
write half a file.

```sh
python examples/hosts-from-inventory.py inventory.csv > hosts.yaml
# put the section into a copy of pool.yaml, then:
gpm config plan -f pool.yaml.new    # what the change does, before anything moves
gpm config apply -f pool.yaml.new   # applied; the router follows it without a restart
```

Each agent's key is printed once by `gpm-agent init` on its server; give it to the pool's machine as
the variable the host names (`AGENT_KEY_GPU_R12_07=…` in the supervisor's environment — never in the
pool's file). Until stage 2 of S26, every server is its own entry and its own variable, and a
rotated key reaches the pool when the supervisor restarts.

## The pool's machine without internet

The supervisor looks a few things up on the internet by default. Turn each off in the pool's file:

```yaml
pool:
  price_list_url: null        # the public price list the console proposes hosted prices from (D176)
directory:
  refresh_hours: 0            # the default: the model directory is never refreshed unasked
  look_up_sizes: false        # no build's published size is read from Ollama's site or the hub (D207)
  ollama_library: false       # Ollama's library is never read
  hub_builds: none            # no vLLM build is looked up on the hub
```

and state each build's `size_gb` in the catalog, since nothing will look it up. A pool with no
`rented:` section rents nothing, so it asks no provider and looks up no engine image (D177); one with
no hosted hosts calls no hosted API. If a mirror of the hub can be reached from the pool's machine,
`HF_ENDPOINT` in the supervisor's environment points its hub lookups there instead.

## Each server's agent: its sources

The agent fetches three kinds of thing, each from a public source by default:

| What | Public source | Setting | Stands for |
|---|---|---|---|
| Model weights for vLLM, `pytorch`, ONNX, whisper.cpp and a container build | the model hub, `https://huggingface.co` | `hub_endpoint` | `HF_ENDPOINT` |
| The locked sets that install vLLM, ONNX Runtime and `pytorch`, and whisper.cpp's `cmake` | PyPI, `https://pypi.org/simple` | `package_index` — an index, or the absolute path of a directory of wheels | `GPM_PYPI_INDEX` |
| Ollama's and whisper.cpp's releases, and whisper.cpp's source | GitHub's API, `https://api.github.com` | `releases_api` | `GPM_GITHUB_API` |

and two settings say how any of them is reached:

| Setting | What | Stands for |
|---|---|---|
| `ca_file` | The CA certificates (PEM) every fetch of the agent's trusts — **in place of** the public authorities, as `SSL_CERT_FILE` means everywhere. Where some fetches still reach public sources (through a proxy that does not inspect TLS), give a bundle holding both | `SSL_CERT_FILE` |
| `https_proxy` | The proxy every https fetch goes through, but those to this machine's own addresses | `HTTPS_PROXY` |

They live in the agent's own settings file (`~/.config/gpm-agent/agent.json`), because **an agent
started with the machine is given only `PATH`** (D154): a variable exported in a shell reaches an
agent started by hand, and no other. As the agent starts, each setting is put into its own
environment under the name it stands for — **unless the environment already holds that name, which
wins** (said in its log). Then:

- every fetch of the agent's own — the hub, the releases — uses them;
- pip is given the CA file (`--cert`) and the proxy (`--proxy`, unless the index is on this machine
  or your `NO_PROXY` exempts it);
- the Ollama server the agent runs is given the proxy and the CA file, for its pulls;
- no other program the agent starts is given them, but your own `restart_command`, which runs with
  the agent's environment as it always did.

**What is checked does not change, and what each check rests on differs.** Every wheel of a locked
set is checked against a digest GPM's release recorded and the agent carries (`--require-hashes`):
a package index can serve nothing a set does not name — it can only fail to serve. An engine's
files are checked against the digests its release listing gives, and a hub file against the sizes
and digests the hub's listing gives — and those listings come from the mirror itself. So **a hub or
releases mirror is trusted as the public source is**: name only one your organisation runs, and
know that the agent sends it the hub's token (`hub_token_file`, `HF_TOKEN`) or a `GITHUB_TOKEN`
where it has one. A proxy carries every https fetch: internal mirrors behind it must be reachable
through it (the settings name no `NO_PROXY`; setup checks each mirror as it will be reached).
**None of them is the pool's**: no verb carries
a source, and the pool cannot point an agent anywhere — the settings are written on the machine,
by its administrator.

### Asked at setup

At a terminal, `gpm-agent init` for a new agent tries the public sources its engines need. Where
one cannot be reached, it asks — first for a proxy and a CA file, in case either reaches it; then
for the internal mirror — checks each answer on the spot (it answers, its certificate verified
with the CA file given) and writes them into the settings:

```text
$ gpm-agent init --engine auto --install-engines --start-at-login
Checking where this agent fetches from:
the model hub, https://huggingface.co: could not be reached (…)
the package index, https://pypi.org/simple: could not be reached (…)
the engines' releases, https://api.github.com: could not be reached (…)

Some public sources could not be reached. If this network reaches them through a proxy, …
  the HTTPS proxy (http://proxy.example:3128); empty for none:
  the CA file (PEM) your internal sources' certificates are signed by; empty for the public authorities: /etc/pki/internal-ca.pem
…
  the model hub to use instead — the address of a mirror that answers as the hub's API does …: https://nexus.example/repository/hf-proxy
  https://nexus.example/repository/hf-proxy: answers
```

A setup run by your configuration management has no terminal. It names the sources as options,
and adds `--check-sources` to have the public ones tried too: where one cannot be reached and no
mirror is named, it **refuses and writes nothing**, naming what it could not reach and the option
that names a mirror — rather than leave an agent that installs half.

```sh
gpm-agent init --engine auto --install-engines --start-at-login --check-sources \
  --package-index https://artifactory.example/api/pypi/pypi-remote/simple \
  --hub-endpoint https://nexus.example/repository/hf-proxy \
  --releases-api https://releases-mirror.example/api \
  --ca-file /etc/pki/internal-ca.pem
```

For an agent already set up, `gpm-agent sources` shows them, `gpm-agent sources --check` tries
them, and the same options change them (an empty value, `--hub-endpoint ""`, unsets one); the
agent reads them when it starts, and one that starts with the machine is started again.

**Each address is held to a form**: https — plain http only on the machine's own loopback, since a
source's answers say what its files must hash to — with no user name or password in it (the
settings, the environment and the install log would all hold it), and no query. A proxy that needs
a password is not supported yet.

### What each mirror must answer

- **The hub**: the hub's own API — `GET <hub_endpoint>/api/models/<owner>/<name>/tree/<revision>?recursive=true`
  and `GET <hub_endpoint>/<owner>/<name>/resolve/<revision>/<file>` — as a repository manager's
  proxy of the hub does (Sonatype Nexus documents one) or a copy of the hub's files served so. A
  path in the address is kept (`https://nexus.example/repository/hf-proxy`).
- **The package index**: a simple index (PEP 503) listing each file with its sha256, holding every
  wheel of the locked sets the agent carries (`agent/src/gpm_agent/vllm_sets`, `onnx_sets`,
  `pytorch_sets`) for your machines' Python and processor, and cmake's (`whisper_build.CMAKE_WHEELS`).
  An Artifactory or Nexus proxy of PyPI does. A **directory of wheels** must hold only those wheels:
  pip chooses among a directory's files by their tags before it checks a digest.
- **The releases**: GitHub's REST API for the engines' repositories — `/repos/<owner>/<repo>/releases/latest`,
  `/releases/tags/v<version>`, `/releases?per_page=…`, `/releases/assets/<id>` (the file, asked
  with `Accept: application/octet-stream`), and for whisper.cpp `/git/ref/tags/<tag>`,
  `/git/tags/<sha>` and `/tarball/<commit>` — each release listing its files' `digest`.

### Ollama's models

Ollama pulls its models from Ollama's registry, which names no mirror. On a machine that cannot
reach it, **place the models on the disk**: copy an Ollama model store (`~/.ollama/models`, or the
agent's `models_path`) filled where there is internet. The agent finds the tags already there and
pulls nothing; it never deletes a model it did not fetch (D289). Setup says so where the registry
cannot be reached. Pulling from an internal registry by its host name is unverified (S26).

### Installing the agent itself

Put GPM's release wheels, and their dependencies', into your internal index, and install from it:

```sh
uv tool install gpm-agent --index-url https://artifactory.example/api/pypi/pypi-remote/simple
```

## What is not verified yet

- Whether Ollama honours `SSL_CERT_FILE` on macOS (Go reads it on Linux), and a proxy for its pulls,
  has not been checked against a real Ollama.
- A repository manager's proxy of the hub answering the agent's listing (`tree`) the way the hub
  does; a GitHub mirror answering every path above.
- The live check of [S26](stories/S26-on-prem-data-center.md)'s first stage: an agent fetching a
  build from a local hub mirror, and installing a locked set from a directory of wheels.
