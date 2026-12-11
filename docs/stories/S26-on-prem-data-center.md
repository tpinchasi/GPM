# S26 — A pool over an on-premises data center: many owned GPU servers, several teams, no internet

> Status: **proposed** (2026-12-10); **the owner answered its open questions on 2026-12-11** (see
> [The owner's answers](#the-owners-answers-2026-12-11)). **Stage 1 built** (2026-12-11,
> D333): the guide, [docs/on-prem.md](../on-prem.md), and the agent's sources in its
> settings, asked at setup — its live check still to run. Nothing else in it is specification until
> its decisions are recorded. Part of the [feature list](README.md). Builds on S9 and S10 (the agent
> installs and runs engines on the operator's own machines), S17 (one Ollama per card), D214 (one
> agent, several engines), D302, D303 and D309 (AMD's cards), D115, D117 and D193 (workloads,
> provisioning keys, named app keys), D199 and D201 (a plan's sources and `X-GPM-Keep-On`), and
> takes up part of D17 (host trust, deferred since the first design).
>
> **The owner's ask** (2026-12-10): "if i have a on-prem data center with gpu, i want to be able to
> use GPM for this - design and plan for build".

## The story

An organisation owns a data center with GPU servers: dozens to hundreds of Linux machines, each with
four or eight cards, some NVIDIA, some AMD, in racks that belong to different teams. Some servers are
plain machines; others sit behind a scheduler the data center already runs — Kubernetes with the GPU
vendors' operators, or Slurm. The network has no route to the internet, or only through a proxy;
models, packages and images come from internal mirrors. Several teams want inference from those
cards without each running its own serving stack, each paying for what it uses at the
organisation's internal rate, and some of their data must never leave the building.

They put GPM in front of it: one URL and one key per application, the servers enrolled once, the
teams' programs given keys bounded by grants, and — when the building is full — overflow to rented
clouds only for data that may go there.

## Why

- **The owner asked** (2026-12-10).
- **It is the case the economics already point to.** [economics.md](../economics.md) found a rented
  pool 3–10 times the price of a managed API for popular models, and named where a pool earns its
  keep anyway: models nobody hosts, data that cannot leave, capacity under one's own control. An
  on-premises data center is all three at once, with hardware already paid for.
- **Most of the parts exist; they were built for one operator's few machines.** Configured hosts,
  the agent that installs engines, AMD facts, workloads, keys and budgets all work today (next
  section). What does not yet hold is the scale (hundreds of hosts, each listed and keyed by hand), the
  shape of the network (no internet, an internal CA), several teams' accounting, and the schedulers a
  data center already runs.

## What works today, without new code

An operator could do this tomorrow, on the current `main`:

| Need | What GPM does today | How |
|---|---|---|
| Each GPU server in the pool | A `fixed-remote` host, routed after `local` and before anything rented (D4) | One `hosts:` entry per server: its transport, its workers, optionally `engine` and `models` (which of the pool's models it holds, D89) |
| The engine installed and kept current | The host's agent installs, runs and upgrades Ollama, vLLM, whisper.cpp, ONNX Runtime and the `pytorch` engine where the machine's owner allows (`install_engines`, D150–D153, D157–D161) | `gpm-agent init --engine auto --install-engines --start-at-login` on the server: vLLM on Linux with an NVIDIA card of compute capability 8.0 or higher and a new enough driver, Ollama everywhere else — an AMD card included, from Ollama's ROCm package |
| Models fetched, loaded and held | The agent pulls only catalogued builds, loads them as `residency` says, keeps a free-disk floor, deletes only what it fetched itself (D40, D289) | The pool's `model_set` and catalog; the plan shows each host's download in gigabytes before anything moves |
| Several cards per server | vLLM runs a copy of each model on every card behind the agent's router (D107); Ollama one server per NVIDIA card where the models fit one card, else one server across them all (D190, D191) | Automatic from the agent's facts. A machine of AMD cards stays one Ollama server (D309) |
| AMD cards | The agent's facts list every card the `amdgpu` driver holds, with its memory (D302); Ollama runs on them | `engine: auto` or `engine: ollama`. Ollama on an AMD card has run on a rented machine (D309); the agent's AMD facts are tested only against made-up kernel files so far (STATUS) |
| Several engines on one server | An agent per engine on the same machine, each its own host, is first-class (host-agent §2.1); memory they share is counted by the machine's identity (D273) | Two `gpm-agent init` with different settings files and ports. One agent of several engines is built on the agent's side; the pool's side is S20's stage 4 |
| A secure path to each server | An SSH tunnel per host with pinned host keys, held by the supervisor or by `gpm forwarder` (D30, D110); the agent reached through a second forward. Or `https`: the agent serves TLS from a certificate its owner gives it (`tls_certfile`, `tls_keyfile`), and the pool checks it against a private CA (`verify: /path/to/ca.pem`) | Per host, in `transport` and `agent` |
| No internet | The agent fetches from mirrors its owner names in its environment: `HF_ENDPOINT` (a hub mirror), `GPM_PYPI_INDEX` (an index or a directory of wheels, every file still checked against the digest GPM's release recorded), `GPM_GITHUB_API` (Ollama's and whisper.cpp's releases). The supervisor reads `HF_ENDPOINT` too | Set in the environment of an agent started by hand, or by a service definition its owner writes. The supervisor's own lookups are turned off with `directory.look_up_sizes: false`, `directory.ollama_library: false`, `directory.hub_builds: none` and `pool.price_list_url: null`, each build's `size_gb` stated in the catalog |
| Maintenance on a server | Drain, out of service (its memory given back, D306), return; the router follows the file without a restart (D113) | Console, `gpm`, the control API — one host at a time |
| Several teams | A workload per team: its own key, lease, budget and latency target (D115); named app keys on the shared workload, each counted apart (D193); a team's program creating its own workloads within an operator's grant and a pool-wide daily cap (D117) | `gpm workload create`, `gpm app create`, `gpm provisioner create` |
| A team's share of owned servers | Reserved workers: a workload gets first call on N workers of the operator's own machines (`reserve: {fixed: N}`), within `workloads.max_reserved_share` (0.5 by default) | Set by the operator only, never by a program's key (D199) |
| Data that must stay inside | `X-GPM-Keep-On: owned` keeps a request on `local` and `fixed` hosts, checked when the router picks a host, so retries and failover cannot escape it (D201); a workload's plan may make it the default | Per request, or per workload plan. Strongest: a pool with no `rented:` section and no hosted hosts cannot send anything out at all |
| Overflow to clouds | Rented machines under leases with dollar caps (Vast, RunPod, Verda), hosted APIs within budgets; a workload's plan says `steady: fixed` and `when_full` rented or hosted (D198–D199); dynamic allocation rents on queue pressure where enabled (D66) | As today |
| Watching it | Hourly stats per app, model, host and provider (`GET /pool/stats`, the Dashboards screen, D194–D197); the decision log and its live stream; every configuration version kept | As today |

So a data center of a few dozen plain servers, one team or several, with an operator who can write
or generate `pool.yaml`, can run GPM now. A sketch of one server:

```yaml
hosts:
  - id: gpu-r12-07
    kind: fixed-remote
    engine: ollama
    workers: 8
    transport: { type: tunnel, ssh_host: gpu-r12-07.dc.example, ssh_user: gpm,
                 ssh_key: ~/.ssh/gpm_pool, remote_port: 11434 }
    agent: { remote_port: 8095, bearer_env: AGENT_KEY_GPU_R12_07 }
```

What stops it short of a data center, each covered below:

1. **Every host is written out in full, and every agent's key is its own environment variable** on
   the pool's machine. Three hundred servers are three hundred entries and three hundred variables,
   and a rotated key reaches the pool only when the supervisor restarts.
2. **No labels.** There is no rack, team or room on a host, so maintenance of a rack is one host at
   a time, and the dashboards cannot group by team.
3. **Mirrors live only in the agent's environment, and an agent started with the machine gets only
   `PATH`** (D154) — so `HF_ENDPOINT` and the index reach only an agent started by hand. Engines the
   agent starts are given a short list of variables, so no proxy or CA bundle reaches Ollama's own
   pulls. Ollama's models come from Ollama's registry, which has no documented mirror.
4. **A tunnel per server**: an `ssh` process per host, and another for its agent. Fine for tens;
   unmeasured for hundreds. The alternative, `https` to the engine, needs an authenticating proxy in
   front of every engine, which the operator builds.
5. **vLLM cannot split a model too large for one card on an owned server**: splitting across cards
   (D114) is configured per rented profile only. (Ollama runs one server across every card when a
   model does not fit one, D191.)
6. **Owned capacity has no price.** The pool counts dollars only where a provider charges them, so
   no team can be shown what its use of owned cards cost.
7. **Confinement is per workload or per request.** A workload whose plan names only `local` and
   `fixed` sources is held there — no request option widens a plan. But nothing says "this model, or
   this app on the shared workload, never leaves the building, whatever the request says".
8. **Schedulers are not providers.** GPM cannot ask Kubernetes or Slurm for a GPU and give it back.
9. **One router, one supervisor, one SQLite file**, never measured beyond a handful of hosts; no
   metrics a data center's monitoring can scrape; and the decision log does not say which operator's
   key made a change.

## What the research found (2026-12-10)

**Kubernetes and the GPU operators.**
- A GPU reaches a pod through a device plugin, as an extended resource named `nvidia.com/gpu` or
  `amd.com/gpu`. "Extended resources are only supported as integer resources and cannot be
  overcommitted", and "Devices cannot be shared between containers"
  ([Kubernetes, device plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/));
  GPUs are asked for in `limits` ([Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)).
- Dynamic Resource Allocation, which selects devices by their attributes rather than by count, is GA
  and on by default from Kubernetes 1.34
  ([Kubernetes blog, 2025-09-01](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/)).
- **NVIDIA's GPU Operator** installs the driver, the container toolkit, the device plugin, the MIG
  manager and the DCGM exporter (Prometheus metrics per card). Without internet it needs "all images
  to be hosted in a local image registry that is accessible to all nodes", and a local package
  mirror unless precompiled driver containers are used
  ([air-gapped install](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/install-gpu-operator-air-gapped.html)).
  Sharing a card by time-slicing interleaves pods on it; unlike MIG, "there is no memory or
  fault-isolation between replicas"
  ([GPU sharing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)).
- **AMD's GPU Operator** deploys the device plugin, a node labeller and AMD's Device Metrics Exporter
  (Prometheus format, also usable outside Kubernetes)
  ([GPU Operator](https://instinct.docs.amd.com/projects/gpu-operator/en/latest/),
  [metrics exporter](https://instinct.docs.amd.com/projects/device-metrics-exporter/en/latest/)).
- **Kueue** gives teams quotas over a cluster's GPUs — a ClusterQueue per team, borrowing unused
  quota within a cohort, reclaiming it by preemption
  ([Kueue, ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)). A pod joins a
  queue by a label.
- A pod's `activeDeadlineSeconds` is how long it may be active "before the system will actively try
  to mark it failed and kill associated containers"
  ([Pod API reference](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/pod-v1/)):
  an end the cluster enforces whether or not whoever made the pod is still alive. On a running pod
  it may only be set where unset or lowered: "updating the field from a positive number to a
  smaller, non-negative number" ([Pods](https://kubernetes.io/docs/concepts/workloads/pods/)).

**Slurm.**
- `slurmrestd` is Slurm's REST API: JSON over HTTP, with a user name and a JSON Web Token in
  `X-SLURM-USER-NAME` and `X-SLURM-USER-TOKEN`, or local users over a UNIX socket. It "is not
  designed to be directly internet facing", supports "only unencrypted and uncompressed HTTP", has
  "no protection against man in the middle or replay attacks", and should sit behind a TLS proxy
  ([REST API](https://slurm.schedmd.com/rest.html),
  [quick start](https://slurm.schedmd.com/rest_quickstart.html)).
- Any user may get a token for themselves — "a user may use the command to generate tokens for
  themselves by simply calling" `scontrol token` — unless the site sets
  `AuthAltParameters=disable_token_creation`; a token lasts 1800 seconds unless a lifespan is given
  ([JWT authentication](https://slurm.schedmd.com/jwt.html)). Between hosts, Slurm checks "the UID
  and GID of a request" with MUNGE, whose key the compute nodes hold too
  ([authentication](https://slurm.schedmd.com/authentication.html)): a process running as a user on
  a node is that user to Slurm, with no token at all.
- A job past its time limit is ended by Slurm (state `TIMEOUT`)
  ([sbatch `--time`](https://slurm.schedmd.com/sbatch.html)): like a pod's deadline, an end that
  holds if the submitter is gone. "Only a privileged user can increase a running or suspended
  job's TimeLimit" ([scontrol](https://slurm.schedmd.com/scontrol.html)).
- `pam_slurm_adopt` lets a user SSH only into nodes where they have a running job, and puts that
  session inside the job's cgroup ([pam_slurm_adopt](https://slurm.schedmd.com/pam_slurm_adopt.html)) —
  the same SSH path the pool already uses on a rented machine, bounded by the job.

**Partitioning a card.**
- **NVIDIA MIG** splits a card of compute capability 8.0 or later into up to seven instances, "each
  with dedicated compute and memory resources"
  ([MIG user guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/)). Changing the layout
  is a hardware reconfiguration: "MIG Manager requires that no user workloads are running on the GPUs
  being configured", and a reboot may be needed
  ([GPU Operator with MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/24.9/gpu-operator-mig.html)).
- **AMD Instinct** cards (MI300 series) partition compute — SPX (one device), DPX, CPX (each XCD a
  device of its own, eight per MI300X) — and memory (NPS1, NPS4), set with `amd-smi`; which pairs are
  valid depends on the card ([amd-smi, GPU partitioning](https://rocm.docs.amd.com/projects/amdsmi/en/latest/conceptual/partition.html),
  [MI300X partitioning](https://instinct.docs.amd.com/projects/amdgpu-docs/en/develop/gpu-partitioning/mi300x/overview.html)).

**Power.** Redfish is the DMTF's REST and JSON interface to a server's management controller,
described by the DMTF as "a secure, multi-node capable replacement for IPMI-over-LAN"; powering a
server on or off is a `POST` to its `ComputerSystem.Reset` action
([DMTF Redfish](https://www.dmtf.org/standards/redfish),
[Redfish tech note](https://www.dmtf.org/sites/default/files/Redfish_Tech_Note-Feb-18-2020.pdf)).
IPMI over LAN is a binary protocol, reached in practice through a command-line tool.

**Mirrors.**
- The hub's client takes `HF_ENDPOINT` for a private hub or a proxy (Sonatype Nexus, for example,
  proxies the hub this way), and `HF_HUB_OFFLINE` for none at all
  ([environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables),
  [Nexus](https://help.sonatype.com/en/configure-hugging-face-with-nexus.html)).
- pip takes any index (`--index-url`) or a directory of wheels — what GPM's agent already uses.
- **Ollama documents no mirror.** Community reports pull a model from a self-hosted registry by its
  host (`registry.example/library/model:tag`, `--insecure` for plain HTTP), and note that Ollama's
  registry "is somewhat a docker registry, but also somewhat not", so ordinary pull-through caches
  fail ([one such project](https://github.com/simonfrey/ollama-registry-pull-through-proxy)).
  Unverified here.
- vLLM's AMD builds come from vLLM's own image (`vllm/vllm-openai-rocm`; AMD's `rocm/vllm` images
  are deprecated) or its own wheel index, not PyPI
  ([vLLM, Docker](https://docs.vllm.ai/en/stable/deployment/docker/),
  [ROCm, vLLM](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html)).

**The pool's own state.** SQLite's write-ahead log, which the pool uses, "does not work over a
network filesystem" ([SQLite WAL](https://www.sqlite.org/wal.html),
[SQLite over a network](https://sqlite.org/useovernet.html)): the database must stay on the pool
machine's own disk, so a second machine cannot share it live.

**Metrics.** Prometheus scrapes a plain-text format over HTTP GET
([exposition formats](https://prometheus.io/docs/instrumenting/exposition_formats/)); the GPU
operators' exporters already publish per-card figures in it.

## Design (proposed)

### Scope

**In:** many owned Linux servers with NVIDIA or AMD cards, enrolled and identified at scale; labels
and maintenance by rack or team; networks without internet; several teams' keys, shares and
chargeback; a rule that keeps a model or an app inside the building; the pool's availability, scale,
metrics and audit; partitioned cards read as cards; Kubernetes as a provider; bursting to
clouds as today.

**Out, and why:**
- **Installing drivers, CUDA, ROCm or container toolkits.** The GPU operators and the data center's
  configuration management own them; the agent checks prerequisites and says what is missing, as it
  does now.
- **Setting a card's partitions** (MIG, AMD's modes). It needs root, an idle card and sometimes a
  reboot, and the data center's tools already do it. It would also be a new agent verb that changes
  hardware, which the closed list exists to prevent.
- **The pool placing agents on servers it does not acquire** (an SSH install onto a configured host
  someone else owns: host-agent §8, still not built). The data center's own tooling installs them.
- **GPM as a Kubernetes operator** (a controller running inside the cluster, with custom resources).
  GPM stays the pool; the cluster is reached as a provider over its API.
- **Active-active routers** (several routers sharing one queue). It would need a database server in
  place of SQLite. Section 7 says why, and what comes first.
- **Slurm as a provider** (the owner, 2026-12-11: "sounds like a competitor more then an
  integration"). Slurm schedules the same cards the pool would; a Slurm site gives the pool nodes
  as servers (section 2). Section 8 keeps the analysis for the record.
- **Training and batch jobs.** GPM serves inference; the scheduler keeps everything else.
- **Card-level metrics.** DCGM's and AMD's exporters publish them; GPM labels its own metrics so the
  two can be joined.

### 1. Two ways in, in this order: servers the data center gives, then schedulers asked

The owner's question — should GPM place its agents itself, ask the scheduler for capacity, or both —
is answered **both, the first before the second**:

1. **Static servers, agents put there by the data center** (sections 2–7). A server, or a fixed
   share of a cluster, is given to the pool for as long as the data center decides. The agent is
   installed by the data center's configuration management (or, on Kubernetes, as a DaemonSet on
   the nodes set aside, on the node's own network so each keeps its address), and the server is a
   `fixed-remote` host. This is what works today, made fit for hundreds of servers. Its cost: those
   cards are the pool's whether it is busy or not.
2. **The scheduler as a provider** (section 8). The pool asks Kubernetes for a pod when a lease needs workers, and gives it back when idle — exactly how it rents a cloud
   machine today, with the organisation's internal rate as the price, the dead-man timer kept, and
   the scheduler's own time limit as a second end. Its cost: start-up time on every acquisition,
   and the scheduler may take the capacity back.

A data center may use either alone, or both: a steady floor on given servers, scheduler capacity for
peaks, a cloud last.

### 2. Hundreds of servers: groups, labels, keys in a file, maintenance by label

**Proposed decision: host groups and labels.**
- A host may carry `labels` — a few `key: value` pairs in a plain character set (`rack: r12`,
  `team: vision`, `room: b2`) — reported in the host table, the console and stats.
- `host_groups:` writes many hosts once: the settings they share (kind, engine, transport shape,
  agent shape, models, residency, capacity profile, labels) and their members, each an `id`, an
  address and its own labels — listed in the file, or read from a file the data center's inventory
  system writes (`members_file`, owner-only like every file that names hosts). At load a group
  expands into ordinary host records, so routing, the supervisor and the agents see nothing new.
- **What the pool decides about a member stays in the pool's file**, by host id — out of service,
  a member's own workers or models — never in `members_file`, which the inventory system may rewrite
  at any time. A member that leaves `members_file` is a host removed, with the plan's usual checks
  (D99, D113).
- **Actions by label**: drain, out of service and return take a selector (`rack=r12`) as well as a
  host id — one configuration write, previewed by the plan, with the hosts it touches listed, and the
  count typed again above a few hosts. Stats and dashboards group by a label.
- **The pool still dials every agent**: the inventory says where they are. Agents announcing
  themselves to the pool is rejected — it would need a listener on the pool for every server, and
  reverses D40's rule.

**Proposed decision: agent keys in an owner-only file, read at each call.** Today each agent's key
is an environment variable named per host (`bearer_env`), read from the supervisor's environment —
so a key rotated with `gpm-agent init --rotate` reaches the pool only when the supervisor restarts.
Beside it, `auth.agent_keys_file` (owner-only, refused if others can read it, as the app and admin
key files are): one line per host id or group member and its key, read again when it changes, so a
rotated key is used at the next call with no restart. Each member keeps a key of its own; a key
shared by many agents is not offered (section 3 says why).

```yaml
auth:
  agent_keys_file: ~/.config/gpm/default.agent-keys   # "<host id> <key>" per line, owner-only

host_groups:
  - name: rack-r12
    kind: fixed-remote
    engine: auto
    labels: { room: b2, rack: r12 }
    # A proposed shape: each member's address fills in the transport's and the agent's addresses.
    transport: { type: tunnel, ssh_user: gpm, ssh_key: ~/.ssh/gpm_pool, remote_port: 11434 }
    agent: { remote_port: 8095 }                          # its key from agent_keys_file
    members_file: ~/.config/gpm/inventory/rack-r12.yaml   # [{id, address, labels}], from the inventory
```

**Proposed decision: vLLM split across cards on an owned server.** Ollama already runs one server
across every card when a model does not fit one (D191); vLLM splits a model only on a rented machine,
by profile (D114). A configured host's `models` entry may say `cards_per_copy` (1, 2, 4 or 8) — the
same bounded number the agent's existing `POST /engine` already carries. No new verb.

### 3. Agents and engines reached by certificate, without a tunnel each

**Proposed decision: an agent may accept a client certificate of the supervisor's instead of a key.**
Today the supervisor holds every agent's key in plain text, because it sends it on every call. With
hundreds of agents that is hundreds of secrets on the pool's machine; one key shared among them
instead would let any one compromised server — which sees the key on every call — drive all the
others. With a certificate:
- The data center's own CA (the one it already runs for its servers) issues each agent a server
  certificate naming the machine, which the pool already checks today (`verify`); and the supervisor
  one client certificate, under a name the operator chooses.
- The agent's settings name the CA file and the one name it accepts (`client_ca`,
  `accept_client`), written by its owner. The supervisor's private key never leaves the pool's
  machine; a compromised server sees only a public certificate, and can drive no other agent.
- **Rotation is the data center's**: certificates renewed on each machine by its tooling, read again
  by the agent when they change; the supervisor's renewed by the operator, with nothing to tell the
  agents while the name holds.
- The bearer key stays the default and stays valid beside it; every key role stays refused by name
  wherever it does not belong. A certificate for agents comes from a different CA than the one that
  signs workloads' certificates (D117), so neither can stand in for the other.

**Proposed decision: the agent's package fronts the engine with TLS.** On a network the pool does not
tunnel, the engine needs an authenticating TLS front, today the operator's to build. The router
that already runs from the agent's package in front of several engines (D96) or several cards (D190)
gains a TLS listener and forwards a closed list of inference paths to the engine on the machine's
loopback, as D190's Ollama mode forwards a closed list. It is a process of its own, as now; **the
agent itself stays off the request path**. With it, a data center needs no SSH forward per server.
- **The front and the agent answer to different identities**, because the router dials engines and
  the supervisor alone dials agents (host-agent §2): the front accepts **the router's** client
  certificate — which the router already presents to an `https` engine today (`transport.client_cert`)
  — or a key of its own for that engine (`bearer_env`, as an engine behind a proxy is reached today);
  the agent accepts **the supervisor's**. Each refuses the other's, by name. So the router never
  holds anything that opens an agent, and the supervisor nothing that reaches an engine through the
  front.

### 4. No internet: mirrors named by the machine's owner, in the agent's settings

**Proposed decision: the agent's sources live in its own settings file**, beside the
`hub_token_file` D307 put there for the same reason — an agent started with the machine is given only
`PATH`:
- `hub_endpoint`, `package_index` (an index or a directory of wheels), `releases_api`;
- `ca_file` — the internal CA its downloads trust, and `https_proxy` where the data center's way out
  is a proxy;
- each passed to what the agent starts that fetches — Ollama's pulls, pip — and to nothing else.

**Still the owner's word, never the pool's**: no verb carries a source, and the pool cannot point an
agent at another mirror. The environment variables keep working and win, as `HF_TOKEN` does over
`hub_token_file`. What is fetched is unchanged: digests checked, pins respected, nothing run from a
repository.

**Ollama's models without Ollama's registry**, two ways, the first working today:
1. **Placed on the disk** by the data center — a copy of an Ollama model store, filled once where
   there is internet and carried in. The agent finds the tags already there and pulls nothing; it
   never deletes a model it did not fetch (D289).
2. **From an internal registry by host name** — a build's tag names it (`registry.example/library/
   qwen3:8b`), which the agent's tag check already admits (a registry named with a port is refused
   today). Kept for after a live check: Ollama documents no such registry (Unverified).

**Asked at setup** (the owner, 2026-12-11: "internal mirrors - need during setup by admin if www is
blocked and what is the artifactory/pypi/repo"). The agent's setup, and the pool's, try the public
sources they need — the package index, the model hub, the engines' releases — and where they cannot
be reached, ask the administrator for the internal ones: the package index or Artifactory/Nexus
repository, the hub mirror, the releases mirror, the CA file and the proxy. What is given is checked
on the spot (each answers, the CA verifies it) and written into the agent's settings file — never
sent by the pool. A setup run with no terminal takes them as options and refuses, naming what it
could not reach, rather than install half.

**GPM's own files**: the wheels on each release, and the locked sets' wheels, go into the internal
index or a directory; `uv tool install gpm-agent --index-url …` installs from it.

### 5. Several teams: keys, shares, and chargeback at an internal rate

What exists is enough to separate teams: a workload per team (its key, lease, budget, latency
target), named app keys for counting apps on the shared workload, provisioning keys for a team's
programs, reserved workers for a team's share of owned servers. What is missing is the money.

**Proposed decision: an internal rate on owned capacity, used for accounting only.**
- A configured host, or a host group, may state `internal_rate: {per_card_hour: 2.10}` — the
  organisation's own price for one of its cards for an hour. Once partitions are read as cards
  (section 9), a slice is priced by its share of the card.
- **Who is charged**, worked out by the supervisor when it folds the request log each hour (D194),
  never on the request path:
  - a request is charged the time it held its worker, at the host's hourly rate (its cards times the
    rate) divided by its workers;
  - **reserved workers are charged to the workload that reserved them, used or not** — a reservation
    is a commitment; a shared request that uses one while it is idle (D199) is shown as borrowed and
    charged to no one, so no worker-second is charged twice;
  - **idle time is shown apart**, as the pool's, never spread silently; the operator decides who
    carries it.
- `GET /pool/stats` and the Dashboards gain internal cost by workload, app, model and label, and a
  monthly export (CSV) for the finance system.
- **It never gates a request.** The internal rate is not money the pool spends, so a lease's dollar
  cap is not charged by it, and nothing is refused for it. Hard limits on owned capacity stay what
  they are today: reserved workers, borrowing's share and the queue.

**Proposed decision: a provisioning grant may name the connections it draws on**, so a team's program
may create workloads on the data center's scheduler (section 8) but not on a cloud — beside the kinds
of machine, models, dollars and hours a grant already bounds.

**Priorities between teams stay as they are.** The queue is first come, first served, and a
request's priority never jumps it (D201); a reservation is how a team gets first call. Nothing in
flight is ever stopped for another team. A scheduler that preempts a team's pod or job (section 8)
is a lost host the pool already recovers from.

### 6. Data that must not leave the building

**Proposed decision: a model or a key may be confined to the operator's own machines, and a
request cannot lift it.**
- `confine: owned` on a catalog entry applies to every request for that model, whatever key sends
  it; on a named app key (D193), to every request that key sends on the shared workload; on a
  provisioning grant, to every workload it creates, whose plan may then name no source outside. (A
  workload the operator creates is already held by its plan.)
- The router removes every host that is not the operator's own when it chooses eligible hosts, as
  `X-GPM-Keep-On: owned` does (D201), so retries, failover, translation and substitutes pass the same
  check. **`keep_on: any` does not lift it**; nothing does but the operator changing the file.
- Refused when the file loads: a confined model that no host of the operator's own could serve —
  configured, or from a connection of the operator's own site (below); a hosted build of a confined
  model (it could never be used). A workload of a confined grant whose plan names a source outside
  is refused at creation.
- The request log keeps `confined` on each row, and the readback of a plan says it in words.

**Proposed decision: a host's site — `owned` or `outside` — instead of its kind; amends D201 and the
app contract's `owned`.** "Owned" today means `local` and `fixed-remote` (D201, app-contract.md).
Two things in a data center do not fit: a pod or job from the organisation's own scheduler
(section 8) is acquired like a rented machine but sits in the building; and a fixed server leased
in someone else's facility is "only as private as whoever runs it" (workloads.md §14.4). So every host has a site: by default `owned` for `local` and `fixed-remote`,
`outside` for rented and hosted; a provider connection may declare `site: owned` (only a plug-in
that says its machines can be on the operator's premises offers it — the scheduler providers of
section 8; a cloud provider never does); and the operator may mark a fixed host `outside`.
`keep_on: owned` and `confine: owned` both read the site; with no connection declared `owned` and no
fixed host marked `outside`, `owned` means exactly what it means today. This takes up D17 in its
smallest form — two levels, not a scale — and only where the data center needs it.

### 7. The pool itself: availability, scale, metrics, audit

**Scale: measure before changing anything.** The router has never been measured with hundreds of
hosts. A load harness against fake engines — the simulation's real router and supervisor, 500 hosts
of 8 workers — measures: the router's added latency at the 50th and 99th percentile across request
rates; how many request-log rows a second the database takes; the supervisor's pass time. It is a
measurement run on purpose, not a test that asserts a figure (the simulation asserts none). The
cost of hundreds of SSH forwards needs real `ssh`, so it is measured on the first data center, or
avoided with section 3's front. The figures go into the docs. What is built next for scale is chosen
from them, not guessed.

**Availability, as it is and what is added:**
- Today: if the supervisor dies, routing goes on (D14); if the router dies, the SDK waits and
  retries; rented machines end themselves on the dead-man timer. One supervisor at a time, held by
  a lock. Proposed with section 8: scheduler capacity ends on the same timer, or at its time limit.
- **Proposed: a documented standby, not a cluster.** The database stays on local disk; `gpm backup`
  writes a consistent copy with SQLite's online backup, on a schedule; a second machine holds the
  same configuration, keys and certificates, and starts from the latest copy when the first is
  lost — by the data center's own failover, or by hand. Apps ride through the gap on the SDK's
  retries; what the gap loses is the request log since the last copy, and in-flight requests.
- **Kept in sync as it happens** (the owner, 2026-12-11: "can we have master ship events to standby
  for keeping them in sync?" — yes). The primary ships every change to its database to the standby
  as it is written — SQLite's write-ahead log, frame by frame — over a connection the standby opens
  to the primary with a key of its own, so the standby is seconds behind rather than a schedule's
  interval. The standby applies them to its copy and serves nothing, and runs no supervisor, while
  the primary holds the pool's lock (fencing: two supervisors at once would rent twice). Promotion
  stays the data center's failover or the operator's command; the gap then loses in-flight requests
  and only the last seconds' changes. `gpm backup` stays, for copies kept outside the building.
  Whether GPM ships the log itself or an operator runs a tool such as Litestream is settled at its
  build stage, from stage 3's measured write rate.
- **Scale-out by partition works today**: several pools — per room, per team — each its own router
  and database, behind the data center's load balancer by path or name. It gives up sharing idle
  cards between them.
- **Active-active routers stay out of scope.** One queue across several routers needs a shared,
  transactional queue — a database server where SQLite is now — and every router would then wait on
  that server. It is an owner's decision if, and only if, the measurement shows one router cannot
  carry a data center's load.

**Proposed decision: a read-only key role, and metrics for the data center's monitoring.** A new
key role (`gpmo_…`, "observer"): it reads status, stats, the decision log and `/metrics`, and changes
nothing; refused by the router for any completion, by every agent, and for every write on the control
API, by name. `GET /metrics` on the control listener serves Prometheus' text format: hosts by state,
workers busy and idle, queue depth by model, requests by outcome, latency and time-in-queue
histograms, tokens, hosted and rented spend, internal cost — labelled by host, model, workload, app
and the host's labels, with a bounded number of label values. The router publishes its queue depth to
the database beside its per-host counters, off the request path, so the supervisor can serve it.
Never a prompt or a completion.

**Proposed decision: audit names the operator.** Admin keys gain names, as app keys did (D193); every
change through the control API and every configuration version records the name of the key that made
it; and those events are kept for `stats.keep_audit_days` (365 by default), apart from the 30-day
prune of the rest of the decision log (D195).

### 8. Kubernetes as a provider, and why not Slurm

> **The owner, 2026-12-11:** Slurm is not taken as a provider ("sounds like a competitor more then
> an integration"): it schedules the same cards GPM would. A Slurm site gives the pool nodes as
> servers (section 2) — a standing reservation the site installs the agent on. The Slurm column
> and its identity analysis below are kept for the record, and are not built.

A provider plug-in, as Vast's or RunPod's is: an HTTP client with typed errors and timeouts, built
and tested first against a fake of the scheduler's API. Its credential is held by the supervisor
alone and never placed on what it acquires — though on Slurm, what it acquires can act as the same
identity without it (below).

| Provider operation | Kubernetes (the API server) | Slurm (`slurmrestd`) |
|---|---|---|
| Credential | A service account token, its role bound to one namespace: create, read, list and delete pods and secrets there, nothing cluster-wide | A JSON Web Token for the pool's own Slurm user. `slurmrestd` speaks plain HTTP only, so it is reached through the site's TLS proxy, or over a UNIX socket on the pool's machine — never plain HTTP across a network. The jobs run as that user, so whatever runs on their nodes is that user to Slurm (below) |
| Offers | Classes the operator declares per connection — a node selector, the card resource and count, a priority class, an optional Kueue queue, an internal rate per card-hour — each listed as an on-demand offer at that rate. Whether one fits is learned by asking: a pod still pending after `rented.teardown.max_starting_minutes` is deleted (D54) | Classes the operator declares — partition, account, QOS, cards (`gres`), the rate. A job pending past the same limit is cancelled |
| `create` | A pod, never a Deployment (the pool is its controller), labelled with the pool's label; `activeDeadlineSeconds` the lease's hours left; image by digest from the internal registry; the team's Kueue queue label where the class names one | A job named `gpm/<pool>/<host>` with a time limit of the lease's hours left, and an environment the plug-in writes out in full — never the pool's own, which holds the token |
| `destroy`, verified | Delete the pod; list again | Cancel the job; list again |
| `status` | Pending → scheduling; running; preempted or evicted → stopped by the provider; ended → gone | Pending → scheduling; running; preempted → stopped by the provider; timeout, cancelled, failed → gone |
| `connection` | The pod's address — the pool must run where it can reach pod addresses (inside the cluster, or on a routed network) | The node's name, reached by SSH as a rented machine is, where `pam_slurm_adopt` admits the job's user |
| The agent | Carried in the image (a two-line addition to an engine image, built into the internal registry); its key and certificate, made by the pool for that pod alone, in a Secret the pool creates beside it and deletes with it; the service account token never mounted (`automountServiceAccountToken: false`) | Copied over SSH as on a rented machine (D63, D72) |
| Dead-man timer | Kept (D19): the timer is the pod's main process and ends the pod by exiting (restart policy `Never`), with no credential. The pod's deadline ends it too, even if nothing on it runs | Kept: the timer is the job's script and ends the job by exiting, with no credential. The job's time limit ends it too, even if nothing on it runs |
| Charges | The rate × the time the pod has run — the rate is the operator's own, so the figure is final once the pod ends | The rate × the job's elapsed time, read back from Slurm's accounting where it answers |
| Interruptible | Where the class's priority class may be preempted | Where the class's partition or QOS preempts |

A Secret is kept by the cluster, so the cluster's administrators can read that pod's agent key — as
they can read the node itself; it opens that one pod's agent and nothing else, and goes with the pod.

**Not taken (the owner, 2026-12-11), kept for the record — it would bend a principle: on Slurm, the pool's
identity is on every node its jobs run on.** A job runs as the pool's Slurm user, and whatever runs
as that user on a node *is* that user to Slurm: it can submit and cancel that user's jobs through
MUNGE, and mint a token unless the site turns that off (research, above). An engine, or a model's
code, that escaped into that user could spend the pool's allocation — what "the provider account
credential never goes on a rented host" prevents on a cloud, and a job is a rented host in all but
the bill. And since every job of the pool's runs as the same user, usually with the same home
directory, it could reach the pool's other jobs too. What bounds it:
- **a Slurm user and account that are the pool's alone**, whose limits (cards, jobs, wall time) are
  the most the pool may ever hold: Slurm refuses past them, whoever asks;
- **every job of that user whose ID the pool did not record when it submitted it is cancelled on
  the supervisor's next pass, with no grace period, and reported** — known by the ID, not the
  name, which any job may take. The orphan sweep gives a stray machine a grace period (supervisor
  §4); here none, so the user is the pool's alone in practice too. A job the pool submitted but
  whose ID a crash lost is cancelled the same way;
- **the token never in a job's environment, or on a node**; and the site asked to set
  `disable_token_creation`, since a token outlives the job and works from anywhere `slurmrestd`
  can be reached.

The worst case is then bounded by the pool's own Slurm share — a job the pool did not make lives
one pass at most — and touches nothing of any other team's. But it reaches every Slurm host of the
pool's at once, where on a cloud one host's compromise stays on that host. Kubernetes has no such
gap: a pod holds only what the pool puts in it, and the pool puts no
credential there. If the owner would rather keep the principle whole, Slurm stays out as a provider,
and a Slurm site gives nodes as servers (section 2) — a standing reservation of nodes, the agent
installed by the site.

**Proposed decision: a scheduler's capacity is spent only under a lease, priced at its internal rate,
and a scheduler connection must state a rate above zero.** "Nothing rents without a lease; a lease
that can rent has a dollar cap" holds unchanged, in internal dollars. A rate of zero is refused
when the file loads: the cap would then bound nothing, leaving only the lease's workers and hours.
The team's quota in the scheduler — a namespace quota, a Kueue ClusterQueue, a Slurm account or
QOS — bounds it a second time, on the scheduler's side.

**Proposed decision: on a scheduler, the dead-man timer ends its machine by exiting; amends D19's
credential, D71's call and the `self_terminate` capability.** The timer keeps D19's purpose and
condition — armed first, no heartbeat and no request for `deadman_minutes`, independent of
anything off the machine. What changes is how it ends the machine. Today it makes an HTTP call
with an instance-scoped credential (D71), which a provider declares as `self_terminate`. A new
capability, `ends_on_exit`, says a provider's instance ends when its main process does. There:
- **the timer is that main process** — the pod's first process, the job's script — running in the
  foreground; when it fires it exits, and the scheduler ends everything else in the pod or the job,
  the agent and the engine with it;
- no request is returned, no credential placed, no HTTP client chosen when it is armed, and
  `deadman_action: stop` does not apply (an exited pod or job holds nothing to restart);
- the short-lease rule accepts `ends_on_exit` in place of `self_terminate` (plugin-interfaces.md).

The scheduler's own limit is a second end, which holds even if nothing on the machine runs at all.
The pool cannot raise it once set (research, above), so a lease extended past a pod's or a job's
limit gets the host replaced when its limit comes.

**Where scheduler capacity sits in routing**: in the rented tier, after the given servers, and chosen
among clouds by expected cost per worker-hour (D131) — so it goes first wherever its rate is lower.
With `site: owned`, `keep_on: owned` and `confine: owned` admit it.

**Which first** (the owner, 2026-12-11: Kubernetes; Slurm not as a provider): Kubernetes is where inference serving usually runs and where both card makers ship
operators; Slurm maps most directly onto what the pool already does (SSH, the agent copied over,
a time limit), but puts the pool's identity on its nodes (above). The owner's choice, below.

### 9. Partitioned cards, several engines, power

**Proposed decision: the agent reads a partition as a card**: each MIG instance and each AMD compute
partition is listed in the facts as a card of its own, with its own memory, the card it belongs to,
and its share. Everything that works per card then works per partition — an Ollama server per card
(S17), a vLLM copy per card (D107), the `pytorch` engine's one card (D295) — pinned by the partition's
identifier. The layout is the data center's; the pool reads it and never changes it. Today the
agent's facts list whole NVIDIA cards (`nvidia-smi --query-gpu`); a MIG instance is used only where
the machine's owner names it in the agent's `CUDA_VISIBLE_DEVICES`, and the `pytorch` engine then
runs where CUDA puts it, unpinned by the agent (host-agent §2.1); the rented search refuses a card's
slice for that engine; and D302's facts for an AMD partition are unverified.

**Several engines on a server**: an agent per engine works today; one agent for several is S20's
stage 4, unchanged by this story.

**Power and idle: out of this story's build.** What helps a data center today: a host out of service
gives its cards' memory back (D306), so the data center's other work can use them. Powering idle
servers down would be a separate plug-in over Redfish — an HTTP API, unlike IPMI, which would mean
wrapping a command-line tool — with the management controllers' credentials in the supervisor's
credential store, never on a host, and only for servers the operator lists. A scheduler's own power
saving already covers the nodes it manages. Proposed for later, at the owner's word.

### 10. Bursting to clouds: what exists, and what changes

Unchanged: rented machines under leases with caps, hosted APIs within budgets, tiers in a fixed
order, a workload's plan with `steady: fixed` and `when_full` sources, dynamic allocation on queue
pressure (D66), a model only rented machines serve rented when asked for (D315). What changes is
only what section 6 adds: a confined model or key never reaches them, whatever the plan or the
request says.

## What it gives up

- **Given servers are the pool's whether busy or not**; only scheduler capacity is given back when
  idle, at the cost of minutes to start, and the scheduler may take it back.
- **One router and one SQLite database** remain the pool's shape. Availability is a standby the data
  center fails over to, not two routers serving at once, kept seconds behind; the gap loses in-flight requests and the
  request log since the last copy.
- **The internal rate is accounting, not enforcement**: a team can use more of the shared owned
  capacity than its budget, until the operator reserves workers or gives the team a pool of its
  own. Only scheduler capacity is capped, through its lease.
- **The pool must be able to reach every server, and every pod**: a data center whose network lets
  servers reach the pool but not the reverse cannot use GPM without a route, because the pool dials.
- **More to operate**: an internal CA's certificates on every agent, a members file from the
  inventory, mirrors for the hub, packages and Ollama's models.
- **Ollama's models carried in by hand** until a registry is checked.
- **No Slurm provider**: a Slurm site's nodes are the pool's as given servers, busy or not; Slurm
  cannot lend them for peaks.
- **No card partitioning by the pool**: a team wanting different MIG layouts asks the data center.
- **A new key role** (observer) and a certificate identity beside the agent key — more for an
  operator to understand, each refused by name everywhere it does not belong.

## Unverified

- **The router's capacity** — requests per second, added latency — and the supervisor's pass time
  with hundreds of hosts; the request log's write rate in SQLite; the cost of hundreds of `ssh`
  forwards. Never measured beyond a handful of hosts.
- **Ollama pulling from a self-hosted registry** by host name, and the format it expects (community
  reports only).
- Whether Ollama honours a proxy and a CA given in its environment (`HTTPS_PROXY`, `SSL_CERT_FILE`),
  which stage 1 gives the Ollama server the agent runs — on macOS, Go may use the system's trust
  store instead. (The agent's downloads and pip trusting an internal CA file, and going through a
  proxy, were checked against fakes on loopback, stage 1.)
- A repository manager's proxy of the hub (Nexus, Artifactory) answering the agent's listing
  (`/api/models/<repo>/tree/<revision>?recursive=true`) with sizes and digests as the hub does; a
  mirror of GitHub's API answering every path the installer asks, each asset with its `digest`.
- Stage 1's live check: an agent fetching a build from a local hub mirror and installing a locked
  set from a directory of wheels, on a real machine.
- A proxy that needs a password: refused by stage 1 (it would sit in the settings, the environment
  and pip's logged command); whether data centers need one is unknown.
- **MIG**: how `nvidia-smi` lists instances and their memory to the agent; vLLM and Ollama each
  pinned to one instance by its identifier (D295 already lists the memory read on a MIG card as
  unverified). **AMD partitions**: a CPX partition as its own render node and card (D302's list).
- **Kubernetes**: that a pod whose main process ends, with restart policy `Never`, gives its cards
  back at once; how a preemption shows in a pod's status and conditions; a pod's address being
  reachable from where the pool runs.
- **Slurm** (kept for the record; not built): a service user's token lifetime and who renews it; whether sites will give the pool a
  user and account of its own and set `disable_token_creation`; that a job whose script ends gives
  its cards back at once; how a preempted job shows through `slurmrestd`; `pam_slurm_adopt` at a
  given site; the container runtime a site offers for the engine's image (Apptainer, Enroot, or
  none).
- Whether uvicorn, which serves the agent, can take a renewed certificate without a restart.
- vLLM's AMD wheels as a locked set the agent could install, as it installs NVIDIA's from PyPI
  (D158).

## The owner's answers (2026-12-11)

1. **Which scheduler first:** neither in the first cut (stages 1–8), then Kubernetes. As recommended.
2. **The internal rate:** accounting only; enforced only on scheduler capacity, through leases. As
   recommended.
3. **Sites:** yes, two — `owned` and `outside` — and **a host's site is the operator's call**: "even
   local should be consider part of data center if the owner decided it is". Local and fixed hosts
   are `owned` unless the operator marks one `outside`; a scheduler connection may be marked `owned`.
4. **A confinement no request can lift**, per model and per key: yes (section 6).
5. **Availability:** a standby, measured first, **kept in sync as changes happen** — the primary
   ships its changes to the standby (section 7), not a copy on a schedule.
6. **Agents' keys in a file, and certificates beside the key:** yes. As recommended.
7. **A read-only key role for monitoring:** yes. As recommended.
8. **Slurm as a provider:** no — "sounds like a competitor more then an integration". A Slurm site
   gives nodes as servers.
9. **Power over Redfish:** later.
10. **No internet:** the internal mirrors, **asked of the administrator at setup** where the public
    sources cannot be reached — which package index or Artifactory/PyPI repository, which hub mirror
    (section 4). The offline bundle is not built.
11. **Checking it live without a data center:** as proposed — the project's own machine for stages
    1–6 (a second, throwaway pool for groups and the 500-host measurement; the running pool for
    confinement, the rate and the observer key, a hosted request costing under a cent); one rented
    Linux machine with two NVIDIA cards, and one with two AMD cards, about an hour each under a cap
    the owner sets, for certificates (stage 7) and several cards (stage 8); a local Kubernetes with no
    GPU, running the fake engine, for stage 9. Not coverable without access: NVIDIA's card slices
    (MIG), which rented containers cannot set, and Kubernetes with real GPUs, which needs a machine
    the pool's operator fully controls.

## Build stages

Each stage is tested against fakes — the fake engine, the fake provider, a fake scheduler API — with
no GPU and no cloud account, and no test spends money; each says the live check that proves it, and
any live check that rents waits for the owner's word and cap. The first stage is the smallest useful
cut: it lets a data center without internet run the agents it can already run.

1. **A guide, and the agent's sources in its settings** (section 4), **asked at setup where the
   public sources cannot be reached** — *built 2026-12-11 (D333); the live check not yet
   run*: `docs/on-prem.md` — what works
   today, an example script writing `hosts:` from an inventory, the supervisor's lookups turned
   off; then `hub_endpoint`, `package_index`, `releases_api`, `ca_file` and `https_proxy` in the
   agent's settings, passed to the engines' own fetches. *Tests*: the agent against a fake hub,
   index and releases API on loopback, served under a test CA; the settings read by an agent given
   only `PATH`. *Live*: on any machine, the agent fetching a build from a local hub mirror and
   installing a locked set from a directory of wheels.
2. **Host groups, labels and the agent keys file** (section 2): groups, `members_file`, labels in
   the host table, the console and stats; drain, out of service and return by selector;
   `auth.agent_keys_file`; `cards_per_copy` on a configured host. *Tests*: configuration expansion
   and plan; the control API and console against fake engines; a rotated key used at the next call
   with no restart; a keys file or a members file others can read refused; `cards_per_copy`
   carried to the agent's `POST /engine` and refused for an engine that cannot split.
   *Live*: none needed for groups; `cards_per_copy` with stage 8's rented machine.
3. **The measurement** (section 7): the load harness on the simulation's real router and supervisor,
   500 fake hosts; figures published in the docs. *Live*: none — fakes are the point.
4. **Confinement and sites** (section 6). *Tests*: routing, failover, translation and substitutes held
   to the rule; the load-time refusals; `keep_on: any` not lifting it; `site: owned` refused on a
   plug-in that does not offer it, and a fixed host marked `outside` left out; a confined grant's
   workload refused at creation when its plan names a source outside. *Live*: on a running pool
   whose own machine is busy, a request from a named app key confined to owned machines, sent with
   `X-GPM-Keep-On: any`, waiting for that machine — while the same request from another key goes to
   a hosted API that serves the model and has budget to spare.
5. **The internal rate and chargeback** (section 5): the rate, the hourly fold, stats, dashboards,
   the export; a grant's connections. *Tests*: the fold against synthetic request logs, reservations
   and idle time. *Live*: a running pool with a rate on one of its own machines.
6. **Observer key, metrics, audit** (section 7). *Tests*: the role refused everywhere it does not
   belong; the metrics read back by a parser of the text format; named admin keys in events; the
   audit retention. *Live*: a scrape of a running pool.
7. **Certificates and the TLS front** (section 3). *Tests*: real TLS with a test CA, as the workload
   certificates' tests do; a certificate renewed while the agent runs; the front's closed list of
   paths. *Live*: an agent reached over a local network by certificate, with no tunnel.
8. **Partitions as cards** (section 9). *Tests*: made-up `nvidia-smi` and AMD outputs for MIG and CPX.
   *Live*: a Linux machine with several cards, rented for an hour under a cap the owner sets and
   added to the pool as a fixed host: its agent's facts read, a model split across two of its cards
   (stage 2's `cards_per_copy`); MIG where a provider offers a partitioned card.
9. **Kubernetes as a provider** (section 8). *Tests*: the plug-in against a
   fake of the scheduler's API — pending, preempted, deadline reached, deleted behind the pool's back —
   and the supervisor's suite with it; the dead-man timer ending the pod or job by exiting, and the
   limit ending it when nothing runs; a rate of zero refused at load; *Live*: a
   local cluster with no GPU running the fake engine; then a cluster with cards, with access the
   owner arranges.
10. **The standby, kept in sync** (section 7), after stage 3's figures: the primary's changes shipped
    as they are written, the standby fenced while the primary holds the lock, promotion by command.
    *Tests*: a standby fed by a primary under load, its copy compared row for row; a standby that
    refuses to start its supervisor while the primary holds the lock; promotion after the primary is
    killed. *Live*: two pools on one machine, the primary killed mid-load, the standby promoted, an
    app riding through on the SDK's retries.
11. **Later, at the owner's word**: power over Redfish (the owner, 2026-12-11: "later"). The offline
    bundle is not planned: the administrator names the internal mirrors at setup (stage 1).
