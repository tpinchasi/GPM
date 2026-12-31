# Several engines in one pool

One pool can rent machines that run different engines side by side: a chat model on Ollama, a
text-to-image model in a container, a speech model on vLLM. Applications still know one URL and one
key. They name a model, and the pool sends the request to a machine that runs it.

This guide is for the pool's operator (sections 1–4) and for an application's developer (section
5). It assumes a pool that already rents ([quickstart-renting.md](quickstart-renting.md)) and, for
a container build, containers turned on ([trained-models.md](trained-models.md)).

The files used throughout:
- [examples/pool-two-engines.yaml](../examples/pool-two-engines.yaml): the operator's side;
- [examples/chat_and_picture.py](../examples/chat_and_picture.py): the application's side.

## How it works, in one rule

**A rented machine runs its profile's engine.** A *model profile* names what one machine holds.
Its engine is the engine its builds name:

| Profile | Its builds | The machine runs |
|---|---|---|
| `chat: [gemma4:31b]` | `gemma4:31b`, an Ollama build | Ollama |
| `images: [flux-schnell]` | an image by digest, a container build | that image |
| `speech: {whisper: openai/whisper-large-v3-turbo}` | a vLLM build | vLLM |

- **One machine runs one engine.** A profile whose builds name two engines is refused when the
  file loads; split it into two profiles.
- **A build that names no engine** goes with the profile's other builds, if their engine can
  fetch it as written.
- **A profile none of whose builds names an engine** runs `rented.engine`. That setting is also
  the engine of a workload that names no profile.
- **Every build in a profile must be one its engine can fetch**: an `owner/name` repository for
  vLLM; anything for Ollama. A vLLM profile holding an Ollama tag such as `gemma4:31b` is refused
  when the file loads, rather than renting machines that never become ready.
- **A model listed alone** (`chat: [gemma4:31b]`) uses the one build of it a rented machine can
  run. A model with several such builds needs the build named: `chat: {gemma4:31b: gemma4:31b}`.

Each rented host's record keeps the engine it runs, so the router, the console and a restarted
supervisor follow the machine, not what the pool would buy now.

## 1. The pool's file

The parts that matter, from [examples/pool-two-engines.yaml](../examples/pool-two-engines.yaml):

```yaml
catalog:
  gemma4:31b:
    variants:
      - { tag: "gemma4:31b", engine: ollama }
  flux-schnell:
    variants:
      - tag: "registry.example/you/text-to-image@sha256:…"   # your image, by digest
        engine: container
        port: 8080
        needs: { card: true }
        start: ["python", "/app/server.py", "--port", "8080"]
        weights: { hub: black-forest-labs/FLUX.1-schnell, include: [...] }
        size_gb: 33.7

rented:
  model_profiles:
    chat: [gemma4:31b]
    images: [flux-schnell]
  rent_profiles: [chat, images]     # what the pool may rent machines as
  engine: ollama
  offer_policy: { min_gpu_memory_gb: 24, min_disk_gb: 100, max_all_in_hourly: 0.80 }
```

**The image.** The example's image is built from
[examples/live-checks/text-to-image-server](../examples/live-checks/text-to-image-server). It
carries the server, not the weights, so it is small and may be public. Push it to a registry whose
download links outlive a large layer, such as Docker Hub; a rented machine pulls each layer in one
request, and GitHub's registry's short-lived links cut large layers off
([live check 12](../examples/live-checks/12-text-to-image-rented/README.md)). A private image needs
a pull-only login: *Models → Add a trained model → Private registries* on the console.

**How each engine's machines start.** `rented.engine`'s machines start as the top-level settings
say: `image`, `engine_start`, `engine_options`, `engine_port`. Another engine's start as
`rented.engine_setup.<engine>` says, with the same fields, or with that engine's defaults where it
has no entry. A container profile needs no entry: its build carries its image, start and port.

**One search, sized per profile.** `offer_policy` applies to every profile. The least card memory
and disk are raised for each profile to what its builds need, never lowered. A card must hold a
build's weights plus a tenth, plus about 3 GB of working memory, within 90% of the card. So
`flux-schnell`'s `size_gb: 33.7` makes its machines search for a card of at least **45 GB**:
48 GB cards qualify, 40 GB ones do not. `chat` machines search from 24 GB, or from what
`gemma4:31b`'s measured size needs.

**A price per profile.** `max_all_in_hourly` holds for every profile unless one says otherwise. Give
the dearer profile its own, so the cheaper one's machines cannot cost as much; any other field of
`offer_policy` but `accelerators` may be stated the same way, and what is not named is inherited:

```yaml
rented:
  offer_policy:
    max_all_in_hourly: 0.40    # beside its other fields, as above
  profile_offer_policy:
    images: { max_all_in_hourly: 0.80 }
```

Raising one is confirmed as raising the shared one is, and `limits` still bound every machine. It
holds for machines bought as that profile alone: a workload for the same model naming another
profile, or none, is held to `offer_policy`, so a limit that must always hold belongs there. The
countries machines may be in are the one field a profile cannot replace, only narrow: those in
`offer_policy` hold for every machine, its other limits for every machine but those of a profile given
its own.

**Check it before it takes effect.** This spends nothing:

```sh
gpm config plan -f pool.yaml      # what changes, and anything refused
gpm config apply -f pool.yaml     # --yes where it loosens a limit or turns containers on
```

A pool that is not set up to rent reads the file as before: profiles are only checked against
their engines once renting is set up.

## 2. From the console

The console is at the control address, `/ui` (`http://127.0.0.1:8081/ui` by default), with the
admin key. These steps build the same pool as section 1's file, from a pool that does not yet
have it: a profile already written there (`images`) is refused as a name in use. Every step below has a screen. **Configuration** is the console's file editor: its
*Validate*, *Plan* and *Apply* do what `gpm config validate|plan|apply` do, for anything the
screens do not cover.

1. **Turn containers on** (for the container build). *Models → Add a trained model*, set *Comes
   as* to `container`, then *Turn on…*. It asks for the pool's name to be typed again. Read
   [trained-models.md §4](trained-models.md#4-containers) first: with containers on, the admin key
   can make machines run an image of its choosing.
2. **Provider accounts.** *Providers → Add provider*: pick the provider, name it, give its
   credential, *Test it*, then *Add provider*. A connection already there is turned on from its
   card (*Turn on*).
   - **RunPod needs the pool's SSH key** (`rented.ssh_key`): RunPod puts no account key on a
     machine. Below the provider cards, **The pool's SSH key** shows the path the pool has (*now*),
     whether it can be used (*usable*: the private key and the `.pub` beside it are there on the
     pool's machine, or which is missing) and which accounts need it (*needed by*; one turned
     off is marked *(off)*). Type the path into *Private key on the pool's machine*
     (`~/.ssh/id_ed25519`), then *Save key path*: it shows what the change does ("Saving it
     will:") and writes it once you confirm. Only the path is sent; the key never leaves the
     pool's machine. Without a usable key, turning RunPod on is
     refused, saying so, and so is *Remove* while RunPod is on.
3. **The hub's read-only token**, for weights in a private repository of yours, and for a gated model such as
   FLUX.1-schnell after accepting its terms on the hub. *Models → Model hub tokens*: *Read-only
   token → Type in*, paste it, *Test and save*. The pool asks the hub who the token is; one that can
   write is refused. The panel then says *saved* and when — never the token. It is offered only
   over HTTPS or on the pool's own machine.
4. **The profiles.** *Rented capacity → Profiles*:
   - *+ New profile*, name it (`chat`), tick *rent*, then *+ Add a model…*: the finder searches
     the pool's models, Ollama's library and the hub, and one click adds the model with its
     variant; a model new to the pool is added to it in the same save. The finder's **Engine**
     column says which engine each variant runs; *any* is a build that names none.
   - Each card says the engine its machines run (*runs ollama*). Adding another engine's variant
     to it is refused: *a machine runs one engine — split it into two profiles*.
   - *Builds that name no engine, and workloads without a profile, run on* sets `rented.engine`.
   - *Machine setup* has a tab per engine a ticked profile runs, `rented.engine` first: each
     engine's image, options and start. A container profile has none: it starts from its own image.
   - *Save to configuration* shows the plan first — "Saving it will:" and each change, or why it is
     refused, with nothing written — and writes it as one change, comments kept, once you confirm.
     If the file changed after the plan was shown, nothing is written and it says so: look again.
     A change that loosens a limit is confirmed in the same dialog by typing its new value.
     Machines already rented keep what they were bought with.
5. **The container build, when only rented machines will run it.** *Models → Add a trained
   model*, *Comes as* `container`: the image by digest, its port, *Start on a rented machine*, its
   *Weights from the hub*, then **Test**: it checks the image is named by digest, asks the image's
   registry that it is there, that the pool's login for it may pull it, that it offers
   `linux/amd64` and what it downloads, and lists the hub files, and their size, that your weights
   patterns fetch. An image the registry refuses is refused at **Add**; a registry the pool cannot
   reach is said, and does not stop it. Name the model (*Apps ask for it as*: `flux-schnell`), leave *Held by* empty, and tick
   **Rented machines: as profile** with its name (it starts as the model's; type `images` to
   match section 1). **Add** shows what the change does and, confirmed, writes in one change the
   model's catalog entry, its name in `pool.model_set`, `rented.model_profiles.images:
   [flux-schnell]` and `images` at the end of `rent_profiles`. The option is offered where renting
   is set up and the pool already rents by profiles (a pool renting without them would have its
   rented machines hold this model alone: set its profiles up first, step 4); a name already a
   profile is refused.
6. **What to rent.** *Rented capacity → Finding machines*: `min_gpu_memory_gb`, `min_disk_gb`,
   `max_all_in_hourly` and the other filters, *Try these* to see the market (spends nothing), then
   *Save to configuration*. Under it the console says what the next machine is bought as and the
   card and disk it needs.
7. **Let it rent.** *Leases → Open a lease*: workers, hours, *Max spend*, tick *May rent*, then
   *Open lease*. It shows the worst case and asks to confirm. Read section 3 first: the workers
   and hours decide whether anything is rented at all.
8. **Watch it.** *Rented capacity → Hosts*: each rented machine's *Serving* cell shows what it was
   bought for and, under it, its engine and profile (`container · profile images`).
9. **A workload on one profile.** *Workloads → New workload*: pick the model, and *Profile*
   lists the profiles that hold every model picked, each with its engine, and *None:
   `rented.engine`'s builds*. Where `rented.engine` cannot run a model picked (`flux-schnell`
   here), the profile that holds it is picked for you. *Plan*, then *Create* (section 3).

## 3. Making it rent

Nothing rents without a lease. A lease or workload rents its first machines when it starts,
whether or not requests come. There are two ways, and they rent differently.

**A workload rents for the models it names.** It has machines of its own, its own key (`gpmw_…`),
and a budget it cannot pass. Only requests made with that key reach its machines; the pool's app
keys do not. So it suits one program and one model. A workload for a model `rented.engine` cannot
run names the profile that holds it:

```sh
gpm workload create pictures --model flux-schnell --latency 60 --parallel 1 \
    --profile images --hours 2 --max-spend 3
```

Without `--profile`, a workload is given `rented.engine`'s builds; for `flux-schnell` in this
pool that is refused with "has no build rented hosts can serve (…); name a profile that holds it:
images". A workload names one profile, and a profile runs one engine, so one workload cannot hold
both `gemma4:31b` and `flux-schnell`.

The console's *New workload* form names the profile the same way (section 2, step 9), and so can
a program with a provisioning key (section 5): `profile="images"`.

**A shared lease is what serves an application's app key** — section 5's program, one key for both
models.

It rents up to a number of workers. Its `workers` is how many workers the pool
should have ready in all. While it is open and may rent, the supervisor rents machines until the
workers of every host the pool has — ready, or a rented machine still coming up — reach that
number. That includes your own machines and hosted APIs, as well as the rented machines. Machines
of different profiles are rented together, in the same pass; a second machine of a profile waits
until the first one is ready (D213, with `rented.scale.one_at_a_time` on, the default). Each
machine it rents is bought as a profile, chosen in this order:

1. a profile holding a model no host serves (the first such model, in the order profiles are
   listed);
2. the profile of a machine this lease lost to an eviction, held for its replacement;
3. the profile whose models' requests are waiting most;
4. the one with the fewest hosts.

So:
- **Count the workers you already have.** A rented machine adds `rented.workers` per card (1 by
  default), unless a capacity profile matching its card says otherwise. With no other hosts and
  one-card machines, one machine of each of two profiles needs `--workers 2`; add the workers your
  own ready hosts already give (the console's *Hosts* screen lists them). A lease whose workers
  your own machines already supply rents nothing. A machine with two cards gives two workers and
  may meet the count alone: check what the first machine runs (*Rented capacity → Hosts*) and
  raise the lease's workers if the second profile was not rented.
- **Give it more than an hour.** A lease with less time left than `rented.scale.min_useful_hours`
  (1 by default) rents nothing; the console's *Open a lease* starts at 1 hour.
- **It costs from the start.** Machines are rented as soon as the lease opens. One left idle for
  `rented.teardown.idle_minutes` (2 by default) is paused: parked where the provider can park it,
  still running and paid for where it cannot. It is destroyed after `destroy_idle_minutes` (5 by
  default), or when the lease ends. After an idle pause, waiting requests bring a machine back.

```sh
gpm lease open --allow-rent --workers 2 --max-hours 3 --max-spend 5
```

## 4. What it does not do

- **Two engines on one machine.** A machine runs one engine. Two models on different engines
  are two profiles, so two machines.
- **A price ceiling per profile.** The offer policy is the pool's; only card memory and disk are
  raised per profile.
- **A shared lease aimed at one model.** It rents to a worker count; which profile each machine is
  follows the order above. A workload rents for a particular model, but only its own key reaches it.
- **One workload over two engines.** A workload names at most one profile, and a profile runs one
  engine.

## 5. From an application

Nothing changes for an application. It has one URL and one key. It names a model, and does not
know which engine runs it or where:

```python
import base64
from gpm_client import PoolClient, RetryPolicy

with PoolClient(retry_policy=RetryPolicy(max_wait_s=1800)) as pool:   # GPM_URL, GPM_API_KEY
    reply = pool.chat("gemma4:31b", [{"role": "user", "content": "Describe a lighthouse at dusk in one sentence."}])
    made = pool.predict("flux-schnell", {"prompt": reply.content, "steps": 4})

open("picture.png", "wb").write(base64.b64decode(made.outputs["image"]))
print(reply.host, made.host)        # which machine answered each
```

- **The chat model** is called as any chat model: `chat()`, OpenAI's chat API, through the pool.
- **The picture model** is a container build, called with `predict()`. Its inputs and outputs are
  the ones its image takes: here `prompt` and `steps` in, a base64 PNG and its `seed` out.
- **A request for a model no machine holds yet waits — while one is coming.** The pool answers
  "not now", and the SDK retries until a machine is ready or `max_wait_s` has passed, then raises
  `PoolUnavailable`. A machine being rented takes minutes: the search, its start, and the
  download. Whether one is rented at all is the operator's lease (section 3): with an app key and
  no lease open that may rent, the pool answers `no_lease` and the SDK raises `PoolUnavailable` at
  once rather than wait for a machine nothing will rent (`RetryPolicy(wait_without_lease=True)`
  waits anyway). With an app key, a workload's machines are not yours to use. `on_wait` lets
  your program say it is waiting rather than sit silent.
- **What answered**: `reply.served_model`, `reply.host`, `reply.wait_s`, and the same on what
  `predict()` returns.

The whole program, with waiting made visible and errors handled:
[examples/chat_and_picture.py](../examples/chat_and_picture.py).

```sh
export GPM_URL=http://127.0.0.1:8080      # the pool's router
export GPM_API_KEY=gpma_your_app_key      # an app key from the operator, never an admin key
python examples/chat_and_picture.py "a lighthouse on a cliff at dusk, oil painting"
```

**A program's own workload on another engine.** A program given a provisioning key (the client
README, section 3) names the profile when it creates a workload, as the operator does:

```python
from gpm_client import WorkloadProvisioner

with WorkloadProvisioner() as provisioner:            # GPM_URL, GPM_PROVISIONING_KEY
    with provisioner.workload("flux-schnell", latency_s=60, parallel=1, hours=2, max_spend=3,
                              profile="images") as w:
        made = w.client.predict("flux-schnell", {"prompt": "a lighthouse at dusk", "steps": 4})
```

The key's grant still decides the models and the money; the profile only picks which build its
machines fetch, and so their engine.

**The SDK cannot change the pool.** An app key, or a program's provisioning key, never reaches the
control API. Profiles, engines, providers and the shared leases are the operator's: the console,
`gpm` and the control API (sections 1–3). A provisioning key creates and ends only its own
workloads, within its grant.
