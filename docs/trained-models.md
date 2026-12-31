# Trained models

A pool can serve models you trained yourself that are not language or speech models: an image
classifier, an object detector, a forecaster, a model over a table of features. You say what the
model takes in and what it gives back. The pool does the rest: puts it on the machines that should
hold it, installs what runs it, starts it, checks it answers, routes requests to it, and waits
when every machine is busy. Apps still know one URL and one key.

This guide is for the pool's operator. What an app sends is under
[What an app sends](#what-an-app-sends) below, and in [client/README.md](../client/README.md).

## Two ways to bring a model

| | An ONNX file | A container image |
|---|---|---|
| For | A model your framework can export to ONNX — PyTorch (`torch.onnx.export`), TensorFlow and Keras (`tf2onnx`), scikit-learn (`skl2onnx`), XGBoost and LightGBM (`onnxmltools`) | A model that needs its own code: custom preparation, an operation ONNX lacks, another runtime |
| Runs on | The pool's own server, on ONNX Runtime: an NVIDIA card (CUDA), a Mac's GPU (CoreML), or the processor | Your image |
| What runs on the machine | Only ONNX Runtime's own operators. The file is a graph, not a program | **Your image's code** |
| Inputs and outputs | Prepared and read by the pool, as you declare them | Passed to your image as the app sent them |
| From | Uploaded on the console, or a file on the model hub | A container registry, by digest |

## 1. A host to run it

A trained model runs on a host whose engine is `onnx` or `container` — or `pytorch`, for a hub
model on a Mac's GPU (§6) — with an agent the pool reaches. One machine can carry both kinds of host beside its others, each with its own agent.

```yaml
hosts:
  - id: box-onnx
    kind: local
    engine: onnx
    transport: { type: http, base_url: "http://127.0.0.1:8190" }
    agent: { url: "http://127.0.0.1:8096", bearer_env: BOX_AGENT_KEY }
```

On the machine, the agent's own settings say how it runs the model:

- **ONNX:** `install_engines: true` lets the agent install ONNX Runtime from a locked set: Linux
  on x86_64 or aarch64 and Windows on x86_64, CUDA's set where an NVIDIA card's driver allows it
  (Windows: driver 580 or later), else the processor's; and Apple-silicon Macs. To use a Python of
  your own instead, set `engine_binary` to a Python with `onnxruntime`, `numpy` and `pillow`
  installed.
- **Containers:** Docker on the machine. The agent reaches it through Docker's own socket
  (`docker_socket` if it is not in the usual place) and pulls a private image with the machine's
  own Docker login. `run_containers: never` makes the machine refuse every container.

A host on these engines may hold no model yet: it waits for the first one you add.

## 2. Add the model from the console

*Models → Add a trained model*:

1. **Comes as:** `onnx` or `container`.
2. **ONNX:** choose the file, or name a hub file (`owner/repo/model.onnx`, or in a folder:
   `owner/repo/onnx/model.onnx`), then **Read the file**.
   The pool reads the file's inputs and outputs from the file itself, without running it.
3. **Say how each input arrives:**
   - `image`: the app sends a picture (base64). The pool decodes it, resizes it to the size you
     give, orders its channels (`rgb`, `bgr` or `gray`) and layout (`nchw` or `nhwc`), divides by
     the scale (usually 255), then subtracts the mean and divides by the std, per channel.
   - `features`: the app sends named values. The pool puts them in the order you list.
   - `tensor`: the app sends the numbers, one example, without the batch dimension.
4. **Say what each output means:**
   - `scores`: labels, one per score, in the model's order; softmax applied or not; the best *k*.
   - `vector`: a list of numbers, such as an embedding.
   - `value`: one number, such as a regression.
   - `tensor`: the numbers as computed.
5. **Name it** — what apps ask for — and choose the hosts that hold it (*Held by*), its memory,
   whether it needs a card, and how many requests may run together. For a build only rented
   machines will run, tick **Rented machines: as profile** (the profile's name starts as the
   model's; type another to change it): Add then also writes a model profile of this model alone
   and ticks it for the pool to rent, in the same change (section 5). It is offered where renting
   is set up, the pool rents by model profiles, and a rented machine can run the build's engine;
   in a pool that rents but cannot take it here, a line says why.
6. **Test**, then **Add**. Test holds what you declared to the file: input names, channels,
   picture size, feature count, label count. It spends nothing. Each machine also runs one
   made-up input through the model as it loads it, and serves it only once that has answered.
   With *Rented machines* ticked, Add first shows what the change will do ("Saving it will:"),
   and writes nothing until you confirm.

The same can be written in the pool's file:

```yaml
catalog:
  pets:
    variants:
      - tag: "upload/<sha256>"            # or owner/repo/model.onnx, owner/repo/onnx/model.onnx on the hub
        engine: onnx
        max_batch: 16
        needs: { card: true }             # optional: only machines with a card
        spec:
          inputs:
            image: { as: image, input: pixel_values, size: [224, 224], channels: rgb, layout: nchw,
                     scale: 255, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] }
          outputs:
            label: { as: scores, output: logits, softmax: true, top_k: 3, labels: [cat, dog, bird] }
```

## 3. Uploads

A file uploaded on the console is kept by the pool under its own sha256, in an owner-only
directory beside its database, up to `models.max_upload_mb` (2048 by default). It reaches the
machines in one of two ways, your choice per model:

- **Sent by the pool:** the pool sends the file to each machine that holds the model, through the
  machine's agent, which keeps it only if its bytes match its hash. Every copy leaves through the
  pool's own connection.
- **Relayed through the hub:** the pool commits the file to a private repository of yours on the
  model hub (`POST /pool/models/uploads/<sha256>/relay`), with a write token you give it once
  (*Models → Model hub tokens → Write token → Type in*, or `PUT /pool/models/hub-credential`).
  From then on the model is an ordinary hub file. Your own
  machines read it with their own `HF_TOKEN`. A rented machine is given the **read-only** token you
  save beside the write token (*Read-only token* on the same panel, or `read_token`; one that can
  write is refused): copied over the SSH
  connection the pool installs the agent on, into an owner-only file the agent reads as
  `HF_TOKEN` (with the hub it was checked against as `HF_ENDPOINT`), only on a machine that fetches
  from a private or gated repository — or one the pool could not ask the hub about — and gone with the machine. It is never in the provider's instance settings, a log or an
  event, but the owner of the rented machine could read it while it runs: make it a fine-grained
  token limited to your model repositories. A fine-grained token that may write is refused. The
  panel says whether each token is saved, and when — never the token — and is offered only over
  HTTPS or on the pool's own machine; **Remove** deletes the pool's copy.

## 4. Containers

Container builds run only while **containers are on** (`containers: {enabled: true}`). They are
off by default.

> **What turning them on gives up.** With containers on, anyone who holds the pool's admin key can
> add an image of their choosing, and it runs on every machine the pool manages whose owner has
> not set `run_containers: never`. With containers off, the admin key cannot make any machine run
> code.

Turning them on from the console or the control API asks for the pool's name to be typed again,
and is recorded as an event. Your image:

- is named by digest (`registry.example/me/model@sha256:…`); a tag alone is refused, since it can move;
- serves `POST /v1/predict`, `GET /v1/models` and `GET /health` on the port you declare;
- runs one per host, with its port published on the machine's loopback only, not privileged, with
  no new privileges, no added capability and no directory of the host, its memory limited to what
  you declare, and a card only where you say it needs one.

**Test** asks the image's registry about it, over the registry's own API, with the login the pool
keeps for that registry (or none, for a public image): that the digest is there and the login may
pull it, the platforms it offers (a rented machine runs `linux/amd64`), the cards its environment
says it is built for (CUDA's or ROCm's own variables), and its size — what a machine downloads,
counted for the machine's disk and its download where the catalog states no `size_gb`, never for
the card it is rented with (an image's libraries say nothing of what its model needs). It spends
nothing and downloads no layer. **Add** refuses, in those words, an image its registry refuses, or
one the rented machines it is meant for could not run. A registry the pool cannot reach does not
stop the Add: the image is added and said *not checked*. `gpm config validate` and `plan` say the
same of a file's images, as warnings. A private image only your own machines hold is pulled with
their own login, never the pool's, so without one saved it is said not checked rather than refused.

**An example input** (*Example input* on the form, `example:` in the file — one JSON object, the
`inputs` of a predict request, at most 64 KB) lets a rented machine show it serves before any
request reaches it (section 5).

## What an app sends

```
POST /v1/predict
{"model": "pets", "inputs": {"image": "<base64 of a JPEG or PNG>"}}

→ {"model": "...", "outputs": {"label": [{"label": "cat", "score": 0.93}, {"label": "dog", "score": 0.05}, ...]}}
```

With the SDK: `client.predict("pets", {"image": open("cat.jpg", "rb").read()})["label"]`. Bytes are
sent as base64. A picture is never a link.

## 5. Rented machines

**ONNX.** A pool can rent machines for ONNX models: `rented.engine: onnx`, with the models in
`rented.models` or a profile. A rented machine starts from a plain Python image
(`python:3.12.16-slim-bookworm` unless `rented.image` names another with Python 3.11 or later), its
agent installs ONNX Runtime there from the locked set for the card it finds, takes each build from
the hub or from the pool, and the machine is ready once its server has answered a made-up input
for every build. Leases, caps and the dead-man timer are as for any rented machine. A pool can
rent machines of several engines side by side, one engine per machine: put the ONNX builds in a
profile of their own ([several-engines.md](several-engines.md)).

**Containers.** With containers on, a pool can rent machines for a container build: a profile
holding that one model (`rented.model_profiles: {images: [my-model]}`), beside profiles of other
engines ([several-engines.md](several-engines.md)), or `rented.engine: container` with the model
alone in `rented.models`. On the console, *Add a trained model → Rented machines: as profile* writes
that profile, and ticks it to rent, as it adds the model. The rented machine is the image itself. Because Vast and RunPod start a rented machine with their own command rather than the
image's, the build says how its server starts, as an argument list, one word each:

```yaml
catalog:
  boxes:
    variants:
      - tag: "ghcr.io/me/detector@sha256:…"
        engine: container
        port: 8080
        start: ["python", "-m", "detector", "--port", "8080"]
```

The pool runs `start` in the background from the machine's start-up script after the dead-man timer
is armed, as it starts any rented engine, and the machine is ready once `GET /health` answers on
`port`, `GET /v1/models` lists a model, and — where the build gives an `example` — one
`POST /v1/predict` with it is answered with `outputs`. A server that does not serve `/v1/models`, or
that answers the example with an error, fails: the machine is released, and **its image is not
rented for again** — the same bytes fail the same way on every machine — until the build names
another digest (or, where it failed on the example, another example), a machine serves it, or you
clear it (Models → *Images not rented for*, or `DELETE /pool/containers/failed-images?image=…`;
`GET` lists them, with why). A server error (`500`) answering the example may be the machine's: that
machine is released and avoided, and only a second machine saying the same holds the image. An image whose pull
the provider says was refused (not there, not to this login, no `linux/amd64`) is remembered the
same way. The events (`image_failed`, `rent_refused`) and the console say why nothing is rented.
The provider stores that script: put nothing secret in `start`. No agent is put on it. The
image needs `/bin/sh`; on RunPod, which starts no SSH server of its own, the pool installs one
with the image's package manager (`apt-get` or `apk`). Your own machines ignore `start` and run the
image's own entrypoint.

**A private image** is pulled with a login you save for its registry (Models → Add a trained
model → Container → Private registries, or `PUT /pool/containers/registry-logins` with `registry`,
`username` and `password`; `GET` lists them without passwords, `DELETE …/<registry>` removes one).
The pool keeps it in its credential store and hands it only to the provider's own create call:
Vast's `image_login`, or a registry credential RunPod keeps for it. It never goes on the machine's
disk by the pool's hand, in `pool.yaml`, a log or an event. A provider whose plug-in takes no login
is not rented from for an image that needs one.

> **Use a pull-only token.** On a marketplace the rented machine's own Docker daemon pulls the image,
> so whoever runs that machine can capture the login it was given. Give a token that can only pull
> the images you rent (a registry's read-only, repository-scoped token), never your account
> password. Removing a login removes the pool's copy; a credential RunPod saved for it stays in your
> RunPod account until you delete it there.

## 6. Hub models on PyTorch, on a Mac's GPU or an NVIDIA card

The engine `pytorch` (D216) runs a model on the hub that Ollama and vLLM do not serve — text to
image first — with the agent's own PyTorch server, on an Apple-silicon Mac's GPU or, on Linux, one
NVIDIA card, with no container image and none of your code. In this release it runs on a machine
you set up; rented machines and Windows come later.

**1. The agent, on the Mac.** One agent for this engine, beside any other the Mac runs (Ollama's,
say), on a port of its own:

```bash
gpm-agent -c ~/.config/gpm-agent/pytorch.json init --engine pytorch --install-engines --port 8097
# engine_url http://127.0.0.1:8192, models in ~/gpm-pytorch-models — the defaults
gpm-agent -c ~/.config/gpm-agent/pytorch.json serve
```

With `install_engines: true` the agent installs PyTorch, diffusers and transformers from the
locked set it carries — about 220 MB of wheels, each checked against its digest — into an
environment of its own the first time the pool names a version (`latest` by default). macOS 14 or
later. To use a Python of your own instead, leave `--install-engines` out and set `engine_binary`
to a Python with `torch`, `diffusers`, `transformers` and `safetensors`.

**On Linux with an NVIDIA card** (D294, D295) the same commands install PyTorch with CUDA 13 and
its libraries — about 3.2 GB on x86_64, 3.4 GB on aarch64 — where the machine has glibc 2.28 or
later, NVIDIA's driver 580.65.06 or later, and a card PyTorch has kernels for: compute capability
7.5 or higher on x86_64 (Turing onward), 8.0 or higher on aarch64 (Ampere onward — PyTorch builds
no Turing kernels for aarch64, so a T4G will not do). One such card is enough; `gpm-agent
prerequisites` says what is missing. The server runs on one card: the first, by `nvidia-smi`'s
numbering, of those `CUDA_VISIBLE_DEVICES` in the agent's environment leaves visible, that PyTorch
runs on — an older card beside it is passed over, and the agent's facts say so. Give the agent
`CUDA_DEVICE_ORDER=PCI_BUS_ID` beside `CUDA_VISIBLE_DEVICES` for its numbers to be read as
`nvidia-smi`'s: without it CUDA numbers the cards fastest first, and the agent leaves the server on
whichever card CUDA puts first. An empty `CUDA_VISIBLE_DEVICES` hides every card.
Its memory is the card's, and `reserve_memory_gb` is the card's too — 1 GB unset. A video model's
frames are counted against the machine's own memory, beside the card. A `bfloat16` build is refused
on a card below compute capability 8.0 (a T4, an RTX 20), before it is downloaded: catalogue it in
`float16` for such a card.

Two settings in the agent's own file are yours, and the pool cannot change them:

- `reserve_memory_gb` — memory no model this agent loads may take. Unset: a fifth of the Mac's
  memory, and at least 4 GB (9.6 GB on a 48 GB Mac).
- `allow_delete` — whether the agent may remove a build's files once no build names them (a new
  commit pinned, a build removed). `false` keeps them.

For a gated repository, put a read-only token in the agent's environment as `HF_TOKEN` — or, for
an agent that starts with the Mac (`gpm-agent startup add`), which is given only `PATH`, set
`hub_token_file` in its settings to a file holding the token on its first line, such as the one
`hf auth login` writes (`"hub_token_file": "~/.cache/huggingface/token"`); it is read at each
fetch, so a token you replace there is used without a restart. That file holds whichever token you
last logged in with, which may be one that can write: give the agent a read-only one where you can.
The agent sends it to the hub's own host only, never on a redirect elsewhere, and never to the
server it starts or to the pool; as it starts it asks the hub what the token may do and warns in
its log if it can write.

**2. The build, in the catalog.** Pin the repository to its commit — the hub shows it on the
repository's *Files* page, or `git ls-remote https://huggingface.co/<owner>/<name> main`:

```yaml
catalog:
  drawings:
    variants:
      - tag: drawings-xl
        engine: pytorch
        task: text-to-image
        dtype: float16
        variant: fp16                 # the *.fp16.safetensors files only, where the repository has them
        weights: { hub: owner/drawing-model, revision: <the repository's commit, 40 hex digits> }
        size_gb: 6.9                  # optional: what the files weigh, for the memory estimate below
```

**3. The host.** The agent's machine, on loopback or through a tunnel; `on_demand` lets the Mac
load the model only when it is asked for, and unload it when another needs the room:

```yaml
hosts:
  - id: mac-drawings
    kind: local
    engine: pytorch
    residency: on_demand              # or pinned: loaded and held while the host serves
    models: [drawings]
    transport: { type: http, base_url: "http://127.0.0.1:8192" }
    agent: { url: "http://127.0.0.1:8097", bearer_env: MAC_PYTORCH_AGENT_KEY }
```

**What happens.** The agent reads the repository's JSON files at that commit and checks them
before any weights move: a repository with Python files, pickle-only weights, custom code
(`auto_map`), a quantiser's build (`quantization_config`), a pipeline or class the engine's libraries
do not ship, or a generic loader (`Auto*`) is refused there, saying why. Any pipeline diffusers
registers for text to image is accepted (D236) — FLUX.1 and FLUX.2, Qwen-Image, Z-Image, Stable
Diffusion and more — with no change to GPM. Then it fetches only the safetensors, JSON and tokenizer files the task
takes — never `.bin`, `.pt`, `.ckpt`, `.pkl` or `.py` — checks the fetched files again, and starts
its server, which loads the model offline, safetensors only, by the task's own classes.

**Memory.** A model loads only where it fits: within the working set Metal recommends for the GPU
(about four fifths of the Mac's memory — 40.2 GB on a 48 GB M4 Pro) less your reserve and what the
models already loaded may use, and within the memory the Mac has free now less your reserve and what
the loaded models' requests may take. What a model needs is the most it was seen to need — its load,
or any request's peak — once it has run; before that, the pool's estimate (its files plus a tenth
plus 3 GiB) sent with the build. A request takes far more than the model holds idle: SDXL in fp16
held 8.7 GB loaded, and one 1024×1024 picture took it to about 18 GB. After every request the server
gives that working memory back to the Mac, and a loaded model is counted at its whole figure, since
it may be asked for a picture at any moment. Where a model does not fit, the server unloads its
least recently used models that may yield (never a pinned host's, never one answering a request)
where that would make room, and otherwise refuses with the numbers — `does_not_fit: needs 38.0 GB;
the budget has 26.4 GB left (36.0 GB, less the 9.6 GB reserve and the 0.0 GB this server's loaded
builds may use); the machine has 20.4 GB available beyond its reserve (30.0 GB available, 9.6 GB
reserved)` — as the host's reason in the console and an event. A request the Mac has no room for
waits up to 30 seconds for room — macOS counts memory a load just used as free only some 20 seconds
later — and is then answered `503 does_not_fit` rather than run into swap. A model that could never
fit the Mac, not even with nothing else loaded, is refused before it is downloaded, and `gpm config
plan` says so on its download line. A picture model too large whole whose halves each fit (FLUX.1),
and every video model, is loaded **in turns**: its text encoders alone for each prompt, then freed,
and the rest held. The half held is counted at the estimate, or what a run measured where that is more; where you know better,
`memory_in_turns_gb` in its catalog entry states what it needs in turns, that half and a request's
work beside it (D290, gpm-agent 0.53.0). A figure too low lets the Mac's memory be counted short
until a run measures the model. Nothing is offloaded to the processor: on a Mac that keeps a
second copy. Your reserve (`reserve_memory_gb`, by default a fifth of memory) is the dial: with
SDXL's 18 GB and a 10.3 GB reserve, it loads only while the Mac has about 28 GB free.

**A model too large even in turns** may be served as an **8-bit build** (D292, gpm-agent 0.54.0):
its transformer's block linear layers held a byte a weight, about half the memory. Make the copy once
with `tools/pytorch-int8`, run with an installed engine's Python on a pinned copy of the pipeline
(`"<engine>/venv/bin/python" -I tools/pytorch-int8 <the pipeline at its commit> <a new folder>
--repository owner/name --revision <its commit>`), publish the folder as a repository of its own,
and catalogue it with `quantized: int8` beside `dtype: bfloat16` (or `float16`). The agent refuses
a build whose files and field disagree, before any weights move. Measured on a 14B video model's
real layers: about 1% error on each layer's output, at the same speed as half precision on a Mac.

**What an app sends** is what the [live-check image
server](../examples/live-checks/text-to-image-server/server.py) takes — `prompt` (required, up to
4,000 characters), `negative_prompt`, `steps` (1–100), `width` and `height` (64–2048, multiples of
16), `guidance` (0–50), `seed`; any other input is refused — and it answers `image` (a base64 PNG),
`seed`, `width`, `height`, `steps` and `seconds`. So an app's code does not change when a model moves
from a container to `pytorch`:

```
POST /v1/predict
{"model": "drawings", "inputs": {"prompt": "a lighthouse at dusk", "steps": 25, "seed": 7}}
```

A request runs for at most 10 minutes and stops between steps when the app hangs up. The full rules
are in [hosts-routing-capacity.md](spec/hosts-routing-capacity.md) §4.4 and
[host-agent.md](spec/host-agent.md) §2.1.

## Known issues

- **CoreML on a Mac can answer wrongly.** On a Mac the ONNX server runs a build through ONNX
  Runtime's CoreML provider, which computed a common classifier wrongly, without an error (a
  tabby cat as "barbershop"; the processor's answer from the same file: "tiger cat"). GPM runs
  models; how a runtime computes them is the runtime's. Check a build's answers on a Mac against
  the same input on another machine before relying on them
  ([examples/live-checks/09-onnx-classifier](../examples/live-checks/09-onnx-classifier)).

## Not yet

- **Text inputs** to an ONNX model, which need a tokenizer: use a container.
- **Hosted endpoints** for trained models (SageMaker, Vertex, Hugging Face Inference Endpoints).
