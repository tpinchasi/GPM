# S20 — The pool's own PyTorch engine: models Ollama and vLLM do not serve, on any GPU a Mac's included

> Status: **answered** (2026-11-29). The owner chose the way and answered the design questions
> below. Decisions get numbers when the specification is written (build stage 1). Part of the
> [feature list](README.md). Builds on S15 (trained models, D178–D182), D177 (rented images kept
> current) and D208 (a build's weights fetched from the hub by the agent).

## The story

An operator wants a model that Ollama and vLLM do not serve: a text-to-image model, a voice, a
detector, an image embedding. They name it from the model hub and say what task it does. The pool
runs it on whatever machine fits:
- the Mac on the desk, on its own GPU;
- a Linux machine with an NVIDIA card;
- a rented machine.

An application calls `POST /v1/predict` and does not know which machine answered.

## Why

- **The owner asked** (2026-11-29), after finding that a text-to-image model could only be rented,
  and then widened it: "since not all models will support ollama, lets give a generic solution."
- **Ollama and vLLM, as GPM uses them, serve one family of tasks.** Between them: chat (with
  images), text embeddings, rerank and, on vLLM, speech to text. Many models people want serve other
  tasks, and most load through one of two standard libraries, transformers or diffusers:

  | Task | Examples | Library |
  |---|---|---|
  | Text to image, image to image, inpainting | SDXL, FLUX; ControlNet and LoRA styles need a second repository | diffusers |
  | Text or image to video | — | diffusers (a lot of memory) |
  | Text to speech | MMS-TTS, Bark; SpeechT5 needs a vocoder repository too | transformers |
  | Music and sound | MusicGen, Stable Audio | transformers, diffusers |
  | Audio classification, voice activity | — | transformers |
  | Object detection, segmentation, depth, OCR, image classification | SAM, TrOCR, ViT | transformers |
  | Image and text embeddings | CLIP, SigLIP | transformers |

  Today each of these has to be a container (D180). The operator must build an image, and it then
  runs with D180's trust: the admin key runs code.
- **A container on a Mac does not reach the GPU in a form these models can use.**
  - Docker on macOS runs containers inside a Linux virtual machine, and Apple's GPU is reachable
    only through Metal, which is macOS-only.
  - Docker Desktop passes no GPU at all (D180, S15).
  - Podman (with libkrun) and colima (with krunkit) pass a Vulkan compute device, which llama.cpp
    can use; PyTorch and CUDA images cannot.

  A container build on a Mac runs on the processor. So a Mac's GPU, often 32–128 GB of unified
  memory, is idle for every model but chat and speech:
  - ONNX Runtime's CoreML path serves one graph per request, with no tokenizer and no sampling loop
    (D179);
  - vLLM has no practical Metal backend (S10, D93).
- **Most of a first server exists.** The live-check server at
  `examples/live-checks/text-to-image-server/server.py` runs diffusers' generic pipeline, and picks
  the Mac's GPU (`--device mps`) when run natively.

## The owner's answers (2026-11-29)

1. **A generic way**: the pool's own server on PyTorch, for any hub model whose task is on the list
   ("not all models will support ollama"). Ollama's own image generation (experimental, its models
   only) is not the way. MLX may come later as a backend of this engine on a Mac. An operator's own
   native program is not done.
2. **Widen the story** from text to image to every task the table above lists. Text to image is
   the first task built; each further task is added to a closed list by a decision.
3. **Memory on a shared Mac is shared**: memory on one machine is shared between its engines, not
   a fixed ceiling per agent (rejected). How it is divided is settled in stage 3.
4. **Rented machines start from a PyTorch base image**, pinned, with the agent adding only the
   task's library, rather than installing PyTorch's CUDA set at every rental. **For each provider,
   the image it needs is found and kept up to date every day** ("for each provider we need to
   find out the image we need and keep it up-to-date every day"). *Superseded on 2026-12-06 by
   the owner's word for stage 8 ("packages on a plain Python image"), D300: a rented
   machine starts from a plain Python image and its agent installs PyTorch's locked CUDA set from
   PyPI there.*
5. **Then Windows**: after macOS and Linux, Windows with an NVIDIA card, installed from PyTorch's
   own official index with hashes (the recommendation the owner accepted, over a Python the owner
   names by hand, as D179 does for ONNX on Windows).
6. **Machines by engine and cost:**
   - several models on the same engine sit together on one machine when one fits them all, unless
     separate machines cost less;
   - models on different engines are on different machines.

   This is for the machines the pool places models on and rents. A machine the operator owns may
   run several engines, one agent each, which is why answer 3 has memory to share. This engine's
   server on a machine holds several of its builds. Separately, the owner
   expected machines of different profiles to rent at the same time, not one after another; that
   is fixed on its own (D213, the per-profile `one_at_a_time`, merged with this story).
7. **The engine is named `pytorch`.**

**Second round (2026-11-29, after the Mac check below):**

8. **One agent per machine, running several engines** ("B"), so adding an engine to a machine the
   operator owns is a tick in the console, not a new agent to install, and the memory of the
   machine is divided inside one process. It reverses host-agent §2.1's one agent, one engine;
   recorded as its own decision.
9. **The defaults proposed for the open points:**
   - the next task is **embeddings** (image and text);
   - **gated repositories:** on the operator's machine, the machine's own hub login; on a rented
     machine, the pool's saved read-only hub token (D184);
   - **one worker per build** until measured;
   - **several builds per server**, the least recently used unloaded first when memory is needed.

## Scope

- **Machines**, in order:
  1. Apple-silicon Macs, through PyTorch's Metal backend (MPS);
  2. Linux with an NVIDIA card (CUDA), the operator's own and rented;
  3. Windows with an NVIDIA card.

  A processor-only set is possible but too slow for most of these tasks, and is not proposed.
- **Models:** hub repositories, pinned to a commit, that the task's library loads with no custom
  code, from a closed list of tasks. The first task is **text to image**.
- **Not in scope:**
  - containers on a Mac's GPU (above);
  - an operator's own native program (rejected: it would run the operator's code with none of a
    container's isolation, on a platform whose process sandbox is deprecated);
  - quantised builds (4- or 8-bit) in the first version;
  - Intel Macs;
  - a model that needs a library of its own (YOLO, pyannote, Kokoro, XTTS, Chronos) or a backbone
    fetched at load (DETR's `timm` backbone) — it stays a container unless a decision adds what it
    needs to the list.

## Design

### The engine

An engine `pytorch`, built the way D179 built `onnx`. It amends D178, since today only `onnx` and
`container` declare `serves: [predict]`.

- **The server is part of the agent's package**, one per machine, on loopback. It holds several
  builds of this engine where the machine's memory allows (answer 6), and loads and evicts them as
  the agent is told.
- **Installed from a hash-locked set per platform**, as vLLM's (D158) and ONNX Runtime's (D179) are,
  on a machine whose owner allows installs (`install_engines: true`, D151):
  - macOS arm64: PyTorch with MPS;
  - Linux x86_64 and aarch64: the CUDA set where a card has its compute capability and driver;
  - Windows x86_64, later: the CUDA set from PyTorch's own index.

  Sizes to be measured when the sets are made: small on macOS, a few GB with CUDA's libraries.
- **A build is one or more hub repositories, pinned, plus a task**, in D208's shape. Most builds
  are one repository; a task that needs a base model and an adapter (ControlNet, LoRA) or a
  vocoder names each, each pinned:

  ```yaml
  - tag: sdxl
    engine: pytorch
    task: text-to-image
    weights:
      hub: stabilityai/stable-diffusion-xl-base-1.0
      revision: <commit sha>
      include: [...]
    dtype: float16
  ```

  Everything but the weights reaches the agent as data in the existing *set models* body: the task,
  the precision, the build's class names and bounded defaults. That amends D40's body, not its verb
  list, as D179 did.

### Tasks, a closed list

Each task is a decision. It fixes, in the agent's release:
- the library (transformers or diffusers);
- the model or pipeline classes it accepts (text to image already needs `FluxPipeline` and
  `StableDiffusionXLPipeline`; image embeddings `CLIPModel` and `SiglipModel`), and the tokenizer
  and processor classes;
- the agent's own preparation of inputs and outputs — never transformers' `pipeline()` factory;
- the file patterns it fetches (below);
- its predict shape: inputs with bounds, outputs.

The first, **text to image**, takes the live-check server's shape unchanged:
- inputs: `prompt` (up to 4,000 characters), `negative_prompt`, `steps` (1–100), `width` and
  `height` (64–2048, multiples of 16), `guidance` (0–50) and `seed`; unknown inputs are refused;
- outputs: `image` (base64 PNG), `seed`, `width`, `height`, `steps` and `seconds`.

So an application's code does not change when a build moves from a container to `pytorch`. The
proposed order after it, by what is asked for and how little each needs:
1. image and text embeddings;
2. image classification and object detection;
3. text to speech;
4. image to image and inpainting;
5. the rest of the table.

### No code from the pool or the hub runs

D179 rejected PyTorch files because loading a pickle runs code. This engine answers that, and the
libraries' other ways of loading code, by construction:
- **Pinned.** A build names the repository's commit (`revision`). D208's builds follow `main`; a
  repository checked when the build is added could change before the machine fetches it. This is
  new code in the agent, not only configuration:
  - its weights check accepts only `hub` and `include` today;
  - its fetch takes no revision;
  - the revision must go into the weights directory's name, or a new pin would find the old files
    and count them complete.
- **Fetched by an allow-list per task**, fixed in the release: `*.safetensors`, `*.json`, and the
  task's own data files by name (`vocab.txt`, `merges.txt`, `spiece.model`, a voice preset's
  `.npy`). Never `.bin`, `.pt`, `.ckpt`, `.pkl` or `.py`. A `.npy` is read only with
  `allow_pickle=False`. The agent's usual choice today still fetches `.bin` or `.pt` files when a
  repository has no safetensors, and never drops `.py` or `.ckpt`.
- **Loaded with safetensors only** (`use_safetensors=True`, which also turns pickle off), from the
  agent's local directory, never from a hub name, with the hub offline (`HF_HUB_OFFLINE=1`).
  Remote code is turned off: `trust_remote_code` is never set, and diffusers' global switch
  (`DIFFUSERS_DISABLE_REMOTE_CODE=1`) is set if the locked version has it.
- **Exact classes per task, fixed in the agent's release.**
  - The server loads the task's concrete pipeline or model class, never `DiffusionPipeline` or an
    `Auto*` class.
  - It accepts only (library, class) pairs on the task's list, which ships in the agent's package.
    Neither the pool nor the hub can widen it: the build's declared classes are only checked
    against it.
  - It checks the fetched `model_index.json` or `config.json` on the machine before loading, as
    well as when the build is added.
  - Older diffusers versions import any module `model_index.json` names; current ones import only
    their own libraries.
  - A pipeline loaded by a hub name with a list-valued pipeline class fetches and imports a
    community pipeline with no `trust_remote_code` check. Loading only from a local directory
    closes that.
  - Concrete transformers classes ignore a config's `auto_map`.
  - A `config.json` with a `quantization_config` is refused: it would load a quantiser's library,
    and quantised builds are out of scope.
- **What is left:** a bug in the parsers that read the files (safetensors, tokenizers,
  sentencepiece). That is the same kind of risk D179 accepted for ONNX Runtime, and it gets a new
  threat-model entry.

So host-agent §4's guarantee, that the admin key cannot make a machine run code, holds without the
containers switch.

### Memory on a shared machine (answer 3)

A Mac's GPU memory is the machine's memory, shared with Ollama and the system:
- An agent manages one engine (host-agent §2.1), so a Mac running Ollama and this server has two
  agents and two hosts. Nothing counts one against the other today.
- PyTorch's MPS allocator lets allocations pass Metal's recommended working set by default.
- macOS limits the memory the GPU can use to roughly three quarters of the machine's
  (unverified).

The owner chose sharing: the memory of one machine is divided between its agents as they load and
unload. Two ways to do it, to be settled in stage 3:
- **The supervisor divides it (simpler, recommended).** Each agent's facts carry a machine identity
  (a hash of the hardware's identifier), so the supervisor sees which hosts are one machine. It
  already sends every agent its whole desired state each pass (D40), so it divides that machine's
  memory itself. It adds no channel between agents, and the pool still only dials agents. It gives
  up quick reaction: the division changes at the supervisor's pass, not the moment an agent loads.
- **The agents divide it themselves**, through a file only that user can write, in the machine's
  own settings. It reacts at once. But it is a new channel between agents, outside the protocol
  the pool controls.

Either way:
- **The ceiling** is what GPU memory the machine allows, read from the machine, with a margin for
  the system.
- **Who yields:** only models on an `on_demand` host (D39) are unloaded to make room. A `pinned`
  host's holdings are reserved: unloading them would take that host out of routing (D23). A model
  in use is never unloaded. A build that cannot fit is refused with the reason, never loaded until
  the system swaps.
- **The same on Linux with one card** shared by two engines: the card's memory, not the machine's.

### Rented machines (answer 4)

*Superseded by D300 and D301 (the owner's word of 2026-12-06): a rented machine starts
from a plain, pinned Python image, its agent installs the locked CUDA 13 set from PyPI, and it is
rented on Vast and RunPod at CUDA 13, the card's compute capability and one card. What follows is
the first round's answer, kept as it was.*

A rented machine for this engine starts from a **PyTorch base image**, pinned by digest, and the
pool's start adds the agent, which adds only the task's library from the locked set and fetches
the weights. This is D177's way, with one more image line:
- **For each provider, the image it needs** (the owner: "for each provider we need to find out the
  image we need"). Where a provider publishes its own PyTorch image, that image is likely cached on
  its machines and starts fastest. **This amends D177**, which rejected a provider's own images as
  the default ("provider-specific, and the start is the pool's either way"). The reason holds only
  if such an image is in fact cached on the provider's machines and starts faster (unverified,
  below); if not, PyTorch's official image is used everywhere, as D177 would have it. To
  keep the core generic, the image is declared by the provider plug-in, never named in the core.
  A plug-in that declares none gets PyTorch's official image.
- **Kept up to date every day**, at D177's pace: every six hours. The supervisor
  reads each line's registry tags in the background and keeps the choice with its digest:
  - PyTorch's tags are not D177's (digits and dots): they read like `2.x.y-cudaNN-cudnnN-runtime`.
    So the grammar, and one line per CUDA driver floor (as D177 has two lines for vLLM), are
    specified with the line.
  - Never a nightly, a development build or a `latest` tag.
  - **Bounded by the agent's release.** The agent adds the task's library from its locked set,
    resolved against a PyTorch version. An image whose PyTorch has no set in the installed agent
    is not taken, so images follow PyTorch about one GPM release behind, as D158 says of vLLM.
  - A new image is on trial until a host from it serves, and is dropped after two that never
    serve, as in D177.
- **No image of the operator's.** A text-to-image model on rented machines no longer needs a
  container image at all. The container build stays for models with their own code.

### MLX, later

MLX ports exist for some model families: mflux for FLUX-family image models, `mlx-lm` for text.
On a Mac they may be faster than PyTorch on MPS and use less memory, through quantised builds
(unverified). Later, they could become a backend of this engine for the families that have a
port: the same build and task, with the agent choosing MLX on a Mac where a port exists.

## Settled in the second round, written with the decisions

- **Gated repositories, workers per host, several builds per server:** answer 9.
- **Still to be specified with the decisions** (no owner question left): the embeddings task's
  predict shape and how it relates to D179's `vector` output; several repositories in one build
  (`weights` as a list of `{hub, revision, include, role}`, since D208 has one object); and that
  one server's crash takes all its builds down until the agent restarts it.

## What it gives up

- Only the tasks on the list; a task is added by a decision and a release of the agent.
- Only models whose classes are on the task's list. A model with its own code stays a container,
  and so stays off a Mac's GPU.
- One more large dependency set on the operator's machines.
- A rented machine for this engine starts from a plain Python image, not the operator's, and
  installs PyTorch's set (about 3.2 GB) at every rental (D300).

## Unverified

| Assumption | How it would be checked |
|---|---|
| bfloat16 on MPS needs macOS 14 or later | PyTorch's MPS documentation |
| The memory the GPU may use is about three quarters of the Mac's | Read Metal's recommended working set on the machine (the agent's fact for the fit check) |
| PyTorch, diffusers and transformers can be locked per platform with hashes, as vLLM's set is; the CUDA set's size | Generate the sets as `tools/vllm-lock` does |
| PyTorch's Windows CUDA builds are on PyTorch's own index only, with hashes that can be locked | That index, for the locked version |
| `DIFFUSERS_DISABLE_REMOTE_CODE` exists in the version to be locked, and an allow-list of classes covers SDXL and FLUX pipelines | Read that version's source; load both with the list |
| The locked diffusers version imports only its own libraries for the components `model_index.json` names | Read that version's `pipeline_loading_utils.py` |
| ~~Each provider's own PyTorch image (where it has one) is cached on its machines and starts faster than PyTorch's official image; which image each provider needs~~ No longer needed: a plain Python image on every provider (D300). What that rests on instead — the provider's container runtime puts the driver's libraries and `nvidia-smi` in it — is in the decisions file's Unverified assumptions | One capped rental per provider with the owner's word |
| Two agents of the same user on one Mac can share a file in the machine's own settings safely enough to divide memory | The design in stage 3, then a test on the owner's Mac |

Verified, to move to the decisions file's verified-facts table with sources when the decisions are
written:
- **PyTorch on MPS runs a diffusers text-to-image pipeline on a Mac's GPU** (2026-11-29, the
  owner's M4 Pro, 48 GB, macOS 27; PyTorch 2.15, diffusers 0.43.0; the live-check server
  unchanged, `--device mps`): SDXL base 1.0 in float16 (6.5 GB of weights) loaded in 4 s and drew
  a correct 1024×1024 picture at 25 steps in 61.5 s, twice the same.
- **FLUX.1-schnell in bfloat16 (33.7 GB) does not run safely on a 48 GB Mac** beside the
  owner's other work (two pools, a container runtime, an editor and a browser). With model offload
  it was killed after its warm-up step: on shared memory, offload keeps a second copy. Loaded
  whole on the GPU it drew one 1024×1024 picture at 4 steps in 91 s; swap grew from about 12 GB
  to 17.5 GB, the process was killed during the second, and the container runtime's virtual
  machine went down with it. **The fit check must refuse such a load before it starts**; the
  test server had none.
- Docker Desktop passes no GPU on macOS (Docker's documentation on GPU support; D180, S15).
- Podman's libkrun provider (5.2+) and colima's krunkit pass only a Vulkan device (Podman Desktop's
  GPU documentation; Red Hat's article of 2025-06-05; colima's README).
- diffusers, loading a pipeline by a hub name, fetches and imports a community pipeline named by
  a list-valued `_class_name` with no `trust_remote_code` check (read in diffusers main's source,
  `diffusers/utils/dynamic_modules_utils.py`, 2026-11-29).

## Build stages

Decided as D214–D217 (2026-11-29), after an architecture and a security review. The order puts the
protection the Mac check called for first, and needs nothing of one agent per machine until stage 3:

1. **The `pytorch` engine against fakes** (D216): the catalog and configuration (`task`, `dtype`,
   `variant`, `weights` with `revision`), the checks when a build is added, the text-to-image
   predict shape; the specification written with it. Tests with no GPU and no hub.
2. **The engine on a Mac, with its own fit check** (D215 (1), (2) and the server's share): the
   locked set, the fetch patterns and the pin, the server hardened as D216 (3) says, the budget and
   free memory, the pool's estimate per build. Run as an agent of its own, as today, so the
   protection is there before anything else changes.
3. **The agent made per engine inside** (D214 (1), (4), (5)), with D214's specification (host-agent
   §2.1, §4, §7 and the threat model): still one engine where it has one,
   protocol 1 kept and 2 offered, the pins file carried over. Tested old pool against new agent
   and new pool against old agent. **Built** (gpm-agent 0.57.0): what D214 left open is D298,
   proposed for the owner.
4. **The pool's side** (D214 (2), (3)): `agents:` by name, several hosts on one agent, facts and a
   tunnel per agent.
5. **Memory across engines** (D215 (3), (4)): what yields, the router's check of cold models, the
   engines' own limits.
6. **Adding an engine from the console** (D214 (6), (8)): `url: agent`, `engines_allowed`, a view
   of the machine, `gpm-agent merge`.
7. **The card** (D217).
8. **Linux with an NVIDIA card; rented machines** from a plain Python image (D300, superseding
   D216 (6)):
   1. the locked sets for Linux, CUDA 13 from PyPI alone, held to the Mac's (D294);
   2. installing them, refused before anything is fetched where the machine's glibc, or no card
      at the set's compute capability (7.5 on x86_64, 8.0 on aarch64) with the set's driver, can
      run them — one card is enough — and kept only where a kernel runs on that card (D294);
   3. the server and the agent on one card a machine: the card's memory as the budget, a clip's
      frames against the machine's, bfloat16 refused below compute capability 8.0 (D295);
   4. one engine server per card;
   5. a model split across cards;
   6. one clip across cards;
   7. rented machines, on Vast and RunPod: a build's measured memory kept per platform, so a
      Mac's figure never sizes a rented card (D299); the plain Python image, the agent installing
      the locked set there (D300); searched for at CUDA 13, the card's compute capability (8.0 for
      bfloat16), one card and a clip's machine memory, and sized by the card (D301). Verda is
      refused, its offers saying neither driver nor CUDA.
9. **The owner's live checks**: on their Mac (SDXL, within its fit); a rented machine, capped,
   with the owner's word.
10. **Windows** (answer 5); **embeddings** (answer 9), its shape a decision of its own.

## What it touches

- D178 (another engine serving `predict`).
- D179's rejected alternative (PyTorch files), now answered.
- D40 (the *set models* body).
- D208 (a `revision`, and a fetch allow-list per engine).
- D177 (a PyTorch image line per provider, declared by its plug-in, kept current daily; amends
  its rejection of a provider's own images) — withdrawn by D300: a plain Python image, tracked by
  no line.
- D111 (a machine for these builds sized by one card holding them all, D301).
- D158 (Windows' set from PyTorch's own index, not PyPI).
- The agent: a server, locked sets, memory shared between agents on one machine.
- The catalog (`task`, `dtype`, classes).
- Host-agent §3 (the facts gain a machine identity, if the supervisor divides memory).
- docs/spec/plugin-interfaces.md (an offer says its CUDA, compute capability and memory where
  the provider does; a query and a create carry the floors, D301).
- Host-agent §4 (its guarantee kept, and the reasons written down).
- The threat model (the parsers' residual risk; a large new dependency set).
- The console's trained-model form.
- Renting (a start from a plain Python image, D300; the offer filters and the sizing, D301).
- docs/trained-models.md (which models run where).
