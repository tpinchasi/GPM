# S29 — Sound: effects and cues from words, sound for a finished clip, and a recording made better

> Status: **accepted** (2026-12-11): the owner answered "S29 yes to all", every recommendation
> standing as written — recorded as D346 (questions 2, 3, 6), D347 (8, 14),
> D348 (1, 4, 5, 9) and D349 (7, 8, 10–13, 15). Under (b) the owner added: "since
> we are not doing commercial, but home use, use the best for sound for a finished clip" — §6's
> model, still being researched. **Stage 1 built** (2026-12-11, gpm-server 0.139.0, gpm-agent
> 0.78.0, gpm-client 0.25.0): the `sound` kind and `POST /v1/audio/generations`, the `text-to-audio`
> task with `StableAudioPipeline`, the writer in two channels, `sound()` in both clients and Try a
> model — tested against fakes, and the engine's runner once by hand against a real pipeline of tiny
> random weights on the processor; the Mac test (question 4) still to run, on the owner's word.
> Stable Audio Open 1.0's repository names `CosineDPMSolverMultistepScheduler`, which diffusers
> exports only beside `torchsde`: locked into every set as PyTorch 2.15.0.4 (D356, 2026-12-12).
> **Questions 16–19 answered** (2026-12-12), recorded as D357: (b) is HunyuanVideo-Foley XXL
> rented (16), no country filter (17), the container build that serves a clip as proposed (19);
> question 18, the owner's image, is still open.
> **Stage 3 built** (2026-12-12, gpm-server 0.143.0, gpm-agent 0.80.0, gpm-client 0.27.0): question
> 11's first check passed — RE-USE's code is OpenMDW-1.1, its Mamba scan runs in plain PyTorch, and
> GPM's carried network matches NVIDIA's own to float rounding on the processor and the Mac's GPU
> (D360) — then `enhance` and `POST /v1/audio/enhancements` behind `enhancements.enabled`,
> the `enhance-audio` task with RE-USE's `SEMamba` (a denoiser: unmarked), `enhance()` and
> `transcribe_cleaned()` in both clients and Try a model (D358, D359) — tested
> against fakes, the network against its definition with tiny random weights; the live check (a
> noisy Hebrew voice note, cleaned then transcribed) still to run, on the owner's word.
> The network then moved out of GPM (DPH-SEMAMBA-OUT, owner, 2026-12-12): it is the package
> `semamba-torch`, which PyTorch 2.15.0.5 pins once it is published; until then that set is never chosen
> and an enhancement build is refused at its load.
> Part of the [feature list](README.md). Builds on S20 (the `pytorch` engine: D216, D236,
> D265), S21 (hosted pictures and speech: D224, D225, D228), S24 (speech: D253, D266, D268, D269,
> D319), S25 (video as a job: D256 to D259, D264, D297, D340), S27 (a speech track on a job: D337,
> D338) and S23 (a clip read in a fenced child: D250, D334).
>
> **The owner's ask** (2026-12-11): "cant any of the models we are using generate sound effects?";
> told that only the video models make sound, and only inside a clip (Kandinsky 6 on the pool's
> machines, Gemini Omni Flash hosted), "yes write S29". Then: "are there model that can take audio
> file and improve it to sound better?", and "yes add it to S29".

## The story

An app wants sound that is not speech. Three cases came up:

- **(a) Sound from words.** "Rain on a tin roof, distant thunder", "a door creaks open, then slams",
  "a two-second rising synth cue". Words in, a sound file out.
- **(b) Sound for a finished clip.** The pool makes silent clips — Wan's, a clip made from a FLUX
  picture. The app wants the same clip
  back with sound that fits what it shows: steps where someone walks, surf where there is sea.
  This is called video-to-audio, or foley.
- **(c) A recording made better.** A voice note recorded in a noisy café, a lecture recorded with a
  phone at the back of a hall, a narrow-band phone call. A recording in; the same recording out,
  cleaner: noise and echo taken out, a voice pulled out of music, or the high frequencies a cheap
  microphone lost put back.

Today the pool does none of these on its own. Two video models make sound, but only inside a clip
they draw themselves; no path takes words and answers with a sound, and none takes a recording and
answers with a better one.

## Why

- **The owner asked** (2026-12-11).
- **The pool's video work wants it.** Most clips the pool makes are silent (D264: a clip is frames
  alone unless its build makes sound, D297). A clip with fitting sound is what an app shows a
  person.
- **(c) helps paths the pool already has.** Transcription is only as good as what it hears (the
  pool transcribes Hebrew with Whisper builds); a voice sample for speech (D253, D319) clones its
  noise along with the voice. A cleaner recording helps both.
- **The models matured unevenly** (below): sound from words is in the engine's own library today;
  sound for a clip is not, and every open model for it carries a licence GPM's documentation must
  not recommend as a default — the owner's pool runs the best one for home use anyway (D348,
  D357: HunyuanVideo-Foley XXL, rented); recordings are improved by small models, none in
  the engine's libraries.

## What the research found (2026-12-11)

Read on the pages named, on 2026-12-11. What could not be confirmed is under
[Unverified](#unverified). "In the engine's library" means diffusers 0.43.0, the engine's locked
version (the locked sets, `agent/src/gpm_agent/pytorch_sets/`).

### (a) Sound from words: open models

**diffusers 0.43.0 registers four text-to-audio pipelines** in its own auto-pipeline table
(`AUTO_TEXT2AUDIO_PIPELINES_MAPPING`): `AudioLDM2Pipeline`, `StableAudioPipeline`,
`StableAudio3Pipeline` — and **`LongCatAudioDiTPipeline`, which speaks**: text to speech, MIT, 24
kHz [^diffusers-auto]. A task that took the whole registry would take a speech model with it (§3).
Its ACE-Step pipeline makes songs and is not in the registry; AudioLDM 1 and MusicLDM were moved to
its deprecated folder (still run, no longer tested) [^diffusers-deprecated]. Every class Stable
Audio Open 1.0's repository names — `StableAudioDiTModel`, `StableAudioProjectionModel`,
`AutoencoderOobleck`, `T5EncoderModel`, `T5TokenizerFast` — is on the engine's class list,
`pytorch_classes.json` (D236), and its scheduler, `CosineDPMSolverMultistepScheduler` (its
`model_index.json`, read 2026-12-12; the pipeline's signature names `EDMDPMSolverMultistepScheduler`),
since `torchsde` joined the locked sets (D356). Unmended, that scheduler failed at its last
step in the locked libraries on the Mac (torchsde's Brownian tree recursing without end); the engine
mends it for any scheduler that draws from torchsde, keeping the model's own sampling (D356).

| Model | Licence: code / weights | Size | In diffusers 0.43.0 | Output | Good at | Mac (MPS) |
|---|---|---|---|---|---|---|
| **Stable Audio Open 1.0** (Stability AI, 2024) [^sao] | Code MIT (`stable-audio-tools`), Apache-2.0 (diffusers); **weights the Stability AI Community License**, gated on the hub [^community] | 1.21B parameters; about 5.3 GB of diffusers-format files | **Yes**, `StableAudioPipeline` (since 0.30.0) | 44.1 kHz stereo, **up to 47 s** | Sound effects, field recordings, short music; English prompts | No report found |
| Stable Audio Open Small (2025) [^sao-small] | Same Community License, gated | 497M; 1.68 GB | No | 44.1 kHz stereo, up to 11 s | Sound effects better than music, by its card | An Arm CPU port (TFLite) |
| **Stable Audio 3** small-sfx, small-music, medium (Stability AI, 2026) [^sa3] [^sa3-doc] | Code MIT by its repository's licence file, though its README points to the Community License; weights the Community License, gated; the hub's gate adds Gemma's terms for its T5Gemma text encoder | Medium: 1.4B transformer (about 2.3B with the rest), 10.4 GB; small: 433M (about 0.57B), 3.5 GB | `StableAudio3Pipeline` (and inpaint and audio-to-audio pipelines) — **but no diffusers-format weights are published**: its docs convert the checkpoint locally, and loading by repository id answers 404; the docs name only the medium checkpoints | 44.1 kHz stereo; medium up to 380 s, small up to 120 s | Medium: music and effects; a small model each for effects and for music | Diffusers says use float32 on MPS ("float16 on MPS produces noise"); small runs on a Mac's CPU in its own code |
| **MOSS-SoundEffect v2.0** (OpenMOSS, 2026-05, updated 2026-11-28) [^moss] | **Apache-2.0**; text encoder from Qwen3-1.7B (Apache-2.0) | 1.4B; 11.2 GB | **No**: the hub tags it `diffusers`, but its `model_index.json` names its own classes (`MossSoundEffectPipeline`, `WanAudioModel`, `DAC`, `Qwen3TextEncoder`), from its own package built on DiffSynth | 48 kHz; up to 30 s | Sound effects; English and Chinese prompts | Not stated; pins its own torch and Triton CUDA graphs |
| AudioLDM 2 (2023) [^audioldm2] | **CC BY-NC-SA 4.0** (non-commercial) | 1.1B (large 1.5B) | Yes, `AudioLDM2Pipeline`, not deprecated | 16 kHz mono, about 10 s by default | Effects, music | — |
| AudioGen, MAGNeT, MusicGen (Meta) [^audiocraft] | Code MIT, **weights CC BY-NC 4.0** | 0.3–3.3B | No (MusicGen is in transformers) | 16 kHz effects; 32 kHz music | Effects (AudioGen), music | — |
| Tango 2, TangoFlux [^tango] | **Non-commercial** (CC BY-NC-SA / research only; TangoFlux also bound by the Community License and an academic-only dataset) | Tango 2 0.87B; TangoFlux 515M without its text encoder, 4.1 GB | No | TangoFlux 44.1 kHz, up to 30 s | Effects | — |
| AudioX, Woosh (Sony AI, 2026) [^audiox] [^woosh] | **Weights CC BY-NC** | 6 GB; about 1.3 GB | No | — | Anything to audio; effects | — |
| Make-An-Audio 2 [^maa2] | MIT (by its hub tag) | 7.3 GB | No | — | Effects | Inactive since 2024-05 |

**The Stability AI Community License** [^community]: free use, commercial included, **while the
user's annual revenue is under US$1,000,000**; past it the licence ends unless Stability grants a
paid one. Commercial users must register with Stability; a product built on it must show "Powered by
Stability AI"; the model and its outputs may not be used to create or improve another foundational
generative model; an acceptable-use policy Stability may change applies.

So: **the only effects models the engine can load today carry the Community License; the only
permissive effects model (MOSS-SoundEffect, Apache-2.0) needs its own package.** Every other open
model found is non-commercial.

### (b) Sound for a finished clip: open models

**No video-to-audio pipeline is in diffusers** — not in 0.43.0, not on its main branch, and no open
pull request was found for one [^diffusers-auto]. The only "v2a" in its source is inside LTX-2's
transformer, which draws picture and sound together. Kandinsky 6, which the pool runs (D297), makes
its sound with classes named `MMAudioVAE` and `MMAudioVocoder` — MMAudio's parts inside a video
model, not a pipeline that takes a clip.

**Which is best, by quality and timing.** No one leaderboard ranks them all; at least six papers
ran the leading two against each other, five of them neither model's makers. DeSync is how far the
sound is off the picture, in seconds, as Synchformer judges it (lower is better); IB is how well
sound and picture agree, by ImageBind (higher is better); people's scores are out of 5, the higher
of each pair in bold. MMAudio is its large model, v1, unless the row says otherwise (its makers say
v2 "performs worse in benchmarking" but generalizes better).

| Who ran it | Set of clips | MMAudio: DeSync / IB | HunyuanVideo-Foley XXL: DeSync / IB | People: quality, timing (MMAudio vs Hunyuan) | Others in the same run |
|---|---|---|---|---|---|
| HunyuanVideo-Foley's makers (Tencent, 2025-08) [^hvf] | MovieGen-Audio-Bench: 527 clips Movie Gen made [^moviegen-bench] | 0.80 / 0.27 | **0.74 / 0.35** | 3.58 vs **4.14**; 3.47 vs **4.15** | ThinkSound 0.91 / 0.18 |
| ″ | Kling-Audio-Eval | 0.56 / 0.30 | **0.54 / 0.38** | — | ThinkSound 0.67 / 0.22 |
| ″ | VGGSound test | **0.47** / 0.33 | 0.53 / **0.36** | — | |
| ControlFoley's makers (Xiaomi, 2026-04, revised 2026-09) [^v2a-controlfoley] | VGGSound test | **0.45 / 0.33** | 0.55 / 0.32 | 3.54 vs **3.71**; 3.90 vs **4.10** (30 clips from all three sets) | ControlFoley 0.42 / 0.32, people 3.99 and 4.32 |
| ″ | Kling-Audio-Eval | 0.55 / 0.30 | 0.55 / **0.34** | — | ControlFoley 0.52 / 0.28 |
| ″ | MovieGen-Audio-Bench | 0.75 / 0.26 | **0.70 / 0.31** | — | ControlFoley 0.69 / 0.27 |
| PrismAudio's makers (Alibaba, the makers of ThinkSound, 2025-11) [^v2a-prismaudio] | VGGSound test | **0.46** / — | 0.55 / — | **3.95** vs 3.88; agreement with the picture, timing included: **4.03** vs 3.96 | PrismAudio 0.41, people 4.21 and 4.22; ThinkSound 0.55, people 4.05 and 4.18 |
| ″ | AudioCanvas | **0.43** / — | 0.47 / — | **3.88** vs 3.75; **3.87** vs 3.71 | PrismAudio 0.36 |
| FoleyDirector's makers (2026-03; their model is built on MMAudio's medium one) [^v2a-foleydirector] | VGGSound-Director | MMAudio **medium**: **0.439 / 0.32** (large: 0.456 / 0.32, in another table) | 0.543 / 0.31 | 3.03 vs **3.07**; 2.60 vs **3.10** | ThinkSound 0.560 / 0.22 |
| AudioMixdown's makers (2026-12-10; each baseline run with its released weights) [^v2a-audiomixdown] | VidAudio-Bench, sound effects | Large **v2**: **0.468 / 0.312** | 0.527 / 0.298 | not asked; Audiobox's aesthetic score 4.67 vs **4.78** | PrismAudio 0.524 / 0.155; ThinkSound 0.586 / 0.207 |
| VidAudio-Bench's makers (2026-04) [^v2a-vidaudio] | VidAudio-Bench, sound effects | "MMAudio excels in temporal synchronization" | | — | |

Read together:

- **By the automatic timing score, MMAudio wins on recordings of the world** — VGGSound (clips from
  YouTube) and the set made from it, and VidAudio-Bench — in every run, HunyuanVideo-Foley's makers'
  own included; on Kling-Audio-Eval the two are about even. **HunyuanVideo-Foley wins on
  MovieGen-Audio-Bench, clips a video model made** — the pool's own kind of clip — in its makers'
  run and in ControlFoley's, and on IB in most runs.
- **People were split, three studies to one.** HunyuanVideo-Foley was preferred in its makers'
  study (by a wide margin), in ControlFoley's, and in FoleyDirector's (quality about even, timing
  clearly better: 3.10 against 2.60) — the last two run by neither model's makers, and on timing
  its lead held in all three. In PrismAudio's study MMAudio scored higher on both counts and on
  both sets, its agreement-with-the-picture score including timing.
- **The challengers are not confirmed by anyone else.** PrismAudio leads in its makers' own table,
  but in AudioMixdown's run it trails both on agreement with the picture (IB 0.155 on sound
  effects), trails MMAudio on every pooled score and HunyuanVideo-Foley on most; ControlFoley
  leads in its makers' table and has no independent run yet. ThinkSound trails both on the
  automatic scores, yet in PrismAudio's study people scored it above both.

**So it is close. The pick for quality and timing on the pool's clips is HunyuanVideo-Foley XXL** —
ahead with people listening in three studies of four and on clips a video model made; **the
runner-up is MMAudio's large model (v2)** — ahead on the automatic timing score on recordings of the
world in every run, a fifth of the size and about eight times as fast.

| | **HunyuanVideo-Foley XXL** (the pick) [^hvf] [^hvf-code] | **MMAudio large 44.1 kHz v2** (runner-up) [^mmaudio] |
|---|---|---|
| Parameters | 5.13B counted from its checkpoint by AudioMixdown (5.31B in PrismAudio's table; 10.3 GB in bf16 agrees with the first); XL 5.9 GB of weights, so about 2.9B — an estimate | 1.03B, by PrismAudio's table |
| Weights | XXL 10.3 GB; Synchformer 0.95 GB; its DAC audio autoencoder 1.5 GB; SigLIP2 1.5 GB and CLAP 0.78 GB fetched from the hub at load — about 15 GB | 4.1 GB (`mmaudio_large_44k_v2.pth`); 44.1 kHz VAE 1.2 GB; Synchformer 0.95 GB; DFN5B CLIP 3.9 GB and BigVGAN v2's vocoder 0.49 GB fetched from the hub at load — about 10.7 GB |
| Peak memory | About 20 GB on the card (12 GB with its offloading); XL 16 GB (8). On a Mac, an MLX port of XXL in 8 bits peaks at 8.6 GB [^hvf-mlx] | "Around 6 GB" in 16 bits |
| Clip length | 1 to 15 s (its own bounds); frames read at 8 fps (SigLIP2) and 25 fps (Synchformer) | Trained on 8 s; longer allowed, though a duration far from it "may result in a lower quality" |
| Output | **48 kHz, one channel**; its muxer writes it as two equal channels in AAC with the `ffmpeg` program, **the video stream copied** | **44.1 kHz, one channel**; its demo writes the clip again with PyAV, **the video re-encoded** to H.264 at 10 Mbit/s — its maker re-encodes because the exact length could not otherwise be kept |
| Speed on a card | 10.63 s for a 9 s clip, feature extraction and loading left out (PrismAudio's table, one card for all, not named; the only card the paper names for inference is an 80 GB A800) — a 24 GB card may be slower | 1.30 s in the same table |
| Mac (MPS) | Its script takes `--device mps` (and picks it unasked). The MLX port's maker measured the upstream PyTorch generator alone at **116 s for an 8 s clip on an M3 Max** (36 GB); the port, 60 s (35 s with its faster sampler) | Its demo picks `mps` where there is no CUDA; its maker has no Mac. Two pull requests for MPS: one (2024-12-31, open) ran on an M4 Max but forced the CPU; one (2026-01, closed unmerged) reported crackling unless the noise is drawn on the CPU, and Synchformer's 3-D convolution unsupported on MPS [^mmaudio-mps]. No timing found |
| Code | Scripts and a `setup.py` (`hunyuanvideo-foley` 1.0.0), **not on PyPI**; pins `numpy==1.26.4`, transformers from a git tag (`v4.49.0-SigLIP-2`), `gradio==3.50.2`, Descript's audiotools from git. Not in diffusers | A `pyproject.toml` (`mmaudio` 1.0.0), **not on PyPI**, installed from its repository; pins `numpy<2.1`, `gradio<6`, and pulls Hydra, TensorBoard, GitPython, OpenCV, `open_clip_torch`. Not in diffusers |
| Weights' format | **Pickles** (`.pth`), loaded with `torch.load(weights_only=False)` and `strict=False` — a file that runs code when it loads. A third party's safetensors conversion exists [^hvf-st] | **Pickles** (`.pth`), loaded with `weights_only=True`; DFN5B a `.bin` pickle; the vocoder a `.pt`. A third party's safetensors conversion of all but the vocoder exists (2024-12-11) [^mmaudio-st] |
| Licence: code and weights | **Tencent Hunyuan Community License** for both: commercial use allowed, but the licence "does not apply in the European Union, United Kingdom and South Korea", and use, display or distribution of the model **or its output** "outside the Territory" is unlicensed; past 100M monthly users a licence must be asked for; its output may not be used to improve another model; an acceptable-use policy (Tencent may change it) | **Code MIT; weights CC BY-NC 4.0** (non-commercial), and its makers "do not guarantee" they suit commercial use; trained on AudioSet, Freesound, VGGSound, AudioCaps and WavCaps, each under its own licence |
| Licence: parts | SigLIP2 (`google/siglip2-base-patch16-512`) Apache-2.0; CLAP (`laion/larger_clap_general`) Apache-2.0; Synchformer MIT; the DAC autoencoder's weights are Tencent's, under its licence [^hvf-parts] | **DFN5B CLIP (`apple/DFN5B-CLIP-ViT-H-14-384`): Apple's research licence — "exclusively for Research Purposes", "non-commercial scientific research … with the sole intent to advance scientific knowledge", a personal licence Apple may revoke** [^dfn5b]; BigVGAN v2 (`nvidia/bigvgan_v2_44khz_128band_512x`) MIT [^bigvgan]; Synchformer MIT; the VAE is in MMAudio's release (CC BY-NC) |

The rest, for the record:

| Model | Licence: code / weights / parts it needs | Size, memory | How it takes the clip | Output | Mac (MPS) |
|---|---|---|---|---|---|
| ControlFoley (Xiaomi, 2026-04; ACM MM 2026) [^v2a-controlfoley] | **Weights CC BY-NC 4.0**; uses MMAudio's VAE and Synchformer files, a LAION CLAP, and **DFN5B (research only)** | 11.3 GB (`.pth`) plus about 5.3 GB of parts and DFN5B's 3.9 GB | Video, words, or a reference recording for the timbre | 44.1 kHz | Not stated; a C++ port (audio.cpp, GGUF) exists |
| ThinkSound, PrismAudio (Alibaba, 2025–26) [^thinksound] | ThinkSound tagged Apache-2.0 on the hub (no licence file in its repository), PrismAudio tagged MIT, **but the README says research and education only, "commercial use is not permitted"**; needs MetaCLIP (CC BY-NC) | ThinkSound 1.3B, 21 GB (light 5.7 GB); PrismAudio 518M, 2.7 GB plus a 2.5 GB VAE (`.ckpt`) | 8 fps and 25 fps, 224 px; about 9 s; a caption required | 44.1 kHz stereo; `ffmpeg` program | Hard-coded `cuda:0` |
| LTX-2.3's foley adapter (Lightricks, 2026) [^ltx-foley] | The LTX-2 Community License (a paid licence from US$10M revenue); gated | A 227 MB adapter (safetensors) on the 22B LTX-2.3 model | Keeps the clip's frames and makes only the sound; trained on about 3.7 s, up to about 7 s | Not stated | Not stated; **no published scores** |
| FoleyCrafter (2024) [^foleycrafter] | Apache-2.0, **but needs Auffusion (CC BY-NC-SA)** | — | Up to 150 frames, 10 s | 16 kHz mono | Hard-coded `cuda` |
| Kling-Foley [^klingfoley] | **Still not released**: a README and a project page, unchanged since 2025-06-26 | | | | |
| FoleyStream (2026-12-08) [^foleystream] | No code or weights linked | | Long clips, streamed | | |
| Others (2026): Woosh, Omni2Sound, AudioX-Turbo; Foley-Omni (MIT weights, but it needs DFN5B and MMAudio's parts) [^v2a-newer] | Non-commercial, or as noted | | | | |

**No open video-to-audio model is free of a licence trap** for a public framework's default catalog:
MMAudio's weights are non-commercial and its CLIP research-only; HunyuanVideo-Foley's licence stops
at the EU, the UK and South Korea, and GPM is published everywhere. **For the owner's own pool the
owner allowed it** (2026-12-11: "since we are not doing commercial, but home use, use the best for
sound for a finished clip").

**Under the engine's rules, neither runs on the Mac as published.** A `pytorch` build is one hub
repository of safetensors, run by a library's or an admitted package's code (D236, D265), or by a
model's code GPM carries (§7 proposes that for RE-USE). Both publish pickles; neither package is on
PyPI or could join the locked set (torch 2.15.0, transformers 5.24.1, numpy 2.5.5) with its pins;
and HunyuanVideo-Foley's code is under Tencent's licence, which a public framework cannot carry.
MMAudio's code is MIT, so GPM could carry its networks with converted weights — but its only
weights are non-commercial and its CLIP research-only, so that is code in GPM's core whose one use
is a non-commercial model: an owner's decision of its own (question 16), not a line item. **A container build (D180) takes either as it
is**, on a rented NVIDIA card: the operator's own image, run isolated, its weights inside it.
Docker on a Mac runs Linux without the Mac's GPU, so a container build there would run on the
processor.

### Hosted APIs that make sound

| API | What | Shape | Length, output | Price | Output's licence |
|---|---|---|---|---|---|
| **ElevenLabs sound effects** [^el-sfx] | Text to sound | `POST /v1/sound-generation`, JSON, answered with the audio; `text`, `duration_seconds`, `prompt_influence`, `loop`, `model_id` (v2 deprecated, removed 2027-03-01; v3) | 0.5–30 s by the API reference (0.1–30 s by its capabilities page), or the model's choice; MP3, Opus, PCM and WAV at several rates (44.1 kHz WAV on the Pro plan and up) | **Two figures disagree**: $0.12 a minute on its API pricing page; 40 credits a second in its docs, a credit's dollar value by plan [^el-pricing] | Commercial use on paid plans; the free plan requires attribution and allows no commercial use [^el-licence] |
| ElevenLabs video to music [^el-v2m] | A clip to music, with effects at the cuts (`add_sfx`) | `POST /v1/music/video-to-music`, multipart | Up to 10 clips, 200 MB, 600 s | Not stated | — |
| **Stability AI, Stable Audio 3 and 2.5** [^stability-api] | Text to audio; audio to audio | `POST /v2beta/audio/stable-audio/text-to-audio`: **a job** (202, then poll); Stable Audio 2.x's path is synchronous | 1–380 s (2.x: 1–190 s); MP3 or WAV, 44.1 kHz stereo; English prompts | **A flat 8 credits a generation, $0.08**, for 3.0 and 2.5 (2.0: 20 credits by default; 1 credit = $0.01) [^stability-pricing]; a failed one is not charged, by its API pages | Commercial use where the output infringes no one's copyright; trained on "fully licensed material" [^stability-faq] |
| **Google Lyria** (Gemini API) [^lyria] | Music: its guide describes music alone, and points to speech elsewhere | `generateContent` on the Gemini API (the pool's `gemini-api` engine speaks it); also Vertex AI's `lyria-002` | `lyria-3-clip-preview` always 30 s; `lyria-3.5` a song of a couple of minutes; MP3 (WAV on 3.5), 44.1 kHz stereo; every output carries a SynthID watermark | $0.04 (Clip) or $0.08 (3.5), priced "per song" [^gemini-pricing] | Not stated on the pages read |
| Gemini Omni Flash (the pool's hosted video, D340) [^omni] | Draws a clip with its own sound; **does not add sound to a given clip** ("any audio in a reference video is ignored"; audio input unsupported) | — | 3–15 s | about $0.07 a second at 720p | — |
| OpenAI [^openai-audio] | **Speech only**: no effects or music API; Sora 2 and Sora 2 Pro, which drew clips with sound, were shut down on 2026-09-24 | | | | |
| Resellers (fal.ai) [^fal] | MMAudio v2 ($0.001 a second); Mirelo SFX 2.0, video to sound ($0.015 a second; $0.010 on offer until 2026-12-13) | Another key, another shape | | | MMAudio's weights are non-commercial whoever runs them |

### (c) A recording made better

None of these is in diffusers or transformers as a ready pipeline; each is its own package or
repository.

| Model | Licence: code / weights | Size | Package | Rates, length | Speed, where it runs |
|---|---|---|---|---|---|
| **NVIDIA NemotronLabs RE-USE** (2026-10-22) [^reuse] | Weights **OpenMDW-1.1, "ready for commercial use"** (its research version is non-commercial) | **9.6M parameters, 38.6 MB, safetensors on the hub** | None on PyPI: its code is the hub repository's own scripts, which need `mamba-ssm` (CUDA kernels) | Any of 8–48 kHz in and out, mono; trained on clips under 10 s, a script in chunks for longer | **NVIDIA (Ampere) on Linux**, by its card |
| **DeepFilterNet 3** [^dfn] | Code **and weights MIT or Apache-2.0** | About 2.1M parameters; **weights a zip in its GitHub repository, loaded with `torch.load` (a pickle)**; no hub repository of its makers | `deepfilternet` 0.5.6 (2023-08) and a Rust wheel for its features; pins `numpy<2`; its import of `torchaudio.backend` breaks on newer torchaudio | 48 kHz | Real time on one CPU thread (0.19 of real time on a laptop i5) |
| **ClearerVoice-Studio** — MossFormer2_SE_48K, FRCRN (Alibaba) [^clearvoice] | Code and weights **Apache-2.0** | 222 MB; 161 MB — **a `.pt` checkpoint (a pickle)**, not safetensors | `clearvoice` 0.1.2 (2025-07); pins older librosa and soundfile and `numpy<2`, adds OpenCV and more | 48 kHz or 16 kHz; also a 48 kHz speech super-resolution model | Not reported |
| SpeechBrain MetricGAN+ [^speechbrain] | Apache-2.0 / Apache-2.0 | 7.6 MB | `speechbrain` 1.1.2 (2026-10), maintained | **16 kHz** only | — |
| Sidon v0.1 (speech restoration) [^sidon] | MIT / MIT (its dialogue variants non-commercial) | About 1 GB (w2v-BERT 2.0 plus a 210 MB decoder) | None on PyPI | Output rate not stated | "Up to 500× real time" on one GPU |
| Resemble Enhance [^resemble] | MIT / MIT | 713 MB | Pins torch 2.1.1, DeepSpeed, Gradio | 44.1 kHz | Quiet since 2024-12 |
| VoiceFixer [^voicefixer] | Code MIT; weights' licence not stated | — | Pulls Streamlit, GitPython | 44.1 kHz out | — |
| Meta Denoiser; NVIDIA NeMo's enhancement models [^denoiser] | **Non-commercial** (CC BY-NC; CC BY-NC-SA) | | | | Denoiser archived |
| **Separation** — Demucs 4 [^demucs]; Open-Unmix [^openunmix]; SAM Audio (Meta, 2025-12) [^samaudio] | Demucs: code MIT, **weights' licence "not clear"** by its maintainer; Open-Unmix's default model **CC BY-NC-SA** (its older `umxhq` MIT, its speech model `umxse` unstated); SAM Audio a **custom licence** (commercial use not excluded; field-of-use bans, indemnity), gated | Demucs 3–7 GB on a card; SAM Audio 5–15 GB | `demucs` 4.1.0 (2026-07); SAM Audio from its repository only | 44.1 kHz stereo music stems; SAM Audio prompted by text | Demucs on a CPU at about 1.5× the track's length |
| **Wider frequencies** — AudioSR [^audiosr]; AP-BWE [^apbwe] | AudioSR: code MIT, weights Apache-2.0; AP-BWE: MIT / MIT | AudioSR 6.2 GB; AP-BWE small | AudioSR pins transformers 4.30 and `numpy<=1.23.5`; AP-BWE a requirements file | Any rate → 48 kHz | AP-BWE 18× real time on a CPU |

Hosted [^el-iso] [^adobe] [^auphonic] [^cleanvoice]:

- **ElevenLabs Voice Isolator**: `POST /v1/audio-isolation`, multipart; files up to 500 MB and an
  hour, audio or video; "1000 characters for every minute" of audio, $0.12 a minute on its API
  pricing page; not meant for music.
- **Adobe Podcast's Enhance Speech has no public API** (an Adobe reply of 2025-02; nothing newer).
- Auphonic (an API on every plan, noise and echo reduction among its steps) and Cleanvoice (REST,
  about $0.90–2.20 an hour) are services for whole productions; Dolby's media enhancement API's
  status in 2026 is unclear.

### What this means

- **(a) is nearly free to build**: Stable Audio Open 1.0's pipeline and every class it names are in
  the engine's library; the pool needs a kind, a path and a task. Its licence is the catch — fine
  for an operator under a million dollars a year who accepts it, wrong as a framework's default.
- **(b) has no clean model for a framework's default.** Every open model is non-commercial,
  research-only or excludes the EU; no first-party hosted API adds sound to a given clip. GPM ships
  none; the owner's pool runs HunyuanVideo-Foley XXL in a container on a rented NVIDIA card
  (D348, D357). A first answer, for any pool, is built from (a): a description of the clip,
  a sound from words, put beside the frames — fitting in mood, not in timing.
- **(c) has clean, tiny models, but none meets the engine's rules as published.** A build is one hub
  repository of safetensors, pinned, run by a library's or an admitted package's code, never the
  repository's (D236, D265). DeepFilterNet's and ClearerVoice's weights are pickles outside the hub;
  RE-USE's are safetensors on the hub, but its code is the repository's scripts and needs CUDA
  kernels.

## Design (proposed)

### 1. What to build first

| Part | What the pool gains | Clean licence available | In the engine's library | Mac | Effort | Recommendation |
|---|---|---|---|---|---|---|
| (a) Sound from words | A kind, a path, a task | Only MOSS-SoundEffect (own package); in-library ones are Community License | **Yes** (Stable Audio Open 1.0) | Likely (1.2B parameters) | Smallest: a synchronous request like speech's | **First** |
| (c) A recording made better | A kind, a path, a task with its model's code | **Yes**: RE-USE, DeepFilterNet 3, ClearerVoice | No; and **none meets the build rules as published** (pickled weights off the hub, or code only in scripts) | DeepFilterNet runs on a CPU; RE-USE needs CUDA kernels as published | A model's code carried or a package admitted, and weights in a hub repository of safetensors (§7) | **Second** |
| (b) Sound for a clip | A job input; decoding the clip; putting sound beside its frames | **No** — the owner's pool uses the best regardless (D348) | No | **No**: neither leading model runs on the Mac under the engine's rules; a rented NVIDIA card, in a container | Largest: a model in a container, a clip decoded in a fence | **Third**: first as (a) plus an SDK helper, then HunyuanVideo-Foley XXL in a container on a rented card (D357) |

What it gives up: (b) — the case the owner raised on hearing that only video models make sound —
waits; and the first sound model a pool runs is under a revenue-capped licence unless the operator
chooses otherwise.

### 2. (a) The kind, the path and the request

**A new kind, `sound`**: non-speech sound made from words. Kinds are the router's words for what a
request asks (D142); `speech` stays text spoken in a voice. A build of a sound model serves `sound`
only — not `predict`, as a speech build serves only the speech path (D268), so its bounds are held
on one path — and since no pipeline that speaks is admitted to its task (§3), a sound request never
reaches a voice model.

**The path**: `POST /v1/audio/generations` (and `/w/<name>/…`), the pool's own — OpenAI has no
sound-effects path. The name follows `/v1/images/generations`, beside OpenAI's other `/v1/audio/…`
paths, so an app writer guesses it.

| Option | Gives | Gives up |
|---|---|---|
| **`/v1/audio/generations`** (recommended) | Read as images' twin; under `/v1/audio/` | If OpenAI later defines the same path differently, the pool's and OpenAI's would clash, and a hosted `openai-api` build could not serve it as OpenAI meant |
| `/v1/audio/sounds` | Clearly the pool's own | A path no app writer would guess |
| `/v1/predict` only | No new path | Not the request an app writer looks for; no hosted API could serve it |

**Synchronous, answered with the sound's own bytes**, as speech is (D269): the request waits, and
the answer is the file, typed by its format. A sound of up to 30 s takes seconds on a card and, on a
Mac, probably under a minute (unmeasured) — as a picture takes today on the same request path. A
job, like video, is not proposed: it adds a store and a fetch for something that comes back in
seconds.

The request, JSON:

| Field | Meaning | Bounds |
|---|---|---|
| `model` | A build that serves `sound` | — |
| `prompt` | What to hear, in words | 1 to 2,000 characters (Stable Audio Open's text encoder reads English) |
| `seconds` | The length | A number from 0.5 to `sounds.max_seconds`; left out, `sounds.default_seconds` (proposed 10) |
| `response_format` | `wav` (default), `flac`, `mp3`, `opus` | Speech's formats (D269), written in the sound's own channels (§3); no FFmpeg |
| `seed` | The same seed, build and machine give the same sound | 0 to 2³¹−1, as speech's |
| `negative_prompt`, `steps`, `guidance` | As a picture's (D326, D327): a build's catalog entry may state its steps | Refused by name where the build takes none |

**`sounds.max_seconds`**, the operator's, proposed 30 by default; the model's own limit still holds
on its engine (Stable Audio Open: 47 s) and a longer request is refused there by name, as S27's
track is. One sound a request (`n` over 1 refused, as D228). The answer says what was made in
headers: `X-GPM-Seconds`, `X-GPM-Sample-Rate`, and `X-GPM-Seed` where the app sent none, so a sound
it liked can be asked again. A field only one hosted API takes (ElevenLabs' `loop`) is added with
that engine, if it is built (§5).

**Size**: 30 s of 44.1 kHz stereo 16-bit WAV is about 5.3 MB — well inside an answer.

### 3. (a) The engine: a `text-to-audio` task

- **Its pipelines are named on the task, each a decision — a departure from D236 (1)**, which
  admits a task's whole registry (`text-to-image` takes all 56 of diffusers' picture pipelines with
  no list kept by hand, as the owner asked). The text-to-audio registry holds
  `LongCatAudioDiTPipeline`, which speaks: taken whole, a `sound` build could say any words, with no
  watermark (D266) and outside the voice rules. So the task names its pipelines as `text-to-video`
  does (D262), and `tools/pytorch-classes` records the registry beside it so a test fails when a
  new library version adds one, for a decision. First: **`StableAudioPipeline`**.
  `AudioLDM2Pipeline` is left out (its published weights are non-commercial); `StableAudio3Pipeline` waits until its weights are published
  in the library's format, since a build is a hub repository pinned by revision, never a folder
  converted on a machine. Question 14.
- **Text in only.** The audio-to-audio and inpainting pipelines (Stable Audio 3's) take a recording
  and remake it; they are not admitted to this task. A sound task that took a recording would be a
  way to remake a voice outside the voice rules (§8).
- **Its inputs**, as the engine reads them: `prompt`, `negative_prompt`, `seconds`, `seed`, `steps`,
  `guidance`; outputs the samples and their rate. The pipeline's own length argument
  (`audio_end_in_s` for Stable Audio Open) is set from `seconds`. A step event a line while it runs,
  and stopping at the scheduler's step when the caller goes (D310's way).
- **Memory**: counted as a picture build's is, by its weights and what a run adds beside them,
  measured on its first run. 1.2B parameters in float32 — the precision Stable Audio's docs ask
  for on MPS — is about 5 GB: small beside the Mac's budget.
- **Encoding**: the speech path's writer (D269) **widened to two channels**. Today it writes one:
  its WAV by Python's `wave` module with one channel, its other formats by `soundfile`, and its
  resampler works along the last axis of a one-channel array. Stable Audio Open answers stereo, so
  the writer takes channels as the model gives them and resamples each along time. Opus is written
  at 48 kHz, so a 44.1 kHz sound is resampled for it.
- **Served as**: a `pytorch` build of `text-to-audio` serves `sound` alone, translated from the
  path to the build's own inputs as a picture is (D228).

A catalog entry:

```yaml
- tag: sound-open
  engine: pytorch
  task: text-to-audio
  dtype: float32
  steps: 100
  weights: { hub: stabilityai/stable-audio-open-1.0, revision: <40 hex digits> }
```

The repository is gated: the operator accepts Stability's licence on the hub with the account whose
token the agent reads (D307). GPM's documentation names the model with its licence beside it and
never as a default; GPM ships no catalog that includes it.

### 4. (a) Which model, where

| Where | Model | Licence | Fit |
|---|---|---|---|
| **The Mac** | **Stable Audio Open 1.0** | Community License (under US$1M revenue) | In the library; about 5 GB; the Mac test (question 4) |
| Rented NVIDIA | The same; later **MOSS-SoundEffect v2.0** as an admitted package (D265's way) or a container build (D180) | Apache-2.0 | 11.2 GB; its package pins its own torch and uses Triton, so the locked set may not take it |
| Hosted | ElevenLabs, or Stable Audio 3 through Stability's API (§5) | The output's, on a paid plan | A key and a price |

### 5. (a) Hosted sound

No hosted API the pool speaks today makes sound effects: OpenAI makes none, and Google describes
Lyria for music alone. Three choices, none needed for the first build:

| Option | Gives | Gives up |
|---|---|---|
| **ElevenLabs**, a new hosted engine (`elevenlabs-api`) translating the path to `/v1/sound-generation` (recommended, later) | Synchronous, as the path is; 0.5–30 s; the same engine would serve (c)'s Voice Isolator | A third API format to keep; its price per second is the operator's to type — its two published figures disagree, and a credit's value is by plan |
| Stability's API | A flat $0.08 a sound, known before it is sent; up to 380 s | Its current path is a job polled for its result: the router would hold the request open while it polls, or the path would need a job form |
| **Lyria on the `gemini-api` engine** | An engine the pool has; $0.04 a 30 s clip | Music only; always 30 s; a SynthID mark on everything |

A hosted sound is held at its worst case before it goes — `seconds` × the per-second price, or the
price a call — and charged that, as speech is (D225), within the hosted budget.

### 6. (b) Sound for a finished clip

**First, without a video-to-audio model.** Everything is already in reach of an app:

```
 clip (from the pool or anywhere)
   ├─► frames  ── the SDK's video_frames (D250) ──► a chat model with pictures: "describe the sound of this scene in one line"
   │                                               └─► POST /v1/audio/generations {prompt, seconds = clip's length}
   └─► the clip's frames, untouched, + that sound ──► put together on the app's machine (gpm-client[video], PyAV)
```

- **An SDK helper**, `add_sound(clip, sound_model, describe_model=…, prompt=None)`: frames read by
  the SDK's existing decoder, a prompt written by a chat model (or the app's own), a sound of the
  clip's length, and the clip written again in its own container with **its video stream copied,
  never decoded or encoded**, and the sound encoded by FFmpeg's own encoders — AAC in MP4 or MOV,
  Opus in WebM or Matroska, the only containers the SDK's reader takes (D250) — no x264, no GPL part
  used, though PyAV's wheel carries them (D250, D264). It runs on the app's machine, from the
  optional `video` extra. The pool sees two ordinary requests.
- **What it gives up**: the sound fits the scene's mood, **not its timing** — a door slam will not
  land on the frame the door shuts. Ambience, weather, crowds and music-like cues work; footsteps
  and impacts do not. That is what a video-to-audio model is for.

The helper stays after a model comes: it is what a pool with no video-to-audio build, or an app
with a clip the pool did not make, can use.

**Then, a video-to-audio model as a job** — any model, the operator's choice; for the owner's pool,
**HunyuanVideo-Foley XXL** (the research above; question 16). *Pool side built (2026-12-12, stage 5,
against fakes): `source_video` (D354) and a container build serving a clip
(D355), as below; the owner answered questions 16, 17 (no country filter: the
`never_rent_in` filter below is not built) and 19, and 9 again. The source's own bound is
`videos.foley.max_seconds` and `max_mb` (with 16 MB); a build's own `max_seconds` from its entry is not
read — the model's bound is held inside its container. The owner's image (question 18) is still open.* The pool gains it as an input on its
existing video jobs, not a new path:

- `POST /v1/videos` with **`source_video`: the id of a finished job of the same app key**, a
  `prompt` (optional, as the model allows), and `model` a video-to-audio build. The answer is a job;
  its content is the same clip with the sound in it — the job paths, the sealed store and its 24
  hours (D256 to D259) unchanged. A job id spares the app sending the clip back (a clip of tens of
  megabytes can pass `pool.max_request_mb`), and what the pool needs to know of the clip it already
  knows from the source job's row: its format (`media_type`) and the length it asked for — none
  read from the clip. The length asked is not always the length made (a hosted API's clip, D340),
  so the model's own bound is checked again in the container.
- **The clip is still anyone's bytes.** A job's clip may have been made by a hosted API (D340), or
  encoded on a rented machine, a third party's; and D258's seal is to a public key kept in the job's
  row, so it keeps the clip secret but does not prove who wrote it. So the source clip is decoded as
  an uploaded one would be, never in the pool's own processes: **inside a container build** (D180),
  which reads it in its own isolated process and hands back the finished clip, its sound put in by
  the container — the first way, since neither leading model runs on the Mac under the engine's
  rules (above) — **or, for a `pytorch` build later, in D334's fenced child**, which is built on
  macOS only. An uploaded clip is then the same work, later.
- **A container build for a clip** (question 19): its catalog entry says `task: video-to-audio` and
  `serves: [video]`; the job runner sends its `POST /v1/predict` the source clip as base64 with its
  format, and `prompt`, `seed` and `steps` where given; it answers with the finished clip as
  base64. The runner checks only what it can without parsing: the answer is a clip within
  `videos.foley.max_mb` whose first bytes are the source's container format (MP4 for MP4, WebM for
  WebM); it seals it as any clip (D258). This **amends D178 and D180**, whose container builds serve
  `predict` alone. Rented as any container build: its image by digest from a registry the pool
  checks (D331), a private image's login kept by the pool (D183), and D315's shared lease rents a
  machine when a job for it queues and no machine serves it — where every machine it could rent
  takes what the job carries (D326), so `source_video` joins what D326 matches.
- **What the pool cannot check**: that the clip that comes back has the source's frames, length
  and frame rate. The container is the operator's image; a wrong clip is the operator's model's
  error, as a wrong picture is. The pool's own processes never decode it — it is sealed and handed
  to the app as bytes, as every clip is.
- **The video stream copied, never re-encoded**, is asked of the image (HunyuanVideo-Foley's own
  muxer copies it; MMAudio's demo re-encodes to H.264, so an MMAudio image would mux as
  HunyuanVideo-Foley's does). The sound is in the clip's own codec family — AAC in an MP4, Opus in a
  WebM (D297) — in the channels the image writes.
- **It amends D258.** The router opens the source clip with the key the request presents and keeps
  it in the new job's row while the job may run, as a job's picture and track are kept (D257 (1),
  D337) — so a clip sealed to its app is readable by the operator again for that time. Question 9.
- **Bounds**: the source clip's length at most the build's own `max_seconds` from its catalog entry
  (HunyuanVideo-Foley: 1 to 15 s; MMAudio: trained on 8 s) and the operator's
  `videos.foley.max_seconds` (proposed 15); its size at most 16 MB (D334's bound for a clip read);
  the clip back at most `videos.foley.max_mb` (proposed 32).
- **The app chains** the clip and its sound, as S27's speech and clip are chained (D337): no job
  runs a second model on its own.
- **Time and money**: the model ran about 10 s for a 9 s clip on its paper's card, features and
  loading left out (above) — unmeasured on a 24 GB card; a rented machine's start is the image's
  pull — about 15 GB of weights plus PyTorch's CUDA libraries, so minutes (the rented VACE check's
  29 GB of weights took about six, STATUS, 2026-12-09). A 24 GB card holds XXL (about 20 GB); XL
  needs 16 GB by its README, so a 16 GB card leaves it no margin.

**What GPM ships and what the owner keeps.** GPM's code takes any video-to-audio model in a
container that keeps this contract; its specification, examples and catalogs name none as a default
and ship no image. The owner's image — HunyuanVideo-Foley's code at a pinned commit, its weights
from `tencent/HunyuanVideo-Foley` at a pinned revision (question 18) — is kept in the owner's
private registry; its digest and catalog entry live only in the owner's own `pool.yaml`;
documentation that names them goes under `docs/adopters/`. The pool does not police an operator's licences.

**HunyuanVideo-Foley's territory** (question 17): its licence's territory is the world but the EU,
the UK and South Korea, and use or display of the model or its output outside that territory — in
those three — is unlicensed; a rented machine there would run it there. **No country filter is
built** (the owner, 2026-12-12: "no need, since we run locally outside of countries that are not
allowed"; D357): GPM's rented search stays without a country, and a model's licence is the
operator's to respect.

**Later, on the Mac**: a `pytorch` task `video-to-audio`, its clip read in D334's fence. MMAudio is
the one whose code a public framework may carry (MIT) — but whose only weights are non-commercial
(question 16); its weights would be safetensors in one hub repository the operator converts and
keeps privately: a third party's conversion exists, but Apple's licence for DFN5B is personal and
non-transferable, so re-hosted DFN5B weights are doubtful; and the vocoder is not converted.
HunyuanVideo-Foley's MLX port runs XXL in 8 bits on an M3 Max in 60 s for an 8 s clip, but the pool
has no MLX engine for it.

### 7. (c) A recording made better

**A new kind, `enhance`, on its own path: `POST /v1/audio/enhancements`** (and `/w/<name>/…`),
`multipart/form-data` as transcription is: `file`, `model`, `response_format`. Synchronous; the
answer is the recording's own bytes, cleaner.

| Option | Gives | Gives up |
|---|---|---|
| **Its own kind and path** (recommended) | One meaning a path; any client sends a file and gets one; builds of it serve nothing else | One more path |
| An option on transcription (`enhance: true`) | One call to clean and transcribe | Two builds in one request — the chain S27 declined (D337); and nothing to hand back the cleaned recording |
| An option on voice registration | A cleaner voice | Ties enhancement to voices; a cleaned sample hides what was recorded (§8) |

- **The recording**: WAV, FLAC or MP3 by its first bytes, read from its header and never decoded in
  the router (the header reader of voices and speech tracks, D253, D337); 8 to 48 kHz; one or two
  channels; at least 0.5 s and at most `enhancements.max_seconds` (proposed 120). A minute of
  48 kHz, 16-bit WAV is 5.76 MB in one channel, so 120 s is about 11.5 MB — within
  `pool.max_request_mb`'s 24, which itself holds about four minutes of one channel or two of two. A
  link or a video file is refused.
- **What comes back**: the same length, **one channel** — the models found are all one-channel, so
  a two-channel recording is mixed down first, said in `X-GPM-Channels` — at the model's own rate
  (RE-USE answers at the rate sent; DeepFilterNet 3 at 48 kHz); `response_format` `wav` (default),
  `flac`, `mp3` or `opus`, written as speech's is, so the answer is no larger than the recording at
  48 kHz. Kept nowhere: not cached (as an inline voice sample is not, D319).
- **The engine**: a task, `enhance-audio`. **Its builds keep the engine's rules**: one hub
  repository of safetensors pinned by revision, run by a library's or an admitted package's code,
  never code from the repository (D236, D265). **No candidate meets them as published**:
  DeepFilterNet 3's weights are a zip in its GitHub repository, loaded with `torch.load` (a pickle),
  and ClearerVoice's are a `.pt` pickle; RE-USE's are safetensors on the hub, but its code is the
  repository's own scripts and needs `mamba-ssm`'s CUDA kernels. A recording longer than the model's
  window is run in chunks that overlap, by the server.
- **Which first, and how**:

  | Option | Gives | Gives up |
  |---|---|---|
  | **RE-USE, its small network's code carried by GPM** in the engine, as GPM carries its own 8-bit code (D292) (recommended, if it runs) | Weights already safetensors on the hub; commercial use; any rate 8–48 kHz; the best scores among those found, by its makers' table | Mamba's scan must run in plain PyTorch on MPS and CPU, unproven; else NVIDIA only, with `mamba-ssm` weighed for the CUDA sets; the scripts' own licence to read |
  | DeepFilterNet 3, its weights converted to safetensors in a hub repository | MIT or Apache allow it; real time on one CPU thread; 48 kHz | Someone publishes the converted weights — the operator, or GPM under an account of its own; its package pins `numpy<2` and a removed torchaudio module, and its features are made by a Rust wheel, so its code may have to be carried too |
  | The hosted Voice Isolator (§5's engine) | No model to admit | A paid API; the recording leaves for a third party |

  A first stage checks, on a CPU, whether RE-USE's network runs in plain PyTorch (38.6 MB of
  weights). Question 11. **Checked and built** (2026-12-12, D360): its code is OpenMDW-1.1;
  GPM carries the network as its own code, its scan written step by step in plain PyTorch, within
  4×10⁻⁶ of NVIDIA's own classes on its published weights; its repository is a build as published
  (its scripts beside the weights are never fetched, D359). On an M-series Mac's GPU it
  takes about 4 s a second of 16 kHz speech and 13 s a second at 48 kHz (the figures are in
  D360), so within the 600 s deadline it cleans about two minutes at 16 kHz, a longer one
  refused before it starts; a window holds at most 80,000 samples, so its working memory stays near
  2.4 GB at any rate.
- **Separation** (a voice pulled out of music) and **wider frequencies** are the same path with
  other models, later: Demucs's weights have no clear licence and SAM Audio's licence is custom and
  gated; AP-BWE (MIT) is the clean one for frequencies.
- **Hosted**: ElevenLabs' Voice Isolator, by the same engine as §5's, priced per minute.
- **The app chains** a cleaning and a transcription: two requests; the SDK may offer a helper.

### 8. Safety: voices, copyright, marks

- **No voice is cloned or remade through these paths.** (a)'s task takes text only: no pipeline
  that takes a recording, and none that speaks, is admitted to it (§3). (c) changes no words and
  makes no new speech, but a generative restorer (Sidon, Resemble Enhance) re-synthesises the voice,
  and separation pulls one person's voice out of someone else's recording — the raw material for a
  clone. So:
  - **(c) is never a way around the voice rules.** A recording it cleaned is, to the pool, any
    recording: registering it as a voice or sending it as a sample passes D253's and D319's checks —
    the operator's switch, the app's attestation of consent, the daily cap — exactly as the raw one
    would. (c) never registers a voice, never speaks, and keeps nothing.
  - **Separation is not in the first build**: it is the step that turns a film's soundtrack into a
    voice sample, and its clean models are few.
  - **No attestation for cleaning a recording**, proposed: it makes no one say anything new, and
    attesting each noisy voice note would be friction for nothing. **But a switch, off by default**,
    `enhancements.enabled` (and `shared` for the shared workload's keys): (c) hands anyone's
    recording to libsndfile in the `pytorch` engine's process, which today is reached only behind
    the voice and speech-track switches, both off by default (D253, D319, D337). Transcription takes
    anyone's recording too, but decodes it in vLLM's or whisper.cpp's process. Question 12.
  - **A restorer that re-synthesises speech** (Sidon, Resemble Enhance, VoiceFixer) makes new audio
    in a person's voice; a model that only takes noise out of the samples does not. A build of a
    re-synthesising model marks its output with D266's watermark, as speech the pool made is; each
    model's admission decides which it is. Question 15.
- **Music and copyright.** Stable Audio Open was trained on Creative Commons recordings (Freesound
  and the Free Music Archive), by its card; Stability says its API's models were trained on "fully
  licensed material". The pool cannot judge whether a made sound resembles a work; the prompt is the app's, the
  model and its licence the operator's. No filter is proposed.
- **No mark on made sound**, proposed: D266 marks speech, the thing a person could be fooled by; the
  owner declined a mark on a talking clip's sound (S27, question 6); AudioSeal's detector is made
  for speech, and how it holds on effects is unknown. Lyria marks its own (SynthID).
- **Nothing reaches the router's request path that is slow**: every sound and cleaning is a request
  to a build, as pictures and speech are.

### 9. Tests, with no GPU and no cloud account

- **(a)**: the router's reading of `/v1/audio/generations` — each field's bounds and refusal by name
  (`seconds` 0 and past the bound; a 2,001-character prompt; `n` 2; a speech model named →
  `kind_not_served`; a sound model on `/v1/audio/speech` → `kind_not_served`); a fake `pytorch`
  engine answering samples, encoded in each format at the right rate and length; the seed sent and
  said back; a hosted fake held at `seconds` × price and charged it; a stopped request stopping the
  fake pipeline; a two-channel sound written in each format; the same build refused on
  `/v1/predict`. On the CPU, `StableAudioPipeline`'s own classes with tiny random weights make a WAV
  through the server's own code, as D297's stock check did.
- **(b)**: the SDK helper against a fake pool and small clips made in the test, MP4 and WebM: the
  video stream's packets byte-for-byte the same, the sound the clip's length in the container's own
  codec, the prompt from the fake chat model; another container refused. The video-to-audio model
  as a job: build stage 5's tests.
- **(c)**: the header reader's bounds; the switch off → refused by name; a two-channel recording
  mixed to one; a fake model answering a known transform; chunks overlapping and joined at the right
  length; a re-synthesising fake build's output marked, a denoising one's not; nothing cached; a
  voice registered from a cleaned recording asking consent as any.

## What it gives up

- **The default sound model is the operator's choice** under a revenue-capped licence; GPM ships
  none.
- **Sound for a clip fits its mood, not its timing**, from the SDK helper; timing needs a
  video-to-audio model — in the owner's pool HunyuanVideo-Foley XXL on a rented card (stage 5),
  which no Mac runs under the engine's rules; an uploaded clip waits for D334's Linux fence.
- **Hosted sound needs a third API format**, ElevenLabs', or stays off.
- **Cleaning a recording needs a model's code carried by GPM or a package admitted**, and weights
  that meet the engine's rules — none of the clean candidates does as published.
- **Cleaning sits behind a switch off by default**, though it makes no voice: an operator must turn
  it on before any app can use it.
- **The sound task keeps a list of its pipelines**, unlike the picture task (D236): a new audio
  pipeline in the library waits for a decision.
- **One more kind each** for (a) and (c), and two paths of the pool's own.
- **No separation** of a voice from music in the first build.
- **The video-to-audio model needs a container on a rented card** (a fence on Linux for a `pytorch`
  one later), a container build that serves a clip (amending D178 and D180), and amends D258: its
  source clip is readable by the operator while its job may run. No country filter guards where it
  is rented (D357).

## Unverified

- Stable Audio Open 1.0 on MPS at all, its peak and its time for 10 s. (Its files' exact classes
  were read on 2026-12-12: D356. HunyuanVideo-Foley's channels and parameter count, and
  MMAudio's parts' licences, listed here before, are settled in §(b)'s tables.)
- Whether `StableAudio3Pipeline` loads the small effects checkpoint, and whether diffusers-format
  weights will be published.
- MOSS-SoundEffect's channels, its behaviour on MPS, and whether its package can join a locked set.
- The licence text of the Gemma terms on Stable Audio 3's text encoder, read only from the hub's
  gate.
- ElevenLabs' current price (a minute's $0.12 or 40 credits a second) and a credit's value by plan;
  whether v3 costs as v2; the price and stage of its video-to-music path.
- Lyria's and Omni's output licence; `lyria-3.5`'s longest song.
- DeepFilterNet's package with numpy 2.5 and torchaudio 2.11; whether RE-USE's Mamba network runs
  in plain PyTorch on a CPU or MPS, without `mamba-ssm`'s kernels; the licence of RE-USE's scripts
  (OpenMDW names the weights); whether RE-USE is a re-synthesising model or only takes noise out
  (§8); Sidon's output rate; any enhancement model's speed on MPS.
- The licences of VoiceFixer's and Open-Unmix `umxse`'s weights.
- Stability's own figure for a failed generation (read on its API pages, not its pricing page).
- That AudioSeal's detector reads a mark on non-speech sound (only relevant if question 7 is yes).
- How long a 30 s sound takes on the Mac (§2's "under a minute" is a guess).

## Open questions for the owner

1. **Build order: (a) sound from words first, then (c) cleaning a recording, then (b) sound for a
   clip** — (b) first as an SDK helper on top of (a), then a video-to-audio model? *yes / another
   order* — **recommended: yes** (§1). **Answer (owner, 2026-12-11): yes; and for (b), home use: use the best model whatever its licence (non-commercial allowed in the owner's pool).**
2. **The kind and path**: kind `sound`, `POST /v1/audio/generations`, synchronous, answered with
   the sound's bytes? *yes / `/v1/audio/sounds` / predict only* — **recommended: yes** (§2). **Answer (owner, 2026-12-11): yes.**
3. **Length**: `sounds.max_seconds` 30 by default (the operator's; the model's own limit still
   holds), `seconds` 10 when unsaid? *yes / other numbers* — **recommended: yes** (§2). **Answer (owner, 2026-12-11): yes.**
4. **The first model and the Mac test**: Stable Audio Open 1.0 (about 5 GB, under Stability's
   Community License — free under US$1M revenue, registration and "Powered by Stability AI" for
   commercial use, gated), one 10 s sound through the pool, named in the documentation with its
   licence and never shipped as a default? *yes / no* — **recommended: yes** (§3, §4). **Answer (owner, 2026-12-11): yes.**
5. **MOSS-SoundEffect v2.0** (Apache-2.0, its own package, CUDA-minded) as the licence-clean model,
   rented first? *later / never* — **recommended: later** (§4). **Answer (owner, 2026-12-11): yes.**
6. **Hosted sound**: *none now / ElevenLabs as a new engine / Stability's API / Lyria for music
   cues on the Gemini engine* — **recommended: none now; ElevenLabs later**, serving (c)'s Voice
   Isolator too (§5). **Answer (owner, 2026-12-11): yes.**
7. **No mark on made sound** (D266 stays speech's)? *yes / mark it* — **recommended: yes** (§8). **Answer (owner, 2026-12-11): yes.**
8. **Text in only for (a)**: no pipeline that takes a recording (Stable Audio 3's audio-to-audio and
   inpainting) on the sound task? *yes / no* — **recommended: yes** (§3, §8). **Answer (owner, 2026-12-11): yes.**
9. **(b) first as the SDK helper** (frames described by a chat model, a sound from words, the clip
   written again with its video copied, on the app's machine) — and, when a model is built,
   `source_video` naming the app's own finished job, decoded only in D334's fence or inside a
   container, and kept readable in the new job's row while it may run (amending D258)? *yes / no* —
   **recommended: yes** (§6). **Answer (owner, 2026-12-11): yes; and for (b), home use: use the best model whatever its licence (non-commercial allowed in the owner's pool).**
10. **(c) its own kind and path**: kind `enhance`, `POST /v1/audio/enhancements`, a form as
    transcription's, synchronous, recordings up to 120 s, answered in one channel? *yes / an option
    on transcription / other bounds* — **recommended: yes** (§7). **Answer (owner, 2026-12-11): yes.**
11. **(c)'s first model**: RE-USE, its weights as published and its small network's code carried by
    GPM, if a first check finds it runs in plain PyTorch on a CPU and the Mac; else DeepFilterNet 3
    with its weights converted to safetensors in a hub repository (published by whom?); or the
    hosted Voice Isolator first? *RE-USE / DeepFilterNet 3 / hosted* — **recommended: RE-USE,
    checked first** (§7). **Answer (owner, 2026-12-11): yes.**
12. **(c)'s rules**: no attestation; a switch off by default (`enhancements.enabled`), since it
    exposes the engine's audio decoder to any key; it keeps nothing and makes no voice; a cleaned
    recording meets D253's and D319's checks as any; no separation in the first build? *yes / no
    switch / allow separation* — **recommended: yes** (§8). **Answer (owner, 2026-12-11): yes.**
13. **The app chains** cleaning and transcription (no `enhance` option on transcription), with an
    SDK helper? *yes / no* — **recommended: yes** (§7). **Answer (owner, 2026-12-11): yes.**
14. **The sound task names its pipelines**, each a decision, departing from D236 (1)'s "a task's
    pipelines are the ones its library registers", because diffusers' text-to-audio registry holds
    a speech model (`LongCatAudioDiTPipeline`)? *yes / the whole registry but that one / the whole
    registry* — **recommended: yes** (§3). **Answer (owner, 2026-12-11): yes.**
15. **A re-synthesising restorer's output carries D266's mark**, a denoiser's not, decided at each
    model's admission? *yes / mark every cleaned recording / mark none* — **recommended: yes**
    (§8). **Answer (owner, 2026-12-11): yes.**
16. **(b)'s model in the owner's pool: HunyuanVideo-Foley XXL in a container build on a rented
    NVIDIA card** (a 24 GB card; about 10 s of a paper's card for a 9 s clip, features and loading
    left out, unmeasured on a 24 GB card; plus minutes for the machine to start) — preferred by
    people listening in three studies of four and best on clips a video model made — rather than
    **MMAudio's large model on the Mac** (a fifth of the size, about eight times as fast, best on
    the automatic timing score on recordings of the world, no rent; but GPM's engine would carry
    its network code, whose only weights are non-commercial — model-specific code in the generic
    core for a non-commercial model — its weights converted to safetensors by the operator, and its
    CLIP, DFN5B, licensed for research only, narrower than non-commercial)? *HunyuanVideo-Foley
    rented / MMAudio on the Mac / both, MMAudio for drafts* — **recommended: HunyuanVideo-Foley
    rented**; MMAudio's code in GPM only on a decision of its own, if sound without renting is
    wanted (§6). **Answer (owner, 2026-12-12): "on rented - Hunyuan"** — HunyuanVideo-Foley XXL on a
    rented NVIDIA card; MMAudio on the Mac not chosen (D357).
17. **HunyuanVideo-Foley's territory**: its licence "does not apply in the European Union, United
    Kingdom and South Korea", and use or display of the model or its output outside its territory is
    unlicensed; a rented machine there would run it there, and the owner's own use must be outside
    them too. GPM's rented search has no country filter. *A generic filter, a build's
    `never_rent_in: [country codes]`, an offer whose country is unknown refused for that build / no
    filter, the owner's risk / no unattended rent for it at all* — **recommended: the generic
    filter**, decided and built in (b)'s stage before any rent for the build that the owner does not
    watch; until then, live checks only (§6). **Answer (owner, 2026-12-12): "no need, since we run
    locally outside of countries that are not allowed"** — no country filter is built
    (D357).
18. **The owner's image**: GPM ships no image or Dockerfile naming a model. Built from Tencent's
    repository at a pinned commit, with `tencent/HunyuanVideo-Foley`'s own weights at a pinned
    revision — pickles that run code when they load, kept inside the container — not a third party's
    safetensors conversion; the image for `linux/amd64` with CUDA, pushed to a private registry the
    pool logs into (D183), named by digest — an image of about 20 GB or more. Built where — on the
    Mac with Docker started for the build only (no GPU needed, but an `amd64` image on Apple silicon
    builds under emulation, slowly), or on a rented machine (paid) — and kept in which registry? A
    private image this size may cost storage and transfer on every rented pull, unchecked: priced
    before it is pushed. *Mac, a private registry repository of the owner's / rented build /
    another* — **recommended: built on the Mac, the registry the owner's choice after its price for
    a 20 GB private image is known** (§6). **Open** (2026-12-12): the owner asked whether this is
    for MMAudio — it is for HunyuanVideo-Foley's image (question 16's choice); not yet answered.
19. **A container build that serves a clip**: `task: video-to-audio`, `serves: [video]`; the job
    runner sends the source clip as base64 to its `/v1/predict` and takes back the finished clip,
    checked only by size and first bytes, then sealed — amending D178 and D180, whose container
    builds serve `predict` alone — and `videos.foley.max_seconds` 15, `videos.foley.max_mb` 32?
    *yes / another shape / other bounds* — **recommended: yes** (§6). **Answer (owner,
    2026-12-12): "ok"** (D357).

## Build stages

Every stage's tests run with no GPU and no money: fake engines and pipelines, as S25's and S27's
did. Live checks on the Mac run one at a time, each on the owner's word; anything paid or rented
waits for the owner's word and cap.

1. **The kind and the path for (a).** **Built** (D346–D349; gpm-server 0.139.0, gpm-agent 0.78.0, gpm-client 0.25.0). `sound` in the kinds; `/v1/audio/generations` read, bounded
   and refused by name; a build serving `sound` chosen as any; the answer's bytes and headers;
   settings `sounds.max_seconds` and `sounds.default_seconds`. *Tests*: §9's router tests against a
   fake engine. *Live check*: on the owner's pool, a request refused `kind_not_served` (no build
   yet) — no model loaded.
2. **The `text-to-audio` task and Stable Audio Open.** Its code built with stage 1; its scheduler's
   `torchsde` locked and its last-step failure mended in the engine (D356); the Mac test still
   to run, on the owner's word. The task's own list (question 14), the
   registry recorded by `tools/pytorch-classes` for its test; `StableAudioPipeline` admitted; its
   inputs, the writer widened to two channels, seed, steps, stopping; the translation from the path;
   refused on `/v1/predict`. *Tests*: §9's engine tests, the tiny-weights run on the CPU. *Live
   check*: **the Mac test** (question 4) — the licence accepted on the hub by the owner, about 5 GB
   downloaded, one 10 s sound, its time and peak recorded.
3. **(c)'s path and its first model.** *Built 2026-12-12 (D358, D359,
   D360); the live check still to run.* First the check of question 11 (RE-USE's network in plain
   PyTorch, on a CPU); then `enhance` and `/v1/audio/enhancements` behind their switch; the model's
   code or package, its decision recorded before code (D265's way); mixing to one channel; chunks;
   the mark where the model re-synthesises. *Tests*: §9's. *Live check*: a noisy Hebrew voice note
   cleaned on the Mac, then transcribed, against the raw one's transcript.
4. **(b) as the SDK helper.** `add_sound` in both clients (the `video` extra). *Tests*: §9's. *Live
   check*: a 5 s Wan clip from the pool given a sound, played back.
5. **(b) a video-to-audio model as a job** (questions 9, 16 to 19) — *the pool side built
   2026-12-12 against fakes (D354, D355); no country filter (question 17's
   answer); the owner's image (question 18) and the live check still to come* — after (a) and (c) as question 1
   orders — it shares nothing with them but the video jobs, so nothing forces it earlier. Its
   decisions recorded first: `source_video` and D258's amendment, and a container build serving a
   clip (amending D178 and D180; its shape accepted in D357) — no rented-country filter
   (D357). Then: the router's `source_video` (the app's own finished job, opened with the
   key presented, kept in the new job's row while it may run); the runner sending the clip to a
   container build and checking what comes back; the bounds. *Tests*: a fake container answering a
   clip (and a wrong one: too large, another format, none); another app's job, an unfinished one
   and an expired one refused by name; the source clip let go when the job ends. *Then, outside
   GPM*: the owner's
   image built and pushed (question 18), its digest in the owner's catalog only. *Live check*, on
   the owner's word and under a cap the owner sets: one rented 24 GB card outside the licence's
   excluded countries, a 5 s Wan clip from the pool given sound by HunyuanVideo-Foley XXL, played
   back beside stage 4's helper's answer for the same clip; the machine's start, the run and the
   cost recorded.
6. **Hosted** (question 6), if chosen: the ElevenLabs engine for sound and isolation, priced by the
   operator. *Live check*: one 5 s sound and one 30 s isolation, under a cap the owner sets.
7. **Later**: MOSS-SoundEffect (question 5); Stable Audio 3 when its weights are published;
   separation and wider frequencies for (c); a `pytorch` video-to-audio task on the Mac with its
   clip read in D334's fence — MMAudio's code carried and its weights converted, only on a decision
   of its own (question 16) — and the fence on Linux; an uploaded clip for (b).

[^diffusers-auto]: diffusers v0.43.0 (released 2026-11-12), `src/diffusers/pipelines/auto_pipeline.py`, `AUTO_TEXT2AUDIO_PIPELINES_MAPPING` (audioldm2, stable-audio, stable-audio-3, longcat-audio-dit) — https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/auto_pipeline.py; the pipelines folder at v0.43.0 and on main, read through GitHub's API; no pull request found for "MMAudio", "foley" or "video-to-audio".
[^diffusers-deprecated]: diffusers PR #13157 (2026-04-01, first in v0.38.0) moved `audioldm` and `musicldm` to `pipelines/deprecated/`.
[^sao]: https://huggingface.co/stabilityai/stable-audio-open-1.0 (licence "other": the Community License; gated; 1,213M parameters; up to 47 s; trained on Freesound and Free Music Archive recordings under Creative Commons licences); diffusers' `StableAudioPipeline` at v0.43.0 — https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/stable_audio/pipeline_stable_audio.py (`EDMDPMSolverMultistepScheduler`, `audio_end_in_s`).
[^sao-small]: https://huggingface.co/stabilityai/stable-audio-open-small (497M parameters; gated; up to 11 s).
[^sa3]: https://github.com/Stability-AI/stable-audio-3 (models, lengths, timings, memory; its LICENSE file MIT, its README pointing to the Community License); paper arXiv 2605.17991 — https://arxiv.org/abs/2605.17991.
[^sa3-doc]: https://huggingface.co/docs/diffusers/main/en/api/pipelines/stable_audio_3 ("not published in diffusers format … loading by repo id returns a 404"; "float16 on MPS produces noise"; inpaint and audio-to-audio pipelines).
[^community]: Stability AI Community License Agreement, last updated 2024-07-05 — https://stability.ai/community-license-agreement.
[^moss]: https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0 (Apache-2.0; 1,416M parameters; base model Qwen3-1.7B) and its `model_index.json` (`MossSoundEffectPipeline`, `WanAudioModel`, `DAC`, `Qwen3TextEncoder`, `FlowMatchScheduler`; `sample_rate` 48000; `max_inference_seconds` 30); code at https://github.com/OpenMOSS/MOSS-TTS.
[^audioldm2]: https://huggingface.co/cvssp/audioldm2 (CC BY-NC-SA 4.0); https://huggingface.co/docs/diffusers/v0.43.0/en/api/pipelines/audioldm2.
[^audiocraft]: https://github.com/facebookresearch/audiocraft (code MIT; "models weights … CC-BY-NC 4.0").
[^tango]: https://github.com/declare-lab/tango (LICENSE.md); https://huggingface.co/declare-lab/TangoFlux.
[^audiox]: https://github.com/ZeyueT/AudioX ("strictly for non-commercial use only").
[^woosh]: https://github.com/SonyResearch/Woosh (weights CC BY-NC; v1.0.0 published 2026-03-16).
[^maa2]: https://huggingface.co/ByteDance/Make-An-Audio-2 (MIT by its hub tag).
[^mmaudio]: https://github.com/hkchengrex/MMAudio, read 2026-12-11 (README: "License": code MIT, checkpoints CC BY-NC 4.0, "do not guarantee that the pre-trained models are suitable for commercial use"; "around 6GB of GPU memory (in 16-bit mode)"; `--duration` 8 by default; training sets; `docs/MODELS.md`: file sizes, `large_44k_v2` recommended; `pyproject.toml`: `mmaudio` 1.0.0, `numpy >= 1.21, <2.1`, `gradio >= 3.34, <6.0`; `demo.py`: CUDA, else MPS, else CPU, `torch.load(..., weights_only=True)`; `mmaudio/data/av_utils.py`: `add_stream('h264')` at 10 Mbps, AAC, `layout='mono'`, and `remux_with_audio`'s note that the exact duration needs re-encoding; `mmaudio/model/utils/features_utils.py`: `hf-hub:apple/DFN5B-CLIP-ViT-H-14-384` through open_clip; `mmaudio/ext/autoencoder/autoencoder.py`: `nvidia/bigvgan_v2_44khz_128band_512x`; issue #17) and https://huggingface.co/hkchengrex/MMAudio (file sizes); not on PyPI (https://pypi.org/pypi/mmaudio/json answers 404, 2026-12-11); paper arXiv 2412.15322.
[^dfn5b]: https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384/blob/main/LICENSE (the variant MMAudio loads; the same text as `-378`'s), read 2026-12-11: "a personal, non-exclusive, worldwide, non-transferable, royalty-free, revocable, and limited license … exclusively for Research Purposes"; "'Research Purposes' means non-commercial scientific research and academic development activities … with the sole intent to advance scientific knowledge and research"; its weights `.bin` pickles.
[^hvf]: https://huggingface.co/tencent/HunyuanVideo-Foley, read 2026-12-11 (LICENSE, release date 2025-08-28: "does not apply in the European Union, United Kingdom and South Korea", §4's 100 million monthly users, §5(b) and (c), the acceptable-use policy; file sizes; `config.yaml`, bf16) and https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley (README: memory with and without offloading, XL released 2025-09-29, 48 kHz, its MovieGen-Audio-Bench and Kling-Audio-Eval tables with MOS); paper arXiv 2508.16930 (Table 2, VGGSound-Test: MMAudio L-44.1kHz DeSync 0.47, IB 0.33; HunyuanVideo-Foley 0.53, 0.36).
[^thinksound]: https://github.com/FunAudioLLM/ThinkSound (README's research-only note; `third_party/LICENSE_StabilityAI.md`); https://huggingface.co/FunAudioLLM/ThinkSound; https://huggingface.co/FunAudioLLM/PrismAudio; MetaCLIP: https://huggingface.co/facebook/metaclip-h14-fullcc2.5b (CC BY-NC 4.0).
[^foleycrafter]: https://github.com/open-mmlab/FoleyCrafter; Auffusion: https://huggingface.co/auffusion/auffusion-full-no-adapter (CC BY-NC-SA 4.0).
[^klingfoley]: https://github.com/klingfoley/Kling-Foley (a README, a project page and its assets; last pushed 2025-06-26, read through GitHub's API on 2026-12-11; no code or weights); paper arXiv 2506.19774.
[^v2a-newer]: https://huggingface.co/CocoBro/Foley-Omni; https://huggingface.co/Dalision/Omni2Sound; https://github.com/SonyResearch/Woosh.
[^moviegen-bench]: https://github.com/facebookresearch/MovieGenBench, read 2026-12-11 (Movie Gen Audio Bench: 527 videos; "Movie Gen Video is used to generate videos").
[^v2a-controlfoley]: ControlFoley, arXiv 2604.15086 (v1 2026-04-16, v3 2026-09-29) — https://arxiv.org/html/2604.15086, Table 3 (VGGSound test, Kling Audio-Eval, MovieGen Audio-Bench: IB, DeSync and more for MMAudio-L, HunyuanVideo-Foley-XXL, ThinkSound, AudioX, ControlFoley) and its TV2A user study (MOS-Q, MOS-T; 20 listeners, 30 clips, 10 from each of the three sets, §4.5); `controlfoley/feature_extractor.py` loads `hf-hub:apple/DFN5B-CLIP-ViT-H-14-384`; weights https://huggingface.co/YJX-Xiaomi/ControlFoley (CC BY-NC 4.0; `weights/controlfoley.pth` 11.3 GB; `ext_weights/` with MMAudio's `v1-44.pth` and `synchformer_state_dict.pth`), read 2026-12-11.
[^v2a-prismaudio]: PrismAudio, arXiv 2511.18833 (2025-11-24; ICLR 2026) — https://arxiv.org/html/2511.18833, Table 1 (VGGSound: parameters, DeSync, MOS-Q, seconds for a 9 s clip without feature extraction — MMAudio 1.03B, 1.30 s; HunyuanVideo-Foley 5.31B, 10.63 s; PrismAudio 518M, 0.63 s) and Table 2 (AudioCanvas: DeSync, MOS-Q, MOS-C); MOS-C "evaluates the comprehensive alignment between audio and video, encompassing semantic consistency, temporal synchrony, and spatial accuracy"; the only inference card named is an 80 GB A800; read 2026-12-11.
[^v2a-foleydirector]: FoleyDirector, arXiv 2603.19857v2 (2026-03) — https://arxiv.org/html/2603.19857v2, Table 2 (VGGSound-Director: DeSync, IB; baselines "evaluated using their default parameter configurations"), Table 5 (MMAudio-Medium-44K, 621M: 0.439 / 0.32; MMAudio-Large-44K: 0.456 / 0.32) and its user study (30 users), read 2026-12-11; built on MMAudio-medium.
[^v2a-vidaudio]: VidAudio-Bench, arXiv 2604.10542 (2026-04-12) — https://arxiv.org/abs/2604.10542: on sound effects "MMAudio excels in temporal synchronization and video–audio alignment, while Hunyuan achieves the best text–audio consistency"; read 2026-12-11.
[^v2a-audiomixdown]: AudioMixdown, arXiv 2612.16135 (2026-12-10) — https://arxiv.org/html/2612.16135, Table 2a (VidAudio-Bench by category: Audiobox aesthetics, CLAP, DeSync, ImageBind) and Table 11 (pooled FD, KL, IS, ImageBind); each baseline "with its released weights, default sampler and guidance scale"; MMAudio "large, 44.1 kHz" (v2); Table 20 counts HunyuanVideo-Foley XXL's generator at 5.13B from its checkpoint; read 2026-12-11.
[^hvf-code]: https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley at `main` (last commit 2025-09-28), read 2026-12-11: `infer.py` (`--device` auto, cpu, cuda, mps; auto picks CUDA, then MPS); `hunyuanvideo_foley/constants.py` (48 000 Hz; 1.0 to 15.0 s); `hunyuanvideo_foley/utils/media_utils.py` (`ffmpeg … -c:v copy -c:a aac -ac 2 -af pan=stereo|c0=c0|c1=c0`); `hunyuanvideo_foley/utils/model_utils.py` (`torch.load(..., weights_only=False)`, `strict=False`; `google/siglip2-base-patch16-512`; `laion/larger_clap_general`); `requirements.txt` (`numpy==1.26.4`, transformers `@v4.49.0-SigLIP-2`, audiotools from git, `gradio==3.50.2`); `setup.py` (`hunyuanvideo-foley` 1.0.0); not on PyPI (https://pypi.org/pypi/hunyuanvideo-foley/json answers 404, 2026-12-11).
[^hvf-mlx]: https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit (updated 2026-11-29), read 2026-12-11: an M3 Max (36 GB), an 8 s clip: 60 s at 50 steps, 35 s with `--fast`, 8.6 GB peak; "the upstream PyTorch generator alone takes 116 s for the same clip on MPS"; "48 kHz mono".
[^mmaudio-mps]: https://github.com/hkchengrex/MMAudio/pull/26 (opened 2024-12-31, open: an M4 Max, 64 GB, run on the CPU) and https://github.com/hkchengrex/MMAudio/pull/97 (opened 2026-01-29, closed unmerged 2026-02-06: noise drawn on the CPU against crackling; "aten::slow_conv3d_forward not implemented" for Synchformer on MPS), read 2026-12-11. The pool's own clip builds run 3-D convolutions on MPS today, so that report may be out of date; unverified.
[^hvf-st]: https://huggingface.co/phazei/HunyuanVideo-Foley (safetensors and FP8 conversions of XXL, XL, Synchformer and the autoencoder, for a ComfyUI node; updated 2025-10-03), read 2026-12-11.
[^mmaudio-st]: https://huggingface.co/Kijai/MMAudio_safetensors (large v2, Synchformer, 44.1 kHz VAE and DFN5B in safetensors; 2024-12-11), read 2026-12-11.
[^hvf-parts]: https://huggingface.co/google/siglip2-base-patch16-512 (Apache-2.0; `model.safetensors`); https://huggingface.co/laion/larger_clap_general (Apache-2.0; `pytorch_model.bin`); Synchformer MIT by HunyuanVideo-Foley's NOTICE (https://huggingface.co/tencent/HunyuanVideo-Foley/blob/main/NOTICE); read 2026-12-11.
[^bigvgan]: https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x (MIT; `bigvgan_generator.pt`, 489 MB), read 2026-12-11.
[^ltx-foley]: https://huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Foley-V2A (gated; updated 2026-11-26; `ltx-2.3-22b-lora-foley-v2a-1.0.safetensors`, 227 MB; the LTX-2 Community License; trained on 89 frames at 24 fps, workflow up to about 7 s; Gemma 3 12B text encoder), read 2026-12-11; the licence: https://github.com/Lightricks/LTX-2 (`LICENSE-2`).
[^foleystream]: https://arxiv.org/abs/2612.12604 (submitted 2026-12-08; no code or weights linked), read 2026-12-11.
[^el-sfx]: ElevenLabs, text to sound effects — https://elevenlabs.io/docs/api-reference/text-to-sound-effects/convert; capabilities and the v2 removal date — https://elevenlabs.io/docs/overview/capabilities/sound-effects.
[^el-pricing]: https://elevenlabs.io/pricing/api (sound effects $0.12 a minute; voice isolator $0.12 a minute; plan prices).
[^el-licence]: https://elevenlabs.io/docs/help-center/legal/can-i-publish-the-content-i-generate-on-the-platform.
[^el-v2m]: https://elevenlabs.io/docs/api-reference/music/video-to-music.md.
[^stability-api]: https://docs.stability.ai/api-reference/stable-audio/text-to-audio.md, https://docs.stability.ai/api-reference/stable-audio/audio-to-audio.md, https://docs.stability.ai/api-reference/stable-audio-2/text-to-audio.md.
[^stability-pricing]: https://docs.stability.ai/pricing (3.0 and 2.5: 8 credits; 1 credit $0.01); Stable Audio 2.0's cost and "failed generations are not charged": https://docs.stability.ai/api-reference/stable-audio-2/text-to-audio.md.
[^stability-faq]: https://docs.stability.ai/faq.md ("fully licensed material").
[^lyria]: https://aistudio.google.com/docs/music-generation (models, lengths, formats, SynthID; Lyria RealTime deprecated, to shut down on 2026-12-15); Vertex AI `lyria-002` — https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/lyria/lyria-002.
[^gemini-pricing]: https://aistudio.google.com/docs/pricing.
[^omni]: https://aistudio.google.com/docs/omni.md.txt ("Uploading audio inputs … is unsupported"; "any audio in a reference video is ignored").
[^openai-audio]: https://developers.openai.com/api/docs/guides/audio; https://developers.openai.com/api/docs/models; https://developers.openai.com/api/docs/models/sora-2 ("shut down on September 24, 2026").
[^fal]: https://fal.ai/models/fal-ai/mmaudio-v2; https://fal.ai/models/mirelo-ai/sfx2.0/video-to-audio/playground.
[^reuse]: https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE (OpenMDW-1.1; 9.6M parameters; `mamba-ssm`; rates; Linux on Ampere); the research version: https://huggingface.co/nvidia/RE-USE.
[^dfn]: https://github.com/Rikorose/DeepFilterNet (licences, last push 2026-11-06; `models/DeepFilterNet3.zip`; `df/checkpoint.py` loads with `torch.load`); https://pypi.org/pypi/deepfilternet/json (0.5.6, 2023-08-31); paper arXiv 2305.08227 (real-time factor).
[^clearvoice]: https://github.com/modelscope/ClearerVoice-Studio; https://huggingface.co/alibabasglab/MossFormer2_SE_48K (`last_best_checkpoint.pt`); https://pypi.org/pypi/clearvoice/json (0.1.2).
[^speechbrain]: https://huggingface.co/speechbrain/metricgan-plus-voicebank; https://pypi.org/pypi/speechbrain/json (1.1.2).
[^sidon]: https://github.com/sarulab-speech/Sidon; https://huggingface.co/sarulab-speech/sidon-v0.1.
[^resemble]: https://github.com/resemble-ai/resemble-enhance.
[^voicefixer]: https://github.com/haoheliu/voicefixer.
[^denoiser]: https://github.com/facebookresearch/denoiser (CC BY-NC 4.0, archived); https://huggingface.co/nvidia/se_den_sb_16k_small (CC BY-NC-SA 4.0).
[^demucs]: https://github.com/adefossez/demucs (the maintained fork; the weights' licence "not clear"); https://pypi.org/pypi/demucs/json (4.1.0).
[^openunmix]: https://github.com/sigsep/open-unmix-pytorch; https://zenodo.org/records/3370489.
[^samaudio]: https://github.com/facebookresearch/sam-audio (and its LICENSE); paper arXiv 2512.18099.
[^audiosr]: https://github.com/haoheliu/versatile_audio_super_resolution; https://huggingface.co/haoheliu/audiosr_basic.
[^apbwe]: https://github.com/yxlu-0102/AP-BWE (`weights_LICENSE.txt`).
[^el-iso]: https://elevenlabs.io/docs/api-reference/audio-isolation/convert; the price: https://elevenlabs.io/pricing/api.
[^adobe]: Adobe Community, Enhance Speech API question (staff reply, 2025-02) — https://community.adobe.com/ (thread 15176775); Firefly's Enhance Speech — https://helpx.adobe.com/firefly/.
[^auphonic]: https://auphonic.com/pricing.
[^cleanvoice]: https://cleanvoice.ai/pricing; https://docs.cleanvoice.ai.
