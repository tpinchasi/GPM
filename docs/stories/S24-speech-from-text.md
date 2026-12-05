# S24 — Speech from text on the pool's own machines, in a voice the app registers

> Status: **proposed** (2026-12-03), answered by the owner (2026-12-04), for review. **Stage 3, the
> voice registry, is built against fakes** (2026-12-05, D253 to D255, gpm-server 0.87.0);
> nothing speaks yet — stages 1 and 2 wait for the owner's word on downloads. Part of the [feature list](README.md). Builds on S20 (the `pytorch` engine, D214–D218), S21
> (speech on OpenAI's path from hosted APIs, D224–D225) and D245 (what the pool keeps, sealed under
> the app's own key).
>
> **The owner's answers** (2026-12-03): plan voice generation, video understanding and video
> generation together, then decide the order; voices **local, with voice cloning**; stories for
> review before any code. (2026-12-04): speech **runs on the GPU**, the Mac's included; consent is
> **an attestation** ("I have consent"); hosted Gemini speech for Hebrew **only if no local model is
> good enough**; VoxCPM2 first, with the other options listed.

## The story

An app sends text and gets speech back, in Hebrew or English, from a model on the operator's own
machines — in one of the model's own voices, or in a voice the app registered from a short sample
of a person who agreed to it. It asks on OpenAI's `/v1/audio/speech`, as it already can of a hosted
API, so an app written for OpenAI's voices needs no other code.

## Why

- **The owner asked** (2026-12-03): "voice generation", local, with cloning.
- **The path exists, a local engine does not.** `/v1/audio/speech` is a kind of its own (S21,
  D224): held at its worst case, charged by what was said, and served today only by hosted APIs.
  The owner's OpenAI account has no API credit, so on the owner's pool nothing speaks at all.
- **Speech was always on the engine's list.** S20 named text to speech third in the order of tasks
  after text to image.

## What the research found (2026-12-03, 2026-12-04)

The question was: which open model speaks Hebrew **and** clones a voice from a sample.

| Model | Hebrew | Cloning | Licence | How it loads | Against it |
|---|---|---|---|---|---|
| **VoxCPM2** (OpenBMB, 2B) | Listed; its own table gives a Hebrew character error rate of about 3% | From a short clip; better with the clip's transcript | Apache-2.0, commercial use | Its own package (`voxcpm`), one pickle file among its weights | No watermark; one listener found its Hebrew muddy |
| **QwenTTS-he-1.7B** (community, a Hebrew adapter on Qwen3-TTS) | Trained for Hebrew | From reference audio | Apache-2.0 (as tagged; unverified) | Qwen3-TTS's own package, plus the adapter | Reads phonemes (stressed IPA), not Hebrew letters — Phonikud makes those; one person's work |
| **Chatterbox Multilingual V3** (Resemble AI, 0.5B) | Listed; right only with vowel marks added first | From 6–10 s | MIT | Its own package, pinned to libraries far older than the engine's | Retired and unmaintained since August 2026; the only one that watermarks every output |
| Phonikud's Hebrew builds of Chatterbox, ZipVoice and Zonos | Trained for Hebrew | Zero-shot | Unverified | Each its own package | Research builds; licences unread |
| OmniVoice (k2-fsa, 0.6B) | Listed | From 3–10 s | **Non-commercial** weights | Its own package | Licence rules it out for a public framework's default |
| Fish Audio S2 Pro / Drama 3 | Listed | Yes | Non-commercial; Drama 3's licence forbids exactly a service that clones from samples users supply | — | Rejected |
| XTTS-v2, CosyVoice 3, IndexTTS, Qwen3-TTS (base) | **No Hebrew** | — | — | — | Rejected (the base; the adapter above adds Hebrew) |
| Piper (`he-noa`), Kokoro Hebrew | Hebrew | **No cloning** | CC-BY / non-commercial | ONNX | A single voice each |
| ElevenLabs (hosted, paid) | Hebrew | Yes | A paid service | Hosted | Not local; an option only beside Gemini as a fallback |

- **No open model is proven good at Hebrew cloning.** The one independent Hebrew listening test
  found (one listener, November 2026) put a hosted model — Gemini's speech — first; Chatterbox
  passed some sentences; VoxCPM2 was screened out on sound quality.
- **Hebrew needs its vowels worked out first.** Unvowelled Hebrew does not say how a word is
  pronounced. Phonikud (CC-BY code) adds vowel marks and stress, and also writes phonemes;
  adding them changed or improved most models' output in that test.
- **Every Hebrew-capable cloning model needs code of its own.** None loads as plain transformers
  or diffusers classes, which is the rule the `pytorch` engine is built on (D216: no remote code,
  safetensors only, a closed list of classes).

## Design (proposed)

### 1. Where the model runs: in the `pytorch` engine, on the GPU — one speech package admitted

The owner's answer: speech runs on the GPU. A container on a Mac has no GPU (S20), so a container
build does not serve; the speech model runs in the `pytorch` engine, on the Mac's GPU and on a rented
NVIDIA card alike. That **widens D216**, and by more than one package: the design runs three things
with code of their own in the engine — VoxCPM2's package (the model), AudioSeal (§4) and Phonikud
(§5). **Each is its own decision**, naming its whole dependency closure (what the locked set gains
with it, not only its top-level name), its weights' format and its licence, on these terms:

- **Its code is a package in the locked set** — pinned by version and hash, read at each version
  change, installed with the engine — never code shipped with the model's weights (`trust_remote_code`
  stays refused).
- **Its weights load as safetensors only, fetched as every build's are.** D216 (2) fetches a build's
  files only from a hub repository at a commit, and no agent verb takes a path, so weights converted
  on the operator's own machine could not reach a host. VoxCPM2's one pickle file is therefore
  converted once, outside the pool, with a tool that refuses anything but plain tensors, and
  published to a hub repository holding the converted files; the build names that repository at a
  commit. The engine never unpickles.
- **No download at load**, as for every build.
- **A second speech model** (QwenTTS-he, should VoxCPM2's Hebrew fail) is another decision, not a
  general opening.

**The task, `text-to-speech`**: inputs `text` (a bound on characters), `voice` (a built-in name) or a
voice sample set by the router (below), `speed`, `seed`; output WAV at the model's rate, then
encoded as asked. Counted before it runs by a measured figure per build, as pictures are (D233); a
deadline per task. The voice sample is untrusted audio: decoded only as WAV, FLAC or MP3, bounded in
length and rate from its header before decoding, under the same rules as S23's decoder.

**The registry cannot be gone around.** A `pytorch` build serves `/v1/predict`, where an app names a
task's inputs itself; a voice sample as a predict input would let any app clone without registering.
So a speech build **serves `speech` only** — `/v1/predict` is refused for it — and the sample is an
input only the router's translation sets, from a registered voice.

A container build stays available for an operator who prefers one on a rented machine; it is not
the default.

### 2. The request: OpenAI's, unchanged

`POST /v1/audio/speech` with `model`, `input`, `voice`, `response_format`, `speed`. A local build
answers it by translation, as a picture build answers `/v1/images/generations` (D228). `voice` is a
built-in voice's name, or a registered voice's id as OpenAI writes it: `{"id": "voice_…"}`.

### 3. A voice is registered once, with consent — never sent with every request

- **`POST /v1/audio/voices`** (an app key; never the admin key): `name`, `audio_sample` (5–60 s),
  optionally its transcript (which improves cloning), and **`consent: true`** — the registering
  app's statement that the speaker agreed (the owner's answer: an attestation). The answer is the
  voice's id.
- **Why registered, not sent each time:** a sample sent with each request, or a link to one, makes
  every request a cloning request and invites the pool to fetch addresses it is given. OpenAI,
  vLLM-Omni and ElevenLabs all register a voice once.
- **Off unless the operator turns it on**, per workload (safe by default): cloning is the one speech
  feature a stolen app key could abuse. Each app has a cap on its voices and their bytes.
- **Sealed under the app's key, in a store of its own — not D245's.** D245's store is wrong for
  something kept without a time limit: off by default, keyed by session, the oldest evicted when
  full, wiped when the cache is turned off. And D245 calls itself the one place the pool keeps what
  apps send, which this **amends**, by a decision of its own. The voices' store (shared with S25's
  clips):
  - a key derived (HKDF) from the app's key and the voice's id, no session in it — registration and
    every use carry the key, so nothing is held between requests;
  - a full store refuses (`507`) and never evicts;
  - each voice's row tied to its workload and the hash of the key that registered it.
- **A key rotated or revoked:** voices sealed under the old key cannot be opened with the new one
  (the pool holds only hashes, D245 (6)). So revoking a key **deletes its voices**, and an app that
  rotates its key **registers them again**. Said so in the app contract.
- **Recorded:** which app registered which voice, when, with its attestation — in the pool's
  database, never the sample itself; the attestation's row outlives the voice's deletion.
- **The operator** lists voices (by app, size, date, never content) and removes them, from the
  console and the control API.

### 4. Every local output is watermarked

AudioSeal (Meta, MIT including weights) marks any model's audio after it is generated and has a
detector. The engine marks every output of a local speech build, whatever the model. The EU AI Act
(Art. 50(2), in force since August 2026) asks for machine-readable marking of synthetic audio;
whether a pool operator is a "provider" under it is unverified, but marking costs little and
removes the question.

### 5. Hebrew

A step before the model for Hebrew input: Phonikud by default (vowel marks and stress, or phonemes
for a model that reads them), configurable per build. It runs in the engine beside the model, on the
same terms as the speech package.

### 6. Where no local model is good enough

Hosted Gemini speech answers Hebrew in its own voices (it clones nothing the research found) —
**only if** the live check finds no local model good enough, as the owner answered. Then a Hebrew
request asking for a registered voice is refused by name rather than answered in another voice.

### 7. Prices and memory

A local build is free per request, held and charged nothing (D228's rule). VoxCPM2 is about 8 GB:
on the Mac it fits beside FLUX 3 and Gemma by the numbers measured today, but not beside a 1024²
picture being drawn; the engine's fit check refuses rather than swaps (D220).

## What it gives up

- **No proven Hebrew quality.** The first live check may disappoint; the hosted fallback is kept for
  that case.
- **The engine's rule is widened three times** — the speech package, AudioSeal, Phonikud — each
  pinned and read.
- **Voices are kept on the pool**, sealed, until deleted — the second thing the pool keeps of an
  app's (after D245's answers), and the first kept without a time limit.
- **Rotating an app key loses its voices**; the app registers them again. Revoking one deletes them.
- **Consent is attested, not proven.** The pool cannot know who is speaking; it records who said so.

## Unverified

- Hebrew quality of VoxCPM2 and QwenTTS-he by ear, and whether vowel marks help VoxCPM2.
- VoxCPM2's speed and correctness on PyTorch's Mac backend.
- That VoxCPM2's pickle file holds plain tensors only, convertible to safetensors.
- The dependency closures of VoxCPM2's package, AudioSeal and Phonikud against the engine's locked set.
- The licences of QwenTTS-he, Phonikud's Hebrew model builds, and Phonikud's weights.
- Whether Gemini's speech API offers any custom voice.
- Whether a pool operator is a "provider" under the EU AI Act's Article 50.

## Build stages

1. VoxCPM2's package admitted on an experiment branch (not merged), its weights converted and
   published to a hub repository, and one live check through the pool on the smallest case: one
   Hebrew sentence, one English, one cloned voice, on the Mac's GPU. QwenTTS-he the same way if
   VoxCPM2's Hebrew disappoints.
2. The decisions recorded for the winner, AudioSeal and Phonikud; the `text-to-speech` task, serving
   `speech` only.
3. **Built** (D253 to D255). The voice registry, off by default: `/v1/audio/voices`, its own
   sealed store, attestation, deletion, revocation, per-app caps, the operator's list (control
   API; the console's screen is stage 6); against fakes.
4. Local speech by translation on `/v1/audio/speech`, with watermarking and the Hebrew step.
5. The Gemini fallback, only if stage 1 found no local model good enough.
6. The console's Try a model and the chat app: a "speak this" tool and voice registration.
