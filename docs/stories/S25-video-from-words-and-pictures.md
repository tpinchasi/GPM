# S25 — Video from words and pictures: a job the pool runs, on rented GPUs or the Mac

> Status: **proposed** (2026-12-03), answered by the owner (2026-12-04), for review. Nothing is
> built. Part of the [feature list](README.md). Builds on S20 (the `pytorch` engine), D228 and D242
> (a picture build answering OpenAI's picture paths, from words and from pictures), D245 (what the
> pool keeps, sealed under the app's own key) and S1/S4 (renting machines).
>
> **The owner's answers** (2026-12-03): plan voice generation, video understanding and video
> generation together, then decide the order; video generation **tried on the Mac first, then on
> rented GPUs**; stories for review before any code. (2026-12-04): OpenAI's video job paths; **the
> Mac test is approved** as described below; hosted Gemini Omni behind the same path; a short capped
> rental check after the Mac test; an unfetched clip is kept **24 hours**.

## The story

An app asks for a short clip — from words, or from a picture to bring to life — and gets a video
file back. The work takes minutes, sometimes an hour, so the app does not wait on one request: it
starts a job, asks how it is going, and fetches the clip when it is done.

## Why

- **The owner asked** (2026-12-03): "video generation".
- **No hosted API on OpenAI's paths makes video any more** (D224 (5)): OpenAI shut its Videos API
  down on 2026-09-24, with no replacement; and Google has withdrawn Veo from the Gemini API (its
  previews shut on 2026-10-22), pointing to a new model, Gemini Omni 1.2 Flash, on another API.
- **The engine already draws pictures with diffusers**, and diffusers 0.43.0 — the engine's pinned
  version — has the open video pipelines.

## What the research found (2026-12-03)

| Model | What | Licence | In diffusers 0.43.0 | Where it fits |
|---|---|---|---|---|
| **Wan 2.2 TI2V-5B** | Words or a picture to video; 720p, 24 fps, 121 frames (about 5 s) | Apache-2.0 | `WanPipeline` | The Mac test; a 24 GB card |
| **Wan 2.2 A14B** | Separate words-to-video and picture-to-video; 480p/720p; two 14B experts | Apache-2.0 | `WanPipeline`, `WanImageToVideoPipeline` | One 80 GB card (rented) |
| Kandinsky 6 Lite (3B) | Video **with sound**, 480×864, 10 steps | MIT (tag; text unread) | `Kandinsky6TI2VAPipeline` | Possible; heavier per frame than Wan |
| HunyuanVideo 1.5 (8.3B) | Words or picture to video | Excludes the EU, UK and South Korea | Yes | **Not for a public framework's default** |
| LTX-2.5 (about 20B) | Video with sound, fast (distilled) | Free under $10M revenue only | Yes | Licence a hurdle |
| MiniMax H3 (33B) | Video with sound | Excludes the US, EU, UK, Korea without applying | Modular only | Rejected |

- **The Mac will be slow.** No one has published diffusers-on-Mac timings for Wan 2.2 5B. On the
  MLX runtime, one Mac (M3 Max, 64 GB) made 41 frames at 1280×704 and 40 steps in 18 minutes, and
  121 frames in 96 minutes, peaking at about 56 GB. An older report of Wan on diffusers' Mac backend
  measured 200–600 s **a step** — a clip of 20 steps in one to three hours. The Mac backend also
  lacks accelerated 3D convolution, fails on 8-bit float weights, and on M5 chips gives NaN in
  16-bit attention without a workaround.
- **The 5B model is large to load.** Its weights in 16-bit precision: about 10 GB of transformer,
  11.4 GB of text encoder, 2.8 GB of decoder — about 24 GB with all held, about 13 GB if the text
  encoder is let go before drawing, as the engine already does for FLUX in turns (D235). 34 GB to
  download.
- **Rented:** Wan 2.2 5B makes 5 s of 720p in under 9 minutes on one 24 GB card; Wan 2.2 A14B, 81
  frames at 720p, in about 4 minutes on eight H100s (much longer on one).
- **Hosted:** Gemini Omni 1.2 Flash makes 3–15 s with sound, about **$0.07 a second at 720p**
  ($0.023 at 360p, $0.10 at 1080p), on Google's Interactions API.
- **The common API shape is OpenAI's old one**, kept by vLLM-Omni and Poe: `POST /v1/videos`
  (model, prompt, seconds, size) → `GET /v1/videos/{id}` (queued, in progress, completed, failed) →
  `GET /v1/videos/{id}/content` (the MP4). OpenRouter and xAI use near variants.

## Design (proposed)

### 1. A job, on OpenAI's video paths

- `POST /v1/videos` — `model`, `prompt`, `seconds`, `size`, optionally `input_reference` (a picture
  sent inside the request, as D242's pictures are) and `seed`; answers `202` with a job id and
  `queued`.
- `GET /v1/videos/{id}` — the job's state and progress; `GET /v1/videos/{id}/content` — the MP4 once
  `completed`; `DELETE /v1/videos/{id}`.
- A job is the app key's that made it, found by no other key; its id is unguessable.
- **This is the pool's first asynchronous request.** Today every request is answered while the app
  waits, the router holding a worker until the engine replies (at most 300 s). A job:
  - is written to the pool's database when it is accepted, so a router restart does not lose it;
  - is run off the request path, by a job runner in the router's process, holding the build's one
    worker for as long as it takes (bounded by the job's own deadline, not 300 s);
  - writes its clip sealed under the app's key, as kept answers are (D245), kept **24 hours** from
    when it is finished, fetched or not (the owner's answer), then removed;
  - is charged at its start for a hosted job, as a picture is held at its worst case (D166).
- The client SDK gains `create_video()`, `video_status()` and `video_content()`, and a
  `wait_for_video()` that polls.

### 2. On the pool's own machines: a new task, text and picture to video

- A `pytorch` task, **`text-to-video`**, for diffusers' Wan pipelines first (class names on the
  task's list, as D236 does for pictures): inputs `prompt`, `negative_prompt`, `image` (one, read
  under D242's bounds), `width`, `height`, `frames`, `fps`, `steps`, `guidance`, `seed`.
- **Turning frames into an MP4 needs an encoder** the engine does not have: PyAV, the package S23
  proposes for decoding, encodes too — one package for both, decided together. Its wheels' encoders
  decide the format: H.264 needs x264 (GPL) or OpenH264; an LGPL build may write VP9 or AV1 in WebM
  instead, which every current browser plays (to check).
- **Memory:** counted before it runs, as pictures are (D233, D234), with the text encoder loaded
  in turns (D235) so the Mac holds about 13 GB while drawing.
- **Cancelling** between steps when the app deletes the job, as pictures already stop between steps.

### 3. Rented machines

A rented NVIDIA machine with the `pytorch` engine, for Wan 2.2 A14B (80 GB) or 5B (24 GB). Renting
is held to the operator's leases and caps as now; nothing new is spent without them.

### 4. Hosted: Gemini Omni through the pool's existing Gemini account

The owner asked whether this is only API support. It is: the pool already reaches Gemini with the
operator's key, and no new account is needed. What is missing is the API. The pool speaks Gemini's
`generateContent` (and OpenAI-shaped paths); Omni answers on Google's **Interactions** API, started
in the background and polled. So the hosted engine gains:

- a translation from a `/v1/videos` job to an Interactions request, its polling done by the job
  runner, and the finished clip fetched and sealed like a local one;
- a price per second of video by resolution, held at the worst case when the job starts (D166).

Whether the operator's key and tier have access to Omni is checked on the first call.

## The Mac test (approved 2026-12-04)

- Wan 2.2 TI2V-5B, 480×832, **25 frames (about 1 s), 20 steps**, guidance 5, the text encoder
  released before drawing, with the pool's other picture model stopped meanwhile.
- It loads about 24 GB (half the Mac's memory), downloads 34 GB, and may run for one to three hours;
  stopped at once on one silent kill, as the line set after FLUX nearly took the Mac down.
- **It runs through the pool, so it comes after the job path and the task.** An hours-long run does
  not fit a request that waits at most 300 s, and every model is tried through the pool, never by a
  script beside it.
- What it decides: whether the Mac is a video machine at all, or only rented machines are.

## The rental check (approved 2026-12-04)

After the Mac test: Wan 2.2 5B on one rented 24 GB card, the same clip and a 5 s one, under a lease
with a dollar cap the owner sets when it is run.

## What it gives up

- **The pool's first asynchronous work**: a job table, a runner, kept results — the largest change
  to the router since streaming, and it must never put anything slow on the request path.
- **The Mac may be too slow to matter**; then video is a rented-machine feature.
- **No sound** from Wan; Kandinsky 6 and the hosted model make sound, at their costs.
- Clips a few seconds long; longer videos are several jobs joined by the app.
- **The Mac test waits** for the job path and the task instead of coming first.

## Unverified

- Wan 2.2 5B's speed, memory and correctness on diffusers' Mac backend, and on an M-series chip like
  the owner's.
- Which encoders PyAV's wheels carry, under which licence.
- Kandinsky 6's licence text.
- Gemini Omni's background (create, then poll) mode, latency, rate limits, and the operator key's
  access to it.
- Single-card timings for Wan 2.2 A14B.

## Build stages

1. The job API against fakes: `/v1/videos`, the job table, the runner, sealed clips kept 24 hours,
   the SDK.
2. The `text-to-video` task in the engine, with PyAV's encoder (decided with S23), against a fake
   pipeline.
3. The Mac test, through the pool.
4. The rental check, under a capped lease.
5. Hosted Gemini Omni: the Interactions translation and its price.
6. The console's Try a model and the chat app: "make a video" with a progress stage.
