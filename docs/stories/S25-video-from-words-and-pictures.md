# S25 — Video from words and pictures: a job the pool runs, on rented GPUs or the Mac

> Status: **proposed** (2026-12-03), answered by the owner (2026-12-04). **Build stage 1 built**
> (2026-12-05, against fakes; gpm-server 0.88.0): the job path, its table and runner, requeue, limits
> and the sealed clip store — D256 to D259. **Build stage 2 built** (2026-12-05, against a fake
> pipeline; gpm-server 0.90.0, gpm-agent 0.41.0): the `pytorch` engine's `text-to-video` task, its
> own deadline, its steps streamed, its memory by pixels and frames, PyAV's encoder — D262 to D264;
> H.264 in MP4, with PyAV's wheel as it is, at the owner's word (D264 (5)). Not yet run on a real model: stage 3,
> the Mac test, is next. **Build stage 6 built** (2026-12-10, against a fake Gemini; D340): a
> job for a model a hosted `gemini-api` build serves is started on Google's Interactions API in the
> background, read by its operation's name with no worker held, kept as a local clip is, held at its
> worst case and charged the seconds it asked, once; not yet run against Google. Part of the [feature list](README.md). Builds on S20 (the `pytorch` engine), D228 and D242
> (a picture build answering OpenAI's picture paths, from words and from pictures), D245 (what the
> pool keeps, sealed under the app's own key) and S1/S4 (renting machines).
>
> **The owner's answers** (2026-12-03): plan voice generation, video understanding and video
> generation together, then decide the order; video generation **tried on the Mac first, then on
> rented GPUs**; stories for review before any code. (2026-12-04): OpenAI's video job paths; **the
> Mac test is approved** as described below; hosted Gemini Omni behind the same path; a short capped
> rental check after the Mac test; an unfetched clip is kept **24 hours**.
>
> **Build stage 7 built** (2026-12-10, against fakes; D325): the SDK's video calls on
> both clients — `create_video`, `video_status`, `list_videos`, `video_content`, `delete_video` and a
> `wait_for_video` that looks less often while nothing changes — the console's **Videos** screen (every
> job and the clip store, a job removed), and **Try a model** making a clip as an app, followed to its
> end and played. Not yet run against a real model through the console.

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
- **This supersedes D224 (5)** ("video is not served"), which held video back for want of anything
  to serve it and named it "a job started and fetched later".
- **This is the pool's first asynchronous request.** Today every request is answered while the app
  waits, the router holding a worker until the engine replies (at most 300 s). A job:
  - is written to the pool's database when it is accepted, so a router restart does not lose it;
  - is run off the request path, by a job runner in the router's process (the router owns the
    workers, so it is the one place that can hold one) — **recorded as a decision**, with the rules
    under "How a job reaches an engine";
  - is charged at its start for a hosted job, held at its worst case and **released to the cost on
    finishing, and in full on failure or cancelling** (D166's rule).
- **Limits per key:** jobs queued and running, seconds and frames per job, clips kept. Over them,
  `429` with the limit named.
- The client SDK gains `create_video()`, `video_status()` and `video_content()`, and a
  `wait_for_video()` that polls.

### How a job reaches an engine, and survives what happens meanwhile

- **Claimed atomically** in SQLite by the runner, so one job runs once, and a restarted router finds
  what was running.
- **The engine's deadline is per task.** An engine request is one call bounded by `DEADLINE_S` (600 s)
  and cancelled when its caller goes (D216); `text-to-video` names its own deadline in
  `pytorch_tasks.json`, bounded by the job's.
- **The engine streams step events** on the held connection: they are the job's progress, and keep
  the connection alive through hours of work.
- **A restart, or a host lost mid-job** (an interruptible rental ended, a drain, an engine upgrade,
  a lease's end): the running job is lost on the engine, so it is queued again, a bounded number of
  times, then `failed` with the reason named. A drain or an upgrade waits for a running job only up
  to its usual bound, then counts as a lost host.
- **The supervisor reads the job table**: queued jobs are demand for renting where a lease allows it,
  and a host with a running job is not chosen to stop while another is idle.

### Where clips are kept, and sealed

D245's way of sealing derives the key from the app key of the request in flight, and the pool keeps
only key hashes. A job finishes when no request is in flight, so the runner has no key to seal with
— and holding one in memory loses it on a restart, while writing it down defeats sealing. So:

- **At `POST`**, an X25519 key pair is derived from the app key and the job id; only its **public
  half** is stored in the job's row.
- **The runner seals the clip to that public key** (an ephemeral key agreement and AES-256-GCM); it
  can write, never read.
- **`GET …/content`** derives the private half again from the key presented, and opens it.
- Clips live in **the store S24's voices use, not D245's** (no session, never evicted; full is
  `507`), kept **24 hours** from when the job finished, fetched or not (the owner's answer), then
  removed. The store amends D245's "the one place the pool keeps what apps send and get", by the
  same decision as S24's.
- The operator sees jobs and the storage they use (never content) in the console and the control
  API, and removes them.

### 2. On the pool's own machines: a new task, text and picture to video

- A `pytorch` task, **`text-to-video`**, for diffusers' Wan pipelines first (class names on the
  task's list, as D236 does for pictures): inputs `prompt`, `negative_prompt`, `image` (one, read
  under D242's bounds), `width`, `height`, `frames`, `fps`, `steps`, `guidance`, `seed`.
- **Turning frames into an MP4 needs an encoder** the engine does not have: PyAV, the package S23
  proposes for decoding, encodes too — one package for both, decided together. Its wheels' encoders
  decide the format: H.264 needs x264 (GPL) or OpenH264; an LGPL build may write VP9 or AV1 in WebM
  instead, which every current browser plays (to check).
- **Memory:** counted before it runs, as pictures are (D233, D234), with the text encoder loaded
  in turns (D235). About 13 GB is the **weights alone** while drawing; what the frames take beside
  them is unknown (the MLX run above peaked at 56 GB). D233 keys a measured figure by pixels; video's
  is keyed by **pixels and frames**, and the first run of a size, with no figure yet, runs alone.
- **Cancelling** between steps when the app deletes the job — on the Mac a step may take 200–600 s,
  and the decoder's final pass cannot be stopped, so a cancel may take minutes to land.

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
- **A job holds its machine's one worker for hours**; nothing else runs on that build meanwhile.
- **Two stores the pool keeps for apps**, D245's and this one, each by its own rules.

## Unverified

- Wan 2.2 5B's speed, memory and correctness on diffusers' Mac backend, and on an M-series chip like
  the owner's.
- ~~Which encoders PyAV's wheels carry, under which licence~~ — read from the macOS wheel
  (2026-12-05, D264, Verified facts): x264, x265, libvpx, SVT-AV1, under LGPL 3 FFmpeg with the GPL
  encoders bundled; the Python 3.11 and Linux wheels are not read.
- Diffusers' Wan pipelines taking what the task's runner sends (stage 2 was written against a fake).
- Kandinsky 6's licence text.
- Gemini Omni's background (create, then poll) mode, latency, rate limits, and the operator key's
  access to it. *Read 2026-12-10 (D340)*: background mode, its statuses and asynchronous
  quota errors, and the rate limits (no free tier; tier 1: 8 a minute, 40 a day) are documented;
  whether background mode is honoured for Omni itself, its latency and the key's access are not
  known until the live check (decisions.md, Unverified assumptions).
- Single-card timings for Wan 2.2 A14B.

## Build stages

The smallest cut that lets the Mac test run through the pool comes first; what is kept and how is
built once the test says video is worth keeping.

1. The job path against fakes: `/v1/videos`, the job table with its atomic claim, the runner, step
   events, requeue on a lost host, per-key limits, and clips sealed to the job's public key in their
   own store, kept 24 hours. Sealing is in from the start — it is small, and a clip in the clear
   would need a decision of its own.
2. **Built** (D262–D264, 2026-12-05): the `text-to-video` task in the engine, with its own deadline
   and PyAV's encoder (decided with S23), against a fake pipeline. The engine's locked set gains PyAV
   in `tools/pytorch-lock`; the set's revision that holds it is PyTorch 2.15.0.3, with S24's packages.
3. The Mac test, through the pool.
4. The chat app: "make a video" with a progress stage (moved here by the owner, 2026-12-05: right
   after the Mac test).
5. The rental check, under a capped lease, and the supervisor reading the job table.
6. **Built** (D340, 2026-12-10, against a fake Gemini): hosted Gemini Omni — the
   Interactions translation (words, words and a picture to start from, reference pictures; sizes,
   3–15 s, its sound as it makes it), the runner starting it with a worker held only to start it and
   reading it by name, resuming after a restart, cancel and expiry; never started twice (written
   `STARTING` before its start is sent); reads backed off and paced per host
   (`videos.hosted_requests_per_minute`), in room of their own (`videos.max_hosted_running`);
   `price.video_per_second` by the clip's shorter side, held at the worst case and settled once at
   the seconds asked (what Google bills; never past the hold) and the usage Google reports; a `5xx`
   to a start never sent again; every started clip charged once, by the database write that ends its
   job (kept, failed, started over, lost or removed), never by a run;
   whether the key may use it, said on the job and once as an event. Its
   API was read on 2026-12-10 (the decision row's sources); the live check — one 4 s 720p clip,
   about $0.35 held and $0.28–0.31 charged — is the owner's to approve.
7. **Built** (D325, 2026-12-10): the SDK's video calls, the console's jobs and
   storage, and Try a model. The SDK's start, look, fetch and removal, sync and async, with
   `wait_for_video` (2 s after a change, half as long again while nothing changes, up to 30 s; a
   deadline; a progress callback; `VideoFailed` and `VideoWaitTimedOut`); the Videos screen on
   `GET`/`DELETE /pool/videos`, which gains the limits a job is held to; Try a model's clip with the
   typed key, its Stop leaving the job running for the Videos screen to remove.
