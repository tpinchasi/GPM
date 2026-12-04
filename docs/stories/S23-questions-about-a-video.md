# S23 — Questions about a video, answered on the pool's own machines

> Status: **proposed** (2026-12-03), answered by the owner (2026-12-04), for review. Nothing is
> built. Part of the [feature list](README.md). Builds on D243 (a picture build's own reader answers
> chat requests), S8 (what a build accepts), D224 (media sent inside the request, never a link) and
> D245 (answers kept for a session).
>
> **The owner's answers** (2026-12-03): plan voice generation, video understanding and video
> generation together, then decide the order; stories for review before any code. (2026-12-04):
> both steps, Step 1 first; decoding by whatever is best, **as long as it runs where the engine
> runs**; propose a dedicated model with better latency or quality; the soundtrack is transcribed
> and the answer is **one summary of what is seen and what is said**.

## The story

An app sends a short video clip with a question — "what happens in this clip?", "when does the
door open?", "describe each person" — and gets an answer in words, from a model on the operator's
own machines, on the same chat path it already uses for pictures.

## Why

- **The owner asked** (2026-12-03): "video understanding".
- **Half of it is already loaded.** Since D243, the vision-language model FLUX 3 holds as its text
  encoder (a Qwen3-VL of about 4B) answers chat questions about pictures. The same model takes video:
  its processor has a video path, its chat template places video, and the checkpoint on the owner's
  Mac carries the video settings (checked 2026-12-03).

## What the research found (2026-12-03)

- **No standard format carries video in a chat request.** OpenAI's Chat Completions has text,
  picture, audio and file parts, and no video; OpenAI's own guide sends sampled frames as pictures.
  The common extension is vLLM's `{"type": "video_url", "video_url": {"url": ...}}`, which NVIDIA's
  and OpenRouter's services follow, with a `data:video/mp4;base64,...` address for a clip sent inline.
- **Ollama takes no video** in any model, Gemma 4 included, as of its latest releases. Gemma 4 itself
  takes video as frames (up to 60 s at 1 frame a second), but only through transformers or vLLM.
- **The engine cannot open a video file as installed.** transformers decodes video with torchcodec
  (which needs FFmpeg installed on the machine), falling back to torchvision's reader — removed in
  torchvision 0.28. The engine has torchvision 0.29.2 and no torchcodec, PyAV or decord.
- **What a clip costs.** Qwen3-VL samples 2 frames a second by default; a token covers 32×32 pixels
  across two frames — about 220 tokens a second of 360p video, about 880 of 720p — and one video is
  capped at about 12,000 tokens, longer clips scaled down rather than grown. Holding 12,000 tokens
  takes about 1.8 GB beside the model; what the vision encoder takes while reading them is not
  known yet.
- **The soundtrack is not heard.** Qwen3-VL has no audio input.

## Design (proposed): two steps, the first needs no new pool code

### Step 1 — frames as pictures, today's path

The app (or the SDK, or the chat app) takes frames from the clip — say one a second, up to 16 — and
sends them as pictures in one chat message, with the times they were taken in the text. The FLUX 3
reader already answers that. Nothing in the pool changes; the SDK gains a helper,
`video_frames(path, every_s=1, most=16)`, that does the sampling on the app's machine.

### Step 2 — video as video, on the pool's own builds

- **The request:** vLLM's `video_url` part, with a `data:` address only — the pool still fetches
  nothing it is given (D224). Refused by name on a build that takes no video.
- **What a build accepts** (S8): `video` joins `image` and `audio`, so a request with a clip goes
  only to builds that take one.
- **Decoding, where the engine runs** (below).
- **Size:** a clip is limited by the pool's request size (24 MB by default) and by a count of
  seconds; the build samples frames by the model's own defaults, held to a fixed number of tokens
  so that what a request may take is known before it runs (D233's rule, as D243 did for words).
- **Kept answers** (D245): a question about a clip is answered the same each time (no sampling), so
  it is kept for the session like a picture question.

### What Step 2 gives that Step 1 does not (the owner asked, 2026-12-04)

| | Step 1: frames as pictures | Step 2: video as video |
|---|---|---|
| Who takes the frames | The app's machine (it needs a decoder) | The engine's machine; the app sends the file |
| Tokens per frame | A whole picture's worth each (about 225 at 360p) | About half: the model's video encoder joins two neighbouring frames into one patch |
| Frames for the same cost | 1 a second | 2 a second — so a short movement between two frames is seen |
| Motion | Inferred from still pictures | Encoded: the patch spans two frames |
| Time | Written into the prompt in words | The model's own timestamps, in the form it was trained on — better for "when does…" |
| Which models | Every vision model, hosted ones too | Only builds that accept video |

Step 1 stays useful after Step 2: it is how an app asks a hosted model, or any picture model, about
a video. Step 2 gives better answers about motion and time on the pool's own builds, for the same
number of tokens.

### Decoding: PyAV, in a child process of the engine

The owner's rule: it runs where the engine runs. Proposed:

- **PyAV** joins the engine's locked set (a decision, as torchvision did in D240). Its wheels carry
  FFmpeg's libraries inside them, so nothing is installed on the host beside the engine. torchcodec,
  the alternative, needs FFmpeg installed on the machine by other means, which the agent does not do.
- **Decoded in a child process** with a time limit and a memory limit, handing the model frames and
  their times: a video decoder is a large parser of untrusted input, and a crafted file then crashes
  only that child, never the engine or its loaded models.
- The frames go to the model's own video processor with their times, so its sampling and timestamps
  are its own.
- **To check before admitting:** the licence of the FFmpeg build inside PyAV's wheels. Upstream's
  wheels include GPL parts (x264, an encoder decoding does not need); a public framework's default set
  should hold an LGPL build. S25 needs an encoder from the same package, so the two are decided
  together.

### Which model: Qwen3.5-4B proposed beside the FLUX 3 reader

The owner asked for a dedicated model with better latency or quality.

| Model | Size | What its card or paper reports | For | Against |
|---|---|---|---|---|
| FLUX 3's Qwen3-VL reader | 4B, already loaded | — | Costs no memory | An older generation; one model for drawing and reading |
| **Qwen3.5-4B** (proposed) | 4B, about 9 GB | Video-MME 76.9 without subtitles, 83.5 with | Same size, newer generation, video built in, Apache-2.0 | Part of its layers are a new kind of attention whose speed on the Mac's GPU is unknown |
| Qwen3.5-9B | 9B, about 19 GB | Video-MME 78.4 / 84.5 | Best quality that may fit the Mac | Memory: beside FLUX 3 and Gemma, likely not with a picture being drawn |
| MiniCPM-V (4.5's design) | 8B | A 3D resampler packs 6 frames into 64 tokens; a tenth of Qwen2.5-VL-7B's time on Video-MME | Latency: far fewer tokens per second of video | 4.7's design and numbers are unverified |

Proposed: **Qwen3.5-4B** as the dedicated model, and the live check runs the same clips and
questions, Hebrew included, through the FLUX 3 reader, Qwen3.5-4B and MiniCPM-V, comparing latency
and answers. The reader stays the default where the dedicated model is not loaded.

### The soundtrack: one answer about what is seen and said

None of these models hears. The app (the chat app, or the SDK's helper) transcribes the clip's sound
with the pool's Whisper, **with its times**, and sends the transcript beside the video in the same
question, the said lines placed by time beside the frames. The model answers once, about both — one
summary, not two answers stitched together. The pool needs no change for this; it is two requests it
already serves.

## What it gives up

- Step 1 is an approximation of video; Step 2 widens the engine (one package, decoding in a child).
- A long video does not fit one request; the app sends a part, or frames.
- No Hebrew quality is known for any of the candidates' video answers.
- A dedicated model costs memory beside FLUX 3 on the Mac.

## Still open

- **Downloads for the live check:** Qwen3.5-4B (about 9 GB) and MiniCPM-V (about 16 GB) — the owner's
  word before they are fetched.

## Unverified

- The reader's and the candidates' answers about video, and their memory while reading a clip, on the
  Mac.
- Qwen3.5's speed on the Mac's GPU; MiniCPM-V 4.7's design and whether it loads without remote code in
  transformers 5.24.1.
- The licence of the FFmpeg build inside PyAV's wheels, and an LGPL build for macOS and Linux.
- That the models' video processors take frames decoded elsewhere, with their times, as they take a
  file.
- What transformers 5.24.1 does with a frame's pixel cap (`cap_pixels_per_frame`).
- Hebrew quality of every candidate's answers about video.

## Build stages

1. A live check through the pool: one 10-second clip sent as frames to the FLUX 3 reader.
2. Step 1: the SDK's frame helper and the chat app's "attach a video" — frames plus the soundtrack's
   timed transcript, one answer.
3. Step 2: PyAV and the child-process decoder, the video part, `accepts: video`, the fit count, tests
   against fakes.
4. The model comparison through the pool (after the downloads are approved), and the dedicated model
   as a build.
