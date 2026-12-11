# S23 — Questions about a video, answered on the pool's own machines

> Status: **Step 1 built** (2026-12-04): D249 (up to 16 pictures in an answer) and D250 (the SDK's
> video helpers). **Step 2 built for the comparison** (2026-12-11, D-VIDEO-READ; the owner: "lets test
> video in S23"): the FLUX 3 reader reads a clip as video, decoded by PyAV in a fenced child of the
> engine; the SDK's `ask_about_video(..., as_video=True)` and `tools/video-comparison` ask the same
> clips both ways. Not yet run on the real model — the live comparison is next. Part of the [feature list](README.md). Builds on D243 (a picture build's own reader answers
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

## Design (proposed): two steps, the first on today's path

### Step 1 — frames as pictures, today's path

The app (or the SDK, or the chat app) takes frames from the clip — say one a second, up to 16 — and
sends them as pictures in one chat message, with the times they were taken in the text.

- **The FLUX 3 reader takes 4 pictures today, not 16.** D243's answer task allows 4 pictures and
  4 MiB in all (`pytorch_tasks.json`), and 8,192 prompt tokens. Sixteen frames of 448 pixels' width
  are about 1,800 tokens — within the token limit — but over the count. So Step 1 **amends D243 (4)**:
  more pictures in an answer request where each is frame-sized (a bound on each picture's pixels as
  well as their number), counted by their pixels as now, and its memory measured on the Mac before
  the number is set. Until then Step 1 on the reader is 4 frames.
- **A hosted model is held more than it costs.** The router holds each picture sent to a hosted API
  at 3,000 tokens (`TOKENS_PER_PICTURE_SENT`), so 16 frames hold 48,000 tokens of a budget. Either
  small pictures are held by their pixels where the provider prices them so, or the helper sends
  fewer frames to a hosted model. Decided with the amendment.
- **The SDK's helper** `video_frames(path, every_s=1, most=16)` samples on the app's machine. It
  needs a decoder, and the SDK's only dependency is `httpx`: the decoder (PyAV) is an **optional
  extra** (`gpm-client[video]`), imported only when the helper is called — a decision of its own.

### Step 2 — video as video, on the pool's own builds

**Built (D-VIDEO-READ)** with the **FLUX 3 reader** as the first build that reads a clip — its
processor already holds Qwen3-VL's video processor, so nothing is downloaded. Qwen3.5-4B and MiniCPM-V
stay options, decided after the comparison. As built: a `video_url` part with a `data:` address,
one clip a conversation and no picture beside it; sent only to a build whose catalog entry lists
`video` **and** whose engine says it reads one; at most 16 MB, 60 s and 120 frames, their pixels
together held to D249's 4 MP (so the 8,192-token prompt limit stands: 4 MP of video is about 2,000
tokens after the temporal merge); counted as the pictures its frames are handed as; the sound named
`X-GPM-Dropped: audio` for every clip. What follows is the design as proposed.

- **The request:** vLLM's `video_url` part, with a `data:` address only — the pool still fetches
  nothing it is given (D224). Refused by name on a build that takes no video.
- **What a build accepts** (S8): `video` joins `image` and `audio`, so a request with a clip goes
  only to builds that take one.
- **Decoding, where the engine runs** (below).
- **Size:** a clip is limited by the pool's request size (24 MB by default) and by a count of
  seconds; the build samples frames by the model's own defaults, held to a fixed number of tokens
  so that what a request may take is known before it runs (D233's rule, as D243 did for words). The
  model's own video cap (about 12,000 tokens for Qwen3-VL) is over D243's 8,192-token prompt limit:
  the video's tokens are held within that limit, or the limit is raised for video by the same
  amendment, on a measured memory count.
- **Kept answers** (D245): an answer about a clip is chat, which D245 keeps only where the app says
  `X-GPM-Cache: use`. The SDK's video helper says so, since its question is asked without sampling.
- **The sound is not dropped silently.** A clip sent bare to a model that does not hear is answered
  with `X-GPM-Dropped: audio`, as other dropped parts are named.

### What Step 2 gives that Step 1 does not (the owner asked, 2026-12-04)

| | Step 1: frames as pictures | Step 2: video as video |
|---|---|---|
| Who takes the frames | The app's machine (it needs a decoder) | The engine's machine; the app sends the file |
| Tokens per frame | A whole picture's worth each (about 225 at 360p) | About half: the model's video encoder joins two neighbouring frames into one patch |
| Frames for the same cost | 1 a second | 2 a second — so a short movement between two frames is seen |
| Motion | Inferred from still pictures | Encoded: the patch spans two frames |
| Time | Written into the prompt in words | The model's own timestamps, in the form it was trained on — better for "when does…" |
| Which models | Every vision model, hosted ones too | Only builds that accept video |

Step 1 stays useful after Step 2 (and Step 2 is built only if it answers better): it is how an app asks a hosted model, or any picture model, about
a video. Step 2 gives better answers about motion and time on the pool's own builds, for the same
number of tokens.

### Decoding: PyAV, in a child process of the engine

The owner's rule: it runs where the engine runs. Proposed:

- **PyAV** joins the engine's locked set (a decision, as torchvision did in D240). Its wheels carry
  FFmpeg's libraries inside them, so nothing is installed on the host beside the engine. torchcodec,
  the alternative, needs FFmpeg installed on the machine by other means, which the agent does not do.
- **Decoded in a child process**, handing the model frames and their times. A child process contains
  a crash, not a compromise; FFmpeg can follow references inside a file (playlists, concatenation
  lists, external data references) to read local files or fetch addresses, which would break D224's
  "the pool fetches nothing it is given" from inside the engine. So the child:
  - is given the clip's **bytes in memory, never a path**, and opens them with the container and the
    codec **forced from a short list** (MP4 and WebM; H.264, VP9, AV1) — nothing else is probed;
  - checks the dimensions, duration and frame count from the header against the bounds **before**
    decoding a frame;
  - runs with an **empty environment** (no `HF_TOKEN`, no credentials) and no network where the
    platform can deny it;
  - is killed at a time limit, and by its parent when the memory it is seen to hold passes a bound —
    the parent watches, since an address-space limit is not reliably enforced on macOS.
- This **amends D216 (3)**'s named residual risk and the host agent's spec (§4): the engine parses one
  more kind of untrusted input, in a child under these rules.
- The frames go to the model's own video processor with their times, so its sampling and timestamps
  are its own.
- *(As built: H.264, HEVC — a phone's own — VP8, VP9 and AV1 (dav1d); MP4/MOV and Matroska/WebM. On
  macOS `sandbox-exec` runs it under a profile built from nothing allowed — its own Python and the
  system's libraries read, nothing else read, written, run or reached, no system service, other
  process or hardware property looked up. No Linux host reads a clip in this release: it needs a
  seccomp filter, a later stage. One
  reader at a time, killed with anything it starts; why it refused a clip reaches the app only in
  the server's words. It runs twice: before the build loads, for the header and the frame count;
  then to decode the frames the processor's own sampling picks.)*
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

None of these models hears. The SDK gains **`ask_about_video(path, question)`**, which sends the
same clip to transcription (the pool's Whisper, **with its times**) and then to the video model with
the transcript beside the video in the same question, the said lines placed by time beside the
frames. The model answers once, about both — one summary, not two answers stitched together. The
chat app uses it. Whether the Whisper builds take the clip as it is (MP4) or need its sound taken
out first is to check; if they need it, the helper's optional decoder takes it out. An app sending a
bare `video_url` gets an answer about what is seen only, said so by `X-GPM-Dropped: audio`.

## What it gives up

- Step 1 is an approximation of video, and needs D243's picture count raised; Step 2 widens the
  engine (one package, decoding in a hardened child) and waits on the comparison.
- The SDK gains an optional decoder for apps that want its video helpers.
- A long video does not fit one request; the app sends a part, or frames.
- No Hebrew quality is known for any of the candidates' video answers.
- A dedicated model costs memory beside FLUX 3 on the Mac.

## Still open

- **Downloads for the live check:** Qwen3.5-4B (about 9 GB) and MiniCPM-V (about 16 GB) — the owner's
  word before they are fetched.

## Unverified

- The reader's and the candidates' answers about video, and their memory while reading a clip, on the
  Mac.
- Whether a child process's memory can be bounded on macOS other than by its parent watching it.
- Whether the Whisper builds (whisper.cpp, vLLM) take an MP4's sound as it is.
- Qwen3.5's speed on the Mac's GPU; MiniCPM-V 4.7's design and whether it loads without remote code in
  transformers 5.24.1.
- The licence of the FFmpeg build inside PyAV's wheels, and an LGPL build for macOS and Linux.
- *(Read in transformers 5.24.1's source, 2026-12-11, not run: Qwen3-VL's processor takes frames
  decoded elsewhere with their metadata and writes their times from it; `cap_pixels_per_frame` unset
  warns once and is off.)*
- Hebrew quality of every candidate's answers about video.

## Build stages

1. A live check through the pool: one 10-second clip sent as 4 frames to the FLUX 3 reader.
2. Step 1: D243 (4) amended for frame-sized pictures (memory measured first); the SDK's optional
   decoder, `video_frames` and `ask_about_video`; the chat app's "attach a video" — frames plus the
   soundtrack's timed transcript, one answer.
3. The model comparison through the pool (after the downloads are approved), frames against video
   where a candidate takes video by its own processor — and the dedicated model as a build.
4. Step 2, built ahead of the comparison so it can be run (the owner, 2026-12-10; D-VIDEO-READ): PyAV
   and the hardened child decoder, the video part, `inputs: [image, video]`, `X-GPM-Dropped: audio`,
   the fit count, tests against fakes. Kept only if the comparison shows video as video answering
   better than frames.
5. The live comparison on the Mac, through the pool: the FLUX 3 build's catalog entry gains
   `inputs: [image, video]`; `tools/video-comparison` asks the same clips and questions, Hebrew
   included, as frames and as video, and sets latency and answers side by side.
