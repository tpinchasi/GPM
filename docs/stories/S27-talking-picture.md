# S27 — A talking picture: one picture and some words, spoken in a cloned voice, made into a video

> Status: **proposed** (2026-12-11); **the owner answered its open questions on 2026-12-11** (see
> [The owner's answers](#the-owners-answers-2026-12-11)). **Stages 1 and 2 built** (2026-12-11,
> D-TALK-AUDIO and D-TALK-ENGINE): `input_audio` on a video job, and the engine's speech-driven
> pipelines with Kandinsky S2V's — tested against fakes only; the Mac test (question 3) still to
> run, by the owner. Nothing else in it is specification until its decisions are recorded. Part of
> the [feature list](README.md). Builds on S24 (speech in a voice
> from a sample: D253 to D255, D265 to D269, D319), S25 (video as a job: D256 to D264, D296, D297,
> D326, D327), S20 (the `pytorch` engine) and D266 (every spoken answer watermarked).
>
> **The owner's ask** (2026-12-11): "research lip-sync models and write the story for how to create
> a video from a picture + add voice from imprint".

## The story

An app has a picture — a photo of a person, or a drawn character — some lines for it to say, and a
short recording of the voice to say them in. It wants back a video of that picture speaking those
lines in that voice, the mouth moving with the words, in Hebrew as well as English.

The pool already does the two halves apart: it speaks text in a voice taken from a sample, and it
makes video clips as jobs. What it cannot do yet is make a clip **follow a given soundtrack**: no
model in the catalog takes speech in, and the video job has no field to carry it.

## Why

- **The owner asked** (2026-12-11).
- **The speech half works today, in Hebrew.** A speech request may carry its voice's sample itself
  (D319) or name a voice registered with consent (D253); the speech build reads Hebrew by first
  writing it in Latin letters, its stress decided (D275, D291), and every answer is watermarked
  (D266).
- **The video half's models cannot do it.** Wan makes silent clips; Kandinsky 6 makes its own sound
  but takes none in, and did not speak Hebrew when tried on 2026-12-10 (not yet in the records'
  facts, where its Hebrew is still listed unverified). A clip whose sound is made
  by the video model can never be in a chosen voice.
- **The open models that do it matured in late 2026.** Speech-driven portrait models went from
  research code to a pipeline in diffusers 0.43.0 — the engine's locked version — in November
  (below).

## What the research found (2026-12-11)

Two kinds of model answer the ask:

- **(a) Picture and speech to video.** One picture and a speech track in; a new clip out, the whole
  face (often the head, shoulders and hands too) moving with the speech. This is the ask.
- **(b) Lip-sync of a clip.** A clip and a speech track in; the same clip out with only the mouth
  redrawn. It needs a clip to start from — from a camera, or made from the picture first by any
  picture-to-video model.

**Language.** None of these models reads text: each hears the speech through an audio encoder, so
Hebrew works as well as that encoder learned to hear speech in general. **No model has any
published Hebrew result**, nor any for another Semitic language; every Hebrew line below is inferred
from the encoder. Encoders derived from **Whisper** (trained on about a hundred languages, Hebrew
among them) are the best sign; **wav2vec2 fine-tuned on English** is the worst; **Chinese wav2vec2**
is between, its models trained "mainly on English and Chinese".

### (a) Picture and speech to video

| Model | Licence (weights) | Weights, and memory at a useful size | Mac (MPS) | In diffusers 0.43.0 | Hears speech through → Hebrew outlook | Length, rate, size | Maturity |
|---|---|---|---|---|---|---|---|
| **Kandinsky S2V 1.0** — Lite (2B) and Pro (21B), each with a distilled build (16 steps, no guidance) [^ks2v-doc] [^ks2v-repo] [^ks2v-paper] | MIT; its video decoder is HunyuanVideo's, whose own licence is Tencent's (**to read**, below) | Lite: about 22 GiB (transformer 4.2, speech and text encoder 16.6, decoder 0.9, CLIP 0.5) [^ks2v-lite]. Lite distilled on one H100: 57 GiB peak, about 28 GB with the decoder tiled. Pro: 46–55 GiB peak with parts moved off the card | Not tried by anyone found; the repository asks for an NVIDIA card of 48 GB | **Yes**: `KandinskyS2VModularPipeline` (and `…Distilled…`), a modular pipeline. Its model classes are in the engine's class list; the two modular pipelines are not yet (§4) | Qwen2.5-Omni's audio tower, started from Whisper-large-v3 → **good**. Trained on about half English, a quarter Russian, the rest other languages (as the paper's data section was read) | 5 s chunks, each remembering the last; up to 300 s; 25 fps; 512-pixel sizes (512×768), HD 1280×768 on Pro | Paper 2026-10-13; diffusers PR merged 2026-11-03; 70 stars |
| **LongCat-Video-Avatar 1.6** (Meituan) [^longcat] [^longcat-mlx] | MIT | Transformer 31.7 GB (15.9 GB in 8-bit), Whisper-large-v3 3 GB, plus LongCat-Video's text encoder and decoder; examples run on two cards | Upstream no; a third party's MLX port peaked at about 47 GB at 480p on a 64 GB Mac | No: its own repository (`torchrun`, FlashAttention) → a container build | Whisper-large-v3 since 1.5 → **good**; the card tags English and Chinese and warns of differences by language | Over 10 minutes by continuing; 25 fps; 480p/720p; drawn characters and animals (1.5's notes) | 1.6 on 2026-11-15; LongCat-Video 9.9k stars |
| **InfiniteTalk** (MeiGen) [^infinitetalk] | Apache-2.0 | A 9.9 GB adapter on Wan 2.1 picture-to-video 14B (about 32 GB, plus an 11 GB text encoder); 19.5 GB in 8-bit; a low-memory mode | Issues asking unanswered | No: its own code | Chinese wav2vec2; "mainly English and Chinese"; Vietnamese reported "average" → **weak to fair** | 40 s by default, longer possible, colours drift after about a minute; 480p/720p; also dubs a clip | 2025-08; 8.5k stars |
| Wan 2.2 S2V 14B (Alibaba) [^wan-s2v] | Apache-2.0 | 32.6 GB + 11.4 GB + 1.3 GB; "at least 80 GB" on one card | Asked, open | No: the diffusers port was closed unmerged (PR #12258) | wav2vec2 fine-tuned on English; other languages "hard", say its makers → **weak** | Follows the audio; 480p/720p; body and camera move | 2025-08; 19.5k stars |
| HuMo (ByteDance) [^humo] | Apache-2.0 | 1.7B: 480p in 8 minutes on a 32 GB card; 17B too | Unknown | No | Whisper-large-v3 → **good** | **About 4 s** (97 frames at 25 fps); longer degrades | 2025-09 |
| LTX-2.x, sound to video (Lightricks) [^ltx] | Free only under $10M a year in revenue | 19B and up | Diffusers lists the Mac | Its picture and words pipelines yes; sound to video only in Lightricks' own package | Its own audio encoder; Hebrew not among its listed languages | Chunked; 24/25 fps | Licence a hurdle; lip-sync not its aim |
| EchoMimic v3, StableAvatar, OmniAvatar, FantasyTalking, SoulX-FlashHead | Apache-2.0 or MIT (FlashHead's weights unclear) | 1.3B–14B | MLX port of EchoMimic only | No | wav2vec2 fine-tuned on English (or Chinese) → **weak** | Varied | 2025–2026 |
| **Rejected for a public framework** | HunyuanVideo-Avatar (excludes the EU, UK and South Korea); Sonic (CC BY-NC-SA, non-commercial); Hallo3 (a non-commercial face detector) and Hallo4 ("audio must be in English") | | | | | | |

### (b) Lip-sync of a clip

| Model | Licence | Weights, memory | Mac (MPS) | Diffusers | Hears speech through | Face size | Maturity |
|---|---|---|---|---|---|---|---|
| **MuseTalk 1.5** (Tencent Music) [^musetalk] | MIT, its parts MIT, Apache or BSD (trained on a dataset whose owners it says to ask) | 3.4 GB; about 4 GB in half precision | An open pull request (#434): a 30 s 720p clip in about 10 minutes on a 32 GB M5 MacBook Air, 12.3 GB peak | Its own code over diffusers' parts | Whisper-tiny, multilingual → **fair** | 256 px; real time on a V100 | 1.5 in 2025-03; 7.2k stars |
| **LatentSync 1.6** (ByteDance) [^latentsync] | Code Apache-2.0, weights OpenRAIL++ — **but its face detector, InsightFace's, is for non-commercial research only** and would have to be replaced | 5 GB; 18 GB on the card (1.5: 8 GB) | An open pull request (#359), in full precision; 512 px ran out of memory on a 32 GB Mac | Its own pipeline over diffusers' parts | Whisper-tiny → **fair** | 512 px | Quiet since 2025-06; 6.4k stars |
| **X-Dub** (Kling) [^xdub] | Apache-2.0 throughout | About 29 GB on disk, 21 GB on the card | No reports | No (DiffSynth) | Whisper-large-v2; measured in six languages, none Semitic → **good** | 512 px; drawn characters better than its private model | 2026-03; 244 stars |
| Rejected | Wav2Lip (research only; its authors sell a closed service), Diff2Lip (CC BY-NC), VidDub (no hosted service or API without permission), KeySync (built on a model whose licence stops at $1M revenue) | | | | | | |

**Picture → a silent clip → lip-sync** is a known recipe (MuseTalk's own README makes a clip from a
picture first), and its failure is known too: from a still picture looped as a clip, LatentSync
smears the lips and teeth while the cheeks and jaw stay frozen [^latentsync-375]. The clip must
already move, and only the mouth then follows the speech — not the brows, the nods, the breath.
Lip-sync models also find faces with a face detector, which often misses a drawn face.

### What this means

- **Only one model is in the engine's library**: Kandinsky S2V, in diffusers 0.43.0, MIT, hearing
  speech through a Whisper-derived encoder. The engine's rule for modular pipelines must still widen
  to take it (§4). Everything else is its own repository: a container build (D180) at best, on
  rented cards only.
- **(a) answers the ask; (b) does not on its own.** A picture-and-speech model moves the whole face
  with the speech from one picture; lip-sync needs a moving clip first and redraws only the mouth.
  (b) earns its place later, for a clip that already exists (dubbing).
- **Hebrew is untested everywhere**, and a native speaker's eye is the only judge until it is.

## Design (proposed)

### 1. The flow: picture, lines and a voice sample in; a speaking clip out

```
 app                                   pool
 ───                                   ────
 lines + voice sample ──► POST /v1/audio/speech ──► speech build (VoxCPM2 today), any machine
                     ◄── speech (WAV), watermarked
 [app may listen, or check `read_as`, and fix the Hebrew's pointing before spending a clip]
 picture + speech ─────► POST /v1/videos  {input_reference, input_audio} ──► job (202)
                                        job runner ──► a build that animates a picture from speech
 GET /v1/videos/{id} ◄─ progress
 GET …/content ◄──────── MP4: the frames, and the app's own speech as its sound
```

| Step | Where it runs |
|---|---|
| The picture | The app's; or drawn by the pool first (a picture model, prompted in English) |
| Lines → speech in the sampled voice | A speech build on the pool's own machines — never a hosted API (D269) — today the Mac. Seconds per line |
| Picture + speech → clip | A `text-to-video` build that takes a speech track: the Mac for the small model if it fits (below), else a rented NVIDIA card. Minutes to an hour |
| The clip's sound | The app's speech itself, put beside the frames — not made again, so the words are exactly the ones sent |

### 2. The simplest mechanism first: the app chains two requests

**Recommended.** The app makes speech, then starts a video job carrying the picture and that speech.
The pool gains one thing: **a video job may carry a speech track** (§3) for a build that animates a
picture from it.

What it gives the app and the pool:

- **Speech is cheap and video is not.** The app can hear the speech, or read how the Hebrew was read
  (`read_as`, D280), and fix a word's pointing before a clip costs minutes of a GPU.
- **Any speech drives it**: a real recording of the person, a dubbing track, speech from elsewhere.
  The video job does not depend on the pool's speech at all.
- **Nothing new is asynchronous, and no job holds two workers.** Speech stays a request on a speech
  build; video stays a job on a video build.
- **What waits in the pool is the spoken lines, not the sample meant for cloning.** Both are the
  person's voice: the track sits in the job's row, unsealed, while the job may run — up to six hours
  queued (`videos.max_queued_s`) — as a job's picture does (D257 (1), D258). A chained job would keep
  the sample there instead, which is what D319 set out never to keep, or would require a registered
  voice. The difference is real but smaller than it first looks.

What it gives up, plainly: **two calls instead of one**, and the speech goes back to the app and
returns (the speech build's WAV is about 96 KB a second: about 1 MB for ten seconds). The SDK hides
both with one helper (§6).

**The alternative, a chained job in the pool** — `POST /v1/videos` with the picture, the text and the
voice, the job runner calling the speech build itself — is one call, but: it keeps a voice sample at
rest for hours, or forces registration; it holds two kinds of worker, perhaps on two machines, for
one job; a job queued again after a lost machine would speak the lines again, perhaps differently;
and the app cannot check the speech before the clip. Not recommended; nothing in the recommended path
prevents adding it later.

### 3. The contract change: `input_audio` on a video job

Additions to `POST /v1/videos` (the contract version unchanged):

- **`input_audio`**: one speech track — in JSON a `data:` address (`data:audio/wav;base64,…`), in a
  form a file part — never a link. OpenAI's video API has no such field; this is the pool's own, as
  `reference_images` is.
- **Read by the header reader voices use, with a track's own bounds** (D253 (2), D319 (2)): WAV,
  FLAC or MP3, told by its first bytes and read from its header, **never decoded in the router**; 8 to
  48 kHz, one or two channels; at least 1 s (a voice sample's 5 s minimum is for cloning, not for a
  line) and at most `videos.speech_driven.max_seconds` (proposed 20; at most 60, the bound of the
  engine's own reader, D268 (2)); at most `videos.speech_driven.max_audio_mb` (proposed 12 — a 4 MB
  picture and a 12 MB track, each as base64, make about 21.6 MB, inside `pool.max_request_mb`'s
  24). Outside them, or too large, `400 invalid_field` naming `input_audio`, as a picture outside its
  bounds is.
- **The clip's length follows the track.** With `input_audio`, `seconds` may be left out: the clip is
  the track's length, its frames the track's seconds at the model's `fps` (D296), rounded up. **A
  speech-driven clip has its own bound**, `videos.speech_driven.max_seconds`, in place of
  `videos.max_seconds` and `videos.max_frames` (10 s and 241 frames by default), which keep bounding
  every other clip — so raising one never lets a Wan build be sent a clip its engine would refuse. A
  `seconds` sent shorter than the track is `400 invalid_field`; one longer is cut to the track. The
  job object's `seconds` is the track's, rounded up to whole seconds.
- **`prompt` becomes optional for such a job.** Today the router and the engine both require one; a
  speech-driven pipeline brings its own (a steady, natural speaker), which an app's `prompt`
  replaces.
- **It requires a picture.** `input_audio` without `input_reference` is `400 invalid_field` — every
  candidate animates a picture. (A clip to lip-sync is (b), a later stage.)
- **Only to a build that takes one.** The host's agent says which builds take a speech track, as it
  says which take reference pictures (D284) or are unguided (D326); where no ready machine's build of
  the model takes one, and none the pool could rent would, `400 input_not_accepted`, nothing written.
- **Consent**: `consent: true` beside `input_audio`, and the operator's switch (§7). Without it,
  `400 consent_required`, as for a voice.
- **The clip's sound is the track**, encoded as a build's own sound is (D297: AAC in an MP4, Opus in a
  WebM), from the samples the engine decoded, and the clip's frames end where the track does.
- **Kept as a job's picture is** (D257 (1)): in the job's row only while the job may still run, let go
  when it ends; the clip sealed to the app's key (D258).

The engine's side: the track is decoded by the speech task's decoder (libsndfile, held to its header,
D268 (2)), handed to the pipeline as the model wants it (Kandinsky S2V: one channel, 16 kHz, floats
in −1 to 1, by the engine's own resampler), and kept at its own rate for the clip's sound. The
engine's `frames` input means the whole clip for these builds, bounded by the task's shape for them
(up to 60 s at the model's rate); the pipeline draws it 125 frames at a time.

### 4. The engine and the catalog

- **A new list on the `text-to-video` task, `speech_driven`**: pipelines whose call takes a speech
  track that the clip follows, each read in the library's own source, each a decision — as `sound`,
  `start_picture` and `reference_pictures` are. First: `KandinskyS2VModularPipeline` and
  `KandinskyS2VDistilledModularPipeline`, which also join the task's `pipelines` and
  `in_turns.pipelines`, as D297's did.
- **The task's first modular video pipelines, so D239 widens.** The engine runs modular picture
  pipelines (FLUX 3's), but D239 (1) admits only those whose blocks give `images` and need nothing
  but a `prompt`; these give `videos` and need a picture and a track. `tools/pytorch-classes` reads
  them into `pytorch_classes.json` under `text-to-video`, with the inputs they take. A request is
  stopped at the scheduler's `step`, as D310 stops a modular picture.
- **Memory: the card's work by the chunk, the frames by the clip.** The pipeline draws 5 s at a time,
  each chunk remembering the last, so what the model's work takes on the GPU is one chunk's (125
  frames at its size): D263's figure for these builds is keyed by pixels and frames per chunk. **The
  frames handed back are not**: D263 (2) counts them at 32 bytes a pixel a frame, for the whole clip —
  about 12.6 MB a frame at 512×768, so 20 s (500 frames) is about 6.3 GB, beside the GPU's share on a
  Mac. Running the pipeline's blocks a chunk at a time and encoding each chunk as it comes would bound
  that too (its makers say the blocks run on their own); not proposed for the first build. A machine
  rented for such a build is sized the same way: one chunk on the card, the whole clip's frames in
  its memory (D295).
- **In turns** (D262's always): the speech-and-text encoder (Qwen2.5-Omni's thinker, 16.6 GiB) loaded
  for the prompt and the track, then freed; the drawing half (about 5 GiB) held.
- **A tiled decoder.** The decoder's pass takes about 33 GiB at 512×768 untiled — under the Mac's
  budget alone, over it beside the drawing half and the frames. diffusers' HunyuanVideo decoder can
  decode in tiles, at the cost of faint seams the makers mention. A build says so in the catalog
  (`decode_in_tiles`); since it changes what the engine does, it is sent to the agent with the build,
  and an agent too old to know it is not sent such a build, as `quantized` is held (D292).

A catalog entry (the shape S25's builds use, one key new):

```yaml
- tag: talking-lite
  engine: pytorch
  task: text-to-video
  dtype: bfloat16
  fps: 25                       # D296: the model's own rate
  steps: 16                     # D327: the distilled build's own
  unguided: true                # D326: distilled, no guidance
  decode_in_tiles: true         # new: the decoder in tiles, for a smaller peak
  weights: { hub: kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers, revision: <40 hex digits> }
```

Whether a build takes a speech track is read from its pipeline, as a picture is — never stated in the
catalog, so it cannot be claimed of a build that would ignore it.

### 5. Memory, the Mac and rented cards

| Build | Weights | Peak, by its makers | The Mac (48 GB; the agent's budget about 38.7 GB) | Rented |
|---|---|---|---|---|
| Lite distilled (2B) | About 22 GiB; drawing half about 5 GiB in turns | 57 GiB on an H100 with everything held; about 28 GB with the decoder tiled | **Possible, unproven**: in turns, the drawing half, a tiled chunk and the frames (§4) should fall under the budget; Kandinsky 6 in turns was estimated at about 21.7 GB. Speed unknown: on an H100 it takes 8.7 s for each second of clip; if the Mac were 20 times slower — a guess — 10 s of clip would take half an hour | One 48 GB card with tiling, or 80 GB without |
| Pro distilled (21B) | About 42 GB transformer | 46 GiB at 512×768, 55 GiB in HD, parts moved off the card | **No.** GPM's 8-bit builds (D292) are refused for a modular pipeline, so even that would need a decision | One 80 GB card: 41.5 s for each second of clip at 512×768 on an H100 |
| LongCat-Video-Avatar 1.6 | About 40 GB with its parts | Examples on two cards | No (the MLX port needed 47 GB of a 64 GB Mac) | Two cards, or one 80 GB in 8 bits — a container build |

The speech build and the video build need not be loaded together: the app's chain runs one, then the
other.

### 6. The SDK and the chat app

- **`create_talking_video(model, picture, text, voice=…, speech_model=…, prompt=None)`** in both
  clients: speech first (`voice` a registered id or an inline sample, as D319), then the job with the
  speech as `input_audio`, returning the job; `wait_for_video` and `video_content` as today. It is
  the two calls, in the app's process; the pool sees two ordinary requests.
- A chat app's "make this picture say …", with the speech played before the clip is started.

### 7. Consent and safety

A picture of a real person made to say words they never said, in their own voice, is the misuse this
feature makes easy. The pool cannot know who is pictured or heard — the same reason D253 records who
attested consent rather than checking it. Proportionate rules, by what already exists:

- **The voice is covered at the speech step only when the pool made the speech**: off unless the
  operator turns it on, consent attested, a daily cap per app (D253, D319), every spoken answer
  watermarked (D266). A track made elsewhere — a clone from another tool — passes none of these. So:
- **The engine watermarks every speech-driven clip's sound**, whatever made the track, with the
  package every speech build already carries (D266), before it is encoded; no input or setting skips
  it. Speech the pool made is marked a second time (how two marks read together is to check).
- **A switch for speech-driven clips, off by default**: `videos.speech_driven.enabled`, and `shared`
  for the shared workload's app keys, as voices have; off, `403 speech_driven_off`. A pool that turns
  on voices does not thereby turn this on. A `workloads` list joins it when video jobs take a
  workload's key (they are `403 workload_key` in this release).
- **An attestation per job**: `consent: true`, meaning the people pictured and heard agreed, or are
  not real people. Recorded in the job's row as `consent: attested`, with the app and the key's hash,
  as D253 records a voice's.
- **A daily cap per app**, `videos.speech_driven.max_per_day`, counted as D319 counts inline samples.
- **The clip says it was made by a model**, in its file's metadata (a `comment` naming the pool and
  the model) — cheap, removable, and asked of some model licences (LTX-2's). An invisible video
  watermark is not proposed: no open one is in the engine's locked set, and one bolted on is a story
  of its own.
- **Not proposed**: checking faces against the voice, storing pictures, or refusing famous faces —
  the pool cannot do these well, and each would keep personal data for no use of its own.

### 8. Hebrew

- **The words are right before the clip starts**: the speech build reads Hebrew by first writing it
  in Latin letters, its stress decided; an app can point a word itself, and `read_as` shows how it
  will be read (D275, D280, D291). The clip uses that speech as it is.
- **The mouth is what is unknown.** The shapes that show most — lips closing for מ, בּ and פּ, lips to
  teeth for ו, ב and פ without their dot, rounding for וּ and וֹ — are shapes English has too; the
  throat sounds (ח, ע, the back ר) do not show. A model that learned speech in many languages has a
  fair chance; no one has measured it.
- **The check is a person**: a fixed set — three pictures (a photo facing forward, a photo turned, a
  drawing) by three Hebrew lines (a short one, one of about ten seconds rich in closed-lip sounds, a
  question) — judged by a native speaker, beside the same in English. A lip-sync score (SyncNet's,
  which reads the mouth and the sound, not the words) may be added as a number, not a verdict.

## What it gives up

- **Two calls, not one**, for the app (hidden by the SDK).
- **The spoken lines wait unsealed in the job's row** while the job may run, as its picture does.
- **One model is in the engine's library**, and even it needs the modular rule widened. The others,
  LongCat's above all, would come as container builds on rented cards — a second path to keep.
- **The Mac may be too slow**, as S25 found for video: then talking pictures are a rented-card
  feature.
- **No lip-sync of an existing clip** in the first stages — (b) waits for S23's step 2 (a clip read
  as video in the engine), which is itself built only if S23's comparison favours it, and a package
  of its own.
- **Clips of a person's likeness made on attestation alone**, as voices are.
- **A soundtrack of at most 20 s by default**, 60 at most without widening the engine's reader.

## Unverified

- Kandinsky S2V on the Mac at all: its decoder in tiles, its peak, its speed, and the Qwen2.5-Omni
  audio tower on MPS.
- **The licence of its video decoder**: the repository fetches HunyuanVideo's decoder, whose source
  carries Tencent's community licence (excluding the EU, UK and South Korea), while the diffusers
  builds are tagged MIT. **Kandinsky 6 (D297) has the same decoder**, so the question is open for
  the catalog already.
- The training-language shares of Kandinsky S2V (read from the paper by the research pass, not
  checked again here), and its drawn-character examples (on its project page, not seen).
- Any model's Hebrew, anywhere; Kandinsky 6's Hebrew result of 2026-12-10 is not yet in the records.
- Whether D266's watermark survives AAC in a clip, and how two marks on one track read.
- Whether the pipeline's blocks can be run a chunk at a time to encode frames as they come.
- InfiniteTalk's and Wan 2.2 S2V's speed on one card; HuMo's on the Mac.
- MuseTalk's and LatentSync's Mac pull requests (open, not merged); X-Dub's face detector's weights'
  licence.
- That the engine's resampler is good enough for the model's 16 kHz input (it serves speech today).

## Open questions for the owner

1. **The app chains two requests** (speech, then a video job with `input_audio`), not a chained job in
   the pool? *yes / no*
2. **Kandinsky S2V first** (the only one in diffusers)? *yes / no* (no = LongCat as a container,
   rented only)
3. **The Mac test**: Lite distilled, about 22 GiB downloaded, in turns with a tiled decoder, one 5 s
   Hebrew clip, the other large models stopped? *yes / no*
4. **A rented check**: Pro distilled on one 80 GB card, the same clips, under a lease capped at …?
   *a dollar figure*
5. **Consent**: an attestation per job, behind a switch off by default, a daily cap? *yes / no*
6. **Watermark every speech-driven clip's sound** in the engine, whatever made the track? *yes / no*
7. **Mark each clip as made by a model** in its file's metadata? *yes / no*
8. **The shared decoder's licence**: read it before Kandinsky 6 or Kandinsky S2V is offered as a
   default? *yes / no*
9. **A speech-driven clip's default length**: 20 s? *yes / a number up to 60*
10. **Lip-sync of an existing clip** (MuseTalk, MIT): *later / never*
11. **The SDK's one-call helper**: *yes / no*

## The owner's answers (2026-12-11)

1. **The app chains two requests:** yes — speech, then a video job carrying the track. The pool runs
   no chained job.
2. **Kandinsky S2V first:** yes.
3. **The Mac test:** yes — Lite distilled, about 22 GiB, one 5 s Hebrew clip. The owner runs it
   after merge; nothing was downloaded or run in building.
4. **The rented check:** under a lease capped at **$4** (stage 4, not yet).
5. **Consent:** yes — an attestation on each job, behind a switch off by default, with a daily cap
   per app.
6. **Watermark every speech-driven clip's sound:** **no.** The pool adds no mark to a talking
   clip's sound: speech the pool made already carries its own (D266), and a recording the app brings
   is left as it is. §7's engine watermark is not built.
7. **Mark each clip in its file's metadata:** no.
8. **The shared decoder's licence:** no — not read.
9. **The default length:** 20 s, and it "can go as high as the user wants": GPM sets no ceiling on
   `videos.speech_driven.max_seconds`. The model's own limit still holds on its engine (Kandinsky
   S2V hears at most 300 s, below), and nothing caps a track below what the operator set without
   saying so — the pool refuses to load settings whose track would not fit one request.
10. **Lip-sync of an existing clip:** later. Not built.
11. **The one-call helper:** yes, but **in the app's own video tool, not in GPM's SDK**: "consolidated
    with the video creation tool, simply with additional parameters. The tool behind the scene
    decides what to trigger" — the video tool of a chat app built on the pool, in its own
    repository. That tool chains speech and the video job; GPM's client gains nothing, and the
    pool's API stays two requests (answer 1). Stage 3's GPM half is dropped; the app's half is the
    app's.

### What building stages 1 and 2 found (2026-12-11)

Read in diffusers 0.43.0's own source, each correcting a line above:

- **The model's limit is 300 s, not 60**: the speech encoder's processor says it
  (`processor_config.json`: 4,800,000 samples at 16 kHz), and the pipeline refuses a track whose
  chunks (125 frames at 25 fps, 5 s) pass it. The engine reads it from the build's own files.
  At 512×768, 300 s is 7,500 frames handed back, about 94 GB of the server's memory (D263 (2)): an
  operator's bound past what a machine holds is refused there `does_not_fit`, said, not cut.
- **The pipeline cuts the frames down**: its decoder keeps `int(seconds × fps)` frames, while the pool
  asks the track's seconds at the rate rounded up — the engine takes either, one frame apart, and the
  sound is cut to the frames it got.
- **The decoder is the build's own** (`vae/` in the Lite distilled repository), not fetched from
  HunyuanVideo's; every component is in the one repository, tagged MIT.
- **The speech-driven repository holds no AudioSeal generator**: had question 6 been yes, a build
  would have needed a second repository for one. It was no, so a build is its one repository.
- **The default size is the pool's** (`videos.default_size`, 832×480 by default): an app asks
  512×768 (or the picture's own shape) for this model.
- **The pool has no "a build requires this" word**: a job without a track sent to a speech-driven
  build is refused by its engine, `engine_refused`. A model's builds are all speech-driven or none is,
  in practice; a catalog that mixes them should not.
- **No machine is rented for a track yet**: only an engine says a build follows one, and the
  supervisor reads the catalog, so a queued job carrying a track asks for no machine and a machine
  the pool could rent never counts for it. Renting for it, and sizing such a machine, is stage 4's.
- **Both S2V pipelines draw without a guidance number** (the guided one's guider draws at its own),
  so every speech-driven build is said `unguided` and the pool sends it none.
- **Not built in stage 2**: the build in turns — the speech-driven pipelines are not on the task's
  `in_turns` list, so the agent plans such a build whole (about 24 GB of weights for Lite
  distilled; whether it fits beside a clip on the Mac is what question 3's test finds), and the
  server refuses a plan saying otherwise; the stock classes with tiny random
  weights on the CPU (D297's check) — the tests use fake pipelines; the repository's commit — the
  catalog example leaves it to the operator.

## Build stages

Every stage's tests run with no GPU and no money: the fake engine and fake pipelines, as S25's did.
Live checks on the Mac run one at a time; any that rents waits for the owner's word and cap.

1. **`input_audio` on video jobs** (the pool's side). The header reader shared with voices, the
   track's bounds, the clip's length from the track under its own bound, `prompt` optional with a
   track, `consent`, the switch and the daily count, a job sent only to a build that says it takes
   speech, the track kept only while the job may run.
   *Tests*: WAV, FLAC and MP3 tracks of known lengths giving the right frames at 24 and 25 fps; a
   20 s track accepted while `videos.max_frames` stays 241 for a Wan model; each refusal by name (too
   short, too long, too large, wrong kind, a link, no picture, no consent, switch off, past the cap,
   `seconds` shorter than the track, no prompt without a track); a form and JSON alike; a fake agent
   saying no build takes speech → `input_not_accepted`; a job queued again after a lost host carrying
   its track; the row let go at the end; the count given back where no host took the job.
   *Live check*: on the owner's pool, a job with a track refused `input_not_accepted` (no build yet),
   and `speech_driven_off` with the switch off — no model loaded.
2. **The engine's `speech_driven` list and Kandinsky S2V's pipelines.** D239's rule widened to modular
   video pipelines, `tools/pytorch-classes` run for them; the track decoded and resampled for the
   model, kept for the sound and watermarked; the card's memory by the chunk and the frames by the
   clip; in turns; `decode_in_tiles` sent to the agent and held from an older one; the agent saying
   which builds take speech.
   *Tests*: a fake pipeline given one channel of 16 kHz floats in −1 to 1 and a picture; the clip's
   sound the track's, watermarked, cut with its frames; a 12 s track counted as one chunk on the GPU
   and 300 frames beside it; stopping at the scheduler's step; on the CPU, the stock classes with tiny
   random weights (as D297 was checked) make an MP4 with sound through the server's own code.
   *Live check*: **the Mac test** (question 3), through the pool, under the Mac's standing rules —
   asked first, as it loads close to half the Mac's memory; stopped after one silent kill; the other
   large model stopped meanwhile — one 5 s Hebrew clip, then the test set of §8 if it runs.
3. **The SDK's helper and a chat app's command.** *Tests*: against the fake pool, speech then a job,
   the inline sample never in the job; errors of either step raised as their own. *Live check*: a
   Hebrew line in a sampled voice, from a chat, to a clip played back.
4. **The rented check** (question 4): Pro distilled on one 80 GB card, the test set of §8, against the
   Mac's clips; a supervisor renting for a queued speech-driven job as for any (D315), sized by
   §4. *Tests*: the existing renting fakes with a speech-driven build. *Live check*: under the lease
   and cap the owner sets.
5. **Only if stage 4's Hebrew falls short**: LongCat-Video-Avatar as a container build (D180) on
   rented cards, the same test set. Its own story section and decision before any code.
6. **Later (question 10)**: lip-sync of an existing clip, once S23's step 2 has merged, if it is
   built — MuseTalk admitted as a package (as VoxCPM2's was, D265), its face detector's licence read,
   a clip and a track in.

[^ks2v-doc]: diffusers docs, Kandinsky S2V 1.0 — https://huggingface.co/docs/diffusers/main/en/api/pipelines/kandinsky_s2v (inputs, 5 s chunks at 25 fps, 33 GiB decode at 512×768, modular only); PR https://github.com/huggingface/diffusers/pull/15164; `KandinskyS2VTransformer3DModel` is in the engine's `agent/src/gpm_agent/pytorch_classes.json` for diffusers 0.43.0.
[^ks2v-repo]: https://github.com/kandinskylab/kandinsky-s2v (code MIT; one NVIDIA card of 48 GB, 80 GB for HD; per-second timings and peaks on one H100; VAE tiling about 28 GB; decoder from `hunyuanvideo-community/HunyuanVideo/vae`).
[^ks2v-paper]: arXiv 2610.19290, "Kandinsky S2V 1.0: Audio-Driven Avatar Video Generation", 2026-10-13 — https://arxiv.org/abs/2610.19290. Qwen2.5-Omni's audio encoder is initialised from Whisper-large-v3 (arXiv 2503.20215); Whisper-large-v3's languages include Hebrew — https://huggingface.co/openai/whisper-large-v3.
[^ks2v-lite]: https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers (licence MIT; component sizes).
[^longcat]: https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6 (MIT; over 10 minutes; 8 steps; two-card examples; English and Chinese tags) and https://github.com/meituan-longcat/LongCat-Video (1.5 replaced wav2vec2 with Whisper-large; stylised characters).
[^longcat-mlx]: https://huggingface.co/fedeinfe/LongCat-Video-Avatar-1.6-MLX-bf16 (a third party's port; M5 Max 64 GB, about 47 GB peak at 480p).
[^infinitetalk]: https://github.com/MeiGen-AI/InfiniteTalk and https://huggingface.co/MeiGen-AI/InfiniteTalk; languages: MultiTalk issue #76; Vietnamese: InfiniteTalk issue #24.
[^wan-s2v]: https://huggingface.co/Wan-AI/Wan2.2-S2V-14B; diffusers PR https://github.com/huggingface/diffusers/pull/12258 (closed); other languages: Wan2.2 issue #112.
[^humo]: https://github.com/Phantom-video/HuMo
[^ltx]: https://github.com/Lightricks/LTX-2 (`LICENSE-2`; `ltx-pipelines`' sound-to-video pipeline).
[^musetalk]: https://github.com/TMElyralab/MuseTalk, https://huggingface.co/TMElyralab/MuseTalk; the Mac: pull request #434; paper https://arxiv.org/abs/2410.10122.
[^latentsync]: https://github.com/bytedance/LatentSync, https://huggingface.co/ByteDance/LatentSync-1.6; its face detector: `latentsync/utils/face_detector.py`, and InsightFace's terms at https://github.com/deepinsight/insightface; the Mac: issue #48 and pull request #359.
[^latentsync-375]: https://github.com/bytedance/LatentSync/issues/375 (a still portrait looped as a clip; also out of memory on a 32 GB Mac).
[^xdub]: https://github.com/KlingAIResearch/X-Dub, https://huggingface.co/KlingTeam/X-Dub, paper https://arxiv.org/abs/2512.25066.
