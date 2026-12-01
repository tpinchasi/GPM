# S21 — Hosted APIs' pictures, speech and live voice: every capability a hosted API sells, held to a budget

> Status: **answered** (2026-12-01), **built and merged** (#132): D224–D228, gpm-server 0.67.0,
> gpm-client 0.15.0. **Live check** (2026-12-01, the owner's pool): the pool's own SDXL answered
> `/v1/images/generations` by translation (1024², 125 s from a cold load, nothing charged); a Gemini
> picture was refused 404 by Google — its compatible picture path is Imagen's alone — and nothing
> was charged. OpenAI's pictures, speech and live voice wait for an OpenAI key on the pool. Part of the [feature
> list](README.md). Builds on S11 (hosted model APIs, D164–D167), S8 (models beyond chat, D142),
> D176 (prices proposed), S20 (the `pytorch` engine) and D223 (the Gemini preset).
>
> **The owner's answers** (2026-12-01), and what each became:
> 1. Scope — "all now": pictures, speech, **live voice** (D227) and OpenRouter's pictures (D224 (4))
>    now. **Video is not served**: OpenAI shut its video API down on 2026-09-24 and Google's
>    compatible endpoint has none — nothing sells video in this format (D224 (5)).
> 2. A picture answered by link — "get the link and download": the pool fetches it into the
>    answer, under rules that keep the fetch off the pool's own network (D226).
> 3. The pool's own machines on the same path — "do it now": a `pytorch` text-to-image build
>    answers `/v1/images/generations` by translation, hosted APIs taking what it cannot (D228).
> 4. Speech priced per second — "overcharge": held and charged the longest the text could take
>    (D225 (2)).
>
> The design below is as proposed; where the decisions differ, the decisions hold.

## The story

An operator has added a hosted API — OpenAI, Gemini, Together, DeepInfra — and ticked an image
model or a voice. An application asks the pool for a picture (`POST /v1/images/generations`), an
edit of one (`POST /v1/images/edits`) or speech (`POST /v1/audio/speech`), with the pool's one URL
and key, as it asks for chat. The pool sends it to the provider, holds the worst it could cost
against the app's budget before it goes, and charges what it did cost.

## Why

- **The owner asked** (2026-11-30): having added Gemini and ticked `gemini-3-pro-image`, they
  tried the bedtime picture and found the pool had no path for it — "that's a gap. I should be
  able to use all the hosted capabilities".
- **Today the `openai-api` engine passes six paths:** chat completions, completions, responses,
  embeddings, transcription and rerank (`openai_api.INFERENCE_PATHS`, `TRANSCRIBE_PATHS`,
  `RERANK_PATHS`). Anything else is refused before it reaches a provider. A hosted image model can
  be ticked in the console (its `serves` defaults to chat and embeddings), and nothing can use it.
- **The same OpenAI-format paths are served by most hosted APIs** (their documentation, read
  2026-11-30):

  | Provider | `/images/generations` | `/images/edits` | `/audio/speech` |
  |---|---|---|---|
  | OpenAI | gpt-image (2.6 …1-mini), dall-e | gpt-image; JSON (`images[]`) or multipart (`image[]`, `mask`) | tts-1, tts-1-hd, gpt-4o-mini-tts (all three shut down 2027-01-06) |
  | Google Gemini (compatible API) | Imagen models only — the path is Imagen's `predict`; Gemini's own picture models answer 404 there (live check, 2026-12-01) | not stated | not served |
  | Together AI | FLUX and others; `width`/`height`, `steps`, `seed`; `response_format: base64` | — (image-to-image on generations) | Kokoro, Orpheus, Cartesia |
  | DeepInfra | FLUX and others; `b64_json` only | listed | at `api.deepinfra.com/v1/audio/speech` |
  | Groq | — | — | Orpheus |
  | xAI | grok-imagine; URLs | yes | (a TTS price is listed; path not read) |
  | OpenRouter | at **`/v1/images`**, not `/images/generations` | — | `/audio/speech` |

- **What makes it more than three paths is the money.** The pool's guarantee is that nothing is
  sent past a budget (D165, D166): before a hosted request goes, its worst case is held; after, its
  real cost is charged. Chat is priced per token, and its worst case is the prompt plus
  `max_tokens`. Pictures and speech are priced otherwise:
  - **per image**, by size and quality (gpt-image-1-mini $0.005–0.052; gpt-image-2 up to $0.211;
    gemini-3-pro-image $0.134; xAI $0.02–0.04), or **per image token** with the counts in the
    answer's `usage` (OpenAI's gpt-image: $8–32 per million output image tokens; 272 tokens for a
    low square, 6,240 for a high portrait);
  - **per character** of the text spoken (tts-1 $15, tts-1-hd $30 per million), or per token of
    text in and audio out (gpt-4o-mini-tts), and the answer is audio bytes with **no usage** at all.

  A path the pool cannot price cannot be held to a budget, which is why "pass through every path
  the provider serves" is not the design: each kind comes with its way of being priced.

## Scope

**In:**
- `POST /v1/images/generations` and `POST /v1/images/edits` (JSON, and multipart with `image[]`
  and `mask`), streamed or not, to any `openai-api` host whose model serves them.
- `POST /v1/audio/speech`, answered as audio bytes or streamed.
- Two new kinds a model serves — **`image`** and **`speech`** — beside chat, embed, transcribe and
  rerank (D142), and a model's price for each.
- The console: image and speech models shown and priced from the public list; the SDK:
  `images(...)`, `edit_image(...)`, `speech(...)`.

**Out, for now:**
- **Video** (OpenAI's and Google's video models): a job started, polled and fetched later, priced
  per second — a different shape of request, for a later story.
- **Realtime** (WebSocket voice), **batch** and **files** APIs.
- **Image variations** (OpenAI retired the path).
- **OpenRouter's images**, which are at its own path (`/api/v1/images`) with its own fields; its
  speech is in.
- **Anthropic's format**: Anthropic sells no pictures or speech.

## Design

### The paths and kinds

- The `openai-api` engine claims the three paths, and `kind_of` gives `image` for both image paths
  and `speech` for speech. A model in the catalog says what it serves (D142): a model ticked as an
  image model serves `image`; the console proposes `serves` from the public list's `mode`
  (`image_generation`, `image_edit`, `audio_speech`) instead of chat and embeddings.
- `400 kind_not_served` where no build of the model serves the kind, as for transcription today.
- The router reads `model` from a multipart edit as it reads it from an upload (D143: once, in
  lower case, never from a file), and refuses a duplicated `model`, `n`, `size`, `quality` or
  `input` (`400 ambiguous_field`), since each sets the worst case.
- **Answers pass through untouched**: a picture as `b64_json` (or a link, below), speech as the
  provider's audio bytes with its `Content-Type`. Neither is ever held whole by the router where it
  streams; the response size is the provider's. A request body keeps `pool.max_request_mb` (24 MB
  by default; OpenAI accepts 50 MB edits).

### Pictures sent by link (question 2)

- **In a request** — an edit's `images[].image_url` that is a link, or a `file_id` — is refused
  `400 media_not_inline`, as a picture by link is refused in chat today: a link would make the
  provider fetch from wherever the app points it, and a `file_id` names the provider's files, which
  an app with no account there cannot have. A `data:` URL and a multipart file are accepted.
- **In an answer**, some models answer with a link to the provider's storage (dall-e, xAI, valid an
  hour). Proposed: pass it through as the provider gave it, and say so in the contract.

### Holding and charging (the core of the story)

A model's price gains what these kinds need. Every field is the provider's, proposed from the
public list (D176) and saved by the operator; none is a limit.

| Field | Unit | Proposed from the list's |
|---|---|---|
| `per_image` | dollars for one picture, **at the dearest size and quality the model offers** | `output_cost_per_image`, or its dearest `…_1K/_2K/_4K` |
| `image_input`, `image_output` | dollars per million image tokens | `input_cost_per_image_token`, `output_cost_per_image_token` |
| `per_million_characters` | dollars per million characters spoken | `input_cost_per_character` × 1e6 |
| `per_second` (speech) | dollars per second of audio | `output_cost_per_second` |

- **Pictures.** The hold is `n` (1 where unsaid, refused past the provider's 10) times `per_image`,
  plus the prompt as text input. That is the worst a request can cost however the provider prices
  it. The charge: an answer with a `usage` (OpenAI's gpt-image, OpenRouter) is charged by its
  counts at the token prices; one without is charged `per_image` for each picture in `data`. A
  streamed picture is charged from its `…completed` event's `usage`, its partial images included
  (100 output tokens each, OpenAI's guide). **A model with no `per_image` is not served** — the
  router could not hold its worst case.
- **Speech.** The text is known before sending, so a per-character price is exact: hold and charge
  `len(input) × per_million_characters / 1e6`. A model priced per second is held at the longest
  the text could take (characters at the slowest rate a voice speaks, at the slowest `speed` the
  request allows) and charged the same, since the answer says no length — **an over-charge by
  design**, shown as an estimate in the request log (question 4).
- `per_request` and every budget apply unchanged; a `plan: true` model counts nothing, as today.

### The pool's own machines (question 3)

The pool already makes pictures on its own machines — SDXL through `pytorch` on `/v1/predict`
(D178, S20). An app that wants a picture from "wherever is free" would need one path for both. The
router could answer `/v1/images/generations` from a `pytorch` text-to-image build too, translating
`prompt`, `n` and `size` into its `predict` inputs and its picture back into `data[].b64_json`, and
fall back to a hosted image model when the machines are busy — as chat falls back today
(`after_s`). Proposed as a later stage, not the first: it is translation, not passthrough.

### Console and SDK

- Ticking a model shows the fields its kind needs: per image (and the token prices where the list
  has them) for a picture model, per character or per second for a voice; proposed and labelled
  as today.
- `PoolClient.images(model, prompt, n=1, size=None, **extra)` returns the pictures as bytes;
  `edit_image(model, prompt, images, mask=None, ...)` sends them inline; `speech(model, text,
  voice, format="mp3", ...)` returns the audio bytes. Async twins. A new client minor version.

## What it gives up

- **Holds are generous.** A picture is held at the model's dearest size; speech priced per second
  is held at its longest. An app near its budget is refused a request that would in fact have
  fitted. The alternative — holding less than the worst case — breaks D165.
- **Providers that price pictures per megapixel or per step** (some on Together and OpenRouter)
  are served only once the operator sets a `per_image` that covers the largest size they allow.
- **Image answers can be large** (up to ten pictures of several megabytes in one JSON body); they
  pass through the router as they come.

## Questions for the owner (answered above)

1. **Is this the scope** — pictures (generate, edit) and speech now; video, realtime voice and
   OpenRouter's own image path later?
2. **A picture answered by link**: pass the provider's link through (proposed), or ask every
   provider for base64 so an app never fetches from the provider?
3. **Pictures from your own machines on the same path**, with hosted as overflow: a later stage of
   this story (proposed), or its own story?
4. **Speech priced per second**: hold and charge the longest the text could take (proposed: never
   under-charges), or charge only per-character voices at first?

## Unverified

| Assumption | What rests on it |
|---|---|
| Gemini's compatible API answers `/images/generations` with `data[].b64_json` and no `usage` | its pictures charged per image |
| A dall-e answer carries no `usage` | dall-e charged per image |
| Speech answers carry no usage anywhere (OpenAI's reference says none) | speech charged from the text |
| The public list's `output_cost_per_image` is the price at the model's default size | `per_image` proposed too low for larger sizes — the operator must check it |
| A key from a Google project without billing is refused `429` for models with no free tier (seen 2026-11-30 for `gemini-3-pro-image`; Google's body not yet read) | the live check of Gemini's pictures |

## Build stages

Built (2026-12-01): stages 1, 2, 3 and 5, and live voice (D227). Stage 4 waits for the owner.

1. **Paths, kinds and money** — the three paths on `openai-api`; `image` and `speech` kinds; the
   price fields; hold and charge; `ambiguous_field` and `media_not_inline` for the new fields; the
   fake hosted API learns the three paths. Contract and spec. Every test against fakes.
2. **Streaming and edits by multipart** — streamed pictures (partial images, the completed event's
   usage) and speech; multipart edits read as uploads are.
3. **Console and SDK** — proposals from the list's image and speech modes; `images`,
   `edit_image`, `speech`.
4. **Live check, smallest first** — one low-quality `gpt-image-1-mini` square (about half a cent),
   one Gemini picture (once the key's project has billing), one short `tts-1` sentence (well under
   a cent); each answer's cost against what the provider's usage page says.
5. *(Question 3)* **The pool's own picture models on the same path**, hosted as their overflow.

## What it touches

`engines/openai_api.py` and `engines/hosted.py` (paths, kinds, counts for pictures),
`router/app.py` (`_worst_case`, `_charge`, the multipart read), `config.py` (`Price`),
`hosted_prices.py` (proposals by mode), the console's models dialog, `client/` (three calls),
`docs/spec/app-contract.md`, `providers.md`, `hosts-routing-capacity.md`, the fake hosted API.
