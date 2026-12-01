# S22 — Google's Gemini API in its own format, behind OpenAI's

> Status: **built** (2026-12-01), D231; gpm-server 0.72.0. The live check — a chat, an embedding
> and the owner's two `gemini-3-pro-image` pictures, about $0.30 — follows the merge. Part of the
> [feature list](README.md). Builds on S12 (Claude in its own format, D169–D170), S21 (hosted
> pictures, D224–D228) and D223 (the Gemini preset).

## The story

The owner wanted two pictures from `gemini-3-pro-image` through the pool. Google's OpenAI-compatible
API could not do it: its picture path is Imagen's alone (`404`), and its chat path made the picture
and then answered `400` "Unhandled generated data mime type: image/jpeg". The owner asked: "the
way we did claude … can we do the same here, so user use the same APIs?"

So Gemini is reached as Claude is: apps keep asking in OpenAI's format, and a `gemini-api` host is
sent Gemini's own format, its answer carried back.

## What an app sees

Nothing new. `POST /v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits` (JSON) and
`/v1/embeddings` with a Gemini model's name answer as they would from any provider:
`data[].b64_json` for pictures, OpenAI's chat answer and stream, a vector per input. A tool call
carries Gemini's thought signature in `extra_content.google.thought_signature`, as Google's own
SDKs expect; sent back as it came, the conversation goes on. What Gemini's format cannot say is
refused by name, or dropped with `X-GPM-Unsupported: drop`.

## How it is built

- The engine `gemini-api` (`engines/gemini.py`) serves no path natively: it **translates**
  OpenAI's chat, picture and embedding paths (`translate_gemini.py`), and the router asks it, as
  it asks S12's translation, what a request carries that it cannot, before choosing it. This
  hook is general: any engine whose provider speaks a format of its own can take OpenAI's paths
  the same way.
- The model is in Gemini's path (`models/<id>:generateContent`), so the body is never rewritten
  for its build.
- The key goes in `x-goog-api-key`.
- Every answer's `usageMetadata` is the charge: thinking as output, a picture by its image tokens.
- The *Google Gemini* preset is this engine, at `https://generativelanguage.googleapis.com/v1beta`.

## What it gives up

- **One picture to a request**, **no mask**, **no picture stream**, **no form upload** for edits.
- **Chat answers are text**: a picture model asked through chat answers in words.
- **The Interactions API**, which Google now calls the default, is not used: `generateContent` is
  still supported and documented field by field.

## Moving a saved Gemini host

A host saved at the compatible address (`…/v1beta/openai`, engine `openai-api`) keeps working as an
OpenAI-format API. To move it: remove it and add *Google Gemini* again, typing its key — a key is
used only at the address it was typed for (D171).
