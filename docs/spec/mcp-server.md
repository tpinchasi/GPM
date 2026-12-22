# Specification — The MCP server (`gpm-mcp`)

`gpm-mcp` gives any [MCP](https://modelcontextprotocol.io) client — a coding assistant in a
terminal, a desktop chat client, an agent framework — a pool's abilities as tools. It is **an app
of the pool and nothing more**: it knows one URL, one key — an app key or a workload's — and the
[app contract](app-contract.md), and reaches the pool only through the client SDK (`gpm-client`, app
contract §4). The decisions are D342, D343, D344 and D345, with D350, D351,
D352 and D353; the reasoning and the build plan are
[S28](../stories/S28-mcp-server.md). **The person and the agent's model see capabilities, never a
model's name**: each tool runs on the model the pool's operator chose for its operation and the
request's language (§8). What `gpm-mcp` 0.2.0 does is marked **built**; what is decided and comes
with a later stage says so.

## 1. The server

- **One command, `gpm-mcp`**, a package of its own (`mcp-server/` in the repository; a wheel in each
  release), built on `gpm-client` (0.24 or later) and the official MCP Python SDK (`mcp`, 2.3 or
  later within 2.x); Python 3.11 or later. It imports nothing from `gpm-server`.
- **Started by the client as a child process, spoken to over stdin and stdout only.** It opens no
  listener of any kind. Stdout carries protocol messages and nothing else; the server ends when its
  input closes. There is no HTTP transport.
- **Both eras of the protocol**: the stateless 2026-07-28 revision, and the handshake revisions
  2024-11-05 to 2025-11-25; the client's first request decides which. Its name and version are in
  the handshake's `serverInfo`, and in each 2026-07-28 result's `_meta`.
- **No state** between calls but the files it writes (§4) and what the pool said of the key's
  models when the server started (§8). Every call goes through one `AsyncPoolClient`, made when the
  server starts serving its client and closed when it stops.
- **Its log is stderr, one line a call**: the tool, the request's language, the outcome's reason
  (`ok`, or the refusal's), the seconds taken. Never the key, a prompt, a transcript, a file's name
  or its contents, or a model's name; the HTTP client's own lines and the MCP SDK's below a warning
  are not written.
- It spends only what its key may: the pool's hosted budget within its caps, and a machine rented
  under a lease the operator opened. It adds no budget of its own.

## 2. Settings and the key

Read from its environment once, at start. A setting it cannot use stops it with one line on stderr
naming the setting — never the key — and exit status 2.

| Variable | Default | |
|---|---|---|
| `GPM_URL` | `http://127.0.0.1:8080` | The pool's root, or its `/v1` address. `http` or `https`; **plain `http` only to this machine** (`localhost`, a loopback address); no user or password in it |
| `GPM_API_KEY` | — | The key — an app key or a workload's; or |
| `GPM_API_KEY_FILE` | — | The path of a file holding it, **readable by its owner alone** (refused otherwise, on POSIX systems). One of the two, not both |
| `GPM_MCP_FOLDERS` | the start folder | Folders inputs are read from (§4), separated as `PATH` is; each must be a folder, given whole (from `/` or `~`) |
| `GPM_MCP_OUTPUT` | `~/gpm-output` | Where results are written (§4); never the root, the home folder or a folder holding it |
| `GPM_MCP_MAX_FILE_MB` | 24 | The most of one file read into memory |
| `GPM_MCP_INLINE_PICTURE_KB` | 1024 | The largest picture file also returned inline; 0: none |
| `GPM_MCP_MAX_WAIT_S` | 600 | The longest a call waits for room in the pool (§5) |
| `GPM_MCP_KEEP_ON` | — | `owned` or `no_hosted`: sent as `X-GPM-Keep-On` with every call that takes it |

No setting names a model: the key's workload decides which models it may use, and the operator which
is best for each operation (§8). `GPM_MCP_MODEL_ASK`, `…_PICTURE` and `…_TRANSCRIBE` (0.1.0) are no
longer read; one still set is said once on stderr, and the server starts.

**The key's role.** An **app key** (the shared workload's: the configured one or a named one) or a
**workload's key** (`gpmw_`): the key decides the models, and so the tools (§8). A key the pool
minted for another role stops the server at start, naming the role: the admin key (`gpmx_`), a
provisioning key (`gpmp_`), an agent's key (`gpmg_`). For the shared pool the documented key is a
**named app key per installation** (`gpm app create <name>`, D193). The key is in no log line,
result, error or progress message; every text the server sends is also scrubbed of it.

## 3. The tools

**No tool takes a model.** Each runs on the pool's best model for its operation and the request's
language, within the key's models (§8); a tool whose operation has no best model for the key is not
offered at all. Each that takes text or a recording takes `language`, an ISO 639-1 code, which its
description asks the agent's model to pass whenever it knows it. The hints are hints: the client's
permission prompts are what put a person in the loop.

| Tool | Operation | Contract | Arguments | Answers | Hints |
|---|---|---|---|---|---|
| `list_capabilities` **(built)**, always offered | — | `GET /pool/status` (`status()`), read on each call | — | Each capability — *ask a question*, *ask about pictures*, *draw a picture*, *edit a picture*, *transcribe a recording* — with its tool, the languages with a model of their own, whether one serves every other language, the languages its input must be in, whether it is ready now and whether its tool is offered; machines ready, workers, whether the supervisor runs | read-only |
| `ask` **(built)** | `chat` | `/v1/chat/completions`, pictures as `data:` image parts | `prompt`, `pictures` (up to 8, §4), `system`, `max_tokens`, `temperature`, `language` | The model's words; facts: `answer`, `language`, `wait_s`, `cost_usd` | open-world |
| `draw_picture` **(built)** | `image` | `/v1/images/generations`; with `pictures` (1–4), `/v1/images/edits` as JSON, pictures inline | `prompt`, `pictures`, `mask` (with pictures), `size`, `n` (1–4), `seed`, `steps`, `negative_prompt`, `quality`, `language` | Each picture written (§4), its path and a `resource_link`, inline below the bound; facts: `files`, `inline`, `language`, `wait_s`, `cost_usd`, `links_left` | open-world |
| `transcribe` **(built)** | `transcribe` | `/v1/audio/transcriptions`, the recording uploaded as `recording.<kind>` | `recording` (a path, §4), `language` (sent with it), `prompt` | The transcript; facts: `text`, `language`, `wait_s`, `cost_usd` | open-world |
| `speak` (stage 2) | `speech` | `/v1/audio/speech` | `text`, `voice` (a build's own), `voice_sample` (§7), `format`, `speed`, `language` | The speech written to a file, never inline | open-world |
| `make_video` (stage 2) | `video` | `POST /v1/videos` | `prompt`, `start_picture`, `reference_pictures` (up to 3), `speech_track` (§7), `seconds`, `size`, `seed`, `steps`, `language` | The job at once (§6) | open-world |
| `video_status` (stage 2) | — | `GET /v1/videos/{id}`, `…/content`; `GET /v1/videos` | `id` (none: the key's jobs), `wait_s` | The job; once done, its clip written (§6) | idempotent |
| `delete_video` (stage 2) | — | `DELETE /v1/videos/{id}` | `id` | Whether it was removed | destructive |

Not offered: embeddings and ranking, `predict`, live voice, registering voices, questions about a
clip — each stays the SDK's.

## 4. Files in, files out

**In.** A picture, a recording (and, with §7, a voice sample or a speech track) is named by **its
path on the machine the server runs on**; the server reads it and sends it inside the request. A
picture may also be a `data:` address (base64). The agent's model never sees the bytes; the pool
may still send the request on — to a hosted API, or a rented machine whose operator can read it
(threat model T7) — unless `GPM_MCP_KEEP_ON` keeps it on the operator's machines.

- **Only from the folders it may read**: those named in `GPM_MCP_FOLDERS`, and, in the output folder,
  the files the server itself wrote there, by the names it gives them (to edit a picture it drew).
  Unset, the folder the client started it in — **unless that is the file system's root or the home
  folder itself**, never read unless named; then only the server's own files. A path's real place,
  every link resolved, must be inside one of them, so a link out of a folder is not followed. A
  relative path is read from the first folder; `~/` is the home folder.
- **A file, at most `GPM_MCP_MAX_FILE_MB`**, checked before it is read; a path holding a NUL is refused.
- **Its kind by its first bytes, before anything is sent**: a picture PNG, JPEG or WebP; a recording
  WAV, FLAC, MP3 (or MPEG audio), Ogg, WebM (Matroska) or MP4 audio; a voice sample or speech track
  WAV, FLAC or MP3. Anything else is refused with the pool asked nothing.
- A recording is uploaded named by its kind (`recording.wav`), never by the person's file name.
- The pool's own bounds (`pool.max_request_mb`, a picture's 4 MB) are the pool's: its `413` or
  `invalid_field` comes back as it came.

**Out.** Every picture (and speech answer and clip, §6) is written to the output folder — the
folder itself made owner-only where the server makes it — as an owner-only file under a name no file has,
`picture-20261211-153012-1.png`, created exclusively: **nothing is ever overwritten**. The result
says the path in text and as a `resource_link` (`file://…`, its type and size). **A picture is also
returned inline** (`image` content) where its file is at most `GPM_MCP_INLINE_PICTURE_KB`; past it, by path alone, and a line saying so. The server never
resizes a picture. Speech and clips are never inline.

## 5. Errors and waiting

**The pool's refusal is a tool error** (`isError: true`) the model can act on: its text says the
status, the reason and the pool's words, then what to do; `structuredContent` is
`{status, reason, detail}`, with `limit` and `retry_after_s` where the pool said them.

| The pool says | What the tool says to do |
|---|---|
| `404` and `400` about the model chosen (`model_not_in_pool`, `model_not_in_workload`, `kind_not_served`) | Said as the capability, never the model: the operator's choice for it must be fixed (`pool.best`, or the workload's) — tell the person |
| `400 input_not_accepted` | The model chosen for the capability does not take what was sent: send it without pictures, or tell the person |
| `400` (`invalid_field`, `unsupported_feature`, `media_not_inline`, …), `413` | Change the call: another value, a smaller file |
| `429` (with its `limit`), `507 app_voices_full` | A limit of this key: wait, or delete a kept clip; never sent again |
| `507` (`store_full`, `store_unwritable`) | The pool's store is full: try later |
| `503` that waiting can help, or the pool not answering | **Waited for**, as the SDK waits, up to `GPM_MCP_MAX_WAIT_S`; each wait sent as a progress notification — `progress` the seconds since the call began, `total` the bound, its reason as the message; then a tool error naming the last reason (`pool_unreachable`, naming the address, where the pool never answered) |
| `503 no_lease`, `503 no_allowed_source`; `403` (`speech_driven_off`, `voices_off`, …) | Not waited for: an operator must act |
| `504` | Too long; never sent again. Said as the capability ("the pool's model for asking a question did not finish …"): the pool's words name the build and the host |
| An engine's or hosted API's own refusal, relayed (OpenAI's `error` object, no `reason` of the pool's) | Said as the capability with its status and the engine's `type` as the reason; its message is not passed on, as it may name the model |
| `401` | The person must fix the key's setting; the key is never shown |
| A request option the pool does not list (`GPM_MCP_KEEP_ON` on an older pool) | `option_not_honoured`, nothing sent |

The server's own refusals — no model for the request's language and none for every language
(`no_model_for_language`, naming the capability and the language), a language needed and not known
(`language_needed`), a prompt in a language the chosen model does not take
(`write_in_another_language`: "Write the prompt in English"), a file outside the folders, of the
wrong kind or too large, a mask with no pictures — are tool errors too, with nothing sent to the
pool. **No error names a model**: any other refusal of the pool's that quotes a name the pool said is
given with "the pool's model" in its place. Asking the pool what it serves — at start and in
`list_capabilities` — waits at most 15 s (or `GPM_MCP_MAX_WAIT_S`, if less), however long the
pool holds the request. An unknown tool — one not offered — and arguments the
tool's schema refuses are answered by the MCP SDK as tool errors as well.

## 6. Video, as a handle (stage 2)

`make_video` answers at once with the job (`id`, `status`, `expires_at`); its description says the
handle's lifetime (a finished clip is kept 24 hours). `video_status(id, wait_s)` says how it is
going and may wait up to `wait_s`, at most `GPM_MCP_MAX_JOB_WAIT_S` (1,500 s), sending the job's
`progress` out of 100 with its state as the message; once the job is done its clip is fetched and
written once, as `video-<id>` (the id's letters, digits, `_` and `-`) with the suffix its type gives,
and asked again returns that file. With no id it lists the key's jobs. A cancelled wait stops the
waiting, never the job; `delete_video` removes it. A start whose connection failed after sending
(`502 connection_lost`) is never sent again: the tool says to look with `video_status` and no id. A
video job reads no request option: `GPM_MCP_KEEP_ON` is not sent with one, and the tools say so.
For a picture made to speak: `speak` writes the speech, then `make_video` takes that file as
`speech_track` beside `start_picture`; the server chains nothing.

## 7. Consent for a voice sample or a speech track (stage 2)

`speak`'s `voice_sample` and `make_video`'s `speech_track` are refused by the server unless
`GPM_MCP_VOICES_AND_TRACKS=on` — on top of the pool's own switches (D319, D337). On, **the person is
asked on each call, by elicitation**, in the words of the attestation the pool records: for a sample,
whether the speaker agreed to this use of their voice; for a track, whether the people shown and
heard agreed, or are not real people. Only a yes sends `consent: true`; a no or no answer is a tool
error with nothing sent; a client that cannot ask is refused. The model has no `consent` argument.

## 8. The operator's best model, by operation and language (stage 3, built)

- **What the pool says** (app contract §3): `GET /pool/status` names each of the key's models with
  what it does (`models: {name: {kinds, inputs, outputs, languages?, ready, best_for?}}`, D389) and the operator's
  choice per operation (`best_for: {kind: [language or "default"]}` on each chosen model; `best:
  {kind: {default, by_language}}`, naming none). For a workload's key, the workload's models and its
  best; for an app key, the pool's (`pool.best`, hosts-routing-capacity.md §3.2). Of an operator's
  ordered list the pool says the model that is the answer now — its first ready one (D362).
  Video chosen by what a clip starts from (`best_for: {video: {input: [...]}}`) is no tool's here
  until `make_video` is built, which chooses by the job's input; it is never read as by language.
- **Read once, when the server starts serving its client**, before any request, waiting at most
  `GPM_MCP_MAX_WAIT_S` or 15 s, whichever is less. **Only the tools whose operation has a best model
  for the key are offered**; an operation with none is not, and the server never guesses one from
  the models that could serve it. A pool that does not answer then, or that does not say what its
  models do, leaves `list_capabilities` alone, saying why. A change the operator makes is offered
  after the client restarts the server.
- **Read again at each call**, for the model alone (D362): before a tool sends its request the
  status is read once more, bounded as at start, so a list's answer is the one of the moment — the
  big machine's model once it is up. Where it does not answer in time or refuses, the last word
  stands and the call goes on; the tools offered are still the start's.
- **The model of a call**: the best for its operation in the request's language, else the
  operation's `default`; with neither, refused (`no_model_for_language` naming the capability and
  the language, or `language_needed`). **The request's language** is `language` where the call
  gives it; else, for text, the one its script says — the script with the most letters, where it is
  one of a small table: Hebrew letters `he`, Arabic `ar`, Cyrillic `ru`, Greek `el`, Armenian `hy`,
  Georgian `ka`, Devanagari `hi`, Thai `th`, Hangul `ko`, kana `ja`, Han `zh`; Latin, or more Latin
  letters than any of these, or no letters, say none, and the default is used. Nothing heavier: no
  language-identification model or library. A recording's language is never guessed: `transcribe`
  with no `language` uses the default and sends none.
- **A model that takes some languages only** (its catalog `languages`, said as `languages` and as the
  entry's `input_languages`): a request in another language is refused, saying which to write it in
  (`write_in_another_language`: "Write the prompt in English (en) and call again"), with nothing
  sent; the agent's model translates, the server never does. A request whose language is not known
  is sent.
- **Never a name**: no tool description, result, progress message, error or log line carries a
  model's name; the facts carry no served model. The name is read from `models` and put in the
  request alone.

## 9. Versions

`gpm-mcp` has its own version, in the CHANGELOG's table and raised with every change to its source.
It requires `gpm-client` 0.24 or later (for `status()`) and `mcp>=2.3,<3`, and a pool that says
what its models do (gpm-server 0.139.0 or later; an older pool leaves `list_capabilities` alone).
