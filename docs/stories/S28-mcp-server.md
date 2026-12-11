# S28 — The pool's abilities as MCP tools: one small server any agent can start

> Status: **accepted** (2026-12-11): the owner answered all twelve questions "yes", every
> recommendation standing as written — recorded as D342 (questions 1–3, 11, 12),
> D343 (4–6), D344 (7–9) and D345 (10); the specification is
> [../spec/mcp-server.md](../spec/mcp-server.md). **Stage 1 built** (2026-12-11, gpm-mcp 0.1.0,
> gpm-client 0.24.0): the package, `list_models`, `ask`, `draw_picture`, `transcribe` — tested
> against fakes only; its live check in Claude Code still to run, on the owner's word. **Stage 3
> built** (2026-12-11, gpm-mcp 0.2.0, gpm-server 0.139.0; question 10, as the owner widened it the
> same day): `GET /pool/status` says what each of the key's models does and the operator's best model
> per operation and language (D350, D351); the server shows capabilities, never
> model names — no tool takes `model`, `list_capabilities` replaces `list_models`, only the tools
> whose operation has a best model are offered, and the `GPM_MCP_MODEL_*` settings are gone
> (D352, superseding §6's stage-1 defaults and the `enum`); a workload's key is taken
> (D353, superseding §8's refusal of it). Tested against fakes only. Part of the
> [feature list](README.md). Builds on the app contract
> ([../spec/app-contract.md](../spec/app-contract.md)) and its SDK (§4), S21 (pictures and speech),
> S24 (speech in a voice: D253, D319), S25 (video as a job: D256 to D259), S27 (a picture made to
> speak: D337) and D193 (named app keys).
>
> **The owner's ask** (2026-12-11): "Maybe we should expose MCPs for all our tools", then "yes write
> S28".

## The story

A person works with an agent — a coding assistant in a terminal, a desktop chat client, an app of
their own — and wants it to use the pool: ask a model the pool runs, look at a picture, draw or edit
one, speak some lines, transcribe a recording, make a clip. Today each program that wants this
writes its own glue against the SDK, and an agent that is not a Python program cannot use the SDK
at all.

The Model Context Protocol (MCP) is how agents are given tools today: a client starts a server,
asks it which tools it has, and lets its model call them. A small MCP server shipped with GPM,
holding one URL and one app key, would give every MCP client most of the pool with no glue.

## Why

- **The owner asked** (2026-12-11).
- **Every ability is already on the app contract.** Chat, pictures in chat, pictures drawn and
  edited, speech, transcription and video jobs are paths an app key reaches today, and the SDK
  calls each of them. The server adds no ability to the pool; it re-states the existing ones in a
  form agents read.
- **The server is an app, and nothing more.** It knows one URL, one key and the contract. It never
  holds the admin key, so it can never reach the control API, and it spends only what an app key
  may spend — the pool's hosted budget within its caps, and a machine rented under a lease the
  operator opened (D165, D315). The app boundary needs no change.
- **There are many MCP clients.** Terminal assistants, desktop chat clients and agent frameworks
  start local MCP servers the same way (§ What the research found). One server serves them all.
- **A chat app built on the pool (the owner's) could use it later**, as motivation only; it keeps
  its own tools for now, and nothing in the design is argued from it.

## What the research found (2026-12-11)

Read on the pages named, on 2026-12-11; what could not be confirmed is under [Unverified](#unverified).

**The protocol.**

- **The current revision is 2026-07-28.** The revisions released are 2024-11-05, 2025-03-26,
  2025-06-18, 2025-11-25 and 2026-07-28 [^versioning] [^changelog]. 2026-07-28 is **stateless**:
  every request names its revision in its `_meta`, there is no `initialize` handshake and no
  protocol session, and a client may ask `server/discover` for what a server supports. Revisions up
  to 2025-11-25 used the handshake; a client may speak both.
- **Transports: stdio and Streamable HTTP.** On stdio the client starts the server as a child
  process; the server "MUST NOT write anything to its stdout that is not a valid MCP message", may
  log to stderr, and should exit when its input closes [^stdio]. On Streamable HTTP a server must
  check `Origin` (answering 403 to one it does not accept), should listen on 127.0.0.1 when local,
  and should authenticate every connection [^http]. **Authorization is optional**; over HTTP it
  follows an OAuth 2.1 profile, while a stdio server "SHOULD NOT follow this specification, and
  instead retrieve credentials from the environment" [^auth].
- **What a tool returns** [^tools]: a list of content items — `text`; `image` and `audio`, each
  base64 `data` with a `mimeType`; a `resource_link` (a URI, a name, a type); or an embedded
  `resource` — and optionally `structuredContent`, a JSON value that must match the tool's
  `outputSchema` where one is given (the same JSON is then also sent as text). **Errors come in
  two kinds**: a malformed call or an unknown tool is a JSON-RPC error; a failure the model could act
  on — an API refusal, a bad value — is a normal result with `isError: true`, which clients should
  show the model. Tool annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`,
  `openWorldHint`) are hints that clients must treat as untrusted.
- **State across calls is a handle the model carries.** With no protocol session, a server that
  needs state "should do so by returning an explicit handle from a creation tool and accepting that
  handle as an argument on subsequent calls", saying the handle's lifetime in the tool's description,
  and answering an expired one with a tool error [^tools]. A video job's id is such a handle.
- **No size limit is set by the protocol** on a tool's result (none found on the pages read).
- **Progress**: a request may carry `_meta.progressToken`; the server then sends
  `notifications/progress` with `progress` (which must increase), an optional `total` and an
  optional `message`. A client cancels with `notifications/cancelled` [^progress].
- **Long-running work: the tasks extension.** Tasks came into the protocol as experimental in
  2025-11-25 and, in 2026-07-28, moved out of the core into an official extension,
  `io.modelcontextprotocol/tasks` [^tasks]: a server may answer a call with a task (`taskId`,
  `ttlMs`, `pollIntervalMs`); the client polls `tasks/get` until `completed`, `failed` or
  `cancelled` (or `input_required`, answered with `tasks/update`), and may send `tasks/cancel`. A
  server must **never return a task to a client that did not declare the extension**, so it needs
  a path for clients that did not anyway.
- **Elicitation**: a server may ask the person for input during a call — a form, or a link to
  open. In 2026-07-28 it is carried in the call's result (`resultType: "input_required"`), and the
  client calls again with the answers. A form must never ask for a password or an API key [^elicit].
  **Sampling** (the server asking the client's model) is deprecated in 2026-07-28 [^changelog].

**The official Python SDK** [^pypi] [^migration].

- **`mcp` 2.3.0** on PyPI (2026-10-02), **MIT**. Version 2.0.0 shipped on 2026-07-28 with the new
  revision; the 1.x line is still maintained (1.30.0, 2026-09-07). PyPI says Python 3.10 or later;
  the repository's README says 3.11 or later.
- **Its dependencies** (2.3.0): `anyio`, `httpx2` (pydantic's successor to httpx — not `httpx`),
  `jsonschema`, `mcp-types`, `opentelemetry-api`, `pydantic>=2.12`, `pyjwt[crypto]`,
  `python-multipart`, `sse-starlette`, `starlette`, `typing-extensions`, `typing-inspection`,
  `uvicorn`, and `pywin32` on Windows. The HTTP server stack comes with it even for a stdio server.
- In v2 the high-level server is **`MCPServer`** (`mcp.server.mcpserver`; it was `FastMCP`). Image
  and audio results keep their helpers; progress is `ctx.report_progress()`.
- **It does not implement the tasks extension yet.** Its migration guide: "This SDK does not
  implement the extension yet", and for status updates on a long-running tool, "Run the work inline
  in the tool handler and replace … with progress reporting".
- A separate project, `fastmcp` (4.2.8, Apache-2.0), wraps the protocol with more features; it is
  not the protocol's own SDK.

**The clients** (Claude Code and Claude Desktop, as the clients this was read for).

- **Claude Code** [^cc]: `claude mcp add --env KEY=value --transport stdio <name> -- <command>
  [args…]` (each `--env` pair before the name); scopes `local` (the default), `project` (a
  `.mcp.json` at the project's root) and `user`. **A `.mcp.json` expands `${VAR}` and
  `${VAR:-default}`** in `command`, `args` and `env`, so a key can stay in the person's environment
  and out of the file. It speaks 2026-07-28 to stdio servers that support it.
  - **Output**: a warning above 10,000 tokens; **at most 25,000 tokens by default**
    (`MAX_MCP_OUTPUT_TOKENS`); a text result over 50,000 characters is saved to a file the model
    reads instead (a tool may raise that to 500,000 with `_meta["anthropic/maxResultSizeChars"]`);
    **results with images are still held to the token limit.**
  - **Pictures**: a PNG, JPEG, GIF or WebP in a result is shown to the model inline, "scaled down or
    compressed" as needed, and its original saved to a file. Nothing is said of audio.
  - **Time**: a call in the main conversation that runs past **two minutes moves to a background
    task** and its result arrives when it ends; a call with no answer or progress fails after **30
    minutes on stdio** (5 over HTTP); the whole call is capped at about 28 hours unless set lower.
  - **Tasks**: supported from v2.1.304 (`tasks/get` every 2 s by default, clamped to 0.25–30 s).
  - **Elicitation**: shown as a dialog in the terminal.
- **Claude Desktop** [^desktop]: a server is an entry in `claude_desktop_config.json` (on macOS in
  `~/Library/Application Support/Claude/`), `{"mcpServers": {name: {command, args, env}}}`, read at
  start; its stderr is written to `~/Library/Logs/Claude/mcp-server-<name>.log`. A packaged bundle
  (`.mcpb`) can declare settings marked `sensitive`, entered masked and handed to the server in its
  environment [^mcpb]. The extension's client list marks tasks supported by Claude Code and
  Claude on the web, **not by Claude Desktop** [^matrix].

## Design (accepted)

### 1. The shape: a stdio server that is an app

```
 MCP client (an agent)                       gpm-mcp (child process)                 pool
 ─────────────────────                       ───────────────────────                 ────
 starts it, with GPM_URL, GPM_API_KEY  ──►  reads its settings from the environment
 tools/list                            ──►  the tools (§2)
 tools/call ask {model, prompt}        ──►  PoolClient.chat(...)            ──►  /v1/chat/completions
                                       ◄──  text, served model              ◄──  answer
 tools/call draw_picture {...}         ──►  PoolClient.images(...)          ──►  /v1/images/generations
                                       ◄──  the file's path (+ the picture)      (file written locally)
```

- **One command, `gpm-mcp`**, started by the client as a child process and spoken to over **stdio
  only**. It opens **no listener of any kind**, so there is nothing to authenticate and nothing for
  another program to reach.
- **Built on the client SDK and the official Python SDK.** Every call goes through `PoolClient`,
  so the server inherits the SDK's waiting for capacity, its typed errors, its read times sized from
  the pool's published waits (D321), and its video job calls. It imports nothing from `gpm-server`.
- **It holds no state.** The pool keeps video jobs, sealed to the key (D258); the server keeps
  nothing between calls but the files it writes (§3). A restart loses nothing.
- **Its log is stderr**, one line a call at most: the tool, the model, the outcome's reason code
  and the seconds taken. Never the key, a prompt, a transcript, a file's name or its contents.

### 2. The tools, and how each maps onto the app contract

| Tool | What it does | Contract | SDK call | Hints |
|---|---|---|---|---|
| `list_models` | The models the pool serves, and whether any machine is ready; with §6's addition, what each does | `GET /pool/status` (`model_set`, `capacity`, `supervisor`) | `status()` — new: the SDK reads the status only inside its own calls today | read-only |
| `ask` | A question to a model, with pictures where given (look at a picture) | `/v1/chat/completions`, pictures as `data:` image parts | `chat()`, `image_part()` | open-world |
| `draw_picture` | A picture from words; or, given one to four pictures, an edit of them | `/v1/images/generations`; `/v1/images/edits` (JSON, pictures inline) | `images()`, `edit_image()` | open-world |
| `speak` | Lines spoken in a build's own voice, a voice registered under the server's key (`voice_…`; none in the first build, §7), or a voice from a sample (§7) | `/v1/audio/speech` | `speech()` | open-world |
| `transcribe` | A recording turned into text | `/v1/audio/transcriptions` | `transcribe()` | open-world |
| `make_video` | Starts a clip from words, a picture to start from, up to three reference pictures, or a picture and a speech track (S27, §7); answers at once with the job | `POST /v1/videos` | `create_video()` | open-world |
| `video_status` | A job's state and progress; may wait for it a bounded time (§4); once done, fetches the clip to a file. With no id, the key's jobs | `GET /v1/videos/{id}`, `GET …/content`; `GET /v1/videos` | `video_status()`, `wait_for_video()`, `video_content()`, `list_videos()` | idempotent |
| `delete_video` | Removes a job whatever its state — a running one is stopped | `DELETE /v1/videos/{id}` | `delete_video()` | destructive |

- **Each tool takes `model`**, a name from `list_models`. Until §6's addition, the server's settings
  may name a default model per tool, so a person can say "draw a lighthouse" without naming one.
- **Every argument the contract takes is offered where an agent would use it** (`size`, `seconds`,
  `seed`, `steps`, a speech `format`, a transcription's `language`, …) and nothing else; the
  pool's own bounds are checked by the pool, which says why it refuses (§5).
- **Not offered in the first set**, each for a stated reason: embeddings and ranking (vectors and
  scores are of no use in an agent's conversation; an app that wants them uses the SDK); `predict`
  (a trained model's inputs are its own — a later tool could take them as JSON); live voice (a
  WebSocket session, not a call); registering voices (the SDK has no call for it, and registering a
  person's voice is a step a person should take in an app, not an agent mid-task); questions about a
  clip (the SDK's helper needs PyAV, whose FFmpeg carries GPL parts, D250 — a later question).
- **Annotations** as in the table: `list_models` read-only; every tool that may reach a hosted API
  or spend is open-world and not read-only; `delete_video` destructive. They are hints: the
  client's own permission prompts are what put a person in the loop.

### 3. Pictures, sound and clips: files in, files out

An agent's model may run far from the machine the server runs on — in the common case it is a
hosted model, and the client sends it what the tools return. Three facts decide the design: a model
cannot usefully write megabytes of base64 into a tool's argument; a client holds a result to a
size (Claude Code: 25,000 tokens by default, pictures included); and **whatever a tool returns goes
into the conversation, and so to whoever runs the client's model.**

**In: a file's path, or a small `data:` address.**

- A picture, a recording, a voice sample or a speech track is named by **a path on the machine the
  server runs on**; the server reads it and sends it to the pool inside the request, as the contract
  requires (`media_not_inline`). The agent's model never sees its bytes: a recording transcribed
  reaches that model only as its transcript. **The pool may still send it on** — to a hosted API, or
  to a rented machine whose operator can read it (the contract's §2, threat model T7) — as it may
  any app's request. A person who wants a tool's requests kept on the operator's own machines sets
  `GPM_MCP_KEEP_ON` (`owned` or `no_hosted`), sent as `X-GPM-Keep-On` with each call that takes it;
  a video job takes none (the job runner reads no request option), and its tools say so.
- A `data:` address is accepted too, for a client that hands its model small pictures that way.
- **Read only from folders the person named** (`GPM_MCP_FOLDERS`), and the output folder. A model
  steered by something it read (a web page, a document) could otherwise name `~/.ssh/id_ed25519` as
  a "picture". Unset, the folder the client started the server in — **unless that is the file
  system's root or the home folder itself**, which are never taken implicitly (a client may start a
  server in either). Links are followed only to files inside a named folder. *(As built, D343:
  of the output folder only the files the server wrote there are read, and an output folder that is
  the root, the home folder or holds it is refused at start.)*
- **Held to its kind by its first bytes before anything is sent**: a picture is PNG, JPEG or WebP
  (and a speech track or voice sample WAV, FLAC or MP3), as the pool will hold it; a recording to
  transcribe is one of the audio containers the transcription path takes. A file that is not what
  the tool expects is refused with the pool never asked. This alone keeps a key file from being
  sent as a picture.
- Size is the pool's to bound — it publishes no bound to apps, and an operator may change it
  (`pool.max_request_mb`, 24 MB by default) — so the pool's `413 request_too_large` or
  `invalid_field` is passed back as it comes. The server holds only its own ceiling on what it reads
  into memory, `GPM_MCP_MAX_FILE_MB` (default 24). Base64 makes a file a third larger, so at the
  pool's defaults a file sent inside JSON passes at about 18 MB (a picture's own bound is 4 MB, a
  speech track's 12, a voice sample's 16); a recording to transcribe goes as an upload, unencoded.

**Out: a file always; a picture also inline, below a bound.**

- **Every picture, speech answer and clip is written to the output folder** (`GPM_MCP_OUTPUT`,
  default `~/gpm-output`, created owner-only), under a new name each time
  (`picture-20261211-153012-1.png`); nothing is ever overwritten. A clip is named by its job, the
  id's letters, digits, `_` and `-` alone, with the suffix its type gives (`video-<id>.mp4`, or
  `.webm` where the engine makes that: `VideoClip.suffix`), so asking again for a finished job
  returns the file already written.
- The result says the path in text, and as a `resource_link` (`file://…`, with its type), so a
  client that opens links can.
- **A picture is also returned inline** (`image`) when its file is at most
  `GPM_MCP_INLINE_PICTURE_KB` (default 1,024), so the agent's model can see what it drew; larger,
  the path alone, and a line saying so. The server does not resize pictures (it would need an image
  library); the client scales what it shows. Inline pictures can be turned off, for a person who
  does not want them sent to the client's model.
- **Speech and clips are never inline**: a speech answer is about 96 KB a second in WAV, a clip
  megabytes, and MCP has no video content. Whether any client gives a model `audio` content at all
  is unverified.
- `structuredContent` carries the facts an app gets: the served model, the wait, the cost where a
  hosted API answered (`cost_usd`), and the file's path.

### 4. Video: start, then ask — with an optional wait

A clip takes minutes on a rented card and can take an hour on a Mac. Three ways fit MCP:

| | How | Works on | Gives up |
|---|---|---|---|
| **(a) A handle** (recommended) | `make_video` answers at once with the job (`id`, `status`, `expires_at`); `video_status(id, wait_s=0)` says how it is going, and **may wait up to `wait_s`** (at most `GPM_MCP_MAX_JOB_WAIT_S`, default 1,500 s — under the idle limits clients set on a call, such as Claude Code's 30 minutes on stdio, though progress keeps a call alive there), sending `notifications/progress` with the job's `progress` out of 100 and its state as the message, then answers; a finished job's clip is fetched and written | Every client | The model must call again; a client that shows no progress shows a silent wait |
| (b) One blocking call | `make_video` waits until the clip is done, sending progress | Clients that wait long enough (Claude Code moves it to the background after two minutes and lets it run; others unverified) | A client with a short limit fails the call while the job goes on |
| (c) The tasks extension | `make_video` answers with a task; the client polls `tasks/get`; `tasks/cancel` deletes the job | Clients that declare the extension (Claude Code; Claude Desktop not listed, unverified) | **The Python SDK does not implement it yet**, and a server must still offer (a) to every other client |

**(a)**, following the protocol's own advice for state across calls. **A start whose answer was
lost is not lost**: the SDK never sends a start twice, and answers a connection that failed after it
may have reached the pool with `502 connection_lost`; the tool then says so and asks for
`video_status` with no id, which lists the key's jobs, so a job started unseen is found rather than
left to run, count against `jobs_per_key`, or be charged where a hosted API makes it (D340). The job lives in the pool, so
the handle survives the server, the client and a restart of either. The tool's description says its
lifetime (the pool keeps a finished job's clip 24 hours, `expires_at`). **A cancelled wait stops
the waiting, never the job**: only `delete_video` removes it. (c) is a later stage, when the SDK
implements the extension: `make_video` would then answer a client that declares tasks with a task
whose id is the job's, and every other client as (a).

### 5. Errors: the pool's reasons as tool errors

The pool's refusals already say what went wrong in a word (`reason`) and a sentence (`detail`). The
server passes both through, as **a tool error** (`isError: true`) the model can act on, with a line
on what to do, and `structuredContent` `{status, reason, detail, limit?, retry_after_s?}`. JSON-RPC
errors are kept for what the protocol says: an unknown tool, or arguments its schema refuses.

| The pool says | Kind of error | What the tool says to do |
|---|---|---|
| `400` (`kind_not_served`, `input_not_accepted`, `invalid_field`, `unsupported_feature`, `media_not_inline`, `consent_required`, `invalid_voice`, …), `404 model_not_in_pool`, `404 no_such_voice`, `413` | The call is wrong | Change it: another model (`list_models`), another value, a smaller file |
| `429` (`video_limit` with its `limit`, `inline_samples_per_day`, …), `507 app_voices_full` | A limit of this key | Wait, or delete a kept clip; never retried by the server |
| `507` (`store_full`, `store_unwritable`) | The pool's store is full | Try later, once kept clips are fetched and removed, or expire |
| `503` that waiting can help (`queue_timeout`, `machine_starting`, `preparing`, …) | — | **Waited for**, as the SDK waits, but up to `GPM_MCP_MAX_WAIT_S` (default 600 s — shorter than the SDK's 30 minutes, since a person is waiting on the agent), each wait's reason sent as a progress message; then a tool error naming the last reason: try later |
| `503 no_lease`, `503 no_allowed_source`, `403` (`speech_driven_off`, `voices_off`) | Waiting cannot help | An operator must act; the detail names the setting |
| `504` (`generation_timeout`, `run_limit_exceeded`, `deadline_exceeded`) | Too long | Not sent again: it would take as long again |
| A video job `failed` (`host_lost`, `engine_refused`, `deadline`, …) | The job failed | Its code and message, from the job |
| `401` | The server's key | The person must fix `GPM_API_KEY`; the key itself is never shown |
| The pool unreachable | — | Waited for as a `503`; then a tool error naming the address (never the key) |

Refusals of the server's own — a path outside the named folders, a file of the wrong kind, a
voice sample with the switch off (§7) — are tool errors too, with nothing sent to the pool.

### 6. What the pool serves: discovery

**Today an app key cannot ask what each model does.** `GET /pool/status` names the models
(`model_set`) and the machines' states, not their kinds; the router answers no `GET /v1/models`;
and `GET /pool/directory` (`PoolClient.directory()`) lists the library the operator could add from,
each tag with `in_pool`, not what a model in the pool does. So:

- **Stage 1, with no change to the pool**: all eight tools are always offered; `list_models` gives
  the names and readiness; each tool takes a `model`, with a default per tool from the server's
  settings (`GPM_MCP_MODEL_ASK`, `…_PICTURE`, `…_SPEECH`, `…_TRANSCRIBE`, `…_VIDEO`). A model sent to
  the wrong tool is refused `400 kind_not_served`, and the model tries another. *Gives up*: the model
  guesses which name draws and which speaks, and a pool with no picture model still offers
  `draw_picture`.
- **Proposed, a contract addition** (optional, so the contract version is unchanged):
  `GET /pool/status` gains `models: {name: {kinds: [...], inputs: [...]}}`, from the catalog's
  `serves` and `inputs` of each model's builds — what the pool **could** serve, never which host
  holds it, so the boundary holds. It is useful to every app, not only this server. With it,
  `list_models` says what each model does, the server offers **only the tools whose kind some model
  serves**, and each tool's `model` argument lists the models that fit (a JSON Schema `enum`). The
  list is read when the server starts; a model the operator adds is offered after the client
  restarts the server (a change notice needs a subscription stream, not worth it for this).

### 7. Consent: a voice from a sample, and a speech track

The pool's rules hold whatever the server does: a voice sample sent with speech needs
`pool.voices.inline_samples` on for the key and `consent: true` on each request, counted per app a
day (D319); a speech track on a video job needs `videos.speech_driven.enabled` and, for an app
key or a named app key, `videos.speech_driven.shared`, then `consent: true` on each job, and a
daily count (D337). A registered voice was attested when it was registered (D253) and needs nothing
more.

**The question is who says `consent: true`.** Through this server the "app" is an agent's model, and
a model can set an argument on its own initiative, or because something it read told it to. The
attestation is meant to be a person's. So:

- **Off in the server unless its own setting turns it on**: `GPM_MCP_VOICES_AND_TRACKS=on`. Off, the
  `voice_sample` argument of `speak` and the `speech_track` argument of `make_video` are refused by
  the server, and their descriptions say why. On top of the pool's own switches, never instead of
  them.
- **Asked of the person on each call**, by elicitation, in the words of the attestation the pool
  records — a form for each case, yes or no:
  - a voice sample: "Speech in a voice taken from `sample.wav`. Did the speaker agree to this use
    of their voice?" (D253, D319);
  - a speech track: "A clip of `face.png` speaking `line.wav`. Did the people shown and heard agree,
    or are they not real people?" (D337).

  Only a yes sends `consent: true`; a no or no answer is a tool error and nothing is sent.
- **A client that cannot ask is refused**, rather than having the model's word taken. The model has
  no `consent` argument to set.

*Gives up*: a client without elicitation (Claude Desktop's support is unverified) cannot make a
voice from a sample or a talking picture through this server at all.

**A registered voice is reachable only under the key that registered it** (D253): with a named key
of its own and no way to register, the server's key holds no voice in the first build. So `speak`
uses the build's own voices, or a sample under the rule above. A `gpm-mcp register-voice` command
the person runs in a terminal (consent asked there, as a registration asks it) is a later choice,
not a tool. The SDK's `speech()` takes `voice` as a name and defaults to `alloy`, which the pool's
own builds refuse: `speak` always sends a voice, and `speech()` gains a voice object (a sample with
its consent) — an SDK change of stage 2.

The talking picture is **two calls**, as the pool's API is (D337 (8)): `speak` writes the speech to
a file, then `make_video` takes it as `speech_track` beside `start_picture`. The server chains
nothing. For it, `gpm-client`'s `create_video` gains the `input_audio` and `consent` fields, and its
`prompt` becomes optional (a job with a track may leave it out). **That departs from S27's answer 11**
("GPM's client gains nothing"): the contract's own fields, not the one-call helper the owner placed
in the app, but a change to the client all the same — question 7 asks it. Without it, the server
would send the job itself, beside the SDK, losing its rule that a start is never sent twice.

### 8. The key

- **From the environment**: `GPM_URL` and `GPM_API_KEY`, the names the SDK already reads; or
  **`GPM_API_KEY_FILE`**, the path of an owner-only file holding it, so the key need not sit in a
  client's settings file in the clear.
- **Registering it without writing the key into a file**: in Claude Code, a `.mcp.json` whose `env`
  says `"GPM_API_KEY": "${GPM_API_KEY}"` (safe to commit: it holds no key); in Claude Desktop,
  `GPM_API_KEY_FILE` in the config's `env`. The README shows both.
- **Never logged, never in a result, an error or a progress message.** A test runs every tool and
  every refusal and looks for the key in stdout and stderr.
- **Refused at start if it is not an app key**: a key that begins as the admin key (`gpmx_`), a
  provisioning key (`gpmp_`), a workload's key (`gpmw_`) or an agent's key (`gpmg_`) stops the
  server, naming the role
  (never the key) — as the agent refuses other roles by name (D40). The router would refuse them
  anyway; this says so before anything is sent.
- **Refused at start for a plain-`http` address that is not loopback**: the key would cross the
  network unencrypted (the contract requires TLS off loopback, §3).
- **The documented way is a named app key per installation** (`gpm app create <name>`, D193): its
  requests are counted under its own name in the pool's stats, its daily counts are its own, and it
  is revoked alone. A workload's key is refused in the first build: video jobs refuse it
  (`403 workload_key`), and its paths (`/w/<name>/…`) are another case to carry.
- **Spending**: the server adds no budget of its own. What an app key may spend — the pool's hosted
  budget within its caps, a machine under a lease the operator opened — bounds an agent that calls
  `draw_picture` in a loop, as it bounds any app.

### 9. No HTTP transport

stdio gives every local client what it needs with no listener. **An HTTP transport is not
proposed**: a server on HTTP holding an app key is a second front door to the pool — anyone who can
reach it uses the key — and it would need its own authentication, `Origin` checks and TLS off
loopback, to give what an app on another machine already has by calling the pool itself with its
own key. If it is ever wanted, it listens on 127.0.0.1 only, checks `Origin`, and requires a bearer
token of its own, never the pool's key.

### 10. One package or an extra

| | `gpm-mcp`, a package of its own (recommended) | `gpm-client[mcp]`, an extra of the client |
|---|---|---|
| The client's rule (`httpx` only) | Untouched | Kept in letter — extras are optional, as `[certs]` and `[video]` are — but this extra brings about fifteen packages, a web server stack (`starlette`, `uvicorn`, `sse-starlette`), `pyjwt[crypto]`, `opentelemetry-api` and a second HTTP client (`httpx2`) |
| The command | `gpm-mcp`, installed with its package | A `gpm-mcp` command present in every client install, failing at import without the extra |
| Versions | Its own, raised when it changes; it requires a range of `gpm-client` and `mcp>=2.3,<3` | The client's version moves for MCP-only changes, and the MCP SDK's major releases (v2 in July 2026) land in the client's |
| Release | One more wheel in each GitHub release | None more |

**A package of its own**, as a fourth workspace member (`mcp-server/`, beside `client/`, `server/`
and `agent/`; not `mcp/`, the name of the SDK it imports): its version in the CHANGELOG's table, held by CI's rule that a package's source does not
change without its version; its wheel and checksum in each release beside the other three; Python
3.11 or later, as the client. It reports its version in `server/discover` (or the handshake's
`serverInfo`), and its README says which protocol revisions it speaks and which `gpm-client` it
needs. *Gives up*: one more package to version and release. The official `mcp` SDK, not `fastmcp`:
it is the protocol's own, MIT, and enough for eight tools.

### 11. Tests, with no GPU and no cloud account

Against the fake pool harness (`tests/fakes/harness.py`: the real router over real sockets, with
the fakes the SDK's tests already use — `fake_ollama` for chat, `fake_whisper_cpp` for
transcription, `fake_hosted_api` for a hosted API's pictures and speech, `speech.py`, and
`fake_predict_server`'s clip for video jobs), with the
server driven by the official SDK's in-memory client, and one test over a real stdio child process.

- Each tool's call reaches the right path with the right body; each answer comes back as the right
  content, the file written, a picture inline below the bound and not above it.
- Each refusal in §5 comes back as a tool error with its reason; a `503` waited for, with progress
  messages, then given up after the bound; `no_lease` not waited for.
- A path outside the named folders, a link out of one, the root or home folder as the start folder,
  and a key file named as a picture — each refused **with the fake pool asked nothing**.
- A job started, waited for with progress, its clip written once (an `.mp4` and a `.webm`) and found
  again; a failed job as a tool error; a cancelled wait leaving the job running; `delete_video`
  removing it; a start whose connection fails after sending answered with the listing's way to find
  it; `GPM_MCP_KEEP_ON` sent with every call that takes it and with no video job.
- Consent: the switch off refuses; on, an elicitation answered yes sends `consent: true`, no sends
  nothing; a client without elicitation is refused.
- The key: absent from stdout and stderr after every tool and refusal; an admin, provisioning or
  agent key refused at start; `http://` to a non-loopback address refused.
- Over real stdio: nothing on stdout but protocol messages; the server exits when its input closes;
  a 2026-07-28 client and a handshake-era client both list and call the tools.
- With §6: a fake pool without pictures offers no `draw_picture`, and each tool's models are those
  of its kind.

## What it gives up

- **Files, not bytes, in and out**: an agent whose client cannot read the server's files (a client
  on another machine) gets paths it cannot open. stdio makes that rare.
- **Two calls for a clip**, and the model must call `video_status` again for a long one.
- **No voice from a sample or talking picture without elicitation** in the client.
- **Not every path of the contract**: embeddings, ranking, `predict`, live voice and questions about
  a clip stay the SDK's.
- **No registered voice** in the first build: the server's own key has none, and it registers none.
- **One more package** to version and release.
- **Until §6, tools that may not match the pool**: the model learns by refusal which model does what.

## Unverified

- **Claude Desktop**: whether it supports elicitation, shows progress, passes `image` and `audio`
  results to its model, or bounds a result's size (third-party pages say about 1 MB or 25,000
  tokens) or a call's time; and **which folder it starts a stdio server in** (§3's start-folder
  rule assumes it may be the root).
- **How Claude Code counts an inline picture** against its 25,000 tokens — by the image the model
  sees, or by its base64 — so whether the 1,024 KB default passes it.
- **Whether Claude Code shows a server's progress messages** to the person; its page says progress
  keeps an idle call alive, not that it is shown.
- **Whether any Claude client gives its model `audio` content.**
- ~~**That `mcp` 2.x's stdio server answers handshake-era clients**~~ — *checked 2026-12-11 (stage
  1)*: `mcp` 2.3.0's stdio server runs `serve_dual_era_loop`, "serving the legacy handshake era and
  the modern per-request-envelope era (the client's first request decides which)", and lists
  2024-11-05, 2025-03-26, 2025-06-18 and 2025-11-25 as its handshake revisions beside 2026-07-28
  (`mcp_types/version.py`); a test lists and calls the tools over a real stdio child in both eras.
- ~~The Python version `mcp` needs~~ — *checked*: the 2.3.0 wheel's metadata says `Requires-Python
  >=3.10`; `gpm-mcp` asks 3.11, as the client does.
- **Found while building stage 1** (`mcp` 2.3.0's source): `MCPServer` answers an unknown tool, and
  arguments its schema refuses, as tool errors (`isError: true`), not the JSON-RPC errors §5
  expected; it logs a raised `ToolError`'s words to stderr, so the server returns its refusals as
  results instead of raising; and it configures the root logger at `INFO` unless one is configured
  first, which would put the HTTP client's line for every request on stderr — the server configures
  its own log first. In 2026-07-28 the server's name and version travel in each result's `_meta`
  (`io.modelcontextprotocol/serverInfo`), and in the handshake's `serverInfo`.
- Whether a `.mcpb` bundle's `sensitive` setting is kept in the system's keychain.
- The client list's Claude Desktop entry for tasks (read by the research pass, not read again).
- Claude Code's tasks support beyond its documentation (not tried).

## Open questions for the owner (answered 2026-12-11)

1. **A package of its own, `gpm-mcp`**, a fourth workspace member built on `gpm-client` and the
   official `mcp` SDK — not a `gpm-client[mcp]` extra? *yes / no* — **recommended: yes** (§10). **Answer (owner, 2026-12-11): yes.**
2. **stdio only, no HTTP transport**: an app on another machine calls the pool itself? *yes / later,
   on 127.0.0.1 with its own token* — **recommended: yes** (§9). **Answer (owner, 2026-12-11): yes.**
3. **The first eight tools** — `list_models`, `ask` (with pictures), `draw_picture` (and edits),
   `speak`, `transcribe`, `make_video`, `video_status`, `delete_video` — with embeddings, ranking,
   `predict`, live voice, registering voices and questions about a clip left to the SDK? *yes /
   add …* — **recommended: yes** (§2). **Answer (owner, 2026-12-11): yes.**
4. **Files in and out**: inputs by path (or a small `data:` address) read only from named folders
   and the output folder, held to their kind by their first bytes; every result written to
   `~/gpm-output`; speech and clips never inline? *yes / no* — **recommended: yes** (§3). **Answer (owner, 2026-12-11): yes.**
5. **The folders read when none are named**: *the folder the client started the server in, never
   the root or home folder / none until named* — **recommended: the start folder** (§3). **Answer (owner, 2026-12-11): yes.**
6. **A picture also inline**, so the agent's model sees it, up to 1,024 KB of file (the rest by path
   alone)? *yes / never inline / another bound* — **recommended: yes** (§3). **Answer (owner, 2026-12-11): yes.**
7. **The talking picture as two calls** — `speak` to a file, then `make_video` with it as
   `speech_track` — with no chained tool in the server; and **`create_video` gaining `input_audio`
   and `consent`, its `prompt` optional**, departing from S27's answer 11 ("GPM's client gains
   nothing")? *yes / two calls, the server sending the job itself* — **recommended: yes** (§7). **Answer (owner, 2026-12-11): yes.**
8. **Video as a handle**: `make_video` answers at once; `video_status` may wait up to 1,500 s with
   progress, and with no id lists the key's jobs; the tasks extension waits until the Python SDK
   implements it? *yes / one blocking call / build the extension ourselves* — **recommended: yes**
   (§4). **Answer (owner, 2026-12-11): yes.**
9. **Consent for a voice sample or a speech track**: off unless the server's own setting turns it
   on; then asked of the person on each call by elicitation, refused where the client cannot ask,
   the model never able to say it? *yes / the switch alone, the model's argument passed* —
   **recommended: yes** (§7). **Answer (owner, 2026-12-11): yes.**
10. **Discovery as a contract addition**: `GET /pool/status` gains each model's kinds and inputs
    from the catalog, so the server offers only the tools the pool serves and names the models for
    each? *yes, as stage 3 / no, a default model per tool in the server's settings* —
    **recommended: yes** (§6). **Answer (owner, 2026-12-11): yes.** *Built as widened by the owner
    the same day* — the models per the key's workload, the operator's best per operation and
    language, capabilities shown and never names, so no `model` argument and no `enum`
    (D350, D351, D352, D353).
11. **The key**: `GPM_API_KEY` or `GPM_API_KEY_FILE`; admin, provisioning, workload and agent keys
    refused at start; plain `http` off loopback refused; a named app key per installation in the
    documentation? *yes / no* — **recommended: yes** (§8). **Answer (owner, 2026-12-11): yes.**
12. **Waiting for capacity**: up to 600 s — shorter than the SDK's 30 minutes — its reason sent as
    progress? *yes / a number* — **recommended: yes** (§5). **Answer (owner, 2026-12-11): yes.**

## Build stages

Every stage's tests run with no GPU and no money, against the fake pool. Live checks use the owner's
running pool as an app does — the server is a client, so no restart of the pool, an agent or the
chat app is needed — one model on the Mac's GPU at a time, each on the owner's word.

1. **The package, and the four plain tools.** `mcp-server/` as a workspace member and its CI and
   release wiring; the `gpm-mcp` command over stdio; its settings and the key's rules (§8); the file rules
   in and out (§3); the error mapping and the waiting with progress (§5); `list_models`, `ask` (with
   pictures), `draw_picture` (and edits), `transcribe`, each with a default model from the settings;
   `gpm-client` gaining `status()` (both clients; a minor version), the pool's status as it says it.
   *Tests*: §11's for these. *Live check*: registered in Claude Code through a `.mcp.json`, a named
   app key; a question to a chat model, a picture described, a picture drawn and shown inline, a
   recording transcribed — on the owner's pool.
2. **Speech and video.** `speak` (a build's own voice, or a sample under §7's switch and
   elicitation); `make_video`, `video_status` with its bounded wait and progress, the clip fetched
   once, the key's jobs listed, `delete_video`; `speech_track` under the same rule; `gpm-client`'s
   `create_video` gaining `input_audio` and `consent`, its `prompt` optional (question 7), and
   `speech()` a voice object (both clients; a minor version). *Tests*: §11's for these. *Live
   check*: lines spoken to a file, a short clip from a picture waited for with progress, and — with
   the pool's switches on and the owner's consent — a picture made to speak, in Claude Code.
3. **Discovery** (question 10) — **built** (gpm-mcp 0.2.0, gpm-server 0.139.0), as widened: the
   router's `models` and `best` in `GET /pool/status` (and the workload's view), from `pool.best`
   and `workloads.best`; the server offering the tools whose operation has a best model, by
   capability, never naming a model, picking the model by operation and language. *Tests*: fake
   pools with and without each operation and language. *Live check* (still to run, on the owner's
   word): the owner's pool's tools as its `pool.best` says.
4. **The documentation**: the server's README (registering in Claude Code and Claude Desktop, the
   settings, the consent rule), the app contract's §4 naming the server beside the SDK, a
   specification page for it, and the threat model's row (below). Claude Desktop tried once on the
   owner's Mac, to settle what is unverified about it.
5. **Later**: the tasks extension, once the official SDK implements it; a tool for questions about a
   clip; the owner's chat app taking these tools in place of its own, if wanted.

**The threat model gains a row** when the decisions are recorded: *a model driving the server is
steered by what it read to send the person's files to the pool, to spend, or to attest consent* —
held by the named folders and the kinds checked by first bytes, the key's own limits, the
person's elicited answer, and the client's permission prompts; not held: a person who names a broad
folder, or allows every tool always.

[^versioning]: Versioning — https://modelcontextprotocol.io/specification/versioning ("The current protocol version is 2026-07-28"; `server/discover`; the handshake-based revisions are 2025-11-25 and earlier).
[^changelog]: Changelog of 2026-07-28 — https://modelcontextprotocol.io/specification/2026-07-28/changelog (stateless requests; tasks moved to an extension; roots, sampling and logging deprecated); earlier: https://modelcontextprotocol.io/specification/2025-11-25/changelog, https://modelcontextprotocol.io/specification/2025-06-18/changelog.
[^stdio]: stdio — https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
[^http]: Streamable HTTP — https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http
[^auth]: Authorization — https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization
[^tools]: Tools — https://modelcontextprotocol.io/specification/2026-07-28/server/tools (content types, `structuredContent` and `outputSchema`, the two kinds of error, annotations untrusted, "Stateful Tools").
[^progress]: Progress — https://modelcontextprotocol.io/specification/2026-07-28/basic/utilities/progress; cancellation in the schema, https://modelcontextprotocol.io/specification/2026-07-28/schema
[^tasks]: Tasks — https://modelcontextprotocol.io/extensions/tasks/overview and https://github.com/modelcontextprotocol/ext-tasks ("Never return a task to a client that did not declare support").
[^elicit]: Elicitation — https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation
[^pypi]: https://pypi.org/pypi/mcp/json (2.3.0, uploaded 2026-10-02; MIT; `requires_python >=3.10`; `requires_dist` as listed); https://github.com/modelcontextprotocol/python-sdk; `fastmcp`: https://pypi.org/pypi/fastmcp/json (4.2.8, Apache-2.0); `httpx2`: https://pypi.org/pypi/httpx2/json (https://github.com/pydantic/httpx2).
[^migration]: Python SDK v2 migration guide — https://py.sdk.modelcontextprotocol.io/migration/ (`MCPServer`; "Experimental Tasks support removed"; "This SDK does not implement the extension yet").
[^cc]: Claude Code, MCP — https://code.claude.com/docs/en/mcp (`claude mcp add`, scopes, `.mcp.json` expansion; output limits; images in tool results; automatic backgrounding after two minutes; `MCP_TOOL_TIMEOUT` and the idle limit; MCP tasks from v2.1.304; elicitation dialogs; revision 2026-07-28 with stdio servers).
[^desktop]: Connecting local servers — https://modelcontextprotocol.io/docs/develop/connect-local-servers (`claude_desktop_config.json`, `mcpServers`, logs).
[^mcpb]: MCP bundles — https://github.com/modelcontextprotocol/mcpb and its `MANIFEST.md` (`user_config`, `sensitive`).
[^matrix]: Extension client matrix — https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/extensions/client-matrix.mdx (read by the research pass).
