# Specification — The App Contract

> What an application can rely on when it talks to a pool. Versioned: this is **contract v1**.
> Reasons for each rule are in [../decisions.md](../decisions.md) (D1, D3, D15, D16, D22).

## 1. The boundary

The pool serves GPU compute; an app requests it. They share **one URL, one API key, and the
contract on this page** — nothing else.

| The app knows | The app never knows |
|---|---|
| The pool's base URL and its app API key | How many hosts exist, what kind they are, where they run |
| The engine's HTTP API | Providers, bids, leases, tunnels, recovery, cost |
| The model name it wants | Which host holds it, worker counts, memory |
| Standard HTTP outcomes: success, `401`, `404`, `503` + `Retry-After`, a transport error | Why capacity came or went |

Rules that keep the boundary real:

- **No pool server code is imported by an app.** An app depends on at most the client SDK (§4).
- **The pool never calls into an app.** Excess requests queue in the pool; nothing is pushed
  back into the app's configuration.
- **Apps never trigger recovery or spending.** They wait. Leases are opened by an operator or a
  run script, through the control API, with a different key (§3).
- **The pool's location is free.** Same machine, another machine, behind TLS — a configuration
  change for the app, never a code change.

## 2. The contract: the engine's API plus a small pool dialect

Requests and responses are the **inference engine's own HTTP API, passed through untouched**.
On top of it the pool adds a short, named dialect. Nothing else is added silently.

**Both shipped engines serve the OpenAI-shaped `/v1` paths** — `/v1/chat/completions`,
`/v1/completions`, `/v1/embeddings` — and the SDK's convenience methods use them by default
(D89). That is not translation: both engines genuinely speak these paths, so the same call
reaches a pool of either unchanged. Ollama also serves its own native `/api/*` paths, and apps
written against them keep working; a request is passed through on whichever surface it arrived.

**Anthropic's Messages format is served too** (D169): `/v1/messages` and `/v1/messages/count_tokens`,
for apps written with Anthropic's SDK — `Anthropic(base_url=<pool>, api_key=<pool key>)`. Every
model the pool serves is reached in either format: a request goes untouched to a host that speaks
its format, and is translated — answer, stream and errors back in the app's format — only where
the model is served by hosts that speak the other. What a translation cannot carry (thinking, PDF
documents, citations, server tools to an OpenAI-format host; `logprobs`, `n`, a `response_format`
of `json_object` to an Anthropic-format one) is refused `400 unsupported_feature`, naming it, unless the request
sends `X-GPM-Unsupported: drop`. A `response_format` of `json_schema` is carried to an
Anthropic-format host as its structured output (D374): the schema becomes
`output_config.format`, the provider holds the answer's text to it whatever `strict` says, and the
answer comes back as an ordinary message whose `content` is the JSON, `finish_reason` `stop` —
streamed too, as text chunks. A schema the provider will not take is its refusal, returned as it
said it. To a `gemini-api` host (D231) a `response_format` is Gemini's JSON output:
`json_object` as `responseMimeType: application/json`, `json_schema` as that and its schema, as
JSON Schema, in `responseJsonSchema`; `temperature`, `top_p`, `seed`, `stop` and the limit go in
its `generationConfig`. A `json_schema` naming no schema (OpenAI's `schema` is optional) is JSON
with no schema, as `json_object` is; a schema or a format that is not an object, or any other type, is
refused by name. Every engine that would take the request by translation is asked before it is refused
(D379): one that cannot carry it never refuses it for another that can, and the refusal
names what the engines serving the model cannot carry. On Anthropic's paths the pool's own refusals take that format's
error shape — `{"type": "error", "error": {"type", "message"}}` — with `reason`, `detail` and
`retry_after_s` beside it.

Two differences between the surfaces matter to an app:

| | `/v1/*` | Ollama's `/api/*` |
|---|---|---|
| Streaming | **Off** unless `"stream": true` | **On** unless `"stream": false` |
| Structured output | `response_format` | `format` |

| Dialect item | Required? | Meaning |
|---|---|---|
| `Authorization: Bearer <app key>` | **Required**, loopback included | Admits the app to this pool (§3). `x-api-key: <app key>` is read the same, for clients of Anthropic's format; neither ever reaches a host |
| Logical model names | Opt-in per model, by the operator | A name listed in the pool's catalog resolves to the build suited to the serving host. The same request can therefore return a different build through the pool than against a bare engine — by design, only for catalogued names. Unlisted names pass through literally |
| Model actually served | Always reported | The response body's own model field (left untouched), and `X-GPM-Served-Model`, with `X-GPM-Host` and `X-GPM-Runtime-Class` |
| `X-GPM-Cost-USD` | On a whole (not streamed) answer from a hosted API | What the answer cost the app's budget, in dollars (D165) — the app spends its own budget, so it is told |
| `X-GPM-Cost-Max-USD` | On a streamed answer from a hosted API | The most it can cost: headers are sent before the usage that prices it arrives. The exact cost is charged to the budget and written to the request log when the stream ends — and, on a chat completions stream, said in its last chunk (next row) |
| `"gpm": {"cost_usd": …}` (in a stream) | On a chat completions stream from a hosted API that ended well | What the answer cost the app's budget, in dollars — the request log's figure (D372; an addition — the contract version is unchanged). A key added to the **last chunk before `[DONE]`**: the usage chunk where the app asked for one (`stream_options.include_usage`), else the chunk that ends its choices (`finish_reason` set). No chunk is ever added: a stream with neither, one cut short, one from the pool's own machines (passed byte for byte) or of Anthropic's format carries none. The frames that close the stream are held until it ends — past the pool's own end-of-stream bookkeeping (the charge, the budget settled, the request log written), which adds a little to when they arrive — and passed on at once should another choice go on; a stream that fails after they were held still sends them, as they came and with no cost; the SDK's `stream_cost()` reads the figure once the stream has been read to its end |
| `X-GPM-Unsupported: drop` | Optional | Where the request must be translated (D169): what the other format cannot carry is dropped rather than refused |
| `X-GPM-Translated`, `X-GPM-Dropped` | On a translated answer | Which formats it was translated between, and what was dropped at the app's asking — as the request named it, any character but printable ASCII written `?` — and `audio` for a clip read as video, whose sound no such build reads (D334) |
| `X-GPM-Wait-S` | Always reported | Seconds this request spent waiting for a worker, so queue wait is never mistaken for generation time |
| Machine-readable `503` | Always | Body carries `reason` and `retry_after_s`; header carries `Retry-After`. A client that ignores the body still behaves correctly. A body that also carries `"final": true` says no wait within this request can change the answer, whatever its `reason` (D378; an addition — the contract version is unchanged): the SDK raises it at once. Absent, the `503` is waited out as its reason says |
| `X-GPM-Session` | Optional | A name of the app's choosing for one conversation or job, up to 200 characters. Groups calls in the pool's request log, and its next request for the same model is offered the machine that answered its last, where that machine is among those it would be given anyway (D244): the engine there still holds what it read of the conversation. Never a wait. One app's sessions are never another's |
| `X-GPM-Tag` | Optional (D370) | What the app attributes this request to — one of its own customers, say — so an app serving several can meter each without a key per customer. Opaque to the pool: 1 to 64 characters of `A–Z a–z 0–9 . _ : = @ -` (`tenant=42`, `org:acme`); anything else, or the header sent more than once, is `400 invalid_field` naming it. Taken on every inference path — chat, embeddings, ranking, transcription, pictures, speech, predict, sounds, enhancements, cutouts — and on `POST /v1/videos`, whose job keeps it so every charge of the job carries it. A live voice session (`/v1/realtime`) takes none: what its answers cost is kept with no tag, and groups under no tag. Kept on the request's log row; the operator's `GET /pool/stats?by=tag` and `GET /pool/spending?by=tag` group by it, each tag with the workload or named app that sent it, so two apps' same tag never mix. **Attribution only**: it never changes routing, session affinity, what the answer cache keeps or gives, a budget or admission, and never reaches an engine |
| `X-GPM-Cache` | Optional | Where the operator keeps answers (D245) and the request names a session: `off` — keep nothing of this request and give it nothing kept; `use` — keep its answer though its kind is not kept by itself (a chat answer the app knows to be the same each time). Unsaid: a transcription, embeddings, a ranking, speech, and a picture asked with a `seed` are kept; a predict, a sound and chat only with `use`; a cleaned recording never, even with `use` (D358); a stream never is |
| `X-GPM-Cache` (response) | On a request whose answer could be kept | `hit` — the answer this session was given before for this very request, by no host and at no cost (`X-GPM-Delivery: cache`; `X-GPM-Host` and `X-GPM-Served-Model` name what first gave it); `miss` — a host answered, and the answer is kept if it is a whole `200`. Kept under the app's own key and the session's name: no other key or session is ever given it, and it is kept a few hours from when it was first given, however often it is given again. The same request means the same body and the same `X-GPM-Runtime-Class`, `X-GPM-Unsupported`, `X-GPM-Keep-On` and `X-GPM-Priority` |
| `X-GPM-Affinity` (response) | On an answer from a machine to a request that named a session — never from a hosted API, nor where the operator turned affinity off or the name is longer than 200 characters | `kept` — the session's machine answered; `moved` — another did; `new` — the session had none. It says which machine answered, not what that machine still holds |
| `X-GPM-Deadline` | Optional | Absolute time after which the app no longer wants the answer. The pool refuses the request if it has already passed, and drops it if it passes while the request waits for a worker; a request whose host is lost while its answer is held is not run again past it. It does not end a request already sent to an engine: how long a run may take is its workload's word (§5 rules 5 and 6) |
| `X-GPM-Runtime-Class` (request) | Optional | Pins the request to hosts whose served build is of the given class — for runs that must not mix builds |
| `X-GPM-Delivery`, `X-GPM-Attempts` (response) | Always reported | How the response reached the app — `stream`, `buffered`, or `stream-after-overflow` — and how many hosts were tried (§5.1) |
| `X-GPM-Delivery: stream` (request) | Optional, if the operator allows | Asks for tokens as they come from a host that can be interrupted, accepting that the stream may break (§5.1) |
| `X-GPM-Priority` (request) | Optional (D201, S19) | `interactive` or `batch`; with none, the workload's serving plan's default, else `interactive`. It chooses which sources the plan's rules let the request use; **it never moves a request ahead in the queue**. **`batch` never reaches a hosted API**, and is queued like any other request, never held back (workloads.md §14.4). Another value is `400 unknown_option` |
| `X-GPM-Keep-On` (request) | Optional (D201) | `no_hosted` — never a hosted API; `owned` — only the machines the operator declared (`local`, `fixed`), never rented by the hour or hosted; `any` — whatever the plan allows, lifting the plan's default and nothing more. With none, the plan's default for this option, else `any`. **Holds whatever a plan says**, on every workload and on the shared one. `no_hosted` still reaches rented machines, whose operators can read what reaches them. Another value is `400 unknown_option` |
| `X-GPM-Route` (response) | Always reported on an answer from a host | Which role of the workload's serving plan and which source answered: `steady/rented`, `until_ready/shared`, `when_full/hosted-burst`, `substitute/<model>`. A source is shown by its name, or, unnamed, by its type (workloads.md §14.2). A workload with no plan is shown with the plan its fields mean. A request on the app key alone is `steady/shared` on the shared workload's machines and `when_full/hosted` on the pool's hosted burst |
| `X-GPM-Substitute` (request) | Optional (D202) | `never`: refuses the substitute model the workload's plan may name; the request waits or is refused instead. Another value is `400 unknown_option` |
| `X-GPM-Substituted-For` (response) | On an answer from a substitute model (D202) | The model the request asked for. `X-GPM-Served-Model` names the one that answered; the body is that engine's, untouched |

### Beyond chat: what a request asks for, and what it may carry (D142–D144, D149)

The path a request arrives on says what it asks a model to do — its **kind**. Each engine serves
the kinds it can, and a pool may run several engines (D93):

| Kind | Paths | Served by |
|---|---|---|
| chat | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`; Ollama's `/api/chat`, `/api/generate` | Ollama, vLLM; hosted APIs (`openai-api`, `anthropic-api` and `gemini-api` by translation, S12, D231) |
| embeddings | `/v1/embeddings`; Ollama's `/api/embed`, `/api/embeddings` | Ollama, vLLM; hosted APIs (`openai-api`, `gemini-api` by translation) |
| transcription | `/v1/audio/transcriptions`, `/v1/audio/translations` — a `multipart/form-data` upload | vLLM; whisper.cpp transcribes only (its server answers no translation path) |
| ranking | `/v1/rerank` | vLLM |
| prediction | `/v1/predict` — a trained model's own inputs and outputs (D178) | `onnx`, `container`; `pytorch` (D216), on a configured host's Mac |
| pictures | `/v1/images/generations`, `/v1/images/edits` (JSON, or a form with `image[]` and `mask`) (D224) | hosted APIs (`openai-api`; `gemini-api` by translation, D231 — generations and JSON edits, one picture each); a `pytorch` text-to-image build, translated to its `predict` (D228): generations, and JSON edits where its pipeline is one that draws from pictures — one to four, each a `data:` address in `images`, PNG, JPEG or WebP of at most 4 MB and 16 megapixels, scaled down to a megapixel; a form, a link, a `mask` or a picture in any other field is refused, never dropped (D242); a `negative_prompt` goes only to a build that takes guidance (D326), and a request naming no `steps` is drawn at those its build's catalog entry states, if any (D327) |
| chat, by a picture model's own reader | `/v1/chat/completions` (D243) | a `pytorch` text-to-image build that says `serves: [predict, image, chat]`, where its pipeline holds a model that answers in words: the conversation, with pictures as `data:` addresses in a user's message, answered whole and without sampling, with its usage. At most 32 messages, 16,000 characters and 16 pictures, their pixels together held to four of 1 MP — scaled down alike where they pass it, so a video's frames go as they are (D249); or, where the build reads a clip as video (D334), one clip — a `video_url` part with a `data:` address in a user's message, MP4/MOV or MKV/WebM, H.264, HEVC, VP8, VP9 or AV1, at most 16 MB and 60 s, and no picture beside it — its frames taken by the model's own sampling and its sound not read (`X-GPM-Dropped: audio`); a limit the app does not name is the build's own (512 tokens), one above 2,048 is carried as 2,048. A stream, tools, a link and any role but `system`, `user`, `assistant` are refused; sampling settings are refused by name or dropped where the app allows. OpenAI's chat path alone: the build's own `predict` carries the same request as `ask: answer` wherever the build is served |
| speech | `/v1/audio/speech` — text spoken, answered as the audio's own bytes (D224) | hosted APIs (`openai-api`), in their own voices by name — a `voice` object is always the pool's (D269); a `pytorch` text-to-speech build on the pool's own machines, by translation (D269; below) — the only one that speaks in a voice the app registered or sends (D319) |
| sound | `/v1/audio/generations` — sound that is not speech, made from words, answered as the audio's own bytes (D346; below) | a `pytorch` text-to-audio build on the pool's own machines, by translation; no hosted API yet |
| enhance | `/v1/audio/enhancements` — a recording made better, a `multipart/form-data` upload, answered as the cleaned recording's own bytes in one channel (D358; below) | a `pytorch` enhance-audio build on the pool's own machines, by translation; off unless the operator turns it on |
| cutout | `/v1/images/cutout` — a picture's foreground cut out, a `multipart/form-data` upload, answered as a PNG: the picture with its background transparent, or the mask alone (D386; below) | a `pytorch` image-matting build on the pool's own machines, by translation; off unless the operator turns it on |
| live voice | the WebSocket `/v1/realtime?model=…` — OpenAI's Realtime API, relayed (D227) | hosted APIs (`openai-api`) |
| video | `POST /v1/videos`, `GET /v1/videos`, `GET`/`DELETE /v1/videos/{id}`, `GET /v1/videos/{id}/content` — a **job**, started and fetched later (D256; below) | a `pytorch` build whose task is `text-to-video`; a hosted build that says `serves: [video]` on an engine that makes clips — `gemini-api` (D340) |

Only these exact paths are forwarded. A model name resolves to a build that serves the kind
asked for; a name with no such build is refused `400 kind_not_served`.

**Pictures, speech and live voice** (S21; additions — the contract version is unchanged). A picture request is held at its worst case before it
goes — `n` pictures at the model's price for its dearest picture (D225), or, where its build prices
sizes apart, at the price of the size tier its `size` asks for (D384: by the longest side, up to 1024
pixels, up to 2048, longer; a request naming no size held at the dearest, or at 1K on Gemini, which
then draws 1K) — and charged what its answer
says it cost; its pictures always come back **inside the answer** as `b64_json`: one a provider
answered with a link is fetched by the pool (D226), and where it could not be, the link is left
and `X-GPM-Picture-Links` says why. **A hosted provider's picture bytes are passed on untouched**: a
provenance mark it puts in them — a C2PA manifest, an invisible watermark such as SynthID — reaches the
app as the provider made it. The pool neither adds, strips nor checks provenance; a picture fetched
from a provider's link is its bytes too. An edit sends its pictures inside the request, never by link
or `file_id` (`400 media_not_inline`), **at most 16** — `images` in JSON a list of 1 to 16, a form at
most 16 `image[]`/`image` files and its `mask` — more is `400 invalid_field` naming the limit (`a list of
1 to 16 pictures`). `n` (1 to 10), `partial_images` (0 to 3) and speech's
`speed` (0.25 to 4) set the hold, so a value outside them is `400 invalid_field`. **A picture the
provider refuses for what it shows** (D383; an addition — the contract version is unchanged) — its
safety system blocked the prompt, a picture sent in, or what it drew: OpenAI's `moderation_blocked` or
`content_policy_violation`; Gemini's blocked prompt, or an answer with no picture that finished
`SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `RECITATION`, `IMAGE_SAFETY`,
`IMAGE_PROHIBITED_CONTENT` or `IMAGE_RECITATION` — is answered **`422 content_refused`** in the pool's
own envelope, never the provider's answer and never a `200` with no picture:

```json
{"error": "unprocessable_content", "reason": "content_refused",
 "detail": "the provider refused it on content grounds (moderation_blocked): Your request was rejected by the safety system. …",
 "stage": "input", "categories": ["other"],
 "provider": {"host": "openai", "status": 400, "code": "moderation_blocked",
              "message": "Your request was rejected by the safety system. …"}}
```

`error` is the class (`unprocessable_content`), as every envelope's names its status's; `reason`
(`content_refused`) is what to match on. `stage` is `input` (what was sent: OpenAI's
`moderation_stage`, Gemini's blocked prompt) or `output` (what was drawn: Gemini's `IMAGE_` finish
reasons), `categories` the provider's own names for why; each is `null` where the provider did not
say — Gemini's other finish reasons do not say which stage. `provider` is what the provider answered —
its status (`200` for Gemini, which answers a block as a success) and its own code and words. It is
final: the pool does not try it on another host, model or substitute, and holds nothing against the
provider — change the prompt or the pictures. What the provider charges for it is charged, and said in
`X-GPM-Cost-USD`: a Gemini refusal is charged the tokens its answer counts, at the model's text
`input` and `output` prices (`0` where it counts none) and never as a picture; OpenAI's is
`0.000000`. An answer that drew
nothing for another reason — Gemini's `NO_IMAGE`, `IMAGE_OTHER`, `OTHER` — is answered as before: `200`,
`data: []`, its `finish_reason` the provider's word. Chat and every other path pass a provider's
answer on as before. **A limit**: a streamed picture request (`stream: true`) is converted only where
the provider refuses it before its stream begins, as OpenAI does for a blocked prompt; a refusal that
arrives inside a stream already begun reaches the app as the provider sent it. Speech is
charged what it is held at — its characters, or for a voice priced by the second, the longest the
text could take — since its answer says nothing of its cost. A live session opens with the app key
as a bearer header (`/w/<name>/v1/realtime` for a workload); events pass both ways as the provider
defines them; one answer's worst case is always held ahead, each answer is charged from its usage,
and the session ends with an `error` event `hosted_budget_spent` when the budget cannot hold the
next. Transcription inside a session is refused with an `error` event `transcription_not_relayed`;
one naming the session's `model`, with `model_not_relayed`; an event that is not one JSON object,
or names a field the pool reads twice or in another letter case, with `event_not_json` or
`ambiguous_event`; an answer asked for (`response.create`) that the budget cannot hold, with
`hosted_budget_spent`, and it is not sent. A revoked key or an ended workload ends the session
within 15 seconds (`key_revoked`, `workload_ended`). Client secrets, WebRTC and SIP are not offered. A picture drawn by the pool's own text-to-image
build carries `X-GPM-Translated`; what it cannot do — `n` over 1, a style — is `400
unsupported_feature`, or dropped with `X-GPM-Unsupported: drop`; a stream is refused either way.

**Voices an app registers** (S24, D253 to D255; an addition — the contract version is
unchanged). Where the operator has turned it on for the key's workload (`pool.voices`; off by
default), an app registers a voice once, from a short recording of a person who agreed to it:

- `POST /v1/audio/voices` (`/w/<name>/…` for a workload), a `multipart/form-data` form: `name`
  (one line, 1–64 characters), `audio_sample` (a file: WAV, FLAC or MP3, 5 to 60 seconds, 8 to
  48 kHz, mono or stereo, at most `pool.voices.max_sample_mb`, 16 MB), **`consent: true`** — the
  app's statement that the speaker agreed; the pool records who said so, and cannot know more —
  and optionally `transcript`, what the sample says (it helps the voice; where the build reads Hebrew
  in Latin letters, a Hebrew transcript is read so too, D287). Any other field is refused. Answered
  `{"id": "voice_…", "object": "audio.voice", "name", "created_at", "seconds", "bytes"}`.
- `GET /v1/audio/voices` lists the voices **this key** registered; `DELETE /v1/audio/voices/{id}`
  deletes one. Both answer whether registering is on or not.
- **A voice is the key's that registered it.** It is sealed under that key: another key — another
  app's, or this app's next one — neither finds nor opens it. **Revoking a key deletes its voices**,
  and so does its passing its time or its workload ending; **an app that rotates its key registers
  its voices again** with the new one.
- Each app — a named key's app, the configured app key, or a workload — has caps on its voices and
  their bytes, and the pool on all of them; past one, `507`, and nothing is removed to make room.
  It may register so many a day, deleted ones counted (`429`).
  The operator sees each voice's app, size, length and date — never its name or its sample — and
  can remove any.

**Or a voice sent with each speech request, kept nowhere** (D319; an addition — the contract
version is unchanged). An app that keeps its users' recordings itself may send the sample with
every speech request instead of registering it, where the operator has turned that on
(`pool.voices.inline_samples`, off by default; a switch of its own, so a pool may take samples
while registering — and keeping any voice — is off; for the keys `pool.voices.shared` and
`pool.voices.workloads` name, as registering is):

- `"voice": {"audio_sample": "<base64>", "consent": true, "transcript": "…"}` — the file's bytes
  (WAV, FLAC or MP3, as a registration takes) in standard base64 with no spaces, line breaks or
  `data:` prefix; **`consent: true`**, JSON's `true`, the app's statement that the speaker agreed;
  `transcript` optional. Those keys and no other, each once, never beside an `id` (a registered
  voice's `{"id"}` too names its key once).
- It is held to a registration's checks (`consent_required`, `invalid_field`, `bad_audio`,
  `sample_length`, `413 sample_too_large`), then spoken as a registered voice is — by a build on the
  pool's own machines only (`400 voice_local_only`), never sent to a hosted API — and **kept
  nowhere**: not in the voices' store, the answer cache, the request log or any file. Each request
  carries it again.
- Each app may send so many a day (UTC; `pool.voices.max_inline_per_day`, 500), counted when the
  pool accepts the request and given back where no host takes it — a `503` waited out and asked
  again is counted once; past it, `429 inline_samples_per_day`. The pool counts how many, never what
  they carried.
- Base64 makes a sample a third larger: the largest a voice may be (16 MB) is a body of about
  21.4 MB, inside a request's default bound of 24 MB (`pool.max_request_mb`). A pool that bounds
  requests lower takes smaller samples too.

**Speech from the pool's own machines** (S24, D265 to D269; an addition — the contract version
is unchanged). A `pytorch` text-to-speech build answers OpenAI's `POST /v1/audio/speech` as it is:

- `model`, `input` (the text, at most 500 characters), `voice`, `response_format`, `speed` (0.25 to
  4) and `seed`. Any other field — `instructions` among them — is `400 unsupported_feature`, or
  dropped where the app sends `X-GPM-Unsupported: drop` (said in `X-GPM-Dropped`). A stream of
  events (`stream_format: sse`) is refused either way: the speech comes whole.
- **`voice`**: one of the build's own voices by name (VoxCPM2's is `default`, spoken where none is named),
  or **a voice this key registered**, as OpenAI names a custom voice: `{"id": "voice_…"}` and nothing
  beside it — or, where the operator allows it, **a voice sent with the request**,
  `{"audio_sample", "consent", "transcript"}` (above; D319). Any other object is `400 invalid_voice`.
  OpenAI's voice names (`alloy`, …) are refused, or the build's default voice speaks where the app
  allows drops.
- A registered voice is opened with the key the request presents, in its workload, and spoken only
  by a build on the pool's own machines — never sent to a hosted API (`400 voice_local_only` where
  the model has no such build). Off for the key's workload, `403 voices_off`; a voice this key did
  not register — another app's, another workload's, or the app's own under a rotated key —
  `404 no_such_voice`; a revoked key, `401`. Speech in a registered voice, or in one sent with the
  request, is never kept in the answer cache. A `voice` object is never passed to a hosted API, so a
  hosted provider's own custom voices are not reachable through the pool.
- **`response_format`**: `mp3` (the default, as OpenAI's), `opus` (Ogg), `wav`, `flac` or `pcm`
  (24 kHz, 16-bit little-endian, no header), answered as the audio's bytes with its type
  (`audio/mpeg`, `audio/ogg`, `audio/wav`, `audio/flac`, `audio/pcm`) and `X-GPM-Translated`.
  **`aac` is not offered**: no encoder for it is in the engine — refused, or answered in mp3 where the
  app allows drops.
- **Every answer carries an inaudible watermark** (AudioSeal, D266): a detector can tell it was made
  by a machine. No field or setting turns it off.
- **Hebrew**, where the build has the Hebrew step, is read to the model as Latin letters with no
  stress mark (D275, D291), word by word: a word the app wrote any Hebrew mark on is read from its
  own marks (its meteg, U+05BD, marking a spoken shva where it writes one; an ole, U+05AB, is
  accepted but no longer changes how its word is read — it is still a mark, so a word carrying it is
  the app's); every other word is given its vowels and spoken
  shvas by the step, which reads the whole text with the app's marks taken out (D267, D279). So an
  app may point only the words it must decide — לָךְ (to a woman) where the step would guess לְךָ
  (to a man) — and leave the rest. Latin letters the app writes itself are handed to the model as
  written, accents and all: an app that wants a stress marked writes that word in Latin itself
  ("bapárk"), and it reaches the model as written. What the app sent is what the pool keys its
  answers on.
- **`"read_as": true`** (a GPM field; D280) asks how the text would be read aloud instead of the
  speech: answered `200 application/json`
  `{"object": "speech.read_as", "model", "input", "read_as", "hebrew"}` — `input` the text as sent,
  `read_as` the text the speech model is handed (Hebrew in Latin letters with no stress mark where
  the build has the Hebrew step, D291; any other text as sent, its runs of spaces made one), `hebrew` whether
  the step read it. Only the Hebrew step runs: no speech, no audio, no watermark. Asked of a build
  here, the request is held to the same rules as speech — its other fields, its voice (opened as
  above, its sample never sent), its 500 characters, a stream refused. `read_as` is `true` or
  `false` (`false` is speech), anything else `400 invalid_field` (leave it out for speech: a `false` is passed to a hosted API as
  sent, as `seed` is). It is asked of the model's builds on the pool's own machines
  alone; **a model only a hosted API speaks is answered by the pool itself**, with `read_as` the
  text unchanged and `hebrew` false — a hosted API is given the text as written — no hosted API
  asked, its text checked to be text and a stream refused, nothing else judged. Free; never kept in the answer cache, nor by the SDK's own (`PoolClient.read_as`).
  *Named limits*: a model served here and by a hosted API is answered by the build here, though its
  speech may come from the hosted API; and in the router it takes one of the host's workers as any
  request does, so on a host of one worker it waits for a speech or clip running there — the build's
  own server never makes it wait on a generation, but refuses it (`503`) for Hebrew without marks
  while a clip of a size not yet measured runs alone there, as it refuses every request then.
- Free per request: held and charged nothing.

**Sound from words** (S29, D346, D347; an addition — the contract version is
unchanged). `POST /v1/audio/generations` (and `/w/<name>/…`) makes a sound that is not speech —
an effect, an ambience, a short cue — from words, synchronously, answered as the sound's own bytes.
It is the pool's own path: OpenAI has none. A build of the pool's own machines serves it (a
`pytorch` build of task `text-to-audio`); no hosted API does yet, and a model with no such build is
`400 kind_not_served`, as a sound build is on `/v1/predict` and `/v1/audio/speech`.

- The request, JSON: `model`; `prompt`, what to hear, 1 to 2,000 characters; `seconds`, from 0.5 to
  the pool's `sounds.max_seconds` (30 by default; left out, `sounds.default_seconds`, 10 by
  default); `response_format`, `wav` (the default), `flac`, `mp3` or `opus` (Ogg); `seed`, 0 to
  2³¹−1; `negative_prompt`, at most 2,000 characters; `steps`, 1 to 100 (left out, those the build's
  catalog entry states, else the model's own); `guidance`, 0 to 50; `n`, 1 alone. A field outside
  its bounds is `400 invalid_field`, naming it, before any host is chosen; a field the pool reads
  sent as `null` is unsaid. The model's own longest sound still holds (47 s for Stable Audio Open
  1.0): a longer one is refused by its build, by name, as is a `negative_prompt` with a `guidance` of
  1 or less, which would not read it.
- A field the build cannot take is `400 unsupported_feature`, or dropped where the app sends
  `X-GPM-Unsupported: drop` (said in `X-GPM-Dropped`); a `steps`, `guidance` or `negative_prompt`
  its pipeline does not take is refused by its build, by name. A stream is refused either way: the
  sound comes whole.
- **Text in only**: no field takes a recording, and no build that speaks serves sound.
- The answer is the sound's bytes, typed by its format (`audio/wav`, `audio/flac`, `audio/mpeg`,
  `audio/ogg`), in the model's own channels at its own rate — Opus at 48 kHz — held whole up to
  `delivery.max_picture_mb` (a larger one is `502 answer_too_large`), with `X-GPM-Translated` and what was made: **`X-GPM-Seconds`**, **`X-GPM-Sample-Rate`**,
  **`X-GPM-Channels`**, and **`X-GPM-Seed`** where the request named no seed, so a sound liked can be
  asked again with it.
- No mark is put on a made sound (D349); speech's watermark (D266) stays speech's.
- Kept in the answer cache only where the app says `X-GPM-Cache: use`.
- Free per request: held and charged nothing.

**A recording made better** (S29, D358, D359; an addition — the contract
version is unchanged). `POST /v1/audio/enhancements` (and `/w/<name>/…`) takes a recording and
answers it cleaner — noise, echo and a narrow band taken out of speech — synchronously, as the
recording's own bytes. It is the pool's own path: OpenAI has none. A build of the pool's own machines
serves it (a `pytorch` build of task `enhance-audio`); a model with no such build is `400
kind_not_served`, as an enhancement build is on every other path.

- **Off unless the operator turns it on**: `enhancements.enabled`, and for whom — `shared` (the
  app key and every named app key) and `workloads` (by name). A key it does not cover is `403
  enhancements_off`, `detail` naming the setting that keeps it out. It hands the recording to the
  engine's audio decoder, which no other path reaches without a switch.
- The request, `multipart/form-data` as a transcription's: `file`, the recording as a file part;
  `model`; `response_format`, `wav` (the default), `flac`, `mp3` or `opus` (Ogg). Each once; **any
  other field is `400 invalid_field`**, naming it. The recording is read from its header and never
  decoded by the router: WAV, FLAC or MP3 by its first bytes, 8 to 48 kHz, one or two channels, at
  least 0.5 s and at most the pool's `enhancements.max_seconds` (120 by default) — each refused `400
  invalid_field` naming `file`, before any host is chosen, as is text or a link in the file's place.
  The body is held to `pool.max_request_mb` first (24 MB by default: about four minutes of 48 kHz
  16-bit WAV in one channel).
- The answer is the cleaned recording's bytes, typed by its format (`audio/wav`, `audio/flac`,
  `audio/mpeg`, `audio/ogg`), **in one channel** — a two-channel recording is mixed to one first —
  at the recording's own rate and length (Opus at 48 kHz; an MP3 at 48 kHz where MP3 holds no such
  rate), held whole up to `delivery.max_picture_mb` (a larger one is `502 answer_too_large`), with
  `X-GPM-Translated`, **`X-GPM-Seconds`**, **`X-GPM-Sample-Rate`** and **`X-GPM-Channels`** (`1`),
  and **`X-GPM-Watermarked: true`** where the model marks its answers (below).
- A recording its build could not clean before its deadline, at the speed it has measured on its
  machine, is refused by the build before it starts (`400`, in OpenAI's shape, saying about how long
  it would take): on an M-series Mac that is about two minutes of 16 kHz audio, about 45 s at 48 kHz.
- **Kept nowhere**: never in the answer cache, even with `X-GPM-Cache: use`; the pool keeps nothing
  of the recording.
- A model whose network re-synthesises the voice marks every answer with speech's watermark (D266); a
  denoiser's answers carry none. Which one a model is, is decided when its network is admitted
  (D359); the first, RE-USE, is a denoiser.
- Nothing is attested, and no voice is made: a cleaned recording registered as a voice meets the
  voice rules as any recording does (D253, D319). To transcribe a cleaned recording, the app sends it
  on as a second request — the SDK's `transcribe_cleaned()` does both.
- Free per request: held and charged nothing.

**A picture's foreground cut out** (D386; an addition — the contract version is unchanged).
`POST /v1/images/cutout` (and `/w/<name>/…`) takes a picture and answers, synchronously, a PNG of
it with its background made transparent — or the mask alone. It is the pool's own path: OpenAI has
none. A build of the pool's own machines serves it (a `pytorch` build of task `image-matting`); a
model with no such build is `400 kind_not_served`, as a cutout build is on every other path, and a
model the catalog does not hold is `404 model_not_in_pool` — nothing is ever fetched for a request.

- **Off unless the operator turns it on**: `cutouts.enabled`, and for whom — `shared` (the app key
  and every named app key) and `workloads` (by name). A key it does not cover is `403 cutouts_off`,
  `detail` naming the setting that keeps it out. It hands the picture to the engine's picture
  decoder at its own size, which no other path does without a switch.
- The request, `multipart/form-data`: `image`, the picture as a file part (PNG, JPEG or WebP);
  `model`; `output`, `rgba` (the default) or `mask`. Each once; **any other field is `400
  invalid_field`**, naming it. The picture is read from its header and never decoded by the router:
  PNG, JPEG or WebP by its first bytes, its size said, at most the pool's `cutouts.max_pixels` (16
  megapixels, the most there is), no side more than eight times the other, one still picture — each
  refused `400 invalid_field` naming `image`, before any host is chosen, as is text or a link in the
  file's place. The body is held to `pool.max_request_mb` first (24 MB by default).
- The answer is a PNG (`image/png`) at the picture's own width and height, turned as its camera
  said: `rgba`, the picture with the mask as its transparency (a transparent picture is laid on
  white first); `mask`, the mask alone in one 8-bit channel, white the foreground. Held whole up to
  `delivery.max_picture_mb` (a larger one is `502 answer_too_large`), with `X-GPM-Translated`,
  **`X-GPM-Width`** and **`X-GPM-Height`**.
- The network runs at its own square size (1024 by 1024 for BiRefNet) whatever the picture's, and
  its mask is scaled back: fine edges — hair, fur — are as fine as that size holds.
- **Kept nowhere**: never in the answer cache, even with `X-GPM-Cache: use`; the pool keeps nothing
  of the picture.
- Free per request: held and charged nothing.

**Pictures and sound travel inside the request.** A chat message may carry an image (an
`image_url` part whose URL is a `data:` URL, an `input_image` part, or Ollama's `images`) or
sound (an `input_audio` part), and the pool sends it only to a build that accepts that input. So
may what an embedding request embeds (`messages`, or `input` and its items) and a ranking's query
and each of its documents (a string, or an object of `content` parts), read the same way.
A picture or sound given by link, or a part type the pool does not know, is refused `400
media_not_inline`: a link would make the engine host fetch it from its own network. **A clip** (a
`video_url` part, D334) travels the same way, a `data:` address only, and goes only to a
build whose catalog entry lists `video` and whose engine says it reads one — never to a build that
states nothing, as a picture may; elsewhere `400 input_not_accepted`.

**An upload is read as the pool reads JSON**: the `model` field once, in lower case, as a field
of its own and never as a file. The pool rewrites the form before forwarding it, so the engine
reads exactly what the pool checked; the file's bytes are not changed. A form it cannot read
cleanly is `400 bad_upload`.

**A trained model is asked on one path** (D178): `POST /v1/predict` with
`{"model": "...", "inputs": {...}}`, answered `{"model": "...", "outputs": {...}}`. What
`inputs` holds and what `outputs` means are the model's, as its build declares them — an ONNX
build (D179) names its inputs and prepares them (a picture as a base64 string, decoded and resized
by the pool), a container build (D180) receives them as sent. A picture is never a link.

**A video is a job** (S25, D256 to D259; an addition — the contract version is unchanged).
`POST /v1/videos` takes `model`, `prompt`, `seconds` and `size` as OpenAI's video API does — JSON, or
a form as OpenAI's own client sends it — and optionally `input_reference` (one PNG, JPEG or WebP
picture of at most 4 MB to bring to life: a form's file or a `data:` address, never a link), `seed`,
`negative_prompt`, `steps` and `guidance`. What it does not name is the pool's default
(`videos.default_seconds`, `videos.default_size`); a clip is asked at the frame rate its model's
catalog entry states (`fps`, D296) — or the build's, where `model` names a build's tag — else at
`videos.fps` frames a second — `seconds` × that rate frames, within `videos.max_frames`.
Everything is read and bounded before the job is written: a field no engine takes is `400
unsupported_feature` (or dropped with `X-GPM-Unsupported: drop`, said in `X-GPM-Dropped` — a name of anything but
letters, digits and `_.-` counted there, not named); a length,
size or frame count past the pool's is `400 invalid_field`. A picture goes only to a build that takes
one to start a clip from: a text-to-video build may (D262, D282, D297), and the host's agent says which do;
where no ready machine's build of the model takes one, and no machine the pool could rent would, the
job is `400 input_not_accepted`. Such a build resizes the picture to exactly the clip's `size`, so an
app asks a size of the picture's own shape. **Reference pictures** (D284; an optional addition — the
contract version is unchanged): `reference_images`, 1 to 3 pictures (on the pool's own builds; up to
6 where a hosted API's clips take 6, D385 — more than its model takes is `400 invalid_field` naming
its limit) of the people, objects or places
to draw into the prompt's scene — in JSON a list of `data:` addresses, in a form one file part each,
all named `reference_images`; `null` or `[]` is none. Every picture of a job — `input_reference` and
each reference — is PNG, JPEG or WebP by its first bytes, at most 4 MB, and its header must say its
size: at most 16 megapixels, no side more than 8 times the other; each reference is also at least 16
pixels on its shorter side; and it is still — an animated PNG or WebP is refused, while a JPEG carrying
further images (a phone's gain map or depth map) is taken and read by its first, the photo itself. A
picture outside these is `400 invalid_field`, naming it (`reference_images[1]`). They go only to a
build that draws from reference pictures — the host's agent says which do — and a job no ready
machine's build takes is `400 input_not_accepted`, as a picture to start from is; a build that takes
references need not take a picture to start from too. Where a host's agent says nothing of what its
builds take (one older than gpm-agent 0.49.0), the job is sent as before and its engine refuses it,
the job `failed` with `engine_refused`. **A build distilled to draw without guidance** (D297) refuses
a `guidance` over 1 and any `negative_prompt` (an empty one too), and the pool knows which builds those
are (D326; an addition — the contract version is unchanged): the host's agent says so, or the
operator's catalog does. Guidance is then carried as a picture is: a job asking for it goes only to a
build that takes it — where a model has a distilled and a guided build, to the guided one — and where
every build of the model the pool could hold is said to draw without it, or every ready machine's
build is and none the pool could rent would take it, the job is `400 input_not_accepted` when it is
asked for, nothing written, its detail naming `guidance (a `guidance` over 1, or a `negative_prompt`:
a build distilled to draw without guidance takes neither)`. A job accepted before its machines said so
(or before a change to the catalog) is `failed` with `input_not_accepted` once they have, rather than
waiting out `videos.max_queued_s` — as is one carrying a picture. Send a guidance of 1 or none, and no
negative prompt, to have it drawn there. Where a host's agent says nothing of it (one older than the
release that says it), the job is sent as before and a distilled build's engine refuses it, the job
`failed` with `engine_refused`. **Steps**: a job that names no `steps` is drawn at the steps the
catalog entry of the build that runs it states, where it states some (D327) — a distilled
build's own, say — else at its pipeline's own default; the job's own `steps` always win. A field the
pool reads, named in another letter case, is `400 ambiguous_field` in a form as in JSON. Each reference is placed whole on a white
canvas of the clip's `size`, so nothing of it is cropped. Accepted, the job is answered at once,
`202`, as OpenAI's video object: `{id, object: "video", model, status, progress, created_at,
completed_at, expires_at, seconds, size, error, cost_usd, cost_max_usd, client_ref, waiting}`. `GET /v1/videos/{id}` says how it is going —
`queued` (waiting for a machine, or claimed and waiting for its worker — for a model only a
machine the pool rents could serve, the queued job is what asks the shared lease for one, D315), `in_progress` with
`progress` from 0 to 100 as the engine's steps go, `completed`, or `failed` with `error: {code,
message}` (`host_lost` after `videos.max_attempts` runs lost with their machine or the router
running them, or, for a workload's job, the fourth time its machine is taken away or destroyed (D394),
`engine_refused`, `input_not_accepted` — see above,
`engine_failed`, `content_refused` — a hosted API's safety system would not make it, below —
`bad_output`, `clip_too_large` — over the most a clip may be, `videos.max_clip_mb` — `deadline`,
`no_capacity`, `store_full`, `store_unwritable` — the pool's store of clips could not be written). `GET
/v1/videos/{id}/content` is the clip (`video/mp4`, or `video/webm` where the engine makes that) once
`completed` — `409 video_not_ready` before, `404 video_gone` where the pool's store no longer has it
or it is damaged there: it cannot be recovered, and is made only by a new job — fetched as often as the app likes until `expires_at`,
24 hours from when the job finished; then the job and its clip are gone. **A job says what it costs** (D371; an addition — the contract version is
unchanged): two fields OpenAI's object does not have, in the create answer, each `GET` and the list.
While `queued` or `in_progress`, **`cost_max_usd`** is the most it can be charged as things stand —
what earlier runs of it were charged, plus what the run in progress holds against the pool's hosted
budget, or, where none holds anything, the most a run was worked out to hold when the job was written:
a hosted API's clip, its worst case at the dearest of its model's priced builds (below); the pool's own
machines, `0`. Once `completed` or `failed`, **`cost_usd`** is what it was charged, all told — the
same figures as the request log's rows of it: a hosted API's clip, its charges below (a run the
provider failed and started again is charged too); the pool's own machines, `0` — they charge an app
nothing — as is a hosted job never started. The other field is `null`, and so is either where the pool
cannot know it (a job written before it kept them). **A job runs for as long as
its model may** (D314; an addition — the contract version is unchanged): the limit the machine it
runs on sets for the model on its entry (D321), else the pool's limit for the model,
`pool.max_run_s`, where either sets one — longer or shorter than the defaults, or none — and
otherwise the shorter of the pool's `videos.max_run_s` and the model's own task deadline; past it the
job is `failed` with `deadline` and not run again. **A clip has sound where its
model makes it** (D297; an addition — the contract version is unchanged): a second stream in the same
file — AAC in an MP4, Opus in a WebM — cut to its frames' length, never longer; a clip from a model
that makes none has no sound stream, as before. Nothing in the job says which — OpenAI's video object
has no such field — so an app that cares reads the clip's own streams. **A clip asked for without
sound** (D376; an addition — the contract version is unchanged): **`sound`** — JSON's
`true` or `false`, or a form field `true` or `false`, named once as every field is — set to `false`
asks for a clip with **no sound stream**, whatever its model makes; left out (or `null`), a clip has
the sound its model makes, and `true` asks the same — it never adds sound to a model that makes
none. Any other value is `400 invalid_field`. Asking for silence in the prompt is not reliable on a
model that makes sound; this is. A machine's engine leaves the sound out where its model's call has
a switch for it (Kandinsky 6's, so no sound is drawn at all — which also changes the frames a seed
draws), and otherwise makes it and leaves it out. Such a job goes only to a build whose engine says it
takes `sound: false` (`no_sound` in what its agent reports — every text-to-video build of an agent
from the release that adds it, but a speech-driven one): where no ready machine's build says so it is
**`400 input_not_accepted`**, nothing written, and, as for a speech track, **no machine is rented
for one**. A job accepted for a model whose clips a hosted API makes by the time it runs is
`failed` with `engine_refused`, never made with sound. `sound: false` is **`400
invalid_field`** with `input_audio` (the track is the clip's sound) and with `source_video` (the
job gives a clip sound); a model whose clips a hosted API makes is refused it **`400
unsupported_feature`**, as any field it does not take — or, with `X-GPM-Unsupported: drop`, it is
dropped (said in `X-GPM-Dropped`) and the clip has the sound the API makes. `DELETE /v1/videos/{id}`
removes a job whatever its state — a running one is stopped, its machine's engine between steps —
and `GET /v1/videos` lists the key's own. **A job is the key's that started it**: another key's is
`404`, exactly as one that never was, and its clip is sealed to that key (D258): only a request
presenting it opens the clip, and the pool cannot.

**A workload's key starts jobs too** (D394; an addition — the contract version is unchanged), here or
under `/w/<name>/v1/videos`: for that workload's own models, on its own machines alone, under limits
of its own; its jobs are the workload's, whichever of its keys started them. Such a job waits
`queued` for as long as the workload runs and says what for: **`waiting`**, `{code, since, message}`,
its `code` `machine_starting`, `no_machine_available`, `renting_stopped` or `waiting_turn` — `null` on
every other job. When the workload is over before it, it is `failed` with `workload_ended`,
`workload_time_up` or `workload_cap_reached`. The clips finished by then are fetched and removed with the
same key until they expire. The whole of it, with an example of each call, is in
[workloads.md](workloads.md) §15. A provisioning key starts no job (`403 provisioning_key`).

**The app's own reference for a job** (D387; an optional addition — the contract version is
unchanged): **`client_ref`**, a field of `POST /v1/videos` (JSON or a form, named once as every
field is), so an app whose start ended without an answer — a timeout, a lost connection — finds the
job it started rather than guessing, and never starts it twice. Its rule is `X-GPM-Tag`'s: 1 to 64
characters of `A–Z a–z 0–9 . _ : = @ -`; anything else is **`400 invalid_field`** naming
`client_ref`; `null` is none. It is **opaque**: kept on the job and said on every job object —
the create answer, `GET /v1/videos/{id}` and each item of `GET /v1/videos` — as `client_ref`
(`null` where none was given), and read by nothing that routes, holds, charges or admits a job; it
never reaches an engine. It is **unique per key among the jobs the pool keeps**: a start naming a
reference a job of the same key still carries — queued, running, completed or failed, until it is
removed (`DELETE`, or the operator's) or passes its `expires_at` — is **`409 client_ref_in_use`**,
before anything is written, counted, held or queued, its body naming that job:
`{"error": "conflict", "reason": "client_ref_in_use", "detail": "…", "video_id": "video_…",
"client_ref": "…"}`. So sending the same start again is safe: it either starts the job or says
which job it is. The look and the write are one transaction, and the job table holds one reference
per key besides, so two starts at once with one reference make one job. A job removed or past its
time frees its reference. Another key's reference never collides and is never revealed.
**`GET /v1/videos?client_ref=…`**, held to the same rule (and given once), lists only this key's
job carrying it — a list of none or one.

**A clip a hosted API makes** (D340; an addition — the contract version is unchanged): a
model the operator gives a hosted build that serves video (today Google's, through `gemini-api`) is
asked on the same paths, the same way, and read against that API's own limits before the job is
written: its sizes — `640x360`, `1280x720`, `1920x1080`, `3840x2160` and their portrait turns
(`720x1280`, …), within `videos.max_side`; `1280x720` where the job names none — 3 to 15 seconds
(within `videos.max_seconds`; unsaid, `videos.default_seconds`, brought within them), at 24 frames a
second; a picture to start from or up to 6 reference pictures, not both (D385: a job is read with up
to 6, the most any engine takes, and held to its model's own limit once its model is known — 3 on the
pool's own builds — past which it is `400 invalid_field` naming the model and its limit). `seed`, `negative_prompt`,
`steps` and `guidance` are `400 unsupported_feature` (or dropped with `X-GPM-Unsupported: drop`); a
size its price names no rate for is `400 invalid_field`. It is paid from the pool's hosted budget
(`pool.bursts.hosted`, D165): where there is none, or the clip's worst case is past its
`per_request`, `per_day` or `per_month`, the job is `503 no_allowed_source` — waiting cannot help; a budget full for today
leaves it `queued` until there is room, or `no_capacity`. The clip comes with the sound the model
makes: the API is asked nothing about it, so `sound: false` is `400 unsupported_feature` (above). Its `progress` stays 0 while the provider makes it — the provider says none. Besides the codes
above, such a job may fail **`content_refused`** (D383; an addition — the contract version is
unchanged): the provider's safety system would not make it — its start refused, or its operation
failed, with a code of its "generation blocked" family that names a policy (`safety`,
`content_blocked`, `prohibited_content`, `blocklist`, `spii`, `recitation` and their `image_` forms);
`error.message` carries the provider's words (the operator sees only the code). It is final: never
started again, here or at another host, and nothing is held against the provider; refused at its start
it costs nothing, failed as an operation it is charged as any failed operation. A job may also fail `no_access` (the provider said the pool's key may not use the model — its
tier or its billing: the message names the provider's status and error code), `provider_lost` (the
provider no longer has the clip it was making, answered starting it with a server error, or the pool
could not learn or keep the name of what it started: it may have started it, so it is never started
again, and it is charged as held) or `provider_cancelled`; one the
provider is busy for, or whose account is out of money, waits `queued`. Removing a job a router is running, or its
run limit passing, stops it at the provider too; a removed job that was being made is charged what it
held.

**A picture made to speak** (S27, D337, D338; an addition — the contract version is
unchanged). A job may carry **`input_audio`**, one speech track its clip follows: in JSON a
`data:audio/…;base64,` address, in a form a file part — never a link (`400 media_not_inline`). It is
WAV, FLAC or MP3 by its first bytes, read from its header and never decoded by the router: 8 to 48
kHz, one or two channels, 1 s to `videos.speech_driven.max_seconds` (20 by default; the operator's,
with no ceiling of the pool's) and at most `videos.speech_driven.max_audio_mb` (12 by default);
outside these, `400 invalid_field` naming it. A model whose clips a hosted API makes takes no track:
one sent is refused `400 input_not_accepted`, even under `X-GPM-Unsupported: drop`. Such a job:

- is refused **`403 speech_driven_off`** unless the operator turned it on
  (`videos.speech_driven.enabled`, and `shared` for the app key and the named app keys — turning
  voices on does not), whatever else it carries;
- needs **`consent: true`** — JSON's `true`, or a form field `true` — the app's statement that the
  people the clip shows and makes heard agreed, or are not real people; without it `400
  consent_required`. `consent` without a track is `400 invalid_field`. The job records that it was
  attested;
- needs `input_reference`, the picture made to speak (`400 invalid_field` without);
- may leave out `prompt` (the model's own is used); a blank one is `400 invalid_field`;
- **is the track's length**: its `seconds` is the track's, rounded up, and its frames the track's
  seconds at the model's rate (`fps`, D296), rounded up — bounded by the track's bound, never by
  `videos.max_seconds` or `videos.max_frames`, which bound every other clip. A `seconds` shorter
  than the track is `400 invalid_field`; a longer one, up to `videos.speech_driven.max_seconds`, is
  cut to the track. `videos.max_run_s`, and the engine's 1 GiB bound on a clip handed back, still
  hold: a long track the operator allows may end `deadline` or `failed` past them, said. Ask a `size` of the
  picture's shape (512×768 for Kandinsky S2V; the pool's default is `videos.default_size`);
- is counted against its app's UTC day, at most `videos.speech_driven.max_per_day` (100 by default)
  — past it **`429 video_limit`**, `limit: speech_driven_per_day`; a job no machine was ever sent
  (removed, expired or failed before it ran) gives its count back;
- goes only to a build whose engine says it follows a speech track (`speech_track` in what its
  agent reports): never from the catalog's word. Where no ready machine's build of the model says
  so it is `400 input_not_accepted`, nothing written; **no machine is rented for one in this
  release**, and a machine the pool could rent never counts as one that would take it. Such a build
  is said to draw without guidance (D326): a `guidance` over 1 or a `negative_prompt` is refused
  where no other build would take it. A job without a track
  sent to such a build is refused by its engine, `failed` with `engine_refused`;
- keeps the track in its row only while it may run, as its picture is (D257), and its clip's sound
  is the track as sent — cut with the frames, never marked by the pool: speech the pool made carries
  its own mark (D266).

A model's own limit still holds on its engine — Kandinsky S2V hears at most 300 s; a longer track
is `failed` with `engine_refused`, its message saying so — and a clip whose frames the machine
cannot hold is refused there as any clip is (`does_not_fit`), never cut. The pool
makes no speech for a job: **an app chains two requests**, speech (`POST /v1/audio/speech`, in a
registered voice or a sample sent with it, D253, D319) and then the job carrying it.

**A finished clip given sound** (S29, D354, D355; an addition — the contract
version is unchanged). A job may name **`source_video`**, the id of a video job this key started,
with `model` a model that gives a clip sound (one whose operator gave it a container build of `task:
video-to-audio`). Its clip is that job's clip, with sound that fits what it shows — the same frames,
their stream copied by the operator's image, in the same container (MP4, or MOV, for an MP4; WebM for
a WebM, served `video/mp4`, `video/quicktime` or `video/webm`). The app sends no clip: the pool opens
the source with the key presented. Such a job:

- may carry `prompt` (what the sound should be; left out, the model's own — a blank one is `400
  invalid_field`), `seed` and `steps`, and nothing else: `seconds`, `size`, `input_reference`,
  `reference_images`, `input_audio`, `consent`, `negative_prompt` and `guidance` are `400
  invalid_field`, named. Its `seconds` and `size` are its source's;
- needs a source of this key's — another key's, one removed or one never made is **`404
  source_video_not_found`**, exactly as its own paths answer; one past its time **`410
  source_video_expired`**, one whose clip is no longer kept **`410 source_video_gone`**; one queued,
  running or failed **`409 source_video_not_ready`**; one longer than `videos.foley.max_seconds` (15
  by default, by the length it asked) or whose clip is over `videos.foley.max_mb` (32) or 16 MB is
  `400 invalid_field`;
- goes to a model that gives sound alone: a source for any other model is `400 input_not_accepted`
  (a model whose clips a hosted API makes too, even under `X-GPM-Unsupported: drop`), and such a
  model without one is `400 invalid_field`;
- keeps the source clip in its row only while it may run, as a picture is (D257) — so the pool's
  operator can read it there for that time — and lets it go when it ends; the source job is
  untouched;
- fails, besides the codes above, `clip_too_large` (the clip back over `videos.foley.max_mb`) or
  `bad_output` (no clip back, or not in its source's container by its first bytes). The pool never
  decodes the clip; whether its frames and length are the source's is the operator's model's to keep.

The app chains the clip and its sound: two jobs, the second naming the first. With a workload's key
the source is a job of that workload's (D394) — but a workload's machines run one engine (D211), so
in this release none holds both a `pytorch` clip model and the container build that gives its clips
sound.

**Every request body has a size limit**, `pool.max_request_mb` (default 24, under the 25 MB
the engines accept for an upload): over it is `413 request_too_large`, before the body is read.

**Pictures and recordings reach the same hosts text does.** On a pool that rents from a
marketplace, the operator of a rented host can read them (threat model T7).

### What else the pool could serve (D101)

`GET /pool/directory?q=` — with the app key, on the pool's one URL — returns the directory the
operator's pool keeps: every model in Ollama's library with its tags, and each one's builds on
the model hub where they have been looked up, each with the engine options its family has. Each
tag carries **`in_pool`**: whether a request may name it today. It is read-only and informational
— an app cannot add a model, and nothing it reads changes the pool; the operator adds models.
It is served from a cached copy, never by asking a third party while the app waits. The SDK's
`PoolClient.directory(query)` returns it. An optional addition: the contract version is unchanged.

### Status codes an app will see

| Code | Reason field | Meaning | SDK default |
|---|---|---|---|
| engine's own | — | Passed through | returned |
| `401` | — | Missing or wrong app key | raise `PoolAuthError`, never retried |
| `400` | `model_missing` | The body names no model, or is not one JSON object in UTF-8 | raise `PoolRequestError` |
| `400` | `ambiguous_field` | The body names `model`, `stream`, `response_format` or `format` — or a field that carries pictures and sound: `messages`, `input`, `query`, `documents`, a message's `content` or `images` — more than once, or in another letter case: an engine could read a different value than the pool checked (D141, D143). On the picture and speech paths, so are the fields their cost is held from: `prompt`, `n`, `size`, `quality`, `partial_images`, `images`, `mask`, and `negative_prompt`, which carries guidance (D326); `input`, `speed`, `stream_format` (D224) | raise `PoolRequestError` |
| `400` | `kind_not_served` | No build of this model that the pool could hold does what the path asks — a transcription asked of a chat model, or ranking on a pool with no engine for it | raise `PoolRequestError` |
| `400` | `input_not_accepted` | Every build of this model the pool could hold refuses what the request carries (a picture, sound, a clip; guidance — a `guidance` over 1 or a `negative_prompt` — to a build distilled to draw without it, D326) — or every host that could hold a build taking it is ready and either does not hold one or its engine reports the build there does not take it, and no host the pool could rent would | raise `PoolRequestError` |
| `400` | `media_not_inline` | A picture, sound or clip was given by link, or as a part type the pool does not accept; an edit's picture by link or `file_id` | raise `PoolRequestError` |
| `400` | `invalid_field` | A field the most a request may cost is held from is outside what any provider takes: a picture's `n` (1–10) or `partial_images` (0–3), an edit's pictures (1–16), speech's `speed` (0.25–4) or an `input` that is not text (D224); a sound request's field outside its bounds — `prompt`, `seconds` (0.5 to `sounds.max_seconds`), `response_format`, `n`, `seed`, `steps`, `guidance`, `negative_prompt` (D346); an enhancement's `file` (a WAV, FLAC or MP3 recording, 8–48 kHz, one or two channels, 0.5 s to `enhancements.max_seconds`), its `response_format`, or a field its form does not take (D358); a cutout's `image` (a PNG, JPEG or WebP picture of at most `cutouts.max_pixels`, no side more than eight times the other), its `output`, or a field its form does not take (D386). On any inference path and `POST /v1/videos`, an `X-GPM-Tag` outside its rule or sent more than once (D370); a video job's `client_ref`, or `GET /v1/videos`'s `client_ref` filter, outside the same rule (D387) | raise `PoolRequestError`; the SDK refuses a bad `tag=` or `client_ref=` before sending (`ValueError`) |
| `400` | `bad_upload` | An upload the pool could not read as one clean form, one naming the model twice, or a request with more than one `Content-Type` header | raise `PoolRequestError` |
| `400` | `content_encoding` | The request has a `Content-Encoding` other than identity; the pool reads only uncompressed bodies (D144) | raise `PoolRequestError` |
| `400` | `unsupported_feature` | The request must be translated to the other API format (D169) and carries what that format cannot — named in `detail`; on Anthropic's paths in that format's error shape | raise `PoolRequestError`; send `X-GPM-Unsupported: drop` to have it dropped instead |
| `400` | `unknown_option` | `X-GPM-Priority`, `X-GPM-Keep-On` or `X-GPM-Substitute` names a value not on its list — refused rather than treated as none, so a misspelt option never passes (D201) | raise `PoolRequestError` |
| `422` | `content_refused` | A hosted provider's safety system refused a picture request for what it asks or would show (D383): its envelope's `error` is `unprocessable_content`, and it adds `stage` (`input`, `output` or `null`), `categories` (the provider's names, or `null`) and `provider` — `{host, status, code, message}`, the provider's own answer. Final: never tried elsewhere, nothing held against the provider. A video job so refused fails with `error.code` `content_refused` | raise `ContentRefused` (a `PoolRequestError`) with `.stage` and `.categories`; change the prompt or pictures |
| `413` | `request_too_large` | The body is over `pool.max_request_mb`; refused before it is read | raise `PoolRequestError` |
| `400` | `consent_required`, `unknown_field`, `invalid_field`, `sample_missing`, `bad_audio`, `sample_length` | A voice's registration (D253), or a voice sent with a speech request (D319): no `consent: true`; a field other than `name`, `audio_sample`, `consent`, `transcript`; a name or transcript out of bounds; no sample file; a sample that is not WAV, FLAC or MP3 read plainly from its header — or, sent with speech, not strictly standard base64 — or outside 8–48 kHz, mono or stereo; one under 5 or over 60 seconds | raise `PoolRequestError` |
| `403` | `voices_off` | The operator keeps no voices for this key's workload (`pool.voices.enabled`, or its scope) — on the voices paths, or a speech request naming a registered voice; or takes no sample with a speech request for it (`pool.voices.inline_samples`, or its scope, D319). `detail` names the setting that keeps it off | raise `PoolRequestError` |
| `404` | `no_such_voice` | This key registered no voice by that id — another key's voice included, and a rotated or revoked key's | raise `PoolRequestError` |
| `400` | `invalid_voice`, `voice_local_only` | A speech request's `voice` is an object other than `{"id": "voice_…"}` or a sample sent with it, `{"audio_sample", "consent", "transcript"}` — each key once, never the two mixed; or it names a registered voice, or sends one, for a model with no build on the pool's own machines (D269, D319) | raise `PoolRequestError` |
| `413` | `sample_too_large` | A voice's sample is over `pool.voices.max_sample_mb` | raise `PoolRequestError` |
| `429` | `registrations_per_day` | This app registered as many voices in the last 24 hours as the pool allows (`pool.voices.max_registrations_per_day`), deleted ones counted | raise `PoolRequestError`; register later |
| `429` | `inline_samples_per_day` | This app sent a voice's sample with as many speech requests today (UTC) as the pool allows (`pool.voices.max_inline_per_day`, D319) | raise `PoolRequestError`; send later, or register the voice |
| `507` | `app_voices_full`, `store_full`, `store_unwritable` | This app keeps as many voices, or bytes of them, as the pool allows it; the pool's store of voices is full; or the sample could not be written. Nothing is removed to make room: delete a voice first | raise `PoolRequestError` |
| `429` | `video_limit` | A video job past its key's limit (D256): `limit` names it — `jobs_per_key` (queued and running, `videos.max_jobs_per_key`), `clips_per_key` (finished clips kept, `videos.max_clips_per_key`), for a workload's key `jobs_per_workload` and `clips_per_workload` (`videos.max_jobs_per_workload`, `videos.max_clips_per_workload`, D394), or `speech_driven_per_day` (jobs carrying a speech track this app started today, UTC, `videos.speech_driven.max_per_day`, D337) | raise `PoolRequestError`; wait for a job to finish, or remove a kept clip |
| `507` | `store_full` | A video job refused because the pool's store of clips is at `videos.store_max_mb` (D259); nothing kept is evicted to make room | raise `PoolRequestError`; try again once clips are fetched and removed, or expire |
| `409` | `video_not_ready` | A video job's clip asked for before the job is `completed` | poll `GET /v1/videos/{id}` |
| `404` | `video_gone` | A completed job's clip that is no longer in the pool's store, or is damaged there and opens with no key. It cannot be recovered: asking again answers the same | raise `PoolRequestError`; start the job again |
| `404` | `source_video_not_found` | A video job naming `source_video` that is not a job of this key's (D354) | raise `PoolRequestError` |
| `409` | `client_ref_in_use` | A video job's start naming a `client_ref` that a job of the same key still kept carries (D387): nothing was started; `video_id` in the body is that job | raise `ClientRefInUse` (a `PoolRequestError`), its `.video_id` the job; follow it, or remove it to use the reference again |
| `409` | `source_video_not_ready` | A video job naming a source job that is queued, running or failed | raise `PoolRequestError`; wait for the source to complete |
| `410` | `source_video_expired`, `source_video_gone` | A video job naming a source job past its time, or whose clip is no longer kept | raise `PoolRequestError` |
| `403` | `enhancements_off` | The operator cleans no recording for this key's workload (`pool.enhancements.enabled`, or its scope: `shared`, `workloads`; D358); `detail` names the setting | raise `PoolRequestError` |
| `403` | `cutouts_off` | The operator cuts out no picture for this key's workload (`pool.cutouts.enabled`, or its scope: `shared`, `workloads`; D386); `detail` names the setting | raise `PoolRequestError` |
| `409` | `video_sealed_to_another_key` | A workload's clip fetched, or named as a source, with a key of the workload's it was not sealed to (D394): one minted after the clip was finished, or one minted before the pool sealed clips to every key of a workload, where another key started the job. `detail` says which; the clip is kept | raise `PoolRequestError`; use the key it opens with while that works |
| `403` | `workload_key` | `GET /pool/directory` with a workload's key, which reaches its workload's models only, or a provisioning key | raise `PoolRequestError` |
| `403` | `speech_driven_off` | A video job carrying a speech track (`input_audio`) where the operator has not turned them on for this key (`videos.speech_driven`, D337); `detail` names the setting | raise `PoolRequestError` |
| `400` | `consent_required` | A video job carrying a speech track without `consent: true` (D337) | raise `PoolRequestError` |
| `404` | `unknown_path` | The path is not an inference path of any engine this pool runs (§2: only those exact paths are forwarded). A path some engine serves, but none this pool runs, is `400 kind_not_served` instead | raise `PoolRequestError` |
| `404` | `model_not_in_pool` | The model is not in this pool's declared set; it will not be loaded on demand | raise `PoolRequestError` |
| `503` | `queue_timeout` | All workers busy for longer than the queue limit. Where a hosted API had answered busy, the body's `provider` says what it last said — `{host, status, message}` — and `detail` repeats it (D229); so does `no_eligible_host` where a provider's refusal left no host | wait and retry |
| `503` | `preparing` | A host is up but still loading the pool's models | wait and retry |
| `503` | `recovering` | The supervisor is bringing a host back | wait and retry |
| `503` | `hosts_unreachable` | Configured hosts are not answering | wait and retry |
| `503` | `no_offer` | Renting is authorised but no acceptable offer exists right now | wait and retry |
| `503` | `no_lease` | Waiting cannot help until an operator acts: no host this request may be served from holds the model, and nothing will come to — only a machine the pool rents could and no lease of the pool's that may rent is open (or it is past its hours), or the pool rents no machine that would hold it — none could fetch it, say, its repository being gated and the pool holding no token for it (`detail` says so) — or none at all. Anything that may still come is waited for instead: a machine of the operator's that holds it, in whatever state unless taken out of service (`hosts_unreachable`); a hosted API the request may reach (§3); a lease that may rent, however new, before its first machine exists (`machine_starting`). Sent with an app key only — a workload's key has its workload's own lease behind it — and never to a request whose `X-GPM-Keep-On` keeps it off rented machines. `Retry-After` is 60 s | **fail fast** with `PoolUnavailable` (overridable) |
| `503` | `machine_starting` | Only a machine the pool rents could serve this model — no machine of the operator's in service holds it, nor a hosted API the request may reach — every machine the pool could rent for it would serve this request, none that holds it is ready, and a lease of the pool's that may rent is open: the pool is starting one for it as the lease's caps allow, or one is on its way, which `detail` names (D315). The refusal is the asking: a machine is rented for a model while its requests keep arriving, so an app that stops asking may find the machine given up unused. Sent with an app key only, never to a request kept off rented machines. `Retry-After` is 30 s; a machine takes minutes to be ready | wait and retry |
| `503` | `no_eligible_host` | Hosts are ready, but none may take this request. `detail` says which: the request arrived on one engine's own path (`/api/chat`, say) and every ready host runs an engine that does not serve it — the detail names both and the paths that reach every engine — or none holds a build of this model that satisfies the request's schema requirement or pinned runtime class, or takes what it carries — while a host that would is not ready, or after one that would failed this request; or the model is not ready yet on the ready machines that hold it — still downloading or loading there, or failed — while they serve their other models, the detail naming them (D277); or its build there is held back while the machine's engine moves to a version that serves it — its set lacks a package the build needs and the newer set being installed pins it — the detail then saying so in the machine's agent's words, for each such machine (`; on <host>: it needs …: the engine is moving to …, which pins it — …; ask again shortly`), and the request is waited out like any other here: the switch follows the install without waiting for the machine to be idle (D367). Where that build is the machine's only model, the answer is `preparing`, with the same words. Where only hosted APIs out of money could serve it, `provider` names one — `{host, status: null, message}` — and `detail` says since when, in its own words (D230). The request its provider first says it to is answered alike, with `provider` the provider's answer to it — `{host, status, message}` — and `detail` `no other host could take it after the hosted API '<host>' answered <status>: <message>`, no time said; where final, `, which says its account is out of money` follows. Either is **`final: true`** (D380) where nothing else could ever serve it — no machine of the pool, counted as for `hosted_budget_spent` (D378), and no hosted API with money configured with a build that would serve it, loaded or not, in any state but out of service — and its `detail` ends `; nothing else in this pool could serve it, so waiting within the request cannot help`, since an empty account does not fill while a request waits: `Retry-After` stays 30, as no one knows when an operator adds credit (**Money is back**). Where anything else could, the answer is as before, waited out. A model only a machine the pool rents could serve, with no such machine ready while a lease that may rent is open, is `machine_starting` instead | for a path no ready host serves, call the `/v1` paths; otherwise wait and retry; **fail fast** with `PoolUnavailable` where `final` |
| `503` | `host_lost` | The host serving this was taken away before any of the response reached you; nothing partial was sent (§5.1) | wait and retry |
| `503` | `uploads_full` | The pool is holding as many request bytes as it allows (`pool.max_held_request_mb`) | wait and retry |
| `503` | `hosted_budget_spent` | Only a hosted API could take the request now, and the budget it is paid from — the pool's shared one, or the workload's — has no room left for its worst case (D166). Where a machine of the pool could serve the model — its workload's own, the shared workload's it may use, or one the pool could rent for it — a machine freeing serves it, and the answer is waited out (`Retry-After` 30 s). **`final: true`** (D378) where no machine of the pool could ever serve the model: then `detail` names the limit that refused it, and `retry_after_s` and `Retry-After` are the seconds until the request could first fit — the latest start of a UTC day or month among every limit it is over, of every budget that refused it (a month spent too outlasts its day) — or 30 where it never can: its worst case is over `per_request`, or over a day's or a month's whole limit, by itself, so only a shorter request or fewer tokens fit. Where a machine could serve it the limit changes nothing: no budget stands in a machine's way | wait and retry; **fail fast** with `PoolUnavailable` where `final` |
| `503` | `no_allowed_source` | No source that the request's options (or the plan's defaults) and the plan's rules allow serves this model in this workload — a `batch` request for a model only hosted APIs serve, say; or a video job for a model a hosted API makes, with no hosted budget to pay for it or a worst case past its `per_request`, `per_day` or `per_month` (D340). `detail` names the option or rule. Waiting cannot help (D201) | **fail fast** with `PoolUnavailable`; send other options or ask the operator |
| `502` | `answer_too_large` | A sound, a cleaned recording or a cut-out picture larger than the pool holds whole (`delivery.max_picture_mb`, 100 MB by default; D346, D358, D386): it is never streamed without what is said of it. Not run again | raise `PoolRequestError`; ask a shorter one or a compressed format, or send a smaller picture |
| `504` | `deadline_exceeded` | The request's `X-GPM-Deadline` had passed when the request arrived, or passed while it waited for a worker | **fail fast** — the app already said the answer would be useless |
| `504` | `generation_timeout` | The whole request was sent, and the engine did not answer in time: an answer that comes back whole, within its wait on the host that took it (§5 rule 7) — the detail names the build, the host, the wait and where it came from; a stream, within the longest an engine may stay silent before its first byte (`pool.upstream_read_timeout_s`). Not a host failure: it is not re-run on another host | **fail fast** — sending it again would take as long again |
| `504` | `run_limit_exceeded` | The model ran past the longest one run of it may take — its workload's `max_run_s` for that model (workloads.md §1) — counted from when the pool sent the request to an engine. The pool stopped it and did not run it again. A stream already begun is not answered so: it is cut (§5 rule 6). An addition (D314): the contract version is unchanged | **fail fast** — sending it again would take as long again |

```json
{"error": "no_capacity", "reason": "recovering", "retry_after_s": 30,
 "detail": "rented host outbid; re-bidding on the same machine"}
```

**A browser is answered only from the console's address** (D241). The router sends
`Access-Control-Allow-Origin` — and answers a browser's preflight — only for an `Origin` listed in
the operator's `console.try_models.console_origins`, which is how the console's *Try a model*
screen sends a request as an app. A web app in a browser at any other address cannot read the
router's answers: call the pool from the app's server, where its key also belongs. A client that
sends no `Origin` — every SDK — is answered exactly as before. An engine's own `Access-Control-*`
response headers are never relayed, to anyone: the router alone says which browsers may read.

## 3. Keys

- **App key** — permits inference and `GET /pool/status` — and registering, listing and deleting
  its own voices where the operator allows (§2, D253). Nothing else.
  `GET /pool/status` lists each shared host by `host_id` with its `state` and `last_error` — while
  a host's agent fails to prepare a model, its own reason with how often it has tried and when it
  tries next, cleared when the host is ready — and `supervisor: {running, heartbeat_age_s}`:
  routing carries on without a supervisor, but nothing is probed, recovered, rented or released
  until it is back (D163). Both views list the request options the pool honours under `options`
  (`{"priority": [...], "keep_on": [...]}`, D201); the SDK refuses to send one a pool does not list.
  **Hosted APIs** (D164–D167): an answer may come from a hosted model API the operator configured,
  after the pool's machines, within the app's spending policy (workloads.md §13). The request and
  the answer pass through untouched as ever; what the app sends then reaches that provider. `GET
  /pool/status` shows a workload's budgets and what is left of each.
- **Named app key** (`gpma_`, D193) — an app key the operator made for one app by name, on the
  control API, the CLI (`gpm app create <name>`) or the console. It is an app key in every way an
  app can see: the same requests, the same answers, the same `GET /pool/status`; it never reaches
  the control API. Its requests are counted under its app's name in the pool's stats. The app does
  nothing different — it is given one URL and one key, as ever.
- **Workload key** (`gpmw_`) — permits inference on one workload's hosts and `GET /pool/status`
  for that workload's view; nothing else ([workloads.md](workloads.md) §3, D115). Minted when the
  workload is created, expires with its lease. `/w/<name>/v1/…` means the same as `/v1/…` and is
  refused `403 wrong_workload` with another workload's key. A workload that has ended answers
  `503 workload_ended`, with no `Retry-After`: there is nothing to wait for — but for the clips it
  finished, which its key still reads and removes until they expire (D394). `GET /pool/status` with it
  says besides, in `machines`, what each model's machines are doing, and in `ending` why it is over
  ([workloads.md](workloads.md) §15). A workload may serve
  several models (D118): the request names one of them, as always; any other is `404`, naming the
  workload's models, and `GET /pool/status` lists them in `model_set` and, while some are still
  coming up, in `borrowing_models`.
- **Provisioning key** (`gpmp_`) — lets one application create, read and end its own workloads
  under `/pool/provisioning/…` on this listener, within a grant its operator set (D117). It never
  requests a completion and never reaches the control API. The SDK's `WorkloadProvisioner` uses it;
  the workload's own key is made in the program and only its hash is sent.
- **Admin key** — required for the control API and the console. **Never interchangeable with
  the app key**: an app able to request a completion must not thereby be able to open a lease,
  change a ceiling or release a host.
- Sent as a bearer header, never a cookie. Stored hashed. Created, rotated and revoked from the
  CLI; two app keys may be valid at once so rotation needs no downtime.
- The key is required **on loopback too**. Any web page open in a browser on the same machine
  can send requests to `127.0.0.1`; a required header closes that.
- Off loopback the listener additionally requires TLS — a bearer key over plain HTTP is a
  published key. Its certificate may be a private CA's: the SDK trusts one it is given (§4).

**What each model does, and which the operator chose** (D345, D350, D351, D362, D389; an
addition — the contract version is unchanged). `GET /pool/status`, with an app key or a workload's,
says of the key's own models — the pool's set, or the workload's — and never which host holds one:

```json
"models": {
  "picture-model": {"kinds": ["image"], "inputs": ["text"], "outputs": ["image"], "languages": ["en"],
                    "ready": true, "best_for": {"image": ["default"]}},
  "listener-he":   {"kinds": ["transcribe"], "inputs": ["audio"], "outputs": ["text"], "languages": ["he"],
                    "ready": false, "best_for": {"transcribe": ["he"]}},
  "clip-model":    {"kinds": ["predict", "video"], "inputs": ["image", "text"],
                    "outputs": ["video_with_sound"], "ready": true}
},
"best": {
  "image":      {"default": {"inputs": ["text"], "input_languages": ["en"], "ready": true, "choice": 2,
                             "choices": 2},
                 "by_language": {}},
  "transcribe": {"default": null,
                 "by_language": {"he": {"inputs": ["audio"], "input_languages": ["he"], "ready": false,
                                        "choice": 1, "choices": 1}}},
  "video":      {"default": null, "by_language": {},
                 "by_input": {"text":  {"default": {"inputs": ["text"], "input_languages": null, "ready": true,
                                                    "choice": 1, "choices": 1}, "by_language": {}},
                              "image": {"default": {"inputs": ["image", "text"], "input_languages": null,
                                                    "ready": false, "choice": 1, "choices": 2},
                                        "by_language": {}}}}
}
```

- `kinds`: what the model's builds that this pool could hold serve (`serves`).
- `inputs`: what they take (D389), of `text`, `image`, `audio`, `video`: `text` where a build takes
  words (it serves chat, embeddings, ranking, pictures, speech, sound, clips or a live session); what
  its catalog entry says it takes (`inputs`, D143 — for a model that makes clips, `image` says it
  makes one from a picture, to start from or reference pictures to draw from where its engine takes
  them, D388, and `audio` that it follows a speech track, D389); and what its kind takes by itself — `audio` to transcription, enhancement and a live
  session, `image` to a cutout, `video` to a build that gives a finished clip sound (its source), and
  to a prediction what its build declares (an ONNX build's `as: image` inputs; a `pytorch` build's
  prompt, `text`). A job with what a model cannot take is `400 input_not_accepted`, judged by the
  catalog's `inputs` as ever: `text` here never makes a build take a picture or a recording its
  entry leaves out. Never a word only a job carries (`reference_images`, `speech_track`,
  `source_video`, `no_sound`).
- `outputs`: what they give back (D389), by the kinds they serve — `text` (chat, transcription, a
  live session), `embedding` (embeddings), `ranking` (ranking), `image` (pictures, cutouts), `speech`
  (speech, a live session, and an enhancement: a recording of speech, cleaned), `sound` (sound),
  `prediction` (prediction — said only of a build giving back nothing else: a build that draws
  pictures or makes clips serves prediction as its raw path, and is said by its picture or clip), and for clips `video` or `video_with_sound`. A clip is said
  `video_with_sound` where its build's catalog entry says `makes_sound: true`, and always for a
  build that gives a finished clip sound; else `video`. A model whose clips carry sound is said
  `video_with_sound` alone even where a job may ask its build for a clip without sound (`sound:
  false`, D376): whether a build takes that only its engine can say, and the status speaks from the
  catalog. Builds of one model that differ are each said: a model with a silent build and one that
  makes sound says both. Both lists are a model's, over all its kinds: a model one of whose builds
  serves chat and another a live session is said to take `audio`, though its chat may not; `[]`
  says nothing in these words (a prediction of numbers, or a build that says nothing).
- `languages`: the languages their input
  is in, only where every build says (`languages` in the catalog); `ready`: whether a ready machine
  or hosted API the key may use holds it now — a hosted API its
  provider said is out of money does not count until that mark is cleared (**Money is back**, or — a
  mark a balance read made — a balance read above $0; D382) — a request for one not ready is waited for, or rents, as ever.
- `best_for`: what the operator chose the model for **now** — per operation, `default` (every
  language without its own) and the ISO 639-1 codes it is chosen for (`pool.best`, or the
  workload's, hosts-routing-capacity.md §3.2); for video chosen by what a clip starts from,
  `{video: {input: [language, …]}}` (`text`, `image`, `reference_images`, `speech_track`,
  `source_video`). Only on a model the key may use. Where the operator wrote an ordered list, only
  the list's answer now carries it: its first ready model, or its first where none is ready.
- `best`: the same choice, said by operation and language **without a model's name**, each entry
  with what its model takes (its `inputs`, as `models` says them) and whether it is ready: what an app that knows only what it wants done
  reads — "write the prompt in English" where `input_languages` says so — and its place in the
  operator's list (`choice` of `choices`: 2 of 2 is the second choice, the first not being ready).
  Video chosen by input says the same per input under `by_input`, its `default` null and
  `by_language` empty; a job is matched by what it starts from, the last it carries of `text`,
  `image`, `reference_images`, `speech_track`, `source_video`. An operation the operator chose
  nothing for is absent. The answer follows readiness: an app reads it again when it asks.
- **Advice only**: the pool never substitutes on its own. A request still names its model, as
  always; an app sending one reads the name from `models`.

Requests are otherwise anonymous. The pool does not distinguish between apps holding the same
key: an app counted apart holds a named key of its own (D193); separation — its own hosts, lease
and budget — is by workload ([workloads.md](workloads.md), D115), or by separate pools.

## 4. Client SDK

A small Python package (`httpx` only). **Waiting for capacity is its default behaviour** — an
app opts *out*, not in.

Its core is an **HTTP transport**, not a wrapper function, so the retry behaviour sits
underneath whatever client library the app already uses, with no call-site changes:

```python
from gpm_client import PoolClient, image_part, pool_transport, async_pool_transport

# An app using a higher-level client library: inject the transport once
client = SomeEngineClient(base_url=POOL_URL,
                          http_client_kwargs={"transport": pool_transport()})

# A script: call the pool directly
pool = PoolClient()                         # GPM_URL, GPM_API_KEY from the environment
reply = pool.chat("my-model:7b", messages, format=schema, session_id=sid)
reply.content, reply.served_model
vectors = pool.embed("my-embedder", texts)
pool.chat("my-vision-model", [{"role": "user", "content": [
    {"type": "text", "text": "what is this?"}, image_part("photo.jpg")]}])   # inline picture
text = pool.transcribe("my-speech-model", "call.m4a", language="he").text
ranked = pool.rerank("my-reranker", query, documents, top_n=5)            # best first
labels = pool.predict("my-classifier", {"image": photo_bytes})["label"]      # a trained model (D178)
png = pool.images("my-picture-model", "a lighthouse at dusk", size="1024x1024").pictures[0]   # S21
edited = pool.edit_image("my-picture-model", "add a boat", [png])          # pictures sent inline
mp3 = pool.speech("my-voice", "Good night", voice="nova").audio
rain = pool.sound("my-sound-model", "rain on a tin roof", seconds=8)   # S29: .audio, .seed, .channels
clean = pool.enhance("my-cleaner", "note.wav", format="flac")            # S29: one channel, kept nowhere
said = pool.transcribe_cleaned("my-speech-model", "note.wav", enhance_model="my-cleaner", language="he")
cut = pool.cutout(photo_bytes, model="my-cutter")                         # PNG bytes, background transparent
url, headers = pool.realtime("my-live-voice")    # open with any WebSocket library (D227)
job = pool.create_video("my-video-model", "a kite over the sea", seconds=4, size="832x480")  # a job (S25)
job = pool.wait_for_video(job, on_progress=lambda j: print(j.status, j.progress))
pool.video_content(job).save("kite.mp4")    # opened for this key alone (D258)
pool.wait_until_ready()                     # optional pre-flight for a batch driver
pool.status()["model_set"]                  # GET /pool/status, as the pool says it
pool.status()["models"]["my-model:7b"].get("best_for")   # what the operator chose it for (§3)
```

`wait_until_ready` returns once any host is ready. A ready host need not serve every model yet
(D277): a request for one still being fetched there is answered `503 no_eligible_host`, which the
SDK waits out like any other.

**Video, as a job** (S25, D325; an addition — the contract version is unchanged).
`create_video(model, prompt, seconds=, size=, input_reference=, reference_images=, seed=,
negative_prompt=, steps=, guidance=, source_video=, sound=, tag=, client_ref=)` starts one on `POST /v1/videos` as JSON — each picture a path,
bytes, an open binary file or a base64 `data:` address, sent inside it as a `data:` address named by
its own first bytes (PNG, JPEG or WebP; any other refused before anything is sent), what is not
given left out; `source_video` a job or its id, a finished clip to give sound (D354), with
which `prompt` may be left out (without it, a missing `prompt` is a `TypeError` before anything is
sent); `sound` sent only where it is `True` or `False` (`sound=False`: a clip with no sound
track, D376; anything else a `TypeError`) — and returns
the job, `queued`, as a `VideoJob` (OpenAI's video object; `seconds` a number). `video_status()`,
`list_videos()`, `video_content()` — a `VideoClip`, its bytes, type, build and machine, with
`save(path)` — and `delete_video()` (the job removed whatever its state, a finished one's clip too)
take the job or its id. The clip is opened by the pool for the key presented, to which it is sealed:
the client's own; the SDK neither opens nor keeps it. **`wait_for_video(job, timeout_s=None,
poll_s=2, max_poll_s=30, on_progress=None)`** looks at the job `poll_s` after a look that found its
state or progress changed, half as long again after each that found it as it was, up to
`max_poll_s`, never sooner than a `Retry-After` on the answer, and never past `timeout_s`, where one
last look is made; `on_progress(job)` is called on each change (awaited on the async client where it
is a coroutine). Under `timeout_s` each look is bounded by the time left — the transport's waits for
a pool it cannot reach, and each attempt's own time, at least 2 s — so a pool not answering cannot
hold the wait past it by more than that. It returns the job `completed`; one that ended otherwise
raises `VideoFailed` (`.job`, `.code`, `.message`), and a `timeout_s` passed with the job still queued
or running, or with the pool not answering in time, raises `VideoWaitTimedOut` (`.video_id`, `.job`
as last read) — the job goes on. A `429 video_limit` names the limit met in the error's body
(`limit`), which `PoolRequestError.body` carries. **A job runs where the pool's job runner puts it**, which
reads no request option: a client made with `keep_on` refuses `create_video` with
`PoolOptionNotHonoured`, sending nothing; `priority` and `substitute` are not sent with a job.
**`client_ref=`** (D387) is sent in the body, held to its rule first (`ValueError` before
anything is sent), and said back as `VideoJob.client_ref`; a start naming one a kept job of the key
carries raises **`ClientRefInUse`** (a `PoolRequestError`, exported from the package root) whose
`.video_id` is that job — so an app whose start ended in `connection_lost` or `read_timeout` sends
it again with the same reference, or asks **`list_videos(client_ref=...)`** (a list of none or one),
and never starts the clip twice. Both clients, sync and async.

### Default retry policy

Every field is overridable per call, per client, or by environment variable, in that order.

| Situation | Default |
|---|---|
| `503` other than `no_lease`, `no_allowed_source` and `workload_ended`, whose body does not say `"final": true` | Retry. Wait `Retry-After` if present, else exponential back-off 2 s → 60 s with jitter |
| `503` whose body says `"final": true`, whatever its reason; `workload_ended`; `no_allowed_source` | Fail fast — `PoolUnavailable` with the pool's `reason` and `detail`, never retried (D378, D201): the pool said no wait within the request can change it. The error's `final` is `True`, and its `retry_after` the pool's `retry_after_s` |
| Transport error before any response byte, other than a read timeout | Retry, same back-off — a video job's start only where it never reached the pool (below) |
| Read timeout: the request was sent and no answer came within the read time — for a whole answer, the longer of the client's own and the model's published wait (§5 rule 7) | **Not retried** — `PoolRequestError`, status 504, reason `read_timeout`. The pool may still be working on it; sending it again would run it twice (D144) |
| Failure **mid-stream**, after output was delivered | **Not retried** — `PoolStreamInterrupted`. The app has consumed partial output; only it can decide to redo the call |
| `401` | Not retried — `PoolAuthError` |
| `409 client_ref_in_use` | Not retried — `ClientRefInUse`, a `PoolRequestError` with `.video_id` and `.client_ref` (D387) |
| `422 content_refused` | Not retried — `ContentRefused`, a `PoolRequestError` with `.stage`, `.categories`, `.provider_code`, `.provider_message` and `.cost_usd` (D383) |
| Other `4xx` | Not retried — `PoolRequestError` |
| `503 no_lease` | Fail fast — `PoolUnavailable`; `wait_without_lease=True` to wait anyway |
| Total time allowed waiting — `max_wait` | **Configurable**; ships at 30 minutes. `GPM_MAX_WAIT_S`, `RetryPolicy(max_wait=…)`, or per call. `None` waits indefinitely (what batch drivers usually want) |
| Visibility while waiting | One log line per minute with the reason; optional `on_wait(reason, waited_s, next_try_s)` |

Retrying is safe because a chat or generate call has no server-side effect to duplicate: the
full conversation travels with each request, and tools are executed by the app, not the engine.
A video job's start (`POST /v1/videos`) leaves something behind, so it is sent again only where it
never reached the pool — a connection refused or never made — or the pool answered `503`, which
takes nothing. A connection that fails after it may have reached the pool is `PoolRequestError`,
status 502, reason `connection_lost`, not sent again: whether the job started is for the app to
look (`list_videos()`) — or, where it started it with a `client_ref` (D387), to send again with the
same reference, which starts it or raises `ClientRefInUse` naming it.

### What else it carries

- **Typed errors**: `PoolUnavailable`, `PoolStreamInterrupted`, `PoolRequestError` (and its
  `ContentRefused`, D383), `PoolAuthError`; and, waiting for a video job, `VideoFailed` (its
  `.content_refused` true for a job failed `content_refused`) and `VideoWaitTimedOut`. `PoolRequestError.body` is
  the pool's error answer as it came, where it was a JSON object — what it says beyond its reason
  and words.
- **The facts of each call**: `served_model`, and — where the calling library exposes response
  headers — serving host, runtime class and `pool_wait_s`, so time spent waiting for capacity is
  never mistaken for generation time — and, for a hosted API's whole answer, `cost_usd`. Where headers are not reachable through the app's client
  library, the same facts are in the pool's request log, keyed by session id, for an offline
  join. (A context-local capture hook is a post-v1 item.)
- Sync and async variants of everything.
- **A pool whose certificate a private CA signed**: `PoolClient(verify="/path/to/ca.pem")` (and
  `AsyncPoolClient`, `WorkloadProvisioner`) checks it against that CA file in place of the
  system's authorities; unsaid, `GPM_CA_FILE` names it. An `ssl.SSLContext` may be given instead.
  **Checking cannot be turned off** — `verify=False` is refused: a key sent to a server not checked
  is handed to whoever answers. `verify` is for the client's own connection; given beside a
  `transport`, it is refused (that transport checks for itself). A certificate the client does not
  trust is `PoolUnavailable`, reason `certificate_untrusted`, at once — no wait makes it trusted.

**What it never contains:** host lists, provider names, bids, tunnels, or lease management.

## 5. Time budget — who waits, who retries, who cancels

Several layers can wait on one request. Unrelated, they produce abandoned work: a client gives
up while its request is still queued and retries, the request now exists twice, and a worker
eventually runs a generation nobody is listening to. Under load this feeds itself, and on
rented hosts the waste is paid for. The pool cannot know an arbitrary client's timeout, so the
contract states the budget.

1. **Cancel on disconnect.** When the client goes away the router cancels the upstream request
   and frees the worker at once, queued or generating.
2. **One layer retries for capacity — the client side.** The router's own cross-host retry is
   for one case only: the chosen host failed before the first byte **reached the client**. For a
   streamed response that is the first upstream byte; for a buffered one (§5.1) it is any point
   in the generation. It is attempted `max_redispatch` times (default **once**), on the next
   eligible host in priority order, inside the request's deadline, and never for "no capacity".
3. **The SDK owns client timeouts**, split three ways; callers do not set raw ones.

   | Timeout | Covers | Default |
   |---|---|---|
   | connect | reaching the router | 5 s |
   | time to first byte | queueing + prompt processing | 300 s |
   | between bytes | a stalled stream | 60 s |

   **Invariant, enforced at configuration load:** `router queue timeout < SDK time to first
   byte`. The router always answers a queued request — with a worker or a `503` — before an SDK
   client would give up on it.
4. **Clients without the SDK get an early, clean answer.** The router's queue timeout defaults
   to 30 s, below common HTTP client defaults, then `503 queue_timeout` with `Retry-After`. The
   limits in force are published in `GET /pool/status`.
5. **A deadline bounds the wait, not the run.** A request whose `X-GPM-Deadline` has passed when it
   arrives is answered `504 deadline_exceeded` and sent to no engine; one whose deadline passes while
   it waits for a worker is dropped with the same answer; and one whose host is lost while its answer
   is held (§5.1) is not run again on another host once its deadline has passed (`503 host_lost`).
   The router does not judge whether a request could answer in time. Once a request is sent to an
   engine its deadline no longer ends it: it runs until its answer is whole, its caller goes (rule
   1), the pool's wait for it runs out (`504 generation_timeout`, rule 7), or its model's run limit
   passes (rule 6).
6. **How long a model may run is its workload's word** (D314). A workload may give each of its models
   a run limit, `max_run_s` (workloads.md §1); the shared workload's — an app key's — are the pool's
   (`pool.max_run_s`). The operator may set one for a model on one host, in the host's entry for it
   (hosts-routing-capacity.md §3, D321), which wins on that host. Unset, there is none. A request naming one of the model's builds by its tag
   is held to the model's limit. A run is counted from when the pool sends the request to
   an engine until its answer has all come back to the pool; a request run again after its host was
   lost is counted from its own send. Past the limit, the pool ends its request to the engine — the
   engine sees its connection close and stops, as when a caller goes (rule 1) — and:

   - where nothing of the answer has reached the app — a whole answer, or one held (§5.1) — it
     answers `504 run_limit_exceeded`, and does not run it again;
   - a stream already begun is **cut**: the app's connection is closed before the stream's own end,
     with no final frame and no end to its chunked encoding, as when a host is lost mid-stream. An
     HTTP client reads that as an error; the pool's SDK raises `PoolStreamInterrupted` once some of
     the stream has reached it. Nothing in the stream says why: the request log does (`failed`,
     `run_limit_exceeded`).

   A request served by a substitute model is held to the limit of the model it asked for — unless
   the host it runs on sets one for the substitute on its entry, the host's word for what runs there
   (D321). A realtime session is not limited. A clip job's limit is in §2; a host's entry sets it
   there too.
7. **How long the pool waits for an answer that comes back whole is per model and per host** (D321).
   A whole answer — any request not asked as a stream: a picture, speech, a chat answer — sends
   nothing until it is done, so the pool waits for it on the host it chose as long as:

   1. the model's run limit on that host, where its entry sets one (rule 6);
   2. else the model's own run limit, where its workload (or `pool.max_run_s`) sets one;
   3. else 3× the slowest of its recent whole answers on that host — the last 30 days, at most its
      newest 200 — never under `pool.upstream_read_timeout_s`;
   4. else, never run there, 3× its slowest recent whole answer on any host, never under the same;
   5. else, never run anywhere, `pool.first_run_wait_s` (an hour by default).

   Past it the answer is `504 generation_timeout`, not run again, its detail naming the build, the
   host, the wait and where it came from. A stream is never given a total from these: it may stay
   silent at most `pool.upstream_read_timeout_s` (300 s by default) — before its first byte and between
   its pieces — and runs as long as it keeps sending, up to its model's run limit where one is set.
   `GET /pool/status` publishes each model's wait as `limits.whole_answer_wait_s` (`{model: seconds}`)
   — the longest over the hosts that serve it, since an app cannot know which will answer — and a
   client without the SDK should listen at least that long plus `queue_timeout_s` for a whole answer.
   An engine on the pool's own machines is told the same end, a little later (D324), so one that has a
   deadline of its own and reads it — the pool's `pytorch` engine from gpm-agent 0.67.0 — no longer ends
   a run sooner: past the time the answer is the pool's, `generation_timeout` or `run_limit_exceeded`,
   saying which wait and whose. A hosted API is told nothing.

For non-streaming requests "first byte" is the whole response, so the time-to-first-byte budget
must cover the full generation: the SDK (gpm-client 0.21.0, D321) reads `limits.whole_answer_wait_s`
from `GET /pool/status` before a call when it has not in 10 minutes — one look, never waited out or
retried, a failed look leaving the call as it was — and from any status it reads, and gives a call
to a model the longer of its own read time and that model's wait plus `queue_timeout_s` plus 30 s, so
the pool's own `504` arrives first. A model the pool names no wait for takes the longest it names. A
pool that publishes none leaves the SDK's timeouts as they were.

### 5.1 Buffered delivery from hosts that can be interrupted (D62)

An interruptible host can vanish with no notice, and a streamed response is by then partly in
the app's hands. So, **by host kind**, the router may hold a response until it is whole:

| Host kind | Default | |
|---|---|---|
| `rented-interruptible` | `buffered` | The operator may set `stream` |
| `rented-on-demand`, `fixed-remote`, `local` | `stream` | These do not vanish without notice |

`GET /pool/status` publishes the policy under `delivery`, so an SDK can size its
time-to-first-byte from it; the pool's own SDK widens its budget to the published figure and
never shortens it.

A buffered response is delivered as **the same frames, verbatim and in order**, in the engine's
own streaming format: an app that asked for a stream still parses a stream, and the body is
byte-identical to a direct one. Only the timing differs — **time to first byte becomes the whole
generation**, so rule 3's note on non-streaming requests applies, and `GET /pool/status`
publishes the delivery policy for the SDK to size its budget from. The "between bytes" timeout
does not run while the pool is buffering.

If the host is lost while buffering, the app has received nothing, so the pool runs the request
again itself (rule 2). Generation has no side effects — a tool call is returned to the app, never
executed by the pool. If no host can take it, the app gets a retryable `503`.

- A picture answer is held whole up to `max_picture_mb` (default 100) instead (S21), to be charged by
  its pictures and have its links fetched into it.
- A response that outgrows `max_buffer_mb` (default 16) is flushed and streamed from there on,
  marked `stream-after-overflow`, rather than failed.
- Cancel-on-disconnect is unchanged: the app's connection stays open while the pool buffers.
- A model's run limit (§5 rule 6) counts while the pool buffers: past it, a held answer is
  `504 run_limit_exceeded` and is not run again.
- An engine plug-in may declare a keep-alive frame that is harmless in its stream format, sent
  while buffering so that an intermediary's idle timeout does not cut the connection. Where an
  engine declares none, nothing is sent.

## 6. Versioning

The contract on this page has a version, reported in `GET /pool/status` and in an
`X-GPM-Contract` response header. Adding an optional dialect item is a minor change; changing
or removing one, or changing a status-code meaning, is a major change. The SDK follows semantic
versioning and states which contract versions it speaks.
