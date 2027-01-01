# gpm-client

The client SDK for a **GPM pool** — a single endpoint that serves inference from whatever
the operator has: their laptop, a fixed remote box, an instance rented on a bidding
marketplace for the next twenty minutes, or a hosted model API (Anthropic, OpenAI, Ollama's
cloud, …) paid per token. Your application never learns which.

You need three things from whoever runs the pool: **a URL, an app key, and the names of the
models it serves.** Nothing else — not host lists, not provider names, not bids.

The package is attached to each [GitHub release](https://github.com/tpinchasi/GPM/releases), not
published on PyPI. Install the wheel from the newest release (its only dependency is `httpx`):

```sh
pip install "gpm-client @ https://github.com/tpinchasi/GPM/releases/download/v0.172.0/gpm_client-0.37.0-py3-none-any.whl"
```

Each release lists its wheels with a `SHA256SUMS` file. Inside a clone of the repository,
`uv pip install ./client` does the same.

**The URL is the pool's root**, `http://127.0.0.1:8080`; the SDK adds the paths itself. From
gpm-client 0.8.1 the address a pool hands out, ending in `/v1`, works as given too: the SDK takes
the `/v1` off. With 0.8.0, drop it yourself. OpenAI's client wants the `/v1` address and
Anthropic's the root (below).

## The thing worth knowing first

A pool's capacity moves. A rented host can be outbid mid-afternoon and replaced by another;
every worker can be busy; a host can be loading models. So the pool answers "not now, try in
`n` seconds" far more often than a fixed server does, and **this SDK waits and retries by
default**. You opt *out* of waiting, not in.

That single decision is why the SDK exists. Without it every app that talks to a pool grows its
own retry loop, and they all get it subtly wrong in the same places: retrying a stream that has
already delivered half its output, retrying a bad API key forever, or ignoring the
`Retry-After` the pool actually sent.

## Two ways in

### 1. Inject the transport (the main path)

The SDK's core is an **`httpx` transport**, not a wrapper function. Give it to any library that
lets you supply an `httpx` client, and the waiting happens underneath code you do not change:

```python
import httpx
from gpm_client import pool_transport

http = httpx.Client(
    base_url="http://127.0.0.1:8090",
    headers={"Authorization": f"Bearer {APP_KEY}"},
    transport=pool_transport(),
)

# From here on this is OpenAI's chat API, passed through untouched.
reply = http.post("/v1/chat/completions", json={
    "model": "gemma4:26b",
    "messages": [{"role": "user", "content": "hello"}],
})
print(reply.json()["choices"][0]["message"]["content"])
print(reply.headers["X-GPM-Served-Model"])   # e.g. gemma4:26b-mlx
```

Use `async_pool_transport()` with `httpx.AsyncClient`. Both take an optional `RetryPolicy`.

**Two API formats, passed through untouched.** The pool serves OpenAI's paths —
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/audio/transcriptions` — and
Anthropic's — `/v1/messages` and `/v1/messages/count_tokens`. Write your app in either; every
model in the pool is reached in both. A request goes unchanged to a host that speaks its format.
It is translated only when the model is served in the other one, as with Claude asked for in
OpenAI's format or an open model asked for in Anthropic's.

What a translation cannot carry is refused by name, `400 unsupported_feature`, rather than
quietly lost. Into OpenAI's format that is thinking, PDF documents, citations and server tools;
into Anthropic's it is `logprobs`, `n` and a `response_format` of `json_object`. Send
`X-GPM-Unsupported: drop` to have them dropped instead. A `response_format` with a JSON schema
does reach Claude: it is asked as Anthropic's structured output, and the answer's `content` is the
JSON. The answer then names what was dropped in `X-GPM-Dropped`.

A pool of Ollama hosts also answers Ollama's own `/api/chat`, `/api/generate` and `/api/embed`,
for apps already written against them.

### 2. `PoolClient`, for scripts

When you just want the text and are not already inside some client library:

```python
from gpm_client import PoolClient

pool = PoolClient()                    # reads GPM_URL and GPM_API_KEY
reply = pool.chat("gemma4:26b", [{"role": "user", "content": "hello"}])

reply.content         # the text
reply.served_model    # "gemma4:26b-mlx" — the build that actually ran
reply.host            # "laptop"
reply.wait_s          # 0.042 — seconds queued, not generation time
reply.cost_usd        # what a hosted API's answer cost your budget; None from a machine
reply.raw             # the whole response body, untouched

vectors = pool.embed("nomic-embed-text:latest", ["some text"])
pool.close()          # or use it as a context manager
```

`chat()` posts to OpenAI's `/v1/chat/completions`. Any field of that API goes through as a
keyword: `max_tokens=`, `temperature=`, `tools=`, `format=` (sent as `response_format`).
`PoolClient(api="ollama")` uses Ollama's own `/api/*` paths instead.

`AsyncPoolClient` is the same with `await`, `aclose()` and `async with`.

For a batch driver that should not start until there is somewhere to run:

```python
pool.wait_until_ready(timeout=600)     # raises PoolUnavailable if nothing becomes ready
```

What the pool says of itself — the models it serves, its machines' states, the supervisor's, the
options it honours and its limits — is `pool.status()` (gpm-client 0.24.0), the JSON of
`GET /pool/status` as the pool sends it:

```python
pool.status()["model_set"]             # e.g. ["gemma4:26b", "whisper-he"]
```

### 3. A workload of your own, created from code

A **workload** is capacity reserved for one program: its own hosts, its own key, its own latency
target, and a dollar budget it cannot pass. An operator can create one for you, or, if they give
your program a **provisioning key** (`gpmp_…`), the program creates, uses and ends its own,
entirely from code.

**What you need from the operator.** A provisioning key and the limits it carries. The operator
makes it with:

```sh
gpm provisioner create my-app --models gemma4:26b,gemma4:e4b \
    --max-spend 5 --max-spend-per-day 10 --max-hours 4 --max-open 1 \
    --hosted-per-day 2 --hosted-per-month 20      # only if its workloads may use hosted APIs
```

The key can create workloads only for those models, up to those limits. It cannot request a
completion and cannot reach the control API. Put it in `GPM_PROVISIONING_KEY`, and the pool's
URL in `GPM_URL`.

**Price it first, then create it.** Pricing spends no money. Creating opens a lease and starts
renting hosts:

```python
from gpm_client import WorkloadProvisioner, WorkloadRefused

with WorkloadProvisioner() as provisioner:            # reads GPM_URL and GPM_PROVISIONING_KEY
    plan = provisioner.plan_workload("gemma4:26b", latency_s=30, parallel=30, hours=2, max_spend=5)
    if plan["refused"] or not plan["within_grant"]:
        raise SystemExit(plan["refused"] or "outside this key's grant")
    print(plan["hosts_at_start"], plan["placement"], plan["reasons"])

    with provisioner.workload("gemma4:26b", latency_s=30, parallel=30, hours=2, max_spend=5) as w:
        reply = w.client.chat("gemma4:26b", [{"role": "user", "content": "hello"}])
        print(reply.content)
    # leaving the block ends the workload, and its hosts are released
```

- `latency_s`: the 95th-percentile answer time each request should meet.
- `parallel`: how many requests you will send at once. The pool sizes hosts for it.
- `hours`: the most it runs. `max_spend`: the most it spends, in dollars. Both are hard limits.
- `machines`: `"roi"` (the default) lets the pool choose by expected cost among interruptible
  machines (a bid or a provider's spot price — cheaper, and can be taken away) and on-demand ones
  (a fixed price). `"on_demand"` and `"interruptible"` fix the choice.
- `latency_s` may be left out for a model that only makes clips; `parallel` is then how many clips are
  made at once, one on each machine.
- `idle_end_minutes`: once serving, the workload ends after this many minutes with no request.
  It defaults to the grant's (usually 15).
- `max_run_s`: the longest one run of the model may take, from when the pool sends it to an
  engine until the answer has all come back. Past it the pool stops the model and answers
  `504 run_limit_exceeded` (`PoolRequestError`, never retried); a stream already begun is cut,
  which the SDK raises as `PoolStreamInterrupted` once some of it has arrived. Seconds, or `"unlimited"`; unset, no limit.
  With `models=`, each model takes its own: `{"chat": {"latency_s": 20, "parallel": 8, "max_run_s": 120}}`.

A plan searches every provider the pool rents from, and providers limit searches by a daily
quota, so plan once rather than in a loop.

**Bursts: what happens when your hosts are all busy.** By default a request waits for one of
your workload's own workers. `bursts` lets it go further, each kind within a budget you set:

```python
w = provisioner.workload(
    "gemma4:26b", latency_s=30, parallel=30, hours=4, max_spend=10,
    bursts={
        # After waiting 5 s for a machine, go to a hosted API the pool has, paid per token.
        "hosted": {"after_s": 5, "budget": {"per_day": 2, "per_month": 20}},
        # If the load stays above your hosts for 10 minutes, rent up to 2 more, paid from max_spend.
        "rented": {"after_min": 10, "max_hosts": 2, "budget": {"per_day": 5}},
    },
)
```

- **A budget bounds time:** `per_day` and/or `per_month`, in UTC. A hosted burst may also set
  `per_request`, a limit on any one answer. Nothing is ever sent past a budget.
- **Each hosted answer says what it cost:** `reply.cost_usd`, and the `X-GPM-Cost-USD` header.
  `w.hosted_budget()` returns the budget and what is left of it today and this month.
- **Change it while it runs:** `w.set_bursts({...})`. The policy you send replaces the old one,
  so name every burst to keep; `{}` turns them all off. What was already spent today still
  counts.
- **Everything stays within the provisioning key's grant.** The grant sets how much a key's
  workloads may spend on hosted APIs per day and per month. Past that, the create or the change
  is refused with `WorkloadRefused`.
- **A budget spent** stops that kind of burst until its day or month ends. A request that then
  finds no free machine is answered `503 hosted_budget_spent`, and the SDK waits for a machine
  as for any other `503` — unless no machine of the pool could ever serve the model (a
  `parallel=0` model, or a hosted-only pool). Then the pool says the refusal is final, and the
  SDK raises `PoolUnavailable` at once instead of waiting `GPM_MAX_WAIT_S` for nothing. Its
  `.final` is `True`, and its `.retry_after` says in how many seconds the request could fit
  again, when a UTC day or month starts (30 where it never can: it is too large for a limit by
  itself).

**A model served only by hosted APIs** — a closed model such as Claude, or one you never want
on a machine — takes `parallel=0`. Nothing is rented or borrowed for it, so it needs a hosted
burst. A workload whose every model is like this rents nothing: it takes no `max_spend` and
serves from the start.

```python
with provisioner.workload("claude", parallel=0, hours=8,
                          bursts={"hosted": {"after_s": 0, "budget": {"per_day": 5}}}) as w:
    reply = w.client.chat("claude", [{"role": "user", "content": "hello"}], max_tokens=200)
    print(reply.content, reply.cost_usd)
```

**Several models in one workload.** Each model gets its own target. Send requests for any of
them through the same `w.client`:

```python
w = provisioner.workload(
    models={"gemma4:26b": {"latency_s": 30, "parallel": 30},
            "gemma4:e4b": {"latency_s": 30, "parallel": 30}},
    placement="auto",          # "together": every host holds both; "apart": hosts per model;
    hours=1.75, max_spend=5,   # "auto": whichever is expected to cost less
)
```

**A model on another engine: name its profile.** A pool may rent machines of several engines,
one per *model profile* its operator defines (a chat model on one engine, a picture model in a
container). Without a profile, a workload is given the build of the pool's default rented engine;
a model that engine has no build of is refused, and the refusal names the profile that holds it.
Name that profile, in `workload()` and in `plan_workload()`:

```python
w = provisioner.workload("flux-schnell", latency_s=60, parallel=1, hours=2, max_spend=3,
                         profile="images")
```

The profile must hold every model the workload names (a profile runs one engine). It chooses
only which build the hosts fetch: the models are still the grant's, and the budget, the grant's
limits and the pool's caps apply as without one. The operator says which profiles there are.

**Waiting for it.** `workload()` returns as soon as the workload is created. Its own hosts take
minutes to rent, download the models and start. Meanwhile your requests may be answered on the
pool's shared hosts, a small share of them, if the grant allows borrowing. The SDK waits and
retries when they are busy. To wait for hosts of its own instead:

```python
w = provisioner.workload("gemma4:26b", latency_s=30, parallel=30, hours=2, max_spend=5,
                         wait_until="serving", timeout_s=1800)   # ends it again if it never serves
```

`w.state()` returns its state at any time: `preparing`, `serving`, `ending` or `ended`, whether
it is borrowing, its hosts and their busy workers.

**Without a `with` block**, for a service that keeps a workload across many calls:

```python
w = provisioner.workload("gemma4:26b", latency_s=30, parallel=30, hours=4, max_spend=10)
...                         # w.client, w.state(), w.name, w.models
w.end()                     # always end it when done; ending twice is harmless
```

**Using your own HTTP client.** `w.key` is the workload's key and `w.base_url` the pool's URL.
Use them as in section 1, with `pool_transport()`. The key is made in your program and only its
hash is sent, so the pool never holds it. **Keep it in memory only:** if the process loses it,
nothing can recover it.

**When creating is refused.** `workload()` and `plan_workload()` raise `WorkloadRefused`, with
the pool's reason in `detail`, for example:
- "this key has 1 workload(s), at its limit of 1";
- "at most $5.00 per workload";
- "'flux-schnell' has no build rented hosts can serve (…); name a profile that holds it: images";
- "programs committed $8.00 in the last 24 hours; $5.00 more would pass the pool's $10.00 a day".

For the daily limit, a workload that has ended counts what it actually spent; one still open
counts its whole budget.

**If your program dies without ending it**, the pool ends it on its own:
- once serving, after its idle cutoff with no requests;
- whatever its state, when its hours or its budget run out.

It never spends more than `max_spend`. A program that is restarted cannot take back a workload
it made, because the key existed only in the old process. Create a new one; the old one ends at
its idle cutoff.

**Client certificates.** `workload(..., certs=True)` also has the pool sign a client
certificate, and the SDK uses it for every request (`pip install 'gpm-client[certs]'`). The
private key never leaves your machine. Some grants require it.

## Beyond chat: pictures, speech to text, ranking, trained models

Ask the operator which models the pool has for each of these. A model name is the same kind of
logical name as for chat: the pool picks the build that suits the host that gets the request.

### Pictures in a chat message

`chat()` takes any message parts. `image_part()` turns a file into a part that carries the
picture inside the request, which is the only way the pool accepts one:

```python
from gpm_client import PoolClient, image_part

with PoolClient() as pool:
    reply = pool.chat("gemma4:26b", [{"role": "user", "content": [
        {"type": "text", "text": "What is the total on this receipt?"},
        image_part("receipt.jpg"),            # a path, bytes, or an open binary file
    ]}])
    print(reply.content)
```

- **Pictures go to builds that can see them.** If the model has a build that cannot, the pool
  sends your picture to one that can, or waits for one. If none of its builds can, the answer is
  `400 input_not_accepted`. A picture is never silently dropped.
- **Inline only.** A picture given as a link (`https://…`) is refused `400 media_not_inline`:
  the pool will not make a GPU host fetch addresses from its own network. `image_part()` reads
  the file and inlines it.
- With `PoolClient(api="ollama")`, the engine's own shape applies instead: base64 strings in the
  message's `images` list.

### Questions about a video (from 0.18.0)

No chat request carries video in a standard way, so the SDK asks about a clip as its **frames**,
taken on your machine, and **what is said in it**, transcribed by the pool with its times — one
question, one answer about both. It needs the decoder: `pip install "gpm-client[video]"`.

```python
from gpm_client import PoolClient

with PoolClient() as pool:
    answer = pool.ask_about_video("my-vision-model", "clip.mp4", "What happens, and what is said?",
                                  transcribe_model="my-whisper", session_id="talk-1")
    print(answer.text)            # one answer, from what is seen and what is said
    print(answer.frames_at)       # when each frame sent was taken: [0.5, 1.5, …]
    print(answer.transcript.text) # what was heard, None where the clip has no sound
```

- **Frames:** about one a second (`every_s=`), or `most=` (16) spread across a longer clip, each
  no larger than `side=` (448) pixels. A picture model's reader takes up to 16 in one question.
- **Sound:** only where `transcribe_model=` is named and the clip has sound; `language=` is passed on.
  At most its first 12 minutes are sent (`answer.sound_cut` says where it went on).
- **Kept for the session:** with a `session_id`, the question is sent with `X-GPM-Cache: use`, so
  asking it again about the same clip is answered without asking a host. `cache=None` leaves it to
  the pool; `cache="off"` keeps nothing, the transcription included.
- **As it is shown:** a phone's portrait clip is turned upright, and times run from the clip's own
  start.
- **Only MP4/MOV and MKV/WebM** are read, from their bytes, at most 4096x4096: a playlist or any
  other file is refused (`VideoUnreadable`), never followed.
- **As video:** `as_video=True` sends the clip itself (at most what the build's task allows: 16 MB
  and a minute by default) to a model whose build reads a clip as video, which takes its frames at
  the model's own rate and writes their times its own way. Its sound is still transcribed here
  where `transcribe_model=` is named — such a build reads no sound, and the pool says so with
  `X-GPM-Dropped: audio`. Where no build of the model reads a clip (`400 input_not_accepted`), the
  clip is asked about as its frames instead; `answer.as_video` says which it was.
- To build the request yourself: `video_frames(clip)`, `video_sound(clip)` (a WAV) and
  `video_question(frames, question, transcript=...)` give the parts; `clip_question(clip_bytes,
  question, transcript=...)` the message that sends the clip whole.
- The extra installs PyAV, whose wheels carry FFmpeg built with GPL parts.

### Making a video

A clip takes minutes on a rented card and can take hours on a Mac, so it is a **job**: started,
followed, then fetched — on OpenAI's video paths. Nothing extra to install.

```python
from gpm_client import PoolClient, VideoFailed

with PoolClient() as pool:
    job = pool.create_video("my-video-model", "a red kite over the sea at dusk",
                            seconds=4, size="832x480", steps=20)          # returns at once, queued
    try:
        job = pool.wait_for_video(job, on_progress=lambda j: print(j.status, j.progress))
    except VideoFailed as failed:
        print("no clip:", failed.code, failed.message)
    else:
        clip = pool.video_content(job)
        clip.save("kite.mp4")       # or clip.content, the bytes; clip.host, clip.served_model
        pool.delete_video(job)      # or leave it: the pool keeps it 24 hours from when it finished
```

- **What you can send:** `seconds` and `size` (left out: the pool's defaults), `steps`,
  `guidance`, `negative_prompt` and `seed` (left out: the model's own), `input_reference=` — one
  picture to bring to life — and `reference_images=` — up to three pictures of the people, objects or
  places to draw into the scene (up to six for a model whose clips a hosted API makes, where it takes
  six; more than a model takes is `400 invalid_field`, naming its limit). A picture is a path, bytes, an open binary file or a `data:`
  address, PNG, JPEG or WebP, and goes inside the request; a model none of whose builds takes it
  is refused `400 input_not_accepted`.
- **A clip without sound:** some models make a clip's sound with its frames (Kandinsky 6's, for
  one). `sound=False` asks for a clip with no sound track; left out, a clip has whatever sound its
  model makes (`sound=True` asks the same, and never adds sound to a model that makes none). Asking
  in the prompt for silence is not reliable; this is. It needs a machine of the pool's that is up
  and whose agent leaves the sound out: otherwise — no such machine ready (none is rented for it), or
  an agent too old — it is refused `400 input_not_accepted`; a hosted model's clip is refused `400
  unsupported_feature`.
- **A start is never sent twice:** a pool that cannot be reached, or answers `503`, is waited for as
  on every call, but a connection that fails after the request may have reached the pool is
  `PoolRequestError` 502 `connection_lost`, not sent again — `list_videos()` shows whether the job
  started.
- **Your own reference for a job:** `create_video(..., client_ref="order-7")` (1 to 64 characters
  of letters, digits and `. _ : = @ -`) is kept on the job (`job.client_ref`) and is this key's
  alone among the jobs the pool keeps. Sending the start again with it never starts a second job:
  it raises `ClientRefInUse`, whose `.video_id` is the job already started.
  `list_videos(client_ref="order-7")` finds it too. A job removed, or past its time, frees its
  reference. It needs gpm-server 0.163.0 or later: an older pool refuses the field, or, where
  unsupported fields are dropped, starts the job without it (`job.client_ref` is `None`).
- **Waiting politely:** `wait_for_video()` looks again 2 s after the job changed, half as long again
  each time it has not, up to 30 s (`poll_s=`, `max_poll_s=`), and never sooner than the pool asks
  with `Retry-After`. `on_progress(job)` is called whenever its state or progress changes.
  `timeout_s=` stops waiting with `VideoWaitTimedOut` — the job goes on; wait again, or remove it.
  It bounds each look too: a pool that cannot be reached is not waited for past it.
- **What it costs:** `job.cost_max_usd` is the most the job can be charged while it waits or runs;
  `job.cost_usd`, once it has ended, what it was charged — `0` on the pool's own machines, a clip a
  hosted API makes its dollars. `None` where the pool cannot say.
- **The clip opens only with the key that started the job**: the pool keeps it sealed to that key,
  and nobody else — its operator included — can open it. `video_content()` before the job is
  completed is `PoolRequestError` 409 `video_not_ready`.
- **Your own jobs only:** `list_videos()` lists this key's; another key's job is `404`, as one that
  never was. `delete_video()` removes one whatever its state: a running one is stopped.
- **Limits:** a key has at most a few jobs queued or running and a few clips kept (`429
  video_limit`; which one in the error's `.body["limit"]`), and the pool's store may be full
  (`507 store_full`).
- **`keep_on` does not apply to jobs:** the pool's job runner reads no request option, so a client
  made with `keep_on=` refuses `create_video()` with `PoolOptionNotHonoured` rather than start a job
  that might run where you said not to.
- **In a workload of your own**, `w.client` has the same calls. The jobs run on that workload's
  machines alone, up to 50 at once in the queue, and wait there while a machine is found and starts:
  `job.waiting_code` is `machine_starting`, `no_machine_available`, `renting_stopped` or
  `waiting_turn`, and `job.waiting["since"]` since when; `w.state()["machines"]` says the same. A job
  the workload ended before is `VideoFailed` with `.code` `workload_ended`, `workload_time_up` or
  `workload_cap_reached`. To fetch clips after ending it: `w.end(keep_client=True)`, then
  `w.client.video_content(job)` until `job.expires_at`, then `w.close()`.
- `AsyncPoolClient` has the same calls; its `on_progress` may be a coroutine function.

### Speech to text

A recording is not a chat message. It is uploaded to OpenAI's transcription path, and
`transcribe()` does that for you:

```python
with PoolClient() as pool:
    t = pool.transcribe("whisper-large-v3-turbo", "voice-note.m4a", language="he")
    print(t.text)
    print(t.served_model, t.host, t.wait_s)
```

- **`language`** — name it when you know it. Whisper detects a language on its own, but naming
  it is more accurate, and for a language-specific fine-tune it is what the model was trained on.
- **`response_format="verbose_json"`** returns `t.segments`, each with its start and end, where
  the build provides them. `"text"` returns plain text in `t.text` either way.
- **`prompt`** — words the recording is likely to contain (names, jargon), to help spelling.
- **One upload is at most 24 MB** unless the operator set otherwise — about 12 minutes of 16 kHz
  WAV, or 20 or more of MP3 or M4A. Split longer recordings and send the parts. Over the limit
  is `413 request_too_large`, refused before the file is read.
- **A very long recording can run past the pool's wait for it** — per model and host, set by
  the operator or learned from the model's recent runs (see [Timeouts](#timeouts)). That is
  `504 generation_timeout`, and it is not retried: re-sending it would take as long again.
- **`transcribe()` waits at least 900 s for the text** once the recording is sent, or the
  client's own read timeout where that is longer, or what the pool says it waits for the model
  plus its queue limit and 30 s, where it says (gpm-client 0.21.0 against a pool that publishes
  it). Its clock also runs while the request queues in the pool, so a recording too long for the
  pool gets the pool's `504`, rather than the SDK giving up first. `read_timeout_s=` per call
  sets it outright: `transcribe(..., read_timeout_s=1800)`. If it does run out, that is
  `PoolRequestError` with reason `read_timeout`, and the recording is not sent again — the pool
  may still be working on it.

### Ranking documents against a query

For retrieval: put the documents that best answer a query first.

```python
with PoolClient() as pool:
    ranked = pool.rerank("bge-reranker-v2-m3", "How do I reset my password?", documents, top_n=3)
    for r in ranked:
        print(f"{r.score:.3f}", documents[r.index][:80])
    print(ranked.served_model, ranked.host, ranked.wait_s)
```

`rerank()` returns a `Ranking`: a list of `Ranked`, best first, that also carries the facts of
the call as a `Reply` does.

### A sound from words (from 0.25.0)

An effect, an ambience, a short cue — sound that is not speech — made by a model on the pool's
own machines (S29), answered whole:

```python
with PoolClient() as pool:
    rain = pool.sound("my-sound-model", "rain on a tin roof, distant thunder", seconds=8)
    open("rain.wav", "wb").write(rain.audio)
    print(rain.seconds, rain.sample_rate, rain.channels, rain.seed)
    again = pool.sound("my-sound-model", "rain on a tin roof, distant thunder", seconds=8, seed=rain.seed)
```

`sound()` returns a `Sound`: the bytes (`wav` unless `format=` says `flac`, `mp3` or `opus`), and
what the pool said of it — its length, rate and channels, and the seed it was drawn from, so a
sound you liked can be asked for again. `seconds` left out is the pool's default (10 unless its
operator changed it); the longest is the pool's (30 unless changed) and the model's own.
`negative_prompt`, `steps` and `guidance` are passed where given. A field outside its bounds is
`PoolRequestError` with reason `invalid_field`, naming it.

### A recording made better (from 0.26.0)

Noise, echo and a narrow band taken out of a speech recording by a model on the pool's own
machines (S29), where the pool's operator has turned it on for your key:

```python
with PoolClient() as pool:
    cleaned = pool.enhance("my-cleaner", "voice-note.wav", format="flac")
    open("voice-note.flac", "wb").write(cleaned.audio)
    print(cleaned.seconds, cleaned.sample_rate, cleaned.channels)   # channels is always 1
    said = pool.transcribe_cleaned("whisper-large-v3-turbo", "voice-note.wav", enhance_model="my-cleaner",
                                   language="he")
```

`enhance()` takes a WAV, FLAC or MP3 file — a path, bytes or a binary file object — of 8 to 48 kHz,
one or two channels, half a second up to the pool's `enhancements.max_seconds` (120 s unless its
operator changed it), and returns an `Enhanced`: the cleaned recording's bytes (`wav` unless
`format=` says `flac`, `mp3` or `opus`) in one channel, at the recording's own rate and length, and
what the pool said of it. Nothing is kept, by the pool or by this client's cache. A pool that has not
turned it on for your key answers `PoolRequestError` with reason `enhancements_off`.
`transcribe_cleaned()` is the two requests an app would make: the recording cleaned, then the
cleaned WAV transcribed, with the transcription's own options.

### A model you trained (from 0.9.0)

A classifier, a detector, a forecaster — a model the pool's operator added as an ONNX file or a
container image ([docs/trained-models.md](../docs/trained-models.md)). Its inputs and outputs
are named as the operator declared them:

```python
with PoolClient() as pool:
    prediction = pool.predict("pets", {"image": open("cat.jpg", "rb").read()})
    best = prediction["label"][0]          # {"label": "cat", "score": 0.93}
```

Bytes — a picture — are sent as base64; a picture is never a link. `predict()` returns a
`Prediction`: its `outputs`, and the facts of the call as a `Reply` carries them. It posts to
`/v1/predict` with `{"model": ..., "inputs": {...}}`, so any HTTP client can do the same.

### With the OpenAI client instead

The pool speaks OpenAI's `/v1` paths, so the official client works against it. Give it the
pool's transport and it waits for capacity like `PoolClient` does, and turn the OpenAI client's
own retries off, since the transport already waits and retries where that is safe:

```python
import httpx
from openai import OpenAI
from gpm_client import pool_transport

client = OpenAI(base_url=f"{POOL_URL}/v1", api_key=APP_KEY, max_retries=0,
                http_client=httpx.Client(transport=pool_transport(),
                                         timeout=httpx.Timeout(900, connect=5)))

with open("voice-note.m4a", "rb") as audio:
    print(client.audio.transcriptions.create(model="whisper-large-v3-turbo", file=audio, language="he").text)
```

Left on, the 1.x and 2.x releases of the OpenAI client send a refused request twice more. With
those releases a refusal reaches you as the client's `APIConnectionError`, whose `__cause__` is
the `PoolRequestError` with the pool's reason; later releases raise the `PoolRequestError`
itself. The 900 s read timeout is there for transcriptions, as `transcribe()` uses (above).

### With Anthropic's client

Apps written with Anthropic's SDK point it at the pool the same way. The pool reads the app key
from `x-api-key`, as that client sends it, and never passes it on to a host:

```python
import httpx
from anthropic import Anthropic
from gpm_client import pool_transport

client = Anthropic(base_url=POOL_URL, api_key=APP_KEY, max_retries=0,
                   http_client=httpx.Client(transport=pool_transport()))

message = client.messages.create(model="gemma4:26b", max_tokens=300,
                                 messages=[{"role": "user", "content": "hello"}])
print(message.content[0].text)
```

Anthropic's client adds `/v1/messages` itself, so `base_url` is the pool's root. Any model works
here, open models included: where the model is served in OpenAI's format, the pool translates
the request, the answer and the stream. The answer's `X-GPM-Translated` header says so. The
pool's own refusals on these paths come in Anthropic's error shape,
`{"type": "error", "error": {...}}`, with `reason` and `detail` beside it.

## Hosted model APIs: answers paid per token

An operator can add hosted model APIs to the pool: Anthropic, OpenAI, Groq, Together, Ollama's
cloud and others. Your app asks for a model by name as always. Two things change when a hosted
API answers:

- **The pool's own machines come first.** A request goes to a hosted API only after it has
  waited the operator's set time for a machine, or at once for a model no machine runs, such as
  Claude. It goes only if its worst-case cost fits the budget it is paid from: the pool's
  shared budget for requests made with an app key, or your workload's own (section 3).
- **Every hosted answer carries its cost.** A whole answer carries `X-GPM-Cost-USD`, which is
  `reply.cost_usd` in the SDK. A streamed answer carries `X-GPM-Cost-Max-USD`, the most it can
  cost, since the headers go out before the usage that prices it. The exact figure is charged
  when the stream ends, and a chat stream says it in its last chunk (`stream_cost()`, below).

What you send reaches that provider, so ask the operator which models are served by a hosted
API if that matters to your data. When a provider refuses a request, as when it is too long
for the model, the refusal comes back as the provider said it and costs nothing.

**A picture refused for what it shows** (from 0.33.0, with gpm-server 0.161.0): when a provider's
safety system will not draw what you asked — OpenAI's `moderation_blocked`, a Gemini answer blocked
for safety or prohibited content — the pool answers `422 content_refused` and the SDK raises
`ContentRefused`, a `PoolRequestError`, from `images()` and `edit_image()`, sync and async:

```python
from gpm_client import ContentRefused, PoolClient

with PoolClient() as pool:
    try:
        drawn = pool.images("my-picture-model", "a lighthouse at dusk")
    except ContentRefused as refused:
        print(refused.stage, refused.categories)          # "input" or "output", the provider's names; None if unsaid
        print(refused.provider_code, refused.provider_message)   # its own words, e.g. "moderation_blocked"
```

It is final: the pool did not try another model, and the same request is refused again — change
the prompt or the pictures. `.cost_usd` is what it was charged where the provider bills a refusal
(Gemini bills the prompt's tokens), else None. A picture a provider drew comes back exactly as it made
it, with any provenance mark it puts in (C2PA, SynthID): the pool neither adds nor removes one. A
video job refused so fails with `VideoFailed.code == "content_refused"` (`failed.content_refused`).

### When the pool cannot do what you asked

| Answer | Meaning |
|---|---|
| `400 kind_not_served` | No build of that model does this — a transcription asked of a chat model, say, or ranking on a pool that has no engine for it. Ask the operator for a model that does |
| `400 input_not_accepted` | None of the model's builds accepts what you sent (a picture, sound) |
| `400 media_not_inline` | A picture or sound was given as a link, or as a part type the pool does not accept |
| `400 bad_upload` | The upload could not be read as one clean form, or named the model twice |
| `400 content_encoding` | The body was sent compressed (a `Content-Encoding` other than identity). Send it uncompressed |
| `400 unsupported_feature` | The request had to be translated to the other API format, and carries something that format cannot (named in `detail`). Send `X-GPM-Unsupported: drop` to have it dropped instead |
| `404 unknown_path` | The path is not one any engine this pool runs answers — a typing error, or an engine's own path the pool does not forward |
| `413 request_too_large` | Over the pool's size limit |
| `504 generation_timeout` | The work outlasted the pool's wait for it — for a whole answer, its model's on that host; for a stream, the longest an engine may stay silent. `detail` says the wait and where it came from; not retried |
| `504 read_timeout` | The SDK's own: no answer within its read timeout after the request was sent. Not sent again — the pool may still be working on it |

Each is a `PoolRequestError` with `.reason` and `.detail`, raised at once. A `503` that only
means "busy" — including `uploads_full`, when the pool is holding as many uploads as it allows,
and `hosted_budget_spent`, when only a hosted API could answer and its budget has no room left —
is waited out as usual. A `503` whose body says `"final": true` is not: the pool says no wait
can change it, so the SDK raises `PoolUnavailable` at once, with the pool's `.reason` and
`.detail`, and `.final` set, whatever the reason; `.retry_after` is what the pool last asked to
wait. Older pools never say it, and are waited out as before.

## Configuration

| Variable | Default | What it sets |
|---|---|---|
| `GPM_URL` | `http://127.0.0.1:8080` | The pool's app-facing endpoint: its root, or its `/v1` address (from 0.8.1) |
| `GPM_API_KEY` | — | Your app key. **Required**, loopback included |
| `GPM_MAX_WAIT_S` | `1800` | Total seconds the SDK will spend waiting for capacity |
| `GPM_PROVISIONING_KEY` | — | A provisioning key, for `WorkloadProvisioner` only (section 3) |

`PoolClient(base_url=..., api_key=...)` overrides the first two per client.

The app key is **not** the admin key, and the pool will refuse it if you try: an application
that can ask for a completion must not thereby be able to open a lease or release a host. If
you are handed a key starting `gpmx_`, that is the wrong one — ask for a `gpma_` key.

## What the SDK does when the pool says "not now"

| What happened | What the SDK does |
|---|---|
| `503` with a `Retry-After` | Waits exactly that long, then retries |
| `503` without one | Exponential back-off, 2 s → 60 s, with jitter |
| Transport error **before** any byte arrived — a refused or dropped connection | Retries on the same back-off |
| **Read timeout**: the request was sent and no answer came within the read timeout | **Stops.** Raises `PoolRequestError` (504, `read_timeout`); never sent again |
| Failure **mid-stream**, after output was delivered | **Stops.** Raises `PoolStreamInterrupted` |
| `503 no_lease` | **Stops.** Raises `PoolUnavailable` |
| `401` | Raises `PoolAuthError` |
| `422 content_refused` — a provider would not draw it, for what it shows | Raises `ContentRefused` (a `PoolRequestError`); never retried |
| Any other `4xx` — e.g. `404 model_not_in_pool`, `413 request_too_large` | Raises `PoolRequestError` |
| `504 generation_timeout`, `deadline_exceeded` or `run_limit_exceeded` | Raises `PoolRequestError`; never retried |
| Total wait exceeds `max_wait_s` | Raises `PoolUnavailable` |

Four of those deserve their reasoning:

**Mid-stream failure is never retried.** Your code has already consumed half an answer. Only
you know whether re-running the call is correct, so the SDK refuses to guess.

**A read timeout is never retried.** The request reached the pool, which may still be running
it: sending it again would run it twice, and work that took too long once takes as long again.
Allow longer, or send shorter work.

**`no_lease` fails immediately**, unlike every other `503`. The pool sends it when nothing
will come to serve the model until an operator acts: no host it may use holds it, and only a
machine the pool would rent could — with no lease open that permits renting — or the pool rents
none that would. A lease is the operator's spending authority; without one, the pool is not
permitted to rent capacity, so waiting cannot possibly help. Waiting anyway would burn your
`max_wait_s` for nothing. Anything that may still come is a `503` you wait out as usual: a host
of the operator's that is unreachable, or a lease that is open but whose machine is still being
rented. A workload's key is never told `no_lease`. If you genuinely want to sit there until an
operator opens one, pass `RetryPolicy(wait_without_lease=True)`: the SDK then waits the
`Retry-After` the pool sends (60 s), within `max_wait_s`.

**Retrying is safe here** because a chat or generate call has no server-side effect to
duplicate — the whole conversation travels with each request, and your tools run in your
process, not the engine's. The same holds for a transcription or a ranking; an upload is kept in
memory so a retry can send it again.

### Tuning it

```python
from gpm_client import PoolClient, RetryPolicy, pool_transport

policy = RetryPolicy(
    max_wait_s=None,                 # None = wait indefinitely; what batch drivers usually want
    backoff_initial_s=2.0,
    backoff_max_s=60.0,
    wait_without_lease=False,
    on_wait=lambda reason, waited_s, next_try_s: print(
        f"pool says {reason}; waited {waited_s:.0f}s, retrying in {next_try_s:.0f}s"
    ),
)

pool = PoolClient(retry_policy=policy)
transport = pool_transport(policy)   # or the same policy on the transport path
```

There is no logging while it waits — if you want to see that, pass `on_wait`. Without it a long
wait is silent, which is the wrong default for anything running unattended.

## Errors

```python
from gpm_client import (
    PoolError,               # base class: catch this to catch everything
    PoolAuthError,           # 401 — wrong or missing app key
    PoolRequestError,        # other 4xx, a 504, or a read timeout; carries .status_code, .reason, .detail, .body
    ContentRefused,          # a PoolRequestError: 422, a provider refused it for its content; .stage, .categories
    PoolUnavailable,         # no capacity within the time you allowed; carries .reason
    PoolStreamInterrupted,   # died after partial output
    VideoFailed,             # a video job ended without its clip; carries .job, .code, .message, .content_refused
    VideoWaitTimedOut,       # wait_for_video() ran out of time; the job goes on; carries .video_id, .job
)
```

`PoolUnavailable.reason` is the pool's machine-readable cause — `queue_timeout`, `preparing`,
`recovering`, `hosts_unreachable`, `no_offer`, `no_lease`, `no_eligible_host` — which is what
you want in a log line, rather than a stack trace.

## Streaming

Stream through the transport path with `httpx` directly, or through OpenAI's or Anthropic's
client with the pool's transport; `PoolClient.chat` is non-streaming.

```python
with http.stream("POST", "/v1/chat/completions", json={
    "model": "gemma4:26b",
    "messages": [{"role": "user", "content": "count to five"}],
    "stream": True,
}) as response:
    for line in response.iter_lines():      # server-sent events: "data: {...}"
        ...
```

Everything above about mid-stream failure applies: once bytes have arrived, an interruption
raises `PoolStreamInterrupted` rather than silently starting over.

**What a streamed answer cost.** A chat stream from a hosted API ends with its cost in its last
chunk, `"gpm": {"cost_usd": …}` — the usage chunk if you asked for one, else the chunk that ends the
answer. Once the stream has been read to its end, `stream_cost()` reads it for you, from the response
or from OpenAI's stream object:

```python
from gpm_client import stream_cost

stream = openai_client.chat.completions.create(model="claude", messages=..., stream=True)
for chunk in stream:
    ...
print(stream_cost(stream))   # dollars; None for the pool's own machines, or a stream cut short
```

`stream_cost()` is `None` for a stream from the pool's own machines, one cut short, and any answer
given from a cache — the pool's answer cache or this SDK's own files (`cache_dir`) — which costs
nothing and keeps no stream anyway.

**If you stop reading, the pool stops working.** Closing the response cancels the upstream
request and frees the worker immediately — which on a rented host means it stops costing the
operator money. This is worth knowing if you are tempted to leave streams open.

## The same answer again: sessions, the answer cache, repeatable pictures

*From 0.16.0, with a pool of gpm-server 0.83.0 or later. An older pool answers as before: it keeps nothing, says neither `cached` nor `affinity`, and still draws a repeatable picture from its seed.*

Name a session on your calls — one name per conversation or job — and the pool does three things
for it. None of them changes what an answer is; they change what it costs to get it again.

```python
import uuid
from gpm_client import PoolClient

pool = PoolClient()
session = uuid.uuid4().hex   # one per conversation; hard to guess where your app serves several people
```

### 1. A conversation stays on the machine that has read it

An engine keeps what it has read of a conversation in the memory of the one machine that read it.
The next turn is answered there in a fraction of the time, so the pool offers a session the machine
that answered it last — among the machines it would be given anyway, and never by making it wait.

```python
history = [{"role": "system", "content": long_instructions}, {"role": "user", "content": "Hello"}]
first = pool.chat("my-model", history, session_id=session)
history += [{"role": "assistant", "content": first.content}, {"role": "user", "content": "And then?"}]
second = pool.chat("my-model", history, session_id=session)

print(first.affinity, second.affinity)   # new kept
```

`reply.affinity` is `"new"` (the session had no machine yet), `"kept"` (its machine answered),
`"moved"` (another did: its own was busy or gone), or `None` — no session named, a name longer
than 200 characters, a hosted API answered, the operator turned it off, or the answer was one the
pool had kept (`reply.cached`), which no machine gave. Keep what does not change — instructions, tools — at the
start of your messages and what changes at the end: an engine re-reads everything after the first
difference.

### 2. The same request is answered once

Where the pool's operator keeps answers (`pool.answer_cache.enabled`), a request the session has
already made is given its answer again — by no machine, at no cost, in milliseconds.

```python
first = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3", session_id=session)
again = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3", session_id=session)

print(first.cached, again.cached)        # False True
assert again.text == first.text
```

The pool keeps an answer before it has finished giving it, so a call made the moment the first
returns is already given the kept one.

| The call | Kept by itself? |
|---|---|
| `transcribe()`, `embed()`, `rerank()`, `speech()` | Yes: the same request has the same answer. (`embed()` returns the vectors alone, so it has no `cached` to read; the saving is there all the same) |
| `images()`, `edit_image()` | Only with `repeatable=True` (below), or a `seed` of your own |
| `chat()`, `predict()`, `sound()` | No — say `cache="use"` where you know the answer is the same each time |
| `enhance()` | Never: a recording is someone's voice |
| Anything streamed | Never |

```python
# A chat answer you know to be the same each time (no sampling, a fixed question about a fixed picture):
described = pool.chat("my-vision-model", messages, session_id=session, cache="use")

# This call only: do not give me what was kept, and keep nothing of it.
fresh = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3", session_id=session, cache="off")
```

What is kept is yours alone. The pool names and seals each kept answer with keys worked out from
**your app key and the session's name**: another key, or another session of yours, is never given
it, and the pool's own operator cannot read it from the disk. It is kept a few hours from when it
was first given. Two things follow:

- **A session's name is part of the lock.** Whoever sends your key and a session's name is given
  that session's answers — so where your app serves several people, give each conversation a name
  nobody else can guess (`uuid.uuid4().hex`), and never one made from a user's name or a counter.
- **A rotated key starts afresh.** Calls made with the new key find nothing the old key kept; they
  are answered by a machine once and kept anew.

"The same request" is the same model, the same body (a JSON body by its meaning, whatever its key
order; an upload by its bytes) and the same options (`priority`, `keep_on`). A request with no
`session_id` — or one whose session's name is longer than 200 characters — is never kept and never
given a kept answer.

### 3. A picture that is the same each time — or different, when you say so

A picture model starts from random noise, so the same words give a different picture each time.
The number that fixes the noise is the *seed*. `repeatable=True` works the seed out **from your
request** — the words and the pictures it is drawn from — so there is nothing for you to store:

```python
same = dict(size="1024x1024", session_id=session, repeatable=True)

first = pool.images("my-picture-model", "a lighthouse on a cliff at dusk", **same)
again = pool.images("my-picture-model", "a lighthouse on a cliff at dusk", **same)
assert again.pictures == first.pictures   # the same picture; `again.cached` is True where answers are kept

# Another picture of the same request — and it, too, is the same every time it is asked for:
other = pool.images("my-picture-model", "a lighthouse on a cliff at dusk", variation=1, **same)

# Not repeatable (the default): a new picture each call, never kept.
new = pool.images("my-picture-model", "a lighthouse on a cliff at dusk", size="1024x1024")
```

The same for a picture drawn from pictures you send:

```python
photo = open("children.jpg", "rb").read()
drawn = pool.edit_image("my-picture-model", "the same two children, on a horse", [photo],
                        session_id=session, repeatable=True)
redo = pool.edit_image("my-picture-model", "the same two children, on a horse", [photo],
                       session_id=session, repeatable=True, variation=1)      # "draw it again, differently"
```

| What you want | What you write |
|---|---|
| A new picture every time | nothing (the default) |
| This exact picture again, later or after your app restarts | `repeatable=True` |
| A different picture of the same request, itself repeatable | `repeatable=True, variation=1` (then `2`, `3`, ...) |
| The picture drawn again rather than given from what was kept | `repeatable=True, cache="off"` |
| A seed of your own | `seed=1234` (not together with `repeatable`) |

So an app need not keep a picture to show it again: it keeps the *request* — the words, which
pictures, which variation — and asks again. Within the hours an answer is kept the pool gives it
back at once; after that the same seed draws it again. `picture_seed(prompt, images, variation)`
gives the number itself, should you want to log it.

Two limits. "The same picture" holds for the same build of the same model: a model the operator
changes, or a different machine's build of it, may draw the request differently. And `repeatable`
is for **the pool's own picture builds**, which draw from a `seed`: a hosted picture API may refuse
a seed (the call is then refused, by name) or pass it over, and a picture it makes is kept only if
it takes one.

A picture given as a path is sent under the type its name says; given as bytes or an open file,
under what its first bytes say (PNG, JPEG or WebP).

### 4. Answers kept on your own machine

*From 0.17.0. Needs nothing of the pool: it works against any pool, and with the pool's own
answer cache on or off.*

Name a directory and the SDK keeps the same kinds of answer **in that directory, on the machine
your app runs on**, and gives them again without asking the pool at all:

```python
from gpm_client import PoolClient

pool = PoolClient(cache_dir="~/.cache/my-app/gpm")       # off unless a directory is named

first = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3")
again = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3")
print(first.cached, again.cached, again.cached_locally)   # False True True — the pool was asked once

drawn = pool.images("my-picture-model", "a lighthouse at dusk", repeatable=True)
later = pool.images("my-picture-model", "a lighthouse at dusk", repeatable=True)   # from the directory
described = pool.chat("my-vision-model", messages, cache="use")                     # kept: you said so
fresh = pool.transcribe("whisper-large-v3-turbo", "meeting.mp3", cache="off")       # asked of the pool, not kept
```

It lives in the SDK's **transport**, so it serves whichever client library you speak through. With
the OpenAI client, the per-call controls are headers, and a repeatable picture's seed is a field:

```python
import httpx
from openai import OpenAI
from gpm_client import picture_seed, pool_transport

client = OpenAI(base_url=f"{POOL_URL}/v1", api_key=APP_KEY, max_retries=0,
                http_client=httpx.Client(transport=pool_transport(cache_dir="~/.cache/my-app/gpm"),
                                         timeout=httpx.Timeout(900, connect=5)))

with open("meeting.mp3", "rb") as audio:                  # kept by itself: a transcription is the same each time
    text = client.audio.transcriptions.create(model="whisper-large-v3-turbo", file=audio).text

words = "a lighthouse on a cliff at dusk"                 # a picture: kept where it names a seed
picture = client.images.generate(model="my-picture-model", prompt=words,
                                 extra_body={"seed": picture_seed(words)})
another = client.images.generate(model="my-picture-model", prompt=words,
                                 extra_body={"seed": picture_seed(words, variation=1)})

answer = client.chat.completions.create(model="my-vision-model", messages=messages,
                                        extra_headers={"X-GPM-Cache": "use"})        # kept: you said so
fresh = client.embeddings.create(model="my-embedder", input="hello",
                                 extra_headers={"X-GPM-Cache": "off"})               # not kept, not given
```

An answer given from the directory carries `X-GPM-Cache: local` in place of the pool's word; the
headers that said which build and host first gave it are given again with it. An answer is kept
as it passes: a call that reads its answer as a stream still gets it piece by piece, and one you
stop reading half-way is not kept. A stream of events (`"stream": true`, or an answer that says it
is one) is never kept. Use
`async_pool_transport(cache_dir=...)` or `AsyncPoolClient(cache_dir=...)` for async code.
`cache_ttl_s` (four hours) is how long an answer is kept; `cache_max_mb` (512) is the most the
directory holds, the oldest going first.

**The pool's cache, or your own?** They keep the same kinds of answer and can both be on: yours is
looked in first.

| | The pool's (section 2) | Your machine's (this section) |
|---|---|---|
| Turned on by | The pool's operator | You: `cache_dir=` |
| Where the answers are | On the pool's machine, sealed under your key and the session's name | In your directory, as plain files |
| Needs a `session_id` | Yes: an answer belongs to one session | No: it belongs to your key on this machine |
| Shared between copies of your app | Yes, every copy that sends the same key and session | No: each machine has its own |
| A hit uses the network | One short request | None; it works with the pool unreachable |
| Works through the OpenAI client | Yes | Yes, with the SDK's transport |
| Knows the operator changed a model's build | Yes: the old answers are no longer given | **No**: an answer is given for its whole time |
| Kept for | A few hours, the operator's setting | As long as you say (`cache_ttl_s`) |

Two things to know before turning it on. The files are **not encrypted**: they hold what your app
got, on your own machine. The SDK keeps them in a folder of its own inside the directory you name
(`v1`), which on macOS and Linux it makes readable by your user alone; the directory itself it
leaves as it finds it, and on Windows the folder has whatever permissions the place you chose
gives — so put it where you would put the app's other private data. And because the SDK cannot see
the pool's catalog, a model the operator replaces keeps giving its old answers from your
directory until they are past their time: keep `cache_ttl_s` short where that matters, or clear
it when you change models:

```python
from gpm_client import LocalAnswers

LocalAnswers("~/.cache/my-app/gpm").clear()   # removes every kept answer, and nothing else in the directory
```

## What each answer tells you

Response headers, on every call:

| Header | Meaning |
|---|---|
| `X-GPM-Served-Model` | The build that actually ran. May differ from what you asked for |
| `X-GPM-Host` | Which host served it |
| `X-GPM-Runtime-Class` | e.g. `apple-mlx`, `cuda-gguf` |
| `X-GPM-Wait-S` | Seconds spent queued — so queue time is never mistaken for generation time |
| `X-GPM-Cost-USD` | On a whole answer from a hosted API: what it cost your budget, in dollars |
| `X-GPM-Cost-Max-USD` | On a streamed answer from a hosted API: the most it can cost; what it did cost is in the stream's last chunk (`stream_cost()`) |
| `X-GPM-Translated`, `X-GPM-Dropped` | On an answer translated between API formats: between which, and what was dropped at your asking |
| `X-GPM-Route` | Which role of the workload's serving plan answered, and which source: `steady/rented`, `until_ready/shared`, `when_full/hosted-burst`, `substitute/<model>` (`reply.route`) |
| `X-GPM-Substituted-For` | On an answer from a substitute model the workload's plan allows: the model you asked for (`reply.substituted_for`; the SDK also logs a warning once per client) |
| `X-GPM-Affinity` | On an answer from a machine to a call that named a session: `kept`, `moved` or `new` (`reply.affinity`) |
| `X-GPM-Cache` | `hit` where the pool gave an answer it had kept for the session (`reply.cached`), `miss` where a machine answered a call whose answer may be kept, `local` where the SDK gave one from your own directory (`reply.cached_locally`) |
| `X-GPM-Contract` | The contract version this pool speaks |

`X-GPM-Served-Model` differing from your request is **by design**. If the operator has
catalogued `gemma4:26b` as a logical name, the pool serves the build suited to the host that
got your request — the Apple-optimised one on a Mac, the standard one on a CUDA box. A name the
operator has *not* catalogued is passed through literally and is never substituted, and no
request can ever cause a model to be downloaded or loaded.

## Request options

`PoolClient` and `AsyncPoolClient` take these for every call, and each call may say otherwise;
the SDK checks them before sending, and refuses one the pool does not list in its status
(`PoolOptionNotHonoured`, nothing sent).

| Option | Header | Values |
|---|---|---|
| `priority=` | `X-GPM-Priority` | `"interactive"` (the default) or `"batch"`, which never reaches a hosted API and never moves ahead in the queue |
| `keep_on=` | `X-GPM-Keep-On` | `"no_hosted"` (never a hosted API), `"owned"` (only the operator's own machines) or `"any"` (whatever the workload's plan allows, lifting its default) |
| `substitute=` | `X-GPM-Substitute: never` | `False` refuses a substitute model the workload's plan may name; the request waits for its own model. `True` on a call lifts the client's `False` |

```python
client = PoolClient(keep_on="no_hosted")
reply = client.chat("my-model", messages, priority="batch", substitute=False)
```

### Whose request it was: `tag=`

An app serving several customers of its own can say which one each call is for, without a key per
customer. Every inference method takes `tag=`, sync and async, and so does `create_video()` — the
job keeps it, and every charge of it carries it:

```python
reply = client.chat("my-model", messages, tag="tenant=42")
job = client.create_video("my-video-model", "a kite over the sea", tag="tenant=42")
```

The tag is yours: the pool never reads meaning into it, and it never steers routing, the answer
cache or a budget. The operator reads requests, tokens and cost per tag with `GET
/pool/stats?by=tag` and `GET /pool/spending?by=tag` (or `gpm stats --by tag`, `gpm spending --by
tag`); each tag is shown with the app that sent it, so two apps using the same tag never mix.
A call answered from this client's own cache (`cache_dir=`) never reaches the pool, so it is not
counted in any tag's requests. A live voice session (`realtime()`) takes no tag.

## Optional request headers

Send these yourself on the transport path; `PoolClient` exposes `session_id`, `cache`, `tag` and
the options above.

| Header | What it does |
|---|---|
| `X-GPM-Session` | Names the conversation or job a call belongs to (`session_id=`): groups your calls in the pool's request log, keeps a conversation on the machine that has read it, and is what a kept answer is kept under |
| `X-GPM-Cache` | `use` or `off` (`cache=`): keep this call's answer though its kind is not kept by itself, or keep nothing of it and give it nothing kept |
| `X-GPM-Tag` | What you attribute this call to (`tag=`) — one of your own customers, say: 1 to 64 characters of letters, digits and `. _ : = @ -`, so `tenant=42` works. Kept on the call's row of the pool's request log, and on a video job so its charges carry it; the operator's stats and spending group by it (`by=tag`). It never changes where the call is served, what is kept for it or what it may spend. Anything else, or sent twice, is `400 invalid_field`; the SDK refuses a bad one before sending (`ValueError`) |
| `X-GPM-Deadline` | Epoch seconds or ISO-8601. After this instant the request is not worth starting: the pool refuses it if the instant has already passed when it arrives, and drops it if the instant passes while it waits for a worker: you get `504 deadline_exceeded`, never retried. A request whose host is lost while the pool holds its answer is not run again past it. A request already sent to an engine runs on past it: how long a model may run is its workload's `max_run_s` |
| `X-GPM-Runtime-Class` | Pins the request to hosts serving that class of build — for a run that must not mix builds mid-way |
| `X-GPM-Unsupported: drop` | Where the request must be translated to the other API format: what that format cannot carry is dropped rather than refused |

## Timeouts

The SDK sets them so you do not have to: **5 s** to connect, **300 s** for a read. The pool's
own queue timeout is always configured below the SDK's read timeout, so a queued request gets a
real answer — a worker or a `503` — before your client would give up on it. Override with
`PoolClient(timeout=httpx.Timeout(...))` if you must, but lowering the read timeout below the
pool's queue timeout re-introduces exactly the abandoned-work problem the contract prevents.

**A whole answer waits as long as the pool does** (gpm-client 0.21.0, D321). The pool waits for
each model's answer as long as its operator set for it on that host or model (`max_run_s`), else
3× its slowest recent run there (never under 300 s), else an hour for a model it has never run.
It publishes each model's longest wait in `GET /pool/status` (`limits.whole_answer_wait_s`); the
SDK reads that — at the first call, then every ten minutes, in one short look that is never
retried — and reads a call's answer for the longer of its own read timeout and that wait, plus
the pool's queue limit and 30 s: the pool's own answer, its `504` included, arrives first. A
stream is not widened: it is never silent for long. A pool that publishes no waits leaves every
timeout as it was; a status look that fails leaves the call's timeouts as they were, and is
tried again ten minutes later.

`transcribe()` reads for at least **900 s** (or the client's own read timeout, or the model's
wait, where longer; `read_timeout_s=` per call sets it outright): a recording queues, then runs,
and the SDK must still be listening when the pool answers `504 generation_timeout`.

## What this package deliberately does not have

No host lists, no provider names, no bids, no leases, no tear-down, no prices. Those belong to the
operator and the admin key. The one exception is section 3: a program the operator has given a
provisioning key may create and end its own workloads, within the limits the operator set. If you find yourself wanting one of them in application code, the
thing you actually want is for the operator to change the pool's configuration.

## Versioning

`X-GPM-Contract` and `GET /pool/status` report the contract version; this SDK speaks contract
`1`. Adding an optional header is a minor change; changing the meaning of a status code is a
major one. The full normative contract is
[docs/spec/app-contract.md](../docs/spec/app-contract.md).
