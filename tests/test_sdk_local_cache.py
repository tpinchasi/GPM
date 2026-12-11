"""Answers kept on the app's own machine by the SDK's transport (D247): no pool, no network."""

import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from gpm_client import (
    AsyncPoolClient,
    PoolClient,
    async_pool_transport,
    picture_seed,
    pool_transport,
)
from gpm_client.localcache import LocalAnswers, kind_of, wanted

KEY = "gpma_local"


class Pool:
    """Answers each path as the pool would, and counts what it was asked."""

    def __init__(self, status=200):
        self.asked, self.status = [], status

    def __call__(self, request):
        if request.url.path == "/pool/status":
            # The SDK's look at how long the pool waits for whole answers (D321): not an answer asked.
            return httpx.Response(200, json={"limits": {}})
        self.asked.append(request)
        path = request.url.path
        facts = {"X-GPM-Host": "box-1", "X-GPM-Served-Model": "m:1", "X-GPM-Runtime-Class": "cls"}
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "bad_request", "reason": "invalid_field", "detail": "no"})
        if path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}], "model": "m"}, headers=facts)
        if path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": "what was said"}, headers=facts)
        if path.endswith("/images/generations") or path.endswith("/images/edits"):
            return httpx.Response(200, json={"data": [{"b64_json": "iVBORw0KGgo="}]}, headers=facts)
        if request.method != "POST":
            return httpx.Response(200, json={"data": []}, headers=facts)
        try:
            streams = json.loads(request.content).get("stream")
        except (ValueError, RecursionError, AttributeError):
            streams = False  # a body only a pool would make sense of: answered whole
        if streams:
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n',
                                  headers={**facts, "content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": f"answer {len(self.asked)}"}}], "model": "m"},
                              headers=facts)


def client(pool, tmp_path, **how):
    # Over the SDK's own waiting transport, as an app has it: a refusal is raised, not returned.
    return PoolClient("http://pool.test", api_key=KEY, transport=pool_transport(transport=httpx.MockTransport(pool)),
                      cache_dir=tmp_path / "kept", **how)


def test_an_answer_that_is_the_same_every_time_is_fetched_once_and_then_given_from_this_machine(tmp_path):
    pool = Pool()
    with client(pool, tmp_path) as sdk:
        recording = tmp_path / "talk.wav"
        recording.write_bytes(b"RIFF the sound")
        first = sdk.transcribe("whisper", recording)
        again = sdk.transcribe("whisper", recording)
        assert (first.cached, again.cached, again.cached_locally) == (False, True, True)
        assert again.text == first.text and again.host == "box-1" and again.served_model == "m:1"
        assert len(pool.asked) == 1, "an upload's boundary is made anew each time, and is no part of the request"
        assert sdk.embed("m", ["x"]) == sdk.embed("m", ["x"]) and len(pool.asked) == 2
        recording.write_bytes(b"RIFF another sound")
        assert sdk.transcribe("whisper", recording).cached is False and len(pool.asked) == 3


def test_a_chat_answer_is_kept_only_where_the_call_says_so(tmp_path):
    pool = Pool()
    said = [{"role": "user", "content": "hi"}]
    with client(pool, tmp_path) as sdk:
        assert sdk.chat("m", said).content != sdk.chat("m", said).content, "asked twice, answered twice"
        kept = sdk.chat("m", said, cache="use")
        again = sdk.chat("m", said, cache="use")
        assert again.cached_locally and again.content == kept.content and len(pool.asked) == 3
        assert sdk.chat("m", said, cache="off").cached is False and len(pool.asked) == 4


def test_a_repeatable_picture_is_kept_and_a_fresh_one_is_not(tmp_path):
    pool = Pool()
    with client(pool, tmp_path) as sdk:
        first = sdk.images("drawer", "a kite", repeatable=True)
        again = sdk.images("drawer", "a kite", repeatable=True)
        assert again.cached_locally and again.pictures == first.pictures and len(pool.asked) == 1
        assert sdk.images("drawer", "a kite", repeatable=True, variation=1).cached is False
        assert sdk.images("drawer", "a kite").cached is False and sdk.images("drawer", "a kite").cached is False
        assert len(pool.asked) == 4
        photo = b"\x89PNG a picture"
        assert sdk.edit_image("drawer", "at night", [photo], repeatable=True).cached is False
        assert sdk.edit_image("drawer", "at night", [photo], repeatable=True).cached_locally


def test_it_serves_whichever_client_speaks_through_the_transport(tmp_path):
    """The main path: the transport under another client library — here plain httpx, as the OpenAI
    client uses it — with the same per-call controls as headers and `seed` as a field."""
    pool = Pool()
    transport = pool_transport(transport=httpx.MockTransport(pool), cache_dir=tmp_path / "kept")
    with httpx.Client(base_url="http://pool.test/v1", transport=transport, headers={"Authorization": f"Bearer {KEY}"}) as openai_like:
        body = {"model": "drawer", "prompt": "a kite", "seed": picture_seed("a kite")}
        first = openai_like.post("/images/generations", json=body)
        again = openai_like.post("/images/generations", json={"seed": body["seed"], "prompt": "a kite", "model": "drawer"})
        assert first.headers.get("X-GPM-Cache") is None and again.headers["X-GPM-Cache"] == "local"
        assert again.json() == first.json() and len(pool.asked) == 1
        chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        assert openai_like.post("/chat/completions", json=chat, headers={"X-GPM-Cache": "use"}).status_code == 200
        assert openai_like.post("/chat/completions", json=chat, headers={"X-GPM-Cache": "use"}).headers["X-GPM-Cache"] == "local"
        with openai_like.stream("POST", "/chat/completions", json={**chat, "stream": True}, headers={"X-GPM-Cache": "use"}) as stream:
            assert b"[DONE]" in b"".join(stream.iter_bytes()), "a stream passes through as a stream"
        assert openai_like.get("/models").status_code == 200


def test_another_key_another_pool_or_another_option_is_another_answer(tmp_path):
    pool = Pool()
    def sdk(key=KEY, url="http://pool.test", **how):
        return PoolClient(url, api_key=key, transport=httpx.MockTransport(pool), cache_dir=tmp_path / "kept", **how)
    with sdk() as mine, sdk(key="gpma_other") as theirs, sdk(url="http://other.test") as elsewhere:
        mine.embed("m", ["x"])
        mine.embed("m", ["x"])
        assert len(pool.asked) == 1
        theirs.embed("m", ["x"])
        elsewhere.embed("m", ["x"])
        assert len(pool.asked) == 3
    local = LocalAnswers(tmp_path / "kept")
    body = json.dumps({"model": "m", "input": "x"}).encode()
    plain = local.name("http://pool.test:80", KEY, "/v1/embeddings", {"content-type": "application/json"}, body)
    assert plain == local.name("http://pool.test:80", KEY, "/v1/embeddings", {"Content-Type": "application/json", "user-agent": "x"},
                               json.dumps({"input": "x", "model": "m"}).encode())
    assert local.name("http://pool.test:80", KEY, "/v1/embeddings", {"content-type": "application/json"}, body, b"dimensions=8") != plain, \
        "another query is another request"
    for header in ("x-gpm-priority", "x-gpm-keep-on", "x-gpm-substitute", "x-gpm-runtime-class", "x-gpm-unsupported",
                   "anthropic-version", "anthropic-beta"):
        assert local.name("http://pool.test:80", KEY, "/v1/embeddings", {"content-type": "application/json", header: "v"}, body) != plain


def test_what_is_kept_is_this_users_alone_within_its_time_and_its_size(tmp_path):
    now = [1000.0]
    local = LocalAnswers(tmp_path / "kept", ttl_s=60, max_mb=0.0025, clock=lambda: now[0])
    names = [local.name("p", KEY, "/v1/embeddings", {"content-type": "application/json"}, json.dumps({"input": n}).encode())
             for n in range(3)]
    for name in names:
        now[0] += 1
        assert local.put(name, {"Content-Type": "application/json", "X-GPM-Host": "box", "Set-Cookie": "never"}, b"x" * 1000)
    entry = local.own / names[0][:2] / names[0]
    assert stat.S_IMODE(entry.stat().st_mode) == 0o600 and stat.S_IMODE(local.own.stat().st_mode) == 0o700
    assert local.get(names[0]) == ({"content-type": "application/json", "x-gpm-host": "box"}, b"x" * 1000)
    (tmp_path / "kept" / "mine.txt").write_text("the app's own file")
    (local.own / names[0][:2] / "notes.txt").write_text("not an entry")
    assert local.sweep() == 1, "over its size: the oldest goes"
    assert local.get(names[0]) is None and local.get(names[2]) is not None
    now[0] += 61
    assert local.get(names[2]) is None, "past its time"
    assert local.put(names[1], {"content-type": "application/json"}, b"y") and local.clear() == 1, "every entry, and only entries"
    assert (tmp_path / "kept" / "mine.txt").exists() and (local.own / names[0][:2] / "notes.txt").exists()
    entry.parent.mkdir(exist_ok=True)
    entry.write_bytes(b"\x00\x00\x00\xffnot an entry")
    os.utime(entry, (now[0], now[0]))
    assert local.get(names[0]) is None and not entry.exists(), "what is not the cache's own writing is no answer"


def test_a_refusal_is_never_kept_and_nothing_is_kept_unless_a_directory_is_named(tmp_path):
    refusing = Pool(status=400)
    with client(refusing, tmp_path) as sdk:
        from gpm_client import PoolRequestError

        for _ in range(2):
            with pytest.raises(PoolRequestError):
                sdk.embed("m", ["x"])
        assert len(refusing.asked) == 2 and not (tmp_path / "kept" / "v1").exists()
    pool = Pool()
    with PoolClient("http://pool.test", api_key=KEY, transport=httpx.MockTransport(pool)) as plain:
        plain.embed("m", ["x"])
        plain.embed("m", ["x"])
        assert len(pool.asked) == 2
    with pytest.raises(ValueError, match="more than 0"):
        LocalAnswers(tmp_path / "kept", ttl_s=0)


async def test_the_async_client_and_transport_keep_the_same_way(tmp_path):
    pool = Pool()
    async with AsyncPoolClient("http://pool.test", api_key=KEY, transport=httpx.MockTransport(pool),
                               cache_dir=tmp_path / "kept") as sdk:
        first = await sdk.images("drawer", "a kite", repeatable=True)
        again = await sdk.images("drawer", "a kite", repeatable=True)
        assert (first.cached, again.cached_locally) == (False, True) and len(pool.asked) == 1
    transport = async_pool_transport(transport=httpx.MockTransport(pool), cache_dir=tmp_path / "kept")
    async with httpx.AsyncClient(base_url="http://pool.test/v1", transport=transport,
                                 headers={"Authorization": f"Bearer {KEY}"}) as other:
        hit = await other.post("/images/generations", json={"model": "drawer", "prompt": "a kite", "n": 1, "seed": picture_seed("a kite")})
        assert hit.headers["X-GPM-Cache"] == "local" and len(pool.asked) == 1


@pytest.mark.parametrize(("path", "kind"), [("/v1/chat/completions", "chat"), ("/w/team-a/v1/embeddings", "embed"),
                                           ("/api/chat", "chat"), ("/v1/images/edits", "edit_image"), ("/v1/models", None)])
def test_a_path_says_what_is_asked_whatever_comes_before_it(path, kind):
    assert kind_of(path) == kind


def test_which_answers_are_kept():
    assert wanted("embed", None, {}) and wanted("transcribe", None, None) and wanted("chat", "use", {})
    assert not wanted("chat", None, {}) and not wanted("predict", None, {}) and wanted("predict", " USE ", {})
    assert wanted("images", None, {"seed": 7}) and not wanted("images", None, {}) and not wanted("images", None, {"seed": True})
    assert not wanted("embed", "off", {}) and not wanted("chat", "use", {"stream": True}) and not wanted(None, "use", {})
    assert not wanted("speech", None, {"stream_format": "sse"})
    # An engine's own path streams unless told not to: kept only where it says it does not.
    assert not wanted("chat", "use", {}, "/api/chat") and wanted("chat", "use", {"stream": False}, "/api/chat")
    assert wanted("embed", None, {"stream": False}, "/api/embed") and not wanted("embed", None, {}, "/api/embed")


# --- found in review ---


def test_the_cache_never_fails_a_call_that_would_have_been_answered(tmp_path):
    """A body with a lone surrogate, or nested past what a parser follows, raised out of the
    transport; without the cache the same call was answered."""
    pool = Pool()
    transport = pool_transport(transport=httpx.MockTransport(pool), cache_dir=tmp_path / "kept")
    with httpx.Client(base_url="http://pool.test/v1", transport=transport, headers={"Authorization": f"Bearer {KEY}"}) as http:
        lone = json.dumps({"model": "m", "input": "\ud83d"}).encode()
        for _ in range(2):
            assert http.post("/embeddings", content=lone, headers={"content-type": "application/json"}).status_code == 200
        deep = ("[" * 100_000 + "]" * 100_000).encode()
        for path in ("/embeddings", "/chat/completions"):
            assert http.post(path, content=b'{"model":"m","input":' + deep + b"}",
                             headers={"content-type": "application/json", "X-GPM-Cache": "use"}).status_code == 200
        assert http.post("/embeddings", content=b"\xff\xfe not text", headers={"content-type": "application/json"}).status_code == 200
    local = LocalAnswers(tmp_path / "kept")
    assert local.name("p", KEY, "/v1/chat/completions", {"content-type": "application/json"}, b"{" * 10**6) is None, \
        "not one to keep by its path: its body is never read"
    with pytest.raises(ValueError, match="names a directory"):
        LocalAnswers("")


def test_a_stream_is_never_kept_however_it_is_asked_for(tmp_path):
    local = LocalAnswers(tmp_path / "kept")

    def form(stream=None, boundary="b1"):
        parts = [("model", "whisper"), *([("stream", stream)] if stream is not None else [])]
        body = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{n}"\r\n\r\n{v}\r\n' for n, v in parts)
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nRIFF\r\n--{boundary}--\r\n'
        return {"content-type": f"multipart/form-data; boundary={boundary}"}, body.encode()

    assert local.name("p", KEY, "/v1/audio/transcriptions", *form()) is not None
    assert local.name("p", KEY, "/v1/audio/transcriptions", *form()) == local.name("p", KEY, "/v1/audio/transcriptions", *form(boundary="zz9"))
    assert local.name("p", KEY, "/v1/audio/transcriptions", *form(stream="true")) is None, "a form's own `stream` field is read"
    assert local.name("p", KEY, "/v1/audio/transcriptions", *form(stream="false")) is not None
    ollama = json.dumps({"model": "m", "messages": []}).encode()
    use = {"content-type": "application/json", "x-gpm-cache": "use"}
    assert local.name("p", KEY, "/api/chat", use, ollama) is None, "an engine's own path streams unless told not to"
    assert local.name("p", KEY, "/api/chat", use, json.dumps({"model": "m", "messages": [], "stream": False}).encode()) is not None

    # Whatever the request said: an answer that is, by its own word, a stream of events is not kept.
    def events(request):
        return httpx.Response(200, content=b"data: one\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"})

    asked = []
    transport = pool_transport(transport=httpx.MockTransport(lambda r: (asked.append(r), events(r))[1]), cache_dir=tmp_path / "kept")
    with httpx.Client(base_url="http://pool.test/v1", transport=transport) as http:
        chat = {"model": "m", "messages": []}
        for _ in range(2):
            assert http.post("/chat/completions", json=chat, headers={"X-GPM-Cache": "use"}).headers.get("X-GPM-Cache") is None
    assert len(asked) == 2


class _Loopback(BaseHTTPRequestHandler):
    """A pool on loopback that sends an answer in pieces, a moment apart."""

    asked: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).asked.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg" if "speech" in self.path else "application/json")
        self.send_header("X-GPM-Host", "box-1")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        pieces = [b"ID3 one ", b"two ", b"three"] if "speech" in self.path else [b'{"data":[{"embedding":', b"[0.5]}]}"]
        for piece in pieces:
            self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            self.wfile.flush()
            time.sleep(0.25)
        self.wfile.write(b"0\r\n\r\n")


def test_over_a_real_connection_an_answer_is_kept_as_it_passes_and_is_still_a_response_like_any_other(tmp_path):
    """Found in review: the answer was read to its end before it was handed over — a caller
    reading it as a stream got its first byte last — and `elapsed`, which every httpx response has,
    raised."""
    _Loopback.asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Loopback)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with httpx.Client(base_url=url, transport=pool_transport(cache_dir=tmp_path / "kept"),
                          headers={"Authorization": f"Bearer {KEY}"}) as http:
            started = time.monotonic()
            with http.stream("POST", "/v1/audio/speech", json={"model": "voice", "input": "hi"}) as speech:
                pieces = speech.iter_bytes()
                first = next(pieces)
                first_at = time.monotonic() - started
                heard = first + b"".join(pieces)
            assert heard == b"ID3 one two three" and first_at < 0.4, f"the first piece came after {first_at:.2f}s: read whole first"
            assert speech.elapsed.total_seconds() >= 0.5
            again = http.post("/v1/audio/speech", json={"model": "voice", "input": "hi"})
            assert again.headers["X-GPM-Cache"] == "local" and again.content == heard and again.headers["X-GPM-Host"] == "box-1"
            assert again.elapsed.total_seconds() < 0.2 and _Loopback.asked == ["/v1/audio/speech"]
            # One the caller stopped reading half-way is not kept.
            with http.stream("POST", "/v1/audio/speech", json={"model": "voice", "input": "cut short"}) as cut:
                next(cut.iter_bytes())
            assert http.post("/v1/audio/speech", json={"model": "voice", "input": "cut short"}).headers.get("X-GPM-Cache") is None
            first = http.post("/v1/embeddings", json={"model": "m", "input": "x"})
            assert first.json() == {"data": [{"embedding": [0.5]}]} and first.elapsed.total_seconds() > 0
            assert http.post("/v1/embeddings", json={"input": "x", "model": "m"}).headers["X-GPM-Cache"] == "local"
            assert http.post("/v1/embeddings?dimensions=8", json={"input": "x", "model": "m"}).headers.get("X-GPM-Cache") is None
    finally:
        server.shutdown()


def test_the_directory_is_swept_once_in_a_while_and_never_on_the_callers_time(tmp_path):
    now = [1000.0]
    local = LocalAnswers(tmp_path / "kept", ttl_s=60, clock=lambda: now[0])
    old = local.name("p", KEY, "/v1/embeddings", {"content-type": "application/json"}, b'{"input": 0}')
    ran_on, sweep = [], local.sweep
    local.sweep = lambda *a, **k: ran_on.append(threading.current_thread()) or sweep(*a, **k)
    local.put(old, {}, b"old")  # the cache's first write: a sweep starts, on a thread of its own

    def background_sweep_done() -> None:
        # The lock is taken in put() before its thread starts and given back when the sweep ends.
        assert local._sweeping.acquire(timeout=30), "the background sweep never finished"
        local._sweeping.release()

    # Found in CI: on a busy machine that first sweep was still running when the clock moved on,
    # so the write below found the lock taken and started none — and the old entry stayed.
    background_sweep_done()
    now[0] += 61
    fresh = local.name("p", KEY, "/v1/embeddings", {"content-type": "application/json"}, b'{"input": 1}')
    local.put(fresh, {}, b"new")  # sixty seconds on: another sweep starts, on a thread of its own
    background_sweep_done()
    assert len(ran_on) == 2 and threading.current_thread() not in ran_on, "each sweep ran, on a thread of its own"
    assert not (local.own / old[:2] / old).exists() and local.get(fresh) is not None
    from gpm_client import LocalAnswers as exported

    assert exported is LocalAnswers and exported(tmp_path / "kept").clear() == 1, "an app can clear its directory"


def test_clearing_while_a_sweep_runs_in_the_background_removes_each_entry_once():
    """Found in CI: `clear()` changed the cache's own time and size while a background sweep read
    them, and the sweep took the entry `clear()` was to remove."""
    import tempfile

    for _ in range(30):
        now = [1000.0]
        local = LocalAnswers(tempfile.mkdtemp(), ttl_s=60, clock=lambda now=now: now[0])
        names = [local.name("p", KEY, "/v1/embeddings", {"content-type": "application/json"}, json.dumps({"input": n}).encode())
                 for n in range(20)]
        for name in names:
            local.put(name, {}, b"x")
        now[0] += 61
        local.put(names[0], {}, b"x")      # starts a sweep on its own thread; the other 19 are past their time
        assert local.clear() + local.sweep() >= 1
        with local._sweeping:              # the background sweep, finished
            pass
        assert not [f for f in local.own.rglob("*") if f.is_file()]
