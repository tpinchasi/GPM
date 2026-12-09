"""One endpoint in front of several engine processes on one machine (D96).

The first of the two shapes the owner asked for: every model on a host, each in its own engine
process, behind one port — because the pool dials one URL per host. Against fake upstreams;
nothing here needs a GPU or vLLM.
"""

import asyncio
import contextlib
import json
import logging
import secrets
import threading
import time

import httpx
import pytest
from gpm_agent import proxy as proxy_module
from gpm_agent.proxy import FORWARDED_PATHS, MAX_BODY_BYTES, Upstreams, create_app
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

BIG, SMALL = "gemma4:26b", "gemma4:e4b"


def upstream_file(tmp_path, mapping: dict) -> str:
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps(mapping))
    return str(path)


async def _frames():
    """A genuinely streamed body: the proxy forwards raw bytes without decoding them, and a
    pre-read fake would not exercise that path at all."""
    yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    yield b"data: [DONE]\n\n"


async def _once(data: bytes):
    """One body, sent as a stream as a real engine's is — an upload's answer is relayed raw."""
    yield data


class Engines:
    """Two engine processes, each serving one model, each on its own URL."""

    def __init__(self, healthy=(BIG, SMALL)):
        self.healthy = set(healthy)
        self.seen: list[tuple[str, str, bytes]] = []
        self.headers: list[httpx.Headers] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            which = BIG if request.url.port == 8001 else SMALL
            path = request.url.path
            self.seen.append((which, path, request.content))
            self.headers.append(request.headers)
            if path == "/health":
                return httpx.Response(200 if which in self.healthy else 503)
            if path == "/metrics":
                return httpx.Response(200, text="vllm:num_requests_running 3.0\n")
            if request.headers.get("content-type", "").startswith("multipart/form-data"):
                # An upload, answered as a transcription server answers one; never read here.
                answer = json.dumps({"served_by": which, "text": "a transcript"}).encode()
                return httpx.Response(200, content=_once(answer), headers={"content-type": "application/json"})
            body = json.loads(request.content or b"{}")
            if body.get("stream"):
                # A real streaming response, not a pre-read one: the proxy forwards raw bytes
                # without decoding them, and a buffered fake would not exercise that.
                return httpx.Response(
                    200,
                    content=_frames(),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, json={"served_by": which, "echo": body})

        return httpx.MockTransport(handler)


def proxy_for(tmp_path, engines: Engines, mapping=None) -> httpx.AsyncClient:
    mapping = mapping if mapping is not None else {
        BIG: "http://127.0.0.1:8001", SMALL: "http://127.0.0.1:8002",
    }
    app = create_app(
        upstream_file(tmp_path, mapping),
        client=httpx.AsyncClient(transport=engines.transport(), timeout=10),
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


# --- routing by the model a request names ---


async def test_a_request_goes_to_the_engine_serving_the_model_it_names(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "messages": []})

    assert answer.status_code == 200
    assert answer.json()["served_by"] == BIG


async def test_each_model_reaches_its_own_engine(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        for model in (BIG, SMALL, BIG):
            await proxy.post("/v1/chat/completions", json={"model": model, "messages": []})

    assert [which for which, _, _ in engines.seen] == [BIG, SMALL, BIG]


async def test_the_body_arrives_byte_for_byte(tmp_path):
    """It routes; it does not translate. Translation is where tool-calling and structured
    output fidelity get lost — the same rule the pool itself obeys."""
    engines = Engines()
    body = b'{"model":"gemma4:26b","messages":[{"role":"user","content":"hi"}],"temperature":0.7}'
    async with proxy_for(tmp_path, engines) as proxy:
        await proxy.post("/v1/chat/completions", content=body,
                         headers={"content-type": "application/json"})

    (_, path, seen) = engines.seen[-1]
    assert seen == body
    assert path == "/v1/chat/completions", "the path is carried through unchanged"


async def test_a_model_this_host_does_not_serve_is_refused(tmp_path, caplog):
    """In fixed words: the name asked for goes to the log, never into the answer (D142)."""
    engines = Engines()
    with caplog.at_level(logging.WARNING, logger="gpm.proxy"):
        async with proxy_for(tmp_path, engines) as proxy:
            answer = await proxy.post("/v1/chat/completions", json={"model": "gemma4:31b"})

    assert answer.status_code == 404
    assert answer.json()["error"]["type"] == "model_not_found"
    assert "gemma4:31b" not in answer.text
    assert "gemma4:31b" in caplog.text and BIG in caplog.text, "the operator still sees both"
    assert not engines.seen, "nothing was asked of any engine"


async def test_a_body_naming_no_model_is_refused_rather_than_guessed(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"messages": []})
    assert answer.status_code == 404


# --- streaming ---


async def test_a_stream_is_carried_through(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        async with proxy.stream(
            "POST", "/v1/chat/completions", json={"model": BIG, "stream": True}
        ) as answer:
            frames = [line async for line in answer.aiter_lines() if line.strip()]

    assert frames[0].startswith("data: ")
    assert frames[-1] == "data: [DONE]"


# --- what the pool asks of the host as a whole ---


async def test_the_host_reports_every_model_it_serves(tmp_path):
    """The pool sees one host holding a set, which is exactly what it is."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.get("/v1/models")

    assert [entry["id"] for entry in answer.json()["data"]] == sorted([BIG, SMALL])


async def test_the_host_is_healthy_only_when_every_engine_is(tmp_path):
    """A machine serving two models of three is not one the pool can treat as ready: a request
    for the missing one would be refused after being routed here."""
    async with proxy_for(tmp_path, Engines(healthy=(BIG, SMALL))) as proxy:
        assert (await proxy.get("/health")).status_code == 200

    async with proxy_for(tmp_path, Engines(healthy=(BIG,))) as proxy:
        answer = await proxy.get("/health")
    assert answer.status_code == 503
    assert SMALL in answer.json()["error"]


async def test_a_host_with_no_engines_yet_is_not_healthy(tmp_path):
    async with proxy_for(tmp_path, Engines(), mapping={}) as proxy:
        assert (await proxy.get("/health")).status_code == 503


async def test_every_engines_metrics_are_offered_labelled(tmp_path):
    """Concatenated rather than summed: a sum of cache fractions across engines would mean
    nothing."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.get("/metrics")

    assert answer.status_code == 200
    assert answer.text.count("vllm:num_requests_running") == 2
    assert BIG in answer.text and SMALL in answer.text


# --- the map is the machine's, read as it changes ---


def test_the_map_is_reread_when_it_changes(tmp_path):
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps({BIG: "http://127.0.0.1:8001"}))
    upstreams = Upstreams(path)
    assert set(upstreams.by_model()) == {BIG}

    import os
    import time

    path.write_text(json.dumps({BIG: "http://127.0.0.1:8001", SMALL: "http://127.0.0.1:8002"}))
    os.utime(path, (time.time() + 1, time.time() + 1))
    assert set(upstreams.by_model()) == {BIG, SMALL}


def test_a_map_that_cannot_be_read_keeps_the_last_good_one(tmp_path):
    """A start-up that rewrites the file badly must not take the host's serving with it."""
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps({BIG: "http://127.0.0.1:8001"}))
    upstreams = Upstreams(path)
    assert set(upstreams.by_model()) == {BIG}

    import os
    import time

    path.write_text("not json at all")
    os.utime(path, (time.time() + 1, time.time() + 1))
    assert set(upstreams.by_model()) == {BIG}


def test_a_map_that_is_not_there_yet_is_not_an_error(tmp_path):
    """The start-up that writes it commonly runs after this process starts."""
    assert Upstreams(tmp_path / "missing.json").by_model() == {}


@pytest.mark.parametrize("bad", [
    {BIG: "not-a-url"},
    {BIG: 8001},
    {"": "http://127.0.0.1:8001"},
])
def test_an_entry_that_is_not_a_model_and_a_url_is_ignored(tmp_path, bad):
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps(bad))
    assert Upstreams(path).by_model() == {}


async def test_a_model_whose_engine_is_still_loading_is_not_listed(tmp_path):
    """The pool calls a host ready when its set appears here. Listing an engine that is still
    loading its weights would have requests routed to it minutes early."""
    async with proxy_for(tmp_path, Engines(healthy=(BIG,))) as proxy:
        answer = await proxy.get("/v1/models")
    assert [entry["id"] for entry in answer.json()["data"]] == [BIG]


# --- a copy of a model on each card (D107) ---


class Copies:
    """One model, a copy on each of two ports. A copy can be made to hold its requests open, to
    refuse connections, or to report itself unhealthy."""

    def __init__(self):
        self.seen: list[int] = []
        self.hold = asyncio.Event()
        self.holding: set[int] = set()
        self.refusing: set[int] = set()
        self.unhealthy: set[int] = set()

    def transport(self) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            port = request.url.port
            if port in self.refusing:
                raise httpx.ConnectError("connection refused", request=request)
            if request.url.path == "/health":
                return httpx.Response(503 if port in self.unhealthy else 200)
            self.seen.append(port)
            if port in self.holding:
                await self.hold.wait()
            body = json.loads(request.content or b"{}")
            if body.get("stream"):
                return httpx.Response(200, content=_frames(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"port": port})

        return httpx.MockTransport(handler)


def copies_proxy(tmp_path, copies: Copies) -> httpx.AsyncClient:
    mapping = {BIG: ["http://127.0.0.1:8001", "http://127.0.0.1:8002"]}
    app = create_app(
        upstream_file(tmp_path, mapping),
        client=httpx.AsyncClient(transport=copies.transport(), timeout=10),
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


async def test_a_request_goes_to_the_copy_with_the_fewest_in_flight(tmp_path):
    """Found live: the second card of a 2x H100 host sat idle. With a copy on each, the next
    request goes where the last one is not still running."""
    copies = Copies()
    copies.holding = {8001}
    async with copies_proxy(tmp_path, copies) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json={"model": BIG}))
        while not copies.seen:
            await asyncio.sleep(0)
        second = await proxy.post("/v1/chat/completions", json={"model": BIG})
        copies.hold.set()
        first = await first

    assert first.json()["port"] == 8001 and second.json()["port"] == 8002


async def test_idle_copies_share_the_work_in_turn_when_requests_finish(tmp_path):
    copies = Copies()
    async with copies_proxy(tmp_path, copies) as proxy:
        for _ in range(3):
            await proxy.post("/v1/chat/completions", json={"model": BIG})
    assert copies.seen == [8001, 8001, 8001], "none in flight, so the first copy each time"


async def test_a_copy_refusing_the_connection_is_passed_over(tmp_path):
    """It never saw the request, so trying the next copy cannot run it twice."""
    copies = Copies()
    copies.refusing = {8001}
    async with copies_proxy(tmp_path, copies) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG})
        async with proxy.stream("POST", "/v1/chat/completions", json={"model": BIG, "stream": True}) as stream:
            frames = [line async for line in stream.aiter_lines() if line.strip()]
    assert answer.status_code == 200 and answer.json()["port"] == 8002
    assert frames[-1] == "data: [DONE]"


async def test_every_copy_refusing_is_a_bad_gateway(tmp_path):
    copies = Copies()
    copies.refusing = {8001, 8002}
    async with copies_proxy(tmp_path, copies) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG})
    assert answer.status_code == 502


async def test_a_model_is_served_only_when_every_copy_answers(tmp_path):
    """The host's workers were set for both cards; on one of them it is not what was bought,
    and the pool must not call it ready."""
    copies = Copies()
    copies.unhealthy = {8002}
    async with copies_proxy(tmp_path, copies) as proxy:
        listed = (await proxy.get("/v1/models")).json()["data"]
        health = await proxy.get("/health")
    assert listed == []
    assert health.status_code == 503 and "8002" in health.json()["error"]


async def test_each_copys_metrics_are_offered(tmp_path):
    engines = Engines()
    mapping = {BIG: ["http://127.0.0.1:8001", "http://127.0.0.1:8002"]}
    async with proxy_for(tmp_path, engines, mapping=mapping) as proxy:
        answer = await proxy.get("/metrics")
    assert answer.text.count("vllm:num_requests_running") == 2


def test_a_map_of_single_urls_is_still_read(tmp_path):
    """The launcher's older shape, one URL per model."""
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps({BIG: "http://127.0.0.1:8001/"}))
    assert Upstreams(path).by_model() == {BIG: ["http://127.0.0.1:8001"]}


@pytest.mark.parametrize("bad", [{BIG: []}, {BIG: ["http://127.0.0.1:8001", "nope"]}])
def test_a_list_with_anything_but_urls_is_ignored(tmp_path, bad):
    path = tmp_path / "upstreams.json"
    path.write_text(json.dumps(bad))
    assert Upstreams(path).by_model() == {}


# --- a streamed answer says what the engine said (found in review) ---


def one_copy_proxy(tmp_path, handler) -> httpx.AsyncClient:
    app = create_app(
        upstream_file(tmp_path, {BIG: "http://127.0.0.1:8001"}),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10),
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


async def test_an_engines_refusal_of_a_stream_keeps_its_status(tmp_path):
    """A 400 from the engine is the app's to read as a 400; a 200 carrying an error body is
    recorded as a success by the pool."""
    refused = {"error": {"message": "max_tokens is too large", "type": "BadRequestError"}}

    async def body():
        yield json.dumps(refused).encode()

    def handler(request):
        return httpx.Response(400, content=body(), headers={"content-type": "application/json"})

    async with one_copy_proxy(tmp_path, handler) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "stream": True})
    assert answer.status_code == 400 and answer.json() == refused
    assert answer.headers["content-type"].startswith("application/json")


async def test_a_stream_no_copy_accepts_is_a_bad_gateway_not_an_empty_success(tmp_path):
    copies = Copies()
    copies.refusing = {8001, 8002}
    async with copies_proxy(tmp_path, copies) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "stream": True})
    assert answer.status_code == 502


async def test_an_engine_dying_mid_stream_breaks_the_stream_rather_than_ending_it(tmp_path):
    """A clean end would pass a truncated answer as whole — under buffered delivery (D62) the
    pool would deliver it instead of running it again."""

    async def dies():
        yield b'data: {"choices":[{"delta":{"content":"hal"}}]}\n\n'
        raise httpx.ReadError("the engine went away")

    handler = lambda r: httpx.Response(200, content=dies(), headers={"content-type": "text/event-stream"})  # noqa: E731
    async with one_copy_proxy(tmp_path, handler) as proxy:
        with pytest.raises(httpx.HTTPError):
            async with proxy.stream("POST", "/v1/chat/completions", json={"model": BIG, "stream": True}) as stream:
                async for _ in stream.aiter_raw():
                    pass


# --- the pool names the model; an upload is routed without being read (D144) ---

#: A transcription upload as the pool's router sends one: rebuilt with the router's boundary, the
#: file's bytes untouched (not valid UTF-8, as audio is not), its `model` part the header's tag.
UPLOAD_TYPE = "multipart/form-data; boundary=gpm-test-boundary"
UPLOAD = (
    b"--gpm-test-boundary\r\n"
    b'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
    b"Content-Type: audio/wav\r\n\r\n"
    b"RIFF\x24\x00\x00\x00WAVEfmt \xff\xfe\x00\x80"
    b"\r\n--gpm-test-boundary\r\n"
    b'Content-Disposition: form-data; name="model"\r\n\r\n'
    + SMALL.encode()
    + b"\r\n--gpm-test-boundary\r\n"
    b'Content-Disposition: form-data; name="stream"\r\n\r\n'
    b"true"
    b"\r\n--gpm-test-boundary--\r\n"
)


async def test_an_upload_is_routed_by_the_pools_header_without_being_read(tmp_path):
    """A form names its model in a field, and reading it would mean parsing a whole recording.
    The pool's router has already chosen, and says so in a header."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/audio/transcriptions", content=UPLOAD,
                                  headers={"content-type": UPLOAD_TYPE, "x-gpm-model": SMALL})

    assert answer.status_code == 200 and answer.json()["served_by"] == SMALL
    (which, path, seen) = engines.seen[-1]
    assert (which, path) == (SMALL, "/v1/audio/transcriptions")
    assert seen == UPLOAD, "the form leaves byte for byte"
    assert engines.headers[-1]["content-type"] == UPLOAD_TYPE, "with its boundary"


async def test_an_upload_without_the_pools_header_is_refused_rather_than_read(tmp_path):
    """Only an older router sends no header, and an older router never sent an upload. Its
    `model` field names a model served here, and is still not looked for."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/audio/transcriptions", content=UPLOAD, headers={"content-type": UPLOAD_TYPE})
    assert answer.status_code == 404 and answer.json()["error"]["type"] == "model_not_found"
    assert not engines.seen


async def test_the_pools_header_wins_over_the_body(tmp_path):
    """The router writes the same tag into both; where they differ, the header is the pool's
    choice and the body only what came with it."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "messages": []},
                                  headers={"x-gpm-model": SMALL})
    assert answer.json()["served_by"] == SMALL


async def test_an_empty_header_names_no_model_rather_than_falling_back_to_the_body(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG}, headers={"x-gpm-model": ""})
    assert answer.status_code == 404
    assert not engines.seen


async def test_the_pools_headers_never_reach_an_engine(tmp_path):
    engines = Engines()
    body = b'{"model":"gemma4:26b","messages":[]}'
    async with proxy_for(tmp_path, engines) as proxy:
        await proxy.post("/v1/chat/completions", content=body, headers={
            "content-type": "application/json", "x-gpm-model": BIG, "x-request-id": "r-1"})

    sent = engines.headers[-1]
    assert "x-gpm-model" not in sent
    assert sent["x-request-id"] == "r-1", "every other header goes on as it came"
    assert engines.seen[-1][2] == body


@pytest.mark.parametrize("stream", [False, True])
async def test_the_pools_run_limit_goes_on_to_the_engine_and_no_other_pool_header(tmp_path, stream):
    """D324: how long a request may run is the pool's word to the engine itself — an engine with a
    deadline of its own takes it in its place — so it reaches an engine here as it would one the pool
    dialled directly; the pool's other headers still end here."""
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "messages": [], "stream": stream},
                                  headers={"x-gpm-model": BIG, "X-GPM-Run-Limit-S": "905", "x-gpm-other": "no"})
    assert answer.status_code == 200
    sent = engines.headers[-1]
    assert sent["x-gpm-run-limit-s"] == "905"
    assert "x-gpm-model" not in sent and "x-gpm-other" not in sent


async def test_the_pools_run_limit_goes_on_to_each_ollama_server_too(tmp_path):
    seen: list[httpx.Headers] = []

    def handler(request):
        seen.append(request.headers)
        return httpx.Response(200, content=_once(b'{"done": true}'), headers={"content-type": "application/json"})

    listed = tmp_path / "copies.json"
    listed.write_text(json.dumps({"servers": [{"card": "0", "url": "http://127.0.0.1:9001"}]}))
    app = create_app(str(listed), engine="ollama", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as router:
        await router.post("/api/generate", json={"model": "small:1"},
                          headers={"X-GPM-Model": "small:1", "X-GPM-Run-Limit-S": "none"})
    assert seen and seen[-1]["x-gpm-run-limit-s"] == "none" and "x-gpm-model" not in seen[-1]


async def test_a_large_json_body_is_still_routed_by_its_model(tmp_path):
    """Read on a worker thread above a megabyte — a picture inline — and routed the same."""
    engines = Engines()
    picture = "x" * 1_500_000
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG, "messages": [picture]})
    assert answer.json()["served_by"] == BIG


# --- only inference reaches an engine (D142) ---


def test_the_forwarded_paths_are_a_closed_list():
    """Adding one is a decision: beside these, engines serve routes that load and unload
    models."""
    assert FORWARDED_PATHS == {
        "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings",
        "/v1/audio/transcriptions", "/v1/audio/translations", "/v1/rerank",
    }


@pytest.mark.parametrize("path", sorted(FORWARDED_PATHS))
async def test_each_inference_path_is_forwarded_as_named(tmp_path, path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post(path, json={"model": BIG}, headers={"x-gpm-model": BIG})
    assert answer.status_code == 200
    assert engines.seen[-1][:2] == (BIG, path)


@pytest.mark.parametrize("path", [
    "/v1/load_lora_adapter",     # vLLM: loads an adapter it is given the path of
    "/v1/unload_lora_adapter",
    "/load",                     # whisper.cpp: loads the model file it is given the path of
    "/v1/audio/speech",          # a kind not served (D142)
    "/v1/chat/completions/x",    # by name, never by prefix
    "/v1/chat/completions/",
    "/V1/chat/completions",
    "/v1/chat/completions%3Fx",  # decoded, it only starts like an allowed path
    "/v1/models",                # this process's own, asked with GET
    "/api/pull",
])
async def test_any_other_path_is_refused_and_never_forwarded(tmp_path, path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post(path, json={"model": BIG}, headers={"x-gpm-model": BIG})
    assert answer.status_code == 404
    assert answer.json()["error"]["type"] == "path_not_served"
    assert not engines.seen, "no engine heard of it"


# --- an error answer says nothing the caller sent (D142) ---


def hostile() -> str:
    """Markup, and a string long and random enough that no fixed message holds it by chance."""
    return f"<script>alert(1)</script>{secrets.token_hex(64)}"


async def test_an_unknown_model_is_refused_in_the_same_words_whatever_is_asked(tmp_path, caplog):
    first, second = hostile(), hostile()
    engines = Engines()
    with caplog.at_level(logging.WARNING, logger="gpm.proxy"):
        async with proxy_for(tmp_path, engines) as proxy:
            by_header = await proxy.post("/v1/chat/completions", json={"model": first},
                                         headers={"x-gpm-model": first})
            by_body = await proxy.post("/v1/chat/completions", json={"model": second})
            by_form = await proxy.post("/v1/audio/transcriptions", content=UPLOAD,
                                       headers={"content-type": UPLOAD_TYPE, "x-gpm-model": second})

    for answer in (by_header, by_body, by_form):
        assert answer.status_code == 404
        assert first not in answer.text and second not in answer.text and "<script>" not in answer.text
    assert by_header.json() == by_body.json() == by_form.json()
    assert first in caplog.text, "the operator still sees what was asked"
    assert not engines.seen


async def test_a_refused_path_is_not_echoed(tmp_path):
    word = hostile()
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post(f"/v1/{word}", json={"model": BIG}, headers={"x-gpm-model": BIG})
    assert answer.status_code == 404
    assert word[-128:] not in answer.text and "script" not in answer.text


async def test_an_engine_that_did_not_answer_is_reported_without_its_details(tmp_path, caplog):
    """Neither the model, the copies' addresses nor the connection's error reach the caller."""
    copies = Copies()
    copies.refusing = {8001, 8002}
    with caplog.at_level(logging.WARNING, logger="gpm.proxy"):
        async with copies_proxy(tmp_path, copies) as proxy:
            whole = await proxy.post("/v1/chat/completions", json={"model": BIG}, headers={"x-gpm-model": BIG})
            streamed = await proxy.post("/v1/chat/completions", json={"model": BIG, "stream": True},
                                        headers={"x-gpm-model": BIG})

    for answer in (whole, streamed):
        assert answer.status_code == 502 and answer.json()["error"]["type"] == "upstream_unavailable"
        assert BIG not in answer.text and "8001" not in answer.text and "refused" not in answer.text
    assert "connection refused" in caplog.text


# --- an upload's answer is relayed as it comes ---


async def _transcript_events():
    yield b'data: {"type":"transcript.text.delta","delta":"a trans"}\n\n'
    yield b'data: {"type":"transcript.text.done","text":"a transcript"}\n\n'


@pytest.mark.parametrize("status, content_type, chunks", [
    (200, "text/event-stream", _transcript_events),
    (200, "text/plain; charset=utf-8", lambda: _once(b"a transcript")),
    (400, "application/json", lambda: _once(b'{"error":{"message":"not audio","type":"invalid_request_error"}}')),
])
async def test_an_uploads_answer_is_relayed_as_it_comes_with_the_engines_status_and_type(
        tmp_path, status, content_type, chunks):
    """Whether a transcription streams is a field of its form, which is not read here — so an
    upload's answer is always relayed as the engine sends it, and in the engine's own words."""
    sent = []

    def handler(request):
        sent.append(request.content)
        return httpx.Response(status, content=chunks(), headers={"content-type": content_type})

    async with one_copy_proxy(tmp_path, handler) as proxy:
        answer = await proxy.post("/v1/audio/transcriptions", content=UPLOAD,
                                  headers={"content-type": UPLOAD_TYPE, "x-gpm-model": BIG})

    assert answer.status_code == status
    assert answer.headers["content-type"].startswith(content_type)
    assert answer.content == b"".join([chunk async for chunk in chunks()])
    assert "content-length" not in answer.headers, "relayed as it came, not held until whole"
    assert sent == [UPLOAD]


# --- a bound on what is held ---


def test_the_bound_is_above_the_pools_own_request_limit():
    """It must not refuse what the pool let through (D144)."""
    from gpm_server.config import PoolSettings

    assert MAX_BODY_BYTES > PoolSettings.model_fields["max_request_mb"].default * 1_000_000


def test_the_bound_is_above_the_most_the_pools_limit_may_be_with_room_for_a_rebuilt_form():
    """At the largest `pool.max_request_mb` allowed, the pool accepts a body of exactly that size
    and then rebuilds an upload's form to name the build — a boundary and the model's tag longer.
    Equal bounds would refuse that body here, after the pool let it through."""
    from annotated_types import Le
    from gpm_server.config import PoolSettings

    [most] = [rule.le for rule in PoolSettings.model_fields["max_request_mb"].metadata if isinstance(rule, Le)]
    assert MAX_BODY_BYTES - most * 1_000_000 >= 64 * 1024


def bounded_proxy(tmp_path, engines: Engines, limit: int) -> httpx.AsyncClient:
    app = create_app(
        upstream_file(tmp_path, {BIG: "http://127.0.0.1:8001"}),
        client=httpx.AsyncClient(transport=engines.transport(), timeout=10),
        max_body_bytes=limit,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


async def test_a_body_over_the_bound_is_refused_before_an_engine_sees_it(tmp_path):
    engines = Engines()
    upload = {"content-type": UPLOAD_TYPE, "x-gpm-model": BIG}

    async def undeclared():
        # Sent with no length, so it can only be counted as it arrives.
        for _ in range(4):
            yield b"x" * 300

    async with bounded_proxy(tmp_path, engines, limit=1000) as proxy:
        # The length it declares is enough: refused before a byte of it is read.
        declared = await proxy.post("/v1/audio/transcriptions", content=b"x" * 10,
                                    headers={**upload, "content-length": "1001"})
        counted = await proxy.post("/v1/audio/transcriptions", content=undeclared(), headers=upload)
        at_the_bound = await proxy.post("/v1/audio/transcriptions", content=b"x" * 1000, headers=upload)

    for answer in (declared, counted):
        assert answer.status_code == 413
        assert answer.json()["error"]["type"] == "request_too_large"
    assert at_the_bound.status_code == 200
    assert len(engines.seen) == 1, "only the body within the bound was forwarded"


# --- a caller that goes is let go upstream (D312) ---


async def hung_up_while_waiting(tmp_path, body: dict, *, engine="vllm", path="/v1/chat/completions"):
    """A request whose engine has not begun its answer when its caller hangs up: whether the
    request to the engine was ended (its connection closed), and what the caller was sent."""
    started, ended = asyncio.Event(), asyncio.Event()

    async def handler(request):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            ended.set()
            raise
        return httpx.Response(200, json={"too": "late"})

    if engine == "ollama":
        mapping = {"servers": [{"card": "0", "url": "http://127.0.0.1:8001"}]}
    else:
        mapping = {BIG: "http://127.0.0.1:8001"}
    app = create_app(upstream_file(tmp_path, mapping), engine=engine,
                     client=httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=60))
    data = json.dumps(body).encode()
    hang_up = asyncio.Event()
    messages = [{"type": "http.request", "body": data, "more_body": False}]
    sent = []

    async def receive():
        if messages:
            return messages.pop(0)
        await hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "headers": [(b"content-type", b"application/json"),
                                          (b"content-length", str(len(data)).encode())],
             "client": ("127.0.0.1", 50000), "server": ("proxy", 80)}
    call = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), 5)
    hang_up.set()
    await asyncio.wait_for(call, 5)
    return ended.is_set(), sent


async def test_a_caller_that_hangs_up_before_a_whole_answer_ends_the_engines_request(tmp_path):
    ended, sent = await hung_up_while_waiting(tmp_path, {"model": BIG, "stream": False})
    assert ended, "the request to the engine was ended, its connection closed"
    assert sent[0]["status"] == 499


async def test_a_caller_that_hangs_up_before_a_stream_begins_ends_the_engines_request(tmp_path):
    """An engine answering in one piece begins its answer only at its end — an upload's transcript,
    or Ollama's paths, which are always relayed as they come."""
    ended, _ = await hung_up_while_waiting(tmp_path, {"model": BIG, "stream": True})
    assert ended
    ended, _ = await hung_up_while_waiting(tmp_path, {"model": BIG, "stream": False}, engine="ollama",
                                           path="/api/chat")
    assert ended


async def test_a_caller_still_there_is_answered_whole_as_before(tmp_path):
    engines = Engines()
    async with proxy_for(tmp_path, engines) as proxy:
        answer = await proxy.post("/v1/chat/completions", json={"model": BIG})
        streamed = await proxy.post("/v1/chat/completions", json={"model": SMALL, "stream": True})
    assert answer.status_code == 200 and answer.json()["served_by"] == BIG
    assert streamed.status_code == 200 and b"[DONE]" in streamed.content


# --- it waits for an answer as long as its caller does (D322) ---
#
# Over real sockets: a read limit is a socket's, and a mock transport applies none.


async def _held(request, seconds: float) -> bool:
    """Waits `seconds`, unless the caller closes its connection first: True when it went."""

    async def gone():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    try:
        await asyncio.wait_for(gone(), seconds)
        return True
    except TimeoutError:
        return False


class SlowEngine:
    """An engine on its own port. A whole answer comes after `delay` s; a stream sends its first
    frame after `delay` s and the next `frames - 1` every `every` s. `caller_went` is set when an
    answer's caller — the proxy — closed its connection before the answer ended."""

    def __init__(self, delay=0.0, frames=1, every=0.0, look_delay=0.0):
        self.delay, self.frames, self.every, self.look_delay = delay, frames, every, look_delay
        self.caller_went = threading.Event()

    async def _stream(self):
        ended = False
        try:
            await asyncio.sleep(self.delay)
            for n in range(self.frames):
                if n:
                    await asyncio.sleep(self.every)
                yield b'data: {"n": %d}\n\n' % n
            yield b"data: [DONE]\n\n"
            ended = True
        finally:
            if not ended:
                self.caller_went.set()

    def app(self) -> Starlette:
        async def chat(request):
            body = json.loads(await request.body())
            if body.get("stream"):
                return StreamingResponse(self._stream(), media_type="text/event-stream")
            if await _held(request, self.delay):
                self.caller_went.set()
                return Response(status_code=499)
            return JSONResponse({"answer": "whole", "after_s": self.delay})

        async def look(request):
            # Health, and Ollama's version: answered after `look_delay`, or never to a caller gone.
            await _held(request, self.look_delay)
            return JSONResponse({"version": "0.0.0"})

        return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]),
                                 Route("/health", look), Route("/api/version", look)])


@contextlib.contextmanager
def over_sockets(tmp_path, engine: SlowEngine, *, front="vllm"):
    """The engine and the proxy, each on its own port; the proxy with the client it builds itself.
    Yields the proxy's URL."""
    from fakes.harness import BackgroundLoop, ServerHandle

    loop = BackgroundLoop()
    upstream = ServerHandle(engine.app(), loop)
    try:
        if front == "ollama":
            mapping = {"servers": [{"card": "0", "url": upstream.base_url}]}
        else:
            mapping = {BIG: upstream.base_url}
        proxy = ServerHandle(create_app(upstream_file(tmp_path, mapping), engine=front), loop)
        try:
            yield proxy.base_url
        finally:
            proxy.stop()
    finally:
        upstream.stop()
        loop.stop()


@pytest.mark.parametrize("front", ["vllm", "ollama"])
def test_an_answer_longer_than_the_hour_this_once_gave_is_not_cut_here(tmp_path, monkeypatch, front):
    """The hour this process gave an answer is made half a second here — the limit kept for
    connecting and sending, and the looks' limit, which is the client's own — and an answer takes
    three times that: whole, or a stream silent that long before its first frame. Neither is cut."""
    monkeypatch.setattr(proxy_module, "SEND_TIMEOUT_S", 0.5)
    monkeypatch.setattr(proxy_module, "HEALTH_TIMEOUT_S", 0.5)
    with over_sockets(tmp_path, SlowEngine(delay=1.5, frames=2, every=0.1), front=front) as url, \
            httpx.Client(base_url=url, timeout=30) as caller:
        whole = caller.post("/v1/chat/completions", json={"model": BIG})
        streamed = caller.post("/v1/chat/completions", json={"model": BIG, "stream": True})
    assert whole.status_code == 200, whole.text
    assert whole.json() == {"answer": "whole", "after_s": 1.5}
    assert streamed.status_code == 200 and streamed.content.endswith(b"data: [DONE]\n\n"), "all of it"


def test_a_caller_that_gives_up_on_a_whole_answer_ends_the_engines_request(tmp_path):
    """The pool's router gives up at its own wait (D321) by closing its connection: with no limit
    here, that is what ends the run on the machine (D312)."""
    engine = SlowEngine(delay=30.0)
    with over_sockets(tmp_path, engine) as url, httpx.Client(base_url=url, timeout=httpx.Timeout(10, read=0.5)) as caller:
        with pytest.raises(httpx.ReadTimeout):
            caller.post("/v1/chat/completions", json={"model": BIG})
        assert engine.caller_went.wait(5), "the request to the engine was ended, its connection closed"


@pytest.mark.parametrize("stream", [
    {"frames": 2, "every": 30.0},          # silent after its first frame
    {"frames": 100_000, "every": 0.005},   # still talking when the caller goes
], ids=["silent", "talking"])
def test_a_caller_that_drops_a_stream_midway_closes_the_engines_stream(tmp_path, stream):
    engine = SlowEngine(**stream)
    with over_sockets(tmp_path, engine) as url, httpx.Client(base_url=url, timeout=10) as caller:
        with caller.stream("POST", "/v1/chat/completions", json={"model": BIG, "stream": True}) as answer:
            assert answer.status_code == 200
            assert next(answer.iter_raw()).startswith(b"data: ")
        # Closed with its stream unread: the connection goes with it.
        assert engine.caller_went.wait(5), "the engine's stream was closed, not left open"


class _EngineStream(httpx.AsyncByteStream):
    """An engine's streamed answer, its headers sent: `first` at once where given, then silence.
    Notes whether the request to it was ended."""

    def __init__(self, first: bytes = b""):
        self.first, self.closed = first, False

    async def __aiter__(self):
        if self.first:
            yield self.first
        await asyncio.sleep(30)
        yield b"data: late\n\n"

    async def aclose(self):
        self.closed = True


async def relayed_by_hand(tmp_path, upstream: _EngineStream, *, spec: str, gone, send):
    """One streamed request through the proxy, driven as a server would: the body, then the wait
    for the engine's headers (it ends when they come), then `gone()` — returning once the caller
    has gone — for each later look at the connection."""
    app = create_app(upstream_file(tmp_path, {BIG: "http://127.0.0.1:8001"}),
                     client=httpx.AsyncClient(transport=httpx.MockTransport(
                         lambda request: httpx.Response(200, stream=upstream,
                                                        headers={"content-type": "text/event-stream"}))))
    data = json.dumps({"model": BIG, "stream": True}).encode()
    calls = 0

    async def receive():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": data, "more_body": False}
        if calls == 2:
            await asyncio.Event().wait()  # the wait for the engine's headers: they come first
        await gone()
        return {"type": "http.disconnect"}

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
             "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())],
             "client": ("127.0.0.1", 50000), "server": ("proxy", 80)}
    await asyncio.wait_for(app(scope, receive, send), 5)


async def test_a_caller_gone_at_a_write_still_ends_the_engines_request(tmp_path):
    """The caller goes while the answer's start is being written — a write held back, as a slow
    connection holds one: the relay is cancelled there, before it ever ran, so its own `finally`
    never runs. The request to the engine is ended all the same, by the answer's end (D322)."""
    upstream = _EngineStream()

    async def gone():
        return  # at once

    async def send(message):
        if message["type"] == "http.response.start":
            await asyncio.sleep(0.05)  # where the relay's cancellation finds it

    await relayed_by_hand(tmp_path, upstream, spec="2.3", gone=gone, send=send)
    assert upstream.closed, "the request to the engine was ended"


async def test_a_server_of_asgi_2_4_still_has_a_silent_engines_request_ended(tmp_path):
    """From ASGI 2.4 Starlette stops listening for a caller's close and waits for a write to fail;
    an engine gone silent gives it none. The relay listens all the same (D322)."""
    upstream = _EngineStream(first=b'data: {"n": 0}\n\n')
    first_sent = asyncio.Event()

    async def send(message):
        if message.get("body"):
            first_sent.set()

    await relayed_by_hand(tmp_path, upstream, spec="2.4", gone=first_sent.wait, send=send)
    assert upstream.closed, "the request to the engine was ended, not left to its silence"


@pytest.mark.parametrize("front", ["vllm", "ollama"])
def test_a_look_at_the_engines_is_still_bounded(tmp_path, monkeypatch, front):
    """Only an inference request waits as long as its caller: a health look at an engine that does
    not answer is given up on at the look's own limit."""
    monkeypatch.setattr(proxy_module, "HEALTH_TIMEOUT_S", 0.3)
    with over_sockets(tmp_path, SlowEngine(look_delay=30.0), front=front) as url, \
            httpx.Client(base_url=url, timeout=30) as caller:
        started = time.monotonic()
        answer = caller.get("/health")
        took = time.monotonic() - started
    assert answer.status_code == 503
    assert took < 5, f"given up on at its limit, not after {took:.1f} s"
