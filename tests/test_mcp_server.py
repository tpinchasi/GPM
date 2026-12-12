"""gpm-mcp (S28): the pool's abilities as MCP tools, driven by the official MCP SDK's own in-process
client against a real router over real sockets — fake engines, a fake hosted API, no GPU and no
account. The agent's model sees capabilities, never a model's name (D352): each tool
runs on the pool's best model for its operation and the request's language (D350,
D351), and a tool whose operation has none is not offered. What the pool answers comes
back as content and facts; what it refuses comes back as a tool error with its reason; what the
server refuses of its own is refused with the pool asked nothing; and the key is never in anything
it says."""

import base64
import json
import logging
import os
import re
import socket
import stat
import time

import pytest
from fakes.counting_pool import MODELS, PNG, counting_pool
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_mcp.capabilities import language_of
from gpm_mcp.server import build_server
from gpm_mcp.settings import Settings
from gpm_server.workload_store import Workload, WorkloadStore
from mcp import Client

WHISPER_TAG = "owner/whisper-test"
WHISPER_HE = "owner/whisper-he"
CATALOG = {
    "chat": {"variants": [{"tag": "chat:7b"}]},
    "vision": {"variants": [{"tag": "vision:7b", "inputs": ["image"]}]},
    "listener": {"variants": [{"tag": WHISPER_TAG, "engine": "vllm", "serves": ["transcribe"]}]},
    "listener-he": {"variants": [{"tag": WHISPER_HE, "engine": "vllm", "serves": ["transcribe"], "languages": ["he"]}]},
    "picture": {"variants": [{"tag": "provider-picture", "engine": "openai-api", "serves": ["image"],
                              "languages": ["en"], "price": {"per_image": 0.04, "per_image_in": 0.01}}]},
}
#: The operator's choice: a picture reader for asking, and another model for Hebrew; pictures in
#: English alone; Hebrew recordings to a model of their own.
BEST = {"chat": {"default": "vision", "he": "chat"}, "image": "picture",
        "transcribe": {"default": "listener", "he": "listener-he"}}
#: Every name a result must never carry (the bare `chat` and `picture` are words too).
NAMES = ("vision", "listener", "provider-picture", "chat:7b", "vision:7b", WHISPER_TAG, WHISPER_HE)
BIG_PNG = PNG * 4                                            # 2 080 bytes: over a 1 KB bound (PNG: 520, under it)
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(64)
FAST = {"backoff_initial_s": 0.05, "backoff_max_s": 0.1}


# --- the pool, the provider and the server ---


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-picture",))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def harness(url, *, best=BEST, extra_config=None):
    return pool_harness(
        [EngineSpec(id="mac", resident={"chat:7b", "vision:7b"}),
         EngineSpec(id="gpu", resident={WHISPER_TAG}, engine="vllm"),
         EngineSpec(id="gpu-he", resident={WHISPER_HE}, engine="vllm")],
        model_set=list(CATALOG), catalog=CATALOG,
        pool_settings={"models_per_host": "declared", "best": best,
                       "bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}},
        host_overrides={"mac": {"models": ["chat", "vision"]}, "gpu": {"models": ["listener"]},
                        "gpu-he": {"models": ["listener-he"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        extra_config=extra_config,
    )


@pytest.fixture
def pool(monkeypatch, provider):
    """Chat and a picture reader on a Mac, speech to text on GPU machines, pictures from a hosted API."""
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    with harness(url) as running:
        running.engines["mac"].fake.capabilities["vision:7b"] = ["vision"]  # its Ollama says it reads pictures
        running.supervisor.hosts["mac"].observed_for = frozenset()
        running.reprobe()
        running.hosted = fake
        yield running


@pytest.fixture
def folder(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    return work


def settings(url, folder, **env):
    given = {"GPM_URL": url, "GPM_API_KEY": APP_KEY, "GPM_MCP_FOLDERS": str(folder),
             "GPM_MCP_OUTPUT": str(folder.parent / "out"), "GPM_MCP_INLINE_PICTURE_KB": "1",
             "GPM_MCP_MAX_WAIT_S": "5", **env}
    return Settings.from_env(given, cwd=str(folder), home=str(folder.parent))


def server_for(url, folder, **env):
    return build_server(settings(url, folder, **env), **FAST)


def texts(result):
    return "\n".join(block.text for block in result.content if block.type == "text")


def said(result):
    """Everything a result carries, as one text: what the key must never be found in."""
    return json.dumps(result.model_dump(mode="json", by_alias=True))


def unnamed(result):
    """No model's name, nor a build's tag, anywhere in a result."""
    everything = said(result)
    return not any(name in everything for name in NAMES)


def chats(pool):
    return [json.loads(e[1]) for e in pool.engines["mac"].fake.received if e[0] == "/v1/chat/completions"]


# --- what is offered: capabilities, never models ---


async def test_list_capabilities_says_what_can_be_done_in_which_languages_and_never_a_models_name(pool, folder):
    async with Client(server_for(pool.url, folder)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        result = await client.call_tool("list_capabilities", {})
    assert not result.is_error, texts(result)
    found = {c["capability"]: c for c in result.structured_content["capabilities"]}
    assert list(found) == ["ask a question", "ask about pictures", "draw a picture", "edit a picture",
                           "transcribe a recording"]
    assert found["ask a question"] == {"capability": "ask a question", "tool": "ask", "languages": ["he"],
                                       "every_language": True, "input_languages": None, "ready": True,
                                       "offered": True}
    # Only the default chat model reads pictures: asking about them is for every language but Hebrew's own.
    assert found["ask about pictures"]["languages"] == [] and found["ask about pictures"]["every_language"]
    assert found["draw a picture"]["input_languages"] == ["en"] and found["draw a picture"]["tool"] == "draw_picture"
    assert found["transcribe a recording"]["languages"] == ["he"]
    assert "write the input in English (en)" in texts(result) and "Hebrew (he)" in texts(result)
    assert unnamed(result)
    for tool in tools.values():
        assert "model" not in tool.input_schema["properties"], tool.name
        assert not any(name in json.dumps(tool.model_dump(mode="json")) for name in NAMES)


async def test_only_the_tools_whose_operation_has_a_best_model_are_offered(stand_in, folder):
    stand_in.answers["/pool/status"] = [(200, {"contract_version": "1", "model_set": ["talker"],
                                               "models": {"talker": MODELS["talker"]}})]
    async with Client(server_for(stand_in.url, folder)) as client:
        tools = [t.name for t in (await client.list_tools()).tools]
        result = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
    assert tools == ["list_capabilities", "ask"]
    assert result.is_error and "Unknown tool" in texts(result)
    assert stand_in.inference() == []


async def test_a_model_the_operator_did_not_choose_is_never_used(stand_in, folder):
    """A model that serves the operation but is no best one offers nothing: the server never guesses."""
    stand_in.answers["/pool/status"] = [(200, {"contract_version": "1", "model_set": ["talker"],
                                               "models": {"talker": {"kinds": ["chat"], "inputs": [], "ready": True}}})]
    async with Client(server_for(stand_in.url, folder)) as client:
        tools = [t.name for t in (await client.list_tools()).tools]
        result = await client.call_tool("list_capabilities", {})
    assert tools == ["list_capabilities"]
    assert "chosen no model" in texts(result) and "pool.best" in texts(result)


async def test_an_older_pool_or_one_not_answering_at_start_offers_list_capabilities_alone(stand_in, folder):
    stand_in.answers["/pool/status"] = [(200, {"contract_version": "1", "model_set": ["talker"]})]
    async with Client(server_for(stand_in.url, folder)) as client:
        older = [t.name for t in (await client.list_tools()).tools]
        said_older = await client.call_tool("list_capabilities", {})
    assert older == ["list_capabilities"] and "older" in texts(said_older)
    with socket.socket() as probe:              # held, never listening: no other test can take the port
        probe.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        async with Client(server_for(url, folder, GPM_MCP_MAX_WAIT_S="0.3")) as client:
            silent = [t.name for t in (await client.list_tools()).tools]
            result = await client.call_tool("list_capabilities", {})
    assert silent == ["list_capabilities"]
    assert result.is_error and result.structured_content["reason"] == "pool_unreachable" and url in texts(result)


# --- each tool's call and answer ---


async def test_ask_sends_the_question_to_the_best_model_and_answers_with_its_words_and_no_name(pool, folder):
    async with Client(server_for(pool.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "hello there", "system": "be brief",
                                                "max_tokens": 50, "temperature": 0.2})
    assert not result.is_error, texts(result)
    assert texts(result) == "echo:hello there"
    assert set(result.structured_content) == {"answer", "language", "wait_s", "cost_usd"}
    sent = chats(pool)[-1]
    assert sent["model"] == "vision:7b", "the default for asking"
    assert sent["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"}]
    assert sent["max_tokens"] == 50 and sent["temperature"] == 0.2
    assert unnamed(result)


async def test_a_hebrew_request_goes_to_the_model_chosen_for_hebrew_by_its_script_or_its_language(pool, folder):
    async with Client(server_for(pool.url, folder)) as client:
        by_script = await client.call_tool("ask", {"prompt": "מה שלומך?"})
        by_word = await client.call_tool("ask", {"prompt": "how are you?", "language": "he"})
        other = await client.call_tool("ask", {"prompt": "Как дела?"})
    assert not by_script.is_error, texts(by_script)
    assert [c["model"] for c in chats(pool)[-3:]] == ["chat:7b", "chat:7b", "vision:7b"]
    assert by_script.structured_content["language"] == "he" and by_word.structured_content["language"] == "he"
    assert other.structured_content["language"] == "ru", "Russian has no model of its own: the default"


async def test_ask_with_a_picture_sends_it_inside_the_request_to_a_build_that_reads_pictures(pool, folder):
    (folder / "photo.png").write_bytes(PNG)
    async with Client(server_for(pool.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "what is this?", "pictures": ["photo.png"]})
    assert not result.is_error, texts(result)
    content = chats(pool)[-1]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()


async def test_a_picture_drawn_is_written_once_to_a_new_file_and_shown_inline_below_the_bound(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder)) as client:
        first = await client.call_tool("draw_picture", {"prompt": "a lighthouse", "size": "1024x1024", "seed": 7})
        second = await client.call_tool("draw_picture", {"prompt": "a lighthouse", "n": 2})
    assert not first.is_error, texts(first)
    sent = pool.hosted.seen[-2]
    assert sent["path"] == "/v1/images/generations"
    assert sent["body"]["prompt"] == "a lighthouse" and sent["body"]["size"] == "1024x1024" and sent["body"]["seed"] == 7
    kinds = [block.type for block in first.content]
    assert kinds == ["text", "image", "resource_link"]
    image, link = first.content[1], first.content[2]
    assert base64.b64decode(image.data) == PNG and image.mime_type == "image/png"
    written = first.structured_content["files"][0]
    assert link.uri == "file://" + written and link.mime_type == "image/png"
    assert open(written, "rb").read() == PNG
    assert first.structured_content["inline"] == [True]
    assert first.structured_content["cost_usd"] == pytest.approx(0.04)
    assert "model" not in first.structured_content and unnamed(first)
    # Never overwritten: the second picture has a name of its own.
    assert second.structured_content["files"][0] != written and os.path.exists(written)
    # The bound is each file's: two pictures, each under it, are both shown though together they pass it.
    assert second.structured_content["inline"] == [True, True]
    assert [b.type for b in second.content] == ["text", "image", "resource_link", "image", "resource_link"]
    out = folder.parent / "out"
    assert stat.S_IMODE(out.stat().st_mode) == 0o700, "the output folder is made owner-only"
    assert stat.S_IMODE(os.stat(written).st_mode) == 0o600
    assert re.fullmatch(r"picture-\d{8}-\d{6}-\d+\.png", os.path.basename(written))


async def test_a_prompt_in_a_language_drawing_does_not_take_is_refused_saying_which_to_write_it_in(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    before = len(pool.hosted.seen)
    async with Client(server_for(pool.url, folder)) as client:
        by_script = await client.call_tool("draw_picture", {"prompt": "מגדלור בשקיעה"})
        by_word = await client.call_tool("draw_picture", {"prompt": "un phare", "language": "fr"})
        english = await client.call_tool("draw_picture", {"prompt": "a lighthouse at dusk", "language": "en"})
    for result, language in ((by_script, "Hebrew (he)"), (by_word, "fr")):
        assert result.is_error and result.structured_content["reason"] == "write_in_another_language"
        assert "Write the prompt in English (en)" in texts(result) and language in texts(result)
        assert "Nothing was sent" in texts(result) and unnamed(result)
    assert not english.is_error, texts(english)
    assert len(pool.hosted.seen) == before + 1, "only the English prompt was sent"


async def test_a_picture_over_the_bound_is_given_by_path_alone_and_inline_pictures_can_be_turned_off(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(BIG_PNG).decode()
    async with Client(server_for(pool.url, folder)) as client:
        big = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder, GPM_MCP_INLINE_PICTURE_KB="0")) as client:
        off = await client.call_tool("draw_picture", {"prompt": "a lighthouse", "n": 2})
    assert [b.type for b in big.content] == ["text", "resource_link"]
    assert "over GPM_MCP_INLINE_PICTURE_KB" in texts(big)
    assert [b.type for b in off.content] == ["text", "resource_link", "resource_link"]
    assert off.structured_content["inline"] == [False, False] and "inline pictures are off" in texts(off)
    assert len(set(off.structured_content["files"])) == 2


async def test_an_edit_sends_its_pictures_and_mask_inside_the_request(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    (folder / "a.png").write_bytes(PNG)
    jpeg = b"\xff\xd8\xff\xe0" + bytes(40)
    data = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    async with Client(server_for(pool.url, folder)) as client:
        result = await client.call_tool("draw_picture", {"prompt": "add a boat",
                                                         "pictures": [str(folder / "a.png"), data], "mask": "a.png"})
    assert not result.is_error, texts(result)
    sent = pool.hosted.seen[-1]
    assert sent["path"] == "/v1/images/edits" and sent["body"]["model"] == "provider-picture"
    assert [p["image_url"] for p in sent["body"]["images"]] == [
        "data:image/png;base64," + base64.b64encode(PNG).decode(), data]
    assert sent["body"]["mask"]["image_url"].startswith("data:image/png;base64,")


async def test_a_picture_drawn_can_be_edited_from_the_output_folder(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder)) as client:
        drawn = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
        edited = await client.call_tool("draw_picture", {"prompt": "add a boat",
                                                         "pictures": drawn.structured_content["files"]})
    assert not edited.is_error, texts(edited)
    assert pool.hosted.seen[-1]["path"] == "/v1/images/edits"


async def test_a_recording_goes_to_the_model_for_its_language_with_its_language_and_to_the_default_without(pool, folder):
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(pool.url, folder)) as client:
        hebrew = await client.call_tool("transcribe", {"recording": "call.wav", "language": "he"})
        unsaid = await client.call_tool("transcribe", {"recording": "call.wav"})
    assert not hebrew.is_error and not unsaid.is_error, texts(hebrew) + texts(unsaid)
    assert texts(hebrew) == f"heard {len(WAV)} bytes"
    path, fields = pool.engines["gpu-he"].fake.received[-1]
    assert path == "/v1/audio/transcriptions" and fields["language"] == "he"
    assert fields["file"] == {"filename": "recording.wav", "data": WAV}, "its kind, never the person's file name"
    path, fields = pool.engines["gpu"].fake.received[-1]
    assert path == "/v1/audio/transcriptions" and "language" not in fields
    assert unnamed(hebrew) and unnamed(unsaid)


# --- a workload's key: its workload decides ---


async def test_a_workloads_key_is_offered_what_its_workloads_best_models_do(monkeypatch, provider, folder):
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    with harness(url, extra_config={"workloads": {"best": {"research": {"chat": "chat"}}}}) as running:
        running.stop_supervisor()
        store = WorkloadStore(running.database)
        now = time.time()
        store.create(Workload(name="research", model="chat", builds={"chat": "chat:7b"}, latency_s=20, parallel=4,
                              kind="roi", lease_id="lease-research", state="serving", workers_per_host=4,
                              hosts_at_start=1, plan={}, created_at=now, updated_at=now))
        _, key = store.mint_key("research")
        running.loop.run(running.state.registry.refresh())
        async with Client(server_for(running.url, folder, GPM_API_KEY=key)) as client:
            tools = [t.name for t in (await client.list_tools()).tools]
            result = await client.call_tool("list_capabilities", {})
    assert tools == ["list_capabilities", "ask"], "its workload serves no picture or recording model"
    assert [c["capability"] for c in result.structured_content["capabilities"]] == ["ask a question"]
    assert key not in said(result)


# --- what the server refuses with no model to name ---


@pytest.fixture
def stand_in():
    with counting_pool() as fake:
        yield fake


def only_for_hebrew(stand_in):
    stand_in.answers["/pool/status"] = [(200, {"contract_version": "1", "model_set": ["heard"], "models": {
        "heard": {"kinds": ["transcribe"], "inputs": ["audio"], "ready": True, "best_for": {"transcribe": ["he"]}}}})]


def said_now(big_ready):
    """The pool's status for an ordered list `[big, small]` (DPH-BEST): the big model is the answer
    while its machine is ready, the small one otherwise."""
    big = {"kinds": ["chat"], "inputs": [], "ready": big_ready}
    small = {"kinds": ["chat"], "inputs": [], "ready": True}
    (big if big_ready else small)["best_for"] = {"chat": ["default"]}
    return 200, {"contract_version": "1", "model_set": ["big", "small"], "models": {"big": big, "small": small}}


async def test_each_call_goes_to_the_model_the_pool_says_is_the_answer_now(stand_in, folder):
    """Read again at each call: a big machine come up since the server started is used."""
    stand_in.answers["/pool/status"] = [said_now(False), said_now(False), said_now(True)]
    async with Client(server_for(stand_in.url, folder)) as client:
        first = await client.call_tool("ask", {"prompt": "?"})
        second = await client.call_tool("ask", {"prompt": "?"})
    assert not first.is_error and not second.is_error
    assert [json.loads(c["body"])["model"] for c in stand_in.inference()] == ["small", "big"]


async def test_a_status_not_read_at_the_call_leaves_the_last_word_standing(stand_in, folder):
    stand_in.answers["/pool/status"] = [said_now(True), (401, {"reason": "unauthorized"})]
    async with Client(server_for(stand_in.url, folder, GPM_MCP_MAX_WAIT_S="1")) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert not result.is_error, texts(result)
    assert [json.loads(c["body"])["model"] for c in stand_in.inference()] == ["big"]


async def test_a_model_said_at_start_and_gone_since_is_still_never_named(stand_in, folder):
    """The status read at the call no longer lists `big`; a refusal quoting it still has it taken out."""
    gone = {"contract_version": "1", "model_set": ["small"], "models": {
        "small": {"kinds": ["chat"], "inputs": [], "ready": True, "best_for": {"chat": ["default"]}}}}
    stand_in.answers["/pool/status"] = [said_now(True), (200, gone)]
    stand_in.answers["/v1/chat/completions"] = [(404, {"reason": "model_gone", "detail": "'big' is no longer here"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error
    assert [json.loads(c["body"])["model"] for c in stand_in.inference()] == ["small"]
    assert "'big'" not in said(result) and "the pool's model" in texts(result)


async def test_with_no_model_for_the_language_and_none_for_every_language_the_capability_is_named(stand_in, folder):
    only_for_hebrew(stand_in)
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(stand_in.url, folder)) as client:
        unsaid = await client.call_tool("transcribe", {"recording": "call.wav"})
        french = await client.call_tool("transcribe", {"recording": "call.wav", "language": "fr"})
        hebrew = await client.call_tool("transcribe", {"recording": "call.wav", "language": "he"})
    assert unsaid.is_error and unsaid.structured_content["reason"] == "language_needed"
    assert "Hebrew (he)" in texts(unsaid) and "`language`" in texts(unsaid)
    assert french.is_error and french.structured_content["reason"] == "no_model_for_language"
    assert "transcribing a recording in French (fr)" in texts(french) and "only for Hebrew (he)" in texts(french)
    for result in (unsaid, french):
        assert "heard" not in said(result) and "Nothing was sent" in texts(result)
    assert not hebrew.is_error
    assert [c["path"] for c in stand_in.inference()] == ["/v1/audio/transcriptions"]


@pytest.mark.parametrize(("status", "reason", "words"), [
    (404, "model_not_in_workload", "must fix the model chosen for asking a question"),
    (404, "model_not_in_pool", "must fix the model chosen for asking a question"),
    (400, "kind_not_served", "must fix the model chosen for asking a question"),
    (400, "input_not_accepted", "does not take what was sent"),
])
async def test_a_refusal_about_the_chosen_model_is_said_as_the_capability(stand_in, folder, status, reason, words):
    stand_in.answers["/v1/chat/completions"] = [(status, {"reason": reason,
                                                          "detail": "'talker' is not one of ['talker', 'drawer']"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["reason"] == reason
    assert result.structured_content["status"] == status
    assert words in texts(result)
    assert "talker" not in said(result) and "drawer" not in said(result)


async def test_any_other_refusal_quoting_a_model_says_the_pools_model_instead(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(503, {"reason": "no_lease", "retry_after_s": 60,
                                                       "detail": "no machine serves 'talker' now"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["detail"] == "no machine serves the pool's model now"
    assert "talker" not in said(result)


async def test_a_wait_that_ran_out_is_said_as_the_capability_never_the_build_or_host(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(504, {
        "error": "generation_timeout", "reason": "generation_timeout",
        "detail": "'talker-q4' on 'big-box' did not answer within 30 s, the wait for its whole answer there"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["reason"] == "generation_timeout"
    assert "the pool's model for asking a question did not finish" in texts(result)
    assert "Send shorter work" in texts(result), "the line on what to do is kept"
    assert "talker" not in said(result) and "big-box" not in said(result)


async def test_an_engines_own_refusal_relayed_is_said_as_the_capability_never_its_words(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(400, {"error": {
        "message": "talker-q4: the prompt is longer than its context", "type": "invalid_request_error"}})]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["status"] == 400
    assert result.structured_content["reason"] == "invalid_request_error"
    assert "the engine serving asking a question refused the request (HTTP 400)" in texts(result)
    assert "talker" not in said(result)


async def test_a_pool_that_never_answers_at_start_holds_the_server_only_its_bound(stand_in, folder):
    stand_in.delays["/pool/status"] = 5.0
    began = time.monotonic()
    async with Client(server_for(stand_in.url, folder, GPM_MCP_MAX_WAIT_S="1")) as client:
        tools = [t.name for t in (await client.list_tools()).tools]
        started = time.monotonic() - began
        result = await client.call_tool("list_capabilities", {})
    assert started < 3.0, "the start waits its bound, not the read's 300 s"
    assert time.monotonic() - began < 4.5, "and so does asking what it can do"
    assert tools == ["list_capabilities"]
    assert result.is_error and result.structured_content["reason"] == "pool_unreachable"
    assert "did not answer within 1 s" in texts(result)


def test_the_language_of_a_text_is_read_from_its_script_alone():
    assert language_of("שלום, מה נשמע?") == "he"
    assert language_of("مرحبا بالعالم") == "ar"
    assert language_of("Привет, мир") == "ru"
    assert language_of("Γειά σου κόσμε") == "el"
    assert language_of("こんにちは世界") == "ja"
    assert language_of("你好世界") == "zh"
    assert language_of("안녕하세요") == "ko"
    assert language_of("Hello, world") is None and language_of("Bonjour le monde") is None
    assert language_of("draw the word שלום on a sign") is None, "mostly Latin: the default"
    assert language_of("") is None and language_of("1234 !?") is None


# --- what the server refuses of its own, with the pool asked nothing ---


async def test_files_outside_the_folders_of_the_wrong_kind_or_too_large_are_refused_with_nothing_sent(stand_in, folder, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "photo.png").write_bytes(PNG)
    (folder / "away.png").symlink_to(outside / "photo.png")      # a link out of a named folder
    (folder / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real one\n")
    (folder / "big.png").write_bytes(PNG + bytes(2 * 1024 * 1024))
    (folder / "call.wav").write_bytes(b"#!/bin/sh\necho not audio\n")
    cases = [
        ("ask", {"prompt": "?", "pictures": [str(outside / "photo.png")]}, "outside_folders"),
        ("ask", {"prompt": "?", "pictures": ["away.png"]}, "outside_folders"),
        ("ask", {"prompt": "?", "pictures": ["../elsewhere/photo.png"]}, "outside_folders"),
        ("ask", {"prompt": "?", "pictures": ["id_ed25519"]}, "not_a_picture"),
        ("ask", {"prompt": "?", "pictures": ["missing.png"]}, "no_such_file"),
        ("ask", {"prompt": "?", "pictures": [str(folder)]}, "not_a_file"),
        ("ask", {"prompt": "?", "pictures": ["big.png"]}, "file_too_large"),
        ("ask", {"prompt": "?", "pictures": ["data:image/png;base64,bm90IGEgcGljdHVyZQ=="]}, "not_a_picture"),
        ("ask", {"prompt": "?", "pictures": ["data:image/png;base64,***"]}, "bad_data_address"),
        ("draw_picture", {"prompt": "?", "pictures": ["id_ed25519"]}, "not_a_picture"),
        ("draw_picture", {"prompt": "?", "mask": "away.png"}, "mask_without_pictures"),
        ("transcribe", {"recording": "call.wav"}, "not_a_recording"),
        ("transcribe", {"recording": "id_ed25519"}, "not_a_recording"),
        ("transcribe", {"recording": "data:audio/wav;base64,UklGRg=="}, "not_a_path"),
        ("ask", {"prompt": "?", "pictures": ["photo\x00.png"]}, "unreadable"),
        ("ask", {"prompt": "?", "pictures": [str(tmp_path / "out" / "notes.png")]}, "outside_folders"),
        ("ask", {"prompt": "?", "pictures": [str(tmp_path / "out" / "picture-20261211-153012-1.png.lnk")]},
         "outside_folders"),
    ]
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.png").write_bytes(PNG)            # in the output folder, not written by it
    (tmp_path / "out" / "picture-20261211-153012-1.png.lnk").write_bytes(PNG)
    async with Client(server_for(stand_in.url, folder, GPM_MCP_MAX_FILE_MB="1")) as client:
        for tool, arguments, reason in cases:
            result = await client.call_tool(tool, arguments)
            assert result.is_error and result.structured_content["reason"] == reason, (tool, arguments, texts(result))
            assert "Nothing was sent" in texts(result)
    assert stand_in.inference() == [], "the pool was asked nothing but what it serves"


@pytest.mark.parametrize("where", ["root", "home"])
async def test_the_root_or_home_folder_is_never_read_as_the_start_folder(stand_in, tmp_path, where):
    home = tmp_path / "home"
    home.mkdir()
    (home / "photo.png").write_bytes(PNG)
    cwd = "/" if where == "root" else str(home)
    given = {"GPM_URL": stand_in.url, "GPM_API_KEY": APP_KEY, "GPM_MCP_OUTPUT": str(tmp_path / "out")}
    server = build_server(Settings.from_env(given, cwd=cwd, home=str(home)), **FAST)
    async with Client(server) as client:
        relative = await client.call_tool("ask", {"prompt": "?", "pictures": ["photo.png"]})
        whole = await client.call_tool("ask", {"prompt": "?", "pictures": [str(home / "photo.png")]})
    for result in (relative, whole):
        assert result.is_error and result.structured_content["reason"] == "outside_folders"
        assert "GPM_MCP_FOLDERS" in texts(result) and ("root" if where == "root" else "home folder") in texts(result)
    assert stand_in.inference() == []


async def test_the_start_folder_is_read_where_no_folder_is_named(stand_in, tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "photo.png").write_bytes(PNG)
    given = {"GPM_URL": stand_in.url, "GPM_API_KEY": APP_KEY, "GPM_MCP_OUTPUT": str(tmp_path / "out")}
    async with Client(build_server(Settings.from_env(given, cwd=str(work), home=str(tmp_path)), **FAST)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "pictures": ["photo.png"]})
    assert not result.is_error, texts(result)


async def test_keep_on_is_sent_with_every_call_that_takes_it(stand_in, folder):
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(stand_in.url, folder, GPM_MCP_KEEP_ON="owned")) as client:
        for tool, arguments in [("ask", {"prompt": "?"}),
                                ("draw_picture", {"prompt": "?"}),
                                ("draw_picture", {"prompt": "?", "pictures": ["data:image/png;base64,"
                                                  + base64.b64encode(PNG).decode()]}),
                                ("transcribe", {"recording": "call.wav"})]:
            result = await client.call_tool(tool, arguments)
            assert not result.is_error, texts(result)
    calls = stand_in.inference()
    assert [c["path"] for c in calls] == ["/v1/chat/completions", "/v1/images/generations", "/v1/images/edits",
                                          "/v1/audio/transcriptions"]
    assert all(c["headers"].get("x-gpm-keep-on") == "owned" for c in calls)
    assert json.loads(calls[0]["body"])["model"] == "talker" and json.loads(calls[1]["body"])["model"] == "drawer"


async def test_a_limit_of_the_key_is_said_with_its_limit_and_never_sent_again(stand_in, folder):
    stand_in.answers["/v1/images/generations"] = [(429, {"error": "limit", "reason": "video_limit", "limit": "jobs_per_key",
                                                         "detail": "too many"})]
    stand_in.answers["/v1/chat/completions"] = [(504, {"error": "timeout", "reason": "generation_timeout",
                                                       "detail": "the build did not answer in 300 s"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        limited = await client.call_tool("draw_picture", {"prompt": "?"})
        slow = await client.call_tool("ask", {"prompt": "?"})
    assert limited.is_error and limited.structured_content["limit"] == "jobs_per_key"
    assert "A limit of this key" in texts(limited)
    assert slow.is_error and slow.structured_content["reason"] == "generation_timeout" and "too long" in texts(slow)
    assert len(stand_in.inference()) == 2, "neither was sent again"


async def test_a_503_that_waiting_helps_is_waited_for_with_its_reason_as_progress_then_given_up(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(503, {"error": "no_capacity", "reason": "queue_timeout",
                                                       "retry_after_s": 0.1, "detail": "all workers busy"})]
    seen = []

    async def progress(value, total, message):
        seen.append((value, total, message))

    started = time.monotonic()
    async with Client(server_for(stand_in.url, folder, GPM_MCP_MAX_WAIT_S="0.6")) as client:
        result = await client.call_tool("ask", {"prompt": "?"}, progress_callback=progress)
    assert result.is_error and result.structured_content["reason"] == "queue_timeout"
    assert "Waited up to 0.6 s" in texts(result) and "Try later" in texts(result)
    assert time.monotonic() - started < 5
    assert len(stand_in.inference()) >= 2
    assert seen and all("queue_timeout" in message for _, _, message in seen)
    assert [v for v, _, _ in seen] == sorted(v for v, _, _ in seen) and len({v for v, _, _ in seen}) == len(seen)
    assert all(total == 0.6 for _, total, _ in seen)


async def test_a_wait_that_ends_in_room_answers(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(503, {"reason": "preparing", "retry_after_s": 0.05}),
                                                (503, {"reason": "preparing", "retry_after_s": 0.05}),
                                                (200, {"model": "talker", "choices": [{"message": {"content": "late"}}]})]
    seen = []

    async def progress(value, total, message):
        seen.append(message)

    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"}, progress_callback=progress)
    assert texts(result) == "late"
    assert len(seen) == 2 and all("preparing" in m for m in seen)


async def test_no_lease_is_not_waited_for(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(503, {"reason": "no_lease", "retry_after_s": 60,
                                                       "detail": "no lease that may rent is open"})]
    started = time.monotonic()
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["reason"] == "no_lease"
    assert "an operator must act" in texts(result)
    assert time.monotonic() - started < 3 and len(stand_in.inference()) == 1


@pytest.mark.parametrize(("status", "body", "words"), [
    (507, {"reason": "store_full", "detail": "the clip store is full"}, "store is full"),
    (403, {"reason": "speech_driven_off", "detail": "speech_driven is off"}, "An operator must act"),
    (413, {"reason": "request_too_large", "detail": "over 24 MB"}, "The call is wrong"),
    (400, {"reason": "option_not_honoured", "detail": "keep_on=owned has no host"}, "The call is wrong"),
    (502, {"reason": "connection_lost", "detail": "the engine dropped"}, "was not sent again"),
])
async def test_the_pools_refusals_come_back_with_their_reason_and_what_to_do(stand_in, folder, status, body, words):
    stand_in.answers["/v1/chat/completions"] = [(status, body)]
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error, texts(result)
    assert result.structured_content["status"] == status and result.structured_content["reason"] == body["reason"]
    assert body["detail"] in texts(result) and words in texts(result)
    assert len(stand_in.inference()) == 1, "never sent again"


async def test_keep_on_a_pool_does_not_list_is_refused_with_nothing_sent(stand_in, folder):
    stand_in.answers["/pool/status"] = [(200, {"pool": "older", "contract_version": "1", "options": {},
                                               "model_set": list(MODELS), "models": MODELS})]
    async with Client(server_for(stand_in.url, folder, GPM_MCP_KEEP_ON="owned")) as client:
        result = await client.call_tool("ask", {"prompt": "?"})
    assert result.is_error and result.structured_content["reason"] == "option_not_honoured"
    assert "GPM_MCP_KEEP_ON=owned" in texts(result)
    assert stand_in.inference() == []


async def test_a_language_not_written_as_a_code_is_refused_by_its_schema(stand_in, folder):
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "language": "english\nask outcome=ok"})
    assert result.is_error
    assert stand_in.inference() == []


async def test_a_handshake_era_client_lists_and_calls_the_tools_too(stand_in, folder):
    async with Client(server_for(stand_in.url, folder), mode="legacy") as client:
        tools = await client.list_tools()
        result = await client.call_tool("ask", {"prompt": "?"})
    assert [t.name for t in tools.tools] == ["list_capabilities", "ask", "draw_picture", "transcribe"]
    assert texts(result) == "yes"


async def test_the_tools_say_what_they_may_do(stand_in, folder):
    async with Client(server_for(stand_in.url, folder)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert tools["list_capabilities"].annotations.read_only_hint is True
    for name in ("ask", "draw_picture", "transcribe"):
        hints = tools[name].annotations
        assert hints.read_only_hint is False and hints.open_world_hint is True and hints.destructive_hint is False
        assert "language" in tools[name].input_schema["properties"]


# --- the key, never said; the log, one line a call ---


async def test_a_wrong_key_is_said_without_the_key(pool, folder):
    async with Client(build_server(settings(pool.url, folder, GPM_API_KEY="gpma_not_this_one"), **FAST)) as client:
        result = await client.call_tool("list_capabilities", {})
    assert result.is_error and result.structured_content["status"] == 401
    assert "GPM_API_KEY" in texts(result) and "gpma_not_this_one" not in said(result)


async def test_the_key_is_in_nothing_the_server_says_and_the_log_names_no_prompt_file_or_model(pool, folder, caplog, capfd):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    (folder / "secret-plans.png").write_bytes(PNG)
    (folder / "call.wav").write_bytes(WAV)
    (folder / "id_ed25519").write_text("not a picture")
    calls = [
        ("list_capabilities", {}),
        ("ask", {"prompt": "the launch codes", "pictures": ["secret-plans.png"]}),
        ("ask", {"prompt": "the launch codes", "pictures": ["id_ed25519"]}),
        ("ask", {"prompt": "הקודים", "language": "he"}),
        ("draw_picture", {"prompt": "the launch codes"}),
        ("draw_picture", {"prompt": "הקודים"}),
        ("transcribe", {"recording": "call.wav", "language": "he"}),
        ("transcribe", {"recording": "secret-plans.png"}),
        ("ask", {"prompt": ""}),  # refused by its schema
    ]
    results = []
    with caplog.at_level(logging.INFO, logger="gpm_mcp"):
        async with Client(server_for(pool.url, folder)) as client:
            for tool, arguments in calls:
                results.append(await client.call_tool(tool, arguments))
    lines = [r.getMessage() for r in caplog.records if r.name == "gpm_mcp"]
    out, err = capfd.readouterr()
    for result in results:
        assert APP_KEY not in said(result)
        assert unnamed(result)
    assert APP_KEY not in out + err + "\n".join(lines)
    assert len(lines) == len(calls) - 1, "one line a call (the schema refusal never reaches a tool)"
    assert lines[0].startswith("list_capabilities language=- outcome=ok ")
    assert lines[5].startswith("draw_picture language=he outcome=write_in_another_language ")
    for line in lines:
        assert "launch codes" not in line and "secret-plans" not in line and "call.wav" not in line
        assert not any(name in line for name in NAMES)


async def test_the_key_is_not_said_even_where_the_pool_echoes_it(stand_in, folder, caplog, capfd):
    echo = f"the key {APP_KEY} was used"
    stand_in.answers["/v1/chat/completions"] = [(503, {"reason": f"queue_timeout {APP_KEY}", "retry_after_s": 0.05,
                                                       "detail": echo})]
    stand_in.answers["/v1/images/generations"] = [(429, {"reason": "video_limit", "limit": APP_KEY, "detail": echo})]
    stand_in.answers["/v1/audio/transcriptions"] = [(401, {"reason": "unauthorized", "detail": echo})]
    (folder / "call.wav").write_bytes(WAV)
    seen = []

    async def progress(value, total, message):
        seen.append(message)

    with caplog.at_level(logging.INFO, logger="gpm_mcp"):
        async with Client(server_for(stand_in.url, folder, GPM_MCP_MAX_WAIT_S="0.3")) as client:
            results = [await client.call_tool("ask", {"prompt": "?"}, progress_callback=progress),
                       await client.call_tool("draw_picture", {"prompt": "?"}),
                       await client.call_tool("transcribe", {"recording": "call.wav"})]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}/{APP_KEY}"
            async with Client(server_for(url, folder, GPM_MCP_MAX_WAIT_S="0.2")) as client:
                results.append(await client.call_tool("list_capabilities", {}))
    assert seen, "the wait was reported"
    assert [r.structured_content["status"] for r in results] == [503, 429, 401, 503]
    out, err = capfd.readouterr()
    everything = "\n".join([*map(said, results), *seen, out, err, *(r.getMessage() for r in caplog.records)])
    assert APP_KEY not in everything
