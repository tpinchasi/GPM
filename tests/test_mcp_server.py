"""gpm-mcp (S28 stage 1): the pool's abilities as MCP tools, driven by the official MCP SDK's own
in-process client against a real router over real sockets — fake engines, a fake hosted API, no
GPU and no account. What the pool answers comes back as content and facts; what it refuses comes
back as a tool error with its reason; what the server refuses of its own is refused with the pool
asked nothing; and the key is never in anything it says."""

import base64
import json
import logging
import os
import re
import socket
import stat
import time

import pytest
from fakes.counting_pool import PNG, counting_pool
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_mcp.server import build_server
from gpm_mcp.settings import Settings
from mcp import Client

WHISPER_TAG = "owner/whisper-test"
CATALOG = {
    "chat": {"variants": [{"tag": "chat:7b"}]},
    "vision": {"variants": [{"tag": "vision:7b", "inputs": ["image"]}]},
    "listener": {"variants": [{"tag": WHISPER_TAG, "engine": "vllm", "serves": ["transcribe"]}]},
    "picture": {"variants": [{"tag": "provider-picture", "engine": "openai-api", "serves": ["image"],
                              "price": {"per_image": 0.04, "per_image_in": 0.01}}]},
}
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


@pytest.fixture
def pool(monkeypatch, provider):
    """Chat and a picture reader on a Mac, speech to text on a GPU machine, pictures from a hosted API."""
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    with pool_harness(
        [EngineSpec(id="mac", resident={"chat:7b", "vision:7b"}),
         EngineSpec(id="gpu", resident={WHISPER_TAG}, engine="vllm")],
        model_set=list(CATALOG), catalog=CATALOG,
        pool_settings={"models_per_host": "declared",
                       "bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}},
        host_overrides={"mac": {"models": ["chat", "vision"]}, "gpu": {"models": ["listener"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
    ) as running:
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


# --- each tool's call and answer ---


async def test_list_models_names_the_pools_models_and_whether_a_machine_is_ready(pool, folder):
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_ASK="chat")) as client:
        result = await client.call_tool("list_models", {})
    assert not result.is_error, texts(result)
    facts = result.structured_content
    assert facts["models"] == list(CATALOG)
    assert facts["hosts_ready"] >= 2 and facts["contract_version"] == "1"
    assert facts["defaults"] == {"ask": "chat", "draw_picture": None, "transcribe": None}
    assert "chat, vision, listener, picture" in texts(result)


async def test_ask_sends_the_question_to_the_model_and_answers_with_its_words_and_facts(pool, folder):
    async with Client(server_for(pool.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "hello there", "model": "chat", "system": "be brief",
                                                "max_tokens": 50, "temperature": 0.2})
    assert not result.is_error, texts(result)
    assert texts(result) == "echo:hello there"
    assert result.structured_content["model"] == "chat:7b"
    path, body, _ = [e for e in pool.engines["mac"].fake.received if e[0] == "/v1/chat/completions"][-1]
    sent = json.loads(body)
    assert sent["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"}]
    assert sent["max_tokens"] == 50 and sent["temperature"] == 0.2


async def test_ask_with_a_picture_sends_it_inside_the_request_to_a_build_that_reads_pictures(pool, folder):
    (folder / "photo.png").write_bytes(PNG)
    async with Client(server_for(pool.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "what is this?", "model": "vision",
                                                "pictures": ["photo.png"]})
    assert not result.is_error, texts(result)
    _, body, _ = [e for e in pool.engines["mac"].fake.received if e[0] == "/v1/chat/completions"][-1]
    content = json.loads(body)["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()


async def test_a_default_model_from_the_settings_is_used_where_none_is_named(pool, folder):
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_ASK="chat")) as client:
        named = await client.call_tool("ask", {"prompt": "hi"})
    async with Client(server_for(pool.url, folder)) as client:
        unnamed = await client.call_tool("ask", {"prompt": "hi"})
    assert texts(named) == "echo:hi"
    assert unnamed.is_error and unnamed.structured_content["reason"] == "no_model"
    assert "GPM_MCP_MODEL_ASK" in texts(unnamed) and "list_models" in texts(unnamed)


async def test_a_picture_drawn_is_written_once_to_a_new_file_and_shown_inline_below_the_bound(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_PICTURE="picture")) as client:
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
    # Never overwritten: the second picture has a name of its own.
    assert second.structured_content["files"][0] != written and os.path.exists(written)
    # The bound is each file's: two pictures, each under it, are both shown though together they pass it.
    assert second.structured_content["inline"] == [True, True]
    assert [b.type for b in second.content] == ["text", "image", "resource_link", "image", "resource_link"]
    out = folder.parent / "out"
    assert stat.S_IMODE(out.stat().st_mode) == 0o700, "the output folder is made owner-only"
    assert stat.S_IMODE(os.stat(written).st_mode) == 0o600
    assert re.fullmatch(r"picture-\d{8}-\d{6}-\d+\.png", os.path.basename(written))


async def test_a_picture_over_the_bound_is_given_by_path_alone_and_inline_pictures_can_be_turned_off(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(BIG_PNG).decode()
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_PICTURE="picture")) as client:
        big = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_PICTURE="picture",
                                 GPM_MCP_INLINE_PICTURE_KB="0")) as client:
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
        result = await client.call_tool("draw_picture", {"prompt": "add a boat", "model": "picture",
                                                         "pictures": [str(folder / "a.png"), data], "mask": "a.png"})
    assert not result.is_error, texts(result)
    sent = pool.hosted.seen[-1]
    assert sent["path"] == "/v1/images/edits"
    assert [p["image_url"] for p in sent["body"]["images"]] == [
        "data:image/png;base64," + base64.b64encode(PNG).decode(), data]
    assert sent["body"]["mask"]["image_url"].startswith("data:image/png;base64,")


async def test_a_picture_drawn_can_be_edited_from_the_output_folder(pool, folder):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_PICTURE="picture")) as client:
        drawn = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
        edited = await client.call_tool("draw_picture", {"prompt": "add a boat",
                                                         "pictures": drawn.structured_content["files"]})
    assert not edited.is_error, texts(edited)
    assert pool.hosted.seen[-1]["path"] == "/v1/images/edits"


async def test_a_recording_is_read_here_and_its_transcript_returned(pool, folder):
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(pool.url, folder, GPM_MCP_MODEL_TRANSCRIBE="listener")) as client:
        result = await client.call_tool("transcribe", {"recording": "call.wav", "language": "he"})
    assert not result.is_error, texts(result)
    assert texts(result) == f"heard {len(WAV)} bytes"
    path, fields = pool.engines["gpu"].fake.received[-1]
    assert path == "/v1/audio/transcriptions" and fields["language"] == "he"
    assert fields["file"] == {"filename": "recording.wav", "data": WAV}, "its kind, never the person's file name"


# --- the pool's refusals, as tool errors ---


async def test_a_model_sent_to_the_wrong_tool_is_refused_with_the_pools_reason(pool, folder):
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(pool.url, folder)) as client:
        wrong_kind = await client.call_tool("transcribe", {"recording": "call.wav", "model": "chat"})
        unknown = await client.call_tool("ask", {"prompt": "hi", "model": "no-such-model"})
    assert wrong_kind.is_error and wrong_kind.structured_content["reason"] == "kind_not_served"
    assert wrong_kind.structured_content["status"] == 400 and "list_models" in texts(wrong_kind)
    assert unknown.is_error and unknown.structured_content == {
        "status": 404, "reason": "model_not_in_pool", "detail": unknown.structured_content["detail"]}


async def test_a_wrong_key_is_said_without_the_key(pool, folder):
    async with Client(build_server(settings(pool.url, folder, GPM_API_KEY="gpma_not_this_one"), **FAST)) as client:
        result = await client.call_tool("list_models", {})
    assert result.is_error and result.structured_content["status"] == 401
    assert "GPM_API_KEY" in texts(result) and "gpma_not_this_one" not in said(result)


# --- what the server refuses of its own, with the pool asked nothing ---


@pytest.fixture
def stand_in():
    with counting_pool() as fake:
        yield fake


async def test_files_outside_the_folders_of_the_wrong_kind_or_too_large_are_refused_with_nothing_sent(stand_in, folder, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "photo.png").write_bytes(PNG)
    (folder / "away.png").symlink_to(outside / "photo.png")      # a link out of a named folder
    (folder / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real one\n")
    (folder / "big.png").write_bytes(PNG + bytes(2 * 1024 * 1024))
    (folder / "call.wav").write_bytes(b"#!/bin/sh\necho not audio\n")
    cases = [
        ("ask", {"prompt": "?", "model": "m", "pictures": [str(outside / "photo.png")]}, "outside_folders"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["away.png"]}, "outside_folders"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["../elsewhere/photo.png"]}, "outside_folders"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["id_ed25519"]}, "not_a_picture"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["missing.png"]}, "no_such_file"),
        ("ask", {"prompt": "?", "model": "m", "pictures": [str(folder)]}, "not_a_file"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["big.png"]}, "file_too_large"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["data:image/png;base64,bm90IGEgcGljdHVyZQ=="]}, "not_a_picture"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["data:image/png;base64,***"]}, "bad_data_address"),
        ("draw_picture", {"prompt": "?", "model": "m", "pictures": ["id_ed25519"]}, "not_a_picture"),
        ("draw_picture", {"prompt": "?", "model": "m", "mask": "away.png"}, "mask_without_pictures"),
        ("transcribe", {"recording": "call.wav", "model": "m"}, "not_a_recording"),
        ("transcribe", {"recording": "id_ed25519", "model": "m"}, "not_a_recording"),
        ("transcribe", {"recording": "data:audio/wav;base64,UklGRg==", "model": "m"}, "not_a_path"),
        ("ask", {"prompt": "?", "model": "m", "pictures": ["photo\x00.png"]}, "unreadable"),
        ("ask", {"prompt": "?", "model": "m", "pictures": [str(tmp_path / "out" / "notes.png")]}, "outside_folders"),
        ("ask", {"prompt": "?", "model": "m", "pictures": [str(tmp_path / "out" / "picture-20261211-153012-1.png.lnk")]},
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
    assert stand_in.asked == [], "the pool was asked nothing"


@pytest.mark.parametrize("where", ["root", "home"])
async def test_the_root_or_home_folder_is_never_read_as_the_start_folder(stand_in, tmp_path, where):
    home = tmp_path / "home"
    home.mkdir()
    (home / "photo.png").write_bytes(PNG)
    cwd = "/" if where == "root" else str(home)
    given = {"GPM_URL": stand_in.url, "GPM_API_KEY": APP_KEY, "GPM_MCP_OUTPUT": str(tmp_path / "out")}
    server = build_server(Settings.from_env(given, cwd=cwd, home=str(home)), **FAST)
    async with Client(server) as client:
        relative = await client.call_tool("ask", {"prompt": "?", "model": "m", "pictures": ["photo.png"]})
        whole = await client.call_tool("ask", {"prompt": "?", "model": "m", "pictures": [str(home / "photo.png")]})
    for result in (relative, whole):
        assert result.is_error and result.structured_content["reason"] == "outside_folders"
        assert "GPM_MCP_FOLDERS" in texts(result) and ("root" if where == "root" else "home folder") in texts(result)
    assert stand_in.asked == []


async def test_the_start_folder_is_read_where_no_folder_is_named(stand_in, tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "photo.png").write_bytes(PNG)
    given = {"GPM_URL": stand_in.url, "GPM_API_KEY": APP_KEY, "GPM_MCP_OUTPUT": str(tmp_path / "out")}
    async with Client(build_server(Settings.from_env(given, cwd=str(work), home=str(tmp_path)), **FAST)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat", "pictures": ["photo.png"]})
    assert not result.is_error, texts(result)


async def test_keep_on_is_sent_with_every_call_that_takes_it(stand_in, folder):
    (folder / "call.wav").write_bytes(WAV)
    async with Client(server_for(stand_in.url, folder, GPM_MCP_KEEP_ON="owned")) as client:
        for tool, arguments in [("ask", {"prompt": "?", "model": "chat"}),
                                ("draw_picture", {"prompt": "?", "model": "p"}),
                                ("draw_picture", {"prompt": "?", "model": "p", "pictures": ["data:image/png;base64,"
                                                  + base64.b64encode(PNG).decode()]}),
                                ("transcribe", {"recording": "call.wav", "model": "w"})]:
            result = await client.call_tool(tool, arguments)
            assert not result.is_error, texts(result)
    calls = stand_in.inference()
    assert [c["path"] for c in calls] == ["/v1/chat/completions", "/v1/images/generations", "/v1/images/edits",
                                          "/v1/audio/transcriptions"]
    assert all(c["headers"].get("x-gpm-keep-on") == "owned" for c in calls)


async def test_a_limit_of_the_key_is_said_with_its_limit_and_never_sent_again(stand_in, folder):
    stand_in.answers["/v1/images/generations"] = [(429, {"error": "limit", "reason": "video_limit", "limit": "jobs_per_key",
                                                         "detail": "too many"})]
    stand_in.answers["/v1/chat/completions"] = [(504, {"error": "timeout", "reason": "generation_timeout",
                                                       "detail": "the build did not answer in 300 s"})]
    async with Client(server_for(stand_in.url, folder)) as client:
        limited = await client.call_tool("draw_picture", {"prompt": "?", "model": "p"})
        slow = await client.call_tool("ask", {"prompt": "?", "model": "chat"})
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
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"}, progress_callback=progress)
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
                                                (200, {"model": "chat", "choices": [{"message": {"content": "late"}}]})]
    seen = []

    async def progress(value, total, message):
        seen.append(message)

    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"}, progress_callback=progress)
    assert texts(result) == "late"
    assert len(seen) == 2 and all("preparing" in m for m in seen)


async def test_no_lease_is_not_waited_for(stand_in, folder):
    stand_in.answers["/v1/chat/completions"] = [(503, {"reason": "no_lease", "retry_after_s": 60,
                                                       "detail": "no lease that may rent is open"})]
    started = time.monotonic()
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"})
    assert result.is_error and result.structured_content["reason"] == "no_lease"
    assert "an operator must act" in texts(result)
    assert time.monotonic() - started < 3 and len(stand_in.inference()) == 1


async def test_a_pool_that_does_not_answer_is_named_by_its_address(folder):
    with socket.socket() as probe:              # held, never listening: no other test can take the port
        probe.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        async with Client(server_for(url, folder, GPM_MCP_MAX_WAIT_S="0.3")) as client:
            result = await client.call_tool("list_models", {})
    assert result.is_error and result.structured_content["reason"] == "pool_unreachable"
    assert url in texts(result)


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
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"})
    assert result.is_error, texts(result)
    assert result.structured_content["status"] == status and result.structured_content["reason"] == body["reason"]
    assert body["detail"] in texts(result) and words in texts(result)
    assert len(stand_in.inference()) == 1, "never sent again"


async def test_keep_on_a_pool_does_not_list_is_refused_with_nothing_sent(stand_in, folder):
    stand_in.answers["/pool/status"] = [(200, {"pool": "older", "contract_version": "1", "options": {}})]
    async with Client(server_for(stand_in.url, folder, GPM_MCP_KEEP_ON="owned")) as client:
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"})
    assert result.is_error and result.structured_content["reason"] == "option_not_honoured"
    assert "GPM_MCP_KEEP_ON=owned" in texts(result)
    assert stand_in.inference() == []


async def test_a_model_name_with_a_line_break_is_refused_by_its_schema(stand_in, folder):
    async with Client(server_for(stand_in.url, folder)) as client:
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat\nask model=x outcome=ok"})
    assert result.is_error
    assert stand_in.asked == []


async def test_a_handshake_era_client_lists_and_calls_the_tools_too(stand_in, folder):
    async with Client(server_for(stand_in.url, folder), mode="legacy") as client:
        tools = await client.list_tools()
        result = await client.call_tool("ask", {"prompt": "?", "model": "chat"})
    assert [t.name for t in tools.tools] == ["list_models", "ask", "draw_picture", "transcribe"]
    assert texts(result) == "yes"


async def test_the_tools_say_what_they_may_do(stand_in, folder):
    async with Client(server_for(stand_in.url, folder)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert tools["list_models"].annotations.read_only_hint is True
    for name in ("ask", "draw_picture", "transcribe"):
        hints = tools[name].annotations
        assert hints.read_only_hint is False and hints.open_world_hint is True and hints.destructive_hint is False


# --- the key, never said; the log, one line a call ---


async def test_the_key_is_in_nothing_the_server_says_and_the_log_names_no_prompt_or_file(pool, folder, caplog, capfd):
    pool.hosted.picture_b64 = base64.b64encode(PNG).decode()
    (folder / "secret-plans.png").write_bytes(PNG)
    (folder / "call.wav").write_bytes(WAV)
    (folder / "id_ed25519").write_text("not a picture")
    calls = [
        ("list_models", {}),
        ("ask", {"prompt": "the launch codes", "model": "vision", "pictures": ["secret-plans.png"]}),
        ("ask", {"prompt": "the launch codes", "model": "no-such-model"}),
        ("ask", {"prompt": "the launch codes", "model": "chat", "pictures": ["id_ed25519"]}),
        ("ask", {"prompt": "the launch codes"}),
        ("draw_picture", {"prompt": "the launch codes", "model": "picture"}),
        ("draw_picture", {"prompt": "the launch codes", "model": "chat"}),
        ("transcribe", {"recording": "call.wav", "model": "listener"}),
        ("transcribe", {"recording": "secret-plans.png", "model": "listener"}),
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
    assert APP_KEY not in out + err + "\n".join(lines)
    assert len(lines) == len(calls) - 1, "one line a call (the schema refusal never reaches a tool)"
    assert lines[0].startswith("list_models model=- outcome=ok ")
    assert lines[2].startswith("ask model=no-such-model outcome=model_not_in_pool ")
    for line in lines:
        assert "launch codes" not in line and "secret-plans" not in line and "call.wav" not in line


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
            results = [await client.call_tool("ask", {"prompt": "?", "model": "chat"}, progress_callback=progress),
                       await client.call_tool("draw_picture", {"prompt": "?", "model": "p"}),
                       await client.call_tool("transcribe", {"recording": "call.wav", "model": "w"})]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}/{APP_KEY}"
            async with Client(server_for(url, folder, GPM_MCP_MAX_WAIT_S="0.2")) as client:
                results.append(await client.call_tool("list_models", {}))
    assert seen, "the wait was reported"
    assert [r.structured_content["status"] for r in results] == [503, 429, 401, 503]
    out, err = capfd.readouterr()
    everything = "\n".join([*map(said, results), *seen, out, err, *(r.getMessage() for r in caplog.records)])
    assert APP_KEY not in everything
