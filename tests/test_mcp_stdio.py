"""gpm-mcp as an MCP client starts it (S28 §1, §8, §11): a child process spoken to over its stdin and
stdout. Nothing on stdout but protocol messages; it exits when its input closes; a 2026-07-28
client and a handshake-era client both list and call its tools; a key of another role, or plain
http off this machine, stops it at start — and the key is in nothing it writes."""

import json
import os
import subprocess
import sys

import pytest
from fakes.counting_pool import counting_pool
from mcp import Client, StdioServerParameters

KEY = "gpma_stdio_test"


@pytest.fixture
def stand_in():
    with counting_pool() as fake:
        yield fake


def child_env(url, tmp_path, **extra):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "GPM_URL": url, "GPM_API_KEY": KEY,
            "GPM_MCP_FOLDERS": str(work), "GPM_MCP_OUTPUT": str(tmp_path / "out"), "GPM_MCP_MAX_WAIT_S": "1",
            **({"SYSTEMROOT": os.environ["SYSTEMROOT"]} if "SYSTEMROOT" in os.environ else {}), **extra}


def start(env):
    return subprocess.Popen([sys.executable, "-m", "gpm_mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)


def test_nothing_but_protocol_messages_on_stdout_and_it_exits_when_its_input_closes(stand_in, tmp_path):
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_capabilities", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "ask", "arguments": {"prompt": "the launch codes"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "ask", "arguments": {"prompt": "?", "pictures": ["/etc/hosts"]}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
    ]
    child = start(child_env(stand_in.url, tmp_path))
    lines = []
    answers = {}
    for message in messages:
        child.stdin.write(json.dumps(message).encode() + b"\n")
        child.stdin.flush()
        if "id" not in message:
            continue
        while message["id"] not in answers:  # each answered before the next is sent, as a client would wait
            line = child.stdout.readline().decode()
            assert line, child.stderr.read().decode()
            lines.append(line)
            said = json.loads(line)  # every line one JSON-RPC message, nothing else
            assert said["jsonrpc"] == "2.0"
            if "id" in said:
                answers[said["id"]] = said
    child.stdin.close()  # the client goes: the server ends
    rest, err = child.stdout.read(), child.stderr.read()
    assert child.wait(timeout=30) == 0, err.decode()
    assert rest == b"", "nothing after the last answer"
    out = "".join(lines).encode()
    assert answers[1]["result"]["serverInfo"]["name"] == "gpm-mcp"
    assert [t["name"] for t in answers[2]["result"]["tools"]] == ["list_capabilities", "ask", "draw_picture", "transcribe"]
    assert [c["tool"] for c in answers[3]["result"]["structuredContent"]["capabilities"]] == [
        "ask", "ask", "draw_picture", "draw_picture", "transcribe"]
    assert answers[4]["result"]["content"][0]["text"] == "yes"
    assert answers[5]["result"]["isError"] is True
    assert answers[5]["result"]["structuredContent"]["reason"] == "outside_folders"
    # mcp 2.3.0 answers an unknown tool as a tool error, not a JSON-RPC error
    assert answers[6]["result"]["isError"] is True and "Unknown tool" in answers[6]["result"]["content"][0]["text"]
    assert KEY not in out.decode() and KEY not in err.decode()
    logged = [line for line in err.decode().splitlines() if " gpm-mcp " in line]
    assert len(logged) == 3, err.decode()
    assert not any("launch codes" in line or "/etc/hosts" in line for line in logged)
    assert all(a["headers"]["authorization"] == f"Bearer {KEY}" for a in stand_in.asked)


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_a_current_client_and_a_handshake_era_client_both_list_and_call_the_tools(stand_in, tmp_path, mode):
    errors = tmp_path / "stderr.txt"
    params = StdioServerParameters(command=sys.executable, args=["-m", "gpm_mcp"],
                                   env=child_env(stand_in.url, tmp_path))
    with errors.open("w") as errlog:
        from mcp.client.stdio import stdio_client

        async with Client(stdio_client(params, errlog=errlog), mode=mode) as client:
            tools = await client.list_tools()
            asked = await client.call_tool("ask", {"prompt": "?"})
            drawn = await client.call_tool("draw_picture", {"prompt": "a lighthouse"})
    assert [t.name for t in tools.tools] == ["list_capabilities", "ask", "draw_picture", "transcribe"]
    assert asked.content[0].text == "yes" and not asked.is_error
    assert [b.type for b in drawn.content] == ["text", "image", "resource_link"]
    assert KEY not in errors.read_text()


@pytest.mark.parametrize("env, says", [
    ({"GPM_API_KEY": "gpmx_testadmin"}, "the admin key"),
    ({"GPM_API_KEY": "gpmp_testprov"}, "a provisioning key"),
    ({"GPM_API_KEY": "gpmg_testagent"}, "an agent's key"),
    ({"GPM_URL": "http://pool.example:8100"}, "unencrypted"),
    ({"GPM_API_KEY": ""}, "no key"),
])
def test_a_wrong_key_or_address_stops_it_at_start_naming_why_never_the_key(tmp_path, env, says):
    child = start(child_env("http://127.0.0.1:9", tmp_path, **env))
    out, err = child.communicate(b"", timeout=30)
    assert child.returncode == 2
    assert out == b"", "nothing on stdout but protocol messages"
    assert says in err.decode()
    for value in env.values():
        if value.startswith("gpm"):
            assert value not in err.decode()


def test_it_says_its_version_and_takes_no_arguments(tmp_path):
    import tomllib

    from gpm_mcp import __version__

    with open(os.path.join(os.path.dirname(__file__), "..", "mcp-server", "pyproject.toml"), "rb") as project:
        declared = tomllib.load(project)["project"]["version"]
    version = subprocess.run([sys.executable, "-m", "gpm_mcp", "--version"], capture_output=True, timeout=30)
    assert version.returncode == 0 and version.stdout.decode().strip() == f"gpm-mcp {__version__}" == f"gpm-mcp {declared}"
    other = subprocess.run([sys.executable, "-m", "gpm_mcp", "--http"], capture_output=True, timeout=30)
    assert other.returncode == 2 and b"takes no arguments" in other.stderr


async def test_a_workloads_key_is_taken_and_a_retired_model_setting_is_said_never_read(stand_in, tmp_path):
    errors = tmp_path / "stderr.txt"
    env = child_env(stand_in.url, tmp_path, GPM_API_KEY="gpmw_stdio_test", GPM_MCP_MODEL_ASK="some-model")
    params = StdioServerParameters(command=sys.executable, args=["-m", "gpm_mcp"], env=env)
    with errors.open("w") as errlog:
        from mcp.client.stdio import stdio_client

        async with Client(stdio_client(params, errlog=errlog)) as client:
            asked = await client.call_tool("ask", {"prompt": "?"})
    assert not asked.is_error
    logged = errors.read_text()
    assert "GPM_MCP_MODEL_ASK is no longer read" in logged and "some-model" not in logged
    assert "gpmw_stdio_test" not in logged
    assert stand_in.asked[-1]["headers"]["authorization"] == "Bearer gpmw_stdio_test"
