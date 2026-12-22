# gpm-mcp

An [MCP](https://modelcontextprotocol.io) server that gives an agent — a coding assistant in a
terminal, a desktop chat client, an agent framework — a **GPM pool's** abilities as tools: ask a
question, show pictures, draw or edit a picture, transcribe a recording — on the models the pool's
operator chose for each, never naming one.

It is an app of the pool like any other: it knows **one URL and one key** (an app key or a
workload's), and reaches the pool only through the client SDK (`gpm-client`) and the app contract.
It never holds the admin key, so it can never reach the control API, and it spends only what its
key may spend.

The MCP client starts it as a child process and speaks to it over **stdin and stdout only**. It
opens no listener of any kind: nothing else on the machine or the network can reach it.

## Install

The package is attached to each [GitHub release](https://github.com/tpinchasi/GPM/releases), not
published on PyPI. It needs `gpm-client` 0.24 or later, from the same release, and Python 3.11 or
later. Install both wheels into a virtual environment of its own:

```sh
python3 -m venv ~/.local/share/gpm-mcp
~/.local/share/gpm-mcp/bin/pip install \
  https://github.com/tpinchasi/GPM/releases/download/<tag>/gpm_client-<version>-py3-none-any.whl \
  https://github.com/tpinchasi/GPM/releases/download/<tag>/gpm_mcp-<version>-py3-none-any.whl
~/.local/share/gpm-mcp/bin/gpm-mcp --version
```

Inside a clone of the repository, `uv sync --all-packages` installs it with the rest; the command
is then `uv run gpm-mcp`.

## The key: it decides what the server can do

The key decides which models the server may use, and the pool's operator which of them is best for
each operation — so the key decides the tools. Either:

- **a named app key for this installation** (`gpm app create my-laptop-agent`, D193), for the
  shared pool: its requests are counted under its own name, its daily counts are its own, and it
  can be revoked alone; or
- **a workload's key** (`gpmw_`): the workload's own models, and its own best model per operation.

The server refuses, at start, a key of any other role — the admin key (`gpmx_`), a provisioning key
(`gpmp_`), an agent's key (`gpmg_`) — naming the role and never the key. It refuses a plain
`http://` address that is not this machine: the key would cross the network unencrypted.

Give it the key either way:

- `GPM_API_KEY`, the key itself, from the environment; or
- `GPM_API_KEY_FILE`, the path of a file holding it, readable by its owner alone (`chmod 600`) —
  so the key need not sit in a client's settings file in the clear.

The key is never logged, and never in a result, an error or a progress message.

## Registering it

**Claude Code**, for one project: a `.mcp.json` at the project's root. Claude Code expands
`${VAR}` in it, so the file holds no key and is safe to commit:

```json
{
  "mcpServers": {
    "gpm": {
      "command": "/Users/me/.local/share/gpm-mcp/bin/gpm-mcp",
      "env": {
        "GPM_URL": "https://pool.example.com",
        "GPM_API_KEY": "${GPM_API_KEY}"
      }
    }
  }
}
```

Or for every project, with the key in a file: `claude mcp add --scope user --env
GPM_URL=https://pool.example.com --env GPM_API_KEY_FILE=/Users/me/.config/gpm/mcp-key --transport
stdio gpm -- /Users/me/.local/share/gpm-mcp/bin/gpm-mcp`.

**Claude Desktop**: an entry in `claude_desktop_config.json` (on macOS in
`~/Library/Application Support/Claude/`), read when it starts; name the key's file, not the key:

```json
{
  "mcpServers": {
    "gpm": {
      "command": "/Users/me/.local/share/gpm-mcp/bin/gpm-mcp",
      "env": {
        "GPM_URL": "https://pool.example.com",
        "GPM_API_KEY_FILE": "/Users/me/.config/gpm/mcp-key",
        "GPM_MCP_FOLDERS": "/Users/me/Pictures/for-the-agent"
      }
    }
  }
}
```

Claude Desktop may start a server in the file system's root, which is never read unless named: set
`GPM_MCP_FOLDERS` there.

## The tools

| Tool | What it does |
|---|---|
| `list_capabilities` | What can be done here — ask a question, ask about pictures, draw or edit a picture, transcribe a recording — in which languages, and whether each is ready now |
| `ask` | A question, with pictures to look at where given |
| `draw_picture` | A picture from words; given one to four pictures (and a mask), an edit of them |
| `transcribe` | A recording turned into text |

**No tool takes a model, and none names one.** The pool's operator chooses the best model for each
operation, and per language where it matters (`pool.best` in the pool's file, or the workload's);
each tool runs on that choice, within the key's models. A tool whose operation the operator chose
no model for is not offered at all. The choice is read when the server starts: restart it to see a
change.

**Language.** Each tool takes `language`, an ISO 639-1 code (`en`, `he`, …), which the agent should
pass when it knows it: the pool may keep a model of its own for a language. Left out, the server
reads it from the text's script (Hebrew, Arabic, Cyrillic, Greek, Japanese, Chinese, Korean and a
few more); Latin text uses the default. Where the operator's model takes prompts in one language
only — a picture model prompted in English, say — a prompt in another is refused with "write the
prompt in English", and the agent translates it. A recording's language is never guessed; given,
it is sent with the recording.

`list_capabilities` is marked read-only; the others may reach a hosted API or a machine the pool
rents, and say so. These are hints: the client's own permission prompts are what keep a person in
the loop. Speech and video jobs are the next stage of this server (S28).

## Files in, files out

- **In**: a picture or a recording is named by **its path on this machine**; the server reads it
  and sends it inside the request, as the pool requires. The agent's model never sees its bytes —
  a recording reaches it only as its transcript. The pool may still send the request on, to a hosted
  API or a rented machine, as it may any app's; set `GPM_MCP_KEEP_ON` to keep the tools' requests
  on the operator's own machines.
- **Only from the folders named** in `GPM_MCP_FOLDERS`, and the pictures the server itself wrote to
  the output folder (to edit one it drew). Unset, the folder the client started the server in — unless that is the root or the home folder itself, never read
  unless named. A link is followed only to a file inside one of them. A relative path is read from
  the first folder.
- **Held to its kind by its first bytes** before anything is sent: a picture is PNG, JPEG or WebP;
  a recording WAV, FLAC, MP3, Ogg, WebM or MP4 audio. A file that is not what the tool expects is
  refused with the pool never asked — so a key file named as a "picture" is never sent.
- A picture may also be given as a small `data:` address.
- **Out**: every picture drawn is written to the output folder (`~/gpm-output` unless set; the
  folder itself made owner-only where the server makes it), each file owner-only, under a new name each time (`picture-20261211-153012-1.png`); nothing is ever
  overwritten. The result gives its path, as text and as a `file://` link, and the picture itself
  inline where its file is at most `GPM_MCP_INLINE_PICTURE_KB` (so the agent's model can see what it
  drew; the client scales what it shows). Set that to `0` to send no picture inline.

## When the pool is busy

The pool's refusals come back as tool errors the agent's model can act on, with the pool's reason
and words (`structuredContent`: `status`, `reason`, `detail`, and `limit` or `retry_after_s` where
the pool said them). A `503` that waiting can help — the pool busy, a machine starting — is waited
for, as the SDK waits, but at most `GPM_MCP_MAX_WAIT_S` (600 s), each wait's reason sent to the client
as progress; then a tool error naming the last reason. `503 no_lease` and `no_allowed_source` are
not waited for: an operator must act. A `504` is never sent again. A `422 content_refused` — the provider's safety system refused the
prompt or a picture — is never sent again either: the tool error tells the model to change the prompt or
the pictures, not to try it as it is or on another model, with the refusal's `stage` and `categories`.

## Settings

| Variable | Default | What it is |
|---|---|---|
| `GPM_URL` | `http://127.0.0.1:8080` | The pool's address (its root, or its `/v1` address) |
| `GPM_API_KEY` / `GPM_API_KEY_FILE` | — | The key (an app key or a workload's), or an owner-only file holding it; one of them |
| `GPM_MCP_FOLDERS` | the start folder | Folders inputs are read from, separated as `PATH` is |
| `GPM_MCP_OUTPUT` | `~/gpm-output` | Where pictures are written; never the root, the home folder or a folder holding it |
| `GPM_MCP_MAX_FILE_MB` | `24` | The most of a file read into memory; the pool holds its own bound |
| `GPM_MCP_INLINE_PICTURE_KB` | `1024` | The largest picture file also returned inline; `0`: none |
| `GPM_MCP_MAX_WAIT_S` | `600` | The longest a call waits for room in the pool |
| `GPM_MCP_KEEP_ON` | — | `owned` or `no_hosted`: sent as `X-GPM-Keep-On` with every call |

No setting names a model. `GPM_MCP_MODEL_ASK`, `GPM_MCP_MODEL_PICTURE` and
`GPM_MCP_MODEL_TRANSCRIBE` (0.1.0) are no longer read: one still set is said once on stderr.

A setting the server cannot use stops it at start with one line on stderr naming the setting.

## Its log

Stderr, one line a call: the tool, the request's language, the outcome's reason and the seconds
taken. Never the key, a prompt, a transcript, a file's name or its contents, or a model's name.
Stdout carries protocol messages and nothing else.

## Versions

`gpm-mcp` 0.2.0 is built on the official MCP Python SDK, `mcp` 2.3 or later within 2.x, and speaks
every protocol revision it serves over stdio: the stateless 2026-07-28, and the handshake revisions
2024-11-05 to 2025-11-25 for clients that still use them. It reports its version in its server
information. It needs `gpm-client` 0.24 or later, and a pool that says what its models do
(gpm-server 0.139.0 or later; against an older one it offers `list_capabilities` alone).
