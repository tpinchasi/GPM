"""`gpm-agent init` and `gpm-agent serve`."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from . import platform as host_platform
from . import prerequisites, startup, whisper_cpp
from . import proxy as proxy_module
from .settings import (
    AUTO,
    DEFAULT_PATH,
    Settings,
    SettingsError,
    fingerprint,
    load,
    mint_agent_id,
    mint_key,
    save,
)


def _init(args: argparse.Namespace) -> int:
    path = Path(args.config).expanduser()
    if path.exists() and not args.rotate:
        print(f"{path} already exists. Use --rotate to mint a new key and keep the other settings.", file=sys.stderr)
        return 1
    absolute = str(path.absolute())
    machine = startup.Machine.this() if (args.start_at_login or args.prerequisites or args.rotate) else None
    if args.start_at_login:
        # Said before a key is minted, so a start at login that cannot be set up changes nothing.
        problem = startup.problem_with_adding(machine, absolute)
        if problem:
            print(problem, file=sys.stderr)
            return 1
    # A key rotated under an agent that starts with the machine: that agent is started again
    # below, to take the new key — the one running holds the old one until it is.
    restarts = bool(args.rotate and not args.start_at_login and path.exists() and startup.registered(machine, absolute))
    key = mint_key()
    if path.exists():
        settings = load(path)
        settings.key_hash = fingerprint(key)
        # An agent set up before it had an identity is given one now; one it has is kept (D214 (1)).
        settings.agent_id = settings.agent_id or mint_agent_id()
    else:
        settings = Settings(
            key_hash=fingerprint(key), agent_id=mint_agent_id(), host=args.host, port=args.port,
            engine=args.engine,
            engine_url=args.engine_url or DEFAULT_ENGINE_URL.get(args.engine, "http://127.0.0.1:11434"),
            heartbeat_file=args.heartbeat_file,
            # Where this engine's weights live — measured for free disk, and for an engine the
            # agent fetches for, where the fetch puts them and the engine is started from.
            models_path=args.models_path or DEFAULT_MODELS_PATH.get(args.engine, "~/.ollama/models"),
            restart_command=([args.restart_command] if args.restart_command else None),
            engine_env_file=args.engine_env_file,
            engine_binary=args.engine_binary,
            install_engines=args.install_engines,
            container_in_place=args.in_place,
        )
    rotated = path.exists()
    settings.check()
    save(settings, path)
    print(f"Agent key (shown once; only its hash is stored in {path}):\n\n  {key}\n")
    print("Give it to the pool as an environment variable on the pool's machine, and name that")
    print("variable in the host's `agent.bearer_env`.")
    if not (args.start_at_login or restarts):
        if rotated:
            # Its settings are read when it starts: one running now takes the old key until then.
            print("Then start `gpm-agent serve` again wherever it runs, so it takes the new key — or")
            print("`gpm-agent startup add`, which starts it with the machine from now on.")
        else:
            print("Then: gpm-agent serve — or `gpm-agent startup add`, to start it with the machine.")
    for name in settings.engine_names():
        engine = settings.for_engine(name)  # each engine's settings, the machine's beside them (D214 (1))
        if engine.install_engines:
            # Said now: the agent never stops a program it did not start, so the owner's own copy
            # would keep the port and every install would be refused.
            if engine.engine == AUTO:
                print("\nThis agent chooses its engine each time it starts — vLLM on Linux with an NVIDIA card of")
                print("compute capability 8.0 or higher, Ollama anywhere else — installs it and runs it on")
                print(f"{engine.engine_url}. If you run either yourself, quit it and remove it from login items first.")
            else:
                print(f"\nThis agent installs {engine.engine} and runs it on {engine.engine_url}. If you run")
                print(f"{engine.engine} yourself, quit it and remove it from login items first.")
        if (
            engine.engine == "whisper-cpp" and not engine.install_engines and not engine.engine_binary
            and shutil.which(whisper_cpp.PROGRAM) is None
        ):
            # Not a refusal: the owner may install it next. Said now rather than on the first pass.
            print(f"\nNote: {whisper_cpp.PROGRAM} is not on this PATH. Install whisper.cpp, or set")
            print(f"engine_binary in {path} to its program, before the pool asks this machine to serve.")
    # D154: what only the owner can install, then the agent starting with the machine — last, so
    # it starts with what was just installed. Either not done makes the whole of `init` fail, so
    # a script running it learns that something is still to do.
    outcome = 0
    if args.prerequisites:
        print()
        outcome |= prerequisites.run_for(machine, settings, admin=args.admin)
    if args.start_at_login:
        print()
        outcome |= startup.add(machine, absolute, admin=args.admin, listen=(settings.host, settings.port))
    elif restarts:
        print()
        outcome |= startup.restart(machine, absolute)
    return 1 if outcome else 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .app import create_app

    if args.log_file:
        # First, so that settings that will not load say so where the owner will look.
        startup.send_output_to(args.log_file)
    settings = load(args.config)
    if host_platform.elevated():
        # Said, not refused: an owner may mean it. But what it makes then belongs to the
        # Administrators group, and the same user, not elevated, may not read it afterwards.
        logging.getLogger("gpm_agent").warning(
            "this agent runs with administrator rights. Run it as yourself, not elevated: what it "
            "installs and writes now may not be readable by your own account later"
        )
    # Beside the settings, owner-only: the pins this agent set, so it can release them later — one
    # file per engine, `<settings>.state.<engine>.json`, named beside this one, which an earlier
    # agent kept for its one engine and is carried into that engine's on first start (D214 (5)).
    state_path = Path(args.config).expanduser().with_suffix(".state.json")
    uvicorn.run(
        create_app(settings, state_path=state_path),
        host=settings.host,
        port=settings.port,
        log_level=args.log_level,
        ssl_certfile=settings.tls_certfile,
        ssl_keyfile=settings.tls_keyfile,
    )
    return 0


#: Where each engine keeps its models when nobody says otherwise.
DEFAULT_MODELS_PATH = {
    "ollama": "~/.ollama/models", "vllm": "~/gpm-models", "whisper-cpp": whisper_cpp.DEFAULT_MODELS_PATH,
    "onnx": "~/gpm-onnx-models", "container": "~/gpm-container-models", "pytorch": "~/gpm-pytorch-models",
}

#: Where each engine answers when nobody says otherwise. whisper.cpp's server is started by the
#: agent on the port named here — the pool's default for that engine, not the server's own 8080.
DEFAULT_ENGINE_URL = {"whisper-cpp": "http://127.0.0.1:8178", "onnx": "http://127.0.0.1:8190",
                      "container": "http://127.0.0.1:8191", "pytorch": "http://127.0.0.1:8192"}


#: The launcher's verbs (`vllm_launch.run_verb`), each with what it does.
LAUNCHER_VERBS = {
    # Run by the machine's own restart script, never over the agent's protocol (D97); by the agent
    # that runs vLLM itself (D159), as a program of its own.
    "vllm-start": "start vLLM for the models on disk here, stopping what ran before",
    # Started by `vllm-start` alone, which hands it the plan on its input (D155).
    "vllm-in-turn": "(started by vllm-start) start a card's further models one after another",
    # Run by the agent that runs vLLM itself (D159), as a program of its own.
    "vllm-stop": "stop what vllm-start last started here",
    # Run by the pool's restart script on a machine it rents with several cards (D190), never over
    # the agent's protocol: one Ollama server per card behind the router, or the one server.
    "ollama-start": "start Ollama here — a server per card behind the router where the cards allow — stopping what ran before",
    "ollama-stop": "stop what ollama-start last started here",
}


def _proxy(args: Any) -> int:
    proxy_module.serve(args.upstreams, host=args.host, port=args.port, engine=args.engine)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpm-agent", description="The GPM host agent.")
    parser.add_argument("-c", "--config", default=DEFAULT_PATH)
    verbs = parser.add_subparsers(dest="verb", required=True)

    init = verbs.add_parser("init", help="mint the agent key and write this machine's settings")
    init.add_argument("--host", default="127.0.0.1")
    init.add_argument("--port", type=int, default=8095)
    init.add_argument("--engine", default="ollama",
                      help="which engine this machine runs; `auto` lets the agent choose vLLM or Ollama "
                           "from the machine (with --install-engines)")
    init.add_argument("--engine-url", default=None,
                      help="where the engine answers; the engine's usual address if unset")
    init.add_argument("--models-path", default=None,
                      help="where the engine's models live; the engine's usual place if unset")
    init.add_argument("--heartbeat-file", default=None, help="the dead-man timer's file, where the pool created this host")
    init.add_argument("--restart-command", default=None, help="how the engine is restarted here (a program to run)")
    init.add_argument("--engine-env-file", default=None, help="where the engine's start-up environment is written")
    init.add_argument("--engine-binary", default=None,
                      help="the engine's program, for an engine this agent starts (whisper-cpp) and does not "
                           "install; PATH if unset")
    init.add_argument("--install-engines", action="store_true",
                      help="let this agent install the engine, run it, and switch its version when the "
                           "pool asks (only the machine's owner can allow this)")
    init.add_argument("--in-place", action="store_true",
                      help="this machine is a container build's image (engine container): fetch the build's "
                           "weights, never run Docker — set by the pool on a machine it rents (D208)")
    init.add_argument("--rotate", action="store_true", help="mint a new key, keep everything else")
    # D154: set up once, by the machine's owner, at a terminal.
    init.add_argument("--start-at-login", action="store_true",
                      help="start this agent with the machine, as you (`gpm-agent startup` undoes it)")
    init.add_argument("--prerequisites", action="store_true",
                      help="install what the engine needs from the system's package manager (ffmpeg, a compiler)")
    init.add_argument("--admin", action="store_true",
                      help="on Linux, use sudo for lingering and packages (asks for the password); else print the commands")
    init.set_defaults(run=_init)

    serve = verbs.add_parser("serve", help="answer the pool")
    serve.add_argument("--log-level", default="warning")
    serve.add_argument("--log-file", default=None,
                       help="append output to this file (a start at login on Windows, where nothing else keeps it)")
    serve.set_defaults(run=_serve)

    # A separate process from the agent, carrying inference traffic and nothing else (D96).
    # It ships here because this archive is already on every host the pool creates; it is not
    # the agent, and the agent is still never on the request path.
    proxy = verbs.add_parser(
        "proxy", help="one endpoint in front of several engine processes on this machine"
    )
    proxy_module.add_arguments(proxy)
    proxy.set_defaults(run=_proxy)

    # D154: the owner's own verbs for an agent already set up — never reachable from the pool.
    startup.add_verbs(verbs)
    prerequisites.add_verbs(verbs)

    # The launcher's verbs. Their arguments are the launcher's own, read by it: this module is
    # what `gpm-agent serve` runs too, and the agent that answers the pool never imports the
    # launcher, which starts processes (D63) — it is imported only once one of these is chosen.
    for verb, about in LAUNCHER_VERBS.items():
        launcher = verbs.add_parser(verb, help=about, add_help=False)
        launcher.set_defaults(launcher_verb=verb)

    args, rest = parser.parse_known_args(argv)
    if getattr(args, "launcher_verb", None) is not None:
        if args.launcher_verb.startswith("ollama-"):
            from . import ollama_cards

            return ollama_cards.run_verb(args.launcher_verb, rest)
        from . import vllm_launch

        return vllm_launch.run_verb(args.launcher_verb, rest)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    try:
        return args.run(args)
    except SettingsError as problem:
        print(f"gpm-agent: {problem}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
