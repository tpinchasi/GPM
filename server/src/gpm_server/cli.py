"""The `pool` command.

`gpm serve` starts both halves — the router in this process, the supervisor in its own — and
each can also be run alone, because they share only a database (docs/spec/supervisor.md §1).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any, Optional

from . import tls
from .config import ConfigError, load_config

#: How long the router waits before starting a supervisor that stopped again: five seconds, then
#: twice as long after each stop in a row, up to five minutes. One that ran ten minutes is taken
#: to have recovered, and the next stop waits five seconds again.
RESTART_FIRST_S = 5.0
RESTART_MOST_S = 300.0
RESTART_RESET_AFTER_S = 600.0


class SupervisorChild:
    """The supervisor as a program of its own, beside the router, and started again when it stops.

    It runs this interpreter and this import path, so a Python whose path was set as it ran starts
    one that can import the pool (`pool_command`). What it says goes where this process's own
    output does — or, with none to share (under `pythonw`, or a service), to `gpm-supervisor.log`
    beside the pool's database, where its last words are read back when it stops.

    A supervisor that stops on its own is started again, ever less often: routing carries on
    without it, but nothing is probed, recovered, rented or released until it is back — and a
    stop on a quick restart of the pool, or one cause put right, should not need an operator."""

    def __init__(self, config: Any, config_path: str, log_level: str, startup_flags: tuple[str, ...] = ()) -> None:
        self.config, self.config_path, self.log_level = config, config_path, log_level
        #: The TLS flags `gpm serve` was given (paths, never a secret), passed on so the supervisor
        #: serves the control API with the same; the environment it inherits.
        self.startup_flags = startup_flags
        self.child: Optional[subprocess.Popen] = None
        self.restarts = 0
        self._stopping = threading.Event()
        #: Held while a child is started and while stop() reads which one to stop, so a restart
        #: that was about to happen as the router stopped cannot start one nobody stops.
        self._spawning = threading.Lock()
        self._log_path: Optional[pathlib.Path] = None
        self._thread = threading.Thread(target=self._keep, name="gpm:supervisor-child", daemon=True)

    def start(self) -> "SupervisorChild":
        self.child = self._spawn()
        self._thread.start()
        return self

    def _spawn(self) -> subprocess.Popen:
        from .processes import has_console, pool_command, windowless

        output: dict[str, Any] = {}
        if not has_console():
            self._log_path = pathlib.Path(self.config.request_log).expanduser().resolve().parent / "gpm-supervisor.log"
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            output = {"stdout": open(self._log_path, "ab"), "stderr": subprocess.STDOUT}
        try:
            return subprocess.Popen(
                pool_command("supervise", "-c", self.config_path, "--log-level", self.log_level,
                             *self.startup_flags, "--exit-with", str(os.getpid())),
                stdin=subprocess.DEVNULL, **output, **windowless(),
            )
        finally:
            if output:
                output["stdout"].close()

    def _keep(self) -> None:
        delay = RESTART_FIRST_S
        log = logging.getLogger("gpm")
        while True:
            child = self.child
            started = time.monotonic()
            code = child.wait() if child is not None else None
            if self._stopping.is_set():
                return
            if time.monotonic() - started >= RESTART_RESET_AFTER_S:
                delay = RESTART_FIRST_S
            log.error(
                "the supervisor exited (code %s). Routing continues on the last published host table; "
                "nothing will be rented, recovered or released until it is back. Starting it again in %.0fs.%s",
                code, delay, _last_words(self._log_path),
            )
            if self._stopping.wait(delay):
                return
            delay = min(delay * 2, RESTART_MOST_S)
            with self._spawning:
                if self._stopping.is_set():
                    return
                try:
                    self.child = self._spawn()
                    self.restarts += 1
                except OSError as exc:
                    log.error("the supervisor could not be started again: %s", exc)
                    self.child = None

    def stop(self, timeout: float = 10.0) -> None:
        """Stop it for good — the router is going — and never start it again."""
        with self._spawning:
            self._stopping.set()
            child = self.child
        if child is None or child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            child.kill()


def _supervisor_child(config: Any, config_path: str, log_level: str,
                      startup_flags: tuple[str, ...] = ()) -> SupervisorChild:
    return SupervisorChild(config, config_path, log_level, startup_flags).start()


def _last_words(log_path: Optional[pathlib.Path], lines: int = 20) -> str:
    """The end of what a stopped supervisor wrote to its own log, to say with its exit."""
    if log_path is None:
        return ""
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 16384))
            tail = handle.read().decode("utf-8", "replace").splitlines()[-lines:]
    except OSError:
        return f" Its output is in {log_path}."
    return f" Its last words, from {log_path}:\n" + "\n".join(tail) if tail else f" It wrote nothing to {log_path}."


def listener_options(config: Any) -> dict[str, Any]:
    """How the router's listener is served. With a client CA configured (D117) it asks every
    client for a certificate — optional at the handshake, verified against the CA — and hands the
    one it verified to the application, which checks it names the workload."""
    from .tls import path, read_password

    options: dict[str, Any] = {
        "host": config.listen.host, "port": config.listen.port,
        "ssl_certfile": path(config.listen.tls_certfile), "ssl_keyfile": path(config.listen.tls_keyfile),
        "ssl_keyfile_password": read_password(config.listen.tls_keyfile_password_file),
    }
    if config.listen.client_ca_certfile:
        import ssl

        from .router.peer import peer_certificate_protocol

        options |= {"ssl_ca_certs": config.listen.client_ca_certfile, "ssl_cert_reqs": ssl.CERT_OPTIONAL,
                    "http": peer_certificate_protocol()}
    return options


def _startup_tls(args: argparse.Namespace) -> "tls.StartupTLS":
    """The certificates given at startup (flag, then environment), laid over the file from now on."""
    startup = tls.resolve(args, os.environ)
    tls.set_startup(startup)
    return startup


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .router.app import create_app

    startup = _startup_tls(args)
    config = load_config(args.config)
    # Both certificates are checked here, before anything is bound or the supervisor started:
    # one that cannot serve is said once, in words, rather than by a supervisor started again
    # and again.
    tls.check_config(config, ("listen",) if args.router_only else tls.SECTIONS)
    from .processes import warn_if_elevated

    warn_if_elevated("pool's router")
    child: Optional[SupervisorChild] = None
    if not args.router_only:
        child = _supervisor_child(config, args.config, args.log_level, startup.flags)

    def serve() -> None:
        app = create_app(config, config_path=args.config)
        uvicorn.run(app, **listener_options(config), log_level=args.log_level)

    if child is None:
        serve()
        return 0
    return _run_then_stop(serve, child.stop)


class _Terminated(BaseException):
    """SIGTERM, raised where it arrived so that what runs after it can run."""


def _run_then_stop(run: Any, stop: Any) -> int:
    """Run `run`, then `stop` — the supervisor — however `run` ends, SIGTERM included.

    uvicorn takes SIGTERM while it serves, shuts down, puts back the handler it found and raises
    the signal again. Python's default handler then ended the process on the spot, `finally` and
    all, and the supervisor it started ran on alone, holding the pool's lock, until someone found
    it. A handler of our own is the one put back: it raises, `stop` runs, and the process then
    ends by SIGTERM as before — so a service manager reads a stop, not a failure."""
    import signal

    def leave(signum: int, frame: Any) -> None:
        raise _Terminated()

    try:
        signal.signal(signal.SIGTERM, leave)
    except (ValueError, OSError):  # not the main thread (a test's server), or no such signal
        pass
    terminated = False
    try:
        run()
    except _Terminated:
        terminated = True
    finally:
        stop()
    if terminated:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.raise_signal(signal.SIGTERM)
    return 0


async def _exit_with(pid: int, task: "asyncio.Task[Any]", every_s: float = 2.0) -> None:
    """Cancel the supervisor once the `gpm serve` that started it is gone.

    A router killed outright (SIGKILL, the OOM killer, a closed terminal's whole group) runs no
    `finally`, and nothing else would stop its supervisor. On POSIX an orphan is handed to
    another parent, so a parent id that is no longer `pid` says it. Windows keeps the first
    parent's id, and may give it to another process: there a handle to the router is opened
    once, at the start, and asked whether that process — not that number — still runs."""
    alive = _parent_watch(pid)
    while True:
        await asyncio.sleep(every_s)
        if not alive():
            logging.getLogger("gpm").error(
                "the pool's router (pid %s) is gone; the supervisor it started stops too.", pid)
            task.cancel()
            return


def _parent_watch(pid: int) -> Any:
    """A check, made once, of whether the process `pid` named at the start still runs."""
    if os.name != "nt":
        return lambda: _parent_alive(pid)
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    # SYNCHRONIZE: held for the supervisor's life, so the id cannot be given to another process
    # while it is watched.
    handle = kernel32.OpenProcess(0x00100000, False, pid)
    if not handle:
        return lambda: False
    return lambda: kernel32.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT: still running


def _parent_alive(pid: int) -> bool:
    """POSIX: is `pid` still this process's parent?"""
    return os.getppid() == pid


def _supervise(args: argparse.Namespace) -> int:
    from .db import SupervisorBusy
    from .state import open_database
    from .supervisor import run
    from .supervisor.renting import ConnectionNameReused
    from .supervisor.service import ProviderCredentialMissing

    _startup_tls(args)
    config = load_config(args.config)
    # A supervisor `gpm serve` started was checked there: its warnings are not said twice.
    tls.check_config(config, ("control",), warn=not getattr(args, "exit_with", 0))
    from .processes import warn_if_elevated

    warn_if_elevated("pool's supervisor")
    database = open_database(config)

    async def supervised() -> None:
        # SIGTERM is how `gpm serve` (and any service manager) stops us. Left to Python's
        # default it ends the process without running a single `finally` — and the lock,
        # tunnels and clients would all be left behind. Turned into a cancellation, the
        # ordinary shutdown path runs instead.
        import signal

        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, lambda: task.cancel() if task else None)
            except NotImplementedError:
                # Windows' event loop takes no signal handlers. Nothing is lost there: the router
                # stops this process outright (TerminateProcess), and Ctrl-C still raises
                # KeyboardInterrupt, which ends `asyncio.run` with its cleanup.
                break
        watch = None
        if getattr(args, "exit_with", 0) and task is not None:
            watch = asyncio.ensure_future(_exit_with(args.exit_with, task))
        try:
            await run(config, database, config_path=args.config)
        finally:
            if watch is not None:
                watch.cancel()

    try:
        asyncio.run(supervised())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    except SupervisorBusy as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except ProviderCredentialMissing as exc:
        print(str(exc), file=sys.stderr)
        return 4
    except ConnectionNameReused as exc:
        print(str(exc), file=sys.stderr)
        return 4
    finally:
        database.close()
    return 0


def _forwarder(args: argparse.Namespace) -> int:
    """Keep the pool's SSH forwards up, apart from the supervisor (D110)."""
    import signal
    from pathlib import Path

    from .db import SupervisorBusy
    from .forwarder import Forwarder
    from .state import open_database

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    _startup_tls(args)
    config = load_config(args.config)
    if not config.forwarder.enabled:
        print("this pool's forwarder is off (forwarder.enabled); the supervisor keeps its own forwards",
              file=sys.stderr)
        return 2
    database = open_database(config)
    forwarder = Forwarder(
        database, config.pool.name, config.forwarder.on_restart,
        Path(config.request_log).expanduser().resolve().parent,
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: forwarder.stop())
    try:
        forwarder.run()
    except SupervisorBusy as exc:
        print(str(exc).replace("supervisor", "forwarder"), file=sys.stderr)
        return 3
    finally:
        database.close()
    return 0


def _pool_address(parser: argparse.ArgumentParser) -> None:
    """Where a command reaches the pool, and the CA its certificate is trusted by."""
    parser.add_argument("--url", default=None)
    parser.add_argument("--ca-file", default=None, metavar="PATH",
                        help="the CA certificates (PEM) the pool's certificate is checked against, in place "
                             "of the system's; or GPM_CA_FILE")


def _verify(args: argparse.Namespace) -> Any:
    """How the pool's certificate is checked: against `--ca-file` or GPM_CA_FILE where one is
    given, else the system's authorities. Never not at all."""
    path = getattr(args, "ca_file", None) or os.environ.get("GPM_CA_FILE")
    if not path:
        return True
    import ssl

    try:
        return ssl.create_default_context(cafile=os.path.expanduser(path))
    except (OSError, ssl.SSLError) as exc:
        raise ConfigError(f"the CA file {path} cannot be read as PEM certificates: {exc}") from exc


def _control(args: argparse.Namespace, method: str, path: str, body: Optional[dict] = None) -> int:
    """Every control verb is the same call with the admin key. Nothing is console-only, and
    nothing here is CLI-only either."""
    import httpx

    key = os.environ.get("GPM_ADMIN_KEY")
    if not key:
        print("GPM_ADMIN_KEY is not set", file=sys.stderr)
        return 2
    url = getattr(args, "url", None) or os.environ.get("GPM_CONTROL_URL", "http://127.0.0.1:8081")
    try:
        response = httpx.request(
            method,
            f"{url}{path}",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=120.0,
            verify=_verify(args),
        )
    except httpx.HTTPError as exc:
        print(f"could not reach the control API at {url}: {exc}", file=sys.stderr)
        return 1
    try:
        printed = json.dumps(response.json(), indent=2)
    except ValueError:
        printed = response.text
    print(printed, file=sys.stdout if response.status_code < 400 else sys.stderr)
    return 0 if response.status_code < 400 else 1


def _key(args: argparse.Namespace) -> int:
    from .config import load_config
    from .keys import KeyStore

    _startup_tls(args)
    config = load_config(args.config)
    path = config.auth.app_keys_file if args.role == "app" else config.auth.admin_keys_file
    if not path:
        print(
            f"configuration has no auth.{args.role}_keys_file to write to", file=sys.stderr
        )
        return 2
    store = KeyStore(path)

    if args.action == "create":
        key, record = store.create(args.role, label=args.label)
        print(f"{record.key_id}  {record.role}")
        print(key)
        print("\nThis is the only time the key is shown: only its hash is stored.", file=sys.stderr)
        return 0
    if args.action == "list":
        for record in store.load():
            print(f"{record.key_id}  {record.role}  {record.label or ''}")
        return 0
    if args.action == "revoke":
        return 0 if store.revoke(args.key_id) else 1
    return 2


def _lease(args: argparse.Namespace) -> int:
    if args.action == "open":
        return _control(
            args,
            "POST",
            "/pool/leases",
            {
                "workers": args.workers if args.workers is not None else 1,
                "max_hours": args.max_hours if args.max_hours is not None else 4.0,
                "max_spend": args.max_spend,
                "allow_rent": args.allow_rent,
                "max_all_in_hourly": args.max_all_in_hourly,
            },
        )
    if args.action == "close":
        return _control(args, "DELETE", f"/pool/leases/{args.lease_id}")
    if args.action in ("tighten", "extend"):
        # One call either way: the pool decides which it is by comparing with the lease, and
        # only a raise needs --confirm.
        body = {k: v for k, v in (
            ("max_spend", args.max_spend), ("max_hours", args.max_hours), ("workers", args.workers),
        ) if v is not None}
        return _control(args, "PATCH", f"/pool/leases/{args.lease_id}", {**body, "confirm": args.confirm})
    return _control(args, "GET", "/pool/leases")


def _balance(args: argparse.Namespace) -> int:
    """What is left in each provider account (D188): list, ask the providers now, type one, clear it."""
    if args.action == "list":
        return _control(args, "GET", "/pool/balances")
    if args.action == "read":
        return _control(args, "POST", "/pool/balances/read", {"account": args.account} if args.account else {})
    kind, _, ident = (args.account or "").partition(":")
    if kind not in ("hosted", "rented") or not ident:
        print("name the account as hosted:<host id> or rented:<connection>", file=sys.stderr)
        return 2
    path = f"/pool/balances/{kind}/{ident}"
    if args.action == "clear":
        return _control(args, "DELETE", path)
    if args.usd is None:
        print("set: give the dollars left with --usd", file=sys.stderr)
        return 2
    return _control(args, "PUT", path, {"usd": args.usd})


def _control_json(args: argparse.Namespace, method: str, path: str, body: Optional[dict] = None) -> tuple[int, Any]:
    """The control call, answered as data rather than printed — for commands that say more than
    the JSON does."""
    import httpx

    key = os.environ.get("GPM_ADMIN_KEY")
    if not key:
        return 0, {"error": "no_admin_key", "detail": "GPM_ADMIN_KEY is not set"}
    url = getattr(args, "url", None) or os.environ.get("GPM_CONTROL_URL", "http://127.0.0.1:8081")
    try:
        response = httpx.request(method, f"{url}{path}", headers={"Authorization": f"Bearer {key}"},
                                 json=body, timeout=120.0, verify=_verify(args))
    except httpx.HTTPError as exc:
        return 0, {"error": "unreachable", "detail": f"could not reach the control API at {url}: {exc}"}
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"error": "not_json", "detail": response.text}


def _say_plan(plan: dict) -> None:
    models = plan.get("models") or []
    builds = plan.get("builds") or {}

    def named(model: str, build: Optional[str]) -> str:
        # A model nothing is rented for (reserved workers, hosted APIs alone) has no build here.
        return f"{model} ({build})" if build else model

    def at_once(target: dict) -> str:
        latency = target.get("latency_s")
        longest = target.get("max_run_s")
        return (f"{target['parallel']} at once" + (f", {latency:g}s p95" if latency else "")
                + (f", a run ended past {longest:g}s" if longest is not None else ""))

    if len(models) > 1:
        print(f"workload {plan['name']}, for {plan['hours']:g}h:")
        for target in models:
            print(f"  {named(target['model'], builds.get(target['model']))}: {at_once(target)}")
    else:
        # What was asked for, not what is rented: a workload on reserved workers rents 0 at once.
        target = models[0] if models else plan
        print(f"workload {plan['name']}: {named(plan['model'], plan.get('build'))}, {at_once(target)}, "
              f"for {plan['hours']:g}h")
    if len(models) > 1 and "groups" in plan:
        for name, option in (plan.get("placements") or {}).items():
            priced = f"{option['hosts']} host(s), ${option['expected']:.2f} expected" if not option.get("refused") \
                else f"not possible: {option['refused']}"
            print(f"  {name}: {priced}")
        for group in plan["groups"]:
            first = group["first_host"]
            split = ", ".join(f"{m} {group['caps'][m]}" for m in group["models"]) if group["caps"] else \
                f"{group['workers_per_host']} at once"
            print(f"  {' + '.join(group['models'])}: {group['hosts_at_start']} host(s), {split} each; "
                  f"{first['kind'].replace('_', '-')} {first['hardware']} at ${first['hourly']:.3f}/h")
        for reason in plan.get("reasons", []):
            print(f"  {reason}")
        print(f"  budget: ${plan['max_spend']:.2f}" + (" (derived)" if plan["budget_derived"] else ""))
    elif "hosts_at_start" in plan:
        first = plan["first_host"]
        if first is not None:
            measured = "measured" if plan["workers_measured"] else "not measured yet"
            print(f"  starts on {plan['hosts_at_start']} host(s) at {plan['workers_per_host']} at once each ({measured})")
            print(f"  first host: {first['kind'].replace('_', '-')} {first['hardware']} on {first['machine']} "
                  f"at ${first['hourly']:.3f}/h; ready in about {plan['minutes_to_serve']:.0f} min")
        for reason in plan.get("reasons", []):
            print(f"  {reason}")
        if first is not None:
            print(f"  budget: ${plan['max_spend']:.2f}" + (" (derived)" if plan["budget_derived"] else ""))
    if plan.get("refused"):
        print(f"  refused: {plan['refused']}")


def _say_connection(connection: dict) -> None:
    print("\nWhat the application owner configures — the key is shown this once:")
    print(f"  base_url: {connection['base_url']}")
    print(f"  api_key:  {connection['api_key']}")
    if connection.get("tls"):
        print("  (the pool's certificate must be trusted by the client: a public one, or its CA file)")
    print("  Any OpenAI-compatible client takes these two; the pool's own SDK too.", file=sys.stderr)


class _ForTheLastModel(argparse.Action):
    """`--latency`, kept with how many `--model`s came before it, so one left out for a model that only
    makes clips (D394) leaves the others' where they were typed."""

    def __call__(self, parser: Any, namespace: argparse.Namespace, values: Any, option_string: Optional[str] = None) -> None:
        said = [*(getattr(namespace, self.dest) or []), (len(namespace.model or []), values)]
        setattr(namespace, self.dest, said)


def _latency_of_each(said: list[tuple[int, float]], models: int) -> Optional[list[Optional[float]]]:
    """Each model's latency, None where none was given (the pool refuses it where one is needed): one
    for each, in the models' order; or fewer, each for the `--model` before it. None where they fit
    neither way."""
    if len(said) == models:
        return [latency for _, latency in said]
    each: list[Optional[float]] = [None] * models
    for after, latency in said:
        if not 1 <= after <= models or each[after - 1] is not None:
            return None
        each[after - 1] = latency
    return each


def _hosted_policy(args: argparse.Namespace) -> Optional[dict]:
    """`bursts` from the --hosted-… and --rent-… flags (D165), or None where none was given."""
    bursts: dict = {}
    budget = {k: v for k, v in (("per_request", args.hosted_per_request), ("per_day", args.hosted_per_day),
                                ("per_month", args.hosted_per_month)) if v is not None}
    if budget or args.hosted_after is not None:
        bursts["hosted"] = {"budget": budget}
        if args.hosted_after is not None:
            bursts["hosted"]["after_s"] = args.hosted_after
    budget = {k: v for k, v in (("per_day", args.rent_per_day), ("per_month", args.rent_per_month)) if v is not None}
    if budget or args.rent_after is not None or args.rent_max_hosts is not None:
        bursts["rented"] = {"budget": budget}
        if args.rent_max_hosts is not None:
            bursts["rented"]["max_hosts"] = args.rent_max_hosts
        if args.rent_after is not None:
            bursts["rented"]["after_min"] = args.rent_after
    return bursts or None


def _serve_examples() -> dict:
    from .serving_plan import EXAMPLES

    return EXAMPLES


def _read_serve(source: str) -> dict:
    """A serving plan from a file, or `-` for standard input; refused in words if it is not JSON."""
    text = sys.stdin.read() if source == "-" else pathlib.Path(source).read_text()
    try:
        serve = json.loads(text)
    except ValueError as exc:
        raise SystemExit(f"--serve: not JSON ({exc})") from None
    if not isinstance(serve, dict):
        raise SystemExit("--serve: a serving plan is a JSON object")
    return serve


def _say_serving(serving: dict) -> None:
    """The plan check's readback (§14.6): the plan in words, its timeline, what can change it,
    the most it can spend and its warnings."""
    print("\n  serving plan:")
    for line in serving.get("readback", []):
        print(f"    {line}")
    phases = serving.get("timeline") or []
    if phases:
        print(f"  timeline ({serving.get('tz', 'UTC')}):")
        for phase in phases:
            minutes = phase.get("minutes")
            took = (f", about {minutes['median']:g} min (90%: {minutes['p90']:g}"
                    + ("" if minutes.get("measured") else ", estimated") + ")") if minutes else ""
            workers = f", {phase['workers']} worker(s)" if phase.get("workers") else ""
            print(f"    {phase['from']}–{phase['to']}  {phase['phase']}: {phase['said']}{workers}{took}, "
                  f"${phase['hourly_usd']:.2f}/h")
    for condition in serving.get("conditions", []):
        print(f"  if {condition['condition']}: {condition['effect']}")
    most = serving.get("most_it_can_spend")
    if most:
        print(f"  most it can spend: {most['said']}")
    for warning in serving.get("warnings", []):
        print(f"  warning: {warning}")
    if serving.get("providers"):
        print(f"  hosted APIs serving its models (for providers): {', '.join(serving['providers'])}")


def _workload(args: argparse.Namespace) -> int:
    name = args.name
    if getattr(args, "serve_example", None):
        print(json.dumps(_serve_examples()[args.serve_example], indent=2))
        return 0
    serve = _read_serve(args.serve) if getattr(args, "serve", None) else None
    if args.action == "policy":
        if not name:
            print("name the workload", file=sys.stderr)
            return 2
        if serve is not None:
            # A plan replaces the whole plan (§14.6), bursts included.
            return _control(args, "POST", f"/pool/workloads/{name}/policy", {"serve": serve})
        given = _hosted_policy(args) or {}
        if not given and not args.no_hosted and not args.no_rented:
            print("give --hosted-per-day/--hosted-per-month (and --hosted-after, --hosted-per-request), "
                  "--rent-max-hosts with --rent-per-day/--rent-per-month (and --rent-after), "
                  "--no-hosted or --no-rented", file=sys.stderr)
            return 2
        # The policy sent replaces the one it has: a burst the flags do not name is kept as it is.
        status, current = _control_json(args, "GET", f"/pool/workloads/{name}")
        if status != 200:
            print(current.get("detail") or json.dumps(current), file=sys.stderr)
            return 1
        bursts = {**((current.get("workload") or {}).get("policy") or {}), **given}
        for kind, dropped in (("hosted", args.no_hosted), ("rented", args.no_rented)):
            if dropped:
                bursts.pop(kind, None)
        return _control(args, "POST", f"/pool/workloads/{name}/policy", {"bursts": bursts})
    if args.action in ("plan", "create"):
        models, parallels = args.model or [], args.parallel or []
        latencies = _latency_of_each(args.latency or [], len(models))
        if not name or not models or args.hours is None or latencies is None or len(models) != len(parallels):
            print("give a name, --hours, and for each model --model, --latency and --parallel "
                  "(repeat the three for several models; leave --latency out for a model that only makes clips)",
                  file=sys.stderr)
            return 2
        # Each model's longest run (D314), in step with --model where given at all: every model
        # names its own, `unlimited` for one that has none.
        longest: list[Any] = [None] * len(models)
        if args.max_run:
            if len(args.max_run) != len(models):
                print("give --max-run once for each --model, in the same order — `unlimited` for a model "
                      "with no limit — or not at all", file=sys.stderr)
                return 2
            from . import run_limits

            try:
                longest = [run_limits.parse(said, f"--max-run for {model}") for model, said in zip(models, args.max_run, strict=True)]
            except ValueError as bad:
                print(str(bad), file=sys.stderr)
                return 2
        body = {"name": name, "hours": args.hours, "max_spend": args.max_spend, "profile": args.profile,
                "kind": args.kind, "placement": args.placement}
        bursts = _hosted_policy(args)
        if bursts is not None and serve is not None:
            print("give --serve or the --hosted-…/--rent-… flags, not both: the flags are shorthand for a plan's "
                  "when_full", file=sys.stderr)
            return 2
        if bursts is not None:
            body["bursts"] = bursts
        if serve is not None:
            body["serve"] = serve
        targets = [{"model": m, "latency_s": lat, "parallel": par, **({"max_run_s": most} if most is not None else {})}
                   for m, lat, par, most in zip(models, latencies, parallels, longest, strict=True)]
        if len(models) == 1:
            body.update(targets[0])
        else:
            body["models"] = targets
        status, answer = _control_json(args, "POST", "/pool/workloads/plan", body)
        if status != 200:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        plan = answer["plan"]
        if args.json:
            # Creating prints one document, the creation's answer (its plan included), at the end.
            if args.action == "plan" or plan.get("refused"):
                print(json.dumps(answer, indent=2))
        else:
            _say_plan(plan)
            if plan.get("serving"):
                _say_serving(plan["serving"])
        if args.action == "plan" or plan.get("refused"):
            return 0 if not plan.get("refused") else 1
        confirm = args.confirm_max_spend
        if plan["budget_derived"] and confirm is None:
            if not sys.stdin.isatty():
                print(f"no budget was typed: re-run with --confirm-max-spend {plan['max_spend']:.2f} to accept "
                      "the derived one, or give --max-spend", file=sys.stderr)
                return 1
            typed = input(f"type the budget again to confirm (${plan['max_spend']:.2f}): ").strip().lstrip("$")
            try:
                confirm = float(typed)
            except ValueError:
                print("not confirmed; nothing was created", file=sys.stderr)
                return 1
        status, answer = _control_json(args, "POST", "/pool/workloads", {**body, "confirm_max_spend": confirm})
        if status != 201:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(answer, indent=2))
            return 0
        print(f"\ncreated: lease {answer['workload']['lease']['lease_id']}, up to ${answer['workload']['lease']['max_spend']:.2f}")
        _say_connection(answer["connection"])
        return 0
    if args.action == "list":
        return _control(args, "GET", "/pool/workloads")
    if not name:
        print("name the workload", file=sys.stderr)
        return 2
    if args.action == "show":
        if args.json:
            return _control(args, "GET", f"/pool/workloads/{name}")
        status, answer = _control_json(args, "GET", f"/pool/workloads/{name}")
        if status != 200:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        # The Now line on standard error: standard output stays the workload as JSON, as before.
        now = (answer.get("workload") or {}).get("now") or {}
        if now.get("said"):
            print(f"Now: {now['said']}", file=sys.stderr)
        print(json.dumps(answer, indent=2))
        return 0
    if args.action == "end":
        return _control(args, "POST", f"/pool/workloads/{name}/end")
    if args.action == "extend":
        body = {k: v for k, v in (("hours", args.hours), ("max_spend", args.max_spend), ("confirm", args.confirm),
                                  ("confirm_hours", args.confirm_hours)) if v is not None}
        return _control(args, "POST", f"/pool/workloads/{name}/extend", body)
    if args.action == "rotate-key":
        status, answer = _control_json(args, "POST", f"/pool/workloads/{name}/keys")
        if status != 200:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        _say_connection(answer["connection"])
        print(f"  the old key keeps working for {answer['old_keys_valid_minutes']:g} more minutes", file=sys.stderr)
        return 0
    return 2


def _provisioner(args: argparse.Namespace) -> int:
    if args.action == "create":
        if not args.name or not args.models:
            print("name it, and give --models", file=sys.stderr)
            return 2
        body = {"name": args.name, "models": args.models.split(","), "max_open": args.max_open,
                "max_spend": args.max_spend, "max_spend_per_day": args.max_spend_per_day, "max_hours": args.max_hours,
                "kinds": args.kinds.split(","), "may_borrow": not args.no_borrow,
                "idle_end_minutes": args.idle_end_minutes, "max_idle_end_minutes": args.max_idle_end_minutes,
                "certs": args.certs, "expires_hours": args.expires_hours,
                "hosted_per_day": args.hosted_per_day, "hosted_per_month": args.hosted_per_month}
        if args.sources:
            body["sources"] = [s.strip() for s in args.sources.split(",") if s.strip()]
        status, answer = _control_json(args, "POST", "/pool/provisioners", body)
        if status != 201:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        print(json.dumps(answer["provisioner"], indent=2))
        print(f"\nprovisioning key (shown once): {answer['key']}")
        print("Give it to the application as GPM_PROVISIONING_KEY; it can create workloads within this grant "
              "and nothing else.", file=sys.stderr)
        return 0
    if args.action == "list":
        return _control(args, "GET", "/pool/provisioners")
    if args.action == "revoke":
        suffix = "?end_workloads=true" if args.end_workloads else ""
        return _control(args, "DELETE", f"/pool/provisioners/{args.name}{suffix}")
    return 2


def _app(args: argparse.Namespace) -> int:
    """Named app keys for the shared pool (D193): each app on it shown apart in the stats."""
    from urllib.parse import quote

    if args.action == "create":
        if not args.name:
            print("name the app: gpm app create <name>", file=sys.stderr)
            return 2
        status, answer = _control_json(args, "POST", "/pool/apps", {"app": args.name})
        if status != 201:
            print(answer.get("detail") or json.dumps(answer), file=sys.stderr)
            return 1
        print(f"{answer['key']['key_id']}  app {answer['app']}")
        print(answer["connection"]["api_key"])
        print("\nThis is the only time the key is shown: only its hash is stored. It reaches the shared pool "
              "as the app key does, and its requests are counted under this app.", file=sys.stderr)
        return 0
    if args.action == "list":
        return _control(args, "GET", "/pool/apps")
    if args.action == "revoke":
        if not args.name:
            print("name the app: gpm app revoke <name> [--key-id ID]", file=sys.stderr)
            return 2
        path = f"/pool/apps/{quote(args.name, safe='')}" + (f"/keys/{quote(args.key_id, safe='')}" if args.key_id else "")
        return _control(args, "DELETE", path)
    return 2


def _stats(args: argparse.Namespace) -> int:
    from urllib.parse import urlencode

    query = urlencode({k: v for k, v in (("range", args.range), ("by", args.by), ("bucket", args.bucket)) if v})
    return _control(args, "GET", f"/pool/stats?{query}")


def _ca(args: argparse.Namespace) -> int:
    from .certs import make_ca

    cert_path, key_path = make_ca(args.dir)
    print(f"client CA certificate: {cert_path}   (public: listen.client_ca_certfile and provisioning.client_ca_certfile)")
    print(f"client CA key:         {key_path}   (secret: provisioning.client_ca_keyfile, for the supervisor only)")
    return 0


def _host(args: argparse.Namespace) -> int:
    if args.action == "prepare":
        return _control(
            args,
            "POST",
            "/pool/hosts/prepare",
            {
                "max_spend": args.max_spend,
                "max_hours": args.max_hours,
                "max_all_in_hourly": args.max_all_in_hourly,
                "when_ready": args.when_ready,
                "offer_id": args.offer_id,
                "kind": args.kind,
            },
        )
    if args.action == "show":
        return _control(args, "GET", f"/pool/hosts/{args.host_id}")
    if args.action == "resize":
        if args.workers is None:
            print("resize needs --workers", file=sys.stderr)
            return 2
        body = {"workers": args.workers}
        if args.confirm:
            body["confirm"] = args.confirm
        # `_control` prints the API's answer, whatever its shape, and returns the exit code: a
        # refusal is an error here as it is for every other verb.
        return _control(args, "POST", f"/pool/hosts/{args.host_id}/resize", body)

    if args.action == "restart-engine":
        return _control(
            args, "POST", f"/pool/hosts/{args.host_id}/engine/restart",
            {"confirm": args.confirm, "apply_settings": args.apply_settings},
        )
    if args.action == "delete-model":
        # The same call the console's button makes. The tag is given twice on purpose.
        return _control(
            args, "POST", f"/pool/hosts/{args.host_id}/models/delete",
            {"tag": args.tag, "confirm": args.confirm},
        )
    return _control(args, "POST", f"/pool/hosts/{args.host_id}/{args.action}")


def _config(args: argparse.Namespace) -> int:
    """Everything the Configuration screen does, from the command line."""
    if args.action == "get":
        return _control(args, "GET", "/pool/config")
    if args.action == "history":
        return _control(args, "GET", "/pool/config/history")
    if args.action == "rollback":
        if not args.version:
            print("give --version, from `gpm config history`", file=sys.stderr)
            return 2
        body = {"version": args.version}
        if getattr(args, "confirm", None):
            body["confirm"] = args.confirm  # a version that turns containers on: the pool's name (D180)
        return _control(args, "POST", "/pool/config/rollback", body)

    if not args.file:
        print(f"give --file: the candidate configuration to {args.action}", file=sys.stderr)
        return 2
    text = pathlib.Path(args.file).read_text()
    if args.action == "validate":
        return _control(args, "POST", "/pool/config/validate", {"text": text})
    if args.action == "plan":
        return _control(args, "POST", "/pool/config/plan", {"text": text})
    if args.action == "apply":
        # Same rule as the console: nothing is applied blind, and a change that loosens a
        # limit has to be meant.
        import httpx

        key = os.environ.get("GPM_ADMIN_KEY")
        url = getattr(args, "url", None) or os.environ.get("GPM_CONTROL_URL", "http://127.0.0.1:8081")
        headers = {"Authorization": f"Bearer {key}"}
        verify = _verify(args)
        current = httpx.get(f"{url}/pool/config", headers=headers, timeout=30, verify=verify).json()
        plan = httpx.post(f"{url}/pool/config/plan", headers=headers, json={"text": text}, timeout=60,
                          verify=verify).json()
        if plan.get("errors"):
            print("\n".join(plan["errors"]), file=sys.stderr)
            return 1
        loosening = [c for c in plan.get("changes", []) if c.get("requires_retype")]
        print(json.dumps(plan, indent=2))
        if loosening and not args.yes:
            print(
                "\nThis loosens a limit. Re-run with --yes to confirm:\n  "
                + "\n  ".join(c["detail"] for c in loosening),
                file=sys.stderr,
            )
            return 1
        body = {"text": text, "version": current.get("version")}
        # Turning containers on is confirmed by the pool's name, which the plan names (D180): with
        # --yes, after the plan above was shown, that is what is sent.
        turned_on = next((c for c in loosening if c.get("kind") == "containers_enabled"), None)
        if turned_on is not None:
            body["confirm"] = turned_on.get("value")
        return _control(args, "PUT", "/pool/config", body)
    return 2


def _host_test(args: argparse.Namespace) -> int:
    body: dict = {"workers": args.workers}
    if args.capability:
        body["capabilities"] = args.capability
    body["base_url"] = args.base_url
    return _control(args, "POST", "/pool/hosts/test", body)


def _status(args: argparse.Namespace) -> int:
    import httpx

    key = os.environ.get("GPM_API_KEY")
    if not key:
        print("GPM_API_KEY is not set", file=sys.stderr)
        return 2
    url = args.url or os.environ.get("GPM_URL", "http://127.0.0.1:8080")
    response = httpx.get(f"{url}/pool/status", headers={"Authorization": f"Bearer {key}"}, timeout=10.0,
                         verify=_verify(args))
    if response.status_code != 200:
        print(f"{response.status_code}: {response.text}", file=sys.stderr)
        return 1
    print(json.dumps(response.json(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpm", description="GPM — GPU Hosts Pool Management")
    parser.add_argument(
        "--version",
        action="store_true",
        help="what this install is: its release tag, or that it is a development tree (D79)",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    serve = subparsers.add_parser("serve", help="run the router, and the supervisor beside it")
    serve.add_argument("--config", "-c", default="pool.yaml")
    serve.add_argument("--log-level", default="info")
    serve.add_argument(
        "--router-only",
        action="store_true",
        help="do not start a supervisor; serve from whatever host table already exists",
    )
    tls.add_arguments(serve)
    serve.set_defaults(func=_serve)

    supervise = subparsers.add_parser("supervise", help="run the supervisor alone")
    supervise.add_argument("--config", "-c", default="pool.yaml")
    supervise.add_argument("--log-level", default="info")
    supervise.add_argument("--exit-with", type=int, default=0, metavar="PID",
                           help=argparse.SUPPRESS)  # `gpm serve`'s own pid: stop once it is gone
    tls.add_arguments(supervise)
    supervise.set_defaults(func=_supervise)

    forwarder = subparsers.add_parser(
        "forwarder", help="keep the pool's SSH forwards up, apart from the supervisor (forwarder.enabled)"
    )
    forwarder.add_argument("--config", "-c", default="pool.yaml")
    forwarder.add_argument("--log-level", default="info")
    tls.add_arguments(forwarder)  # serves nothing: the file it reads may need them to load
    forwarder.set_defaults(func=_forwarder)

    status = subparsers.add_parser("status", help="print the pool's status")
    _pool_address(status)
    status.set_defaults(func=_status)

    key = subparsers.add_parser("key", help="create, list and revoke keys")
    key.add_argument("action", choices=["create", "list", "revoke"])
    key.add_argument("--role", choices=["app", "admin"], default="app")
    key.add_argument("--label", default=None)
    key.add_argument("--key-id", default=None)
    key.add_argument("--config", "-c", default="pool.yaml")
    tls.add_arguments(key)  # serves nothing: the file it reads may need them to load
    key.set_defaults(func=_key)

    lease = subparsers.add_parser("lease", help="open, close and list leases")
    lease.add_argument("action", choices=["open", "close", "list", "tighten", "extend"])
    lease.add_argument("lease_id", nargs="?", default=None)
    lease.add_argument("--workers", type=int, default=None)
    lease.add_argument("--max-hours", type=float, default=None)
    #: No default on purpose: a lease that can rent must state its dollars (D32).
    lease.add_argument("--max-spend", type=float, default=None)
    lease.add_argument("--allow-rent", action="store_true")
    lease.add_argument("--max-all-in-hourly", type=float, default=None,
                       help="tighten the pool's all-in maximum per host-hour for this lease")
    lease.add_argument("--confirm", default=None,
                       help="extend: the new value again, since raising a limit is loosening")
    _pool_address(lease)
    lease.set_defaults(func=_lease)

    workload = subparsers.add_parser(
        "workload", help="create, watch and end a workload: a model, a latency, a parallelism and a duration (D115)"
    )
    workload.add_argument("action", choices=["plan", "create", "list", "show", "extend", "end", "rotate-key", "policy"])
    workload.add_argument("name", nargs="?", default=None)
    # Repeated in step for several models (D118): --model a --latency 20 --parallel 8 --model b ...
    workload.add_argument("--model", action="append", default=None, help="a model it serves; repeat for several")
    workload.add_argument("--latency", type=float, action=_ForTheLastModel, default=None,
                          help="that model's whole answer at p95, in seconds; left out for a model that only makes clips: "
                               "with several models, each --latency is then the one of the --model before it")
    workload.add_argument("--parallel", type=int, action="append", default=None, help="that model's answers at once")
    workload.add_argument("--max-run", action="append", default=None, metavar="SECONDS|unlimited",
                          help="that model's longest run: past it the pool stops it and answers 504 (D314); "
                               "once for each --model or not at all")
    workload.add_argument("--placement", choices=["auto", "together", "apart"], default="auto",
                          help="several models: every host holds all (together), a group per model "
                               "(apart), or whichever is expected to cost less (auto)")
    workload.add_argument("--hours", type=float, default=None, help="how long it runs (for extend: hours added)")
    workload.add_argument("--max-spend", type=float, default=None, help="its dollar cap; derived and confirmed if absent")
    workload.add_argument("--confirm-max-spend", type=float, default=None, help="accept the derived budget without a prompt")
    workload.add_argument("--profile", default=None, help="a model profile to take the build from")
    workload.add_argument("--kind", choices=["roi", "on_demand", "interruptible"], default="roi")
    workload.add_argument("--confirm", type=float, default=None, help="for extend: the raised budget typed again")
    workload.add_argument("--confirm-hours", type=float, default=None, help="for extend: the hours added, typed again")
    # Its hosted burst (D165): requests that wait this long for a machine go to a hosted API.
    workload.add_argument("--hosted-after", type=float, default=None,
                          help="seconds a request waits for a machine before a hosted API (default 5)")
    workload.add_argument("--hosted-per-day", type=float, default=None, help="hosted dollars a UTC day")
    workload.add_argument("--hosted-per-month", type=float, default=None, help="hosted dollars a UTC month")
    workload.add_argument("--hosted-per-request", type=float, default=None, help="the most one hosted answer may cost")
    workload.add_argument("--no-hosted", action="store_true", help="for policy: take its hosted burst away")
    # Its rented burst (D165): hosts beyond its base once a burst has lasted, paid from its lease.
    workload.add_argument("--rent-after", type=float, default=None,
                          help="minutes a burst lasts before hosts beyond the base are rented (default 10)")
    workload.add_argument("--rent-max-hosts", type=int, default=None, help="the most hosts beyond its base, per group")
    workload.add_argument("--rent-per-day", type=float, default=None, help="dollars its burst hosts may cost a UTC day")
    workload.add_argument("--rent-per-month", type=float, default=None, help="dollars its burst hosts may cost a UTC month")
    workload.add_argument("--no-rented", action="store_true", help="for policy: take its rented burst away")
    # Its serving plan (S19, §14): a JSON file, or - for standard input.
    workload.add_argument("--serve", default=None, metavar="FILE|-",
                          help="its serving plan, as JSON: a file, or - to read it from standard input")
    workload.add_argument("--serve-example", default=None, choices=sorted(_serve_examples()),
                          help="print a starting serving plan and stop")
    workload.add_argument("--json", action="store_true", help="plan and show: the answer as data")
    _pool_address(workload)
    workload.set_defaults(func=_workload)

    provisioner = subparsers.add_parser(
        "provisioner", help="keys that let a program create its own workloads, within a grant (D117)"
    )
    provisioner.add_argument("action", choices=["create", "list", "revoke"])
    provisioner.add_argument("name", nargs="?", default=None)
    provisioner.add_argument("--models", default=None, help="comma-separated: the models it may create workloads for")
    provisioner.add_argument("--max-open", type=int, default=1)
    provisioner.add_argument("--max-spend", type=float, default=10.0, help="dollars per workload")
    provisioner.add_argument("--max-spend-per-day", type=float, default=20.0, help="dollars committed in any 24 hours")
    provisioner.add_argument("--max-hours", type=float, default=8.0)
    provisioner.add_argument("--kinds", default="roi,on_demand,interruptible")
    provisioner.add_argument("--no-borrow", action="store_true", help="its workloads never borrow shared hosts")
    provisioner.add_argument("--idle-end-minutes", type=float, default=15.0, help="the default idle cutoff")
    provisioner.add_argument("--max-idle-end-minutes", type=float, default=120.0)
    provisioner.add_argument("--certs", choices=["optional", "required"], default="optional")
    provisioner.add_argument("--expires-hours", type=float, default=None)
    provisioner.add_argument("--hosted-per-day", type=float, default=0.0,
                             help="hosted-API dollars its workloads may commit a day, together (0: none)")
    provisioner.add_argument("--hosted-per-month", type=float, default=None,
                             help="hosted-API dollars its workloads may commit a month, together")
    provisioner.add_argument("--sources", default=None,
                             help="the sources its serving plans may name, comma-separated, of local, fixed, shared, "
                                  "rented, hosted (default: rented; shared unless --no-borrow; hosted with "
                                  "--hosted-per-day)")
    provisioner.add_argument("--end-workloads", action="store_true", help="for revoke: end the workloads it made")
    _pool_address(provisioner)
    provisioner.set_defaults(func=_provisioner)

    app_cmd = subparsers.add_parser(
        "app", help="named app keys for the shared pool: each app counted on its own (D193)"
    )
    app_cmd.add_argument("action", choices=["create", "list", "revoke"])
    app_cmd.add_argument("name", nargs="?", default=None)
    app_cmd.add_argument("--key-id", default=None, help="for revoke: that one key, not all of the app's")
    _pool_address(app_cmd)
    app_cmd.set_defaults(func=_app)

    stats_cmd = subparsers.add_parser("stats", help="requests, errors, latency, tokens and cost over a range (D196)")
    stats_cmd.add_argument("--range", default="24h", help="24h, 7d, 30d …")
    stats_cmd.add_argument("--by", choices=["app", "model", "host", "provider", "kind", "priority", "keep_on", "route",
                                            "tag"], default=None)
    stats_cmd.add_argument("--bucket", choices=["hour", "day"], default=None)
    _pool_address(stats_cmd)
    stats_cmd.set_defaults(func=_stats)

    ca = subparsers.add_parser("ca", help="make the pool's client CA, for workloads' client certificates (D117)")
    ca.add_argument("action", choices=["create"])
    ca.add_argument("--dir", default="~/.config/gpm/ca")
    ca.set_defaults(func=_ca)

    config_cmd = subparsers.add_parser("config", help="read, check and apply the pool's configuration")
    config_cmd.add_argument("action", choices=["get", "validate", "plan", "apply", "history", "rollback"])
    config_cmd.add_argument("--file", "-f", default=None, help="the candidate configuration")
    config_cmd.add_argument("--version", default=None, help="for rollback, from `config history`")
    config_cmd.add_argument("--yes", action="store_true", help="confirm a change that loosens a limit")
    config_cmd.add_argument("--confirm", default=None,
                            help="for rollback to a version that turns containers on: the pool's name")
    _pool_address(config_cmd)
    config_cmd.set_defaults(func=_config)

    host_test = subparsers.add_parser("host-test", help="test an unsaved host definition; saves nothing")
    host_test.add_argument("base_url")
    host_test.add_argument("--workers", type=int, default=1)
    host_test.add_argument("--capability", action="append", default=[])
    _pool_address(host_test)
    host_test.set_defaults(func=_host_test)

    host = subparsers.add_parser("host", help="prepare, drain, release or park a rented host")
    host.add_argument("action", choices=["prepare", "drain", "release", "park", "delete-model", "restart-engine", "resize",
                                         "show", "funds-restored"])
    host.add_argument("--apply-settings", action="store_true",
                      help="restart-engine: first write the parallelism and models-held the pool needs")
    host.add_argument("--tag", default=None, help="delete-model: the model tag to delete from the host's disk")
    host.add_argument("--confirm", default=None, help="delete-model: the same tag again. restart-engine: the host id again")
    host.add_argument("host_id", nargs="?", default=None)
    host.add_argument("--workers", type=int, default=None, help="resize: how many requests this host takes at once")
    host.add_argument("--max-spend", type=float, default=None)
    host.add_argument("--max-hours", type=float, default=1.0)
    host.add_argument("--max-all-in-hourly", type=float, default=None,
                      help="prepare: tighten the pool's all-in maximum per host-hour")
    host.add_argument("--when-ready", choices=["join", "park", "destroy"], default="join")
    host.add_argument("--offer-id", default=None, help="prepare: rent exactly this offer from `gpm market`")
    host.add_argument("--kind", choices=["interruptible", "on_demand"], default=None,
                      help="prepare: bid for it, or pay the listed price so it cannot be outbid")
    _pool_address(host)
    host.set_defaults(func=_host)

    machines = subparsers.add_parser(
        "machines", help="what each machine has done for this pool; spends nothing"
    )
    _pool_address(machines)
    machines.set_defaults(func=lambda a: _control(a, "GET", "/pool/machines"))

    plan = subparsers.add_parser("plan", help="what the supervisor would do; spends nothing")
    _pool_address(plan)
    plan.set_defaults(func=lambda a: _control(a, "GET", "/pool/plan"))

    events = subparsers.add_parser("events", help="the decision log, with the numbers behind it")
    events.add_argument("--limit", type=int, default=50)
    _pool_address(events)
    events.set_defaults(func=lambda a: _control(a, "GET", f"/pool/events?limit={a.limit}"))

    market = subparsers.add_parser("market", help="the live market through your policy; spends nothing")
    market.add_argument("--hours", type=float, default=4.0)
    _pool_address(market)
    market.set_defaults(func=lambda a: _control(a, "GET", f"/pool/market/preview?hours={a.hours}&search=true"))

    spending = subparsers.add_parser("spending", help="what hosted APIs and rented bursts cost, today and this month")
    spending.add_argument("--by", choices=["provider", "tag"], default=None,
                          help="hosted spend per workload and provider (the default), or per app and its X-GPM-Tag")
    _pool_address(spending)
    spending.set_defaults(func=lambda a: _control(a, "GET", "/pool/spending" + (f"?by={a.by}" if a.by else "")))

    balance = subparsers.add_parser(
        "balance", help="what is left in each provider account: read from the provider, typed, or unknown (D188)")
    balance.add_argument("action", nargs="?", default="list", choices=["list", "read", "set", "clear"],
                         help="list; read: ask the providers now; set: type what is left now; clear: forget it")
    balance.add_argument("account", nargs="?", default=None, help="hosted:<host id> or rented:<connection>")
    balance.add_argument("--usd", type=float, default=None, help="set: the dollars left in the account now")
    _pool_address(balance)
    balance.set_defaults(func=_balance)

    account = subparsers.add_parser("account", help="is the provider credential valid; spends nothing")
    _pool_address(account)
    account.set_defaults(func=lambda a: _control(a, "GET", "/pool/account"))

    down = subparsers.add_parser("down", help="destroy every rented host now, verified")
    down.add_argument("--all", action="store_true", required=True)
    _pool_address(down)
    down.set_defaults(func=lambda a: _control(a, "POST", "/pool/down"))

    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from .version import running

        print(running().describe())
        return 0
    if getattr(args, "func", None) is None:
        parser.print_help(sys.stderr)
        return 2
    # Only the long-running verbs take --log-level; the rest are one call and an answer.
    level_name = getattr(args, "log_level", "warning")
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        return args.func(args)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
