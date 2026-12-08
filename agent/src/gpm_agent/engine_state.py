"""Each engine's own state file, and today's carried into it (D214 (5)).

What the agent keeps of its own doing — the pins it set, the models it fetched, whether it has read
NVIDIA cards here, and AMD cards (`models.ModelWork`) — is kept per engine, beside the settings, in
`<settings>.state.<engine>.json`. An agent from before kept one file, `<settings>.state.json`, for
its one engine. On the first start of this agent that file is carried into its engine's, so no pin
is forgotten and no model it fetched is taken for someone else's:

- **Written before anything is removed.** The engine's file is written whole — a draft, flushed to
  the disk, then renamed into place — and only then is the old one removed. A stop at any step leaves
  the old file, or both alike.
- **Again and again the same.** The old file gone: nothing to do. The engine's file there and the
  old one beside it, byte for byte the same: a carry-over stopped before its last step, which is
  finished. The two different: this agent never writes the old file, so an agent from before has run
  since the carry-over — rolled back to, or still running — and both hold pins: the engine's file is
  made what both hold (`merged`), then the old one removed. Remembering a pin or a fetched model
  more is harmless — one the engine has dropped, or gone from the disk, is forgotten as the agent
  starts — where forgetting one leaves a model pinned, or on disk, for good.
- **Never guessed.** The old file belongs to the one engine the agent ran. Settings that name
  several engines cannot say which that was: the agent refuses to start until its owner says, by
  renaming the file to that engine's, or by starting the agent once with that engine alone.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional, Sequence

from .settings import OLLAMA_STORE, Settings, SettingsError, _place

log = logging.getLogger("gpm_agent")


def path_for(state_path: Path, engine: str) -> Path:
    """`<settings>.state.<engine>.json`, beside `<settings>.state.json` (`state_path`)."""
    return state_path.with_name(f"{state_path.stem}.{engine}{state_path.suffix}")


def carry_over(state_path: Path, engines: Sequence[str], into: Optional[str]) -> None:
    """Carry today's state file, `state_path`, into its engine's (module docstring). `engines` are
    the engines this agent runs; `into` the one the old file belongs to — or None where that cannot
    be told (several engines), when a carry-over still to make is refused, never guessed."""
    try:
        old = state_path.read_bytes()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SettingsError(
            f"{state_path} — the pins and fetched models of this agent before it kept a file for each engine — "
            f"could not be read ({exc.strerror or exc}), so they cannot be carried into its engine's file. Let this "
            "agent's own user read it — or, if nothing in it is wanted, move it out of the way — then start the "
            "agent again"
        ) from exc
    for engine in ([into] if into is not None else list(engines)):
        new = path_for(state_path, engine)
        try:
            held = new.read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise SettingsError(
                f"{new}, the state file of {engine}, could not be read ({exc.strerror or exc}): let this agent's own "
                "user read it, then start the agent again"
            ) from exc
        if held == old:
            # Carried already; the old file's removal was all that was left.
            _remove(state_path)
        elif into is not None:
            _write(new, merged(held, old))
            _remove(state_path)
            log.warning("%s, carried into %s before, was written again since by an agent from before; what both "
                        "hold is kept in %s", state_path.name, new.name, new.name)
        else:
            continue
        return
    if into is None:
        raise SettingsError(
            f"{state_path} holds what this agent pinned and fetched for the one engine it ran before, and these "
            f"settings name several ({', '.join(engines)}), so which engine it belongs to cannot be told. Rename it "
            f"to {path_for(state_path, '<engine>').name} for the engine it ran — or, where that file is there already, "
            "start this agent once with that engine alone (engine: <engine>), which carries the old file over and "
            "merges the two — then start it again"
        )
    new = path_for(state_path, into)
    _write(new, old)
    _remove(state_path)
    log.info("carried %s into %s, the state file of %s", state_path.name, new.name, into)


#: The key of an engine's state file naming the `models_path` it was written under, as the settings
#: said it (D298): `models.ModelWork` writes it with what the file holds, and `note_where` as the
#: agent starts, where the file lacks it or names another.
WHERE = "models_path"


def refuse_a_moved_store(state_path: Path, settings: Settings) -> None:
    """Settings that name their engines give an engine whose entry names no `models_path` a
    directory of its own under the models root — which is not where an agent of one engine kept
    its models (Ollama's own store, say, for an Ollama it installed). Started on a directory other
    than the one its models are in, it would pull every model again and never delete the old
    copies; so an engine whose state file holds models it pinned or fetched is refused, saying so,
    until its owner names the directory under its name — the old one, or the new one, to start
    afresh — where:

    - its state file names the directory it was written under (`WHERE`), and that is not the one
      it is given now: a restart, a reboot, a models directory deleted to free room all give the
      same one, and are never refused; or
    - its state file is from before that was recorded — carried over from an agent of one engine,
      or renamed by its owner — and the directory it is given is not there, nor Ollama's own store
      (where an agent of one engine kept Ollama's models too).

    An engine whose models are not files under its `models_path` (`keeps_models_in_models_path`
    false — `container`, whose builds are images in Docker's own store) is never refused: its state
    file says nothing of where they are."""
    if settings.engines is None:
        return
    for name in settings.engine_names():
        if "models_path" in (settings.engines.get(name) or {}):
            continue  # its owner has said where
        if not _keeps_models_in_models_path(name):
            continue
        given = settings.for_engine(name).models_path
        own = path_for(state_path, name)
        try:
            body = json.loads(own.read_bytes())
        except (OSError, ValueError):
            continue
        if not (isinstance(body, dict) and (body.get("pinned_by_agent") or body.get("fetched_by_agent"))):
            continue
        recorded = body.get(WHERE)
        if isinstance(recorded, str) and recorded:
            if _same_place(recorded, given):
                continue
            kept = f"kept in {recorded}"
            had = f"models_path: {recorded}"
        elif given == OLLAMA_STORE or Path(given).expanduser().exists():
            continue
        else:
            kept = f"kept somewhere else, since {given} is not there"
            had = "the models_path it had"
        raise SettingsError(
            f"engines.{name} names no models_path, so its models would be kept in {given}, while {own.name} holds "
            f"models this agent pinned or fetched for {name}, {kept}. Started so, it would fetch every model again "
            f"and never delete the old copies. Write under engines.{name} {had} (and its engine_url, and its "
            f"engine_env_file if it had one) — or {given} itself, to start it afresh there — then start the agent again"
        )


def note_where(own: Path, models_path: str) -> None:
    """Write into an engine's state file `own` the `models_path` it is kept under, where the file
    does not say it yet or says another — one carried over or renamed from before, or an engine
    its owner has since named a directory for — so the next start reads where its models are
    rather than looking at the disk. A file that is not there, or not JSON, is left as it is; one
    that cannot be written is said in the log, and the agent starts all the same."""
    try:
        body = json.loads(own.read_bytes())
    except (OSError, ValueError):
        return
    if not isinstance(body, dict) or body.get(WHERE) == models_path:
        return
    body[WHERE] = models_path
    try:
        _write(own, json.dumps(body).encode())
    except SettingsError as no:
        log.warning("%s", no)


def _keeps_models_in_models_path(name: str) -> bool:
    # Imported here: the engines' modules import much this one does not need.
    from .engines import engine_facts

    return bool(getattr(engine_facts(name), "keeps_models_in_models_path", True))


def _same_place(one: str, other: str) -> bool:
    """Two `models_path` values naming the same directory, as the system finds them (`_place`): `~`
    expanded, links followed, and case folded where the system's names usually ignore it — so a
    path through a link, or a case-only change on a Mac, is never taken for a move."""
    return _place(one) == _place(other)


def merged(held: bytes, old: bytes) -> bytes:
    """What two state files of one engine hold together, in the file's own shape: every pin and every
    fetched model either names, and each make's cards read if either read them. A file that is not JSON, or
    not of that shape, holds nothing — as `models.ModelWork` reads it, which also drops a name that is
    not a tag."""
    bodies = []
    for raw in (held, old):
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        bodies.append(body if isinstance(body, dict) else {})
    both: dict[str, object] = {}
    for key in ("pinned_by_agent", "fetched_by_agent"):
        names: set[str] = set()
        for body in bodies:
            listed = body.get(key)
            if isinstance(listed, list):
                names.update(name for name in listed if isinstance(name, str))
        both[key] = sorted(names)
    for key in ("cards_read", "amd_cards_read"):  # NVIDIA's cards, and AMD's apart (D302)
        both[key] = any(body.get(key) is True for body in bodies)
    where = bodies[0].get(WHERE)
    if isinstance(where, str):
        both[WHERE] = where  # the engine's own file's, kept: the old file never says it
    if bodies[0].get("out_of_service") is True:
        both["out_of_service"] = True  # the host out of service (D306): the engine's own file's, as above
    return json.dumps(both).encode()


def _write(path: Path, content: bytes) -> None:
    """`path` made `content` whole or not at all: a draft, flushed to the disk, renamed into place,
    and the rename made lasting — before anything else is removed."""
    draft = path.with_name(path.name + ".new")
    try:
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(draft, path)
    except OSError as exc:
        raise SettingsError(f"{path} could not be written, to keep the pins this agent set in it: {exc}") from exc
    _sync_directory(path.parent)


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        # Its pins are in the engine's file already; the next start finds the two and finishes.
        raise SettingsError(f"{path}, carried into its engine's state file, could not be removed: {exc}") from exc


def _sync_directory(directory: Path) -> None:
    """The rename made lasting before the old file goes, where the system lets a directory be
    flushed (not Windows, where a rename is written through)."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)
