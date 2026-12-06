"""Each engine's own state file, and today's carried into it (D214 (5)).

What the agent keeps of its own doing — the pins it set, the models it fetched, whether it has read
NVIDIA cards here (`models.ModelWork`) — is kept per engine, beside the settings, in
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

from .settings import SettingsError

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
        raise SettingsError(f"{state_path} could not be read, to carry its pins into its engine's file: {exc}") from exc
    for engine in ([into] if into is not None else list(engines)):
        new = path_for(state_path, engine)
        try:
            held = new.read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise SettingsError(f"{new} could not be read: {exc}") from exc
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
            f"to {path_for(state_path, '<engine>').name} for the engine it ran — or start this agent once with that "
            "engine alone (engine: <engine>), which carries it over — then start it again"
        )
    new = path_for(state_path, into)
    _write(new, old)
    _remove(state_path)
    log.info("carried %s into %s, the state file of %s", state_path.name, new.name, into)


def merged(held: bytes, old: bytes) -> bytes:
    """What two state files of one engine hold together, in the file's own shape: every pin and every
    fetched model either names, and the cards read if either read them. A file that is not JSON, or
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
    both["cards_read"] = any(body.get("cards_read") is True for body in bodies)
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
        raise SettingsError(f"{path} could not be written, to carry the pins this agent set into it: {exc}") from exc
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
