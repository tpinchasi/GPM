"""Add model on the console (S15, D178–D182): read a trained model's file, check its declarations
against it, and add it to the pool in one validated, planned write.

- `POST /pool/models/inspect` — an ONNX file's inputs and outputs, read from an upload or a hub file
  without loading it (`onnxfile`), for the form to fill in;
- `POST /pool/models/test` — the build as the configuration reads it, and, for an ONNX build, where
  its declarations and its file disagree; for a container build, what its image's registry says of
  it (D-IMAGE-CHECK). Spends nothing and runs nothing. The machine's own check — one made-up input
  run as the build loads — comes before the host serves it;
- `POST /pool/models/trained` — the catalog entry, the model set, the hosts that hold it and, where
  rented machines are to run it, its own model profile (D211). A container build whose registry
  refuses its image, or whose image rented machines could not run, is refused in words; one whose
  registry could not be reached is added, and said not checked.
"""

from __future__ import annotations

import json
import re
import tempfile
from typing import Any, Callable, Optional

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .. import hubbuilds, onnxfile
from ..config import CONTAINER_ENGINE, ONNX_ENGINE, Variant
from ..configplan import CannotEdit, set_in_list_item, set_values
from ..engines import get_engine
from ..uploads import digest_of

_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
#: A hub file: its repository, and its path there — at the root or in folders, up to 8 deep (D205).
_HUB_FILE = re.compile(r"^(?!.*\.\.)(?!.*__)([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)/((?:[A-Za-z0-9][A-Za-z0-9._-]*/){0,8}[A-Za-z0-9][A-Za-z0-9._-]*\.onnx)$")


def register(app: FastAPI, supervisor: Any, *, error: Callable[..., JSONResponse],
             validate_plan_apply: Callable[..., JSONResponse],
             plan_only: Callable[[str, str], JSONResponse]) -> None:

    def hub_token() -> str | None:
        from ..credentials import CredentialStore

        store = CredentialStore(supervisor.config.credentials_dir() / "hub")
        for role in ("write", "read"):
            try:
                found = store.get(role)
            except Exception:  # noqa: BLE001 — a store that cannot be read is no token
                found = None
            if found is not None and found.bound_to({"hub": hubbuilds.hub_url()}):
                return found.value
        return None

    async def read_file(source: dict[str, Any]) -> dict[str, Any]:
        """An upload's or a hub file's inputs and outputs, with its size."""
        if isinstance(source.get("upload"), str):
            digest = digest_of(source["upload"]) or source["upload"]
            path = supervisor.uploads().path_of(digest)
            if path is None:
                raise LookupError(f"upload/{digest} is not in the pool's store")
            with open(path, "rb") as handle:
                return {**onnxfile.read(handle), "size_bytes": path.stat().st_size}
        found = _HUB_FILE.match(str(source.get("hub") or ""))
        if found is None:
            raise ValueError("send `upload` (its sha256) or `hub` (owner/repo/file.onnx, or owner/repo/folder/file.onnx)")
        repo, file = found.groups()
        limit = supervisor.config.models.max_upload_mb * 2**20
        token = hub_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with tempfile.TemporaryFile() as handle:
            async with httpx.AsyncClient(base_url=hubbuilds.hub_url(), transport=supervisor._hub_transport,
                                         follow_redirects=True, timeout=httpx.Timeout(30.0, read=600.0)) as hub:
                async with hub.stream("GET", f"/{repo}/resolve/main/{file}", headers=headers) as response:
                    if response.status_code != 200:
                        raise LookupError(f"the hub answered {response.status_code} for {repo}/{file}")
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > limit:
                            raise ValueError(f"the file is larger than models.max_upload_mb ({limit // 2**20} MB)")
                        handle.write(chunk)
            return {**onnxfile.read(handle), "size_bytes": size}

    @app.post("/pool/models/inspect")
    async def inspect(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            found = await read_file(body if isinstance(body, dict) else {})
        except LookupError as exc:
            return error(404, "not_found", str(exc))
        except onnxfile.NotOnnx as exc:
            return error(400, "not_onnx", str(exc))
        except (ValueError, httpx.HTTPError) as exc:
            return error(400, "bad_request", str(exc))
        return JSONResponse(found)

    def build_of(body: Any) -> Variant:
        if not isinstance(body, dict) or not isinstance(body.get("build"), dict):
            raise ValueError("send `build`: the catalog build, with its engine (onnx or container)")
        build = Variant.model_validate(body["build"])
        # A pytorch build (D216) is catalogued in the file until the console's card for it (D217).
        if build.engine not in (ONNX_ENGINE, CONTAINER_ENGINE):
            raise ValueError("a trained model's build is `engine: onnx` or `engine: container`")
        # The form the pool's configuration holds every build to (an image by digest, a hub file):
        # Test says so, rather than passing a build Add then refuses (found in the live check).
        engine = get_engine(build.engine)
        if not engine.build_tag.match(build.tag):
            raise ValueError(f"{build.tag!r} is not a build {build.engine} takes: expected {engine.build_tag_hint}")
        return build

    @app.post("/pool/models/test")
    async def test(request: Request) -> JSONResponse:
        """The build read as the configuration reads it, and its declarations held to its file."""
        body = await request.json()
        try:
            build = build_of(body)
        except ValueError as exc:
            return error(400, "bad_build", str(exc))
        problems: list[str] = []
        warnings: list[str] = []
        found: dict[str, Any] = {}
        if build.engine == CONTAINER_ENGINE and not supervisor.config.containers.enabled:
            problems.append("containers are off: turn them on before adding a container build (D180)")
        if build.engine == CONTAINER_ENGINE:
            # Its image, asked of its registry with the pool's login for it (D-IMAGE-CHECK): `rented`
            # where the form will give it a profile, so what rented machines cannot run is a problem.
            check = await supervisor.check_container_image(build, rented=bool(body.get("rented")))
            found["image"] = check.as_dict()
            problems += [f"the image: {p}" for p in check.problems]
            warnings += [w for w in [check.warning()] if w]
        if build.engine == CONTAINER_ENGINE and build.weights is not None:
            # What the agent will fetch, found the way it will find it (D208): a pattern that
            # matches nothing is said here, not on a machine that is already billing.
            try:
                # With the token a rented machine is given — the read-only one, never the write one
                # (D184). An owned machine's agent reads with its own HF_TOKEN, which the pool never sees.
                found["weights"] = await hubbuilds.weights_found(
                    build.weights.hub, build.weights.include, token=supervisor.hub_read_token(),
                    transport=supervisor._hub_transport)
            except (hubbuilds.WeightsNotFound, hubbuilds.HubUnavailable) as exc:
                problems.append(f"the weights: {exc}")
        if build.engine == ONNX_ENGINE:
            source = {"upload": build.tag} if digest_of(build.tag) else {"hub": build.tag}
            try:
                found = await read_file(source)
            except (LookupError, ValueError, onnxfile.NotOnnx, httpx.HTTPError) as exc:
                problems.append(f"the file could not be read: {exc}")
            else:
                problems += onnxfile.problems(found, build.spec.model_dump(by_alias=True) if build.spec else {})
        return JSONResponse({"ok": not problems, "problems": problems, "warnings": warnings, **found})

    def profile_of(body: dict, build: Variant) -> tuple[Optional[tuple[str, bool]], Optional[JSONResponse]]:
        """The model profile rented machines are to run the model as (D211) — `profile: {name, rent}`
        — as (name, rent), None where none is asked for, or why it cannot be."""
        from .control import _PROFILE_NAME  # the Profiles screen's rule for a name (D111)

        asked = body.get("profile")
        if asked is None:
            return None, None
        config = supervisor.config
        if not isinstance(asked, dict) or not isinstance(asked.get("rent", False), bool):
            return None, error(400, "bad_profile", "send `profile`: {name, rent}, rent true or false")
        name = str(asked.get("name") or "").strip()
        # Written as a key of the file unquoted: a name YAML reads as a number, true or null is not one.
        if not _PROFILE_NAME.match(name) or yaml.safe_load(f"{name}: 0") != {name: 0}:
            return None, error(400, "bad_profile", f"not a profile name: {name!r} — letters, digits, spaces, '.', '_' and '-'")
        if config.rented is None:
            return None, error(400, "cannot_rent", "this pool rents no machines: set renting up before giving a model a profile")
        if name in config.rented.model_profiles:
            return None, error(409, "profile_exists", f"the pool already has a model profile named {name!r}; choose another name")
        why = config._why_not_rented(build.engine)
        if why is not None:
            return None, error(400, "not_rentable", f"no rented machine runs {build.engine}: {why}")
        if asked.get("rent") and not config.rented.rent_profiles:
            # Renting the first profile would make rented machines hold it alone, and stop renting for
            # everything the pool rents now: a change to the whole pool, made on the Profiles screen.
            return None, error(409, "rents_without_profiles",
                               "this pool rents without model profiles, so renting this one would make rented machines "
                               "hold it alone; set the pool's profiles up on Rented capacity → Profiles first")
        return (name, bool(asked.get("rent"))), None

    @app.post("/pool/models/trained")
    async def add(request: Request) -> JSONResponse:
        """One write: the model's catalog entry, the model set, the hosts that hold it, and — sent
        `profile` — a model profile of it alone (`rented.model_profiles.<name>: [<model>]`), appended
        to `rent_profiles` where `rent` is true. `plan_only` answers what it would do, writing nothing."""
        if supervisor.store is None:
            return error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        name = str((body or {}).get("name") or "").strip()
        if not _MODEL_NAME.match(name):
            return error(400, "bad_model", f"not a model name: {name!r}")
        try:
            build = build_of(body)
        except ValueError as exc:
            return error(400, "bad_build", str(exc))
        config = supervisor.config
        if name in config.catalog or name in config.pool.model_set:
            return error(409, "model_exists", f"{name!r} is already in the pool; change it on the Models screen")
        hosts = body.get("hosts") or []
        known = {h.id: h for h in config.hosts}
        for host_id in hosts:
            host = known.get(host_id)
            if host is None:
                return error(404, "unknown_host", f"no configured host {host_id!r}")
            if config.engine_of(host) != build.engine:
                return error(400, "wrong_engine", f"host {host_id!r} runs {config.engine_of(host)}, not {build.engine}")
        profile, refused = profile_of(body, build)
        if refused is not None:
            return refused
        warnings: list[str] = []
        if build.engine == CONTAINER_ENGINE:
            # Before money is spent on it (D-IMAGE-CHECK): a registry that refuses the image, or an
            # image the machines it is meant for could not run, refuses the Add; a registry that
            # could not be reached does not — the image is added, and said not checked.
            check = await supervisor.check_container_image(build, rented=profile is not None)
            if check.problems:
                return error(400, "image_refused", "the image cannot be added: " + "; ".join(check.problems))
            warnings += [w for w in [check.warning()] if w]
        written = build.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)
        written["tag"], written["engine"] = build.tag, build.engine
        text, version = supervisor.store.read()
        try:
            try:
                text = set_values(text, ("catalog",), {name: {"variants": [written]}})
            except CannotEdit:
                text = set_values(text, (), {"catalog": {name: {"variants": [written]}}})
            text = set_values(text, ("pool",), {"model_set": [*config.pool.model_set, name]})
            for host_id in hosts:
                text = set_in_list_item(text, "hosts", "id", host_id, {
                    "models": known[host_id].models_as_written([*(known[host_id].models or []), name])})
            if profile is not None:
                text = with_profile(text, name, *profile)
        except CannotEdit as exc:
            return error(409, "cannot_edit", str(exc))
        if body.get("plan_only"):
            return with_warnings(plan_only(text, version), warnings)
        return with_warnings(validate_plan_apply(text, version, body), warnings)

    def with_warnings(answer: JSONResponse, warnings: list[str]) -> JSONResponse:
        """The answer, with what was not checked said beside it (D-IMAGE-CHECK)."""
        if not warnings or answer.status_code != 200:
            return answer
        said = json.loads(answer.body)
        said["warnings"] = [*said.get("warnings", []), *warnings]
        return JSONResponse(said, status_code=answer.status_code)

    def with_profile(text: str, model: str, profile: str, rent: bool) -> str:
        """`text` with a profile of the model alone, in the list shorthand (D211), added after the
        profiles already there — comments kept — and appended to `rent_profiles` where it is rented."""
        rented = supervisor.config.rented
        try:
            text = set_values(text, ("rented", "model_profiles"), {profile: [model]})
        except CannotEdit:
            if rented.model_profiles:
                raise  # never written over whole: the profiles there would go with it
            text = set_values(text, ("rented",), {"model_profiles": {profile: [model]}})
        if rent:
            text = set_values(text, ("rented",), {"rent_profiles": [*rented.rent_profiles, profile]})
        return text
