"""A program's own workload (D117, docs/stories/S6).

    pool = WorkloadProvisioner(base_url, provisioning_key)
    with pool.workload(model="gemma4:31b", latency_s=20, parallel=16, hours=6, max_spend=25) as w:
        reply = w.client.chat("gemma4:31b", [...])

The workload's key is made here and only its hash is sent: the pool never holds the key. The
pool knows a create by that hash, so one whose answer was lost is sent again until it is heard —
it is the same request, and one workload. Leaving the block ends the workload; a program that is
killed leaves it to the pool's idle cutoff once it serves, or to its lease.

Client certificates (`certs=True`) need the `certs` extra (`pip install gpm-client[certs]`): a
key pair is made here, a signing request sent, and the certificate the pool signs comes back.
The private key never leaves this machine; it is written to a directory only this user can read,
for the TLS library to load, and removed when the workload ends (a killed program leaves it).
"""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import ssl
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import httpx

from .client import PoolClient
from .config import env_ca_file, env_url, pool_root
from .errors import PoolAuthError, PoolError, PoolRequestError
from .transport import pool_transport


class WorkloadRefused(PoolError):
    """The pool would not create, plan or end it — its words in `detail`."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


def serving_plan_schema() -> dict:
    """The serving plan's JSON Schema (S19, §14.6), as this package ships it — the same as the
    pool's `GET /pool/schema/serving-plan`. It describes a plan's shape; the pool's plan check
    says what a plan means there."""
    import json

    return json.loads((Path(__file__).resolve().parent / "serving-plan.schema.json").read_text())


def _certificate_request() -> tuple[bytes, str]:
    """(the private key as PEM, a signing request as PEM). Only the public key is used by the pool."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise PoolError("client certificates need the certs extra: pip install 'gpm-client[certs]'") from exc
    key = ec.generate_private_key(ec.SECP256R1())
    csr = (x509.CertificateSigningRequestBuilder()
           .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gpm workload")]))
           .sign(key, hashes.SHA256()))
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return pem, csr.public_bytes(serialization.Encoding.PEM).decode()


class Workload:
    """One workload this program made: its name, a client bound to its key, and `end()`.

    Its models are asked through `client`, video jobs among them: `w.client.create_video(...)`,
    `wait_for_video()`, `video_content()`, `delete_video()`. A job runs on the workload's own machines
    alone and waits, `queued`, for as long as the workload runs; `job.waiting` says what for."""

    def __init__(self, provisioner: "WorkloadProvisioner", name: str, key: str, answer: dict,
                 client: PoolClient, cert_dir: Optional[Path]):
        self._provisioner = provisioner
        self.name = name
        self.key = key
        self.answer = answer
        self.client = client
        self._cert_dir = cert_dir
        self.ended = False
        self._closed = False

    @property
    def base_url(self) -> str:
        return self._provisioner.base_url

    @property
    def models(self) -> list[str]:
        """The models it serves: send any of them through `client` (D118)."""
        return list(self.answer.get("models") or [self.answer.get("model")])

    def state(self) -> dict:
        """How it stands: `state`, its hosts and budgets, `machines` — for each model, `code`
        (`ready`, `machine_starting`, `no_machine_available`, `renting_stopped`) and `since` when — and
        `ending`, once it is over: `code` says why (`workload_ended`, `workload_time_up`,
        `workload_cap_reached`). `max_spend`, `spent_usd` and `spent_final` are `spending()`'s."""
        return self._provisioner._get(f"/pool/provisioning/workloads/{self.name}")

    def spending(self) -> dict:
        """What its machines may cost and have cost, in dollars (D397): `max_spend`, its cap as it
        stands now; `spent_usd`, what the pool holds that cap against; and `spent_final`, False while
        that can still change — as long as it runs, and after it ends until its provider's charge for
        each machine has been read, up to about two days. Hosted APIs are apart, in `budgets()`.
        Each is None from a pool from before it."""
        seen = self.state()
        return {name: seen.get(name) for name in ("max_spend", "spent_usd", "spent_final")}

    def hosted_budget(self) -> Optional[dict]:
        """Its hosted budget and what is left of it today and this month (UTC), or None where it
        has no hosted burst (D165)."""
        return (self.state().get("budgets") or {}).get("hosted")

    def budgets(self) -> dict:
        """Each of its hosted budgets against its limits, by budget id (S19, §14.2): what each
        allows and what is left of it today and this month (UTC). A workload made with `bursts`
        has one, `hosted`; one with no hosted source, none. `hosted_budget()` is their total."""
        budgets = self.state().get("budgets") or {}
        if budgets.get("sources"):
            return dict(budgets["sources"])
        return {"hosted": budgets["hosted"]} if budgets.get("hosted") else {}

    def set_bursts(self, bursts: Mapping[str, Any], timeout_s: float = 120.0) -> dict:
        """Change its spending policy while it runs (D165): `{"hosted": {"after_s": 5,
        "budget": {"per_day": 20}}, "rented": {...}}`, or `{}` for no bursts at all. The policy
        sent replaces the one it had: name every burst it should keep. Checked against the
        provisioning key's grant; what it already spent today and this month still counts. A
        rented burst is paid from the workload's own `max_spend`, which this does not raise."""
        answer = self._provisioner._ask({"bursts": dict(bursts)}, timeout_s,
                                        path=f"/pool/provisioning/workloads/{self.name}/policy")
        self.answer = {**self.answer, "policy": answer.get("policy")}
        return answer.get("policy") or {}

    def set_serve(self, serve: Mapping[str, Any], timeout_s: float = 120.0) -> dict:
        """Replace its serving plan while it runs (S19): the plan sent is the whole plan — name
        every source it should keep. On a workload made with `bursts`, the plan replaces them.
        Checked against the provisioning key's grant, as a create is; what it already spent
        today and this month still counts."""
        answer = self._provisioner._ask({"serve": dict(serve)}, timeout_s,
                                        path=f"/pool/provisioning/workloads/{self.name}/policy")
        self.answer = {**self.answer, "policy": answer.get("policy")}
        return answer.get("policy") or {}

    def wait_until_serving(self, timeout_s: float = 1800.0, poll_s: float = 5.0) -> None:
        """Until it is serving: a host of its own ready for every model it serves (D118).
        Meanwhile a model may already be served on shared hosts, where the pool lets it borrow."""
        deadline = time.monotonic() + timeout_s
        while True:
            seen = self.state()
            if seen.get("state") == "serving":
                return
            if seen.get("state") in ("ending", "ended"):
                raise WorkloadRefused(f"workload {self.name} is {seen.get('state')}")
            if time.monotonic() >= deadline:
                raise PoolError(f"workload {self.name} was not serving within {timeout_s:g}s")
            time.sleep(poll_s)

    def end(self, *, keep_client: bool = False) -> None:
        """End it: its unfinished jobs fail, `workload_ended`, and its machines go. With `keep_client`
        the client stays open, to fetch and remove the clips it finished — until each expires — and
        start nothing; `close()`, another `end()` or leaving the `with` block closes it."""
        try:
            if not self.ended:
                self._provisioner._post(f"/pool/provisioning/workloads/{self.name}/end", {})
                self.ended = True
        finally:
            if not keep_client:
                self.close()

    def close(self) -> None:
        """Close its client and remove its certificate. The workload itself, if not ended, runs on."""
        if self._closed:
            return
        self._closed = True
        self.client.close()
        if self._cert_dir is not None:
            shutil.rmtree(self._cert_dir, ignore_errors=True)

    def __enter__(self) -> "Workload":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.end()


class WorkloadProvisioner:
    """Asks a pool for workloads with a provisioning key (`gpmp_…`), within its grant."""

    def __init__(self, base_url: Optional[str] = None, provisioning_key: Optional[str] = None, *,
                 verify: Any = None, timeout: float = 30.0, poll_s: float = 1.0):
        self.base_url = pool_root(base_url or env_url())
        self._key = provisioning_key or os.environ.get("GPM_PROVISIONING_KEY")
        if not self._key:
            raise PoolAuthError("a provisioning key is needed: pass it, or set GPM_PROVISIONING_KEY")
        if verify is False:
            raise ValueError("the pool's certificate is always checked: give the CA file that signed it "
                             "(verify='/path/to/ca.pem' or GPM_CA_FILE), not verify=False")
        # Unsaid, the CA file `GPM_CA_FILE` names, else the system's authorities.
        self._verify = verify if verify is not None else (env_ca_file() or True)
        if isinstance(self._verify, (str, os.PathLike)):  # a CA file: a path as PoolClient takes it
            self._verify = os.path.expanduser(os.fspath(self._verify))
        self._poll_s = poll_s
        # A CA file is turned into a context here: httpx no longer takes the path itself.
        http_verify = ssl.create_default_context(cafile=self._verify) if isinstance(self._verify, str) else self._verify
        # No retry transport: `_until` tries again itself, only where that cannot make a second workload.
        self._http = httpx.Client(base_url=self.base_url, headers={"Authorization": f"Bearer {self._key}"},
                                  timeout=timeout, verify=http_verify)

    # --- the calls ---

    def _check(self, response: httpx.Response) -> dict:
        if response.status_code == 401:
            raise PoolAuthError("the provisioning key was refused")
        if response.status_code >= 400:
            try:
                data = response.json()
            except ValueError:
                data = {}
            raise PoolRequestError(response.status_code, data.get("reason"), data.get("detail"))
        return response.json()

    def _get(self, path: str) -> dict:
        return self._check(self._http.get(path))

    def _post(self, path: str, body: dict) -> dict:
        return self._check(self._http.post(path, json=body))

    def _until(self, deadline: float, call: Any) -> dict:
        """`call()` until it answers: a lost connection, or the key's previous request still
        waiting, is tried again until `deadline`. Safe for a create: the pool takes the same key
        hash as the same request, so a create whose answer was lost is never made twice."""
        while True:
            try:
                return call()
            except httpx.TransportError:
                pass
            except PoolRequestError as exc:
                if exc.status_code != 429:
                    raise
            if time.monotonic() >= deadline:
                raise PoolError(f"the pool could not be asked within the time allowed ({self.base_url})")
            time.sleep(self._poll_s)

    def _ask(self, body: dict, timeout_s: float, path: str = "/pool/provisioning/requests") -> dict:
        deadline = time.monotonic() + timeout_s
        request_id = self._until(deadline, lambda: self._post(path, body))["request_id"]
        while True:
            answered = self._until(deadline, lambda: self._get(f"/pool/provisioning/requests/{request_id}"))
            if answered["state"] == "refused":
                raise WorkloadRefused((answered.get("answer") or {}).get("detail") or "refused")
            if answered["state"] == "done":
                return answered["answer"]
            if time.monotonic() >= deadline:
                # A create answered after this is still bounded: unused, it is ended at its idle cutoff.
                raise PoolError(f"the pool did not answer request {request_id} within {timeout_s:g}s")
            time.sleep(self._poll_s)

    @staticmethod
    def _body(model: Optional[str], latency_s: Optional[float], parallel: Optional[int], hours: float,
              max_spend: Optional[float], machines: str, idle_end_minutes: Optional[float],
              models: Optional[Mapping[str, Mapping[str, Any]]] = None, placement: str = "auto",
              bursts: Optional[Mapping[str, Any]] = None, serve: Optional[Mapping[str, Any]] = None,
              profile: Optional[str] = None, max_run_s: Optional[Union[float, str]] = None) -> dict:
        """One model — `model`, `latency_s`, `parallel`, and optionally `max_run_s` — or several, each
        with its own target: `models={"chat": {"latency_s": 20, "parallel": 16, "max_run_s": 120},
        "embed": {...}}` (D118). `parallel` 0 is a model served by hosted APIs alone, which needs no
        `latency_s` (D165); nor does a model that only makes clips. Any other does, and the pool, which
        knows which is which, refuses it without. `max_run_s` is the longest one run of the model may take before the pool
        stops it and answers `504 run_limit_exceeded` (D314): seconds, or "unlimited"; unset, none."""
        if (model is None) == (models is None):
            raise ValueError("name one model, or several with models= — not both, not neither")
        if models is not None and max_run_s is not None:
            raise ValueError("with models=, give each model its own max_run_s inside models")

        def target(name: str, latency: Any, answers: Any, longest: Any) -> dict[str, Any]:
            if answers is None:
                raise ValueError(f"{name!r} needs parallel (0: hosted APIs alone)")
            entry: dict[str, Any] = {"model": name, "parallel": answers}
            if latency is not None:
                entry["latency_s"] = latency
            if longest is not None:
                entry["max_run_s"] = longest  # checked by the pool, which says what it takes
            return entry

        if models is not None:
            listed = []
            for name, wanted in models.items():
                if not isinstance(wanted, Mapping):
                    raise ValueError(f"models[{name!r}] is {{latency_s, parallel, max_run_s}}")
                listed.append(target(name, wanted.get("latency_s"), wanted.get("parallel"), wanted.get("max_run_s")))
            body: dict[str, Any] = {"models": listed, "placement": placement}
        else:
            body = target(model, latency_s, parallel, max_run_s)
        body.update({"hours": hours, "machines": machines})
        if max_spend is not None:
            body["max_spend"] = max_spend
        if idle_end_minutes is not None:
            body["idle_end_minutes"] = idle_end_minutes
        if bursts is not None and serve is not None:
            raise ValueError("send bursts or serve, not both: bursts are shorthand for a serving plan's when_full")
        if bursts is not None:
            body["bursts"] = dict(bursts)
        if serve is not None:
            body["serve"] = dict(serve)
        if profile is not None:
            body["profile"] = profile
        return body

    def plan_workload(self, model: Optional[str] = None, *, latency_s: Optional[float] = None,
                      parallel: Optional[int] = None, hours: float, max_spend: Optional[float] = None,
                      models: Optional[Mapping[str, Mapping[str, Any]]] = None, placement: str = "auto",
                      machines: str = "roi", bursts: Optional[Mapping[str, Any]] = None,
                      serve: Optional[Mapping[str, Any]] = None, profile: Optional[str] = None,
                      max_run_s: Optional[Union[float, str]] = None, timeout_s: float = 120.0) -> dict:
        """What creating it would do — its start, its first host, its price. Spends nothing."""
        body = {"kind": "plan", **self._body(model, latency_s, parallel, hours, max_spend, machines, None,
                                             models, placement, bursts, serve, profile, max_run_s)}
        return self._ask(body, timeout_s)["plan"]

    def workload(self, model: Optional[str] = None, *, latency_s: Optional[float] = None,
                 parallel: Optional[int] = None, hours: float, max_spend: Optional[float] = None,
                 models: Optional[Mapping[str, Mapping[str, Any]]] = None, placement: str = "auto",
                 machines: str = "roi", idle_end_minutes: Optional[float] = None, certs: bool = False,
                 bursts: Optional[Mapping[str, Any]] = None, serve: Optional[Mapping[str, Any]] = None,
                 profile: Optional[str] = None, max_run_s: Optional[Union[float, str]] = None,
                 wait_until: str = "created", timeout_s: float = 1800.0) -> Workload:
        """Create a workload and hand back a `Workload` bound to it — a context manager that ends
        it on leaving. One model, or several with `models=` — each with its own latency target and
        answers at once, placed on the pool's hosts as it prices cheaper (D118). `wait_until` is
        "created" (return at once; it may be served on shared hosts while its own come up) or
        "serving" (wait until every model has hosts of its own).

        `bursts={"hosted": {"after_s": 5, "budget": {"per_day": 20, "per_month": 300}}}` lets a
        request that waited `after_s` for one of its machines go to a hosted API the pool has,
        paid per token from that budget, within the key's grant (D165). Each such answer says
        what it cost: `reply.cost_usd`. `"rented": {"after_min": 10, "max_hosts": 2, "budget":
        {"per_day": 30}}` rents up to that many hosts beyond the ones `parallel` sizes, once its
        load has stayed above them for `after_min` minutes, paid from `max_spend` — which must
        hold it — within that budget; they are given up first when the load falls.

        `serve=` is a serving plan in place of `bursts` (S19): where its requests go and when —
        `{"until_ready": ["shared", {"hosted": {"budget": {"per_day": 10}}}]}` covers its start,
        and a replacement while it serves, with a free machine of the pool, then a hosted API,
        until its own machines are ready; `"when_full": [...]` is what `bursts` says. A source
        the key's grant does not allow is refused.

        `parallel=0` serves a model by hosted APIs alone — no machine is rented or borrowed for
        it, and it needs a hosted burst; a model no machine can run (a closed model) is always
        asked for this way. A workload whose every model is so rents nothing: it takes no
        `max_spend`, and serves from the start.

        A model that only makes clips needs no `latency_s`; its `parallel` is how many clips are made at
        once, one on each machine.

        `profile=` names one of the pool's model profiles: its hosts are bought as that profile,
        fetching its builds and running its engine — how a model the pool's default engine has no
        build of is rented. The profile must hold every model named; without one, each model takes
        the build of the pool's default rented engine.

        `max_run_s=` (one model; with `models=`, each model's own) is the longest one run of the
        model may take on its engine, from when the pool sends it there until its answer has all
        come back: past it the pool stops the model and answers `504 run_limit_exceeded`, or cuts a
        stream already begun (D314). Seconds, or "unlimited"; unset, no limit."""
        if wait_until not in ("created", "serving"):
            raise ValueError("wait_until is 'created' or 'serving'")
        key = "gpmw_" + secrets.token_hex(32)
        body = {"kind": "create", "key_hash": hashlib.sha256(key.encode()).hexdigest(),
                **self._body(model, latency_s, parallel, hours, max_spend, machines, idle_end_minutes,
                             models, placement, bursts, serve, profile, max_run_s)}
        private_pem = None
        if certs:
            private_pem, body["csr"] = _certificate_request()
        answer = self._ask(body, timeout_s)
        name = answer["workload"]
        cert_dir = None
        verify: Any = ssl.create_default_context(cafile=self._verify) if isinstance(self._verify, str) else self._verify
        if certs:
            if not answer.get("certificate"):
                raise WorkloadRefused("the pool did not sign a certificate for this workload")
            cert_dir = Path(tempfile.mkdtemp(prefix="gpm-workload-"))
            os.chmod(cert_dir, 0o700)
            (cert_dir / "client.pem").write_text(answer["certificate"])
            key_path = cert_dir / "client.key"
            handle = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(handle, "wb") as out:
                out.write(private_pem or b"")
            context = (ssl.create_default_context(cafile=self._verify) if isinstance(self._verify, str)
                       else ssl.create_default_context())
            context.load_cert_chain(str(cert_dir / "client.pem"), str(key_path))
            verify = context
        client = PoolClient(self.base_url, api_key=key,
                            transport=pool_transport(transport=httpx.HTTPTransport(verify=verify)))
        workload = Workload(self, name, key, answer, client, cert_dir)
        if wait_until == "serving":
            try:
                workload.wait_until_serving(timeout_s=timeout_s)
            except BaseException:
                workload.end()
                raise
        return workload

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "WorkloadProvisioner":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
