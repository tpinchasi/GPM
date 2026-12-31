"""What the router process holds: the engine, the dispatcher, and its view of the host table.

Hosts, tunnels and probing belong to the supervisor now (docs/spec/supervisor.md §1). The
router reads what the supervisor published and keeps serving from it even when the supervisor
is gone.
"""

from __future__ import annotations

import dataclasses
import secrets
import threading
from pathlib import Path
from typing import Any, Optional

import httpx

from . import picture_links, run_limits, voices, whole_answer
from .catalog import carried_words, for_engine, select_variant, takes
from .config import HostedBurst, PoolConfig, Variant
from .db import Database, HostCounters, HostTable, RequestLog
from .engines import (
    GUIDANCE,
    NO_SOUND,
    SAID_ONLY_INPUTS,
    SPEECH_TRACK,
    UNGUIDED,
    Engine,
    get_engine,
    kinds_of,
)
from .models import Host, HostState
from .router.affinity import Affinity
from .router.answers import AnswerCache, catalog_build
from .router.budgets import HostedBudgets
from .router.dispatch import Dispatcher, Need
from .router.registry import HostRegistry

#: What a build the catalog does not list serves and takes: chat and embeddings, nothing stated.
_UNLISTED: tuple[frozenset[str], Optional[frozenset[str]], bool] = (frozenset({"chat", "embed"}), None, False)


@dataclasses.dataclass(frozen=True)
class _Holder:
    """A build some host could hold: a configured host by its id, or (None) one the pool rents."""

    host_id: Optional[str]
    tag: str
    kinds: frozenset[str]
    accepts: Optional[frozenset[str]]
    #: Its catalog entry says it draws without guidance (D326).
    unguided: bool = False


def open_database(config: PoolConfig, path: Optional[str | Path] = None) -> Database:
    return Database(path or config.request_log)


class RouterState:
    def __init__(self, config: PoolConfig, database: Database):
        self.config = config
        self.db = database
        # Every engine this pool runs (D93). The pool's own is first and remains "the engine"
        # for anything that asks without naming a host.
        self.engines: dict[str, Engine] = {
            name: get_engine(name) for name in config.engines_in_use()
        }
        self.engine: Engine = self.engines[config.engine]
        self.app_hashes = config.auth.app_hashes()
        #: The key this router's own plan chat sends its requests with (S19, D204): made here,
        #: held only in this process's memory, used only over an in-process transport, and read
        #: as the app `console` — never written anywhere, so nothing outside can send it.
        self.internal_key = secrets.token_urlsafe(32)
        #: This router, as the chat's claims name it.
        self.router_id = f"router-{secrets.token_hex(4)}"
        self.dispatcher = Dispatcher([])
        #: Which host last answered each session (D244): this router's memory alone.
        self.affinity = Affinity()
        #: Answers kept for a session (D245); where is the configuration's to say at each use.
        self._answers: Optional[AnswerCache] = None
        self._answers_off_for: Any = None
        self._build_words_for: Any = None
        self._build_words: dict[str, str] = {}
        self._voices: Optional[voices.VoiceStore] = None
        self.registry = HostRegistry(
            config, HostTable(database), HostCounters(database), self.dispatcher
        )
        self.log = RequestLog(database)
        #: Request bytes held right now — being read, queued, in flight, kept for a resend (D144).
        self.held_bytes = 0
        self._learn_builds(config)
        #: What each workload has spent on hosted APIs and holds for requests in flight (D166);
        #: loaded from the request log when the router starts.
        self.budgets = HostedBudgets()
        #: What fetches the pictures a provider answered with a link (S21, `picture_links`): its
        #: own client, never a host's, so no host's key or address goes with it.
        self.link_client = httpx.AsyncClient(timeout=picture_links.FETCH_TIMEOUT_S, follow_redirects=False,
                                             trust_env=False, limits=httpx.Limits(max_keepalive_connections=0))
        #: Each workload's hosted burst, parsed from the policy it was read with.
        self._bursts: dict[str, tuple[Any, Any]] = {}
        #: Each workload's serving plan, parsed from the policy it was read with (S19).
        self._plans: dict[str, tuple[Any, Any]] = {}
        self._shorthands: dict[str, tuple[Any, bool, Any]] = {}

    def answers(self) -> Optional[AnswerCache]:
        """The answer cache where the operator has it on, in the directory the configuration names
        now — beside the database unless it says otherwise."""
        settings = self.config.pool.answer_cache
        directory = Path(settings.directory) if settings.directory else self.db.path.parent / "answer-cache"
        if not settings.enabled:
            if self._answers_off_for is not self.config:
                # Turned off (or never on): what was kept is removed, once for this configuration,
                # off the request's path. Nothing is there to remove where it was never on.
                self._answers_off_for = self.config
                self._answers = None
                if (directory / "v1").is_dir():
                    threading.Thread(target=AnswerCache(directory).clear, daemon=True).start()
            return None
        if self._answers is None or self._answers.directory != directory:
            self._answers = AnswerCache(directory)
        return self._answers

    def voices(self) -> voices.VoiceStore:
        """The voices apps registered (S24), in the directory the configuration names now — beside
        the database unless it says otherwise. Kept whether or not registering is on: turning it
        off stops new ones, and removes nothing an app still holds the key to."""
        directory = voices.directory_for(self.config.pool.voices.directory, self.db.path)
        if self._voices is None or self._voices.directory != directory:
            self._voices = voices.VoiceStore(self.db, directory)
        return self._voices

    def build_word(self, model: str) -> str:
        """What a model's builds are, as one word (D245) — worked out once for each configuration.
        A name the catalog does not list is a build's own tag: the name is the build, and the
        word says only that."""
        if self._build_words_for is not self.config:
            self._build_words_for, self._build_words = self.config, {}
        if model not in self._build_words:
            entry = self.config.catalog.get(model)
            self._build_words[model] = (catalog_build([v.model_dump() for v in entry.variants])
                                        if entry is not None else "a build's own tag")
        return self._build_words[model]

    def hosted_burst_for(self, workload: Optional[str]) -> Any:
        """The hosted burst a request's workload may spill to (D165), or None: the shared
        workload's from the pool's configuration, a workload's from its own policy — read with
        the workload table, in the background, and parsed once per version of it."""
        if workload is None:
            return self.config.pool.bursts.hosted
        spec = self.registry.workloads.get(workload)
        raw = (spec.policy or {}).get("hosted") if spec is not None else None
        if not raw:
            return None
        cached = self._bursts.get(workload)
        if cached is not None and cached[0] is raw:
            return cached[1]
        try:
            burst = HostedBurst.model_validate(raw)
        except ValueError:
            burst = None  # written by a newer supervisor, or damaged: no spill rather than a guess
        self._bursts[workload] = (raw, burst)
        return burst

    def run_limit_for(self, workload: Optional[str], model: str) -> Optional[float]:
        """How long one run of `model` may take on its engine for a request of `workload`, in
        seconds — None for no limit (D314): a workload's own for that model, given when it was made;
        the shared workload's from the pool's file (`pool.max_run_s`). A request naming one of the
        model's builds by its tag (hosts-routing-capacity.md §4.1) is held to the model's limit:
        naming the build is no way around it. Read from what the router already holds."""
        if workload is None:
            return run_limits.seconds(self.shared_run_limit(model))
        spec = self.registry.workloads.get(workload)
        if spec is None:
            return None
        target = spec.target(model)
        if target is None:
            named = next((m for m, tag in spec.builds.items() if tag == model), None)
            target = spec.target(named) if named is not None else None
        return target.max_run_s if target is not None else None

    def limits_on(self, workload: Optional[str], model: str, host: Host,
                  tag: str) -> tuple[Optional[float], whole_answer.Wait]:
        """For a request for `model` sent to `host` as its build `tag` (D321): how long its run may
        take — None for no limit — and how long the router waits for it whole. The host's entry for
        the model it runs there wins over the model's own limit (`run_limit_for`); unset on both, the
        wait is learned (`whole_answer`). Read from what the router already holds: its configuration,
        the workloads and what the supervisor last published — never the request log."""
        host_limit = self.host_run_limit(host, tag)
        model_limit = self.run_limit_for(workload, model)
        wait = whole_answer.wait_for(
            self.config.pool, self.registry.learned, host_id=host.host_id, tags=(tag,), host_limit=host_limit,
            model_limit=model_limit,
            model_source=whole_answer.SET_ON_WORKLOAD if workload is not None else whole_answer.SET_IN_POOL_FILE)
        run_limit = run_limits.seconds(host_limit) if host_limit is not None else model_limit
        return run_limit, wait

    def host_run_limit(self, host: Host, tag: str) -> Optional[run_limits.Setting]:
        """The longest one run of build `tag` may take on `host`, where the host's `models` entry for
        the model it is a build of says (D321): seconds or `unlimited`; None where it says nothing, and
        on a host the pool's file does not name. The entry is the model that runs there — a
        substitute's own (D202), as how long it takes is the host's and that model's."""
        host_config = self.registry.host_config(host.host_id)
        if host_config is None:
            return None
        name = whole_answer.model_on(host.variants, tag)
        return host_config.run_limit_of(name) if name is not None else None

    def whole_answer_waits(self, workload: Optional[str], models: list[str]) -> dict[str, float]:
        """Each model's wait for a whole answer as an app is told it (D321): the longest over the
        hosts that serve it to this workload — an app cannot know which will answer — or, where none
        does yet, the wait it would have on a host it has never answered on."""
        waits: dict[str, float] = {}
        spec = self.registry.workloads.get(workload) if workload is not None else None
        source = whole_answer.SET_ON_WORKLOAD if workload is not None else whole_answer.SET_IN_POOL_FILE
        for model in models:
            found = [self.limits_on(workload, model, host, variant.tag)[1].seconds
                     for host in self.hosts if host.workload in (None, workload)
                     for variant in host.variants.get(model, ())]
            if not found:
                entry = self.config.catalog.get(model)
                tags = ([spec.builds[model]] if spec is not None and model in spec.builds
                        else [v.tag for v in entry.variants] if entry is not None else [model])
                found = [whole_answer.wait_for(
                    self.config.pool, self.registry.learned, host_id=None, tags=tags, host_limit=None,
                    model_limit=self.run_limit_for(workload, model), model_source=source).seconds]
            waits[model] = round(max(found), 1)
        return waits

    def shared_run_limit(self, model: str) -> Optional[run_limits.Setting]:
        """The shared workload's limit for `model` as the pool's file says it (`pool.max_run_s`):
        seconds, `unlimited`, or None where it says nothing — for a model of the set, or a build of
        one named by its tag."""
        limits = self.config.pool.max_run_s
        if not limits:
            return None
        if model in limits or model in self.config.pool.model_set:
            return limits.get(model)
        for name in self.config.pool.model_set:
            entry = self.config.catalog.get(name)
            if name in limits and entry is not None and any(v.tag == model for v in entry.variants):
                return limits[name]
        return None

    def plan_for(self, workload: Optional[str]) -> Any:
        """A workload's serving plan (S19), or None where its policy carries none — parsed once
        per version of the policy. One a newer supervisor wrote that this router cannot read is
        no plan at all: today's fields route it, and they bound every dollar it may spend."""
        from .serving_plan import PlanRefused, parse_serve

        spec = self.registry.workloads.get(workload) if workload is not None else None
        raw = (spec.policy or {}).get("serve") if spec is not None else None
        if not raw:
            return None
        cached = self._plans.get(workload)
        if cached is not None and cached[0] is raw:
            return cached[1]
        try:
            plan = parse_serve(raw)
        except PlanRefused:
            plan = None
        self._plans[workload] = (raw, plan)
        return plan

    def shorthand_for(self, workload: str) -> Any:
        """The plan a workload's own fields mean (S19, §14.1), for labelling its answers' routes —
        made once per version of its policy, never on a request's path more than that."""
        from .serving_plan import from_bursts

        spec = self.registry.workloads.get(workload)
        policy = (spec.policy or {}) if spec is not None else {}
        may_borrow = bool((getattr(spec, "plan", None) or {}).get("may_borrow", True))
        cached = self._shorthands.get(workload)
        if cached is not None and cached[0] is policy and cached[1] == may_borrow:
            return cached[2]
        plan = from_bursts(policy, may_borrow)
        self._shorthands[workload] = (policy, may_borrow, plan)
        return plan

    def price_of(self, tag: str) -> Any:
        """A catalogued build's price, where it is a hosted build (D164)."""
        variant = self._by_tag.get(tag)
        return variant.price if variant is not None else None

    def thinking_of(self, tag: str) -> Any:
        """A catalogued build's thinking default (D187), or None for the engine's own."""
        variant = self._by_tag.get(tag)
        return variant.thinking if variant is not None else None

    def steps_of(self, tag: str) -> Optional[int]:
        """The steps a catalogued picture or clip build draws at where a request names none
        (D327), or None for its pipeline's own. One tag under two names states one
        (`_one_build_one_declaration`), so any copy says it."""
        variant = self._by_tag.get(tag)
        return variant.steps if variant is not None else None

    def _learn_builds(self, config: PoolConfig) -> None:
        """What each build does and takes, which builds of each name some host could hold, and
        what each engine serves — read from configuration and the engines already loaded, once
        per configuration, never from the published host rows. A request only looks up what was
        learned here: nothing on the request path loads an engine or walks the catalog (D143)."""
        traits = config.build_traits()
        self.dispatcher.traits = lambda tag: traits.get(tag, _UNLISTED)
        #: What each engine this pool runs serves (D142), from the engine itself.
        self._engine_kinds = {name: kinds_of(engine) for name, engine in self.engines.items()}
        #: Every catalogued build by its tag — the last listed wins, as in `build_traits`.
        self._by_tag = {variant.tag: variant for entry in config.catalog.values() for variant in entry.variants}
        #: Which builds each configured host could hold, by tag: a build of a model it holds, for
        #: its engine, of a kind its engine serves. What its platform requires is not asked — an
        #: agent may find the platform later — so this errs towards a host that could.
        self._host_tags: dict[str, frozenset[str]] = {}
        for host in config.hosts:
            if host.disabled:
                continue
            # Under `auto` either engine's builds (D161): which one the host runs is its agent's
            # to say, and this errs towards a host that could.
            engines = config.engines_of(host)
            self._host_tags[host.id] = frozenset(
                variant.tag
                for name in config.models_held_by(host)
                for variant in self._builds_of(name)
                if any(self._engine_takes(engine, variant) for engine in engines)
            )
        # Every engine the pool rents machines of (D211): a request is held by a rented host where
        # any of them could serve a build of it.
        self._rented_engines = tuple(config.rented_engines()) if config.rented is not None else ()
        # Where the pool rents by profile, a rented machine holds only a rented profile's builds:
        # a build no profile names is never bought, whatever engine could serve it. A workload's
        # own models are rented outside profiles, so they keep the engine's rule.
        # Where the pool rents by profile, a rented machine holds a model only as some profile names
        # it — any defined one, as a workload may name any — or as a workload without a profile would
        # rent it: `rented.engine`'s first build of a model it may ask for. Matched by model and build.
        rented = config.rented
        self._rented_pairs: Optional[frozenset[tuple[str, str]]] = None
        if rented is not None and rented.rent_profiles and rented.set_up:
            from .catalog import workload_build

            pairs = {(model, build) for models in rented.model_profiles.values() for model, build in models.items()}
            for model in [*config.pool.model_set, *(n for n, e in config.catalog.items() if e.workloads_only)]:
                chosen = workload_build(config, model)  # the workload's own rule, not a copy of it
                if chosen is not None:
                    pairs.add((model, chosen.tag))
            self._rented_pairs = frozenset(pairs)
        self._models_of_tag: dict[str, frozenset[str]] = {}
        for model, entry in config.catalog.items():
            for variant in entry.variants:
                self._models_of_tag[variant.tag] = self._models_of_tag.get(variant.tag, frozenset()) | {model}
        #: The configured hosts that are hosted APIs: a shared request reaches one only within the
        #: pool's hosted burst (D165).
        self._hosted_ids = frozenset(host.id for host in config.hosts if host.kind == "hosted")
        #: The models a machine rented for the shared workload holds — what an app key's lease
        #: rents for: its rented profiles', or the set's (`rented.models` where it is spread). None
        #: while the pool rents nothing at all: renting not set up (D172), or no host allowed.
        self._rented_for_shared: Optional[frozenset[str]] = (
            frozenset(config._rented_models())
            if rented is not None and rented.set_up and config.limits.max_rented_hosts > 0 else None
        )
        #: Of those, the models no machine of the operator's in service holds (D315): a request for
        #: one, with no ready machine to serve it, is what the shared lease rents a machine for —
        #: by the same rule the supervisor reads, so what the app is told is what it acts on.
        self._only_rented = frozenset(config.models_only_rented())
        #: And what each machine the shared lease could rent for one would hold of it: a request is
        #: told a machine is coming only where every such machine would serve it.
        self._only_rented_machines = {model: config.rented_machines_for(model) for model in self._only_rented}
        # Every name a request can reach a host by — catalogued names, build tags, the model
        # set's own names — judged now. A name learned some other way is judged when asked,
        # from the same learned facts.
        names = set(config.catalog) | set(self._by_tag) | set(config.pool.model_set)
        self._judged = {name: self._judge(name) for name in names}
        self._holders = {name: self._holders_of(name) for name in names}

    # --- what was learned, read per request ---

    def _builds_of(self, name: str) -> list[Variant]:
        """The builds a request naming this is judged by (D143), found in the order dispatch
        resolves a name (`Dispatcher.variant_for`): a catalogued name's own builds; else the one
        build a tag names; else an uncatalogued name as its own one build, which states nothing."""
        entry = self.config.catalog.get(name)
        if entry is not None:
            return list(entry.variants)
        if name in self._by_tag:
            return [self._by_tag[name]]
        return [Variant(tag=name)]

    def hosted_clips(self, name: str) -> tuple[Optional[Engine], list[Variant]]:
        """The hosted engine a model's clips are made by, and its builds that make them
        (D340); (None, []) where the pool's own machines make them, or nothing does. A
        model's clip builds are all hosted or none, on one engine (`PoolConfig`'s rule)."""
        builds = [v for v in self._builds_of(name) if v.hosted and "video" in v.kinds()
                  and self._engine_takes(v.engine, v)]
        engine = self.engines.get(builds[0].engine) if builds and builds[0].engine else None
        if engine is None or not callable(getattr(engine, "video_limits", None)):
            return None, []
        return engine, builds

    def _engine_takes(self, engine: Optional[str], variant: Variant) -> bool:
        return engine in self._engine_kinds and for_engine(variant, engine) and bool(
            variant.kinds() & self._engine_kinds[engine]
        )

    def _judge(self, name: str) -> tuple[tuple[frozenset[str], Optional[frozenset[str]], bool], ...]:
        """(kinds, accepts, unguided) of every build of the name that some engine this pool runs
        could serve — `PoolConfig.builds_reachable`'s rule, with the engines already loaded."""
        return tuple(
            (variant.kinds(), variant.accepts(), variant.unguided is True)
            for variant in self._builds_of(name)
            if any(self._engine_takes(engine, variant) for engine in self._engine_kinds)
        )

    def _holders_of(self, name: str) -> tuple[_Holder, ...]:
        found = [
            _Holder(host_id, variant.tag, variant.kinds(), variant.accepts(), variant.unguided is True)
            for variant in self._builds_of(name)
            for host_id, tags in self._host_tags.items()
            if variant.tag in tags
        ]
        if self._rented_engines:
            found += [
                _Holder(None, variant.tag, variant.kinds(), variant.accepts(), variant.unguided is True)
                for variant in self._builds_of(name)
                if (self._rented_holds(name, variant.tag) if self._rented_pairs is not None
                    else any(self._engine_takes(engine, variant) for engine in self._rented_engines))
            ]
        return tuple(found)

    def _rented_holds(self, name: str, tag: str) -> bool:
        """Whether a rented machine could hold this build of what a request names (D211): the model
        is the name where it is catalogued, else whichever models list the tag, else the name."""
        models = {name} if name in self.config.catalog else (self._models_of_tag.get(tag) or {name})
        return any((model, tag) in self._rented_pairs for model in models)

    def a_lease_would_help(self, model: str) -> bool:
        """Whether an open lease of the shared workload could change `no_lease_for`'s answer for
        this model: the pool rents machines that would hold it, or a rented machine of the shared
        workload holds it. Where neither, a fresh look at the lease table cannot help."""
        if self._rented_for_shared is not None and (
                model in self._rented_for_shared
                or any(m in self._rented_for_shared for m in self._models_of_tag.get(model, ()))):
            return True
        return any(
            host.workload is None and host.kind.startswith("rented")
            and host.state not in (HostState.DISABLED, HostState.DRAINING)
            and (model in host.variants or model in host.literal_variants)
            for host in self.hosts
        )

    def no_lease_for(self, model: str, *, may_use_hosted: bool, now: Optional[float] = None) -> Optional[str]:
        """Why only an operator can let the shared workload's request for this model be served —
        the detail of `503 no_lease` — or None where waiting may still help (app contract §2).

        Waiting may help while any of these holds: a configured machine host of the pool holds the
        model, in whatever state unless out of service, for one unreachable may come back
        (`hosts_unreachable`); a hosted
        API holds it and the request may reach one through the pool's hosted burst; a rented
        machine holds it, or the pool rents machines that would, and a lease of the shared
        workload that may rent is open — however new, before its first machine exists. Only the
        router's own snapshot is read: nothing here touches the database.
        """
        holders = self._holders.get(model)
        if holders is None:
            holders = self._holders_of(model)
        for holder in holders:
            if holder.host_id is not None and (holder.host_id not in self._hosted_ids or may_use_hosted):
                return None
        lease_open = self.registry.shared_lease_may_rent(now)
        for host in self.hosts:
            if host.workload is not None or host.state in (HostState.DISABLED, HostState.DRAINING):
                continue
            if model not in host.variants and model not in host.literal_variants:
                continue
            if host.hosted:
                if may_use_hosted:
                    return None
            elif host.kind.startswith("rented"):
                if lease_open:
                    return None  # without a lease it is parked or leaving: nothing restarts it
            else:
                return None  # the operator's own machine, published as holding it
        rentable = self._rented_for_shared is not None and (
            model in self._rented_for_shared
            or any(m in self._rented_for_shared for m in self._models_of_tag.get(model, ())))
        held = f"no host that may serve this request holds {model!r}"
        if rentable and lease_open:
            named = {model} if model in self.config.catalog else self._models_of_tag.get(model) or {model}
            why = [self.registry.not_rented.get(name) for name in sorted(named)]
            if None in why:
                return None
            return f"{held}, and {why[0]}. Waiting cannot help until an operator saves one"
        if rentable:
            return (f"{held}; only a machine the pool rents could, and no lease that may rent is open. "
                    "Waiting cannot help until an operator opens one")
        if self._rented_for_shared is None:
            return f"{held}, and this pool rents no machines. Waiting cannot help until an operator acts"
        return (f"{held}, and no machine this pool rents would hold it. Waiting cannot help until an "
                "operator acts")

    def machine_starting_for(self, need: Need, now: Optional[float] = None) -> Optional[str]:
        """The detail of `503 machine_starting` (D315) — or None, where the request is answered as
        before. Said where the shared workload's request found no machine to take it and only a
        machine its lease rents could serve the model: none of the operator's in service holds it
        (`models_only_rented`), no hosted API the request may reach holds it, every machine the
        lease could rent for it would serve this request — its path's engine, kind, inputs, schema
        and runtime class — no machine the pool rents is ready holding it, and a lease of the
        shared workload that may rent is open. The refusal is what the supervisor counts as asking
        for a machine for the model. Only the router's own snapshot is read: nothing here touches
        the database."""
        model, may_use_hosted = need.model, need.hosted_after is not None
        # A name as dispatch reads it: a model first, else the models a build's tag is of.
        named = {model} if model in self.config.catalog or model in self._only_rented else set(
            self._models_of_tag.get(model, ()))
        asked = named & self._only_rented
        if not asked or asked != named:
            return None
        for name in asked:
            machines = self._only_rented_machines.get(name) or []
            if not machines:
                return None
            for engine, builds in machines:
                if model != name:
                    builds = tuple(b for b in builds if b.tag == model)  # a build named by its tag
                if need.engines and engine not in need.engines:
                    return None
                if select_variant(builds, frozenset(b.tag for b in builds), wants_schema=need.wants_schema,
                                  runtime_class_pin=need.runtime_class_pin, kind=need.kind, inputs=need.inputs,
                                  traits=self.dispatcher.traits) is None:
                    return None  # a machine it could rent would not take it: answered as before
        holders = self._holders.get(model)
        if holders is None:
            holders = self._holders_of(model)
        if any(holder.host_id is not None and (holder.host_id not in self._hosted_ids or may_use_hosted)
               for holder in holders):
            return None  # a source of the operator's holds it: waited for, as before
        if not self.registry.shared_lease_may_rent(now):
            return None  # `no_lease` says why, where nothing else may serve it
        coming = []
        for host in self.hosts:
            if host.workload is not None or host.state in (HostState.DISABLED, HostState.DRAINING):
                continue
            if model not in host.variants and model not in host.literal_variants:
                continue
            if host.hosted:
                if may_use_hosted:
                    return None
                continue
            if not host.kind.startswith("rented") or host.state is HostState.READY:
                # The operator's own machine, or a rented one ready that holds it: this request was
                # refused for something else about it, and is answered as before.
                return None
            coming.append(host.host_id)
        if coming:
            return (f"no machine is ready to serve {model!r} yet: {', '.join(sorted(coming))}, rented for it, "
                    "is starting — a machine takes minutes to be ready")
        # The lease's caps are the supervisor's to weigh (D315): where one refuses, its decision
        # log says which, and the app is still told to wait — a machine may free, or the operator act.
        return (f"no machine serves {model!r} now, and only one the pool rents could: it is starting one for "
                "it under its open lease, as the lease's caps allow — a machine takes minutes to be ready")

    def machine_could_serve(self, need: Need) -> bool:
        """Whether any machine of the pool — never a hosted API — could ever serve this request's
        model, or a substitute it may be answered by: what `hosted_budget_spent` is said final by
        where not (D378). Counted: the request's workload's own machine hosts, configured,
        declared or rented, in any state but out of service; the shared workload's it may use —
        all of them for a shared request, those it may borrow or reserves (`steady_kinds`) for a
        workload's; the operator's configured machines that could hold the model, for a shared
        request; and machines the pool could rent for it — the shared workload's rented models
        (whether or not a lease is open now: an operator may open one), a workload's own models
        served on machines; and, for a workload with a serving plan, the shared workload's machines
        of the kinds its plan reserves or its stop-gap borrows (where it may borrow), ready or not.
        A request kept off rented machines counts none of them. Errs towards a machine that could:
        a wrong "could" only keeps today's answer, which is waited out. Only the router's own
        snapshot is read."""
        no_rented = "rented" in need.kept_off
        # A workload with a serving plan may be served on the operator's machines it reserves or
        # its stop-gap borrows (S19) — counted whether or not they are ready: `need.reserved` is
        # scaled to what is ready now, so a reserved machine down says nothing there.
        from .serving_plan import HOST_KINDS

        plan = self.plan_for(need.workload) if need.workload is not None else None
        plan_kinds: set[str] = set()
        plan_any = False
        if plan is not None:
            for source in plan.reserve:
                plan_kinds |= set(HOST_KINDS.get(source, ()))
            spec = self.registry.workloads.get(need.workload)
            if (getattr(spec, "plan", None) or {}).get("may_borrow", True):
                for source in plan.borrows():
                    plan_any = plan_any or source == "shared"
                    plan_kinds |= set(HOST_KINDS.get(source, ()))
        names = {need.model, *(m for m, _ in need.substitutes)}
        models = set(names)
        for name in names:
            models |= set(self._models_of_tag.get(name, ()))
        for host in self.hosts:
            if host.hosted or host.state is HostState.DISABLED:
                continue
            if no_rented and host.kind.startswith("rented"):
                continue
            if not any(m in host.variants or m in host.literal_variants for m in names):
                continue
            if host.workload == need.workload:
                return True
            if need.workload is not None and host.workload is None and (
                    plan_any or host.kind in plan_kinds or host.kind in dict(need.reserved)
                    or host.kind in need.steady_kinds
                    or (need.may_borrow and (need.borrow_kinds is None or host.kind in need.borrow_kinds))):
                return True
        if need.workload is None:
            for name in names:
                holders = self._holders.get(name)
                if holders is None:
                    holders = self._holders_of(name)
                if any(h.host_id is not None and h.host_id not in self._hosted_ids for h in holders):
                    return True
            return not no_rented and self._rented_for_shared is not None and bool(models & self._rented_for_shared)
        spec = self.registry.workloads.get(need.workload)
        if spec is None:
            return False
        for model in models:
            target = spec.target(model)
            if target is not None and target.on_machines and (not spec.rents_base or not no_rented):
                return True  # its own machines, rented for it or the operator's reserved for it
        return False

    def reachable_through(self, model: str, kind: str, engines: frozenset[str]) -> bool:
        """Whether a build of the model that these engines could serve does this kind: whether a
        request can be served without translation, by hosts that speak its format (S12)."""
        return any(
            kind in variant.kinds() and any(self._engine_takes(engine, variant) for engine in engines)
            for variant in self._builds_of(model)
        )

    def refusal_for(self, model: str, kind: str, inputs: frozenset[str]) -> Optional[tuple[str, str]]:
        """Why no host this pool has or rents could ever serve this, or None (D143). Waiting cannot
        help such a request, so it is refused at once rather than queued into a `503`."""
        builds = self._judged.get(model)
        if builds is None:
            builds = self._judge(model)
        doing = [(accepts, unguided) for kinds, accepts, unguided in builds if kind in kinds]
        if not doing:
            return "kind_not_served", (
                f"no build of {model!r} that this pool's hosts could hold serves {kind}; ask the operator "
                "for a model that does"
            )
        if inputs and not any(takes(inputs, accepts, unguided) is not False for accepts, unguided in doing):
            return "input_not_accepted", (
                f"no build of {model!r} that this pool's hosts could hold accepts {carried_words(inputs)}"
            )
        return None

    def refused_for_inputs_alone(self, need: Need, exclude: frozenset[str]) -> bool:
        """Whether what the request carries is the one reason no host takes it, and waiting cannot
        change that (D143) — so `400 input_not_accepted` rather than `503 no_eligible_host`.

        Only when ready hosts would serve it without its picture, no host the pool could rent
        would take it (guidance not, by a build a ready host's engine says draws without it:
        D326), and every configured host that could hold a build taking it is ready and
        either does not hold that build or reports, through its engine, that the build does not
        take it. A host that is not ready may come back holding one that does; a host this
        request already failed on may have been the one that would. Either is a `503`, which an
        app waits out.
        """
        if exclude:
            return False
        if not self.dispatcher.eligible(dataclasses.replace(need, inputs=frozenset())):
            return False
        holders = self._holders.get(need.model)
        if holders is None:
            holders = self._holders_of(need.model)
        # The pool's configured hosts are the shared workload's: a workload's request reaches
        # them only while it may borrow (D115).
        reaches_shared = need.workload is None or need.may_borrow
        for holder in holders:
            if need.kind not in holder.kinds or takes(need.inputs, holder.accepts, holder.unguided) is False:
                continue
            if holder.host_id is None:
                if GUIDANCE in need.inputs and self._said_unguided(holder.tag):
                    continue  # its build draws without guidance on any machine, a rented one too
                if need.inputs & SAID_ONLY_INPUTS:
                    continue  # no machine is rented for a clip read as video (D334)
                if SPEECH_TRACK in need.inputs:
                    continue  # no machine is rented for a speech track in this release (D337)
                if NO_SOUND in need.inputs:
                    continue  # nor for a clip asked for without sound (D376)
                return False
            if not reaches_shared:
                continue
            host = self.registry.by_id.get(holder.host_id)
            if host is None or host.state is not HostState.READY:
                return False
            if holder.tag not in host.servable:
                if any(group and group[0].tag == holder.tag for group in host.variants.values()):
                    return False  # its build here is still coming, or failed (D277): it may take it once ready
                continue  # not on this host, and nothing fetches it because a request asked (D39)
            seen = host.observed_inputs.get(holder.tag)
            # Its engine says nothing, or says it takes it — guidance too, unless it says otherwise
            # (D326): it may be the one that takes it. A clip read as video only where its engine
            # has said so (D334).
            if takes(need.inputs, holder.accepts, holder.unguided, seen, engine_read=True) is not False:
                return False
        return True

    def workloads_machines_take(self, workload: str, tag: str, inputs: frozenset[str]) -> list[bool]:
        """For each ready machine of a workload's that serves this build, whether it takes what a job
        carries, by its catalog entry and its engine's word (D394, D143)."""
        variant = self._by_tag.get(tag) or Variant(tag=tag)
        return [takes(inputs, variant.accepts(), variant.unguided is True, host.observed_inputs.get(tag),
                      engine_read=True) is not False
                for host in self.hosts
                if host.workload == workload and host.state is HostState.READY and tag in host.servable]

    def _said_unguided(self, tag: str) -> bool:
        """Whether a ready host's engine says this build draws without guidance (D326). Its
        agent reads that from the build's own files at its pinned commit (D297), so it holds
        wherever the build runs — on a machine the pool would rent for it as well. Only that word
        is carried over: what else an engine says a build takes (D143) can depend on the engine's
        own version, and is that host's alone."""
        return any(host.state is HostState.READY and UNGUIDED in host.observed_inputs.get(tag, frozenset())
                   for host in self.registry.by_id.values())

    def take_request_bytes(self, size: int) -> bool:
        """Hold a request's bytes, unless that would pass `pool.max_held_request_mb` (D144)."""
        if self.held_bytes + size > self.config.pool.max_held_request_mb * 1_000_000:
            return False
        self.held_bytes += size
        return True

    def give_back_request_bytes(self, size: int) -> None:
        self.held_bytes = max(0, self.held_bytes - size)

    def apply(self, config: PoolConfig) -> None:
        """Serve under a configuration applied while the router runs: the model set, the
        catalog's engines, the app keys and every limit the next request reads. The listen
        address and TLS are the exception — they are the socket itself, and change only with a
        restart. Hosts come from the supervisor's table, as always."""
        self.config = config
        self.engines = {name: get_engine(name) for name in config.engines_in_use()}
        self.engine = self.engines[config.engine]
        self.app_hashes = config.auth.app_hashes()
        self.registry.apply_config(config)
        self._learn_builds(config)

    @property
    def hosts(self) -> list[Host]:
        return self.dispatcher.hosts

    def engine_of(self, host: Host) -> Engine:
        """The engine on that machine, falling back to the pool's for a host published before
        engines could differ."""
        return self.engines.get(host.engine, self.engine)

    def parser_for(self, path: str) -> Optional[Engine]:
        """Which engine's rules read a request that arrived on this path (D93).

        The **path** decides, not the host — a request must be understood before the pool knows
        where it will go. The engines shipped with the pool that serve the same path read it
        identically, by construction: they share one module for it. Where a version-1 plug-in
        shares a path with one of them, the version-2 engine reads it: a version-1 reader finds
        the model and nothing of what the request carries, and the pool's guards on pictures
        and sound — inline only, sent only to a build that takes them — rest on that reading.
        """
        serving = [engine for engine in self.engines.values() if path in engine.inference_paths()]
        for engine in serving:
            if getattr(engine, "request_facts", None) is not None:
                return engine
        return serving[0] if serving else None

    def paths(self) -> set[str]:
        """Every inference path this pool's hosts serve between them."""
        found: set[str] = set()
        for engine in self.engines.values():
            found |= engine.inference_paths()
        return found

    async def aclose(self) -> None:
        await self.registry.aclose()
        await self.link_client.aclose()
