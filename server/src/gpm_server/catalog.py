"""Model resolution: logical name → the build this host serves.

docs/spec/hosts-routing-capacity.md §4. Only names listed in the catalog are ever resolved;
anything else is passed through exactly as requested, never guessed and never pulled.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Optional, Sequence

from .config import HOSTED_ENGINE, TRAINED_ENGINES, CatalogEntry, Variant
from .engines.base import (
    CATALOG_SAID_INPUTS,
    ENGINE_SAID_INPUTS,
    GUIDANCE,
    REFERENCE_IMAGES,
    SAID_ONLY_INPUTS,
    UNGUIDED,
)

if TYPE_CHECKING:
    from .config import PoolConfig


@dataclasses.dataclass(frozen=True)
class ResolvedVariant:
    tag: str
    runtime_class: str
    enforces_schema: Optional[bool]


# The platform half of a derived runtime class. Runtime class is always derived from the
# variant and the host's platform, never typed in by hand (spec §4.3).
_PLATFORM_ORDER = ("apple-silicon", "cuda", "rocm")


def derive_runtime_class(variant: Variant, capabilities: Iterable[str], engine_name: str) -> str:
    if variant.runtime_class and variant.runtime_class != "by-platform":
        return variant.runtime_class
    caps = set(capabilities)
    platform = next((c for c in _PLATFORM_ORDER if c in caps), "unknown")
    return f"{platform}-{engine_name}"


def for_engine(variant: "Variant", engine_name: str) -> bool:
    """Is this build one the named engine can serve (D93)?

    A variant that names no engine is taken to work anywhere — which is what every catalog
    written before pools could run more than one engine means, and what a plain tag means. A
    variant that names one is offered only to hosts running it: the same model is `gemma4:26b`
    to one engine and a model-hub repository to another, and handing either to the wrong engine
    produces a host that looks ready and cannot serve. A hosted API takes only builds named for
    it (D164): they carry its price, and a plain tag is a machine's.
    """
    if engine_name == HOSTED_ENGINE or engine_name in TRAINED_ENGINES:
        # A trained model's engine, too: its builds are its own files and images (D178).
        return variant.engine == engine_name
    return variant.engine is None or variant.engine == engine_name


def variants_for_host(
    model_set: Sequence[str],
    catalog: Mapping[str, CatalogEntry],
    capabilities: Iterable[str],
    engine_name: str,
) -> dict[str, tuple[ResolvedVariant, ...]]:
    """Per logical model, the variants this host could serve, in catalog preference order.

    A model with no catalog entry has exactly one variant: its own name, passed through.
    """
    caps = set(capabilities)
    resolved: dict[str, tuple[ResolvedVariant, ...]] = {}
    for name in model_set:
        entry = catalog.get(name)
        declared = entry.variants if entry else [Variant(tag=name)]
        resolved[name] = tuple(
            ResolvedVariant(
                tag=variant.tag,
                runtime_class=derive_runtime_class(variant, caps, engine_name),
                enforces_schema=variant.enforces_schema,
            )
            for variant in declared
            if set(variant.requires) <= caps and for_engine(variant, engine_name)
        )
    return resolved


def literal_variants_for_host(
    model_set: Sequence[str],
    catalog: Mapping[str, CatalogEntry],
    capabilities: Iterable[str],
    engine_name: str,
) -> dict[str, ResolvedVariant]:
    """Every tag this pool knows by name, for requests that name a build explicitly.

    An explicit variant tag is taken literally and is eligible only where that tag is
    resident — residency, not the `requires` list, is the test (spec §4.1).
    """
    caps = set(capabilities)
    literal: dict[str, ResolvedVariant] = {}
    for name in model_set:
        entry = catalog.get(name)
        declared = entry.variants if entry else [Variant(tag=name)]
        for variant in declared:
            literal[variant.tag] = ResolvedVariant(
                tag=variant.tag,
                runtime_class=derive_runtime_class(variant, caps, engine_name),
                enforces_schema=variant.enforces_schema,
            )
    return literal


#: What a build does and takes, as the router's configuration says: (kinds, accepts, unguided) by
#: tag — `unguided` where its entry says it draws without guidance (D326).
Traits = Callable[[str], tuple[frozenset[str], Optional[frozenset[str]], bool]]

#: A build the catalog does not list: chat and embeddings, accepting what nobody has stated.
_UNLISTED = (frozenset({"chat", "embed"}), None, False)


def takes(inputs: frozenset[str], accepts: Optional[frozenset[str]], unguided: bool = False,
          seen: Optional[frozenset[str]] = None, *, engine_read: bool = False) -> Optional[bool]:
    """Whether a build takes what a request carries (D143): True where it is said to, None where
    nothing is said of the media it carries — a build still usable, after those said to take them —
    and False where its catalog entry or its engine says it does not.

    `accepts` is what its entry says it takes besides text (None: nothing said); `seen`, where its
    host's engine says, narrows it (D143, D282). **Guidance** (`GUIDANCE`: a `guidance` over 1 or a
    negative prompt, D326) is taken by every build but one its entry (`unguided`) or its
    engine (`UNGUIDED` among what it says it takes) says draws without it: an engine that says
    nothing of it is read as taking it, so no build is refused guidance for what was not said.

    What is sent only to a build said to take it (`SAID_ONLY_INPUTS`: a clip read as video,
    D334) needs its entry's word, and — where the engine's word is read (`engine_read`:
    `seen` None then means it said nothing) — its engine's too: without either, False.

    What only a build's engine may say it takes (`ENGINE_SAID_INPUTS`: a speech track, D337)
    is never judged by a catalog entry: where the engine's word is read it needs it (False without),
    and where it is not, nothing is said of it (None, unless the rest is refused).

    What only a build's catalog entry may say it takes (`CATALOG_SAID_INPUTS`: a source clip a
    job gives sound to, D354) needs that word, whatever its engine says: without it,
    False; with it, the rest is judged as ever.

    A catalog entry's `image` covers a clip's reference pictures (`REFERENCE_IMAGES`) as well
    as its start picture (D388); its engine's word, where read, still tells the two apart. Only a
    video job carries `REFERENCE_IMAGES`, so for any other request this changes nothing."""
    catalog_only = inputs & CATALOG_SAID_INPUTS
    if catalog_only:
        if accepts is None or not catalog_only <= accepts:
            return False
        rest = inputs - catalog_only
        return takes(rest, accepts - catalog_only, unguided, seen, engine_read=engine_read) if rest else True
    if inputs & SAID_ONLY_INPUTS and (accepts is None or (engine_read and seen is None)):
        return False
    engine_only = inputs & ENGINE_SAID_INPUTS
    if engine_only:
        if engine_read:
            if seen is None or not engine_only <= seen:
                return False
            # Its engine takes it: the rest is judged as ever, by the catalog's word and the engine's.
            return takes(inputs - engine_only, accepts, unguided, seen - engine_only, engine_read=True)
        else:
            rest = takes(inputs - engine_only, accepts, unguided, seen)
            return False if rest is False else None
    if accepts is not None and "image" in accepts:
        # A catalog says pictures, `image`: for a clip, those to start from and those to draw from
        # alike (D388). Its engine's word still narrows it below — one that says it takes a start
        # picture alone refuses reference pictures (D284).
        accepts = accepts | {REFERENCE_IMAGES}
    if seen is not None:
        unguided = unguided or UNGUIDED in seen
        said = seen - {UNGUIDED}
        accepts = said if accepts is None else accepts & said
    if GUIDANCE in inputs and unguided:
        return False
    media = inputs - {GUIDANCE}
    if not media:
        return True
    if accepts is None:
        return None
    return media <= accepts


#: Guidance, as a refusal names what a request carries (D326).
GUIDANCE_WORDS = ("guidance (a `guidance` over 1, or a `negative_prompt`: a build distilled to draw without "
                  "guidance takes neither)")


def carried_words(inputs: frozenset[str]) -> str:
    """What a request carries besides text, as a refusal says it (D143): its media by name, and
    guidance in words."""
    media = sorted(inputs - {GUIDANCE})
    return " and ".join(([str(media)] if media else []) + ([GUIDANCE_WORDS] if GUIDANCE in inputs else []))


def select_variant(
    variants: Sequence[ResolvedVariant],
    resident: frozenset[str],
    *,
    wants_schema: bool,
    runtime_class_pin: Optional[str] = None,
    kind: str = "chat",
    inputs: frozenset[str] = frozenset(),
    traits: Optional[Traits] = None,
    observed: Optional[Mapping[str, frozenset[str]]] = None,
) -> Optional[ResolvedVariant]:
    """The build this host would serve for this request, or None if it cannot serve it.

    A request carrying a structured-output schema is never routed to a build the operator
    said does not enforce one: silently routing it to a back-end that accepts the schema and
    ignores it turns guaranteed-valid output into best-effort output. A build nobody has made
    a statement about is still usable, but only after every build known to enforce.

    The same rule holds for what a request carries (D143): a picture goes to a build that takes
    pictures, then to one nobody has said about, never to one that leaves them out — the
    catalog's word narrowed by what the host's engine reports. Guidance goes to every build but
    one said to draw without it (D326); a clip read as video only to a build both say reads one
    (D334). And a build serves only the kinds it is for (D142).
    """
    usable = [
        variant
        for variant in variants
        if variant.tag in resident
        and (runtime_class_pin is None or variant.runtime_class == runtime_class_pin)
    ]
    if traits is not None:
        usable = [variant for variant in usable if kind in traits(variant.tag)[0]]
        if inputs:
            said_to, unstated = [], []
            for variant in usable:
                trait = traits(variant.tag)
                said = takes(inputs, trait[1], trait[2], (observed or {}).get(variant.tag), engine_read=True)
                if said is None:
                    unstated.append(variant)
                elif said:
                    said_to.append(variant)
            usable = said_to + unstated
    elif inputs & SAID_ONLY_INPUTS:
        return None  # nobody's word read: what only a build said to take it is sent, goes nowhere
    if not wants_schema:
        return usable[0] if usable else None
    known = [v for v in usable if v.enforces_schema is True]
    unstated = [v for v in usable if v.enforces_schema is None]
    ranked = known + unstated
    return ranked[0] if ranked else None


def workload_build(config: "PoolConfig", model: str) -> Optional[Variant]:
    """The build a workload without a profile rents for this model (D98's rule): the catalog's first
    build `rented.engine`'s machines can run that the engine serves (D142), from an image listed as
    carrying what it needs (D146) — None where there is none. The workload's choice and the router's
    reading of what a rented machine could hold (D211) are this one rule."""
    rented = config.rented
    if rented is None:
        return None
    engine = config.rented_engine()
    # Resolved as on the machine it would be rented on (D303): of the first platform its engine's
    # machines may be, never one typed in `rented.capabilities`.
    variants = variants_for_host([model], config.catalog, config.rented_capabilities(engine), engine)
    can = config.engine_kinds(engine)
    traits = config.build_traits()
    carried = [frozenset(i.capabilities) for i in rented.images]
    for variant in variants.get(model) or ():
        needs = config.image_needs([variant.tag])
        if traits.get(variant.tag, (frozenset({"chat", "embed"}), None))[0] & can and (
                not needs or any(needs <= c for c in carried)):
            return variant
    return None
