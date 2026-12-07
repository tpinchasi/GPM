"""What a machine must have to hold a set of models, from the sizes of their builds (D111).

A model profile knows what it holds and each build's size, so it knows the least card and disk
a machine rented for it needs. That number is the search's minimum — the operator's own minimum
still applies where it is higher — so no machine is bid on that cannot hold what it is bought for.

The memory rule is the one the machine's launcher applies before starting anything
(`gpm_agent.vllm_launch.memory_plan`): each model is given its weights with a tenth over for
loading them, plus a cache reserve, all within the launcher's share of the card. Kept in step by
a test rather than an import: the agent is a separate package that ships to rented machines.

Where a machine has held the very build (its digest) and its engine said what it took in memory,
that figure replaces the estimate for that model (D207): an estimate is what the pool goes by
until it has seen the build run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

#: Each model's weights, with a tenth over for what loading them costs.
WEIGHT_OVERHEAD = 1.10
#: What each process needs beyond its weights to batch at all.
CACHE_RESERVE_GB = 3 * 1024**3 / 1e9
#: The share of the card the launcher gives the engines; the rest is the driver's.
TOTAL_MEMORY_SHARE = 0.90

#: Disk beyond the weights: the download's own overhead, and room for the engine's image,
#: logs and caches beside them. An estimate, recorded as one (decisions.md, unverified).
DISK_OVERHEAD = 1.10
DISK_HEADROOM_GB = 10.0


#: A `pytorch` machine's card reserve: 1 GB of the card its server runs on, which no build is given
#: (D215 (1), D295) — the agent's (`pytorch_engine.CARD_RESERVE`), held equal by a test.
CARD_RESERVE_GB = 1.0
#: The disk the agent's PyTorch environment needs while it is installed on a machine that has none
#: (D300): the newest Linux set's wheels, about 3.2 GB, at the room its installer asks for them —
#: four times their size, for the download and what it unpacks to (`vllm_install.UNPACKED_MARGIN`).
#: Held at least that by a test against the agent's newest set.
PYTORCH_ENVIRONMENT_GB = 13.0
#: What a clip's frames take in the machine's own memory, beside the card's, a byte figure for each
#: pixel of each frame (D263) — the server's (`pytorch_server.CLIP_BYTES_A_PIXEL`) — and the share of
#: the machine's memory, at least 4 GB, the server keeps for the system when it counts them (D295,
#: `HOST_MARGIN_SHARE`, `LEAST_HOST_MARGIN`). Each held equal by a test.
CLIP_BYTES_A_PIXEL = 32
HOST_MARGIN_SHARE = 0.2
LEAST_HOST_MARGIN_GB = 4.0


def memory_estimate_bytes(weights_bytes: float) -> int:
    """D207's estimate of what one build takes loaded, where nothing has measured it: its weights,
    a tenth over for loading them, and 3 GiB of working space. What the pool sends an agent for a
    `pytorch` build (D215 (2)); the agent's own estimate is the same rule
    (`pytorch_engine.memory_estimate_bytes`), held equal by a test, so an agent never refuses a
    build the pool sized a machine for."""
    return int(weights_bytes * WEIGHT_OVERHEAD) + 3 * 2**30


@dataclass
class Needs:
    """The least card memory (per card), cards and disk a machine needs for these models."""

    card_memory_gb: float
    disk_gb: float
    #: The weights, summed over the builds whose size is known.
    weights_gb: float
    #: Models whose build has not been measured, and so are not counted.
    unknown: list[str] = field(default_factory=list)
    #: How many cards each copy of the models spans (D114): the machine needs at least this
    #: many, in whole groups of it.
    cards_per_copy: int = 1
    #: Models whose files' size nothing tells, where the machine must be sized by the one card its
    #: server runs on and the disk its weights land on (D301): nothing is rented for them until a
    #: `size_gb` is written or a host holds them. Always empty under D111's own rule, which rents
    #: and measures.
    unsized: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "card_memory_gb": self.card_memory_gb,
            "disk_gb": self.disk_gb,
            "weights_gb": self.weights_gb,
            "unknown": list(self.unknown),
            "cards_per_copy": self.cards_per_copy,
            "unsized": list(self.unsized),
        }


def needs_for(sizes: Mapping[str, Optional[float]], cards_per_copy: int = 1,
              measured: Optional[Mapping[str, Optional[float]]] = None) -> Needs:
    """From each model's build size in GB (None where unknown), what a machine must have.

    Per card, because a machine with several cards runs a copy of the set on each card (D107),
    or on each group of `cards_per_copy` cards, every card holding that share of each model's
    weights and a cache reserve of its own (D114). Rounded up to a whole gigabyte: this becomes
    a search filter, and a filter a hair under what is needed lets through the one machine that
    cannot start. The disk holds each model once, however it is split.

    `measured`: what a model was seen to take loaded, in GB, by model — its weights, cache and
    working space as its engine reported them (D207). It stands in for that model's estimate,
    split across a copy's cards like the weights, and still within the engines' share of a card.
    """
    known = {model: float(size) for model, size in sizes.items() if size}
    unknown = sorted(model for model, size in sizes.items() if not size)
    if not known:
        return Needs(card_memory_gb=0.0, disk_gb=0.0, weights_gb=0.0, unknown=unknown,
                     cards_per_copy=cards_per_copy)
    weights = sum(known.values())
    seen = {model: float(gb) for model, gb in (measured or {}).items() if gb and model in known}
    estimated = [size for model, size in known.items() if model not in seen]
    memory = (
        sum(seen.values()) / cards_per_copy
        + sum(estimated) * WEIGHT_OVERHEAD / cards_per_copy + CACHE_RESERVE_GB * len(estimated)
    ) / TOTAL_MEMORY_SHARE
    disk = weights * DISK_OVERHEAD + DISK_HEADROOM_GB
    return Needs(
        card_memory_gb=float(math.ceil(memory)),
        disk_gb=float(math.ceil(disk)),
        weights_gb=round(weights, 3),
        unknown=unknown,
        cards_per_copy=cards_per_copy,
    )


def pytorch_needs_for(sizes: Mapping[str, Optional[float]],
                      measured: Optional[Mapping[str, Optional[float]]] = None,
                      in_turns: Optional[Mapping[str, Optional[float]]] = None) -> Needs:
    """What a machine rented for these `pytorch` builds must have (D301): one card holding them all
    at once — the pool holds them pinned — and its 1 GB reserve, the agent's own fit check (D215 (1),
    D295); and a disk for their weights and the agent's PyTorch environment.

    Each build's figure, in GB: what it was measured to take on a machine of the platform rented
    (`measured`, D299) — never a Mac's — else what its catalog entry states it needs loaded in turns
    (`in_turns`, D290), else D207's estimate from its size. A build of no known size is said in
    `unknown` and `unsized`: no machine is rented for it (D301). No share of the card is kept back
    beyond the reserve: the agent's server, unlike vLLM, takes no share of its card at launch. One
    card, always (D295).
    """
    known = {model: float(size) for model, size in sizes.items() if size}
    seen = {model: float(gb) for model, gb in (measured or {}).items() if gb}
    stated = {model: float(gb) for model, gb in (in_turns or {}).items() if gb}
    figures: dict[str, float] = {}
    for model in sizes:
        if model in seen:
            figures[model] = seen[model]
        elif model in stated:
            figures[model] = stated[model]
        elif model in known:
            figures[model] = memory_estimate_bytes(known[model] * 1e9) / 1e9
    unknown = sorted(model for model in sizes if model not in known)
    weights = sum(known.values())
    card = math.ceil(sum(figures.values()) + CARD_RESERVE_GB) if figures else 0
    # The environment and the headroom whatever is known of the weights: the agent installs it on
    # every machine rented for these builds.
    disk = math.ceil(weights * DISK_OVERHEAD + DISK_HEADROOM_GB + PYTORCH_ENVIRONMENT_GB) if sizes else 0
    # A build whose files' size is not known cannot size the disk its weights land on, and, with no
    # figure either, the one card it must fit on: the machine is not rented until its size is known
    # — never sized as if it took nothing, to bill until its weights or its load fail. Its size is
    # never read from the hub for this engine (`builds_on_hub` is off): only a `size_gb` or a host
    # that held it says it.
    unsized = unknown
    return Needs(card_memory_gb=float(card), disk_gb=float(disk), weights_gb=round(weights, 3),
                 unknown=unknown, cards_per_copy=1, unsized=unsized)


def clip_memory_gb(width: int, height: int, frames: int) -> float:
    """The least memory of its own a machine needs for a clip of this size and length, beside its
    card (D301): the clip's frames (D263) beyond the share the agent's server keeps for the system —
    a fifth of the machine's memory, and at least 4 GB (D295) — rounded up to a whole GB."""
    frames_gb = width * height * frames * CLIP_BYTES_A_PIXEL / 1e9
    return float(math.ceil(max(frames_gb + LEAST_HOST_MARGIN_GB, frames_gb / (1 - HOST_MARGIN_SHARE))))
