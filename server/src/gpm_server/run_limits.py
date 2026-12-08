"""How long one run of a model may take on its engine (D314).

A run is one request, measured from when the router sends it to an engine until its answer has all
come back. Its limit is the model's, set by its workload: on each of a workload's models
(`max_run_s`, given when the workload is made), and for the shared workload in the pool's file
(`pool.max_run_s`, a mapping of model to limit). A limit is seconds above zero, at most seven days,
or `unlimited`; unset is no limit for a request, and for a clip job its pool's defaults
(`videos.max_run_s`, or its task's own deadline where shorter).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

#: Said where no limit is wanted — written so, and never a number.
UNLIMITED = "unlimited"
#: The longest limit that may be given: the `pytorch` engine's longest deadline (seven days), and
#: `videos.max_run_s`'s.
MOST_S = 7 * 86400.0

#: A limit as it is kept: seconds, or `UNLIMITED`.
Setting = Union[float, str]


def parse(value: Any, where: str) -> Optional[Setting]:
    """A limit given from outside — JSON, YAML, the command line — as it is kept: seconds, `UNLIMITED`,
    or None where none was given. Anything else is a `ValueError` naming `where`, never truncated."""
    if value is None:
        return None
    if isinstance(value, str):
        said = value.strip().lower()
        if said == UNLIMITED:
            return UNLIMITED
        try:
            value = float(said)
        except ValueError:
            raise ValueError(f"{where} is a number of seconds above 0, at most {MOST_S:.0f}, "
                             f"or {UNLIMITED!r}") from None
    refused = ValueError(f"{where} is a number of seconds above 0, at most {MOST_S:.0f}, or {UNLIMITED!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise refused
    try:
        number = float(value)  # a whole number too large for a float is refused, not an error
    except OverflowError:
        raise refused from None
    if not math.isfinite(number) or not 0 < number <= MOST_S:
        raise refused
    return number


def seconds(setting: Optional[Setting]) -> Optional[float]:
    """The limit a request runs to: its seconds, or None for none — `unlimited` and unset alike."""
    return setting if isinstance(setting, float) else None

