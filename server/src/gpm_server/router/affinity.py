"""Which host last answered a session (D244).

An engine keeps what it has read of a conversation — its prefix cache — in the memory of the one
machine that read it. The next request of the conversation is answered in a fraction of the time
there, and at full cost anywhere else. So the router remembers, for each session an app names
(`X-GPM-Session`) and each model it asks, the host that last took it, and offers that host first
among the hosts the request would have been given to anyway.

Only ever a preference among equals: it never makes a request wait, never crosses a rule that
ranks hosts (a workload's own first, machines before hosted APIs, a plan's order), and a host that
is not ready or has no free worker is simply not the one chosen.

Held in this router's memory alone: a session's name and a host's, for a while. Nothing of what a
request carries is kept, and nothing is written anywhere.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Callable, Hashable, Optional

#: The longest a session's name may be to be remembered: a longer one is still logged, not kept.
MOST_NAME = 200
#: Sessions remembered at once for one caller; its own longest unused is let go for its next. Each
#: caller's are its own count: one that names sessions without end lets go of none but its own.
MOST_SESSIONS = 5_000


def named(session: Optional[str]) -> Optional[str]:
    """A session's name as it is remembered, or None where it is none: empty, or too long."""
    return session if isinstance(session, str) and 0 < len(session) <= MOST_NAME else None


class Affinity:
    """`key` is `(caller, session, model)`: the caller whatever names who asks."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, most: int = MOST_SESSIONS):
        self._clock, self._most = clock, most
        self._by_caller: dict[Hashable, "OrderedDict[Hashable, tuple[str, float]]"] = {}

    def host_for(self, key: tuple[Hashable, Hashable, Hashable], idle_s: float) -> Optional[str]:
        """The host that last answered this session's model, where it did within `idle_s`."""
        own = self._by_caller.get(key[0])
        found = own.get(key[1:]) if own is not None else None
        if found is None:
            return None
        host_id, at = found
        if self._clock() - at > idle_s:
            self.forget(key)
            return None
        return host_id

    def served(self, key: tuple[Hashable, Hashable, Hashable], host_id: str, idle_s: float = float("inf")) -> None:
        own = self._by_caller.setdefault(key[0], OrderedDict())
        now = self._clock()
        own[key[1:]] = (host_id, now)
        own.move_to_end(key[1:])
        # The oldest first: those past their time, then any past the caller's count.
        while own and (len(own) > self._most or now - next(iter(own.values()))[1] > idle_s):
            own.popitem(last=False)

    def forget(self, key: tuple[Hashable, Hashable, Hashable], host_id: Optional[str] = None) -> None:
        """No longer the session's host — `host_id` given: only if it still is that one."""
        own = self._by_caller.get(key[0])
        if own is None or key[1:] not in own or (host_id is not None and own[key[1:]][0] != host_id):
            return
        del own[key[1:]]
        if not own:
            del self._by_caller[key[0]]

    def __len__(self) -> int:
        return sum(len(own) for own in self._by_caller.values())
