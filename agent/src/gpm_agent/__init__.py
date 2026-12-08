"""The GPM host agent.

docs/spec/host-agent.md. Runs on a host an operator has delegated to a pool. The pool dials
it; it never dials the pool, is never on the request path, and its protocol is a closed list
of verbs — there is no "run this".
"""

#: The protocol versions this agent speaks, each the first path segment of its verbs: 1
#: (`/agent/v1/...`), for the one engine of an agent that runs one, as it always was; and 2
#: (`/agent/v2/...`), its engines' verbs scoped by engine (D214 (4)). An agent of several engines
#: speaks 2 alone.
PROTOCOLS = ("1", "2")
#: The package's own version, reported in the facts — kept equal to `pyproject.toml`'s by a test,
#: as the agent also runs from a zipapp on rented hosts, where no package metadata is installed.
__version__ = "0.64.0"
