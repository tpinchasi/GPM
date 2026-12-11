"""Languages, as the pool's file names them (D351): ISO 639-1's two-letter codes, lower case.

A build may say which languages its input takes (`languages` in the catalog), and the operator may
name a best model per operation and language (`pool.best`, `workloads.best`). Both are checked
against this list when the file loads, so a misspelt code is refused rather than matching nothing.
"""

from __future__ import annotations

#: Every ISO 639-1 code (183).
ISO_639_1 = frozenset("""
aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co cr cs cu cv cy da de dv dz
ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig ii
ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi
mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw
sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk
ur uz ve vi vo wa wo xh yi yo za zh zu
""".split())

#: The key of a best-model entry that holds for every language without one of its own.
DEFAULT = "default"


def is_language(code: object) -> bool:
    """Whether `code` is an ISO 639-1 code as the pool's file writes one: two lower-case letters."""
    return isinstance(code, str) and code in ISO_639_1
