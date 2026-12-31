"""The country a machine is in, as every provider's own words for a place are read (D392).

One spelling everywhere: ISO 3166-1 alpha-2 codes, upper case. A list in the configuration may also
say `EU`, the Union's member states, and `UK`, which is read as `GB` — the ISO code. What a provider
says is read strictly: what is not a code in the expected place is no country at all, never a guess.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

#: ISO 3166-1's officially assigned alpha-2 codes.
CODES = frozenset(
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY "
    "BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK "
    "FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR "
    "IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK "
    "ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM "
    "PN PR PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF "
    "TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW".split()
)

#: The one group a list may name: the European Union.
EU = "EU"

#: Its member states.
EU_MEMBERS = frozenset(
    "AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()
)

#: Said by people and by some providers for a country whose ISO code is another.
_ALSO_SAID = {"UK": "GB"}


def country_code(said: Any) -> Optional[str]:
    """The country a provider names by its two-letter code, or None where it says none or something
    else: refused wherever a limit is set, never guessed."""
    if not isinstance(said, str):
        return None
    code = said.strip().upper()
    code = _ALSO_SAID.get(code, code)
    return code if code in CODES else None


def country_of_place(said: Any) -> Optional[str]:
    """The country of a place written "California, US" or "US": its last part, where that is a code."""
    return country_code(said.rsplit(",", 1)[-1]) if isinstance(said, str) else None


def listed(said: Any) -> Any:
    """A configuration's list of countries, in the one spelling it is kept in: upper case, `UK` as
    `GB`, each named once. Raises ValueError naming what is not a country."""
    if not isinstance(said, (list, tuple)):
        return said  # its type's own refusal says it better
    codes: list[str] = []
    for one in said:
        if one is False:
            raise ValueError('a country here was read as "false": YAML reads an unquoted NO so — '
                             'write Norway\'s code in quotes, "NO"')
        code = EU if isinstance(one, str) and one.strip().upper() == EU else country_code(one)
        if code is None:
            raise ValueError(f"{one!r} is not a country: name each by its two-letter ISO 3166-1 code "
                             "(US, DE, GB, …), or EU for the European Union's member states")
        if code not in codes:
            codes.append(code)
    return codes


def expanded(codes: Iterable[str]) -> tuple[str, ...]:
    """The countries a list names, with `EU` as its member states, in alphabetical order."""
    found: set[str] = set()
    for code in codes:
        found |= EU_MEMBERS if code == EU else {code}
    return tuple(sorted(found))


def both_limits(allowed: Optional[Sequence[str]], excluded: Optional[Sequence[str]],
                own_allowed: Optional[Sequence[str]], own_excluded: Optional[Sequence[str]],
                ) -> tuple[Optional[list[str]], Optional[list[str]]]:
    """Two limits as the one a machine must be within to be within both (D393): the countries allowed,
    or those excluded, never both lists. An allowed list may come out empty: no country is within
    both. A list that already says it is kept as it was written, `EU` included."""
    lists = [said for said in (allowed, own_allowed) if said is not None]
    out = [code for said in (excluded, own_excluded) for code in said or ()]
    if not lists:
        return None, list(dict.fromkeys(out)) or None
    within = set.intersection(*(set(expanded(said)) for said in lists)) - set(expanded(out))
    as_written = next((said for said in lists if set(expanded(said)) == within), None)
    return list(as_written) if as_written is not None else sorted(within), None
