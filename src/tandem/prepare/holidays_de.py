"""
German statutory public holidays, dependency-free (the docstring of tandem.prepare.year_profile, D29).

Used by the D29 year profile: holidays inside the observed window and in the
simulation year get the Sunday profile of their week. Which Bundesland a depot
belongs to is an open point of D29, so every function here takes the Bundesland
as a required argument and no default is ever assumed.

Rules, as fixed by the Feiertagsgesetze of the Laender and the Einigungsvertrag
(Tag der Deutschen Einheit). These are legal calendar rules, not model parameters:

National (all 16 Laender): Neujahr 1 Jan, Karfreitag (Easter - 2), Ostermontag
(Easter + 1), Tag der Arbeit 1 May, Christi Himmelfahrt (Easter + 39),
Pfingstmontag (Easter + 50), Tag der Deutschen Einheit 3 Oct, 1. and 2.
Weihnachtstag 25 and 26 Dec. Reformationstag 31 Oct 2017 was a one-off nationwide
holiday (500th anniversary).

Per Land, statewide only:
- Heilige Drei Koenige 6 Jan: BW, BY, ST
- Internationaler Frauentag 8 Mar: BE (since 2019), MV (since 2023)
- Ostersonntag and Pfingstsonntag: BB (both are Sundays anyway)
- Fronleichnam (Easter + 60): BW, BY, HE, NW, RP, SL
- Mariae Himmelfahrt 15 Aug: SL
- Weltkindertag 20 Sep: TH (since 2019)
- Reformationstag 31 Oct: BB, MV, SN, ST, TH, and HB, HH, NI, SH since 2018
- Allerheiligen 1 Nov: BW, BY, NW, RP, SL
- Buss- und Bettag (the Wednesday before 23 Nov): SN
- Tag der Befreiung 8 May: BE, one-off in 2020 and 2025

Holidays that only hold in parts of a Land are not statewide and therefore only
applied on explicit request through `optional` (OPTIONAL_HOLIDAYS): Mariae
Himmelfahrt in Bavarian municipalities with a Catholic majority, Fronleichnam in
some municipalities of SN and TH, the Augsburger Friedensfest (city of Augsburg).

Easter Sunday: anonymous Gregorian algorithm (Meeus/Jones/Butcher).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Iterable, Optional

BUNDESLAENDER = ("BW", "BY", "BE", "BB", "HB", "HH", "HE", "MV",
                 "NI", "NW", "RP", "SL", "SN", "ST", "SH", "TH")

# key -> description, for holidays that hold only in parts of a Land.
OPTIONAL_HOLIDAYS = {
    "assumption_day": "Mariae Himmelfahrt, 15 Aug (e.g. Bavarian municipalities with Catholic majority)",
    "corpus_christi": "Fronleichnam, Easter + 60 (e.g. parts of SN and TH)",
    "augsburg_peace_festival": "Augsburger Friedensfest, 8 Aug (city of Augsburg)",
}


def easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _repentance_day(year: int) -> date:
    """Buss- und Bettag: the last Wednesday strictly before 23 November."""
    d = date(year, 11, 22)
    return d - timedelta(days=(d.weekday() - 2) % 7)


def _validate(bundesland, optional) -> tuple:
    if bundesland is None or bundesland not in BUNDESLAENDER:
        raise ValueError(
            f"Bundesland must be one of {', '.join(BUNDESLAENDER)}, got {bundesland!r}. "
            "There is no default: the Bundesland of each depot is an open point of D29."
        )
    optional = tuple(optional or ())
    unknown = [o for o in optional if o not in OPTIONAL_HOLIDAYS]
    if unknown:
        raise ValueError(f"unknown optional holiday(s) {unknown}, known: {sorted(OPTIONAL_HOLIDAYS)}")
    return bundesland, optional


def public_holidays(year: int, bundesland: str, optional: Optional[Iterable[str]] = None) -> Dict[date, str]:
    """Statutory public holidays of one year in one Land, {date: name}."""
    bl, optional = _validate(bundesland, optional)
    easter = easter_sunday(year)
    h: Dict[date, str] = {
        date(year, 1, 1): "Neujahr",
        easter - timedelta(days=2): "Karfreitag",
        easter + timedelta(days=1): "Ostermontag",
        date(year, 5, 1): "Tag der Arbeit",
        easter + timedelta(days=39): "Christi Himmelfahrt",
        easter + timedelta(days=50): "Pfingstmontag",
        date(year, 10, 3): "Tag der Deutschen Einheit",
        date(year, 12, 25): "1. Weihnachtstag",
        date(year, 12, 26): "2. Weihnachtstag",
    }
    if bl in ("BW", "BY", "ST"):
        h[date(year, 1, 6)] = "Heilige Drei Koenige"
    if (bl == "BE" and year >= 2019) or (bl == "MV" and year >= 2023):
        h[date(year, 3, 8)] = "Internationaler Frauentag"
    if bl == "BB":
        h[easter] = "Ostersonntag"
        h[easter + timedelta(days=49)] = "Pfingstsonntag"
    if bl in ("BW", "BY", "HE", "NW", "RP", "SL") or "corpus_christi" in optional:
        h[easter + timedelta(days=60)] = "Fronleichnam"
    if bl == "SL" or "assumption_day" in optional:
        h[date(year, 8, 15)] = "Mariae Himmelfahrt"
    if "augsburg_peace_festival" in optional:
        h[date(year, 8, 8)] = "Augsburger Friedensfest"
    if bl == "TH" and year >= 2019:
        h[date(year, 9, 20)] = "Weltkindertag"
    if (year == 2017 or bl in ("BB", "MV", "SN", "ST", "TH")
            or (bl in ("HB", "HH", "NI", "SH") and year >= 2018)):
        h[date(year, 10, 31)] = "Reformationstag"
    if bl in ("BW", "BY", "NW", "RP", "SL"):
        h[date(year, 11, 1)] = "Allerheiligen"
    if bl == "SN":
        h[_repentance_day(year)] = "Buss- und Bettag"
    if bl == "BE" and year in (2020, 2025):
        h[date(year, 5, 8)] = "Tag der Befreiung"
    return h


def holidays_between(start: date, end: date, bundesland: str,
                     optional: Optional[Iterable[str]] = None) -> Dict[date, str]:
    """Public holidays with start <= day < end, {date: name}, across year boundaries."""
    _validate(bundesland, optional)
    out: Dict[date, str] = {}
    for year in range(start.year, end.year + 1):
        for d, name in public_holidays(year, bundesland, optional).items():
            if start <= d < end:
                out[d] = name
    return dict(sorted(out.items()))
