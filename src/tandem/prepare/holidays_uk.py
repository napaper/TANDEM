"""
Bank holidays of England and Wales, dependency-free (the docstring of tandem.prepare.year_profile, D29).

The UK counterpart of tandem.prepare.holidays_de for the Depot C year profile: holidays in
the observed window and in the simulation year get the Sunday profile of their week.

Legal calendar rules, not model parameters (Banking and Financial Dealings Act 1971,
Schedule 1, and royal proclamations, as listed on gov.uk/bank-holidays):

- New Year's Day 1 Jan, substitute the next Monday if it falls on a weekend.
- Good Friday (Easter - 2) and Easter Monday (Easter + 1).
- Early May bank holiday, the first Monday in May.
- Spring bank holiday, the last Monday in May.
- Summer bank holiday, the last Monday in August.
- Christmas Day 25 Dec and Boxing Day 26 Dec. If either falls on a weekend the next
  free weekdays are the substitutes (25 Sat -> 27 Mon and 28 Tue, 25 Sun -> 26 Mon and
  27 Tue, 25 Fri -> 26 Sat substituted by 28 Mon).

One-off changes by proclamation (MOVED moves a regular holiday, EXTRA adds one) are
listed for 2000 to 2026. Outside that range only the regular rules apply and the
function says so through ``ONE_OFF_YEARS``.

Only England and Wales: Scotland and Northern Ireland have other holidays. The region
is a required argument, no default, mirroring holidays_de.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

from tandem.prepare.holidays_de import easter_sunday

REGIONS = ("england_wales",)
ONE_OFF_YEARS = (2000, 2026)

# Regular holiday moved to another date by proclamation: (year, regular key) -> new date.
MOVED = {
    (2002, "spring"): date(2002, 6, 4),
    (2012, "spring"): date(2012, 6, 4),
    (2020, "early_may"): date(2020, 5, 8),   # VE Day 75th anniversary
    (2022, "spring"): date(2022, 6, 2),      # Platinum Jubilee
}

# Additional one-off bank holidays.
EXTRA = {
    date(2002, 6, 3): "Golden Jubilee",
    date(2011, 4, 29): "Royal Wedding",
    date(2012, 6, 5): "Diamond Jubilee",
    date(2022, 6, 3): "Platinum Jubilee",
    date(2022, 9, 19): "State Funeral of Queen Elizabeth II",
    date(2023, 5, 8): "Coronation of King Charles III",
}

_NAMES = {
    "new_year": "New Year's Day",
    "good_friday": "Good Friday",
    "easter_monday": "Easter Monday",
    "early_may": "Early May bank holiday",
    "spring": "Spring bank holiday",
    "summer": "Summer bank holiday",
    "christmas": "Christmas Day",
    "boxing": "Boxing Day",
}


def _first_monday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(7 - d.weekday()) % 7)


def _last_monday(year: int, month: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=d.weekday())


def _validate(region) -> None:
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region!r}. There is no default.")


def bank_holidays(year: int, region: str) -> Dict[date, str]:
    """Bank holidays of one year, {date: name}."""
    _validate(region)
    out: Dict[date, str] = {}

    new_year = date(year, 1, 1)
    if new_year.weekday() >= 5:
        new_year += timedelta(days=7 - new_year.weekday())
    regular = {
        "new_year": new_year,
        "good_friday": easter_sunday(year) - timedelta(days=2),
        "easter_monday": easter_sunday(year) + timedelta(days=1),
        "early_may": _first_monday(year, 5),
        "spring": _last_monday(year, 5),
        "summer": _last_monday(year, 8),
    }
    for key, day in regular.items():
        out[MOVED.get((year, key), day)] = _NAMES[key]

    # Christmas and Boxing Day with substitutes on the next free weekdays.
    taken = set()
    for key, day in (("christmas", date(year, 12, 25)), ("boxing", date(year, 12, 26))):
        while day.weekday() >= 5 or day in taken:
            day += timedelta(days=1)
        taken.add(day)
        out[day] = _NAMES[key]

    for day, name in EXTRA.items():
        if day.year == year:
            out[day] = name
    return dict(sorted(out.items()))


def holidays_between(start: date, end: date, region: str) -> Dict[date, str]:
    """Bank holidays in [start, end), {date: name}."""
    _validate(region)
    out: Dict[date, str] = {}
    for year in range(start.year, end.year + 1):
        out.update({d: n for d, n in bank_holidays(year, region).items() if start <= d < end})
    return out
