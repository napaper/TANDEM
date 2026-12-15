"""
German public holidays for the D29 year profile (the docstring of tandem.prepare.year_profile).

Dependency-free implementation in tandem.prepare.holidays_de. The Bundesland is a
required argument without a default, because the Bundesland of the depots is an
open point of D29.
"""

from datetime import date

import pytest

from tandem.prepare.holidays_de import (
    BUNDESLAENDER,
    easter_sunday,
    holidays_between,
    public_holidays,
)


@pytest.mark.parametrize(
    "year, expected",
    [
        (2000, date(2000, 4, 23)),
        (2008, date(2008, 3, 23)),  # early Easter
        (2011, date(2011, 4, 24)),  # late Easter
        (2019, date(2019, 4, 21)),
        (2021, date(2021, 4, 4)),
        (2023, date(2023, 4, 9)),
        (2024, date(2024, 3, 31)),
        (2025, date(2025, 4, 20)),
        (2026, date(2026, 4, 5)),
        (2038, date(2038, 4, 25)),  # latest possible date
        (2285, date(2285, 3, 22)),  # earliest possible date
    ],
)
def test_easter_sunday(year, expected):
    assert easter_sunday(year) == expected


def test_easter_based_holidays_2025():
    h = public_holidays(2025, "NI")
    assert h[date(2025, 4, 18)] == "Karfreitag"
    assert h[date(2025, 4, 21)] == "Ostermontag"
    assert h[date(2025, 5, 29)] == "Christi Himmelfahrt"
    assert h[date(2025, 6, 9)] == "Pfingstmontag"


def test_bavaria_2025_full_list():
    assert sorted(public_holidays(2025, "BY")) == [
        date(2025, 1, 1),
        date(2025, 1, 6),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 1),
        date(2025, 5, 29),
        date(2025, 6, 9),
        date(2025, 6, 19),
        date(2025, 10, 3),
        date(2025, 11, 1),
        date(2025, 12, 25),
        date(2025, 12, 26),
    ]


def test_bavaria_assumption_day_is_an_explicit_option():
    assert date(2025, 8, 15) not in public_holidays(2025, "BY")
    assert date(2025, 8, 15) in public_holidays(2025, "BY", optional=["assumption_day"])
    assert date(2025, 8, 15) in public_holidays(2025, "SL")


def test_state_specific_holidays_with_introduction_years():
    assert date(2025, 11, 19) in public_holidays(2025, "SN")  # Buss- und Bettag
    assert date(2024, 11, 20) in public_holidays(2024, "SN")
    assert date(2025, 11, 19) not in public_holidays(2025, "BY")
    assert date(2019, 3, 8) in public_holidays(2019, "BE")
    assert date(2018, 3, 8) not in public_holidays(2018, "BE")
    assert date(2023, 3, 8) in public_holidays(2023, "MV")
    assert date(2022, 3, 8) not in public_holidays(2022, "MV")
    assert date(2018, 10, 31) in public_holidays(2018, "NI")
    assert date(2017, 10, 31) in public_holidays(2017, "BY")  # nationwide 500th anniversary
    assert date(2018, 10, 31) not in public_holidays(2018, "BY")
    assert date(2020, 9, 20) in public_holidays(2020, "TH")
    assert date(2025, 6, 19) in public_holidays(2025, "NW")  # Fronleichnam
    assert date(2025, 6, 19) not in public_holidays(2025, "NI")


def test_every_state_has_the_nine_national_holidays():
    national = {
        date(2025, 1, 1),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 1),
        date(2025, 5, 29),
        date(2025, 6, 9),
        date(2025, 10, 3),
        date(2025, 12, 25),
        date(2025, 12, 26),
    }
    assert len(BUNDESLAENDER) == 16
    for state in BUNDESLAENDER:
        assert national <= set(public_holidays(2025, state)), state


def test_bundesland_has_no_default_and_is_validated():
    with pytest.raises(TypeError):
        public_holidays(2025)  # the argument is required on purpose
    with pytest.raises(ValueError, match="Bundesland"):
        public_holidays(2025, None)
    with pytest.raises(ValueError, match="Bundesland"):
        public_holidays(2025, "Bavaria")
    with pytest.raises(ValueError, match="optional"):
        public_holidays(2025, "BY", optional=["not_a_holiday"])


def test_holidays_between_spans_years():
    h = holidays_between(date(2024, 12, 30), date(2025, 1, 7), "BY")
    assert sorted(h) == [date(2025, 1, 1), date(2025, 1, 6)]
