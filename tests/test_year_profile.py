"""
D29 year profile: whole observed weeks cycled onto a 365-day simulation year
(the docstring of tandem.prepare.year_profile). Synthetic tracks only.

Synthetic fleet, observed 2023-10-04 (Wed) to 2023-11-30 (Thu), tracks from
2023-10-02 so that both edge weeks are incomplete and must be dropped. The whole
weeks are the seven Mondays 2023-10-09 .. 2023-11-20. The week of 2023-10-23
contains the autumn DST change (Sunday 2023-10-29), the target year 2024-12-30 ..
2025-12-29 contains a spring (2025-03-30) and an autumn (2025-10-26) change.

- A drives every day 08:00-10:00, energy 10 x (weekday + 1) + 1000 x week number,
  so every day and every week carries its own fingerprint, back at a depot.
- B drives Tue 20:00 to Wed 02:00 (over midnight) to a depot, Thu 09:00-11:00 to a
  non-depot stop (away until Fri), Fri 09:00-11:00 back to a depot.
- C drives every Sunday 01:00-04:00, across the DST hour in both directions.
- D only drives once, on 2023-10-05, inside the observed window but in the dropped
  edge week. It still belongs to the fleet (vehicle count, D27 point 6).
"""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from tandem.prepare.bev_log_builder import build_bev_log, make_index, write_bev_log
from tandem.prepare.year_profile import (
    YearProfileCheckError,
    build_year_bev_log,
    build_year_log,
    whole_week_starts,
    write_check_report,
    year_profile_checks,
)

TZ = "Europe/Berlin"
OBS_START, OBS_END = "2023-10-04", "2023-11-30"
SIM_START, SIM_DAYS = "2024-12-30", 365
STEPS_PER_DAY = 96
FIRST_MONDAY = date(2023, 10, 2)


def _row(vehicle, start, stop, kwh, km, depot):
    return {
        "vehicle_id": vehicle,
        "start_time": start,
        "stop_time": stop,
        "distance_km": km,
        "energy_consumption_kwh_cleaned": kwh,
        "avg_energy_consumption_kwh/km_cleaned": 1.0,
        "home_base": depot,
        "cid": -1,
        "rest_area": False,
        "service_area_fuel": False,
        "industrial_area": False,
    }


def _ts(day: date, hhmm: str) -> str:
    return str(pd.Timestamp(f"{day} {hhmm}").tz_localize(TZ))


def _synthetic_tracks():
    rows = []
    day = FIRST_MONDAY
    while day <= date(2023, 11, 30):
        wd = day.weekday()
        week = (day - FIRST_MONDAY).days // 7
        rows.append(
            _row(
                "veh_secret_A",
                _ts(day, "08:00"),
                _ts(day, "10:00"),
                10.0 * (wd + 1) + 1000.0 * week,
                5.0 * (wd + 1),
                True,
            )
        )
        if wd == 1:
            rows.append(
                _row("veh_secret_B", _ts(day, "20:00"), _ts(day + timedelta(days=1), "02:00"), 50.0, 40.0, True)
            )
        if wd == 3:
            rows.append(_row("veh_secret_B", _ts(day, "09:00"), _ts(day, "11:00"), 20.0, 15.0, False))
        if wd == 4:
            rows.append(_row("veh_secret_B", _ts(day, "09:00"), _ts(day, "11:00"), 20.0, 15.0, True))
        if wd == 6:
            rows.append(_row("veh_secret_C", _ts(day, "01:00"), _ts(day, "04:00"), 30.0, 25.0, True))
        day += timedelta(days=1)
    rows.append(_row("veh_secret_D", _ts(date(2023, 10, 5), "12:00"), _ts(date(2023, 10, 5), "13:00"), 5.0, 4.0, True))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def tracks():
    return _synthetic_tracks()


def _profile(tracks, holidays):
    return build_year_bev_log(
        tracks,
        obs_start=OBS_START,
        obs_end=OBS_END,
        sim_start=SIM_START,
        sim_days=SIM_DAYS,
        holidays=holidays,
        freq="15min",
        tz=TZ,
    )


@pytest.fixture(scope="module")
def plain(tracks):
    """No holidays at all, so cycling alone can be checked."""
    return _profile(tracks, holidays={})


def _energy_kwh(log, start, end):
    """Energy per vehicle label in [start, end) local days."""
    lo = pd.Timestamp(str(start), tz=TZ)
    hi = pd.Timestamp(str(end), tz=TZ)
    part = log[(log.index >= lo) & (log.index < hi)]
    step_h = (log.index[1] - log.index[0]) / pd.Timedelta(hours=1)
    labels = sorted(set(log.columns.get_level_values(0)))
    return {v: float(part[(v, "consumption")].sum()) * step_h / 1000.0 for v in labels}


def _day(log, day, vehicle, attr):
    lo = pd.Timestamp(str(day), tz=TZ)
    hi = pd.Timestamp(str(day + timedelta(days=1)), tz=TZ)
    part = log[(log.index >= lo) & (log.index < hi)]
    return part[(vehicle, attr)].to_numpy()


# --------------------------------------------------------------------------- week cutting


class TestWholeWeeks:
    def test_incomplete_edge_weeks_are_dropped(self):
        weeks = whole_week_starts(OBS_START, OBS_END, TZ)
        assert [w.date() for w in weeks] == [date(2023, 10, 9) + timedelta(weeks=k) for k in range(7)]
        assert all(w.weekday() == 0 and w.hour == 0 and w.minute == 0 for w in weeks)

    def test_window_on_monday_boundaries_keeps_both_edge_weeks(self):
        weeks = whole_week_starts("2023-10-09", "2023-10-23", TZ)
        assert [w.date() for w in weeks] == [date(2023, 10, 9), date(2023, 10, 16)]

    def test_window_without_a_whole_week_fails(self):
        with pytest.raises(ValueError, match="whole"):
            whole_week_starts("2023-10-10", "2023-10-16", TZ)

    def test_dropped_edge_week_does_not_reach_the_year(self, plain):
        # Week of 2023-10-02 has A energy 10 x (wd+1) + 0, week of 2023-10-09 + 1000.
        first_monday = _energy_kwh(plain.year_log, date(2024, 12, 30), date(2024, 12, 31))
        assert first_monday["bev0"] == pytest.approx(10.0 + 1000.0)


# --------------------------------------------------------------------------- calendar


class TestCalendar:
    def test_exactly_365_days_from_a_monday(self, plain):
        idx = plain.year_log.index
        assert len(idx) == SIM_DAYS * STEPS_PER_DAY
        assert idx[0] == pd.Timestamp("2024-12-30 00:00", tz=TZ)
        assert idx[0].weekday() == 0
        assert idx[-1] + pd.Timedelta("15min") - idx[0] == pd.Timedelta(days=SIM_DAYS)
        assert (np.diff(idx.as_unit("ns").asi8) == pd.Timedelta("15min").value).all()

    def test_weekdays_stay_weekdays(self, plain):
        log = plain.year_log
        # Tue 2024-12-31 is week 0 of the cycle = observed week 2023-10-09 (week number 1).
        assert _energy_kwh(log, date(2024, 12, 31), date(2025, 1, 1))["bev0"] == pytest.approx(20.0 + 1000.0)
        # Sun 2025-01-05 = Sunday of the same observed week.
        assert _energy_kwh(log, date(2025, 1, 5), date(2025, 1, 6))["bev0"] == pytest.approx(70.0 + 1000.0)
        # B drives on Tuesday evening in every target week.
        assert _day(log, date(2025, 1, 7), "bev1", "consumption")[-8:].sum() > 0

    def test_weeks_are_cycled_in_observed_order(self, plain):
        log = plain.year_log
        for k in range(52):
            monday = date(2024, 12, 30) + timedelta(weeks=k)
            week_number = 1 + (k % 7)
            got = _energy_kwh(log, monday, monday + timedelta(days=1))["bev0"]
            assert got == pytest.approx(10.0 + 1000.0 * week_number), monday
        # Day 365 is a Monday from cycle position 52 % 7 = 3.
        last = _energy_kwh(log, date(2025, 12, 29), date(2025, 12, 30))["bev0"]
        assert last == pytest.approx(10.0 + 1000.0 * 4)

    def test_sim_start_must_be_a_monday_midnight(self, tracks):
        with pytest.raises(ValueError, match="Monday"):
            build_year_bev_log(
                tracks,
                obs_start=OBS_START,
                obs_end=OBS_END,
                sim_start="2025-01-01",
                sim_days=SIM_DAYS,
                holidays={},
                tz=TZ,
            )
        with pytest.raises(ValueError, match="Monday"):
            build_year_bev_log(
                tracks,
                obs_start=OBS_START,
                obs_end=OBS_END,
                sim_start="2024-12-30 06:00",
                sim_days=SIM_DAYS,
                holidays={},
                tz=TZ,
            )


# --------------------------------------------------------------------------- energy


class TestEnergy:
    def test_energy_is_conserved_per_week_across_dst(self, plain):
        """Every full target week carries exactly the energy and distance of its
        source week, also when one of the two weeks has a DST change."""
        obs, log = plain.observed_log, plain.year_log
        for k in range(52):
            monday = date(2024, 12, 30) + timedelta(weeks=k)
            src = plain.week_starts[k % 7].date()
            got = _energy_kwh(log, monday, monday + timedelta(weeks=1))
            want = _energy_kwh(obs, src, src + timedelta(weeks=1))
            for v in want:
                assert got[v] == pytest.approx(want[v], rel=1e-12, abs=1e-9), (monday, v)

    def test_distance_is_conserved_per_week(self, plain):
        obs, log = plain.observed_log, plain.year_log
        for k in (2, 12, 42):  # source DST week, target spring week, target autumn week
            monday = pd.Timestamp(str(date(2024, 12, 30) + timedelta(weeks=k)), tz=TZ)
            src = plain.week_starts[k % 7]
            got = log[(log.index >= monday) & (log.index < monday + pd.DateOffset(weeks=1))]
            want = obs[(obs.index >= src) & (obs.index < src + pd.DateOffset(weeks=1))]
            for v in ("bev0", "bev1", "bev2"):
                assert got[(v, "dist")].sum() == pytest.approx(want[(v, "dist")].sum(), rel=1e-12)

    def test_no_driving_step_is_flagged_at_the_depot(self, plain):
        log = plain.year_log
        for v in sorted(set(log.columns.get_level_values(0))):
            driving = log[(v, "consumption")].to_numpy() > 0
            assert not (driving & log[(v, "atbase")].to_numpy().astype(bool)).any(), v

    def test_vehicle_from_a_dropped_week_stays_in_the_fleet(self, plain):
        assert len(plain.year_log.attrs["vehicle_map"]) == 4
        assert plain.year_log[("bev3", "consumption")].sum() == 0.0


# --------------------------------------------------------------------------- holidays


class TestHolidays:
    def test_observed_holiday_is_replaced_by_its_sunday_before_cycling(self, tracks):
        # 2023-11-01 is a Wednesday in observed week 2023-10-30, cycle position 3.
        prof = _profile(tracks, holidays={date(2023, 11, 1): "Allerheiligen"})
        log = prof.year_log
        for k in (3, 10, 17):
            monday = date(2024, 12, 30) + timedelta(weeks=k)
            wednesday, sunday = monday + timedelta(days=2), monday + timedelta(days=6)
            for v in ("bev0", "bev1", "bev2"):
                for attr in ("consumption", "atbase", "dist"):
                    np.testing.assert_array_equal(_day(log, wednesday, v, attr), _day(log, sunday, v, attr))
        assert date(2023, 11, 1) in prof.observed_holidays
        # The raw observed log keeps the real Wednesday.
        raw = _energy_kwh(prof.observed_log, date(2023, 11, 1), date(2023, 11, 2))["bev0"]
        assert raw == pytest.approx(30.0 + 4000.0)

    def test_target_holiday_gets_the_sunday_profile_of_its_week(self, tracks, plain):
        prof = _profile(tracks, holidays={date(2025, 1, 6): "Heilige Drei Koenige"})
        log = prof.year_log
        for v in ("bev0", "bev1", "bev2"):
            for attr in ("consumption", "atbase", "atac", "atdc", "dist"):
                np.testing.assert_array_equal(
                    _day(log, date(2025, 1, 6), v, attr), _day(log, date(2025, 1, 12), v, attr)
                )
        # The Monday of the same cycle position in the following cycle is untouched.
        assert _energy_kwh(log, date(2025, 2, 17), date(2025, 2, 18))["bev0"] == pytest.approx(
            _energy_kwh(plain.year_log, date(2025, 2, 17), date(2025, 2, 18))["bev0"]
        )
        assert date(2025, 1, 6) in prof.target_holidays

    def test_target_holiday_on_a_dst_sunday_week(self, tracks):
        """Holiday on Friday 2025-10-24, its Sunday 2025-10-26 has 25 hours."""
        prof = _profile(tracks, holidays={date(2025, 10, 24): "synthetic"})
        friday = _energy_kwh(prof.year_log, date(2025, 10, 24), date(2025, 10, 25))
        sunday = _energy_kwh(prof.year_log, date(2025, 10, 26), date(2025, 10, 27))
        for v in friday:
            assert friday[v] == pytest.approx(sunday[v], rel=1e-12, abs=1e-9)

    def test_sunday_holiday_changes_nothing(self, tracks, plain):
        prof = _profile(tracks, holidays={date(2025, 4, 20): "Ostersonntag"})
        pd.testing.assert_frame_equal(prof.year_log, plain.year_log)


# --------------------------------------------------------------------------- checks


class TestChecks:
    def test_report_on_a_correct_year(self, plain, tmp_path):
        report = year_profile_checks(
            plain.observed_log, plain.year_log, plain.week_starts, sim_days=SIM_DAYS, expected_vehicles=4
        )
        assert report["passed"] is True
        assert report["length"]["days"] == SIM_DAYS
        assert report["length"]["hourly_steps"] == SIM_DAYS * 24
        assert report["length"]["starts_on_monday"] is True
        assert report["vehicles"] == {"observed": 4, "synthetic": 4, "expected": 4}
        assert report["weeks"]["observed_whole_weeks"] == 7
        shares = report["weekday_energy_share"]
        assert sum(shares["observed"].values()) == pytest.approx(1.0)
        assert sum(shares["synthetic"].values()) == pytest.approx(1.0)
        # No holidays: weekly energy per vehicle matches up to the cycle weighting.
        assert report["weekly_energy_kwh"]["max_abs_rel_deviation"] < 0.05
        assert report["depot_time_share"]["max_abs_deviation"] < 0.01

        path = write_check_report(report, tmp_path / "bev_log_365d.csv")
        assert path == tmp_path / "bev_log_365d_checks.json"
        text = path.read_text(encoding="utf-8")
        assert json.loads(text)["passed"] is True
        assert "veh_secret" not in text  # only bevN labels, never source ids

    def test_wrong_length_fails_loudly(self, plain):
        with pytest.raises(YearProfileCheckError, match="length"):
            year_profile_checks(
                plain.observed_log, plain.year_log.iloc[:-STEPS_PER_DAY], plain.week_starts, sim_days=SIM_DAYS
            )

    def test_wrong_vehicle_count_fails_loudly(self, plain):
        with pytest.raises(YearProfileCheckError, match="vehicle"):
            year_profile_checks(
                plain.observed_log, plain.year_log, plain.week_starts, sim_days=SIM_DAYS, expected_vehicles=5
            )
        dropped = plain.year_log.drop(columns="bev3", level=0)
        with pytest.raises(YearProfileCheckError, match="vehicle"):
            year_profile_checks(plain.observed_log, dropped, plain.week_starts, sim_days=SIM_DAYS)

    def test_report_without_raising(self, plain):
        report = year_profile_checks(
            plain.observed_log,
            plain.year_log,
            plain.week_starts,
            sim_days=SIM_DAYS,
            expected_vehicles=5,
            raise_on_failure=False,
        )
        assert report["passed"] is False
        assert any("vehicle" in f for f in report["failures"])

    def test_build_year_log_rejects_a_log_not_covering_the_weeks(self, plain):
        short = plain.observed_log.iloc[:-1]
        with pytest.raises(ValueError, match="cover"):
            build_year_log(short, plain.week_starts, SIM_START, SIM_DAYS, holidays={})


# --------------------------------------------------------------------------- CLI


class TestCli:
    def _write_tracks(self, tmp_path, tracks):
        path = tmp_path / "tracks.csv"
        tracks.assign(freight_forwarder=1).to_csv(path, index=False)
        return path

    def test_old_cli_path_is_unchanged(self, tmp_path, tracks):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        out = tmp_path / "out" / "bev_log.csv"
        assert (
            main(
                [
                    "--tracks",
                    str(src),
                    "--out",
                    str(out),
                    "--start",
                    "2023-10-09",
                    "--end",
                    "2023-10-16",
                    "--forwarder",
                    "1",
                ]
            )
            == 0
        )
        index = make_index("2023-10-09", "2023-10-16", "15min", TZ)
        window = tracks[
            (pd.to_datetime(tracks["stop_time"], utc=True) > index[0])
            & (pd.to_datetime(tracks["start_time"], utc=True) < index[-1] + pd.Timedelta("15min"))
        ]
        expected = write_bev_log(
            build_bev_log(tracks, index, vehicle_ids=sorted(window["vehicle_id"].unique().tolist())),
            tmp_path / "expected.csv",
        )
        assert out.read_bytes() == expected.read_bytes()
        assert list(out.parent.glob("*_checks.json")) == []

    def test_year_mode_writes_log_and_report(self, tmp_path, tracks, capsys):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        out = tmp_path / "out" / "bev_log_365d.csv"
        assert (
            main(
                [
                    "--tracks",
                    str(src),
                    "--out",
                    str(out),
                    "--forwarder",
                    "1",
                    "--year-mode",
                    "--obs-start",
                    OBS_START,
                    "--obs-end",
                    OBS_END,
                    "--sim-start",
                    SIM_START,
                    "--sim-days",
                    str(SIM_DAYS),
                    "--bundesland",
                    "BY",
                    "--expected-vehicles",
                    "4",
                ]
            )
            == 0
        )
        df = pd.read_csv(out, header=[0, 1], index_col=0)
        assert len(df) == SIM_DAYS * STEPS_PER_DAY
        report = json.loads((out.parent / "bev_log_365d_checks.json").read_text(encoding="utf-8"))
        assert report["passed"] is True
        assert report["holidays"]["bundesland"] == "BY"
        assert "2023-11-01" in report["holidays"]["observed_replaced"]
        assert "2025-01-06" in report["holidays"]["target_replaced"]
        assert "veh_secret" not in capsys.readouterr().out

    def test_year_mode_derives_the_window_from_the_tracks(self, tmp_path, tracks):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        out = tmp_path / "bev_log_365d.csv"
        assert (
            main(
                [
                    "--tracks",
                    str(src),
                    "--out",
                    str(out),
                    "--year-mode",
                    "--sim-start",
                    SIM_START,
                    "--sim-days",
                    str(SIM_DAYS),
                    "--bundesland",
                    "BY",
                ]
            )
            == 0
        )
        report = json.loads((tmp_path / "bev_log_365d_checks.json").read_text(encoding="utf-8"))
        # Tracks run 2023-10-02 to 2023-11-30: eight whole weeks from 2023-10-02.
        assert report["weeks"]["observed_whole_weeks"] == 8
        assert report["weeks"]["first_monday"].startswith("2023-10-02")

    def test_year_mode_requires_an_explicit_bundesland(self, tmp_path, tracks):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        with pytest.raises(SystemExit, match="bundesland"):
            main(
                [
                    "--tracks",
                    str(src),
                    "--out",
                    str(tmp_path / "x.csv"),
                    "--year-mode",
                    "--sim-start",
                    SIM_START,
                    "--sim-days",
                    str(SIM_DAYS),
                ]
            )

    def test_year_mode_rejects_the_plain_window_options(self, tmp_path, tracks):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        with pytest.raises(SystemExit, match="--start"):
            main(
                [
                    "--tracks",
                    str(src),
                    "--out",
                    str(tmp_path / "x.csv"),
                    "--year-mode",
                    "--start",
                    "2023-10-09",
                    "--end",
                    "2023-10-16",
                    "--sim-start",
                    SIM_START,
                    "--sim-days",
                    str(SIM_DAYS),
                    "--bundesland",
                    "BY",
                ]
            )

    def test_plain_mode_still_requires_start_and_end(self, tmp_path, tracks):
        from tandem.prepare.bev_log_builder import main

        src = self._write_tracks(tmp_path, tracks)
        with pytest.raises(SystemExit):
            main(["--tracks", str(src), "--out", str(tmp_path / "x.csv")])
