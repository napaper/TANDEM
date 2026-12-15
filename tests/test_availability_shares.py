"""D39 (the internal decision log, decided 2026-10-05): charging windows as exact availability
shares per step.

The bev_log builder writes, next to the boolean atbase/atac/atdc (unchanged), the share
of each step during which the vehicle is at the depot, resp. at an external AC/DC
opportunity, computed from the raw stop times. The year profile carries the shares as
states. REVOL-E-TION averages them when it resamples the log and bounds the charging
flows with them. C2 in the optimizer view uses the same shares with the same resampling.

All numbers below are synthetic test inputs chosen for hand-checkable arithmetic.
"""

import numpy as np
import pandas as pd
import pytest

from tandem.prepare.bev_log_builder import (
    BASE_ATTRIBUTES,
    SHARE_ATTRIBUTES,
    SHARE_OF,
    build_bev_log,
    write_bev_log,
)
from tests.test_charging_infrastructure import _index, _infra, _step, _steps, _track, _tracks


def _share(log, vehicle, flag, hhmm):
    return float(log[(vehicle, SHARE_OF[flag])].iloc[_step(hhmm)])


# ---------------------------------------------------------------------------
# 1. builder
# ---------------------------------------------------------------------------


class TestBuilderShares:
    def test_column_names(self):
        assert SHARE_OF == {"atbase": "atbase_share", "atac": "atac_share", "atdc": "atdc_share"}
        assert SHARE_ATTRIBUTES == ("atbase_share", "atac_share", "atdc_share")
        assert BASE_ATTRIBUTES == ("atbase", "dsoc", "consumption", "atac", "atdc", "dist")

    def test_depot_stop_inside_a_step_counts_with_its_minutes(self):
        # 10:05 to 10:25 at the depot: no full 15-min step, so no boolean step at all,
        # but 10 of 15 min in the 10:00 step and 10 of 15 min in the 10:15 step.
        tracks = _tracks(
            [
                _track("A", "08:00", "10:05", home_base=True),
                _track("A", "10:25", "12:00", home_base=False),
            ]
        )
        log = build_bev_log(tracks, _index())
        assert not _steps(log, "bev0", "atbase") & {_step("10:00"), _step("10:15")}
        assert _share(log, "bev0", "atbase", "10:00") == pytest.approx(10 / 15)
        assert _share(log, "bev0", "atbase", "10:15") == pytest.approx(10 / 15)
        assert _share(log, "bev0", "atbase", "09:45") == 0.0
        assert _share(log, "bev0", "atbase", "10:30") == 0.0

    def test_seconds_precision(self):
        tracks = _tracks(
            [
                _track("A", "2025-01-06 08:00:00", "2025-01-06 10:05:30", home_base=True),
                _track("A", "2025-01-06 10:10:00", "2025-01-06 12:00:00"),
            ]
        )
        log = build_bev_log(tracks, _index())
        assert _share(log, "bev0", "atbase", "10:00") == pytest.approx(270 / 900)

    def test_boolean_columns_are_unchanged(self):
        tracks = _tracks(
            [
                _track("A", "06:07", "08:52", home_base=True),
                _track("A", "09:31", "10:03", rest_area=True),
                _track("A", "11:00", "11:40", home_base=True),
            ]
        )
        with_shares = build_bev_log(tracks, _index(), infrastructure=_infra())
        without = build_bev_log(tracks, _index(), infrastructure=_infra(), with_shares=False)
        pd.testing.assert_frame_equal(with_shares[without.columns], without)
        assert list(without.columns.get_level_values(1)) == list(BASE_ATTRIBUTES)

    def test_boolean_true_means_share_one_and_shares_never_exceed_one(self):
        tracks = _tracks(
            [
                _track("A", "06:07", "08:52", home_base=True),
                _track("A", "09:31", "10:03", rest_area=True),
                _track("A", "10:20", "10:20", rest_area=True),  # zero duration
                _track("A", "11:00", "11:40", home_base=True),
                _track("A", "11:10", "11:50", home_base=True),  # overlaps the previous track
            ]
        )
        log = build_bev_log(tracks, _index(), infrastructure=_infra())
        total = np.zeros(len(log))
        for flag, share in SHARE_OF.items():
            s = log[("bev0", share)].to_numpy()
            b = log[("bev0", flag)].to_numpy(dtype=bool)
            assert ((s >= 0) & (s <= 1)).all()
            assert (s[b] == 1.0).all()
            total += s
        assert (total <= 1.0 + 1e-12).all()

    def test_external_share_follows_the_d34_rules(self):
        # Motorway stop 08:05 to 08:40 (35 min >= 15 min): DC share 10/15, 1, 10/15.
        tracks = _tracks(
            [
                _track("A", "06:00", "08:05", rest_area=True),
                _track("A", "08:40", "10:00", home_base=True),
            ]
        )
        log = build_bev_log(tracks, _index(), infrastructure=_infra())
        assert _share(log, "bev0", "atdc", "08:00") == pytest.approx(10 / 15)
        assert _share(log, "bev0", "atdc", "08:15") == 1.0
        assert _share(log, "bev0", "atdc", "08:30") == pytest.approx(10 / 15)
        assert log[("bev0", "atac_share")].sum() == 0.0
        assert _share(log, "bev0", "atbase", "08:15") == 0.0

    def test_external_share_needs_the_whole_stop_to_reach_min_stop(self):
        # 08:05 to 08:17, 12 min: below 15 min, no external share anywhere.
        tracks = _tracks(
            [
                _track("A", "06:00", "08:05", rest_area=True),
                _track("A", "08:17", "10:00", home_base=True),
            ]
        )
        log = build_bev_log(tracks, _index(), infrastructure=_infra())
        assert log[("bev0", "atdc_share")].sum() == 0.0
        # the same 12 min at the depot count, the minimum stop is a public charging rule
        tracks = _tracks(
            [
                _track("A", "06:00", "08:05", home_base=True),
                _track("A", "08:17", "10:00", home_base=True),
            ]
        )
        log = build_bev_log(tracks, _index())
        assert _share(log, "bev0", "atbase", "08:00") == pytest.approx(10 / 15)
        assert _share(log, "bev0", "atbase", "08:15") == pytest.approx(2 / 15)

    def test_no_external_share_without_infrastructure(self):
        tracks = _tracks([_track("A", "06:00", "08:05", rest_area=True), _track("A", "09:40", "10:00", home_base=True)])
        log = build_bev_log(tracks, _index())
        assert log[("bev0", "atdc_share")].sum() == 0.0 and log[("bev0", "atac_share")].sum() == 0.0

    def test_before_first_track_and_vehicle_without_tracks(self):
        tracks = _tracks([_track("A", "06:10", "08:00")])
        log = build_bev_log(tracks, _index(), vehicle_ids=["A", "B"])
        assert _share(log, "bev0", "atbase", "06:00") == pytest.approx(10 / 15)
        assert _share(log, "bev0", "atbase", "05:45") == 1.0
        assert (log[("bev1", "atbase_share")] == 1.0).all()
        log = build_bev_log(tracks, _index(), vehicle_ids=["A", "B"], assume_depot_before_first_track=False)
        assert _share(log, "bev0", "atbase", "05:45") == 0.0
        assert (log[("bev1", "atbase_share")] == 0.0).all()

    def test_depot_hours_are_the_stop_time(self):
        # Shares add up to the exact stop duration inside the window.
        tracks = _tracks(
            [
                _track("A", "06:07", "08:52", home_base=True),
                _track("A", "13:31", "14:03"),
            ]
        )
        log = build_bev_log(tracks, _index(), assume_depot_before_first_track=False)
        hours = log[("bev0", "atbase_share")].sum() * 0.25
        assert hours == pytest.approx((13 * 60 + 31 - (8 * 60 + 52)) / 60)

    def test_written_log_header(self, tmp_path):
        tracks = _tracks([_track("A", "06:00", "08:00", home_base=True)])
        path = write_bev_log(build_bev_log(tracks, _index()), tmp_path / "bev_log.csv")
        first, second = path.read_text(encoding="utf-8").splitlines()[:2]
        assert first == ",".join(["time"] + ["bev0"] * 9)
        assert second == ",".join(["time"] + list(BASE_ATTRIBUTES) + list(SHARE_ATTRIBUTES))

    def test_cli_no_shares_switch(self, tmp_path):
        from tandem.prepare.bev_log_builder import main

        tracks = _tracks([_track("A", "06:00", "08:00", home_base=True)])
        src = tmp_path / "tracks.csv"
        tracks.to_csv(src, index=False)
        out = tmp_path / "log.csv"
        main(["--tracks", str(src), "--out", str(out), "--start", "2025-01-06", "--end", "2025-01-07", "--no-shares"])
        assert out.read_text(encoding="utf-8").splitlines()[1].count("_share") == 0
        main(["--tracks", str(src), "--out", str(out), "--start", "2025-01-06", "--end", "2025-01-07"])
        assert out.read_text(encoding="utf-8").splitlines()[1].count("_share") == 3


# ---------------------------------------------------------------------------
# 2. year profile (D29 wall-clock mapping)
# ---------------------------------------------------------------------------


class TestYearProfileShares:
    """One observed week, Mon 2023-11-13 to Mon 2023-11-20 (no DST change), one truck
    that drives Sunday 02:00 to 02:07 back to the depot. Cycled onto 301 days from
    2024-12-30, which contains both 2025 DST changes (03-30 and 10-26)."""

    SIM_DAYS = 301

    @pytest.fixture(scope="class")
    @classmethod
    def profile(cls):
        from tandem.prepare.year_profile import build_year_bev_log

        tz = "Europe/Berlin"
        track = {
            "vehicle_id": "secret_E",
            "distance_km": 3.0,
            "energy_consumption_kwh_cleaned": 7.0,
            "avg_energy_consumption_kwh/km_cleaned": 1.0,
            "home_base": True,
            "cid": -1,
            "rest_area": False,
            "service_area_fuel": False,
            "industrial_area": False,
            "start_time": str(pd.Timestamp("2023-11-19 02:00").tz_localize(tz)),
            "stop_time": str(pd.Timestamp("2023-11-19 02:07").tz_localize(tz)),
        }
        return build_year_bev_log(
            pd.DataFrame([track]),
            obs_start="2023-11-13",
            obs_end="2023-11-20",
            sim_start="2024-12-30",
            sim_days=cls.SIM_DAYS,
            holidays={},
            freq="15min",
            tz=tz,
        )

    @staticmethod
    def _at(log, local):
        ts = pd.Timestamp(local, tz="Europe/Berlin")
        return log.loc[ts]

    def test_source_week(self, profile):
        obs = profile.observed_log
        row = self._at(obs, "2023-11-19 02:00")
        assert row[("bev0", "atbase_share")] == pytest.approx(8 / 15)
        assert not row[("bev0", "atbase")]

    def test_shares_are_copied_by_wall_clock(self, profile):
        log = profile.year_log
        row = self._at(log, "2025-01-05 02:00")
        assert row[("bev0", "atbase_share")] == pytest.approx(8 / 15)
        assert self._at(log, "2025-01-05 02:15")[("bev0", "atbase_share")] == 1.0

    def test_repeated_autumn_hour_gets_the_share_twice(self, profile):
        log = profile.year_log
        both = log[(log.index.tz_convert("Europe/Berlin").tz_localize(None) == pd.Timestamp("2025-10-26 02:00"))]
        assert len(both) == 2
        assert np.allclose(both[("bev0", "atbase_share")].to_numpy(), 8 / 15)
        assert both[("bev0", "consumption")].sum() * 0.25 / 1000 == pytest.approx(7.0)

    def test_skipped_spring_hour_turns_the_receiver_into_a_driving_step(self, profile):
        log = profile.year_log
        row = self._at(log, "2025-03-30 01:45")
        assert row[("bev0", "consumption")] > 0
        assert not row[("bev0", "atbase")]
        assert row[("bev0", "atbase_share")] == 0.0
        # the neighbour before it is untouched
        assert self._at(log, "2025-03-30 01:30")[("bev0", "atbase_share")] == 1.0

    def test_checks_report_the_shares(self, profile):
        from tandem.prepare.year_profile import year_profile_checks

        report = year_profile_checks(
            profile.observed_log, profile.year_log, profile.week_starts, sim_days=self.SIM_DAYS
        )
        assert report["passed"]
        syn = report["availability_shares"]["synthetic"]
        assert syn["present"]
        assert syn["out_of_range_steps"] == syn["sum_above_one_steps"] == 0
        assert syn["flag_true_share_below_one_steps"] == 0

    def test_inconsistent_shares_fail_the_checks(self, profile):
        from tandem.prepare.year_profile import YearProfileCheckError, year_profile_checks

        broken = profile.year_log.copy()
        broken[("bev0", "atbase_share")] = 0.5  # booleans True there now have share 0.5
        with pytest.raises(YearProfileCheckError, match="availability shares"):
            year_profile_checks(profile.observed_log, broken, profile.week_starts, sim_days=self.SIM_DAYS)

    def test_without_shares_the_year_log_has_the_base_columns(self):
        from tandem.prepare.year_profile import build_year_bev_log, year_profile_checks

        tz = "Europe/Berlin"
        track = {
            "vehicle_id": "x",
            "distance_km": 3.0,
            "energy_consumption_kwh_cleaned": 7.0,
            "avg_energy_consumption_kwh/km_cleaned": 1.0,
            "home_base": True,
            "cid": -1,
            "start_time": str(pd.Timestamp("2023-11-19 02:00").tz_localize(tz)),
            "stop_time": str(pd.Timestamp("2023-11-19 02:07").tz_localize(tz)),
        }
        prof = build_year_bev_log(
            pd.DataFrame([track]),
            obs_start="2023-11-13",
            obs_end="2023-11-20",
            sim_start="2024-12-30",
            sim_days=7,
            holidays={},
            tz=tz,
            with_shares=False,
        )
        assert list(prof.year_log.columns.get_level_values(1)) == list(BASE_ATTRIBUTES)
        report = year_profile_checks(prof.observed_log, prof.year_log, prof.week_starts, sim_days=7)
        assert report["availability_shares"]["synthetic"] == {"present": False}


# ---------------------------------------------------------------------------
# 3. REVOL-E-TION: resampling, flow bounds, pypsa guard (fourth adaptation, NOTICE)
# ---------------------------------------------------------------------------


def _write_share_log(path, n, freq, start="2025-01-06", **columns):
    """One truck bev0. columns: per-step arrays for any attribute, missing booleans
    False, missing floats 0. Share columns only if given."""
    tz = "Europe/Berlin"
    index = pd.date_range(start, periods=n, freq=freq, tz=tz)
    data = {("time", "time"): [t.isoformat(sep=" ") for t in index]}
    for attr in ("atbase", "dsoc", "consumption", "atac", "atdc", "dist"):
        default = np.zeros(n, dtype=bool) if attr in SHARE_OF else np.zeros(n)
        data[("bev0", attr)] = np.asarray(columns.get(attr, default))
    for share in SHARE_ATTRIBUTES:
        if share in columns:
            data[("bev0", share)] = np.asarray(columns[share], dtype=float)
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _fake_fleet(tmp_path, dti, timestep="1h"):
    import logging
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    return SimpleNamespace(
        name="vehicles",
        filename="timeseries/bev_log",
        scenario=SimpleNamespace(
            paths=SimpleNamespace(input=tmp_path),
            location=SimpleNamespace(timezone=ZoneInfo("Europe/Berlin")),
            timestep=SimpleNamespace(td=pd.Timedelta(timestep)),
            logger=logging.getLogger("test_availability_shares"),
            times=SimpleNamespace(sim=SimpleNamespace(dti=dti)),
        ),
    )


class TestRevoletionReadLogfile:
    def test_shares_are_averaged_booleans_point_sampled(self, tmp_path):
        from revoletion import blocks

        n = 8  # two hours of 15-min steps
        atbase = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
        share = np.array([0.4, 1, 1, 1, 1, 1, 1, 0.2])
        _write_share_log(
            tmp_path / "timeseries" / "bev_log.csv",
            n,
            "15min",
            atbase=atbase,
            atbase_share=share,
            atac_share=np.zeros(n),
            atdc_share=np.zeros(n),
        )
        dti = pd.date_range("2025-01-06", periods=2, freq="1h", tz="Europe/Berlin")
        df = blocks.Fleet.read_logfile(_fake_fleet(tmp_path, dti))
        assert df[("bev0", "atbase_share")].tolist() == pytest.approx([3.4 / 4, 3.2 / 4])
        assert df[("bev0", "atbase")].tolist() == [False, True]  # unchanged: value at the full hour

    def test_log_without_shares_reads_as_before(self, tmp_path):
        from revoletion import blocks

        n = 8
        _write_share_log(
            tmp_path / "timeseries" / "bev_log.csv", n, "15min", atbase=np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
        )
        dti = pd.date_range("2025-01-06", periods=2, freq="1h", tz="Europe/Berlin")
        df = blocks.Fleet.read_logfile(_fake_fleet(tmp_path, dti))
        assert set(df.columns.get_level_values(1)) == set(BASE_ATTRIBUTES)

    def test_incomplete_share_set_is_refused(self, tmp_path):
        from revoletion import blocks

        _write_share_log(tmp_path / "timeseries" / "bev_log.csv", 8, "15min", atbase_share=np.ones(8))
        dti = pd.date_range("2025-01-06", periods=2, freq="1h", tz="Europe/Berlin")
        with pytest.raises(ValueError, match="share"):
            blocks.Fleet.read_logfile(_fake_fleet(tmp_path, dti))


class TestRevoletionAvailability:
    def _log(self, **cols):
        n = 3
        dti = pd.date_range("2025-01-06", periods=n, freq="1h", tz="Europe/Berlin")
        base = {"atbase": [True, False, True], "atac": [False] * 3, "atdc": [False, True, False]}
        base.update(cols)
        return pd.DataFrame(base, index=dti), dti

    def test_share_column_wins(self):
        from revoletion import events

        log, dti = self._log(atbase_share=[1.0, 0.25, 0.5], atac_share=[0.0] * 3, atdc_share=[0, 0.5, 0])
        assert events.availability(log, "atbase", dti).tolist() == [1.0, 0.25, 0.5]
        assert events.availability(log, "atdc", dti).tolist() == [0.0, 0.5, 0.0]

    def test_boolean_fallback_is_the_old_int_cast(self):
        from revoletion import events

        log, dti = self._log()
        got = events.availability(log, "atbase", dti)
        pd.testing.assert_series_equal(got, log.loc[dti, "atbase"].astype(int))

    def test_out_of_range_share_is_refused(self):
        from revoletion import events

        log, dti = self._log(atbase_share=[1.2, 0, 0], atac_share=[0.0] * 3, atdc_share=[0.0] * 3)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            events.availability(log, "atbase", dti)

    def test_pypsa_backend_refuses_share_columns(self):
        from types import SimpleNamespace

        from revoletion.optimization.pypsa_backend._pypsa_energy_system_constructor import (
            _refuse_availability_shares,
        )

        log, _ = self._log(atbase_share=[1.0] * 3, atac_share=[0.0] * 3, atdc_share=[0.0] * 3)
        with pytest.raises(NotImplementedError, match="D39"):
            _refuse_availability_shares(SimpleNamespace(name="bev0", log=log))
        plain, _ = self._log()
        _refuse_availability_shares(SimpleNamespace(name="bev0", log=plain))


# ---------------------------------------------------------------------------
# 4. C2 in the optimizer view uses the same shares (D35 lesson)
# ---------------------------------------------------------------------------

from tests.test_c2_optimizer_view import _set, _template, _trip, _write_log  # noqa: E402


def _write_c2_log(path, trucks, start="2025-01-06", days=2, freq="1h"):
    """_write_log plus share columns: each truck dict may carry atbase_share etc.,
    a missing share defaults to its boolean as 0/1."""
    _write_log(path, trucks, start=start, days=days, freq=freq)
    df = pd.read_csv(path, header=[0, 1])
    for v, spec in enumerate(trucks):
        for flag, share in SHARE_OF.items():
            default = df[(f"bev{v}", flag)].astype(bool).astype(float).to_numpy()
            df[(f"bev{v}", share)] = np.asarray(spec.get(share, default), dtype=float)
    df.to_csv(path, index=False)
    return path


def _verdict(tmp_path, truck, availability, tol=0.05, days=2):
    from tandem.plan.fleet_state import (
        OptimizerVehiclePhysics,
        compute_electrification_scores_optimizer_view,
    )

    template = _set(_template(), "scenario", "sim_duration", days)
    log = _write_c2_log(tmp_path / "timeseries" / "bev_log.csv", [truck], days=days)
    physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
    (s,) = compute_electrification_scores_optimizer_view(
        log, 1, physics, tol, backup="strict", availability=availability
    )
    return s


def _two_trips(dc_share):
    """2 x 50 kWh with a stop in hour 9 that is not a whole flagged step (atdc False).
    Public DC 50 kW gives 45 kWh in the cell per full hour, needed are
    2 x 55.6 - 75 = 36.1 kWh."""
    hours = np.arange(48)
    return {
        "consumption": _trip(48, 8, 1, 50_000) + _trip(48, 10, 1, 50_000),
        "atbase": ~np.isin(hours, [8, 9, 10]),
        "atdc_share": np.where(hours == 9, dc_share, 0.0),
    }


class TestC2UsesShares:
    def test_names_agree_across_builder_c2_and_revoletion(self):
        from tandem.plan.fleet_state import SHARE_OF as C2_SHARE_OF
        from revoletion.events import SHARE_COLUMNS

        assert C2_SHARE_OF == SHARE_OF == SHARE_COLUMNS

    @pytest.mark.parametrize("start", ["2025-01-06", "2025-03-29", "2025-10-25"])
    def test_resampling_identical_to_fleet_read_logfile(self, tmp_path, start):
        from revoletion import blocks

        from tandem.plan.fleet_state import OptimizerVehiclePhysics, load_log_in_optimizer_view

        rng = np.random.default_rng(1)
        n = 3 * 96
        trucks = []
        for _ in range(2):
            atbase = rng.random(n) < 0.5
            trucks.append(
                {
                    "consumption": np.where(atbase, 0.0, rng.random(n) * 90_000),
                    "atbase": atbase,
                    "atbase_share": np.where(atbase, 1.0, rng.random(n) * 0.5),
                    "atdc_share": rng.random(n) * 0.5,
                    "atac_share": np.zeros(n),
                }
            )
        log = _write_c2_log(tmp_path / "timeseries" / "bev_log.csv", trucks, start=start, days=3, freq="15min")
        template = _set(
            _set(_template(), "scenario", "starttime", pd.Timestamp(start).strftime("%d.%m.%Y")),
            "scenario",
            "sim_duration",
            3,
        )
        physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
        mine = load_log_in_optimizer_view(log, physics)
        theirs = blocks.Fleet.read_logfile(_fake_fleet(tmp_path, physics.sim_dti))
        pd.testing.assert_frame_equal(mine[theirs.columns], theirs)
        assert ("bev0", "atbase_share") in theirs.columns

    def test_share_counts_where_the_flag_does_not(self, tmp_path):
        truck = _two_trips(0.9)  # 40.5 kWh in the cell, enough
        assert _verdict(tmp_path, truck, "share").backup_failed_days == 0
        assert _verdict(tmp_path, truck, "flag").backup_failed_days == 1

    def test_too_small_share_still_fails(self, tmp_path):
        assert _verdict(tmp_path, _two_trips(0.5), "share").backup_failed_days == 1  # 22.5 kWh

    def test_depot_share(self, tmp_path):
        # 10 kW depot charger -> 8.1 kWh in the cell per full hour. Two 40 kWh trips (44.4 kWh
        # in the cell each) with 5 h at share 0.4 between them = 16.2 kWh: 75 + 16.2 > 88.9.
        hours = np.arange(48)
        cons = _trip(48, 8, 1, 40_000) + _trip(48, 15, 1, 40_000)
        away = (hours >= 8) & (hours <= 15)
        between = (hours >= 10) & (hours < 15)
        truck = {"consumption": cons, "atbase": ~away, "atbase_share": np.where(between, 0.4, (~away).astype(float))}
        assert _verdict(tmp_path, truck, "share", tol=0.0).depot_failed_days == 0
        assert _verdict(tmp_path, truck, "flag", tol=0.0).depot_failed_days == 1

    def test_share_mode_needs_share_columns(self, tmp_path):
        from tandem.plan.fleet_state import (
            OptimizerVehiclePhysics,
            compute_electrification_scores_optimizer_view,
        )

        template = _set(_template(), "scenario", "sim_duration", 2)
        log = _write_log(tmp_path / "log.csv", [{"consumption": _trip(48, 8, 1, 1_000)}], days=2)
        physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
        with pytest.raises(ValueError, match="share columns"):
            compute_electrification_scores_optimizer_view(log, 1, physics, 0.05, availability="share")

    def test_flag_mode_ignores_share_columns(self, tmp_path):
        from tandem.plan.fleet_state import (
            OptimizerVehiclePhysics,
            compute_electrification_scores_optimizer_view,
        )

        truck = _two_trips(0.9)
        template = _set(_template(), "scenario", "sim_duration", 2)
        with_shares = _write_c2_log(tmp_path / "a" / "log.csv", [truck], days=2)
        without = _write_log(tmp_path / "b" / "log.csv", [truck], days=2)
        physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
        (a,) = compute_electrification_scores_optimizer_view(with_shares, 1, physics, 0.05, backup="strict")
        (b,) = compute_electrification_scores_optimizer_view(without, 1, physics, 0.05, backup="strict")
        assert vars(a) == vars(b)


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


@pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")
class TestC2AgreesWithRevoletionOnShares:
    """REVOL-E-TION solved on a one-truck scenario whose log carries the stop as a share
    only (no flagged step): feasible exactly when C2 in share mode says so, and the flag
    view would have called both cases infeasible."""

    @pytest.mark.parametrize("dc_share,expected", [(0.9, True), (0.5, False)])
    def test_verdicts_agree(self, tmp_path, dc_share, expected):
        from tests.fixtures.revoletion_harness import run_scenario
        from tests.test_c2_optimizer_view import _revoletion_one_truck_scenario

        truck = _two_trips(dc_share)
        s = _verdict(tmp_path, truck, "share")
        assert (s.backup_failed_days == 0) == expected
        template = _set(_template(), "scenario", "sim_duration", 2)
        scenario_csv = _revoletion_one_truck_scenario(tmp_path / "scenario.csv", template)
        result = run_scenario(scenario_csv, tmp_path / "out")
        assert result.status in ("successful", "infeasible"), result.exception
        assert (result.status == "successful") == expected
