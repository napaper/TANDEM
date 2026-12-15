"""D186 stage 3: energy per trip from raw speed and altitude, fallback, vehicle log (src/tandem/electrify/trips.py).
Fast, no solver."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tandem.electrify import longitudinal as lon
from tandem.electrify import trips as et
from tandem.prepare import telematics as tm
from tests import telematics_support as ts

TZ = "Europe/Berlin"


@pytest.fixture(scope="module")
def cfg():
    return tm.load_config()


@pytest.fixture(scope="module")
def seg(cfg):
    return tm.segmentation_from_config(cfg)


@pytest.fixture(scope="module")
def model(cfg):
    return lon.load_model_config(tm.model_config_path(cfg))


def _raw(tmp_path, df):
    path = tmp_path / "raw.csv"
    df.to_csv(path, index=False)
    return tm.read_raw(path)


def _table(tmp_path, df, cfg, seg, model, mode=None, sites=None):
    raw = _raw(tmp_path, df)
    trips, _ = tm.build_trips(raw, sites if sites is not None else ts.sites(), seg, TZ)
    settings = et.energy_settings(cfg)
    if mode:
        settings["gap_handling"] = mode
    return trips, *et.energy_table(trips, raw, model, settings, seg)


def test_flat_constant_speed_matches_the_hand_calculation(tmp_path, cfg, seg, model):
    # docs/parameters_matrix.csv: 80 km/h on the flat gives 1.093 kWh/km
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0, kmh=80.0)
    trips, table, fallback = _table(tmp_path, df, cfg, seg, model)
    assert (table["method"] == "model").all()
    assert table["kwh_per_km"].tolist() == pytest.approx([1.093, 1.093], abs=0.03)
    assert table["kwh"].tolist() == pytest.approx((table["kwh_per_km"] * trips["distance_km"]).tolist())
    assert fallback == pytest.approx(table["kwh_per_km"].mean(), rel=0.01)


def test_a_climb_costs_more_than_the_descent(tmp_path, cfg, seg, model):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0, kmh=80.0)
    x = (df["longitude"] - ts.DEPOT_LON) * ts.M_PER_DEG_LON
    df["altitude_m"] = 300.0 + 0.01 * x  # 1 % up on the way out
    _, table, _ = _table(tmp_path, df, cfg, seg, model)
    assert table["kwh"].iloc[0] > table["kwh"].iloc[1]


def test_a_gap_rejects_the_trip_under_chapter_3_and_splits_it_otherwise(tmp_path, cfg, seg, model):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0, kmh=80.0)
    df = df.drop(index=range(400, 460)).reset_index(drop=True)  # 60 s dropout on the way out
    _, table, fallback = _table(tmp_path, df, cfg, seg, model, mode="reject_trip")
    assert table["method"].tolist() == ["fallback", "model"]
    assert table["reason"].iloc[0] == "gap" and table["largest_gap_s"].iloc[0] == pytest.approx(60.0)
    assert table["kwh_per_km"].iloc[0] == pytest.approx(fallback)
    _, table, _ = _table(tmp_path, df, cfg, seg, model, mode="split_pieces")
    assert table["method"].tolist() == ["model", "model"]
    assert table["pieces"].iloc[0] == 2


def test_short_trips_take_the_fleet_fallback(tmp_path, cfg, seg, model):
    long_ = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0)
    short = ts.out_and_back(pd.Timestamp("2025-03-04T08:00:00+01:00"), km=3.0)
    sites = pd.concat([ts.sites(20.0), ts.sites(3.0).iloc[1:].assign(site_id="S2")], ignore_index=True)
    _, table, fallback = _table(tmp_path, pd.concat([long_, short], ignore_index=True), cfg, seg, model, sites=sites)
    assert table["method"].tolist() == ["model", "model", "fallback", "fallback"]
    assert set(table["reason"].iloc[2:]) == {"short"}
    assert fallback == pytest.approx(table["kwh_per_km"].iloc[:2].mean())


def test_without_a_modelled_trip_there_is_no_fallback(tmp_path, cfg, seg, model):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=3.0)
    with pytest.raises(ValueError, match="no trip could be modelled"):
        _table(tmp_path, df, cfg, seg, model, sites=ts.sites(3.0))


def test_missing_altitude_is_a_fallback_reason(tmp_path, cfg, seg, model):
    a = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0)
    b = ts.out_and_back(pd.Timestamp("2025-03-04T08:00:00+01:00"), km=20.0, altitude=None)
    _, table, _ = _table(tmp_path, pd.concat([a, b], ignore_index=True), cfg, seg, model, sites=ts.sites(20.0))
    assert table["reason"].iloc[2:].tolist() == ["no_altitude", "no_altitude"]


def test_speed_from_positions_when_the_channel_is_missing(tmp_path, cfg, seg, model):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0, kmh=80.0, odometer0=None)
    with_speed = _table(tmp_path, df, cfg, seg, model, sites=ts.sites(20.0))[1]
    df["speed_kmh"] = np.nan
    without = _table(tmp_path, df, cfg, seg, model, sites=ts.sites(20.0))[1]
    assert (without["method"] == "model").all()
    assert without["kwh_per_km"].tolist() == pytest.approx(with_speed["kwh_per_km"].tolist(), rel=0.05)


def test_gap_measures_follow_chapter_3():
    t = np.array([0.0, 1.0, 2.0, 12.0, 13.0])
    largest, ratio = et.gap_measures(t, 13.0, 1.0)
    assert largest == 9.0 and ratio == pytest.approx(9.0 / 13.0)


def test_unknown_gap_mode_is_refused(cfg):
    bad = {"energy": {**cfg["energy"], "gap_handling": "ignore"}}
    with pytest.raises(ValueError, match="gap_handling"):
        et.energy_settings(bad)


def test_holidays_need_an_explicit_entry():
    with pytest.raises(ValueError, match="holidays"):
        et.holidays_for({}, date(2025, 4, 1), date(2025, 5, 1))
    assert et.holidays_for({"holidays": "none"}, date(2025, 4, 1), date(2025, 5, 1)) == {}
    th = et.holidays_for({"holidays": {"country": "DE", "region": "TH"}}, date(2025, 4, 1), date(2025, 5, 6))
    assert set(th) == {date(2025, 4, 18), date(2025, 4, 21), date(2025, 5, 1)}


def test_scenario_period_reads_the_template(tmp_path):
    path = tmp_path / "base.csv"
    path.write_text("block,key,x\nscenario,starttime,07.04.2025\nscenario,sim_duration,28\n", encoding="utf-8")
    start, days = et.scenario_period(path, TZ)
    assert start == pd.Timestamp("2025-04-07", tz=TZ) and days == 28
    path.write_text("block,key,x\nscenario,starttime,07.04.2025\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sim_duration"):
        et.scenario_period(path, TZ)


def test_vehicle_log_cycles_the_observed_week(tmp_path, cfg, seg, model):
    df = ts.week(km=20.0, trucks=("1", "2"))
    raw = _raw(tmp_path, df)
    trips, _ = tm.build_trips(raw, ts.sites(20.0), seg, TZ)
    table, _ = et.energy_table(trips, raw, model, et.energy_settings(cfg), seg)
    trips_e = et.trips_with_energy(trips, table)
    settings = {"holidays": {"country": "DE", "region": "TH"}, "forwarder": "test"}
    profile, report = et.build_vehicle_log(
        trips_e,
        settings=settings,
        tz=TZ,
        sim_start=pd.Timestamp("2025-04-07", tz=TZ),
        sim_days=28,
        obs_start=pd.Timestamp("2025-03-03", tz=TZ),
        obs_end=pd.Timestamp("2025-03-10", tz=TZ),
        expected_vehicles=2,
    )
    assert report["passed"] and report["weeks"]["observed_whole_weeks"] == 1
    assert len(profile.year_log) == 28 * 96
    assert report["holidays"]["target_replaced"] == ["2025-04-18", "2025-04-21", "2025-05-01"]
    log_path, map_path = et.write_log(profile, tmp_path, "test")
    assert pd.read_csv(map_path)["vehicle_id"].tolist() == [1, 2]
    assert b"\r\n" not in log_path.read_bytes()
    # the observed week's energy reappears in every full simulated week without a holiday
    week_kwh = trips_e["energy_consumption_kwh_cleaned"].sum()
    log = profile.year_log
    first_week = sum(log[(v, "consumption")].iloc[: 7 * 96].sum() for v in ("bev0", "bev1")) * 0.25 / 1000
    assert first_week == pytest.approx(week_kwh, rel=1e-6)


def test_negative_energy_is_refused_unless_zeroed(tmp_path, cfg, seg, model, monkeypatch):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=20.0, kmh=80.0)
    raw = _raw(tmp_path, df)
    trips, _ = tm.build_trips(raw, ts.sites(20.0), seg, TZ)
    settings = et.energy_settings(cfg)
    real = lon.track_energy
    calls = []

    def net_recuperation(speed, alt, m):
        calls.append(1)
        res = real(speed, alt, m)
        return res._replace(energy_kwh=-abs(res.energy_kwh)) if len(calls) == 2 else res

    monkeypatch.setattr(et.lon, "track_energy", net_recuperation)
    with pytest.raises(ValueError, match="negative energy"):
        et.energy_table(trips, raw, model, settings, seg)
    calls.clear()
    table, _ = et.energy_table(trips, raw, model, settings, seg, negative_energy="zero")
    assert table["kwh"].iloc[1] == 0.0 and table["reason"].iloc[1] == "negative_set_to_zero"
    assert table["kwh"].iloc[0] > 0


def test_cli_prepare_then_electrify_installs_the_log(tmp_path):
    from tandem.cli import main

    depot = tmp_path / "depot"
    (depot / "raw").mkdir(parents=True)
    ts.week(km=20.0, trucks=("7", "8")).to_csv(depot / "raw" / "telematics.csv.gz", index=False)
    ts.sites(20.0).to_csv(depot / "raw" / "sites.csv", index=False)
    (depot / "scenarios").mkdir()
    (depot / "scenarios" / "base.csv").write_text(
        "block,key,x\nscenario,starttime,07.04.2025\nscenario,sim_duration,14\nvehicles,filename,timeseries/log\n",
        encoding="utf-8",
    )
    (depot / "depot.yaml").write_text(
        "timezone: Europe/Berlin\nholidays: none\nforwarder: test\n"
        "observed_window: {start: '2025-03-03', end: '2025-03-10'}\n",
        encoding="utf-8",
    )
    assert main(["prepare", "--depot-dir", str(depot), "--out", str(tmp_path / "prep")]) == 0
    assert (
        main(
            [
                "electrify",
                "--depot-dir",
                str(depot),
                "--trips",
                str(tmp_path / "prep" / "trips.csv"),
                "--out",
                str(tmp_path / "el"),
                "--install",
            ]
        )
        == 0
    )
    for name in (
        "trip_energy.csv",
        "trips_with_energy.csv",
        "bev_log.csv",
        "bev_log_vehicle_map.csv",
        "bev_log_checks.json",
        "electrify_report.json",
    ):
        assert (tmp_path / "el" / name).is_file(), name
    energy = pd.read_csv(tmp_path / "el" / "trip_energy.csv")
    assert list(energy.columns) == et.TRIP_ENERGY_COLUMNS and len(energy) == 20
    assert (depot / "timeseries" / "log.csv").read_bytes() == (tmp_path / "el" / "bev_log.csv").read_bytes()
    assert pd.read_csv(depot / "timeseries" / "log_vehicle_map.csv")["vehicle_id"].tolist() == [7, 8]
    assert pd.read_csv(depot / "trips.csv")["energy_consumption_kwh_cleaned"].notna().all()
