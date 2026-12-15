"""D186 stage 1: raw telematics to the trip table (src/tandem/prepare/telematics.py). Fast, no solver."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tandem.prepare import telematics as tm
from tests import telematics_support as ts

TZ = "Europe/Berlin"


@pytest.fixture(scope="module")
def seg():
    return tm.segmentation_from_config(tm.load_config())


def _write(tmp_path, df, name="telematics.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _trips(tmp_path, df, seg, sites=None):
    raw = tm.read_raw(_write(tmp_path, df))
    return tm.build_trips(raw, sites, seg, TZ)


def test_settings_come_from_the_configs(seg):
    # min_stop_h equals the infrastructure configs (Regulation (EC) No 561/2006 Art. 7), the gap the model config
    assert seg.min_stop_h == 0.25 and seg.max_gap_s == 30.0
    assert seg.stationary_speed_kmh == 2.0 and seg.max_step_speed_m_s == 50.0


def test_a_missing_setting_is_refused():
    cfg = tm.load_config()
    cfg["segmentation"]["min_stop_h"] = "TODO(param)"
    with pytest.raises(ValueError, match="no value is invented"):
        tm.segmentation_from_config(cfg)


def test_out_and_back_gives_two_trips_with_stop_classes(tmp_path, seg):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=12.0)
    trips, per_truck = _trips(tmp_path, df, seg, ts.sites(12.0, "motorway"))
    assert list(trips.columns) == tm.TRIP_COLUMNS
    assert len(trips) == 2
    assert trips["energy_consumption_kwh_cleaned"].isna().all()
    first, second = trips.iloc[0], trips.iloc[1]
    assert bool(first["rest_area"]) and not bool(first["home_base"])
    assert bool(second["home_base"]) and not bool(second["rest_area"])
    assert first["distance_km"] == pytest.approx(12.0, rel=0.02)
    assert per_truck["1"]["km_source"] == {"odometer": 2, "gps": 0}
    assert pd.Timestamp(first["start_time"]).utcoffset() == pd.Timedelta(hours=1)


def test_site_class_and_other(tmp_path, seg):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=12.0)
    trips, _ = _trips(tmp_path, df, seg, ts.sites(12.0, "site"))
    assert bool(trips.iloc[0]["industrial_area"])
    trips, _ = _trips(tmp_path, df, seg, ts.sites(12.0).iloc[:1])  # only the depot is known
    assert not trips.iloc[0][["home_base", "rest_area", "industrial_area"]].any()


def test_gps_distance_when_no_odometer(tmp_path, seg):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=12.0, odometer0=None)
    trips, per_truck = _trips(tmp_path, df, seg, ts.sites())
    assert per_truck["1"]["km_source"] == {"odometer": 0, "gps": 2}
    assert trips["distance_km"].tolist() == pytest.approx([12.0, 12.0], rel=0.02)


def test_a_stop_shorter_than_min_stop_stays_inside_the_trip(tmp_path, seg):
    df = ts.out_and_back(pd.Timestamp("2025-03-03T08:00:00+01:00"), km=12.0, short_stop_at_s=200, short_stop_s=600)
    trips, _ = _trips(tmp_path, df, seg, ts.sites())
    assert len(trips) == 2


def test_a_standstill_with_the_logger_on_ends_the_trip_when_long_enough(tmp_path, seg):
    df = ts.drive(pd.Timestamp("2025-03-03T08:00:00+01:00"), 0.0, 8.0, 80.0, short_stop_at_s=200, short_stop_s=1200)
    trips, _ = _trips(tmp_path, df, seg)
    assert len(trips) == 2


def test_a_logging_gap_while_moving_does_not_split(tmp_path, seg):
    df = ts.drive(pd.Timestamp("2025-03-03T08:00:00+01:00"), 0.0, 30.0, 80.0)
    df = df.drop(index=range(300, 300 + 900)).reset_index(drop=True)  # 15 min dropout while driving
    trips, _ = _trips(tmp_path, df, seg)
    assert len(trips) == 1


def test_timestamps_without_offset_are_refused(tmp_path):
    df = ts.drive(pd.Timestamp("2025-03-03T08:00:00+01:00"), 0.0, 6.0, 80.0)
    df["timestamp"] = df["timestamp"].str.slice(0, 19)
    with pytest.raises(ValueError, match="without UTC offset"):
        tm.read_raw(_write(tmp_path, df))


def test_missing_required_column_is_refused(tmp_path):
    df = ts.drive(pd.Timestamp("2025-03-03T08:00:00+01:00"), 0.0, 6.0, 80.0).drop(columns=["latitude"])
    with pytest.raises(ValueError, match="latitude"):
        tm.read_raw(_write(tmp_path, df))


def test_sites_are_validated(tmp_path):
    bad = ts.sites().assign(location_class=["depot", "harbour"])
    path = tmp_path / "sites.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="harbour"):
        tm.read_sites(path)


def test_depot_wins_over_an_overlapping_site():
    sites = pd.DataFrame(
        {
            "site_id": ["S", "D"],
            "latitude": [ts.DEPOT_LAT] * 2,
            "longitude": [ts.DEPOT_LON] * 2,
            "radius_m": [500.0, 300.0],
            "location_class": ["site", "depot"],
        }
    )
    assert tm.classify_position(ts.DEPOT_LAT, ts.DEPOT_LON, sites) == ("depot", "D")


def test_numeric_ids_sort_numerically():
    assert tm.vehicle_ids_sorted(["10", "2", "1"]) == ["1", "2", "10"]
    assert tm.vehicle_ids_sorted(["b", "a"]) == ["a", "b"]


def test_run_writes_trips_and_report(tmp_path):
    df = ts.week()
    raw = _write(tmp_path, df)
    sites = tmp_path / "sites.csv"
    ts.sites().to_csv(sites, index=False)
    obs = tm.window_from_settings({"observed_window": {"start": "2025-03-03", "end": "2025-03-10"}}, TZ)
    report = tm.run(raw, sites, TZ, tmp_path / "out", obs=obs)
    trips = pd.read_csv(tmp_path / "out" / "trips.csv")
    assert len(trips) == 10 and report["trips"] == 10
    saved = json.loads((tmp_path / "out" / "prepare_report.json").read_text(encoding="utf-8"))
    assert saved["observed_window"]["whole_weeks"] == 1
    assert saved["sampling"]["median_s"] == 1.0
    assert saved["per_truck"]["1"]["calendar_weeks_with_samples"] == 1
    assert saved["gaps_in_trips"]["trips_with_gap"] == 0
    # without the window from depot.yaml the data alone (Monday to Friday) hold no whole week
    assert tm.run(raw, sites, TZ, tmp_path / "out2")["observed_window"]["whole_weeks"] == 0


def test_step_distance_drops_jumps():
    lat = np.array([51.0, 51.0, 52.0])
    lon = np.array([10.0, 10.0001, 10.0001])
    d = tm.step_m(lat, lon, np.array([0.0, 1.0, 2.0]), 50.0)
    assert d[0] == pytest.approx(7.0, abs=0.1) and d[1] == 0.0


def test_the_example_depot_resolves_its_raw_files_and_settings(tmp_path):
    from tandem.depots import resolve

    depot = resolve("example")
    assert depot.raw_telematics.name == "telematics.csv.xz" and depot.raw_telematics.is_file()
    assert depot.sites.is_file()
    settings = depot.settings()
    assert settings["timezone"] == "Europe/Berlin" and settings["holidays"] == {"country": "DE", "region": "TH"}
    assert resolve(folder=tmp_path).settings() == {}
