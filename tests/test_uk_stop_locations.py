"""Review 2 M6: OSM stop classification and motorway-only public charging of Depot C."""

import json

import pandas as pd

from tandem.prepare.transforms import transform_uk_telematics as uk
from tandem.prepare.uk_depot_c.stop_locations import StopClassifier

M_PER_DEG = 111_320.0


def _osm(tmp_path):
    # a square service area around (52.0, -1.0) of about 200 m side, and a rest area node at (52.1, -1.0)
    d = 0.0009
    ring = [
        {"lat": 52.0 - d, "lon": -1.0 - d},
        {"lat": 52.0 - d, "lon": -1.0 + d},
        {"lat": 52.0 + d, "lon": -1.0 + d},
        {"lat": 52.0 + d, "lon": -1.0 - d},
        {"lat": 52.0 - d, "lon": -1.0 - d},
    ]
    data = {
        "elements": [
            {"type": "way", "id": 1, "tags": {"highway": "services"}, "geometry": ring},
            {"type": "node", "id": 2, "lat": 52.1, "lon": -1.0, "tags": {"highway": "rest_area"}},
            {"type": "node", "id": 3, "lat": 53.0, "lon": -1.0, "tags": {"highway": "primary"}},
        ]
    }
    p = tmp_path / "osm.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_classifier_inside_near_and_far(tmp_path):
    c = StopClassifier(_osm(tmp_path), tolerance_m=150.0, lat0=52.0)
    assert c.n_features == {"service_area_fuel": 1, "rest_area": 1}
    assert c(52.0, -1.0) == {"rest_area": False, "service_area_fuel": True}  # inside the area
    assert c(52.0 + 0.0009 + 100 / M_PER_DEG, -1.0)["service_area_fuel"]  # 100 m outside the outline
    assert not c(52.0 + 0.0009 + 300 / M_PER_DEG, -1.0)["service_area_fuel"]  # 300 m outside
    assert c(52.1 + 120 / M_PER_DEG, -1.0) == {"rest_area": True, "service_area_fuel": False}
    assert c(53.0, -1.0) == {"rest_area": False, "service_area_fuel": False}  # other highway tag ignored
    assert c(float("nan"), -1.0) == {"rest_area": False, "service_area_fuel": False}


def test_motorway_only_infrastructure():
    base = uk.public_dc_infrastructure(0.25)
    assert all(
        base.locations[k].channel == "dc" and base.locations[k].is_external for k in ("motorway", "site", "other")
    )
    mw = uk.public_dc_infrastructure(0.25, motorway_only=True)
    assert mw.locations["motorway"].channel == "dc" and mw.locations["motorway"].is_external
    assert not mw.locations["site"].is_external and not mw.locations["other"].is_external


def test_tracks_table_columns_unchanged_without_classifier(tmp_path):
    legs = pd.DataFrame(
        {
            "leg_id": [1],
            "truck": ["t1"],
            "start": [pd.Timestamp("2021-07-01 06:00", tz="UTC")],
            "end": [pd.Timestamp("2021-07-01 08:00", tz="UTC")],
            "km": [100.0],
            "km_source": ["odometer"],
            "at_depot_end": [False],
            "end_lat": [52.0],
            "end_lon": [-1.0],
        }
    )
    t, _ = uk.build_tracks_table(legs, energy_kwh_per_km=1.2)
    assert list(t.columns) == [
        "vehicle_id",
        "start_time",
        "stop_time",
        "distance_km",
        "energy_consumption_kwh_cleaned",
        "home_base",
        "leg_id",
        "km_source",
    ]
    c = StopClassifier(_osm(tmp_path), tolerance_m=150.0, lat0=52.0)
    t2, _ = uk.build_tracks_table(legs, energy_kwh_per_km=1.2, stop_classifier=c)
    assert bool(t2["service_area_fuel"].iloc[0]) and not bool(t2["rest_area"].iloc[0])
    assert t2.drop(columns=["rest_area", "service_area_fuel"]).equals(t)
