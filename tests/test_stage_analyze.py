"""Stage 2 Analyze (tandem analyze, D185): definitions on a hand-checkable synthetic log, the shared definitions
with analysis/duty_cycle_stats.py, and a full run on the example depot. Fast, no solver."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tandem.analyze import fleet as fl
from tandem.depots import resolve

ROOT = Path(__file__).resolve().parents[1]
DUTY_TABLE = ROOT / "analysis" / "validation" / "v4.0_C-v4.9_series" / "duty_cycle_stats.csv"


def _log(days: int = 2) -> pd.DataFrame:
    """Two trucks, 15 min steps, local time. bev0 on day 1: away 08:00 to 12:00, 10 km per driving step, a public DC
    stop 10:00 to 10:30 (two steps, no driving); day 2 parked. bev1 parked throughout."""
    idx = pd.date_range("2025-04-07", periods=days * 96, freq="15min", tz="Europe/Berlin")
    n = len(idx)
    cols = {}
    for t in ("bev0", "bev1"):
        atbase = np.ones(n, dtype=bool)
        atdc = np.zeros(n, dtype=bool)
        dist = np.zeros(n)
        cons = np.zeros(n)
        if t == "bev0":
            away = slice(32, 48)  # 08:00 to 12:00
            atbase[away] = False
            atdc[40:42] = True  # 10:00 to 10:30
            drive = np.zeros(n, dtype=bool)
            drive[away] = True
            drive[40:42] = False
            dist[drive] = 10.0
            cons[drive] = 40_000.0  # 40 kW over 0.25 h = 10 kWh per step
        cols.update(
            {
                (t, "atbase"): atbase,
                (t, "dsoc"): 0.0,
                (t, "consumption"): cons,
                (t, "atac"): False,
                (t, "atdc"): atdc,
                (t, "dist"): dist,
                (t, "atbase_share"): atbase.astype(float),
                (t, "atac_share"): 0.0,
                (t, "atdc_share"): atdc.astype(float),
            }
        )
    return pd.DataFrame(cols, index=idx)


class TestDefinitions:
    def test_truck_days_hand_values(self):
        days = fl.truck_days(_log(), "bev0", 0.25)
        d1, d2 = days.iloc[0], days.iloc[1]
        assert d1["km"] == pytest.approx(140.0)  # 16 away steps minus 2 at the stop
        assert d1["kwh"] == pytest.approx(140.0)
        assert d1["first_departure_h"] == 8.0 and d1["last_arrival_h"] == 12.0
        assert d1["depot_dwell_h"] == pytest.approx(20.0)
        assert d1["stops_away"] == 1 and d1["hours_at_stops_away"] == pytest.approx(0.5)
        assert bool(d1["active"]) and not bool(d2["active"])
        assert np.isnan(d2["first_departure_h"])

    def test_per_truck_record(self):
        rec = fl.per_truck(_log(), "bev0", 0.25)
        assert rec["active_days"] == 1 and rec["annual_km"] == pytest.approx(140.0)
        assert list(rec["dep"]) == [8.0] and list(rec["arr"]) == [12.0]
        idle = fl.per_truck(_log(), "bev1", 0.25)
        assert idle["active_days"] == 0 and idle["km"].size == 0

    def test_dist_in_metres(self):
        df = _log()
        df[("bev0", "dist")] *= 1000.0
        assert fl.truck_days(df, "bev0", 0.25, dist_divisor=1000.0).iloc[0]["km"] == pytest.approx(140.0)

    def test_analyze_scales_to_a_year(self):
        res = fl.analyze(_log(days=2), dist_unit="km")
        row = res.per_truck.set_index("truck").loc["bev0"]
        assert row["annual_km"] == pytest.approx(140.0 * 365 / 2)
        assert row["active_days_per_year"] == pytest.approx(365 / 2)
        assert list(res.per_day.columns) == list(fl.PER_DAY_COLUMNS)
        assert list(res.per_truck.columns) == list(fl.PER_TRUCK_COLUMNS)
        assert len(res.per_day) == 4
        h = res.hourly_at_depot
        assert h.loc[9, "active_days"] == 0.0 and h.loc[3, "active_days"] == 1.0
        assert h.loc[9, "all_days"] == pytest.approx(0.75)  # bev0 away on 1 of 2 days, bev1 always home

    def test_irregular_grid_raises(self):
        df = _log().drop(index=_log().index[5])
        with pytest.raises(ValueError, match="regular grid"):
            fl.analyze(df)


@pytest.mark.skipif(not DUTY_TABLE.is_file(), reason="needs the internal paper table (analysis/validation/)")
class TestSharedWithPaperTable:
    """analysis/duty_cycle_stats.py imports these definitions, its table keeps its columns."""

    def test_aggregate_keys_match_paper_table_columns(self):
        header = [ln for ln in DUTY_TABLE.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")][0]
        cols = header.split(",")
        keys = list(fl.fleet_aggregates([fl.per_truck(_log(), "bev0", 0.25)]))
        assert cols == ["depot", "group"] + keys + ["tolled_share_mean"]

    def test_duty_cycle_stats_imports_and_summarises(self):
        path = ROOT / "analysis" / "duty_cycle_stats.py"
        spec = importlib.util.spec_from_file_location("duty_cycle_stats_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        rows = [mod.per_truck(_log(), "bev0")]
        out = mod.summarise("A", "alle", rows, [{"tolled_share": 0.5}])
        assert out["daily_km_mean"] == 140.0 and out["first_departure_median"] == "08:00"
        assert out["tolled_share_mean"] == 0.5 and mod.hhmm(7.5) == "07:30" and mod.ACTIVE_KM == 1.0


def _trips() -> pd.DataFrame:
    """Two trucks over two days (Mon 2025-04-07, Tue 2025-04-08, Europe/Berlin). Truck 7: depot 08:00 to a rest area
    10:00 (100 km, 120 kWh), a 30 min stop there, back to the depot 10:30 to 12:00 (40 km, 50 kWh). Truck 12: one
    night trip 22:00 Monday to 02:00 Tuesday ending at the depot (80 km, 100 kWh), so it spans midnight."""
    rows = [
        ("7", "2025-04-07T08:00:00+02:00", "2025-04-07T10:00:00+02:00", 100.0, 120.0, False, True, False, False),
        ("7", "2025-04-07T10:30:00+02:00", "2025-04-07T12:00:00+02:00", 40.0, 50.0, True, False, False, False),
        ("12", "2025-04-07T22:00:00+02:00", "2025-04-08T02:00:00+02:00", 80.0, 100.0, True, False, False, False),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "vehicle_id",
            "start_time",
            "stop_time",
            "distance_km",
            "energy_consumption_kwh_cleaned",
            "home_base",
            "rest_area",
            "service_area_fuel",
            "industrial_area",
        ],
    )


def _infra(min_stop_h=0.25):
    from tandem.electrify.trips import infrastructure_from

    return infrastructure_from(
        {
            "charging_infrastructure": {
                "name": "test_dc",
                "depot_power_kw": 50,
                "c_rate_max": 0.626,
                "min_stop_h": min_stop_h,
                "locations": {
                    "motorway": {"channel": "dc", "power_kw": 350, "price_eur_per_kwh": 0.5},
                    "site": {"channel": "none"},
                    "other": {"channel": "none"},
                },
            }
        }
    )


def _window():
    tz = "Europe/Berlin"
    return pd.Timestamp("2025-04-07").tz_localize(tz), pd.Timestamp("2025-04-09").tz_localize(tz)


class TestTripDefinitions:
    """Stage 2 from the trip table (D193), hand values."""

    def _run(self, energy=True, infra="default"):
        t = _trips()
        return fl.analyze_trips(
            t,
            tz="Europe/Berlin",
            window=_window(),
            infrastructure=_infra() if infra == "default" else infra,
            energy_kwh=t["energy_consumption_kwh_cleaned"] if energy else None,
            tolled_share={"7": 0.4},
        )

    def test_truck_order_and_ids(self):
        res = self._run()
        # numeric ids sort numerically (7 before 12), as the vehicle log of stage 3 numbers them
        assert list(res.per_truck["truck"]) == ["bev0", "bev1"]
        assert list(res.per_truck["vehicle_id"]) == ["7", "12"]
        assert list(res.per_day.columns) == list(fl.PER_DAY_COLUMNS)
        assert list(res.per_truck.columns) == list(fl.PER_TRUCK_COLUMNS)
        assert len(res.per_day) == 4

    def test_day_with_dc_stop(self):
        d = self._run().per_day.set_index(["truck", "date"]).loc[("bev0", "2025-04-07")]
        assert d["km"] == pytest.approx(140.0) and d["kwh"] == pytest.approx(170.0)
        assert d["first_departure_h"] == pytest.approx(8.0) and d["last_arrival_h"] == pytest.approx(12.0)
        assert d["depot_dwell_h"] == pytest.approx(20.0)
        assert d["stops_away"] == 1 and d["hours_at_stops_away"] == pytest.approx(0.5)
        assert bool(d["active"])

    def test_trip_across_midnight(self):
        pd_ = self._run().per_day.set_index(["truck", "date"])
        mon, tue = pd_.loc[("bev1", "2025-04-07")], pd_.loc[("bev1", "2025-04-08")]
        assert mon["km"] == pytest.approx(40.0) and tue["km"] == pytest.approx(40.0)
        assert mon["first_departure_h"] == pytest.approx(22.0) and mon["last_arrival_h"] == pytest.approx(24.0)
        assert tue["first_departure_h"] == pytest.approx(0.0) and tue["last_arrival_h"] == pytest.approx(2.0)
        assert mon["depot_dwell_h"] == pytest.approx(22.0) and tue["depot_dwell_h"] == pytest.approx(22.0)

    def test_stop_rules_follow_the_log(self):
        # stop shorter than min_stop_h, or no charging block: no DC stop (as atdc in the vehicle log)
        for infra in (_infra(min_stop_h=1.0), None):
            d = self._run(infra=infra).per_day.set_index(["truck", "date"]).loc[("bev0", "2025-04-07")]
            assert d["stops_away"] == 0 and d["hours_at_stops_away"] == 0.0
            assert d["depot_dwell_h"] == pytest.approx(20.0)

    def test_year_scaling_and_toll(self):
        res = self._run()
        row = res.per_truck.set_index("truck").loc["bev0"]
        assert row["annual_km"] == pytest.approx(140.0 * 365 / 2)
        assert row["active_days_per_year"] == pytest.approx(365 / 2)
        assert row["tolled_share"] == 0.4 and pd.isna(res.per_truck.set_index("truck").loc["bev1", "tolled_share"])
        assert res.summary["meta"]["days"] == 2 and res.summary["meta"]["step_h"] is None
        h = res.hourly_at_depot
        # active truck-days: bev0 Monday (away at 09:00), bev1 Monday and Tuesday (home at 09:00)
        assert h.loc[9, "active_days"] == pytest.approx(2 / 3)
        assert h.loc[23, "active_days"] == pytest.approx(2 / 3)  # only bev1 away, Monday 22:00 to 02:00
        assert h.loc[3, "all_days"] == pytest.approx(1.0)

    def test_without_energy(self):
        res = self._run(energy=False)
        assert res.per_day["kwh"].isna().all() and res.per_truck["kwh_per_km"].isna().all()
        f = res.summary["fleet"]
        assert f["daily_kwh_mean"] is None and f["kwh_per_km"] is None and f["daily_kwh_p90"] is None
        assert f["daily_km_mean"] is not None
        assert "need stage 3" in res.summary["meta"]["note"]


@pytest.fixture(scope="module")
def analyze_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("analyze")
    depot = resolve("example")
    res = fl.run_depot(depot, tmp_path_factory.mktemp("no_outputs"), out, repo_root=ROOT)
    return res, out


class TestExampleDepot:
    def test_files(self, analyze_run):
        res, out = analyze_run
        for name in ("per_day.csv", "per_truck.csv", "summary.json"):
            assert (out / name).is_file()
        for stem in fl.FIGURES:
            assert (out / f"{stem}.svg").is_file() and (out / f"{stem}.png").is_file()
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))  # strict JSON, no NaN
        assert summary["meta"]["trips"] == "examples/example_depot/trips.csv"
        assert summary["meta"]["energy"] == "trip table"  # the example's trips.csv carries stage 3 energy

    def test_example_numbers(self, analyze_run):
        res, _ = analyze_run
        t = res.per_truck.set_index("truck")
        # the observed window of depot.yaml, one week
        assert len(t) == 6 and len(res.per_day) == 6 * 7
        # examples/README.md: about 180, 320 and 520 km per working day, Monday to Friday
        assert t.loc[["bev0", "bev1"], "daily_km_mean"].between(160, 200).all()
        assert t.loc[["bev2", "bev3"], "daily_km_mean"].between(290, 350).all()
        assert t.loc[["bev4", "bev5"], "daily_km_mean"].between(470, 570).all()
        assert (t["active_days"] == 5).all()
        assert (t.loc[["bev4", "bev5"], "stops_away_per_active_day_mean"] == 1).all()
        assert (t.loc[["bev0", "bev1", "bev2", "bev3"], "stops_away_per_active_day_mean"] == 0).all()
        assert list(t["tolled_share"]) == [0.35, 0.35, 0.6, 0.6, 0.85, 0.85]
        assert "freight_forwarder" not in res.per_truck.columns
        assert res.summary["fleet"]["kwh_per_km"] is not None

    def test_close_to_the_log(self, analyze_run, tmp_path):
        """Same definitions as the vehicle log path: fleet values that do not depend on period or step agree
        (differences documented in tandem.analyze.trip_stats)."""
        res, _ = analyze_run
        log = fl.run_depot_from_log(
            resolve("example"), tmp_path / "none", tmp_path / "log", dist_unit="km", repo_root=ROOT, figures=False
        )
        a, b = res.summary["fleet"], log.summary["fleet"]
        assert a["daily_km_mean"] == pytest.approx(b["daily_km_mean"], rel=0.01)
        assert a["kwh_per_km"] == pytest.approx(b["kwh_per_km"], abs=0.002)
        assert a["depot_dwell_h_per_active_day_mean"] == pytest.approx(b["depot_dwell_h_per_active_day_mean"], abs=0.1)
        assert a["stops_away_15min_per_active_day_mean"] == b["stops_away_15min_per_active_day_mean"]


def _example_outputs(tmp_path: Path, energy_in_electrify: bool) -> Path:
    """An outputs root after stage 1 only (trip table without energy), optionally with a stage 3 output."""
    trips = pd.read_csv(resolve("example").trips, dtype={"vehicle_id": str})
    prep = tmp_path / "example" / "prepare"
    prep.mkdir(parents=True)
    trips.assign(energy_consumption_kwh_cleaned="").to_csv(prep / "trips.csv", index=False)
    if energy_in_electrify:
        el = tmp_path / "example" / "electrify"
        el.mkdir(parents=True)
        trips.to_csv(el / "trips_with_energy.csv", index=False)
    return tmp_path


class TestStageOrder:
    """D193: stage 2 runs right after stage 1, energy only once stage 3 has run."""

    def test_after_prepare_only(self, tmp_path):
        outputs = _example_outputs(tmp_path, energy_in_electrify=False)
        res = fl.run_depot(resolve("example"), outputs, tmp_path / "out", repo_root=ROOT, figures=False)
        assert res.summary["meta"]["energy"] is None and res.summary["fleet"]["kwh_per_km"] is None
        assert res.per_day["kwh"].isna().all() and res.per_day["km"].sum() > 0
        assert (
            res.summary["meta"]["trips"].endswith("example/prepare/trips.csv")
            or res.summary["meta"]["trips"] == "trips.csv"
        )

    def test_after_electrify(self, tmp_path):
        outputs = _example_outputs(tmp_path, energy_in_electrify=True)
        res = fl.run_depot(resolve("example"), outputs, tmp_path / "out", repo_root=ROOT, figures=False)
        assert res.summary["meta"]["energy"] == "trips_with_energy.csv"
        assert res.summary["fleet"]["kwh_per_km"] == pytest.approx(1.117, abs=0.002)

    def test_stale_electrify_output_is_not_used(self, tmp_path):
        outputs = _example_outputs(tmp_path, energy_in_electrify=True)
        stale = outputs / "example" / "electrify" / "trips_with_energy.csv"
        pd.read_csv(stale).iloc[:-1].to_csv(stale, index=False)
        warnings = []
        res = fl.run_depot(
            resolve("example"), outputs, tmp_path / "out", repo_root=ROOT, figures=False, warn=warnings.append
        )
        assert res.summary["fleet"]["kwh_per_km"] is None and any("rerun" in w for w in warnings)


def test_cli_registers_stage_commands():
    from tandem.cli import build_parser

    ap = build_parser()
    args = ap.parse_args(["analyze", "--depot", "example"])
    assert args.func.__module__ == "tandem.analyze.cli"
    args = ap.parse_args(["rank", "--depot", "example", "--year", "2030"])
    assert args.func.__module__ == "tandem.rank.cli" and args.year == 2030
