"""Charging infrastructure as an optional scenario input (decision D21).

Synthetic tracks and logs only, no real data. Four contracts:

1. The config block validates what REVOL-E-TION can represent (one power and one
   price per external channel) and never turns a TODO(param) into a number.
2. The bev_log builder implements the D20 depot definition and the D21 stop rules.
3. ScenarioBuilder writes the infrastructure into the bev rows, and leaves the
   template untouched when the block is absent.
4. C2 with every new argument at its default is bit-identical to the production
   function as of 2026-10-01 (frozen copy below), and the new options behave as
   documented on hand-checkable cases.
"""

import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import (
    TODO_PARAM,
    ChargingInfrastructure,
    FleetReplacementConfig,
    MultiStageConfig,
)
from tandem.plan.fleet_state import VehicleScore, build_fleet_state, compute_electrification_scores
from tandem.plan.scenario_builder import ScenarioBuilder
from tandem.prepare.bev_log_builder import (
    build_bev_log,
    make_index,
    stop_location_classes,
    track_energy_kwh,
    write_bev_log,
)
from tests.test_fleet_state import _make_bev_log

REPO = Path(__file__).resolve().parents[1]
INFRA_DIR = REPO / "configs" / "infrastructure"
# Placeholder variants that test the TODO(param) refusal (D117 C3, moved out of configs/ 2026-11-10)
FIXTURE_DIR = REPO / "tests" / "fixtures" / "infrastructure"
TZ = "Europe/Berlin"
DAY = "2025-01-06"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _infra(**overrides):
    cfg = {
        "name": "test",
        "depot_power_kw": 150,
        "locations": {
            "motorway": {"channel": "dc", "power_kw": 1000, "price_eur_per_kwh": 0.5},
            "site": {"channel": "ac", "power_kw": 150, "price_eur_per_kwh": 0.4},
            "other": {"channel": "none"},
        },
        "c_rate_max": 2.0,
        "min_stop_h": 0.25,
    }
    cfg.update(overrides)
    return ChargingInfrastructure.from_dict(cfg)


def _track(vehicle, start, stop, kwh=10.0, km=10.0, **flags):
    row = {
        "vehicle_id": vehicle,
        "start_time": f"{DAY} {start}" if len(start) <= 5 else start,
        "stop_time": f"{DAY} {stop}" if len(stop) <= 5 else stop,
        "distance_km": km,
        "energy_consumption_kwh_cleaned": kwh,
        "avg_energy_consumption_kwh/km_cleaned": 1.0,
        "home_base": False,
        "cid": -1,
        "rest_area": False,
        "service_area_fuel": False,
        "industrial_area": False,
    }
    row.update(flags)
    return row


def _tracks(rows):
    df = pd.DataFrame(rows)
    # Local wall-clock times, as the exports carry them with an offset.
    for col in ("start_time", "stop_time"):
        df[col] = pd.to_datetime(df[col]).dt.tz_localize(TZ).astype(str)
    return df


def _index(days=1):
    start = pd.Timestamp(DAY)
    return make_index(str(start.date()), str((start + pd.Timedelta(days=days)).date()), "15min", TZ)


def _step(hhmm):
    h, m = map(int, hhmm.split(":"))
    return (h * 60 + m) // 15


def _steps(log, vehicle, attr):
    return set(np.flatnonzero(log[(vehicle, attr)].to_numpy()))


# ---------------------------------------------------------------------------
# 1. config block
# ---------------------------------------------------------------------------


class TestConfigValidation:
    def test_valid_block_parses(self):
        infra = _infra()
        assert infra.depot_power_w == 150_000.0
        assert infra.channel_power_w("dc") == 1_000_000.0
        assert infra.channel_power_w("ac") == 150_000.0
        assert infra.external_channels == ["ac", "dc"]
        infra.check_runnable()

    def test_missing_classes_default_to_no_charging(self):
        infra = _infra(locations={})
        assert not infra.uses_external
        assert infra.channel_power_w("ac") == 0.0 and infra.channel_power_w("dc") == 0.0

    @pytest.mark.parametrize(
        "bad",
        [
            {"locations": {"motorway": {"channel": "mcs", "power_kw": 1000, "price_eur_per_kwh": 0.5}}},
            {"locations": {"motorway": {"channel": "dc", "power_kw": 0, "price_eur_per_kwh": 0.5}}},
            {"locations": {"motorway": {"channel": "dc", "power_kw": -5, "price_eur_per_kwh": 0.5}}},
            {"locations": {"harbour": {"channel": "dc", "power_kw": 50, "price_eur_per_kwh": 0.5}}},
            {"locations": {"motorway": {"channel": "none", "power_kw": 50}}},
            {"depot_power_kw": 0},
            {"depot_power_kw": -150},
            {"depot_power_kw": TODO_PARAM},
            {"name": "has space"},
            {"name": ""},
            {"c_rate_max": 0},
            {"c_rate_max": "two"},
            {"min_stop_h": -1},
            {"unexpected_key": 1},
        ],
    )
    def test_invalid_blocks_raise(self, bad):
        with pytest.raises(ValueError):
            _infra(**bad)

    def test_one_channel_carries_one_power(self):
        with pytest.raises(ValueError, match="one channel carries one power"):
            _infra(
                locations={
                    "motorway": {"channel": "dc", "power_kw": 1000, "price_eur_per_kwh": 0.5},
                    "site": {"channel": "dc", "power_kw": 150, "price_eur_per_kwh": 0.5},
                }
            )

    def test_one_channel_carries_one_price(self):
        with pytest.raises(ValueError, match="one channel carries one price"):
            _infra(
                locations={
                    "motorway": {"channel": "dc", "power_kw": 150, "price_eur_per_kwh": 0.5},
                    "site": {"channel": "dc", "power_kw": 150, "price_eur_per_kwh": TODO_PARAM},
                }
            )

    def test_same_power_and_price_on_one_channel_is_fine(self):
        infra = _infra(
            locations={
                "motorway": {"channel": "dc", "power_kw": 150, "price_eur_per_kwh": 0.5},
                "site": {"channel": "dc", "power_kw": 150, "price_eur_per_kwh": 0.5},
            }
        )
        assert infra.external_channels == ["dc"]

    def test_external_channel_without_price_key_raises(self):
        with pytest.raises(ValueError, match="no default price"):
            _infra(locations={"motorway": {"channel": "dc", "power_kw": 1000}})

    def test_todo_price_stays_todo_and_blocks_a_run(self):
        infra = _infra(locations={"motorway": {"channel": "dc", "power_kw": 1000, "price_eur_per_kwh": TODO_PARAM}})
        assert infra.channel_price("dc") == TODO_PARAM  # never a number
        with pytest.raises(ValueError, match="price_eur_per_kwh for channel 'dc'"):
            infra.check_runnable()

    @pytest.mark.parametrize("key", ["c_rate_max", "min_stop_h"])
    def test_todo_rate_or_stop_blocks_a_run_with_external_charging(self, key):
        infra = _infra(**{key: TODO_PARAM})
        with pytest.raises(ValueError, match=key):
            infra.check_runnable()

    def test_depot_only_block_runs_with_todo_parameters(self):
        infra = _infra(locations={}, c_rate_max=TODO_PARAM, min_stop_h=TODO_PARAM)
        infra.check_runnable()  # nothing external needs them

    def test_example_configs(self):
        loaded = {}
        for name in ("depot_150kw", "depot_1mw", "depot150_sites_mcs"):
            data = yaml.safe_load((FIXTURE_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
            loaded[name] = ChargingInfrastructure.from_dict(data["charging_infrastructure"])
        assert loaded["depot_150kw"].depot_power_kw == 150 and not loaded["depot_150kw"].uses_external
        assert loaded["depot_1mw"].depot_power_kw == 1000 and not loaded["depot_1mw"].uses_external
        loaded["depot_150kw"].check_runnable()
        loaded["depot_1mw"].check_runnable()
        mcs = loaded["depot150_sites_mcs"]
        assert mcs.channel_power_w("dc") == 1_000_000.0
        assert mcs.channel_power_w("ac") == 150_000.0
        # Prices are TODO(param), so a run must not be buildable yet.
        with pytest.raises(ValueError):
            mcs.check_runnable()

    def test_legacy_config_chain_has_no_infrastructure(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml")]
        )
        assert cfg.charging_infrastructure is None
        assert cfg.fleet_replacement.soc_mode == "continuous"  # D20, applied 2026-10-02

    def test_config_chain_with_infrastructure(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [
                str(REPO / "configs/base.yaml"),
                str(REPO / "configs/depots/depot_a.yaml"),
                str(FIXTURE_DIR / "depot_1mw.yaml"),
            ]
        )
        assert cfg.charging_infrastructure.name == "depot1mw"

    def test_invalid_soc_mode_rejected(self, tmp_path):
        p = tmp_path / "soc.yaml"
        p.write_text("fleet_replacement:\n  soc_mode: weekly\n", encoding="utf-8")
        with pytest.raises(ValueError, match="soc_mode"):
            MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(p)])


def test_run_md_names_the_infrastructure(tmp_path):
    spec = importlib.util.spec_from_file_location("run_variant", REPO / "scripts/run_variant.py")
    run_variant = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_variant)
    legacy = [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml")]
    assert run_variant.charging_infrastructure_name(legacy) is None
    assert (
        run_variant.charging_infrastructure_name(legacy + [str(FIXTURE_DIR / "depot150_sites_mcs.yaml")])
        == "depot150_sites_mcs"
    )


# ---------------------------------------------------------------------------
# 2. bev_log builder
# ---------------------------------------------------------------------------


class TestBevLogBuilder:
    def test_depot_dwell_is_atbase_and_driving_is_not(self):
        tracks = _tracks(
            [
                _track("A", "06:00", "08:00", home_base=False),  # ends away
                _track("A", "09:00", "10:00", home_base=True),  # ends at the depot
            ]
        )
        log = build_bev_log(tracks, _index())
        atb = _steps(log, "bev0", "atbase")
        # before the first track: assumed at the depot
        assert set(range(0, _step("06:00"))) <= atb
        # driving: never atbase
        assert not atb & set(range(_step("06:00"), _step("08:00")))
        assert not atb & set(range(_step("09:00"), _step("10:00")))
        # parked away between the two tracks: not atbase
        assert not atb & set(range(_step("08:00"), _step("09:00")))
        # after the depot arrival until the end of the log: atbase
        assert set(range(_step("10:00"), 96)) <= atb
        # no infrastructure: no external charging anywhere
        assert not _steps(log, "bev0", "atac") and not _steps(log, "bev0", "atdc")

    def test_depot_from_cid_list(self):
        tracks = _tracks([_track("A", "06:00", "08:00", cid=412)])
        assert not _steps(build_bev_log(tracks, _index()), "bev0", "atbase") & set(range(_step("08:00"), 96))
        log = build_bev_log(tracks, _index(), depot_cids=[412])
        assert set(range(_step("08:00"), 96)) <= _steps(log, "bev0", "atbase")

    def test_stop_location_classes(self):
        tracks = _tracks(
            [
                _track("A", "01:00", "02:00", home_base=True, rest_area=True),
                _track("A", "03:00", "04:00", rest_area=True),
                _track("A", "05:00", "06:00", service_area_fuel="True"),
                _track("A", "07:00", "08:00", industrial_area=1),
                _track("A", "09:00", "10:00"),
            ]
        )
        assert stop_location_classes(tracks).tolist() == ["depot", "motorway", "motorway", "site", "other"]

    def _motorway_stop(self, infra, next_start="09:00"):
        tracks = _tracks(
            [
                _track("A", "06:00", "08:00", rest_area=True),
                _track("A", next_start, "10:00", home_base=True),
            ]
        )
        return build_bev_log(tracks, _index(), infrastructure=infra)

    def test_motorway_stop_is_atdc_on_a_dc_channel(self):
        log = self._motorway_stop(_infra())
        assert _steps(log, "bev0", "atdc") == set(range(_step("08:00"), _step("09:00")))
        assert not _steps(log, "bev0", "atac")
        assert not _steps(log, "bev0", "atbase") & set(range(_step("08:00"), _step("09:00")))

    def test_motorway_stop_follows_the_configured_channel(self):
        infra = _infra(locations={"motorway": {"channel": "ac", "power_kw": 22, "price_eur_per_kwh": 0.4}})
        log = self._motorway_stop(infra)
        assert _steps(log, "bev0", "atac") == set(range(_step("08:00"), _step("09:00")))
        assert not _steps(log, "bev0", "atdc")

    def test_motorway_stop_without_channel_is_not_charging(self):
        log = self._motorway_stop(
            _infra(locations={"site": {"channel": "ac", "power_kw": 150, "price_eur_per_kwh": 0.4}})
        )
        assert not _steps(log, "bev0", "atdc") and not _steps(log, "bev0", "atac")

    def test_stop_shorter_than_min_stop_is_ignored(self):
        assert not _steps(self._motorway_stop(_infra(min_stop_h=2.0)), "bev0", "atdc")
        # 20 min stop: ignored at 0.5 h, used at 0.25 h (one full step fits)
        assert not _steps(self._motorway_stop(_infra(min_stop_h=0.5), "08:20"), "bev0", "atdc")
        assert _steps(self._motorway_stop(_infra(min_stop_h=0.25), "08:20"), "bev0", "atdc") == {_step("08:00")}

    def test_no_external_flag_on_a_step_that_overlaps_driving(self):
        # next track starts 08:40: the 08:30 step overlaps driving and must stay False
        log = self._motorway_stop(_infra(), "08:40")
        assert _steps(log, "bev0", "atdc") == {_step("08:00"), _step("08:15")}
        driving = set(range(_step("06:00"), _step("08:00"))) | set(range(_step("08:30"), _step("10:00")))
        for attr in ("atac", "atdc", "atbase"):
            assert not _steps(log, "bev0", attr) & driving

    def test_site_stop_on_its_channel(self):
        tracks = _tracks(
            [
                _track("A", "06:00", "08:00", industrial_area=True),
                _track("A", "09:30", "10:00", home_base=True),
            ]
        )
        log = build_bev_log(tracks, _index(), infrastructure=_infra())
        assert _steps(log, "bev0", "atac") == set(range(_step("08:00"), _step("09:30")))
        assert not _steps(log, "bev0", "atdc")

    def test_external_charging_needs_a_numeric_min_stop(self):
        tracks = _tracks([_track("A", "06:00", "08:00", rest_area=True)])
        with pytest.raises(ValueError, match="min_stop_h"):
            build_bev_log(tracks, _index(), infrastructure=_infra(min_stop_h=TODO_PARAM))

    def test_consumption_energy_conserved_per_track(self):
        # Unaligned start and stop times, one track per vehicle so each column is one track.
        rows = [
            _track("A", "06:07", "08:52", kwh=123.4, km=97.0),
            _track("B", "13:01", "13:02", kwh=0.7, km=1.0),
            _track("C", "22:50", "23:59", kwh=55.0, km=40.0),
            _track("D", "10:00", "10:00", kwh=3.0, km=2.0),  # zero duration
        ]
        tracks = _tracks(rows)
        log = build_bev_log(tracks, _index(), vehicle_ids=["A", "B", "C", "D"])
        for i, row in enumerate(rows):
            energy_kwh = (log[(f"bev{i}", "consumption")] * 0.25).sum() / 1000.0
            assert energy_kwh == pytest.approx(row["energy_consumption_kwh_cleaned"], rel=1e-12)
            assert log[(f"bev{i}", "dist")].sum() == pytest.approx(row["distance_km"], rel=1e-12)
        assert log.attrs["vehicle_map"] == {"bev0": "A", "bev1": "B", "bev2": "C", "bev3": "D"}

    def test_overlap_share_splits_a_track_across_steps(self):
        tracks = _tracks([_track("A", "06:10", "06:40", kwh=30.0)])
        cons = build_bev_log(tracks, _index())[("bev0", "consumption")]
        # 5 min in the 06:00 step, 15 in 06:15, 10 in 06:30 -> 5, 15, 10 kWh -> W over 0.25 h
        assert cons.iloc[_step("06:00")] == pytest.approx(20_000.0)
        assert cons.iloc[_step("06:15")] == pytest.approx(60_000.0)
        assert cons.iloc[_step("06:30")] == pytest.approx(40_000.0)

    def test_track_outside_the_window_contributes_only_its_inside_share(self):
        tracks = _tracks([_track("A", "2025-01-05 23:00", "2025-01-06 01:00", kwh=80.0)])
        cons = build_bev_log(tracks, _index())[("bev0", "consumption")]
        assert (cons * 0.25).sum() / 1000.0 == pytest.approx(40.0)

    def test_energy_fallback_uses_distance_times_mean_spec(self):
        tracks = _tracks(
            [_track("A", "06:00", "07:00", kwh=np.nan, km=50.0), _track("B", "06:00", "07:00", kwh=10.0, km=10.0)]
        )
        tracks["avg_energy_consumption_kwh/km_cleaned"] = [1.0, 2.0]
        assert track_energy_kwh(tracks).tolist() == [75.0, 10.0]
        tracks.loc[0, "distance_km"] = np.nan
        with pytest.raises(ValueError, match="no value is invented"):
            track_energy_kwh(tracks)

    def test_written_log_has_the_reference_header_and_feeds_c2(self, tmp_path):
        tracks = _tracks([_track("A", "06:00", "08:00", home_base=True), _track("B", "07:00", "09:00", home_base=True)])
        # with_shares=False: the pre-D39 reference format (D39 shares: tests/test_availability_shares.py)
        path = write_bev_log(build_bev_log(tracks, _index(2), with_shares=False), tmp_path / "bev_log.csv")
        first, second = path.read_text(encoding="utf-8").splitlines()[:2]
        attrs = ["atbase", "dsoc", "consumption", "atac", "atdc", "dist"]
        assert first == ",".join(["time"] + ["bev0"] * 6 + ["bev1"] * 6)
        assert second == ",".join(["time"] + attrs * 2)
        scores = compute_electrification_scores(path, 2, 500_000.0, 150_000.0, 0.05)
        assert [s.excluded for s in scores] == [False, False]

    def test_cli_refuses_to_write_into_data_processed(self, tmp_path):
        from tandem.prepare.bev_log_builder import main

        target = tmp_path / "data" / "processed" / "x.csv"
        with pytest.raises(SystemExit, match="D20"):
            main(["--tracks", str(tmp_path / "none.csv"), "--out", str(target), "--start", DAY, "--end", "2025-01-07"])


# ---------------------------------------------------------------------------
# 3. scenario wiring
# ---------------------------------------------------------------------------

TEMPLATE_ROWS = [
    ("scenario", "prj_duration", "25"),
    ("scenario", "wacc", "0.05"),
    ("scenario", "invest_max", "1000000"),
    ("scenario", "co2_max", "None"),
    ("pv", "capex_spec", "1.0"),
    ("pv", "size_block_preexisting", "0"),
    ("ess", "capex_spec", "0.5"),
    ("ess", "size_storage_preexisting", "0"),
    ("ess", "crate_chg", "0.5"),
    ("ess", "crate_dis", "0.5"),  # D108 (5) scenario_paths
    ("grid", "capex_spec", "0"),
    ("grid", "co2_spec_g2s", "0.35"),
    # Tariff rows the D44 A3 (b) price path writes, as in both real templates (test values).
    ("grid", "opex_spec_peak", "0.18"),
    ("grid", "peak_period", "year"),
    ("public", "opex_spec_g2s", "0.0001"),
    ("dem", "consumption_yrl", "1000000"),
    ("vehicles", "filename", "timeseries/bev_log"),
    ("bev", "num", "2"),
    ("bev", "size_storage_preexisting", "500000"),
    ("bev", "ls", "10"),
    ("bev", "capex_spec", "0.15"),
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "pwr_ext_ac_max", "43000"),
    ("bev", "pwr_ext_dc_max", "150000"),
    ("bev", "opex_spec_ext_ac", "0.00049"),
    ("bev", "opex_spec_ext_dc", "0.00069"),
    # Charge point row the D44 A6 cost path scales (test value).
    ("bev", "capex_fix_charger", "20000"),
    ("bev", "capex_fix_glider", "138661"),  # D108 (2): scenario_paths writes this row, strict on a missing row
    ("bev", "opex_spec_dist", "0.13"),  # v3.0 writers: D74 (b) BET maintenance per km
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),  # D73 (d) feed-in price
    ("pv", "size_block_max", ""),  # D73 (d) roof limit
]


def _template(tmp_path):
    scen = tmp_path / "depot" / "scenarios" / "base.csv"
    scen.parent.mkdir(parents=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", "synthetic"]).to_csv(scen, index=False)
    _make_bev_log(tmp_path / "depot" / "timeseries" / "bev_log.csv", num_vehicles=2, num_days=3)
    return scen


def _builder(tmp_path, infra_yaml=None):
    # D125: configs/base.yaml carries a stage path for bev,opex_spec_ext_dc (scenario_paths, written after this
    # block in ScenarioBuilder). These tests check the infrastructure wiring alone, so the path row is switched off.
    off = tmp_path / "no_ext_dc_path.yaml"
    off.write_text(yaml.safe_dump({"scenario_paths": {"bev,opex_spec_ext_dc": None}}), encoding="utf-8")
    chain = [str(REPO / "configs/base.yaml"), str(off)]
    if infra_yaml is not None:
        p = tmp_path / "infra.yaml"
        p.write_text(yaml.safe_dump({"charging_infrastructure": infra_yaml}), encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True)
    return ScenarioBuilder(_template(tmp_path), cfg), cfg


def _bev_rows(path):
    df = pd.read_csv(path, dtype=object)
    rows = df[df["block"] == "bev"].set_index("key")["synthetic"]
    return {
        k: rows[k] for k in ("pwr_chg_max", "pwr_ext_ac_max", "pwr_ext_dc_max", "opex_spec_ext_ac", "opex_spec_ext_dc")
    }


MCS_BLOCK = {
    "name": "mcs",
    "depot_power_kw": 150,
    "c_rate_max": 2.0,
    "min_stop_h": 0.25,
    "locations": {"motorway": {"channel": "dc", "power_kw": 1000, "price_eur_per_kwh": 0.6}},
}


class TestScenarioWiring:
    def test_legacy_leaves_the_bev_rows_untouched(self, tmp_path):
        builder, _ = _builder(tmp_path)
        df = builder.template.copy()
        assert builder._apply_charging_infrastructure(df, "synthetic") is df
        pd.testing.assert_frame_equal(df, builder.template)
        out = builder.create_stage_scenario(2025, tmp_path / "s.csv", scenario_column="synthetic")
        assert _bev_rows(out) == {
            "pwr_chg_max": "50000",
            "pwr_ext_ac_max": "43000",
            "pwr_ext_dc_max": "150000",
            "opex_spec_ext_ac": "0.00049",
            "opex_spec_ext_dc": "0.00069",
        }

    def test_infrastructure_writes_powers_and_used_channel_price(self, tmp_path):
        builder, _ = _builder(tmp_path, MCS_BLOCK)
        out = builder.create_stage_scenario(2025, tmp_path / "s.csv", scenario_column="synthetic")
        rows = _bev_rows(out)
        assert float(rows["pwr_chg_max"]) == 150_000.0
        assert float(rows["pwr_ext_dc_max"]) == 1_000_000.0
        assert float(rows["pwr_ext_ac_max"]) == 0.0
        assert float(rows["opex_spec_ext_dc"]) == pytest.approx(0.0006)  # EUR/kWh -> EUR/Wh
        assert rows["opex_spec_ext_ac"] == "0.00049"  # unused channel keeps the template value

    def test_effective_template_carries_the_depot_power_to_c2(self, tmp_path):
        builder, _ = _builder(tmp_path, {"name": "d1mw", "depot_power_kw": 1000})
        eff = builder.effective_template("synthetic")
        mask = (eff["block"] == "bev") & (eff["key"] == "pwr_chg_max")
        assert float(eff.loc[mask, "synthetic"].values[0]) == 1_000_000.0

    def test_todo_price_fails_when_the_run_is_built(self, tmp_path):
        block = dict(
            MCS_BLOCK, locations={"motorway": {"channel": "dc", "power_kw": 1000, "price_eur_per_kwh": TODO_PARAM}}
        )
        with pytest.raises(ValueError, match="TODO"):
            _builder(tmp_path, block)

    def test_build_fleet_state_uses_the_infrastructure(self, tmp_path):
        # The D21 wiring of the legacy C2 path. Since D35 configs/base.yaml selects the
        # optimizer view, so the legacy path is pinned here explicitly. The optimizer view
        # with an infrastructure block is covered in tests/test_c2_optimizer_view.py.
        builder, cfg = _builder(tmp_path, {"name": "d1mw", "depot_power_kw": 1000})
        legacy = dataclasses.replace(
            cfg.fleet_replacement, c2_view="legacy", c2_backup="none", electrification_scope="depot"
        )
        state = build_fleet_state(
            builder.template,
            builder.template_path,
            "synthetic",
            legacy,
            cfg.stage_duration_years,
            charging_infrastructure=cfg.charging_infrastructure,
            vehicle_start_age=cfg.vehicle_start_age,
        )  # D25, base.yaml: distribution
        assert state.fleet_size == 2


# ---------------------------------------------------------------------------
# 4. C2
# ---------------------------------------------------------------------------


def _legacy_compute_electrification_scores(
    bev_log_path, num_vehicles, usable_battery_capacity_wh, depot_charge_power_w, max_infeasible_day_frac
):
    """Frozen copy of fleet_state.compute_electrification_scores as of commit d9a262a."""
    from tandem.plan.fleet_state import _infer_timestep_hours

    df = pd.read_csv(bev_log_path, header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    dt_hours = _infer_timestep_hours(df.index)
    scores = []
    for i in range(num_vehicles):
        vehicle_id = f"bev{i}"
        consumption_w = df[(vehicle_id, "consumption")].astype(float)
        daily_energy_wh = (consumption_w * dt_hours).resample("1D").sum()
        atbase = df[(vehicle_id, "atbase")].astype(bool)
        chargeable_wh_per_step = atbase.astype(float) * depot_charge_power_w * dt_hours
        daily_chargeable_wh = chargeable_wh_per_step.resample("1D").sum()
        range_feasible = daily_energy_wh <= usable_battery_capacity_wh
        charge_feasible = daily_chargeable_wh >= daily_energy_wh
        feasible = range_feasible & charge_feasible
        infeasible_day_frac = float(1.0 - feasible.mean())
        excluded = infeasible_day_frac > max_infeasible_day_frac
        if feasible.any():
            range_margin = float(
                ((usable_battery_capacity_wh - daily_energy_wh[feasible]) / usable_battery_capacity_wh).mean()
            )
            charge_margin = float(
                ((daily_chargeable_wh[feasible] - daily_energy_wh[feasible]) / daily_chargeable_wh[feasible]).mean()
            )
        else:
            range_margin = float("-inf")
            charge_margin = float("-inf")
        scores.append(
            VehicleScore(
                vehicle_id,
                float(range_feasible.mean()),
                float(charge_feasible.mean()),
                infeasible_day_frac,
                excluded,
                range_margin,
                charge_margin,
            )
        )
    return scores


def _bits(scores):
    """Exact representation, NaN- and inf-safe: repr of a float round-trips its bits."""
    return [tuple(repr(v) for v in vars(s).values()) for s in scores]


def _random_log(path, seed):
    """Messy synthetic log: random atbase, atac, atdc and consumption, 15-min steps."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=96 * 9, freq="15min", tz="Europe/Berlin")
    data = {("time", "time"): [t.isoformat(sep=" ") for t in index]}
    for v in range(4):
        atbase = rng.random(len(index)) < 0.4
        data[(f"bev{v}", "atbase")] = atbase
        data[(f"bev{v}", "dsoc")] = np.zeros(len(index))
        data[(f"bev{v}", "consumption")] = np.where(atbase, 0.0, rng.random(len(index)) * 80_000 * (v + 1))
        data[(f"bev{v}", "atac")] = ~atbase & (rng.random(len(index)) < 0.5)
        data[(f"bev{v}", "atdc")] = ~atbase
        data[(f"bev{v}", "dist")] = np.zeros(len(index))
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.to_csv(path, index=False)
    return path


class TestC2DefaultIsBitIdentical:
    @pytest.mark.parametrize("infeasible", [(), ("bev1",), ("bev0", "bev2")])
    def test_fleet_state_fixture(self, tmp_path, infeasible):
        path = tmp_path / "log.csv"
        _make_bev_log(path, num_vehicles=3, num_days=10, infeasible_ids=infeasible)
        for battery, power in [(400_000.0, 50_000.0), (300_000.0, 11_000.0), (500_000.0, 1_000.0)]:
            new = compute_electrification_scores(path, 3, battery, power, 0.05)
            old = _legacy_compute_electrification_scores(path, 3, battery, power, 0.05)
            assert _bits(new) == _bits(old)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_messy_log_with_legacy_atdc_flags(self, tmp_path, seed):
        # atdc = not atbase everywhere, as in the legacy logs: the default must ignore it.
        path = _random_log(tmp_path / "log.csv", seed)
        for battery, power in [(500_000.0, 150_000.0), (200_000.0, 22_000.0)]:
            new = compute_electrification_scores(path, 4, battery, power, 0.1)
            old = _legacy_compute_electrification_scores(path, 4, battery, power, 0.1)
            assert _bits(new) == _bits(old)

    def test_explicit_calendar_mode_with_nominal_battery_is_still_identical(self, tmp_path):
        path = _random_log(tmp_path / "log.csv", 7)
        new = compute_electrification_scores(
            path, 4, 475_000.0, 150_000.0, 0.05, soc_mode="calendar", battery_capacity_wh=500_000.0
        )
        old = _legacy_compute_electrification_scores(path, 4, 475_000.0, 150_000.0, 0.05)
        assert _bits(new) == _bits(old)


def _hourly_log(path, vehicles):
    """vehicles: list of dicts attr -> array of hourly values."""
    n = len(next(iter(vehicles[0].values())))
    index = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    data = {("time", "time"): index.tz_localize(None).astype(str)}
    for v, attrs in enumerate(vehicles):
        for attr in ("atbase", "dsoc", "consumption", "atac", "atdc", "dist"):
            data[(f"bev{v}", attr)] = attrs.get(attr, np.zeros(n))
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.to_csv(path, index=False)
    return path


class TestC2ExternalCharging:
    def _log(self, tmp_path):
        # One day. Drive hours 0-5 at 50 kW (300 kWh), depot hours 6-7 (2 h), a DC stop at
        # hour 8 (1 h), rest of the day away without charging.
        cons, atb, atdc = np.zeros(24), np.zeros(24, bool), np.zeros(24, bool)
        cons[0:6] = 50_000.0
        atb[6:8] = True
        atdc[8] = True
        return _hourly_log(tmp_path / "log.csv", [{"consumption": cons, "atbase": atb, "atdc": atdc}])

    def test_depot_only_fails(self, tmp_path):
        # 2 h x 50 kW = 100 kWh < 300 kWh
        (s,) = compute_electrification_scores(self._log(tmp_path), 1, 500_000.0, 50_000.0, 0.05)
        assert s.excluded and s.charge_feasible_day_frac == 0.0

    def test_dc_stop_adds_its_channel_power(self, tmp_path):
        # 100 kWh depot + 1 h x min(1000 kW, 2C x 500 kWh) = 1100 kWh >= 300 kWh
        (s,) = compute_electrification_scores(
            self._log(tmp_path), 1, 500_000.0, 50_000.0, 0.05, ext_dc_power_w=1_000_000.0, c_rate_max=2.0
        )
        assert not s.excluded
        assert s.charge_margin == pytest.approx((1_100_000.0 - 300_000.0) / 1_100_000.0)

    def test_c_rate_caps_the_external_power(self, tmp_path):
        # cap 0.2C x 500 kWh = 100 kW: 100 + 100 = 200 kWh < 300 kWh
        (s,) = compute_electrification_scores(
            self._log(tmp_path), 1, 500_000.0, 50_000.0, 0.05, ext_dc_power_w=1_000_000.0, c_rate_max=0.2
        )
        assert s.excluded

    def test_ac_power_does_not_count_on_dc_steps(self, tmp_path):
        (s,) = compute_electrification_scores(
            self._log(tmp_path), 1, 500_000.0, 50_000.0, 0.05, ext_ac_power_w=1_000_000.0, c_rate_max=2.0
        )
        assert s.excluded

    def test_legacy_log_with_atdc_while_driving_is_rejected(self, tmp_path):
        path = _random_log(tmp_path / "log.csv", 3)  # atdc = not atbase, driving included
        with pytest.raises(ValueError, match="legacy log"):
            compute_electrification_scores(
                path, 4, 500_000.0, 150_000.0, 0.05, ext_dc_power_w=1_000_000.0, c_rate_max=2.0
            )

    def test_external_power_requires_a_c_rate(self, tmp_path):
        with pytest.raises(ValueError, match="c_rate_max"):
            compute_electrification_scores(
                self._log(tmp_path), 1, 500_000.0, 50_000.0, 0.05, ext_dc_power_w=1_000_000.0
            )


class TestC2ContinuousSoc:
    """Battery 100 kWh nominal, 90 kWh usable, so the reserve is 10 kWh. Hourly, 3 days."""

    def _log(self, tmp_path):
        n = 72
        # bev0: drives 20-23 h on days 0 and 1 at 20 kW (80 kWh each), charges 0-3 h on
        # days 1 and 2 at the depot (20 kW x 4 h = 80 kWh). The SOC goes 100 -> 20 -> 100
        # -> 20 -> 100, never below the reserve. Calendar fails day 0 (nothing to charge
        # that day), continuous does not.
        c0, a0 = np.zeros(n), np.zeros(n, bool)
        c0[20:24] = 20_000.0
        c0[44:48] = 20_000.0
        a0[24:28] = True
        a0[48:52] = True
        # bev1: day 0 drives 20-23 h at 25 kW (100 kWh): SOC 75, 50, 25, 0 < 10 at hour 23
        # -> day 0 fails, reset to 100. Day 1 as bev0: charges, drives, ends at 20. Day 2
        # charges only. Driving days 0 and 1, one failed -> 0.5.
        c1, a1 = c0.copy(), a0.copy()
        c1[20:24] = 25_000.0
        return _hourly_log(tmp_path / "log.csv", [{"consumption": c0, "atbase": a0}, {"consumption": c1, "atbase": a1}])

    def test_hand_checked_case(self, tmp_path):
        path = self._log(tmp_path)
        cal = compute_electrification_scores(path, 2, 90_000.0, 20_000.0, 0.05)
        assert cal[0].infeasible_day_frac == pytest.approx(1 / 3)  # day 0, calendar view

        s0, s1 = compute_electrification_scores(
            path, 2, 90_000.0, 20_000.0, 0.05, soc_mode="continuous", battery_capacity_wh=100_000.0
        )
        assert s0.infeasible_day_frac == 0.0 and not s0.excluded
        assert s0.range_margin == s0.charge_margin == pytest.approx((20_000.0 - 10_000.0) / 90_000.0)
        assert s1.infeasible_day_frac == 0.5 and s1.excluded
        assert s1.priority_margin == pytest.approx((20_000.0 - 10_000.0) / 90_000.0)

    def test_without_a_reserve_the_full_battery_is_usable(self, tmp_path):
        # usable = nominal = 90 kWh: bev1 drains 100 kWh on day 0 from 90 -> -10 < 0, fails.
        _, s1 = compute_electrification_scores(self._log(tmp_path), 2, 90_000.0, 20_000.0, 0.05, soc_mode="continuous")
        assert s1.infeasible_day_frac == 0.5

    def test_unknown_mode_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="soc_mode"):
            compute_electrification_scores(self._log(tmp_path), 2, 90_000.0, 20_000.0, 0.05, soc_mode="x")

    def test_vehicle_that_never_drives(self, tmp_path):
        path = _hourly_log(tmp_path / "log.csv", [{"atbase": np.ones(48, bool)}])
        (s,) = compute_electrification_scores(path, 1, 90_000.0, 20_000.0, 0.05, soc_mode="continuous")
        assert s.infeasible_day_frac == 0.0 and s.priority_margin == 1.0 and not math.isnan(s.range_margin)

    def test_fleet_replacement_carries_soc_mode(self):
        assert FleetReplacementConfig().soc_mode == "calendar"
