"""Stage-log wiring for D39 and the D37 sensitivity "public DC only at the motorway".

- demand.bev_log_availability 'flag' hands REVOL-E-TION stage logs without the D39 share
  columns (pre-D39 behaviour), 'share' keeps them.
- demand.bev_log_file points a run at another log of the same depot (for example the
  motorway-only log). It must reach C2 (effective_template) and the stage log alike.
  scenario_overrides cannot do this: _apply_fleet_state builds the stage log before the
  overrides are applied, and a vehicles,filename override would then point REVOL-E-TION at
  the full log with the wrong vehicles.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]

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
    # Charge point row the D44 A6 cost path scales (test value).
    ("bev", "capex_fix_charger", "20000"),
    ("bev", "capex_fix_glider", "138661"),  # D108 (2): scenario_paths writes this row, strict on a missing row
    ("bev", "opex_spec_ext_dc", "0.0005"),  # D125: scenario_paths writes this row, strict on a missing row
    ("bev", "opex_spec_dist", "0.13"),  # v3.0 writers: D74 (b) BET maintenance per km
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),  # D73 (d) feed-in price
    ("pv", "size_block_max", ""),  # D73 (d) roof limit
]


def _log(path, marker):
    """Two trucks, one day hourly, with share columns. `marker` goes into dist so the
    test can tell which log a stage log came from."""
    idx = pd.date_range("2025-01-06", periods=24, freq="1h", tz="Europe/Berlin")
    data = {("time", "time"): [t.isoformat(sep=" ") for t in idx]}
    for v in range(2):
        for attr in ("atbase", "atac", "atdc"):
            data[(f"bev{v}", attr)] = np.zeros(24, dtype=bool)
        data[(f"bev{v}", "dsoc")] = np.zeros(24)
        data[(f"bev{v}", "consumption")] = np.zeros(24)
        data[(f"bev{v}", "dist")] = np.full(24, marker + v)
        for share in ("atbase_share", "atac_share", "atdc_share"):
            data[(f"bev{v}", share)] = np.zeros(24)
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _builder(tmp_path, extra_yaml=""):
    scen = tmp_path / "depot" / "scenarios" / "base.csv"
    scen.parent.mkdir(parents=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", "synthetic"]).to_csv(scen, index=False)
    _log(tmp_path / "depot" / "timeseries" / "bev_log.csv", 10.0)
    _log(tmp_path / "depot" / "timeseries" / "bev_log_other.csv", 20.0)
    chain = [str(REPO / "configs/base.yaml")]
    if extra_yaml:
        p = tmp_path / "extra.yaml"
        p.write_text(extra_yaml, encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    # The synthetic template has no vehicle physics rows. The charging park (D71 a) rewrites the
    # stage log's shares after the step tested here, it has its own tests (test_d71_charging_points).
    cfg.charging_park = None
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True)
    return ScenarioBuilder(scen, cfg), cfg


def _stage(builder, cfg):
    out = cfg.stage_scenarios_dir / "scenario_stage_2030.csv"
    builder.create_stage_scenario(2030, out, electrified_vehicle_ids=["bev1"])
    df = pd.read_csv(out, dtype=object)
    filename = df[(df["block"] == "vehicles") & (df["key"] == "filename")]["synthetic"].iloc[0]
    log = pd.read_csv(cfg.stage_scenarios_dir.parent / f"{filename}.csv", header=[0, 1])
    return filename, log


class TestAvailabilityInStageLogs:
    def test_share_mode_keeps_the_share_columns(self, tmp_path):
        builder, cfg = _builder(tmp_path)
        assert cfg.demand_bev_log_availability == "share"
        _, log = _stage(builder, cfg)
        assert ("bev0", "atbase_share") in log.columns

    def test_flag_mode_drops_them(self, tmp_path):
        builder, cfg = _builder(tmp_path, "demand:\n  bev_log_availability: flag\n")
        _, log = _stage(builder, cfg)
        assert not any(c[1].endswith("_share") for c in log.columns)
        assert ("bev0", "atbase") in log.columns


class TestBevLogFile:
    def test_default_is_the_template_log(self, tmp_path):
        builder, cfg = _builder(tmp_path)
        assert cfg.demand_bev_log_file is None
        _, log = _stage(builder, cfg)
        assert log[("bev0", "dist")].iloc[0] == 11.0  # bev1 of the template log

    def test_bev_log_file_reaches_stage_log_and_c2(self, tmp_path):
        builder, cfg = _builder(tmp_path, "demand:\n  bev_log_file: timeseries/bev_log_other\n")
        filename, log = _stage(builder, cfg)
        assert log[("bev0", "dist")].iloc[0] == 21.0  # bev1 of the other log
        assert "bev_log_stage_2030" in filename
        eff = builder.effective_template("synthetic")
        assert (
            eff[(eff["block"] == "vehicles") & (eff["key"] == "filename")]["synthetic"].iloc[0]
            == "timeseries/bev_log_other"
        )

    def test_missing_file_fails(self, tmp_path):
        builder, cfg = _builder(tmp_path, "demand:\n  bev_log_file: timeseries/nope\n")
        with pytest.raises(FileNotFoundError):
            _stage(builder, cfg)


class TestShippedConfigs:
    def test_motorway_sensitivity_config(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [
                str(REPO / "configs/base.yaml"),
                str(REPO / "configs/depots/depot_a.yaml"),
                str(REPO / "configs/sensitivity/public_dc_motorway.yaml"),
            ]
        )
        assert cfg.demand_bev_log_file == "timeseries/bev_log_365d_dc_motorway"
        assert cfg.scenario_overrides is None  # stackable with the charging levels

    @pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
    def test_motorway_infrastructure_has_only_the_motorway_class(self, depot):
        from tandem.plan.config_loader import ChargingInfrastructure

        block = yaml.safe_load(
            (REPO / f"configs/infrastructure/public_dc_motorway_{depot}.yaml").read_text(encoding="utf-8")
        )["charging_infrastructure"]
        backup = yaml.safe_load(
            (REPO / f"configs/infrastructure/public_dc_backup_{depot}.yaml").read_text(encoding="utf-8")
        )["charging_infrastructure"]
        infra = ChargingInfrastructure.from_dict(block)
        assert {c for c, loc in infra.locations.items() if loc.is_external} == {"motorway"}
        assert block["locations"]["motorway"] == backup["locations"]["motorway"]
        assert block["min_stop_h"] == backup["min_stop_h"] and block["depot_power_kw"] == backup["depot_power_kw"]

    def test_timestep_15min_config(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [
                str(REPO / "configs/base.yaml"),
                str(REPO / "configs/depots/depot_a.yaml"),
                str(REPO / "configs/resolution/timestep_15min.yaml"),
            ]
        )
        assert cfg.scenario_overrides == [{"block": "scenario", "key": "timestep", "value": "15min"}]
