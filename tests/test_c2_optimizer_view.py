"""C2 in the optimizer's view (decision D35, decided 2026-10-05).

Part 1 (bug fix): C2 judges a truck with the physics REVOL-E-TION's oemof model enforces,
on the log exactly as REVOL-E-TION resamples it to the scenario timestep, with the
charging efficiencies, battery roundtrip efficiency, self-discharge and SOC window of the
scenario template. Before D35, C2 judged on the 15-minute log without losses, so a truck
could pass C2 and then make the stage infeasible.

Part 2, option (a): a truck is depot-chargeable only if (i) its depot-only failed driving
days stay within max_infeasible_day_frac and (ii) it has no failed day at all once the
external charging the log flags (public DC on atdc steps, D34) is added at the template's
powers. Option (b), priced unmet energy, is reserved and must raise until it is built.

The solver-backed tests at the end run REVOL-E-TION itself on a one-truck scenario and
check that C2's verdict and the optimizer's feasibility agree on both sides of the
boundary, which is the claim D35 rests on.
"""

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from tandem.plan.config_loader import FleetReplacementConfig, MultiStageConfig
from tandem.plan.fleet_state import (
    OptimizerVehiclePhysics,
    build_fleet_state,
    compute_electrification_scores,
    compute_electrification_scores_optimizer_view,
    load_log_in_optimizer_view,
)

REPO = Path(__file__).resolve().parents[1]
TZ = "Europe/Berlin"


# ---------------------------------------------------------------------------
# Synthetic inputs. All numbers below are test inputs chosen for hand-checkable
# arithmetic, not model parameters.
# ---------------------------------------------------------------------------


def _template(column="synthetic", **bev_overrides):
    """A scenario template with exactly the rows the optimizer view reads."""
    scenario = {
        "starttime": "06.01.2025",
        "timestep": "1h",
        "sim_duration": 3,
        "strategy": "go",
        "latitude": 48.2652,
        "longitude": 11.6686,
    }
    vehicles = {
        "system": "ac",
        "data_source": "log",
        "filename": "timeseries/bev_log",
        "pwr_lim_s2f": "None",
    }
    bev = {
        "num": 1,
        "size_storage_preexisting": 100_000,
        "soc_min": 0.15,
        "soc_max": 0.9,
        "soc_init": 1,
        "q_loss_cal_init": 0,
        "q_loss_cyc_init": 0,
        "mode_scheduling": "oc",
        "pwr_chg_max": 10_000,
        "pwr_ext_ac_max": 0,
        "pwr_ext_dc_max": 50_000,
        "eff_storage_roundtrip": 0.81,
        "eff_chg_ac": 0.9,
        "eff_chg_dc": 0.8,
        "eff_dis_ac": 0.5,
        "eff_dis_dc": 0.5,
        "sdr": 0.0,
        "ls": 8,
    }
    bev.update(bev_overrides)
    rows = [("scenario", k, v) for k, v in scenario.items()]
    rows += [("vehicles", k, v) for k, v in vehicles.items()]
    rows += [("bev", k, v) for k, v in bev.items()]
    return pd.DataFrame(rows, columns=["block", "key", column]).astype({column: object})


def _set(template, block, key, value, column="synthetic"):
    t = template.copy()
    t.loc[(t["block"] == block) & (t["key"] == key), column] = value
    return t


def _write_log(path, vehicles, start="2025-01-06", days=3, freq="1h"):
    """vehicles: list of dicts with per-step arrays 'consumption' (W), 'atbase', 'atdc'
    (and optionally 'atac'); missing arrays default to idle at base."""
    index = pd.date_range(start, periods=int(days * pd.Timedelta("1D") / pd.Timedelta(freq)), freq=freq, tz=TZ)
    n = len(index)
    data = {("time", "time"): [t.isoformat(sep=" ") for t in index]}
    for v, spec in enumerate(vehicles):
        cons = np.asarray(spec.get("consumption", np.zeros(n)), dtype=float)
        atbase = np.asarray(spec.get("atbase", cons == 0), dtype=bool)
        data[(f"bev{v}", "atbase")] = atbase
        data[(f"bev{v}", "dsoc")] = np.zeros(n)
        data[(f"bev{v}", "consumption")] = cons
        data[(f"bev{v}", "atac")] = np.asarray(spec.get("atac", np.zeros(n)), dtype=bool)
        data[(f"bev{v}", "atdc")] = np.asarray(spec.get("atdc", np.zeros(n)), dtype=bool)
        data[(f"bev{v}", "dist")] = cons / 1000.0
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _trip(n_steps, start_step, n_drive, power_w):
    cons = np.zeros(n_steps)
    cons[start_step : start_step + n_drive] = power_w
    return cons


# ---------------------------------------------------------------------------
# Part 1a: the log is read and resampled exactly as REVOL-E-TION does
# ---------------------------------------------------------------------------


class TestResamplingMirrorsRevoletion:
    """Compared against REVOL-E-TION's own Fleet.read_logfile, not a restatement of it."""

    @pytest.mark.parametrize("start,days", [("2025-01-06", 3), ("2025-03-29", 3), ("2025-10-25", 3)])
    def test_identical_to_fleet_read_logfile(self, tmp_path, start, days):
        from revoletion import blocks

        rng = np.random.default_rng(0)
        n = days * 96
        vehicles = []
        for _ in range(3):
            atbase = rng.random(n) < 0.5
            vehicles.append(
                {
                    "consumption": np.where(atbase, 0.0, rng.random(n) * 90_000),
                    "atbase": atbase,
                    "atdc": ~atbase & (rng.random(n) < 0.3),
                    "atac": ~atbase & (rng.random(n) < 0.1),
                }
            )
        log = _write_log(tmp_path / "timeseries" / "bev_log.csv", vehicles, start=start, days=days, freq="15min")

        template = _set(_template(), "scenario", "starttime", pd.Timestamp(start).strftime("%d.%m.%Y"))
        template = _set(template, "scenario", "sim_duration", days)
        physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
        mine = load_log_in_optimizer_view(log, physics)

        fake_fleet = SimpleNamespace(
            name="vehicles",
            filename="timeseries/bev_log",
            scenario=SimpleNamespace(
                paths=SimpleNamespace(input=tmp_path),
                location=SimpleNamespace(timezone=ZoneInfo(TZ)),
                timestep=SimpleNamespace(td=pd.Timedelta("1h")),
                logger=logging.getLogger("test_c2_optimizer_view"),
                times=SimpleNamespace(sim=SimpleNamespace(dti=physics.sim_dti)),
            ),
        )
        theirs = blocks.Fleet.read_logfile(fake_fleet)
        pd.testing.assert_frame_equal(mine[theirs.columns], theirs)

    def test_flags_are_point_sampled_at_the_full_hour(self, tmp_path):
        # A depot stop from :15 to :59 is invisible to the hourly optimizer.
        n = 3 * 96
        atbase = np.zeros(n, dtype=bool)
        atbase[1:4] = True
        log = _write_log(
            tmp_path / "log.csv", [{"consumption": np.where(atbase, 0, 1.0), "atbase": atbase}], freq="15min"
        )
        physics = OptimizerVehiclePhysics.from_template(_template(), "synthetic")
        hourly = load_log_in_optimizer_view(log, physics)
        assert not bool(hourly[("bev0", "atbase")].iloc[0])
        assert hourly[("bev0", "consumption")].iloc[0] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Part 1b: the physics come from the template, as REVOL-E-TION applies them
# ---------------------------------------------------------------------------


class TestPhysicsFromTemplate:
    def test_efficiencies_follow_the_oemof_model(self):
        p = OptimizerVehiclePhysics.from_template(_template(), "synthetic")
        eta = math.sqrt(0.81)
        # depot: eff_chg_<fleet system> then sqrt(roundtrip) into the cell
        assert p.depot_to_cell == pytest.approx(0.9 * eta)
        # external AC: eff_chg_ac then sqrt(roundtrip)
        assert p.ext_ac_to_cell == pytest.approx(0.9 * eta)
        # external DC: conversion factor 1 (energy billed as DC), then sqrt(roundtrip)
        assert p.ext_dc_to_cell == pytest.approx(eta)
        # driving draws through the cell's outflow factor only, eff_dis_* is V2G only
        assert p.cell_per_consumption == pytest.approx(1 / eta)
        assert p.capacity_wh == 100_000
        assert (p.soc_lo, p.soc_hi) == (0.15, 0.9)
        assert p.soc_start == pytest.approx(0.9)  # median(soc_init 1, 0.15, 0.9)
        assert p.timestep == pd.Timedelta("1h")
        assert str(p.timezone) == TZ
        assert len(p.sim_dti) == 72

    def test_dc_fleet_uses_eff_chg_dc_at_the_depot(self):
        p = OptimizerVehiclePhysics.from_template(_set(_template(), "vehicles", "system", "dc"), "synthetic")
        assert p.depot_to_cell == pytest.approx(0.8 * math.sqrt(0.81))

    def test_self_discharge_as_revoletion_converts_it(self):
        p = OptimizerVehiclePhysics.from_template(_template(sdr=0.02), "synthetic")
        assert p.loss_rate_per_hour == pytest.approx(1 - 0.98 ** (1 / 720))

    def test_capacity_fade_narrows_the_window_like_update_soc_limits(self):
        p = OptimizerVehiclePhysics.from_template(_template(q_loss_cal_init=0.4, q_loss_cyc_init=0.0), "synthetic")
        assert (p.soc_lo, p.soc_hi) == pytest.approx((0.2, 0.8))

    @pytest.mark.parametrize(
        "block,key,value",
        [
            ("scenario", "strategy", "rh"),
            ("bev", "mode_scheduling", "uc"),
            ("vehicles", "pwr_lim_s2f", 100_000),
            ("vehicles", "data_source", "usecases"),
        ],
    )
    def test_configurations_it_cannot_mirror_are_refused(self, block, key, value):
        with pytest.raises(ValueError):
            OptimizerVehiclePhysics.from_template(_set(_template(), block, key, value), "synthetic")


# ---------------------------------------------------------------------------
# Part 1c: the SOC check in the optimizer's view
# ---------------------------------------------------------------------------


def _scores(tmp_path, vehicles, template=None, tol=0.05, backup="none", days=3):
    template = _template() if template is None else template
    template = _set(template, "bev", "num", len(vehicles))
    template = _set(template, "scenario", "sim_duration", days)
    log = _write_log(tmp_path / "log.csv", vehicles, days=days)
    physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
    return compute_electrification_scores_optimizer_view(log, len(vehicles), physics, tol, backup=backup)


class TestOptimizerViewSocCheck:
    def test_discharge_losses_fail_a_trip_the_lossless_view_passes(self, tmp_path):
        # 70 kWh in one trip, window 75 kWh. In the cell: 70 / 0.9 = 77.8 kWh > 75.
        n = 72
        cons = _trip(n, 8, 7, 10_000)
        (s,) = _scores(tmp_path, [{"consumption": cons}], days=3)
        assert s.depot_failed_days == 1
        assert s.excluded  # 1 of 1 driving day
        (legacy,) = compute_electrification_scores(
            tmp_path / "log.csv", 1, 75_000, 10_000, 0.05, soc_mode="continuous", battery_capacity_wh=100_000
        )
        assert not legacy.excluded

    def test_trip_within_the_cell_window_passes(self, tmp_path):
        # 67 kWh -> 74.4 kWh in the cell, inside the 75 kWh window.
        cons = _trip(72, 8, 1, 67_000)
        (s,) = _scores(tmp_path, [{"consumption": cons}])
        assert s.depot_failed_days == 0 and not s.excluded

    def test_charging_losses_drain_a_truck_over_days(self, tmp_path):
        # 30 kWh a day (33.3 kWh in the cell), 4 h at 10 kW at the depot = 40 kWh from the
        # grid but only 40 x 0.9 x 0.9 = 32.4 kWh in the cell: SOC falls ~0.93 kWh a day.
        days = 90
        n = days * 24
        cons = np.zeros(n)
        atbase = np.zeros(n, dtype=bool)
        for d in range(days):
            cons[d * 24 + 8 : d * 24 + 11] = 10_000
            atbase[d * 24 + 18 : d * 24 + 22] = True
        (s,) = _scores(tmp_path, [{"consumption": cons, "atbase": atbase}], days=days)
        assert s.depot_failed_days >= 1
        (legacy,) = compute_electrification_scores(
            tmp_path / "log.csv", 1, 75_000, 10_000, 0.05, soc_mode="continuous", battery_capacity_wh=100_000
        )
        assert legacy.infeasible_day_frac == 0.0

    def test_charging_and_driving_in_one_step_net_out(self, tmp_path):
        # oemof bounds the content only at step boundaries: a step that charges and
        # drives may charge above the headroom left at its start.
        n = 72
        cons = _trip(n, 8, 1, 9_000) + _trip(n, 9, 1, 62_000)
        atbase = cons == 0
        atbase[8] = True  # depot flag and consumption in the same hour, battery full
        (s,) = _scores(tmp_path, [{"consumption": cons, "atbase": atbase}])
        # Net per step (oemof): 90 + 8.1 - 10 = 88.1, then - 68.9 = 19.2 >= 15, passes.
        # Charge first and cap at full (the pre-D35 order): 90 - 10 = 80, then 11.1, fails.
        assert s.depot_failed_days == 0

    def test_failure_share_is_over_driving_days(self, tmp_path):
        days = 20
        n = days * 24
        cons = np.zeros(n)
        cons[8:15] = 10_000  # day 0: 70 kWh, fails
        for d in range(1, days):
            cons[d * 24 + 8] = 20_000
        atbase = cons == 0
        (s,) = _scores(tmp_path, [{"consumption": cons, "atbase": atbase}], days=days)
        assert s.depot_failed_days == 1
        assert s.infeasible_day_frac == pytest.approx(1 / 20)
        assert not s.excluded  # 5 % is within the 5 % tolerance


# ---------------------------------------------------------------------------
# Part 2 (a): depot-only within tolerance AND no failed day with public DC
# ---------------------------------------------------------------------------


class TestStrictBackup:
    def _two_trucks(self):
        days = 20
        n = days * 24
        base = np.zeros(n)
        for d in range(1, days):
            base[d * 24 + 8] = 20_000
        # day 0: 2 x 40 kWh with a one-hour stop in between = 88.9 kWh in the cell
        long_day = base.copy()
        long_day[8:12] = 10_000
        long_day[13:17] = 10_000
        atbase = long_day == 0
        atbase[12] = False  # the stop is away from the depot
        with_dc = np.zeros(n, dtype=bool)
        with_dc[12] = True  # public DC at the stop, 50 kW -> 45 kWh in the cell
        return days, [
            {"consumption": long_day, "atbase": atbase, "atdc": with_dc},
            {"consumption": long_day, "atbase": atbase},
        ]

    def test_none_keeps_both_within_tolerance(self, tmp_path):
        days, trucks = self._two_trucks()
        s0, s1 = _scores(tmp_path, trucks, backup="none", days=days)
        assert s0.depot_failed_days == s1.depot_failed_days == 1
        assert not s0.excluded and not s1.excluded
        assert s0.backup_failed_days is None and s1.backup_failed_days is None

    def test_strict_keeps_only_the_truck_public_dc_rescues(self, tmp_path):
        days, trucks = self._two_trucks()
        s0, s1 = _scores(tmp_path, trucks, backup="strict", days=days)
        assert s0.backup_failed_days == 0 and not s0.excluded
        assert s1.backup_failed_days == 1 and s1.excluded

    def test_strict_still_applies_the_depot_tolerance(self, tmp_path):
        # Public DC everywhere off-depot does not lift (i): 2 failed depot days of 20.
        days = 20
        n = days * 24
        cons = np.zeros(n)
        for d in range(days):
            cons[d * 24 + 8] = 20_000
        cons[8:15] = 10_000
        cons[24 + 8 : 24 + 15] = 10_000
        atbase = cons == 0
        (s,) = _scores(tmp_path, [{"consumption": cons, "atbase": atbase, "atdc": ~atbase}], backup="strict", days=days)
        assert s.depot_failed_days == 2 and s.excluded

    def test_priced_is_reserved_for_d35_b(self, tmp_path):
        with pytest.raises(NotImplementedError, match="D35"):
            _scores(tmp_path, [{"consumption": _trip(72, 8, 1, 1_000)}], backup="priced")

    def test_unknown_backup_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            _scores(tmp_path, [{"consumption": _trip(72, 8, 1, 1_000)}], backup="loose")


# ---------------------------------------------------------------------------
# Config switch: new behaviour is the base.yaml default, legacy stays available
# ---------------------------------------------------------------------------


class TestConfigSwitch:
    def test_dataclass_default_is_the_legacy_path(self):
        cfg = FleetReplacementConfig()
        assert cfg.c2_view == "legacy" and cfg.c2_backup == "none"

    def test_base_yaml_selects_the_optimizer_view_and_strict_backup(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml")]
        )
        assert cfg.fleet_replacement.c2_view == "optimizer"
        assert cfg.fleet_replacement.c2_backup == "strict"

    @pytest.mark.parametrize(
        "yaml_text",
        [
            "fleet_replacement:\n  c2_view: lossless\n",
            "fleet_replacement:\n  c2_backup: loose\n",
            "fleet_replacement:\n  c2_view: legacy\n  c2_backup: strict\n",
            "fleet_replacement:\n  c2_view: optimizer\n  soc_mode: calendar\n",
        ],
    )
    def test_inconsistent_settings_rejected(self, tmp_path, yaml_text):
        p = tmp_path / "bad.yaml"
        p.write_text(yaml_text, encoding="utf-8")
        with pytest.raises(ValueError):
            MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(p)])

    def test_build_fleet_state_legacy_path_is_the_legacy_function(self, tmp_path):
        days = 10
        n = days * 24
        rng = np.random.default_rng(3)
        trucks = []
        for _ in range(3):
            atbase = rng.random(n) < 0.5
            trucks.append({"consumption": np.where(atbase, 0, rng.random(n) * 30_000), "atbase": atbase})
        template = _set(_set(_template(), "bev", "num", 3), "scenario", "sim_duration", days)
        template_path = tmp_path / "scenarios" / "t.csv"
        _write_log(tmp_path / "timeseries" / "bev_log.csv", trucks, days=days)
        cfg = FleetReplacementConfig(soc_buffer_frac=0.25, soc_mode="continuous")
        state = build_fleet_state(template, template_path, "synthetic", cfg, 5)
        direct = compute_electrification_scores(
            tmp_path / "timeseries" / "bev_log.csv",
            3,
            75_000,
            10_000,
            0.05,
            soc_mode="continuous",
            battery_capacity_wh=100_000,
        )
        assert [vars(s) for s in state.scores.values()] == [vars(s) for s in direct]

    def test_build_fleet_state_optimizer_path(self, tmp_path):
        cons = _trip(72, 8, 7, 10_000)  # fails in the optimizer view only
        template = _template()
        template_path = tmp_path / "scenarios" / "t.csv"
        _write_log(tmp_path / "timeseries" / "bev_log.csv", [{"consumption": cons}])
        legacy = build_fleet_state(
            template, template_path, "synthetic", FleetReplacementConfig(soc_buffer_frac=0.25, soc_mode="continuous"), 5
        )
        new = build_fleet_state(
            template,
            template_path,
            "synthetic",
            FleetReplacementConfig(
                soc_buffer_frac=0.25, soc_mode="continuous", c2_view="optimizer", c2_backup="strict"
            ),
            5,
        )
        assert legacy.electrifiable_count == 1
        assert new.electrifiable_count == 0

    def test_optimizer_view_needs_the_effective_template_with_infrastructure(self, tmp_path):
        from tandem.plan.config_loader import ChargingInfrastructure

        infra = ChargingInfrastructure.from_dict({"name": "d1mw", "depot_power_kw": 1000})
        template_path = tmp_path / "scenarios" / "t.csv"
        _write_log(tmp_path / "timeseries" / "bev_log.csv", [{"consumption": _trip(72, 8, 1, 1_000)}])
        cfg = FleetReplacementConfig(soc_mode="continuous", c2_view="optimizer", c2_backup="strict")
        with pytest.raises(ValueError, match="effective_template"):
            build_fleet_state(_template(), template_path, "synthetic", cfg, 5, charging_infrastructure=infra)
        # with the infrastructure's depot power in the template it runs
        state = build_fleet_state(
            _template(pwr_chg_max=1_000_000), template_path, "synthetic", cfg, 5, charging_infrastructure=infra
        )
        assert state.electrifiable_count == 1


# ---------------------------------------------------------------------------
# The key claim, solver-backed: C2's verdict equals REVOL-E-TION's feasibility
# ---------------------------------------------------------------------------


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


def _revoletion_one_truck_scenario(path, template):
    """The minimal fixture scenario plus a one-truck fleet with the synthetic bev rows."""
    from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario

    df = build_minimal_scenario(include_gen=False, grid_size_g2s_preexisting=1e6)
    col = "test"
    sc = {
        k: v
        for _, k, v in template[template["block"] == "scenario"][["block", "key", "synthetic"]].itertuples(index=False)
    }
    for key in ("starttime", "timestep", "sim_duration", "strategy", "latitude", "longitude"):
        df.loc[(df["block"] == "scenario") & (df["key"] == key), col] = sc[key]
    df.loc[(df["block"] == "scenario") & (df["key"] == "prj_duration"), col] = 1
    df.loc[(df["block"] == "scenario") & (df["key"] == "blocks"), col] = (
        "{'dem': 'FixedDemand', 'grid': 'GridConnection', 'vehicles': 'Fleet'}"
    )
    veh = dict(template[template["block"] == "vehicles"][["key", "synthetic"]].itertuples(index=False))
    veh.update(
        {
            "subfleets": "['bev']",
            "filename_mapper": "mapper_timeframe",
            "pwr_lim_f2s": "None",
            "opex_spec_f2s": 0,
            "opex_spec_s2f": 0,
        }
    )
    bev = dict(template[template["block"] == "bev"][["key", "synthetic"]].itertuples(index=False))
    bev.update(
        {
            "type_unit": "ev",
            "size_storage_max": "None",
            "invest_storage": False,
            "capex_storage_preexisting": False,
            "capex_fix_glider": 0,
            "capex_glider_preexisting": False,
            "capex_fix_charger": 0,
            "capex_charger_preexisting": False,
            "ccr": 1,
            "mntex_spec": 0,
            "mntex_fix_glider": 0,
            "opex_spec": 0,
            "opex_spec_dist": 0,
            "crev_spec_time": 0,
            "crev_spec_dist": 0,
            "opex_spec_ext_ac": 0.0004,
            "opex_spec_ext_dc": 0.0005,
            "capex_spec": 0,
            "rex": "None",
            "forecast_hours": "None",
            "aging": False,
            "chemistry": "lfp",
            "temp_battery": 25,
            "soc_target": 0.9,
            "soc_return": 0.15,
            "dsoc_buffer": 0.05,
            "pwr_dis_max": 0,
        }
    )
    rows = [("vehicles", k, v) for k, v in veh.items()] + [("bev", k, v) for k, v in bev.items()]
    df = pd.concat([df, pd.DataFrame(rows, columns=["block", "key", col])], ignore_index=True)
    df.to_csv(path, index=False)
    return path


@pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")
class TestC2AgreesWithRevoletionFeasibility:
    """Each case sits close to the boundary. C2 strict says feasible exactly when the
    optimizer finds a solution, and the lossless legacy view gets at least one wrong."""

    CASES = {
        # 67 kWh in one trip -> 74.4 kWh in the cell, window 75 kWh
        "trip_just_inside": ({"consumption": _trip(48, 8, 1, 67_000)}, True),
        # 68.5 kWh -> 76.1 kWh in the cell
        "trip_just_outside": ({"consumption": _trip(48, 8, 1, 68_500)}, False),
        # 2 x 50 kWh with a public DC hour between (50 kW billed -> 45 kWh in the cell)
        "dc_rescues": (
            {
                "consumption": _trip(48, 8, 1, 50_000) + _trip(48, 10, 1, 50_000),
                "atbase": ~np.isin(np.arange(48), [8, 9, 10]),
                "atdc": np.isin(np.arange(48), [9]),
            },
            True,
        ),
        "no_dc_fails": (
            {
                "consumption": _trip(48, 8, 1, 50_000) + _trip(48, 10, 1, 50_000),
                "atbase": ~np.isin(np.arange(48), [8, 9, 10]),
            },
            False,
        ),
    }

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_verdicts_agree(self, tmp_path, case):
        from tests.fixtures.revoletion_harness import run_scenario

        spec, expected_feasible = self.CASES[case]
        template = _set(_template(), "scenario", "sim_duration", 2)
        log = _write_log(tmp_path / "timeseries" / "bev_log.csv", [spec], days=2)
        physics = OptimizerVehiclePhysics.from_template(template, "synthetic")
        (s,) = compute_electrification_scores_optimizer_view(log, 1, physics, 0.05, backup="strict")
        c2_feasible = s.backup_failed_days == 0
        assert c2_feasible == expected_feasible

        scenario_csv = _revoletion_one_truck_scenario(tmp_path / "scenario.csv", template)
        result = run_scenario(scenario_csv, tmp_path / "out")
        assert result.status in ("successful", "infeasible"), result.exception
        assert (result.status == "successful") == expected_feasible
