"""D162, review M1: the fair decoupled benchmark of the hybrid ADP (depot_cost 'decoupled_mix'). Pure, no solver.

As 'decoupled' (D115 a), but each BET's charging energy is split into its own depot and public share and the
public share is priced at the public charging price of the stage. Depot investment (PV, storage, grid, charging
park) stays out. Numbers below are synthetic round numbers for the hand calculation, never model values."""

import numpy as np
import pandas as pd
import pytest

from tandem.plan import charging_points as cp
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.hybrid import (
    FleetViewParams,
    Period,
    PublicChargingParams,
    VehicleCostTable,
    build_period_space,
    build_periods,
    check_settings,
    dense_backward_dp,
    fleet_only_cost_arrays,
    fleet_view_bet_cost,
    fleet_view_mix_bet_cost,
    public_cell_shares,
    public_charging_params_from_chain,
    reference_cell_shares,
    resolve_public_shares,
    retime_trucks,
)
from tests.test_d66_groups import _toy
from tests.test_d97_hybrid import MAX_AGE, YEARS, _params

flat = lambda v: {y: v for y in YEARS}  # noqa: E731


def _fv(price=0.20, quota=True):
    return FleetViewParams(
        energy_eur_per_kwh=flat(price),
        meter_per_consumption=flat(1.25),
        quota_eur_per_bet_year=flat(3_000.0) if quota else None,
    )


def _pc(dc=0.50, ac=0.40):
    return PublicChargingParams(
        dc_eur_per_kwh=flat(dc),
        ac_eur_per_kwh=flat(ac) if ac is not None else None,
        dc_meter_per_cell=flat(1.1),
        ac_meter_per_cell=flat(1.2),
        cell_per_consumption=flat(1.05),
    )


def test_settings_accept_decoupled_mix_and_the_file_stays_coupled():
    from tandem.plan.timing.hybrid_run import load_hybrid_settings

    s = load_hybrid_settings()
    assert s["depot_cost"] == "coupled"
    assert check_settings(dict(s, depot_cost="decoupled_mix"))["depot_cost"] == "decoupled_mix"


def test_zero_public_share_is_the_decoupled_fleet_view():
    p = Period(2030, 5, 1)
    plain = fleet_view_bet_cost(_params(), _fv(), 40_000.0, p)
    mix = fleet_view_mix_bet_cost(_params(), _fv(), _pc(), 40_000.0, (0.0, 0.0), p)
    assert mix["public"] == 0.0
    assert mix["energy"] == pytest.approx(plain["energy"], rel=1e-12)
    assert mix["quota"] == pytest.approx(plain["quota"], rel=1e-12)
    assert mix["total"] == pytest.approx(plain["total"], rel=1e-12)


def test_mixed_cost_matches_hand_calculation():
    q = 1.05
    p = Period(2027, 1, 0)
    df = q**-2
    kwh, s_ac, s_dc = 40_000.0, 0.1, 0.3
    c = fleet_view_mix_bet_cost(_params(), _fv(), _pc(), kwh, (s_ac, s_dc), p)
    depot = (1 - s_ac - s_dc) * kwh * 1.25 * 0.20
    public = kwh * 1.05 * (s_dc * 1.1 * 0.50 + s_ac * 1.2 * 0.40)
    assert c["energy"] == pytest.approx(depot / q * df, rel=1e-12)
    assert c["public"] == pytest.approx(public / q * df, rel=1e-12)
    assert c["quota"] == pytest.approx(-3_000.0 / q * df, rel=1e-12)
    assert c["total"] == pytest.approx(c["energy"] + c["public"] + c["quota"], rel=1e-12)
    with pytest.raises(ValueError):
        fleet_view_mix_bet_cost(_params(), _fv(), _pc(ac=None), kwh, (0.1, 0.0), p)  # AC without an AC price
    with pytest.raises(ValueError):
        fleet_view_mix_bet_cost(_params(), _fv(), _pc(), kwh, (0.6, 0.6), p)  # shares above 1


def test_public_params_from_chain_read_the_stage_scenarios():
    class Cfg:
        stages = [2025, 2030]

    vals = {
        ("bev", "opex_spec_ext_dc"): {2025: 0.0005, 2030: 0.00045},
        ("bev", "opex_spec_ext_ac"): {2025: 0.0004, 2030: 0.0004},
        ("bev", "eff_storage_roundtrip"): {2025: 0.81, 2030: 0.81},
        ("bev", "eff_chg_ac"): {2025: 0.9, 2030: 0.9},
    }

    def read(y, key, block="bev"):
        if (block, key) not in vals:
            raise ValueError(f"row {block},{key} missing")
        return vals[(block, key)][y]

    pc = public_charging_params_from_chain(Cfg(), read)
    assert pc.dc_eur_per_kwh == {2025: pytest.approx(0.5), 2030: pytest.approx(0.45)}
    assert pc.ac_eur_per_kwh[2030] == pytest.approx(0.4)
    assert pc.dc_meter_per_cell[2025] == pytest.approx(1 / 0.9)  # 1 / sqrt(0.81)
    assert pc.ac_meter_per_cell[2025] == pytest.approx(1 / (0.9 * 0.9))
    assert pc.cell_per_consumption[2025] == pytest.approx(1 / 0.9)
    del vals[("bev", "opex_spec_ext_ac")]
    assert public_charging_params_from_chain(Cfg(), read).ac_eur_per_kwh is None


def _groups():
    periods = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, periods), BandRule.single(), tie_break="annual_km_desc")
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    return periods, groups, km


def test_table_with_zero_shares_equals_the_decoupled_table():
    periods, groups, km = _groups()
    kwh = {v: 1.1 * x for v, x in km.items()}
    share = {v: 0.6 for v in km}
    zero = {v: {y: (0.0, 0.0) for y in YEARS} for v in km}
    dec = VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(), annual_kwh=kwh)
    mix = VehicleCostTable(
        _params(),
        groups,
        periods,
        km,
        share,
        fleet_view=_fv(),
        annual_kwh=kwh,
        public_charging=_pc(),
        public_shares=zero,
    )
    for i in range(len(periods)):
        assert mix.base[i] == pytest.approx(dec.base[i], rel=1e-12)
        for v in dec.bet[i]:
            assert mix.bet[i][v] == pytest.approx(dec.bet[i][v], rel=1e-12)
    with pytest.raises(ValueError):
        VehicleCostTable(
            _params(),
            groups,
            periods,
            km,
            share,
            fleet_view=_fv(),
            annual_kwh=kwh,
            public_charging=_pc(),
            public_shares={},
        )
    with pytest.raises(ValueError):
        VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(), annual_kwh=kwh, public_charging=_pc())


def test_dearer_public_charging_never_electrifies_earlier():
    periods, groups, km = _groups()
    space = build_period_space(groups, periods, len(YEARS), "B", c3_floor_in_b=False)
    kwh = {v: 1.1 * x for v, x in km.items()}
    share = {v: 0.6 for v in km}
    half = {v: {y: (0.0, 0.5) for y in YEARS} for v in km}

    def path(dc_price):
        t = VehicleCostTable(
            _params(),
            groups,
            periods,
            km,
            share,
            fleet_view=_fv(price=0.0),
            annual_kwh=kwh,
            public_charging=_pc(dc=dc_price),
            public_shares=half,
        )
        return dense_backward_dp(fleet_only_cost_arrays(space, t)).path

    cheap, dear = path(0.0), path(10.0)
    assert space.contains_path(cheap) and space.contains_path(dear)
    assert sum(map(sum, dear)) < sum(map(sum, cheap))


# --- sources of the public share -----------------------------------------------------------------

PHYS = cp.ChargePhysics(
    soc_lo_kwh=10.0,
    soc_hi_kwh=110.0,
    cell_per_consumption=1.0,
    depot_to_cell=1.0,
    ext_ac_kw=0.0,
    ext_ac_to_cell=1.0,
    ext_dc_kw=100.0,
    ext_dc_to_cell=1.0,
)


def _log(drive_kw, dc_stop):
    """One day of 15 min: at the depot except 06:00 to 18:00, drawing drive_kw while away; a public DC stop of one
    hour at 12:00 when dc_stop. Truck bev1 has no share columns."""
    idx = pd.date_range("2025-01-06", periods=96 * 2, freq="15min", tz="Europe/Berlin")
    h = idx.hour + idx.minute / 60
    away = (h >= 6) & (h < 18)
    stop = (h >= 12) & (h < 13) & dc_stop
    cols = {}
    for v in ("bev0", "bev1"):
        cols[(v, "consumption")] = np.where(away & ~stop, drive_kw * 1000.0, 0.0)
        if v == "bev0":
            cols[(v, "atbase_share")] = (~away).astype(float)
            cols[(v, "atac_share")] = np.zeros(len(idx))
            cols[(v, "atdc_share")] = stop.astype(float)
    df = pd.DataFrame(cols, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_charging_windows_split_public_energy_by_channel():
    w = cp.charging_windows(_log(10.0, True), ["bev0"], PHYS, 0.5)
    assert np.allclose(w.public_ac_cell_kwh + w.public_dc_cell_kwh, w.public_cell_kwh)
    assert (w.public_ac_cell_kwh == 0).all()


def test_screen_share_is_zero_without_public_need_and_positive_with_it():
    # 11 h x 5 kW = 55 kWh per trip fits the 100 kWh window: no public charging
    low = public_cell_shares(_log(5.0, True), ["bev0", "bev1"], PHYS, 0.5)
    assert low["bev0"] == (0.0, 0.0)
    assert low["bev1"] is None  # no share columns, the screen gives nothing
    # 11 h x 12 kW = 132 kWh per trip: 32 kWh from the public stop, 100 kWh refilled at the depot
    high = public_cell_shares(_log(12.0, True), ["bev0"], PHYS, 0.5)
    s_ac, s_dc = high["bev0"]
    assert s_ac == 0.0
    assert s_dc == pytest.approx(32.0 / 132.0, rel=1e-9)


def test_reference_shares_from_the_vehicle_records():
    pc = _pc()
    recs = {
        2030: [
            {"id": "bev3", "powertrain": "bet", "ext_ac_kwh_per_year": 0.0, "ext_dc_kwh_per_year": 11_000.0},
            {"id": "bev4", "powertrain": "icet"},
        ],
        2035: [{"id": "bev3", "powertrain": "bet", "ext_ac_kwh_per_year": 0.0, "ext_dc_kwh_per_year": 1e9}],
    }
    out = reference_cell_shares(recs, {"bev3": 40_000.0}, pc)
    assert out["bev3"][2030] == pytest.approx((0.0, 11_000.0 / 1.1 / (40_000.0 * 1.05)))
    assert out["bev3"][2035] == pytest.approx((0.0, 1.0))  # capped
    assert "bev4" not in out
    with pytest.raises(ValueError):
        reference_cell_shares({2030: [{"id": "bev3", "powertrain": "bet"}]}, {"bev3": 1.0}, pc)


def test_resolve_takes_the_screen_first_and_falls_back_to_the_reference():
    years = (2025, 2030)
    screen = {"a": (0.0, 0.2), "b": None, "c": None}
    ref = {"a": {2030: (0.0, 0.6)}, "b": {2025: (0.0, 0.4), 2030: (0.0, 0.6)}, "c": {2030: (0.0, 0.8)}}
    sh, src = resolve_public_shares(["a", "b", "c"], years, "screen", screen, ref)
    assert sh["a"] == {2025: (0.0, 0.2), 2030: (0.0, 0.2)} and src["a"] == "screen"
    assert sh["b"][2025] == (0.0, 0.4) and src["b"] == "reference"
    assert sh["c"][2025] == pytest.approx((0.0, 0.8)) and src["c"] == "reference_mean"
    sh, src = resolve_public_shares(["a"], years, "reference", screen, ref)
    assert sh["a"] == {2025: (0.0, 0.6), 2030: (0.0, 0.6)} and src["a"] == "reference_mean"
    with pytest.raises(ValueError):
        resolve_public_shares(["d"], years, "screen", {"d": None}, {})
    with pytest.raises(ValueError):
        resolve_public_shares(["a"], years, "lp", screen, ref)


def test_decoupled_mix_run_names_are_their_own_folders():
    from tandem.plan.timing.hybrid_run import hybrid_run_name

    assert (
        hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", depot_cost="decoupled_mix")
        == "depot_a_adp_hybrid_stage_group_decoupled_mix_b_quantile2"
    )
    assert (
        hybrid_run_name(
            "depot_a", "B", "quantile2", False, "stage", "group", depot_cost="decoupled_mix", public_split="reference"
        )
        == "depot_a_adp_hybrid_stage_group_decoupled_mix_ref_b_quantile2"
    )
    assert (
        hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", depot_cost="decoupled")
        == "depot_a_adp_hybrid_stage_group_decoupled_b_quantile2"
    )
    with pytest.raises(ValueError):
        hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", public_split="reference")


def test_public_split_needs_decoupled_mix_on_the_cli(tmp_path, capsys):
    from tandem.plan.timing.hybrid_run import main

    rc = main(
        [
            "--depot",
            "depot_a",
            "--space",
            "B",
            "--bands",
            "quantile2",
            "--depot-cost",
            "decoupled",
            "--public-split",
            "screen",
            "--dry-run",
            "--out",
            str(tmp_path / "x"),
        ]
    )
    assert rc == 2
    assert "decoupled_mix" in capsys.readouterr().out


# --- D163 revised: capped screen ------------------------------------------------------------------


def test_capped_windows_equal_the_plain_screen_without_or_with_a_loose_cap():
    log = _log(12.0, True)
    plain = cp.charging_windows(log, ["bev0"], PHYS, 0.5)
    pd.testing.assert_frame_equal(plain, cp.charging_windows(log, ["bev0"], PHYS, 0.5, depot_cap_kw=None))
    pd.testing.assert_frame_equal(plain, cp.charging_windows(log, ["bev0"], PHYS, 0.5, depot_cap_kw=1e6))


def test_tight_cap_limits_the_refill_and_raises_the_public_share():
    log = _log(12.0, True)
    plain = cp.charging_windows(log, ["bev0"], PHYS, 0.5)
    capped = cp.charging_windows(log, ["bev0"], PHYS, 0.5, depot_cap_kw=5.0)
    assert (capped.need_kwh <= 5.0 * capped.avail_h + 1e-9).all()
    assert capped.need_kwh.sum() < plain.need_kwh.sum()
    assert capped.public_cell_kwh.sum() > plain.public_cell_kwh.sum()
    s_plain = public_cell_shares(log, ["bev0"], PHYS, 0.5)["bev0"]
    s_capped = public_cell_shares(log, ["bev0"], PHYS, 0.5, depot_cap_kw=5.0)["bev0"]
    assert s_capped[1] > s_plain[1]
    assert public_cell_shares(log, ["bev0"], PHYS, 0.5, depot_cap_kw=None) == {"bev0": s_plain}


def test_capped_screen_resolves_like_the_screen_and_has_its_own_run_name():
    from tandem.plan.timing.hybrid import DEFAULT_PUBLIC_SPLIT, PUBLIC_SPLIT_SOURCES
    from tandem.plan.timing.hybrid_run import hybrid_run_name

    assert DEFAULT_PUBLIC_SPLIT == "reference" and "screen_capped" in PUBLIC_SPLIT_SOURCES
    years = (2025, 2030)
    sh, src = resolve_public_shares(["a"], years, "screen_capped", {"a": (0.0, 0.3)}, {"a": {2030: (0.0, 0.6)}})
    assert sh["a"] == {2025: (0.0, 0.3), 2030: (0.0, 0.3)} and src["a"] == "screen"
    assert (
        hybrid_run_name(
            "depot_a",
            "B",
            "quantile2",
            False,
            "stage",
            "group",
            depot_cost="decoupled_mix",
            public_split="screen_capped",
        )
        == "depot_a_adp_hybrid_stage_group_decoupled_mix_capped_b_quantile2"
    )
