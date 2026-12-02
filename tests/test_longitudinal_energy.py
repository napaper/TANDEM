"""Longitudinal energy model of chapter 3 (D92 (c)), rebuilt in TANDEM.

Synthetic tracks only, never UK data. Three layers of checks:

1. hand calculations (mass, flat cruise, grade formula, recuperation), always run;
2. a golden fixture produced by running the unmodified reference code
   (``_reference_repos/sm_truck_fleet_electrification``) on deterministic synthetic tracks,
   always run, so the comparison survives on machines without the reference repo;
3. a live comparison against the reference code, skipped when the reference repo is absent
   (it is git-ignored). The reference code is executed read only with its database call and
   plotting stubbed, it is never imported by production code.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tandem.electrify import longitudinal as lon

ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = ROOT / "configs" / "preprocessing" / "longitudinal_model.yaml"
GOLDEN = ROOT / "tests" / "fixtures" / "longitudinal_reference_golden.json"
REF = ROOT / "_reference_repos" / "sm_truck_fleet_electrification" / "energy_sim"
REL_TOL = 1e-9


@pytest.fixture(scope="module")
def model() -> lon.ModelParams:
    return lon.load_model_config(MODEL_CONFIG)


# --------------------------------------------------------------------------- synthetic tracks

def synthetic_track(seed: int, n: int = 3600):
    """1 Hz speed (m/s) and altitude (m) of a delivery-like run: standstill, crawl around
    1 m/s (exercises the standstill rule), acceleration, motorway cruise with noise, a hill,
    braking, a stop and a second stretch. Altitude carries GPS-like noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    v = np.zeros(n)
    v[60:120] = rng.uniform(0.0, 2.0, 60)                       # crawl near the 1 m/s threshold
    v[120:220] = np.linspace(0.0, 22.0, 100)                    # acceleration
    v[220:1500] = 22.0 + rng.normal(0.0, 0.6, 1280)             # cruise
    v[1500:1600] = np.linspace(22.0, 0.0, 100)                  # braking
    v[1600:1700] = 0.0                                          # stop
    v[1700:1800] = np.linspace(0.0, 14.0, 100)
    v[1800:n - 100] = 14.0 + 3.0 * np.sin(t[1800:n - 100] / 90.0) + rng.normal(0.0, 0.4, n - 1900)
    v[n - 100:] = np.linspace(v[n - 101], 0.0, 100)
    v = np.clip(v, 0.0, None)
    alt = 40.0 + 25.0 * np.sin(t / 400.0) + 8.0 * np.sin(t / 77.0) + rng.normal(0.0, 1.5, n)
    return v, alt


# --------------------------------------------------------------------------- 1. hand calculations

def test_mass_matches_reference_formula(model):
    gear = 0.18 * (17 * 2018) ** 0.684
    expected = 7500 + 19.3 * 1000 + (5400 + gear + 0.5 * 1906 + 572 * 1000 / 165 + 1906 / 12.8)
    assert lon.vehicle_mass_kg(model.mass) == pytest.approx(expected, rel=1e-12)
    assert 36_900 < expected < 37_100


def test_flat_cruise_hand_calculation(model):
    v0, n = 22.0, 900
    res = lon.track_energy(np.full(n, v0), np.full(n, 50.0), model)
    assert res.status == "ok"
    m = lon.vehicle_mass_kg(model.mass)
    veh = model.vehicle
    force = 0.5 * veh.c_d * veh.rho_air_kg_m3 * veh.a_front_m2 * v0 ** 2 + m * veh.c_rr * veh.g_m_s2
    eta = veh.eta_gear * veh.eta_em * veh.eta_pe
    steps = int(np.floor(v0 * (n - 1)))
    assert res.steps_m == steps
    assert res.energy_kwh == pytest.approx((steps - 1) * force / eta / 3.6e6, rel=1e-9)
    assert res.kwh_per_km_model == pytest.approx((steps - 1) * force / eta / steps / 3600, rel=1e-9)
    assert 1.0 < res.kwh_per_km_model < 1.2


def test_grade_formula_reference_code_and_exact(model):
    speed = np.full(5, 20.0)
    slope = np.full(5, 2.0)  # percent
    m = 37_000.0
    ref = lon.traction_energy_ws(speed, slope, model.vehicle, m)
    exact = lon.traction_energy_ws(speed, slope, model.vehicle._replace(grade_formula="exact"), m)
    veh = model.vehicle
    eta = veh.eta_gear * veh.eta_em * veh.eta_pe
    aero = 0.5 * veh.c_d * veh.rho_air_kg_m3 * veh.a_front_m2 * 400
    ang_ref, ang_exact = np.arctan(2.0) / 100, np.arctan(0.02)
    f_ref = aero + m * veh.g_m_s2 * (veh.c_rr * np.cos(ang_ref) + np.sin(ang_ref))
    f_exact = aero + m * veh.g_m_s2 * (veh.c_rr * np.cos(ang_exact) + np.sin(ang_exact))
    # one metre at 20 m/s takes 1/20 s, energy = force x 1 m / eta
    assert ref == pytest.approx(np.full(4, f_ref / eta), rel=1e-12)
    assert exact == pytest.approx(np.full(4, f_exact / eta), rel=1e-12)
    assert exact[0] > ref[0]


def test_recuperation_without_limit_uses_eta_as_factor(model):
    speed = np.full(4, 20.0)
    slope = np.full(4, -5.0)
    e = lon.traction_energy_ws(speed, slope, model.vehicle, 37_000.0)
    veh = model.vehicle
    eta = veh.eta_gear * veh.eta_em * veh.eta_pe
    ang = np.arctan(-5.0) / 100
    f = 0.5 * veh.c_d * veh.rho_air_kg_m3 * veh.a_front_m2 * 400 + 37_000.0 * veh.g_m_s2 * (
        veh.c_rr * np.cos(ang) + np.sin(ang))
    assert f < 0
    assert e == pytest.approx(np.full(3, f * eta), rel=1e-12)


def test_auxiliary_power_adds_power_times_time(model):
    speed = np.full(4, 20.0)
    slope = np.zeros(4)
    base = lon.traction_energy_ws(speed, slope, model.vehicle, 37_000.0)
    aux = lon.traction_energy_ws(speed, slope, model.vehicle._replace(aux_kw=5.0), 37_000.0)
    assert aux - base == pytest.approx(np.full(3, 5000.0 / 20.0), rel=1e-12)


def test_mostly_standstill_is_skipped_as_in_reference(model):
    v = np.zeros(1000)
    v[:400] = 15.0
    res = lon.track_energy(v, np.zeros(1000), model)
    assert res.status == "mostly_standstill"
    assert res.energy_kwh is None


def test_too_short_for_the_filters_is_reported(model):
    res = lon.track_energy(np.full(100, 10.0), np.zeros(100), model)
    assert res.status == "too_short_for_filter"


def test_standstill_rule_matches_the_reference_loop():
    s = np.array([0.5, 2.0, 0.8, 0.9, 3.0, 1.0, 0.2, 5.0, 0.7])
    out, mid = lon._standstill(s, 1.0)
    # reference loop, transcribed for the check only
    ref = s.copy()
    used = np.zeros(len(s) - 1)
    for i in range(len(s) - 1):
        if ref[i] <= 1 and ref[i + 1] <= 1:
            ref[i] = 0.0
            ref[i + 1] = 0.0
        used[i] = ref[i + 1]
    assert np.array_equal(out, ref)
    assert np.array_equal(mid, used)


def test_model_config_values_are_the_reference_values(model):
    veh, mass, prof, filt = model.vehicle, model.mass, model.profile, model.track_filter
    assert (veh.c_d, veh.a_front_m2, veh.rho_air_kg_m3, veh.g_m_s2, veh.c_rr) == (0.55, 10.0, 1.2, 9.81, 0.005)
    assert (veh.eta_gear, veh.eta_em, veh.eta_pe, veh.rotating_mass_factor) == (0.94, 0.95, 0.98, 1.0)
    assert veh.aux_kw == 0.0 and veh.grade_formula == "reference_code"
    assert (mass.payload_t, mass.battery_kwh) == (19.3, 572.0)
    assert (prof.altitude_savgol_window, prof.altitude_savgol_polyorder) == (291, 4)
    assert (prof.speed_savgol_window_m, prof.speed_savgol_polyorder) == (101, 3)
    assert (prof.standstill_speed_m_s, prof.slope_min_speed_m_s, prof.max_standstill_share) == (1.0, 3.0, 0.5)
    assert prof.min_speed_m_s == pytest.approx(1 / 3.6)
    assert (filt.min_track_km, filt.max_gap_s) == (5.0, 30.0)
    raw = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    assert "TODO" not in json.dumps(raw)


def test_model_config_refuses_todo(tmp_path):
    raw = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    raw["vehicle"]["c_rr"] = "TODO(param)"
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="c_rr"):
        lon.load_model_config(p)


# --------------------------------------------------------------------------- 2. golden fixture

def test_golden_fixture_from_reference_code(model):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert golden["mass_kg"] == pytest.approx(lon.vehicle_mass_kg(model.mass), rel=REL_TOL)
    for case in golden["cases"]:
        v, alt = synthetic_track(case["seed"], case["n"])
        res = lon.track_energy(v, alt, model)
        assert res.status == "ok"
        assert res.steps_m == case["dis_steps"]
        assert res.energy_kwh == pytest.approx(case["energy_kwh"], rel=REL_TOL)
        assert res.kwh_per_km_model == pytest.approx(case["energy_kwh_per_km"], rel=REL_TOL)


# --------------------------------------------------------------------------- 3. live reference

def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_energy(speed: np.ndarray, altitude: np.ndarray, monkeypatch) -> dict:
    """Run the unmodified reference functions (M31 get_tracks, M4 mass, M91 prediction and
    the final sums of Simulation_Energy_Consumption.sim_energy_con) on one 1 Hz track.
    Database engine, SQL read and plotting are stubbed, nothing else is touched."""
    fake_sqlalchemy = types.ModuleType("sqlalchemy")
    fake_sqlalchemy.create_engine = lambda *a, **k: None
    fake_plots = types.ModuleType("energy_sim_plots")
    fake_plots.plot_alt_profile = lambda **k: None
    fake_plots.plot_alt_and_speed_profile = lambda **k: None
    fake_m7 = types.ModuleType("BETOS_Framework.M7_Dynamic_Environment")
    fake_m7.M7_Env_dynamic = types.SimpleNamespace()
    for name, mod in {"sqlalchemy": fake_sqlalchemy, "energy_sim_plots": fake_plots,
                      "BETOS_Framework": types.ModuleType("BETOS_Framework"),
                      "BETOS_Framework.M7_Dynamic_Environment": fake_m7}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    # The reference ran on pandas 2.0 where Series.to_numpy() is writable. Under copy-on-write
    # (pandas 3) it is read only and M31 writes into it, so the SQL result is a minimal stand-in
    # with the three attributes M31 reads (iloc[0], speed.to_numpy(), altitude.to_numpy()).
    class _Column:
        def __init__(self, values):
            self._values = np.asarray(values, dtype=float)

        def to_numpy(self):
            return self._values.copy()

    track = types.SimpleNamespace(speed=_Column(speed), altitude=_Column(altitude), iloc=[0])
    monkeypatch.setattr(pd, "read_sql", lambda *a, **k: track)

    base = REF / "BETOS_Framework"
    m31 = _load("_ref_m31", base / "M3_Freight_Properties" / "M31_CreateTracks.py")
    m4 = _load("_ref_m4", base / "M4_Static_Vehicle" / "M4_Veh_Static.py")
    m91 = _load("_ref_m91", base / "M9_Operation_Strategy" / "M9_1_Prediction" / "M91_Prediction.py")
    monkeypatch.setattr(m4, "vehicle_charging_time_map", lambda vehicle, env: vehicle)
    monkeypatch.setattr(m4, "charging_map_calc", lambda sim, vehicle, env: vehicle)

    scenario = pd.DataFrame({"track_id": [1]})
    route_speed, route_distance, _, route_slope = m31.get_tracks(scenario)
    if route_speed is None:
        return {"status": "skipped"}
    # vehicle values of M1_Veh_Prop.vehicle_properties (M1 itself needs scipy.interp2d, removed in scipy 1.14)
    vehicle = types.SimpleNamespace(cw=0.55, af=10, roh_air=1.2, g_force=9.81, c_rr=0.0050, r_dyn=0.47 * 0.95,
                                    gear_efficiency=0.94, em_efficiency=0.95, pe_efficiency=0.98,
                                    gear_lambda=1.0, gear_ratio=17, em_t_max=2018, em_p_max=1906,
                                    battery_capacity=572)
    env = types.SimpleNamespace(freight_payload=19.3, route_array_speed=route_speed, route_array_slope=route_slope,
                                infra_number_poi=0, infra_array_poi_pos=np.zeros(0))
    sim = types.SimpleNamespace(dis_steps=int(len(route_distance)), betos_manipulation_cons=0,
                                betos_manipulation_time=0, betos_driving_time_destination=np.zeros((0, 2)))
    vehicle = m4.static_vehicle_model(sim, vehicle, env)
    sim = m91.betos_prediction_energy_consumption(sim, vehicle, env)
    e = sim.betos_energy_cons_dis_prediction
    return {"status": "ok", "mass_kg": vehicle.mass_total, "dis_steps": sim.dis_steps,
            "energy_kwh": sum(e) / 3600000, "energy_kwh_per_km": sum(e) / sim.dis_steps / 3600,
            "speed": np.asarray(route_speed), "slope": np.asarray(route_slope), "e": np.asarray(e)}


@pytest.mark.skipif(not REF.exists(), reason="reference repo not present (git-ignored)")
@pytest.mark.parametrize("seed", [92, 93, 94])
def test_matches_reference_code_live(seed, model, monkeypatch):
    v, alt = synthetic_track(seed)
    ref = reference_energy(v.copy(), alt.copy(), monkeypatch)
    prof = lon.distance_profile(v, alt, model.profile)
    res = lon.track_energy(v, alt, model)
    assert ref["status"] == res.status == "ok"
    assert ref["mass_kg"] == pytest.approx(lon.vehicle_mass_kg(model.mass), rel=1e-12)
    assert res.steps_m == ref["dis_steps"]
    np.testing.assert_allclose(prof.speed_m_s, ref["speed"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prof.slope_pct, ref["slope"], rtol=1e-12, atol=1e-12)
    e = lon.traction_energy_ws(prof.speed_m_s, prof.slope_pct, model.vehicle, lon.vehicle_mass_kg(model.mass))
    np.testing.assert_allclose(e, ref["e"][:-1], rtol=1e-9, atol=1e-6)
    assert res.energy_kwh == pytest.approx(ref["energy_kwh"], rel=REL_TOL)
    assert res.kwh_per_km_model == pytest.approx(ref["energy_kwh_per_km"], rel=REL_TOL)
