"""D49 (a), decided 2026-10-19: every sensitivity changes exactly one thing against its depot's base run.

Before D49 the C2 variants and the eight parameter sweeps stacked on the "D15 case"
(configs/d15.yaml, without configs/sensitivity/diesel_opex_ets2.yaml), so they differed from
<depot>_base in more than the swept parameter. Since D49 they sit on the exact base chain
of their depot plus one sensitivity file, and configs/d15.yaml is retired.

Checks:
1. Every derived variant of a depot is that depot's base chain plus exactly one file, with the
   same scenario template.
2. The C2 variants and the sweeps append their file AFTER the base chain, so it wins in
   deep_merge, and every value the file sets survives the merge unchanged.
3. scenario_overrides lists replace each other in deep_merge. The base chain carries none, so a
   sensitivity's list is the full list of the run (c2_charge_low/high).
4. configs/d15.yaml and depot_a_run_d15 are gone.

Variant names after D52 (2026-10-19): <depot>_base, depot_a_sens_*. The former
depot_a_run_c2charge_high is gone since D51 (a), it was depot_a_charger_150kw.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig, deep_merge

REPO = Path(__file__).resolve().parents[1]
DEPOTS = ("depot_a", "depot_b")

# The former "D15 case" variants minus depot_a_run_d15 and (D51 a) the C2 charge variant at
# 150 kW, with their one file, under their D52 names.
_SWEEP_FILES = {
    "pv_capex": "pv_capex",
    "storage_capex": "ess_capex",
    "wacc": "wacc",
    "electricity_price": "grid_tariff",
}
D49_VARIANTS = {
    "depot_a_sens_c2_charge_22kw": "configs/sensitivity/c2_charge_low.yaml",
    "depot_a_sens_c2_tolerance_10pct": "configs/sensitivity/c2_tolerance_high.yaml",
    **{
        f"depot_a_sens_{case}_{s}": f"configs/sensitivity/{stem}_{s}.yaml"
        for case, stem in _SWEEP_FILES.items()
        for s in ("low", "high")
    },
}

# D115 (b), Anna 2026-11-13: country frame variants are exempt from the one-file rule by decision. They keep the
# base chain and add the documented frame layer (scripts/run_variant.DEPOT_A_UK_FRAME). Their diesel counterpart
# <frame>_diesel_only is the frame chain plus configs/scenarios/diesel_only.yaml.
FRAME_VARIANTS = {
    "depot_a_uk_frame": (
        "configs/countries/uk.yaml",
        "configs/sensitivity/d125_uk_public_charging_hoppe.yaml",
        "configs/sensitivity/d127_uk_diesel_hoppe_without_co2.yaml",
        "configs/sensitivity/d115b_uk_frame_scenario_keep_de.yaml",
    ),
}


def _base_run(depot):
    """Base run of a depot (D69 a: Depot B is depot_b_charger_50kw), from scripts/run_variant.BASE_RUN."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_variant_base", REPO / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BASE_RUN[depot]


def _variants():
    spec = importlib.util.spec_from_file_location("run_variant_d49", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VARIANTS


def _load(rel):
    return yaml.safe_load((REPO / rel).read_text(encoding="utf-8")) or {}


def _merged(chain):
    out = {}
    for rel in chain:
        out = deep_merge(out, _load(rel))
    return out


def _leaves(d, prefix=()):
    """Leaf paths of a nested dict. Lists are leaves, as deep_merge replaces them whole."""
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaves(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def _get(d, path):
    for p in path:
        d = d[p]
    return d


def _depot_of(name):
    return name.split("_", 1)[0]


@pytest.mark.parametrize("depot", DEPOTS)
def test_every_derived_variant_is_the_base_chain_plus_exactly_one_file(depot):
    variants = _variants()
    base = variants[_base_run(depot)]
    derived = [n for n in variants if _depot_of(n) == depot and n not in (f"{depot}_base", _base_run(depot))]
    assert derived, depot
    levels = [c for c in base["configs"] if c.startswith("configs/charging_levels/")]
    for name in derived:
        chain = variants[name]["configs"]
        other_level = [c for c in chain if c.startswith("configs/charging_levels/") and c not in levels]
        if levels and other_level:
            # D69 (a): the Depot B base run carries the 50 kW level, a level variant swaps that file
            # (the 150 kW variant keeps the template level, depot_b_base, and drops it).
            assert [c for c in chain if c not in other_level] == [c for c in base["configs"] if c not in levels], name
            continue
        if levels and name == f"{depot}_base":
            continue
        if name == "depot_b_check_timestep_15min":
            # v3.4: deep_merge replaces lists, so the 50 kW level and the 15-min row share one file
            # that takes the place of the level file.
            combined = "configs/resolution/timestep_15min_depot_b_charger_50kw.yaml"
            assert chain == [combined if c in levels else c for c in base["configs"]], name
            continue
        if name == "depot_b_check_timestep_15min_peak15":
            # D162 M7: the same combined file as depot_b_check_timestep_15min, plus the 15-minute peak measurement.
            combined = "configs/resolution/timestep_15min_peak15_depot_b_charger_50kw.yaml"
            assert chain == [combined if c in levels else c for c in base["configs"]], name
            continue
        if "_sens_fact_" in name and "_diesel_only_" not in name:
            # D162 M6: a factorial cell at Depot A is the base chain plus two or three existing sensitivity files
            # in the order WACC, vehicle prices, diesel path (tests/test_d162_review_variants.py checks the cells).
            extra = chain[len(base["configs"]) :]
            assert chain[: len(base["configs"])] == base["configs"] and 2 <= len(extra) <= 3, name
            assert all(c.startswith("configs/sensitivity/") for c in extra), name
            continue
        frame = next((f for f in FRAME_VARIANTS if name in (f, f"{f}_diesel_only")), None)
        if frame:
            # D115 (b): a country frame swaps a whole parameter layer, not one sensitivity. The base chain stays
            # in place and in order, the frame files sit between it, and the diesel counterpart (D54) is the frame
            # chain plus the one diesel-only file.
            frame_chain = variants[frame]["configs"]
            assert [c for c in frame_chain if c in base["configs"]] == base["configs"], name
            assert set(frame_chain) - set(base["configs"]) == set(FRAME_VARIANTS[frame]), name
            if name != frame:
                assert chain == frame_chain + ["configs/scenarios/diesel_only.yaml"], name
            assert variants[name].get("scenario") == base.get("scenario"), name
            continue
        if "_diesel_only_" in name and name.replace("_diesel_only_", "_") in variants:
            # v3.8 frozen pair, D121 (b), D122 (b): the diesel-only counterpart of a derived variant is
            # that variant's chain plus the one diesel-only file (like-for-like pair, D54).
            partner = variants[name.replace("_diesel_only_", "_")]
            assert chain == partner["configs"] + ["configs/scenarios/diesel_only.yaml"], name
            assert variants[name].get("scenario") == base.get("scenario"), name
            continue
        assert len(chain) == len(base["configs"]) + 1, name
        extra = [c for c in chain if c not in base["configs"]]
        assert len(extra) == 1, (name, extra)
        assert [c for c in chain if c != extra[0]] == base["configs"], name
        assert variants[name].get("scenario") == base.get("scenario"), name


def test_d49_variants_append_their_one_file_to_the_depot_a_base_chain():
    variants = _variants()
    base = variants["depot_a_base"]["configs"]
    for name, sens in D49_VARIANTS.items():
        assert variants[name]["configs"] == base + [sens], name


@pytest.mark.parametrize("name", sorted(D49_VARIANTS))
def test_the_sensitivity_file_wins_the_merge(name):
    variants = _variants()
    sens = _load(D49_VARIANTS[name])
    merged = _merged(variants[name]["configs"])
    for path, value in _leaves(sens):
        assert _get(merged, path) == value, (name, path)
    # Everything the sensitivity does not set is the base run's value.
    base = _merged(variants["depot_a_base"]["configs"])
    touched = {p for p, _ in _leaves(sens)}
    for path, value in _leaves(base):
        if not any(path[: len(t)] == t for t in touched):
            assert _get(merged, path) == value, (name, path)


@pytest.mark.parametrize("depot", DEPOTS)
def test_base_chain_carries_no_scenario_overrides(depot):
    """deep_merge replaces lists. With overrides in the base chain a sensitivity's own list
    would silently drop them, so the base chain must not carry any."""
    variants = _variants()
    # D69 (a): the Depot B base run carries the 50 kW level file, whose overrides a later list would
    # drop. scenario_builder._apply_charging_level refuses such a chain (D44 A5, tested in
    # test_d44_wiring), so only a charging level file may bring overrides into a base chain.
    chain = [c for c in variants[_base_run(depot)]["configs"] if not c.startswith("configs/charging_levels/")]
    assert "scenario_overrides" not in _merged(chain)


@pytest.mark.parametrize("name,level", [("depot_a_sens_c2_charge_22kw", None)])
def test_c2_charge_variants_combine_on_the_base_chain(name, level):
    variants = _variants()
    chain = variants[name]["configs"]
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain])
    assert cfg.scenario_overrides == _load(D49_VARIANTS[name])["scenario_overrides"]
    assert cfg.depot_charging_level_kw == level
    assert cfg.fleet_replacement.diesel_opex_in_objective is True


def test_d15_is_retired():
    variants = _variants()
    assert "depot_a_run_d15" not in variants
    assert not (REPO / "configs/d15.yaml").exists()
    for name, spec in variants.items():
        assert all(Path(c).name != "d15.yaml" for c in spec["configs"]), name


def test_d51_c2_charge_high_is_the_150kw_charging_level():
    """D51 (a): the C2 charge variant at 150 kW merged to the same configuration as the 150 kW
    charging level, so it is gone and the 150 kW statement is read from depot_a_charger_150kw."""
    variants = _variants()
    assert "depot_a_run_c2charge_high" not in variants
    assert not any("c2_charge_high" in c for spec in variants.values() for c in spec["configs"])
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in variants["depot_a_charger_150kw"]["configs"]])
    assert cfg.depot_charging_level_kw == 150
