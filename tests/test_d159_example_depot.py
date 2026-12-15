"""D159, decided 2026-11-17: a synthetic example depot an external user runs with one command.

1. examples/make_example_depot.py is deterministic and the tracked files under examples/example_depot/
   are exactly its output (no hand edits, no real data).
2. The variants example_base and example_diesel_only resolve and nothing blocks them
   (scripts/check_runnable.py: config chain, template, input files, fleet size).
3. They are illustrative: they start without a version tag, their run ID never passes the manifest
   schema, so no example number can be cited as a paper result (project rule 1, D52).
4. revoletion.solver is an opt-in solver choice for the REVOL-E-TION subprocess. Default: no flag,
   REVOL-E-TION's own default (Gurobi), so the paper runs are unchanged. The example uses HiGHS.
5. (slow) One stage of the example solves with HiGHS.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from tandem.plan import manifest as mf

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "example_depot"
SCHEMA = mf.load_schema(ROOT / "docs" / "manifest.schema.json")
EXAMPLE_VARIANTS = ("example_base", "example_diesel_only")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses of the loaded module look their module up here
    spec.loader.exec_module(module)
    return module


def _generator():
    return _load(ROOT / "examples" / "make_example_depot.py", "make_example_depot")


def _run_variant():
    return _load(ROOT / "scripts" / "run_variant.py", "run_variant_d159")


# --- 1. Generator -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """One run of the generator (raw telematics, stage 1, stage 3, about 25 s), shared by the tests below."""
    out = tmp_path_factory.mktemp("example")
    _generator().write_example(out)
    return out


def test_generator_is_deterministic_and_matches_the_tracked_files(generated):
    # the tracked files come from an earlier run, so equality also shows that the generator is deterministic
    for name in _generator().generated_names():
        assert (generated / name).read_bytes() == (EXAMPLE / name).read_bytes(), (
            f"{name} drifted from the generator, rerun it"
        )


def test_the_fleet_has_three_duty_classes_and_works_on_weekdays_only(generated):
    trips = pd.read_csv(generated / "trips.csv")
    assert sorted(trips["vehicle_id"].unique()) == [1, 2, 3, 4, 5, 6]
    starts = pd.to_datetime(trips["start_time"], utc=True).dt.tz_convert("Europe/Berlin")
    assert starts.dt.day_of_week.max() <= 4
    days = trips.assign(day=starts.dt.date).groupby(["vehicle_id", "day"])["distance_km"].sum()
    mean_km = days.groupby("vehicle_id").mean()
    assert mean_km.loc[[1, 2]].max() < mean_km.loc[[3, 4]].min() < mean_km.loc[[3, 4]].max() < mean_km.loc[[5, 6]].min()


def test_the_example_starts_from_raw_telematics(generated):
    """D186: trips.csv is the output of stage 1 and stage 3 on raw/telematics.csv.xz, the energy comes from the
    longitudinal model, not from a fixed kWh/km."""
    from tandem.prepare import telematics as tm

    raw = tm.read_raw(generated / "raw" / "telematics.csv.xz")
    assert sorted(raw["vehicle_id"].unique(), key=int) == [str(i) for i in range(1, 7)]
    assert raw["t_s"].groupby(raw["vehicle_id"]).diff().median() == 1.0
    trips = pd.read_csv(generated / "trips.csv")
    assert trips["energy_consumption_kwh_cleaned"].notna().all()
    rate = trips["energy_consumption_kwh_cleaned"] / trips["distance_km"]
    assert rate.nunique() > len(trips) // 2  # per-trip model values, not one constant
    assert 0.9 < trips["energy_consumption_kwh_cleaned"].sum() / trips["distance_km"].sum() < 1.4
    assert trips["home_base"].sum() > 0 and trips["rest_area"].sum() > 0 and trips["industrial_area"].sum() > 0


def test_the_log_covers_exactly_the_template_period(tmp_path):
    gen = _generator()
    start, days = gen.period_from_template(gen.read_template())
    log = pd.read_csv(EXAMPLE / "timeseries" / "bev_log.csv", header=[0, 1], index_col=0)
    assert len(log) == days * 96
    assert pd.Timestamp(log.index[0]) == start
    assert sorted({c[0] for c in log.columns}) == [f"bev{i}" for i in range(6)]


def test_the_example_folder_stays_small():
    total = sum(p.stat().st_size for p in EXAMPLE.rglob("*") if p.is_file())
    assert total < 5 * 1024 * 1024, total


# --- 2. Config resolves -------------------------------------------------------------------------


@pytest.mark.parametrize("variant", EXAMPLE_VARIANTS)
def test_example_variant_is_runnable(variant):
    spec = _run_variant().VARIANTS[variant]
    check = _load(ROOT / "scripts" / "check_runnable.py", "check_runnable_d159")
    assert check.blockers(spec["configs"], ROOT / spec["scenario"]) == []


def test_the_example_chain_selects_highs_and_the_depot_values():
    from tandem.plan.config_loader import MultiStageConfig

    spec = _run_variant().VARIANTS["example_base"]
    cfg = MultiStageConfig.from_yaml_chain([str(ROOT / c) for c in spec["configs"]])
    assert cfg.revoletion_solver == "highs"
    assert cfg.demand_base_num_vehicles == 6


def test_diesel_only_is_the_base_chain_plus_the_d54_file():
    variants = _run_variant().VARIANTS
    assert variants["example_diesel_only"]["configs"] == (
        variants["example_base"]["configs"] + ["configs/scenarios/diesel_only.yaml"]
    )
    assert variants["example_diesel_only"]["scenario"] == variants["example_base"]["scenario"]


# --- 3. Illustrative, never citable -------------------------------------------------------------


def test_only_the_example_variants_are_illustrative():
    variants = _run_variant().VARIANTS
    flagged = {n for n, s in variants.items() if s.get("illustrative")}
    assert flagged == set(EXAMPLE_VARIANTS)


@pytest.mark.parametrize("version", [None, "v9.9"])
def test_illustrative_run_id_never_matches_the_schema(version):
    rv = _run_variant()
    prov = mf.RunProvenance(git_sha="0123456789abcdef0123456789abcdef01234567", model_version=version)
    run_id = rv.run_id_for("example_base", prov, "2026-11-17")
    assert run_id == "2026-11-17_example_base_illustrative_0123456"
    assert not re.fullmatch(SCHEMA["properties"]["run_id"]["pattern"], run_id)
    # a paper variant keeps the D52 ID
    assert rv.run_id_for("depot_a_base", prov, "2026-11-17") == mf.build_run_id(
        "depot_a_base", version, "2026-11-17", git_sha=prov.git_sha
    )


def test_illustrative_variant_prepares_without_a_tag(tmp_path, monkeypatch):
    rv = _run_variant()

    def refuse(*_, allow_untagged=False, **__):
        if not allow_untagged:
            raise mf.UntaggedRunError("no tag")
        return mf.RunProvenance(git_sha="abcdef0123456789", model_version=None)

    monkeypatch.setattr(rv, "resolve_run_provenance", refuse)
    monkeypatch.setattr(rv, "RUNS", tmp_path)
    folder, run_id, _ = rv.prepare("example_base")
    assert run_id.endswith("_example_base_illustrative_abcdef0")
    text = (folder / "RUN.md").read_text(encoding="utf-8")
    assert "synthetic" in text and "not citable" in text
    # a paper variant is still refused on the same tree
    with pytest.raises(SystemExit, match="refusing to start a run"):
        rv.prepare("depot_a_base")


# --- 4. Solver option ---------------------------------------------------------------------------


def _chain(tmp_path, override=None):
    from tandem.plan.config_loader import MultiStageConfig

    paths = [str(ROOT / "configs/base.yaml"), str(ROOT / "configs/depots/depot_a.yaml")]
    if override is not None:
        extra = tmp_path / "override.yaml"
        extra.write_text(yaml.safe_dump(override), encoding="utf-8")
        paths.append(str(extra))
    return MultiStageConfig.from_yaml_chain(paths)


def test_solver_default_is_unset(tmp_path):
    assert _chain(tmp_path).revoletion_solver is None


@pytest.mark.parametrize("solver", ["highs", "cbc", "gurobi"])
def test_solver_can_be_chosen(tmp_path, solver):
    assert _chain(tmp_path, {"revoletion": {"solver": solver}}).revoletion_solver == solver


@pytest.mark.parametrize("value", ["HiGHS-x", 1, True, "glpk"])
def test_unknown_solver_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="revoletion.solver"):
        _chain(tmp_path, {"revoletion": {"solver": value}})


def _stub(tmp_path, monkeypatch, solver):
    from tandem.plan import sequential_optimizer as so
    from tandem.plan.results_parser import ResultsParser

    opt = object.__new__(so.SequentialStageOptimizer)
    opt.config = SimpleNamespace(revoletion_debugmode=False, revoletion_keep_lp_dump=False, revoletion_solver=solver)
    opt.output_dir = tmp_path / "run"
    opt.revoletion_output_dir = opt.output_dir / "revoletion"
    opt.revoletion_output_dir.mkdir(parents=True)
    opt.results_parser = object.__new__(ResultsParser)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        (opt.revoletion_output_dir / "261117_100000_scenario_stage_2025").mkdir()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(so.subprocess, "run", fake_run)
    scenario = tmp_path / "scenario_stage_2025.csv"
    scenario.write_text("block,key,x\n", encoding="utf-8")
    return opt, calls, scenario


def test_unset_solver_leaves_the_command_line_unchanged(tmp_path, monkeypatch):
    opt, calls, scenario = _stub(tmp_path, monkeypatch, None)
    opt._run_revoletion(scenario, 2025)
    assert "--solver" not in calls[0]
    assert calls[0][-2:] == ["--largescalemode", "True"]


def test_chosen_solver_is_passed_to_revoletion(tmp_path, monkeypatch):
    opt, calls, scenario = _stub(tmp_path, monkeypatch, "highs")
    opt._run_revoletion(scenario, 2025)
    assert calls[0][-4:] == ["--largescalemode", "True", "--solver", "highs"]


# --- 5. One stage solves with HiGHS (slow) ------------------------------------------------------


def _highs_available() -> bool:
    try:
        import highspy  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.slow
@pytest.mark.skipif(not _highs_available(), reason="highspy not installed")
def test_first_stage_of_the_example_solves_with_highs(tmp_path):
    spec = _run_variant().VARIANTS["example_base"]
    one_stage = tmp_path / "one_stage.yaml"
    one_stage.write_text(yaml.safe_dump({"stages": {"years": [2025], "duration_years": 5}}), encoding="utf-8")
    out = tmp_path / "run"
    cmd = [
        sys.executable,
        "-m",
        "tandem.plan.main",
        "-c",
        *[str(ROOT / c) for c in spec["configs"]],
        str(one_stage),
        "-s",
        str(ROOT / spec["scenario"]),
        "--output",
        str(out),
        "--name",
        "example_test",
    ]
    # main prints emoji, a piped stdout on Windows is cp1252 without these (the quickstart scripts set them too)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, env=env
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    stages = yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))
    assert stages["status"] == "done"
    assert str(stages.get("solver", "")).lower() == "highs"
