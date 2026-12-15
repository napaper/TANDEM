"""The run manifest against docs/manifest.schema.json.

Covers the schema layer written by tandem.plan.manifest (main.py at run time) and by
scripts/backfill_manifest.py (after the fact), including the VM case: no .git, the
commit comes from the .git_commit stamp that `make sync-up` writes, and since D52 the model
version from the .model_version stamp next to it (tests/test_d52_naming_and_version.py covers
the version resolution and the start gate).

Everything runs on synthetic folders under tmp_path. No real run folder is read or
written, and no vehicle-level data is involved.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tandem.plan import manifest as mf

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = mf.load_schema(ROOT / "docs" / "manifest.schema.json")
STAGES = [2025, 2030]
LOG_LINES = [
    "{d} 10:00:00  INFO      depot   Horizon 1 of 1 - Optimization problem built; starting optimization with gurobi",
    "{d} 10:00:{s:02d}  INFO      depot   Scenario finished - runtime {s}.00s",
]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def no_git(monkeypatch, tmp_path):
    """Stop git from finding any repository above tmp_path, as on the VM."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return tmp_path


def _stage(year, status="successful", **over):
    s = {
        "stage_year": year,
        "status": status,
        "npv": -100.0 * (year - 2020),
        "npv_discounted": -90.0 * (year - 2020),
        "capex_prj": 60.0,
        "capex_prj_depot": 40.0,
        "capex_prj_fleet": 20.0,
        "co2_sim_kg": 1000.0,
        "co2_prj_kg": 10000.0,
        "prj_duration_years": 5,
        "fleet_size": 4,
        "fleet_electrified": 1,
    }
    s.update(over)
    return s


def _write_logs(run_dir, years=STAGES):
    for i, y in enumerate(years):
        d = run_dir / "revoletion" / f"260930_10000{i}_scenario_stage_{y}"
        d.mkdir(parents=True)
        text = "\n".join(line.format(d="2026-09-30", s=10 + i) for line in LOG_LINES)
        (d / f"{d.name}_log.log").write_text(text + "\n", encoding="utf-8")


def _fake_config():
    return SimpleNamespace(
        stages=STAGES,
        stage_duration_years=5,
        wacc=0.035,
        demand_base_num_vehicles=4,
        demand_annual_growth_rate=0.0,
        fleet_replacement=SimpleNamespace(pathway_type="forced", icet_max_age_years=7.7, bet_max_age_years=None),
        tech_costs={},
        emissions_base_limit_kg=None,
        emissions_final_limit_kg=None,
    )


def _vm_tree(root, stamp="d4c8304", version="v1.0"):
    """A repo copy as sync-up leaves it on the VM: code, configs, the stamps, no .git."""
    (root / ".git_commit").write_text(stamp + "\n", encoding="utf-8")
    if version is not None:
        (root / ".model_version").write_text(version + "\n", encoding="utf-8")
    cfg = root / "configs"
    cfg.mkdir()
    (cfg / "base.yaml").write_text("wacc: 0.035\n", encoding="utf-8")
    (cfg / "depot_a.yaml").write_text("fleet: 4\n", encoding="utf-8")
    scen = root / "data" / "depot_a" / "scenarios"
    scen.mkdir(parents=True)
    (scen / "base.csv").write_text("block,key,x\n", encoding="utf-8")
    return [cfg / "base.yaml", cfg / "depot_a.yaml"], scen / "base.csv"


# --- git SHA -----------------------------------------------------------------------


class TestGitShaOnTheVm:
    def test_stamp_is_used_without_git(self, no_git):
        (no_git / ".git_commit").write_text("d4c8304\n", encoding="utf-8")
        assert mf.resolve_git_sha(no_git) == "d4c8304"

    def test_dirty_marker_survives(self, no_git):
        (no_git / ".git_commit").write_text("d4c8304-dirty\n", encoding="utf-8")
        assert mf.resolve_git_sha(no_git) == "d4c8304-dirty"
        info = mf.get_git_info(no_git)
        assert info["commit"] == "d4c8304" and info["dirty"] is True
        assert info["source"] == ".git_commit"

    @pytest.mark.parametrize("content", [None, "", "unknown\n"])
    def test_no_usable_stamp_gives_none_not_a_value(self, no_git, content):
        if content is not None:
            (no_git / ".git_commit").write_text(content, encoding="utf-8")
        assert mf.resolve_git_sha(no_git) is None
        assert mf.get_git_info(no_git)["commit"] is None

    def test_run_variant_uses_the_same_resolution(self, no_git, monkeypatch):
        rv = _load_script("run_variant")
        (no_git / ".git_commit").write_text("abc1234\n", encoding="utf-8")
        monkeypatch.setattr(rv, "ROOT", no_git)
        assert rv.git_commit() == "abc1234"
        (no_git / ".git_commit").unlink()
        assert rv.git_commit() == "unknown"


class TestRunId:
    def test_format_matches_run_md(self):
        assert mf.build_run_id("depot_a_base", "v1.0", "2026-10-19") == "2026-10-19_depot_a_base_v1.0"

    def test_dated_name_is_not_dated_twice(self):
        assert mf.build_run_id("2026-01-07_base_x", "v1.0", "2026-09-02") == "2026-01-07_base_x_v1.0"

    def test_missing_version_is_visible(self):
        assert mf.build_run_id("depot_a_base", None, "2026-09-02").endswith("_untagged_unknown")

    def test_d52_ids_match_and_everything_else_fails(self):
        """D52 replaces the SHA at the end of the ID (D36 a1) by the version tag. Underscores
        in the case part stay allowed. Pre-D52 IDs, -dirty and untagged IDs do not match."""
        props = {"properties": SCHEMA["properties"]}
        for good in (
            "2026-10-19_depot_a_base_v1.0",
            "2026-10-19_depot_b_sens_c2_charge_22kw_v1.0",
            "2026-11-02_depot_a_check_timestep_15min_v12.3",
        ):
            assert not [e for e in mf.validate_manifest({"run_id": good}, props) if "run_id" in e], good
        for bad in (
            "2026-09-30_depot_a_run_base_80d9608",
            "2026-10-05_depot_a_run_base_6fda05d-dirty",
            "2026-10-19_depot_a_base_untagged_abc1234",
            "2026-10-19_depot_a_base_v1.0-dirty",
        ):
            assert any("run_id" in e for e in mf.validate_manifest({"run_id": bad}, props)), bad


def test_config_hash_is_content_only_and_order_sensitive(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("x: 1\n", encoding="utf-8")
    b.write_text("y: 2\n", encoding="utf-8")
    elsewhere = tmp_path / "copy"
    elsewhere.mkdir()
    (elsewhere / "renamed.yaml").write_bytes(a.read_bytes())
    assert mf.config_stack_hash([a, b]) == mf.config_stack_hash([elsewhere / "renamed.yaml", b])
    assert mf.config_stack_hash([a, b]) != mf.config_stack_hash([b, a])


# --- KPIs ----------------------------------------------------------------------------


class TestKpis:
    def test_totals_are_sums_of_the_stage_fields(self):
        stages = {"2025": _stage(2025), "2030": _stage(2030)}
        k = mf.kpis_from_stage_results(stages)
        assert k["npv_total_discounted_eur"] == pytest.approx(-90 * 5 - 90 * 10)
        assert k["capex_prj_depot_sum_eur"] == pytest.approx(80.0)
        assert k["co2_sim_t"] == pytest.approx(2.0)
        assert k["co2_project_t"] == pytest.approx(20.0)
        assert k["per_stage"]["2030"]["npv_stage_eur"] == pytest.approx(-1000.0)
        assert k["per_stage"]["2030"]["npv_discounted_eur"] == pytest.approx(-900.0)

    def test_nothing_is_invented(self):
        k = mf.kpis_from_stage_results({"2025": _stage(2025)})
        for absent in (
            "npc_eur",
            "npc_delta_vs_icet_eur",
            "capex_pv_eur",
            "peak_load_kw",
            "grid_connection_kw",
            "annual_energy_mwh",
            "pv_self_supply_share",
            "co2_reduction_t",
        ):
            assert absent not in k

    def test_total_is_dropped_when_a_stage_lacks_it(self):
        k = mf.kpis_from_stage_results({"2025": _stage(2025), "2030": _stage(2030, "infeasible", npv_discounted=None)})
        assert "npv_total_discounted_eur" not in k

    def test_normalised_per_vehicle_and_empty_per_vkm(self):
        n = mf.normalised_from_stage_results({"2025": _stage(2025), "2030": _stage(2030)})
        assert n["vehicle_count"] == 4
        assert n["per_vehicle"]["capex_prj_depot_sum_eur_per_vehicle"] == pytest.approx(20.0)
        assert n["per_vkm"] == {}
        assert "TODO(param)" in n["per_vkm_missing"]

    def test_per_vkm_only_from_a_given_aggregate(self):
        n = mf.normalised_from_stage_results({"2025": _stage(2025)}, annual_fleet_vkm=1000.0)
        assert n["vkm_total"] == pytest.approx(5000.0)
        assert n["per_vkm"]["co2_project_t_per_vkm"] == pytest.approx(10.0 / 5000.0)

    def test_no_per_vehicle_when_the_fleet_size_changes(self):
        n = mf.normalised_from_stage_results({"2025": _stage(2025), "2030": _stage(2030, fleet_size=5)})
        assert n["per_vehicle"] == {} and "per_vehicle_missing" in n


# --- Generated manifest against the schema ----------------------------------------


def _generate(root, run_name="depot_a_base", run_id=None):
    configs, scenario = _vm_tree(root)
    out = root / "runs" / run_name
    out.mkdir(parents=True)
    gen = mf.ManifestGenerator(
        run_name=run_name,
        run_type="base",
        config_path=configs,
        scenario_path=scenario,
        output_dir=out,
        command="test",
        run_id=run_id,
        repo_root=root,
    )
    manifest = gen.generate(_fake_config())
    return gen, gen.save(manifest), out


class TestGeneratedManifestOnTheVm:
    def test_running_manifest_lacks_only_the_solver(self, no_git):
        _, path, _ = _generate(no_git)
        m = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert m["status"] == "running"
        assert m["git_sha"] == "d4c8304"
        assert m["git"]["commit"] == "d4c8304"
        assert m["depot"] == "depot_a"
        assert m["config_path"] == "configs/base.yaml, configs/depot_a.yaml"
        errors = mf.validate_manifest(m, SCHEMA)
        assert len(errors) == 1 and "solver" in errors[0]

    def test_finalized_manifest_is_schema_valid(self, no_git):
        gen, path, out = _generate(no_git)
        _write_logs(out)
        stages = {2025: _stage(2025), 2030: _stage(2030)}
        m = gen.finalize(
            path, {"stage_results": stages, "total_npv": -1350.0}, {"status": "completed", "stages_completed": 2}
        )
        assert mf.validate_manifest(m, SCHEMA) == []
        assert m["run_id"].endswith("_depot_a_base_v1.0")
        assert m["model_version"] == "v1.0"
        assert m["status"] == "done"
        assert m["solver"] == "gurobi"
        assert m["runtime_source"] == "measured_wall_clock" and m["runtime_s"] >= 0
        assert set(m["normalised"]) >= {"per_vehicle", "per_vkm"}
        # Legacy blocks still there for main.py and the dashboard.
        on_disk = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert on_disk["results"]["status"] == "completed"
        assert on_disk["parameters"]["stages"] == STAGES
        assert "run" in on_disk and "environment" in on_disk

    def test_caller_run_id_is_kept_verbatim(self, no_git):
        _, path, _ = _generate(no_git, run_id="2026-10-19_depot_a_base_v1.0")
        m = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert m["run_id"] == "2026-10-19_depot_a_base_v1.0"

    def test_infeasible_run_is_failed(self, no_git):
        gen, path, out = _generate(no_git)
        _write_logs(out, [2025])
        m = gen.finalize(
            path,
            {"error": "infeasible_stage", "completed_stages": {2025: _stage(2025, "infeasible")}},
            {"status": "failed"},
        )
        assert m["status"] == "failed"
        assert mf.validate_manifest(m, SCHEMA) == []

    def test_set_status_overrides(self, no_git):
        _, path, _ = _generate(no_git)
        mf.set_status(path, "failed", "FEHLER (exit 1)")
        m = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert m["status"] == "failed" and m["status_reason"] == "FEHLER (exit 1)"


class TestMinimalValidator:
    def test_catches_enum_type_and_missing_required(self):
        bad = {
            "run_id": "2026-10-03_depot_a_base_d4c8304",
            "git_sha": "d4c8304",
            "config_hash": "x",
            "started": "2026-10-03T10:00:00",
            "status": "completed",
            "runtime_s": "fast",
        }
        errors = mf._minimal_errors(bad, SCHEMA, "manifest")
        joined = "\n".join(errors)
        assert "'solver'" in joined
        assert "status" in joined and "completed" in joined
        assert "runtime_s" in joined
        assert "time zone" in joined

    def test_normalised_requires_both_blocks(self):
        errors = mf._minimal_errors(
            {"normalised": {"per_vehicle": {}}}, {"properties": SCHEMA["properties"]}, "manifest"
        )
        assert any("per_vkm" in e for e in errors)


# --- Backfill ------------------------------------------------------------------------

RUN_MD = """# {run_id}

- **Variante:** `depot_a_base`
- **Status:** fertig
- **Datum:** 2026-09-30 20:26
- **Modellversion:** `v1.0`
- **git-Commit:** `80d9608`
- **VM:** compute-vm

Text.

## Configs, wie gefahren

Kopien liegen in `config_snapshot/`.

- `configs/base.yaml`
- `configs/depots/depot_a.yaml`

## Eingangsdaten

- `data/processed/inputs/depot_a/scenarios/base_180d.csv`
  - SHA-256 `00`

## Parameter-Schnappschuss: alles, was nicht voll belegt ist

Keine offenen Positionen.
"""


def _old_run(tmp_path, run_id="2026-09-30_depot_a_base_v1.0"):
    run = tmp_path / "runs" / "depot_a_base"
    snap = run / "config_snapshot"
    snap.mkdir(parents=True)
    (snap / "base.yaml").write_text("wacc: 0.035\n", encoding="utf-8")
    (snap / "depot_a.yaml").write_text("fleet: 4\n", encoding="utf-8")
    (run / "RUN.md").write_text(RUN_MD.format(run_id=run_id), encoding="utf-8")
    (run / "multi_stage_results.json").write_text(
        json.dumps({"2025": _stage(2025), "2030": _stage(2030)}), encoding="utf-8"
    )
    old = {
        "run": {"name": "depot_a_base_201903", "timestamp": "2026-09-30T18:19:03+00:00"},
        "git": {"commit": None},
        "environment": {"gurobi": "13.0.3"},
        "parameters": {"stages": STAGES},
        "results": {"status": "completed", "total_npv": -1350.0},
    }
    (run / "manifest.yaml").write_text(yaml.dump(old), encoding="utf-8")
    _write_logs(run)
    return run


class TestBackfill:
    def test_backfilled_manifest_is_schema_valid(self, tmp_path):
        bf = _load_script("backfill_manifest")
        run = _old_run(tmp_path)
        m, gaps = bf.build(run)
        assert mf.validate_manifest(m, SCHEMA) == []
        assert m["git_sha"] == "80d9608"
        assert m["model_version"] == "v1.0"
        assert m["config_hash"] == mf.config_stack_hash(
            [run / "config_snapshot" / "base.yaml", run / "config_snapshot" / "depot_a.yaml"]
        )
        assert m["solver"] == "gurobi" and m["solver_version"] == "13.0.3"
        assert m["runtime_source"] == "derived_stage_log_span" and m["runtime_s"] == 11.0
        assert m["started"] == "2026-09-30T18:19:03+00:00"
        assert m["status"] == "done"
        assert m["results"]["total_npv"] == -1350.0  # legacy block untouched
        assert any("per_vkm" in g for g in gaps)

    def test_dry_run_writes_nothing_and_write_keeps_a_backup(self, tmp_path):
        bf = _load_script("backfill_manifest")
        run = _old_run(tmp_path)
        before = (run / "manifest.yaml").read_bytes()
        assert bf.main([str(run)]) == 0
        assert (run / "manifest.yaml").read_bytes() == before
        assert not (run / "manifest.pre_backfill.yaml").exists()
        assert bf.main([str(run), "--write"]) == 0
        assert (run / "manifest.pre_backfill.yaml").read_bytes() == before
        written = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))
        assert mf.validate_manifest(written, SCHEMA) == []

    def test_missing_snapshot_leaves_config_hash_out(self, tmp_path):
        bf = _load_script("backfill_manifest")
        run = _old_run(tmp_path)
        (run / "config_snapshot" / "depot_a.yaml").unlink()
        m, gaps = bf.build(run)
        assert "config_hash" not in m
        assert any(g.startswith("config_hash") for g in gaps)
        assert bf.main([str(run)]) == 1  # reported as schema-invalid


def test_backfill_reports_a_pre_d52_run_id_as_invalid(tmp_path):
    """Run folders from before D52 keep their names and IDs. Against the current schema their
    run ID no longer matches, which the backfill reports instead of rewriting the ID."""
    bf = _load_script("backfill_manifest")
    run = _old_run(tmp_path, run_id="2026-09-30_depot_a_run_base_80d9608")
    m, _ = bf.build(run)
    assert m["run_id"] == "2026-09-30_depot_a_run_base_80d9608"
    errors = mf.validate_manifest(m, SCHEMA)
    assert len(errors) == 1 and "run_id" in errors[0]
