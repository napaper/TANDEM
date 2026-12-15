"""D66 / D87: provenance of a timing DP run (project rule 1, D52), no telematics copy, Markov sample
settings (pending D90) and the solver thread bound. No solver: every folder is synthetic under tmp_path,
the VM case (no .git, the .git_commit and .model_version stamps of `make sync-up`) as in
tests/test_manifest_schema.py."""

import os
import re
from pathlib import Path

import pytest
import yaml

from tests.test_manifest_schema import _stage, _vm_tree, _write_logs
from tandem.plan import manifest as mf
from tandem.plan.timing import provenance as pv
from tandem.plan.timing import run as cli
from tandem.plan.timing.stage_eval import THREADS_ENV, link_timeseries, stage_dirs, timeseries_source, unlink_timeseries

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = mf.load_schema(ROOT / "docs" / "manifest.schema.json")
RUN_ID_PATTERN = SCHEMA["properties"]["run_id"]["pattern"]


@pytest.fixture
def no_git(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return tmp_path


# --- run ID -----------------------------------------------------------------------------------


def test_run_id_format_and_schema_pattern():
    prov = mf.RunProvenance(git_sha="a" * 40, model_version="v3.5")
    rid = pv.build_timing_run_id(pv.run_name("depot_a", "A", "quantile2", False), prov, date="2026-11-02")
    assert rid == "2026-11-02_depot_a_adp_a_quantile2_v3.5"
    assert re.search(RUN_ID_PATTERN, rid)
    assert pv.run_name("depot_a", "B", "per_truck", False) == "depot_a_adp_b_per_truck"
    assert pv.run_name("depot_a", "B", "quantile2", True) == "depot_a_adp_b_c3_quantile2"
    assert pv.run_name("depot_a", "A", "quantile2", True) == "depot_a_adp_a_quantile2"  # C3 always binds in A
    untagged = pv.build_timing_run_id(
        "depot_a_adp_a_quantile2", mf.RunProvenance(git_sha="b" * 40 + "-dirty", model_version=None), date="2026-11-02"
    )
    assert untagged.endswith("_untagged_bbbbbbb-dirty")
    assert not re.search(RUN_ID_PATTERN, untagged)


# --- start gate -------------------------------------------------------------------------------


def test_gate_passes_a_clean_stamped_vm_copy(no_git):
    _vm_tree(no_git, stamp="d4c8304", version="v3.5")
    prov = pv.gate(no_git)
    assert prov.git_sha == "d4c8304" and prov.model_version == "v3.5"


@pytest.mark.parametrize("stamp,version", [("d4c8304-dirty", "v3.5"), ("d4c8304", None)])
def test_gate_refuses_dirty_or_unversioned(no_git, stamp, version):
    _vm_tree(no_git, stamp=stamp, version=version)
    with pytest.raises(pv.GateRefused, match="refusing to start"):
        pv.gate(no_git)
    prov = pv.gate(no_git, allow_untagged=True)
    assert prov.model_version is None


def test_cli_refuses_before_any_folder_is_written(no_git, monkeypatch):
    configs, scenario = _vm_tree(no_git, stamp="d4c8304-dirty", version="v3.5")
    monkeypatch.setattr(cli, "REPO", no_git)
    monkeypatch.setattr(cli, "depot_chain", lambda depot: (configs, scenario, "depot_a_base"))
    out = no_git / "runs" / "x"
    with pytest.raises(SystemExit, match="refusing"):
        cli.main(["--depot", "depot_a", "--space", "A", "--bands", "quantile2", "--out", str(out)])
    assert not out.exists()


def test_out_folder_rules(tmp_path):
    prov = mf.RunProvenance(git_sha="d4c8304", model_version="v3.5")
    assert pv.check_out_folder(tmp_path / "new", False, prov) is None
    out = tmp_path / "run"
    out.mkdir()
    mf._dump(
        {"run_id": "2026-11-02_depot_a_adp_a_quantile2_v3.5", "git_sha": "d4c8304", "status": "running"},
        out / pv.MANIFEST_FILE,
    )
    with pytest.raises(pv.GateRefused, match="--resume"):
        pv.check_out_folder(out, False, prov)
    assert pv.check_out_folder(out, True, prov) == "2026-11-02_depot_a_adp_a_quantile2_v3.5"
    with pytest.raises(pv.GateRefused, match="other commit"):
        pv.check_out_folder(out, True, mf.RunProvenance(git_sha="e5e5e5e", model_version="v3.5"))
    mf.set_status(out / pv.MANIFEST_FILE, "done")
    with pytest.raises(pv.GateRefused, match="finished"):
        pv.check_out_folder(out, True, prov)


# --- manifest and RUN.md ----------------------------------------------------------------------


def _head():
    return {
        "run_name": "depot_a_adp_a_quantile2",
        "depot": "depot_a",
        "base_variant": "depot_a_base",
        "space": "A",
        "bands": "quantile2",
        "c3_floor_in_b": None,
        "tie_break": "annual_km_desc",
        "workers": 4,
        "threads_per_lp": 4,
        "markov": {"extra_states_per_stage": 2},
        "years": [2025, 2030],
        "plan": {"states_per_stage": [3, 1], "lp_states": 4},
    }


def _manifest(root):
    configs, _ = _vm_tree(root, version="v3.5")
    scen = root / "data" / "processed" / "inputs" / "depot_a" / "scenarios" / "base_180d.csv"
    scen.parent.mkdir(parents=True)
    scen.write_text("block,key,x\n", encoding="utf-8")
    out = root / "runs" / "depot_a_adp_a_quantile2"
    out.mkdir(parents=True)
    prov = pv.gate(root)
    rid = pv.build_timing_run_id("depot_a_adp_a_quantile2", prov, date="2026-11-02")
    return pv.TimingManifest(out, root, rid, prov, "depot_a_adp_a_quantile2", configs, scen, "cmd", _head()), out


def test_running_manifest_lacks_only_the_solver(no_git):
    man, out = _manifest(no_git)
    m = man.write(pv.STATUS_RUNNING)
    assert m["solve_mode"] == "timing_dp" and m["status"] == "running"
    errors = mf.validate_manifest(m, SCHEMA)
    assert len(errors) == 1 and "solver" in errors[0]


def test_finished_manifest_is_schema_valid_with_policy_kpis(no_git):
    import json

    man, out = _manifest(no_git)
    _write_logs(out / "reference_chain")
    stages = {"2025": _stage(2025, npv_discounted_tco=-500.0), "2030": _stage(2030, npv_discounted_tco=-700.0)}
    (out / "policy_chain").mkdir()
    (out / "policy_chain" / "multi_stage_results.json").write_text(json.dumps(stages), encoding="utf-8")
    result = {
        "recomputation": {"dp_value": 1150.0, "recomputed_value": 1200.0, "gap": 50.0},
        "reference_chain": {"tco_eur": -1250.0},
        "policy_chain": {"tco_eur": -1200.0, "tco_vintage_eur": -1210.0},
        "markov_check": {"verdict": "below both thresholds"},
        "policy_by_truck": {"bev1": 2025},
    }
    m = man.write(pv.STATUS_DONE, result=result)
    assert mf.validate_manifest(m, SCHEMA) == []
    assert m["run_id"] == "2026-11-02_depot_a_adp_a_quantile2_v3.5"
    assert m["model_version"] == "v3.5" and m["git_sha"] == "d4c8304" and m["depot"] == "depot_a"
    assert m["solver"] == "gurobi"
    assert m["kpis"]["npv_total_discounted_tco_eur"] == pytest.approx(-1200.0)
    assert m["timing_dp"]["policy_tco_eur"] == -1200.0 and m["timing_dp"]["recomputation_gap_eur"] == 50.0
    on_disk = yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))
    assert on_disk["timing_dp"]["markov_verdict"] == "below both thresholds"


def test_existing_manifest_schema_stays_backwards_compatible():
    enum = SCHEMA["properties"]["solve_mode"]["enum"]
    assert {"global_optimum", "rolling_horizon", "timing_dp"} <= set(enum)
    assert SCHEMA["required"] == ["run_id", "git_sha", "config_hash", "solver", "started", "status"]


def test_run_md_names_id_commit_version_and_inputs(no_git):
    man, out = _manifest(no_git)
    path = pv.write_run_md(
        out,
        man.run_id,
        man.prov,
        "running",
        "compute-vm",
        _head(),
        man.configs,
        man.scenario,
        no_git,
        cli.run_variant_module(),
        "python -m tandem.plan.timing.run x",
    )
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"# {man.run_id}\n")
    for needle in ("`v3.5`", "`d4c8304`", "compute-vm", "D90 pending", "SHA-256", "**Status:** running"):
        assert needle in text


# --- no telematics copy -----------------------------------------------------------------------


def _depot(tmp_path):
    ts = tmp_path / "data" / "depot" / "timeseries"
    ts.mkdir(parents=True)
    (ts / "bev_log.csv").write_text("synthetic,not telematics\n", encoding="utf-8")
    scen = tmp_path / "data" / "depot" / "scenarios" / "base.csv"
    scen.parent.mkdir(parents=True)
    scen.write_text("block,key,x\n", encoding="utf-8")
    return scen, ts


def test_timeseries_is_linked_not_copied_and_unlink_keeps_the_data(tmp_path):
    scen, ts = _depot(tmp_path)
    work = tmp_path / "run" / "work"
    link = link_timeseries(scen, work)
    assert os.path.realpath(link) == os.path.realpath(ts)
    assert (link / "bev_log.csv").read_text(encoding="utf-8").startswith("synthetic")
    assert link_timeseries(scen, work) == link  # idempotent
    unlink_timeseries(work)
    assert not os.path.lexists(link)
    assert (ts / "bev_log.csv").is_file()  # the data behind the link is untouched
    unlink_timeseries(work)  # nothing to do


def test_a_real_timeseries_folder_is_refused(tmp_path):
    scen, _ = _depot(tmp_path)
    work = tmp_path / "work"
    (work / "timeseries").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="real folder"):
        link_timeseries(scen, work)
    with pytest.raises(FileExistsError, match="real folder"):
        unlink_timeseries(work)
    assert (work / "timeseries").is_dir()


def test_no_copy_of_timeseries_in_the_timing_code():
    for name in ("stage_eval.py", "run.py"):
        src = (ROOT / "src" / "tandem" / "plan" / "timing" / name).read_text(encoding="utf-8")
        assert "copytree(" not in src and "rmtree(" not in src, name


def test_stage_folder_is_a_direct_child_of_the_input_folder(tmp_path):
    stages, revo = stage_dirs(tmp_path / "work", "abc")
    assert stages.parent == tmp_path / "work"  # ScenarioBuilder writes the log path relative to it
    assert revo.parent.parent == tmp_path / "work"


def test_timeseries_source_needs_the_depot_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        timeseries_source(tmp_path / "scenarios" / "base.csv")


# --- Markov sample settings (pending D90) -----------------------------------------------------


def test_markov_settings_default_to_the_config_and_take_overrides():
    s = cli.load_settings()
    d = cli.markov_settings(s)
    assert d == {
        "extra_states_per_stage": s["markov_extra_states_per_stage"],
        "max_predecessors": s["markov_max_predecessors"],
        "seed": s["seed"],
        "threshold_pct": s["markov_threshold_pct"],
        "threshold_eur": s["markov_threshold_eur"],
    }
    o = cli.markov_settings(s, extra=5, max_predecessors=0, seed=1)
    assert o["extra_states_per_stage"] == 5 and o["max_predecessors"] is None and o["seed"] == 1
    with pytest.raises(ValueError):
        cli.markov_settings(s, extra=-1)
    with pytest.raises(ValueError):
        cli.markov_settings(s, max_predecessors=-2)


def test_markov_cli_options_exist():
    args = cli.build_parser().parse_args(
        [
            "--depot",
            "depot_a",
            "--space",
            "A",
            "--bands",
            "quantile2",
            "--markov-extra-states",
            "3",
            "--markov-max-predecessors",
            "4",
            "--markov-seed",
            "9",
        ]
    )
    assert (args.markov_extra_states, args.markov_max_predecessors, args.markov_seed) == (3, 4, 9)


# --- solver threads ---------------------------------------------------------------------------


def test_threads_per_lp_default_is_cores_over_workers():
    assert cli.threads_per_lp(4, environ={cli.CORES_ENV: "32"}) == 8
    assert cli.threads_per_lp(6, environ={cli.CORES_ENV: "16"}) == 2
    assert cli.threads_per_lp(64, environ={cli.CORES_ENV: "16"}) == 1
    assert cli.threads_per_lp(1, environ={cli.CORES_ENV: "16"}) is None  # one worker: solver default
    assert cli.threads_per_lp(1, explicit=3) == 3 and cli.threads_per_lp(4, explicit=2) == 2
    with pytest.raises(ValueError):
        cli.threads_per_lp(4, explicit=0)
    with pytest.raises(ValueError):
        cli.available_cores({cli.CORES_ENV: "many"})
    assert cli.available_cores({}) >= 1


def test_thread_variable_matches_the_revoletion_adaptation():
    src = (ROOT / "src" / "revoletion" / "optimization" / "oemof_backend" / "_oemof_optimization_problem.py").read_text(
        encoding="utf-8"
    )
    assert re.search(rf'SOLVER_THREADS_ENV = "{THREADS_ENV}"', src)
    assert '"Threads"' in src and "cmdline_options[option] = threads" in src


def test_revoletion_reads_the_thread_variable():
    mod = pytest.importorskip("revoletion.optimization.oemof_backend._oemof_optimization_problem", exc_type=ImportError)
    assert mod.solver_threads_from_env({}) is None
    assert mod.solver_threads_from_env({THREADS_ENV: " "}) is None
    assert mod.solver_threads_from_env({THREADS_ENV: "8"}) == 8
    with pytest.raises(ValueError):
        mod.solver_threads_from_env({THREADS_ENV: "0"})


def _solver_log(chain: Path, solver: str) -> None:
    log = chain / "revoletion" / "261120_185040_scenario_stage_2025" / "261120_185040_scenario_stage_2025_log.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        f"2026-11-20 18:50:40  INFO  depot  Horizon 1 of 1 - starting optimization with {solver}\n", encoding="utf-8"
    )


def test_stage_solver_reads_the_reference_chain_first(tmp_path):
    _solver_log(tmp_path / "reference_chain", "gurobi")
    _solver_log(tmp_path / "chains" / "selected", "cbc")
    assert pv.stage_solver(tmp_path) == "gurobi"


def test_stage_solver_falls_back_to_the_selected_chain_of_a_local_search(tmp_path):
    # D177: a local search has no reference_chain, its re-evaluated selected policy lies under chains/selected
    _solver_log(tmp_path / "chains" / "selected", "gurobi")
    assert pv.stage_solver(tmp_path) == "gurobi"


def test_stage_solver_is_none_without_any_stage_log(tmp_path):
    assert pv.stage_solver(tmp_path) is None
