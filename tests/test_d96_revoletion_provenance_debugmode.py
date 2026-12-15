"""
D96, items M4 and V7 (Anna 2026-11-02).

M4. Since D12 (a) REVOL-E-TION is vendored flat under src/revoletion/, not a git submodule.
The manifest asked `git submodule status revoletion` and recorded `revoletion.commit: null`
in every run, and every stage log warned `Failed to query REVOL-E_TION package version`.
The manifest now records the vendored copy itself: upstream version and commit (from
src/revoletion/_vendored.py, eighth adaptation in NOTICE), the git tree hash of
src/revoletion computed from the bytes on disk (equal to `git rev-parse <commit>:src/revoletion`
for an unmodified copy, also on the VM without .git) and a dirty flag.

V7. A run can pass `--debugmode True` to every stage through the config key
`revoletion.debugmode` (default false). The solver log then lands in the stage folder and its
parsed status (problem class, optimality tolerance, optimal termination) in the stage JSON as
`solver_stats`. The LP dump REVOL-E-TION writes in debug mode is deleted unless
`revoletion.keep_lp_dump` is true. With the switch off the command line is unchanged.

The last test solves one real Depot A week twice, with and without --debugmode, and requires
bit-identical results.
"""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from tandem.plan import manifest as mf

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "revoletion"
SCHEMA = mf.load_schema(ROOT / "docs" / "manifest.schema.json")


def _git_available() -> bool:
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True, timeout=10)
        return True
    except Exception:
        return False


def _git(cwd, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True, timeout=30
    ).stdout.strip()


needs_git = pytest.mark.skipif(
    not _git_available() or not (ROOT / ".git").exists(), reason="git or the repository of this project not available"
)


# --- M4: version of the vendored copy -----------------------------------------------------------


class TestVendoredVersion:
    def test_version_comes_from_the_vendored_record_without_a_warning(self, caplog):
        from revoletion import _vendored, utils

        with caplog.at_level("WARNING"):
            version = utils.get_revoletion_python_package_version()
        assert version == _vendored.VERSION
        assert version.startswith(_vendored.UPSTREAM_VERSION + "+tandem")
        assert not [r for r in caplog.records if "Failed to query" in r.getMessage()]

    def test_record_agrees_with_notice(self):
        from revoletion import _vendored

        notice = (PKG / "NOTICE").read_text(encoding="utf-8")
        assert f"commit {_vendored.UPSTREAM_COMMIT}" in notice
        assert _vendored.UPSTREAM_VERSION == "1.7.1"  # D-T1, upstream pyproject at a5409d74


# --- M4: git tree hash without git ----------------------------------------------------------------


@needs_git
def test_tree_hash_equals_git_for_crlf_binary_nested_and_cache_files(tmp_path):
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__pycache__").mkdir()
    (pkg / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")  # CRLF as on a Windows checkout
    (pkg / "b.txt").write_bytes(b"plain\n")
    (pkg / "data.pkl").write_bytes(b"\x80\x04\x00\r\n\x00binary")  # NUL: binary, never converted
    (pkg / "sub" / "c.py").write_bytes(b"z = 3\n")
    (pkg / "sub-file").write_bytes(b"sorts before the directory sub/\n")
    (pkg / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\x00junk")
    (pkg / "x.pyc").write_bytes(b"\x00junk")
    _git(repo, "init", "-q")
    (repo / ".gitattributes").write_text("* text=auto eol=lf\n*.pkl binary\n", encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    _git(repo, "-c", "core.autocrlf=false", "add", "-A")
    tree = _git(repo, "write-tree")
    expected = _git(repo, "rev-parse", f"{tree}:pkg")
    assert mf.git_tree_hash(pkg) == expected


@needs_git
def test_tree_hash_of_the_live_copy_matches_head_when_clean():
    if _git(ROOT, "status", "--porcelain", "--", "src/revoletion"):
        pytest.skip("src/revoletion has uncommitted changes")
    assert mf.git_tree_hash(PKG) == _git(ROOT, "rev-parse", "HEAD:src/revoletion")


def test_tree_hash_of_a_missing_or_empty_directory_is_none(tmp_path):
    assert mf.git_tree_hash(tmp_path / "nope") is None
    (tmp_path / "empty" / "__pycache__").mkdir(parents=True)
    assert mf.git_tree_hash(tmp_path / "empty") is None


# --- M4: the manifest block -----------------------------------------------------------------------


def _fake_config(**extra):
    base = dict(
        stages=[2025, 2030],
        stage_duration_years=5,
        wacc=0.035,
        demand_base_num_vehicles=4,
        demand_annual_growth_rate=0.0,
        fleet_replacement=SimpleNamespace(pathway_type="forced", icet_max_age_years=7.7, bet_max_age_years=None),
        tech_costs={},
        emissions_base_limit_kg=None,
        emissions_final_limit_kg=None,
    )
    base.update(extra)
    return SimpleNamespace(**base)


def _inputs(root):
    cfg = root / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "base.yaml").write_text("wacc: 0.035\n", encoding="utf-8")
    scen = root / "data" / "depot_a" / "scenarios"
    scen.mkdir(parents=True, exist_ok=True)
    (scen / "base.csv").write_text("block,key,x\n", encoding="utf-8")
    return [cfg / "base.yaml"], scen / "base.csv"


def _generate(repo_root, out_root, config=None):
    configs, scenario = _inputs(out_root)
    out = out_root / "runs" / "depot_a_base"
    out.mkdir(parents=True)
    gen = mf.ManifestGenerator(
        run_name="depot_a_base",
        run_type="base",
        config_path=configs,
        scenario_path=scenario,
        output_dir=out,
        command="test",
        repo_root=repo_root,
    )
    return gen, gen.generate(config or _fake_config()), out


@pytest.fixture
def no_git(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return tmp_path


def _vm_copy(root, stamp):
    """A VM tree as sync-up leaves it: the vendored package and the stamp, no .git."""
    shutil.copytree(PKG, root / "src" / "revoletion", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (root / ".git_commit").write_text(stamp + "\n", encoding="utf-8")


class TestManifestBlock:
    @needs_git
    def test_local_run_records_vendored_provenance(self, tmp_path):
        from revoletion import _vendored

        _, m, _ = _generate(ROOT, tmp_path)
        rev = m["revoletion"]
        assert rev["source"] == "vendored" and rev["path"] == "src/revoletion"
        assert rev["initialized"] is True
        assert rev["upstream_version"] == _vendored.UPSTREAM_VERSION
        assert rev["upstream_commit"] == _vendored.UPSTREAM_COMMIT
        assert rev["version"] == _vendored.VERSION
        assert rev["commit_full"] == _git(ROOT, "rev-parse", "HEAD")
        assert rev["commit"] == rev["commit_full"][:12]
        assert rev["tree"] == mf.git_tree_hash(PKG)
        clean = not _git(ROOT, "status", "--porcelain", "--", "src/revoletion")
        assert rev["dirty"] is (not clean)
        if clean:
            assert rev["tree"] == _git(ROOT, "rev-parse", "HEAD:src/revoletion")
        assert rev["debugmode"] is False
        assert mf.validate_manifest({**_valid_top(), "revoletion": rev}, SCHEMA) == []

    def test_vm_run_without_git_still_records_the_tree(self, no_git):
        _vm_copy(no_git, "0123456789abcdef0123456789abcdef01234567")
        _, m, _ = _generate(no_git, no_git)
        rev = m["revoletion"]
        assert rev["initialized"] is True
        assert rev["tree"] == mf.git_tree_hash(PKG)
        assert rev["commit"] == "0123456789ab"
        assert rev["commit_full"] == "0123456789abcdef0123456789abcdef01234567"
        assert rev["dirty"] is False
        assert rev["dirty_source"] == mf.GIT_STAMP_FILE

    def test_vm_dirty_stamp_marks_the_copy_dirty(self, no_git):
        _vm_copy(no_git, "0123456789abcdef0123456789abcdef01234567-dirty")
        _, m, _ = _generate(no_git, no_git)
        assert m["revoletion"]["dirty"] is True

    def test_missing_package_is_not_initialized_and_invents_nothing(self, no_git):
        _, m, _ = _generate(no_git, no_git)
        rev = m["revoletion"]
        assert rev["initialized"] is False
        assert rev["tree"] is None and rev["upstream_version"] is None and rev["commit"] is None
        assert mf.validate_manifest({**_valid_top(), "revoletion": rev}, SCHEMA) == []

    def test_debugmode_is_recorded_from_the_config(self, no_git):
        _, m, _ = _generate(no_git, no_git, _fake_config(revoletion_debugmode=True))
        assert m["revoletion"]["debugmode"] is True

    def test_finalize_copies_stage_solver_status_into_the_manifest(self, no_git):
        gen, m, out = _generate(no_git, no_git, _fake_config(revoletion_debugmode=True))
        path = gen.save(m)
        stats = {
            "captured": True,
            "problem_class": "LP",
            "optimality_tol": 1e-9,
            "terminated_optimal": True,
            "objective": 1.0,
            "solve_seconds": 2.0,
            "n_rows": 10,
            "note": "",
        }
        stage = {"stage_year": 2025, "status": "successful", "npv_discounted": -1.0, "solver_stats": stats}
        done = gen.finalize(path, {"stage_results": {2025: stage}}, {"status": "completed"})
        assert done["revoletion"]["solver_stats"]["2025"] == {
            "captured": True,
            "problem_class": "LP",
            "optimality_tol": 1e-9,
            "terminated_optimal": True,
            "objective": 1.0,
            "solve_seconds": 2.0,
        }


class TestSchema:
    def test_pre_m4_block_stays_valid(self):
        legacy = {"revoletion": {"commit": None, "commit_full": None, "initialized": False}}
        assert mf._minimal_errors(legacy, {"properties": SCHEMA["properties"]}, "manifest") == []
        assert mf.validate_manifest({**_valid_top(), **legacy}, SCHEMA) == []

    def test_bad_tree_and_types_are_caught_by_both_validators(self):
        bad = {"revoletion": {"tree": "not-a-sha", "dirty": "no", "source": "submodule"}}
        for errors in (
            mf._minimal_errors(bad, {"properties": SCHEMA["properties"]}, "manifest"),
            mf.validate_manifest({**_valid_top(), **bad}, SCHEMA),
        ):
            joined = "\n".join(errors)
            assert "tree" in joined and "dirty" in joined and "source" in joined, joined


def _valid_top():
    return {
        "run_id": "2026-11-02_depot_a_base_v3.6",
        "git_sha": "a" * 40,
        "config_hash": "x",
        "solver": "gurobi",
        "started": "2026-11-02T10:00:00+00:00",
        "status": "done",
    }


# --- M4: backfill of existing runs ----------------------------------------------------------------


@needs_git
def test_backfill_fills_the_block_from_the_run_commit():
    bf = _load_script("backfill_manifest")
    head = _git(ROOT, "rev-parse", "HEAD")
    block = bf.revoletion_block_for_commit(ROOT, head[:7])
    assert block["tree"] == _git(ROOT, "rev-parse", "HEAD:src/revoletion")
    assert block["commit_full"] == head
    assert block["source"] == "vendored" and block["initialized"] is True
    assert block["derived_from"] == "RUN.md git commit"
    assert mf.validate_manifest({**_valid_top(), "revoletion": block}, SCHEMA) == []


def test_backfill_leaves_a_dirty_or_unknown_commit_alone():
    bf = _load_script("backfill_manifest")
    assert bf.revoletion_block_for_commit(ROOT, "80d9608-dirty") is None
    assert bf.revoletion_block_for_commit(ROOT, "ffffffffffff") is None
    assert bf.revoletion_block_for_commit(ROOT, None) is None


def _load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- V7: config switch ----------------------------------------------------------------------------

DEPOT_A_CHAIN = ["configs/base.yaml", "configs/depots/depot_a.yaml"]


def _load_chain(tmp_path, override=None):
    from tandem.plan.config_loader import MultiStageConfig

    paths = [str(ROOT / p) for p in DEPOT_A_CHAIN]
    if override is not None:
        extra = tmp_path / "override.yaml"
        extra.write_text(yaml.safe_dump(override), encoding="utf-8")
        paths.append(str(extra))
    return MultiStageConfig.from_yaml_chain(paths)


class TestConfigSwitch:
    def test_default_is_off(self, tmp_path):
        cfg = _load_chain(tmp_path)
        assert cfg.revoletion_debugmode is False
        assert cfg.revoletion_keep_lp_dump is False

    def test_a_variant_layer_switches_it_on(self, tmp_path):
        cfg = _load_chain(tmp_path, {"revoletion": {"debugmode": True, "keep_lp_dump": True}})
        assert cfg.revoletion_debugmode is True and cfg.revoletion_keep_lp_dump is True
        # deep merge: the other revoletion keys of base.yaml are kept
        assert cfg.revoletion_results_base_dir is not None

    @pytest.mark.parametrize("value", ["true", 1, "yes"])
    def test_only_a_real_boolean_is_accepted(self, tmp_path, value):
        with pytest.raises(ValueError, match="revoletion.debugmode"):
            _load_chain(tmp_path, {"revoletion": {"debugmode": value}})


# --- V7: command line and stage record --------------------------------------------------------------

GUROBI_LOG = """Set parameter OptimalityTol to value 1e-09
Optimize a model with 384541 rows, 388868 columns and 1017414 nonzeros (Min)
Non-default parameters:
OptimalityTol  1e-09
Solved in 52982 iterations and 5.76 seconds (3.89 work units)
Optimal objective  2.918782048e+05
"""


def _stub_optimizer(tmp_path, monkeypatch, *, debug, keep=False, write_dump=True):
    from tandem.plan import sequential_optimizer as so
    from tandem.plan.results_parser import ResultsParser

    opt = object.__new__(so.SequentialStageOptimizer)
    opt.config = SimpleNamespace(revoletion_debugmode=debug, revoletion_keep_lp_dump=keep)
    opt.output_dir = tmp_path / "run"
    opt.revoletion_output_dir = opt.output_dir / "revoletion"
    opt.revoletion_output_dir.mkdir(parents=True)
    opt.results_parser = object.__new__(ResultsParser)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        d = opt.revoletion_output_dir / "261102_100000_scenario_stage_2025"
        d.mkdir()
        if write_dump and "--debugmode" in cmd:
            (d / "261102_100000_scenario_stage_2025_model.lp").write_text("\\ LP\n", encoding="utf-8")
        out = GUROBI_LOG if "--debugmode" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(so.subprocess, "run", fake_run)
    scenario = tmp_path / "scenario_stage_2025.csv"
    scenario.write_text("block,key,x\n", encoding="utf-8")
    return opt, calls, scenario


class TestDebugmodeCommandAndRecord:
    def test_off_leaves_the_command_line_unchanged(self, tmp_path, monkeypatch):
        opt, calls, scenario = _stub_optimizer(tmp_path, monkeypatch, debug=False)
        result_dir = opt._run_revoletion(scenario, 2025)
        assert calls[0][1:] == [
            "-m",
            "revoletion",
            "--scenario",
            str(scenario.absolute()),
            "--output",
            str(opt.revoletion_output_dir.absolute()),
            "--input",
            str(opt.output_dir.absolute()),
            "--largescalemode",
            "True",
        ]
        assert opt._stage_solver_stats(resumed=False) is None
        assert not (result_dir / mf_solver_log()).exists()

    def test_on_passes_the_flag_and_records_the_lp_status(self, tmp_path, monkeypatch):
        opt, calls, scenario = _stub_optimizer(tmp_path, monkeypatch, debug=True)
        result_dir = opt._run_revoletion(scenario, 2025)
        assert calls[0][-4:] == ["--largescalemode", "True", "--debugmode", "True"]
        stats = opt._stage_solver_stats(resumed=False)
        assert stats["captured"] is True and stats["problem_class"] == "LP"
        assert stats["terminated_optimal"] is True and stats["optimality_tol"] == 1e-9
        assert stats["objective"] == pytest.approx(2.918782048e5)
        assert stats["lp_dump"] == "deleted"
        assert not list(result_dir.glob("*_model.lp"))
        assert (result_dir / stats["solver_log"]).read_text(encoding="utf-8").startswith("Set parameter")
        # the solver log must not look like a REVOL-E-TION stage log to manifest._stage_logs
        assert not stats["solver_log"].endswith("_log.log")

    def test_keep_lp_dump_keeps_it(self, tmp_path, monkeypatch):
        opt, _, scenario = _stub_optimizer(tmp_path, monkeypatch, debug=True, keep=True)
        result_dir = opt._run_revoletion(scenario, 2025)
        assert opt._stage_solver_stats(resumed=False)["lp_dump"] == "kept"
        assert len(list(result_dir.glob("*_model.lp"))) == 1

    def test_resumed_stage_says_so_instead_of_reusing_old_stats(self, tmp_path, monkeypatch):
        opt, _, scenario = _stub_optimizer(tmp_path, monkeypatch, debug=True)
        opt._run_revoletion(scenario, 2025)
        stats = opt._stage_solver_stats(resumed=True)
        assert stats["captured"] is False and "checkpoint" in stats["note"]


def mf_solver_log():
    from tandem.plan.sequential_optimizer import SOLVER_LOG_NAME

    return SOLVER_LOG_NAME


# --- V7: bit identity on a real stage --------------------------------------------------------------


def _solver_and_data_present() -> bool:
    try:
        import gurobipy  # noqa: F401
    except Exception:
        return False
    data = ROOT / "data/processed/inputs/depot_a"
    return (data / "scenarios/base_180d.csv").is_file() and (data / "timeseries/bev_log_365d.csv").is_file()


@pytest.mark.slow
@pytest.mark.skipif(not _solver_and_data_present(), reason="depot data or solver not available")
def test_debugmode_gives_bit_identical_results_on_a_real_depot_a_week(tmp_path, monkeypatch):
    """One Depot A stage 2025 with its BET, shortened to seven days, solved twice through
    SequentialStageOptimizer._run_revoletion: once as every production run so far, once with
    --debugmode True. Every number in the summary and in the parsed stage result is equal,
    only run times differ."""
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    monkeypatch.chdir(ROOT)
    scenario_template = ROOT / "data/processed/inputs/depot_a/scenarios/base_180d.csv"
    summaries, parsed = {}, {}
    for debug in (False, True):
        cfg = MultiStageConfig.from_yaml_chain([str(ROOT / p) for p in DEPOT_A_CHAIN])
        cfg.revoletion_debugmode = debug
        run = tmp_path / f"run_debug_{debug}"
        cfg.stage_scenarios_dir = run / "stages"
        opt = SequentialStageOptimizer(cfg, scenario_template, run)
        (run / "timeseries").mkdir(parents=True, exist_ok=True)
        for f in (scenario_template.parent.parent / "timeseries").glob("*.csv"):
            shutil.copy(f, run / "timeseries" / f.name)
        path = opt._generate_stage_scenario(2025, 0)
        df = pd.read_csv(path)
        col = df.columns[-1]
        df.loc[(df["block"] == "scenario") & (df["key"] == "sim_duration"), col] = "7"
        df.to_csv(path, index=False)
        result_dir = opt._run_revoletion(path, 2025)
        summary = pd.read_csv(next(result_dir.glob("*_summary.csv")), dtype=str, keep_default_na=False)
        drop = summary["key"].isin(["runtime_duration_s"])
        summaries[debug] = summary[~drop].reset_index(drop=True)
        result = opt.results_parser.parse_stage_results(result_dir, 2025)
        result.pop("result_dir", None)
        parsed[debug] = result
        if debug:
            stats = opt._stage_solver_stats(resumed=False)
            assert stats["captured"] and stats["terminated_optimal"] and stats["problem_class"] == "LP"
            assert stats["lp_dump"] == "deleted"

    assert parsed[True]["status"] == "successful"
    assert parsed[True]["capex_prj_fleet"] > 0  # the stage carries BET, not only the depot
    assert parsed[True]["npv"] < 0
    pd.testing.assert_frame_equal(summaries[False], summaries[True], check_exact=True)
    assert parsed[False] == parsed[True]
