"""Run ID, start gate, manifest and RUN.md of a timing dynamic program run.

Provenance of a timing DP run (D52), modelled on scripts/run_variant.py and
tandem.plan.manifest, with their helpers wherever one exists.

- run_name / build_timing_run_id: '<date>_<depot>_adp_<space>[_c3]_<bands>_<version>', e.g.
  2026-11-02_depot_a_adp_a_quantile2_v3.5. '_c3' marks space B with the C3 floor (D87 (3) b, the
  variant), so the core run and the variant never share an ID. Matches the run_id pattern of
  docs/manifest.schema.json.
- gate: manifest.resolve_run_provenance, the same start gate as run_variant.py. A dirty tree or a
  commit without a version (tag on HEAD, on the VM the .git_commit and .model_version stamps of
  `make sync-up`) is refused before any folder is written, unless --allow-untagged (local tests,
  run ID ends in _untagged_<sha7>, the schema rejects it on purpose).
- TimingManifest: manifest.yaml, schema layer plus a 'timing_dp' block. solve_mode 'timing_dp'.
  kpis and normalised come from the multi_stage_results.json of the exactly recomputed policy chain
  (manifest.kpis_from_stage_results), the run's own result. The solver from the stage logs of the
  reference chain (manifest.solver_from_stage_logs).
- write_run_md: RUN.md in the style of run_variant.write_run_md, with its parameter snapshot.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

# STATUS_FAILED and STATUS_RUNNING are re-exported for callers and tests (timing.provenance.STATUS_*).
from ..manifest import (
    RUNTIME_MEASURED,
    STATUS_DONE,
    STATUS_FAILED,  # noqa: F401
    STATUS_RUNNING,  # noqa: F401
    RunProvenance,  # noqa: F401
    UntaggedRunError,
    _dump,
    _load,
    _repo_relative,
    build_run_id,
    compute_file_hash,
    config_stack_hash,
    depot_from_path,
    get_git_info,
    get_gurobi_version,
    get_package_version,
    kpis_from_stage_results,
    normalised_from_stage_results,
    resolve_run_provenance,
    solver_from_stage_logs,
    solver_version_for,
)

SOLVE_MODE = "timing_dp"
MANIFEST_FILE = "manifest.yaml"
RESULT_FILE = "adp_result.json"


def run_name(depot: str, space: str, bands: str, c3_floor_in_b: bool) -> str:
    """'<depot>_adp_<space>[_c3]_<bands>', lower case, the variant part of the run ID."""
    if space not in ("A", "B"):
        raise ValueError(f"space must be A or B, got {space!r}")
    c3 = "_c3" if space == "B" and c3_floor_in_b else ""
    name = f"{depot}_adp_{space.lower()}{c3}_{bands}".lower()
    if not all(ch.isalnum() or ch == "_" for ch in name):
        raise ValueError(f"run name {name!r} may contain only a-z, 0-9 and _")
    return name


def build_timing_run_id(name: str, prov: RunProvenance, date: Optional[str] = None) -> str:
    """Build the run ID of a timing run from its name, the provenance and the date (default today)."""
    return build_run_id(name, prov.model_version, date or datetime.now().strftime("%Y-%m-%d"), git_sha=prov.git_sha)


class GateRefused(SystemExit):
    """Raised when the start gate refuses a run."""

    pass


def gate(repo_root: Path, allow_untagged: bool = False) -> RunProvenance:
    """The start gate of run_variant.provenance: clean tree and a model version, or refuse."""
    try:
        return resolve_run_provenance(repo_root, allow_untagged=allow_untagged)
    except UntaggedRunError as exc:
        raise GateRefused(f"refusing to start a timing DP run:\n{exc}")


def check_out_folder(out: Path, resume: bool, prov: RunProvenance) -> Optional[str]:
    """Never write over a finished run. A folder with a manifest is reused only with --resume, only
    while that manifest is not 'done', and only for the same commit (the LP cache is keyed by it).
    Returns the run ID to keep on a resume, None for a fresh folder."""
    path = Path(out) / MANIFEST_FILE
    if not path.is_file():
        if (Path(out) / RESULT_FILE).is_file():
            raise GateRefused(f"refusing to start: {out} holds a {RESULT_FILE} without manifest, move it away")
        return None
    old = _load(path)
    if old.get("status") == STATUS_DONE:
        raise GateRefused(f"refusing to start: {out} holds a finished run ({old.get('run_id')}), move it away")
    if not resume:
        raise GateRefused(
            f"refusing to start: {out} holds the run {old.get('run_id')} "
            f"(status {old.get('status')}), pass --resume to continue it or move it away"
        )
    if old.get("git_sha") != prov.git_sha:
        raise GateRefused(
            f"refusing to resume: {out} was started at {old.get('git_sha')}, this tree is "
            f"{prov.git_sha}, the cached LPs belong to the other commit"
        )
    return str(old["run_id"])


# Chain folders whose REVOL-E-TION stage logs name the solver: the reference chain of a hybrid run, the re-evaluated
# selected policy of a local search (D177), the policy chain as a last resort.
SOLVER_CHAIN_DIRS = ("reference_chain", "chains/selected", "policy_chain")


def stage_solver(out: Path) -> Optional[str]:
    """Solver from the stage logs of the first chain folder under `out` that names one, None if none does."""
    for rel in SOLVER_CHAIN_DIRS:
        solver = solver_from_stage_logs(Path(out) / rel)
        if solver is not None:
            return solver
    return None


class TimingManifest:
    """Builds and writes the manifest of a timing run in its output folder."""

    def __init__(
        self,
        out: Path,
        repo_root: Path,
        run_id: str,
        prov: RunProvenance,
        name: str,
        configs: Sequence[Path],
        scenario: Path,
        command: str,
        head: Mapping,
    ):
        self.path = Path(out) / MANIFEST_FILE
        self.out = Path(out)
        self.repo_root = Path(repo_root)
        self.run_id = run_id
        self.prov = prov
        self.name = name
        self.configs = [Path(c) for c in configs]
        self.scenario = Path(scenario)
        self.command = command
        self.head = dict(head)
        self.started = datetime.now(timezone.utc)
        self._t0 = time.perf_counter()

    def environment(self) -> Dict:
        """Return the Python, Gurobi, oemof.solph and pandas versions."""
        return {
            "python": sys.version.split()[0],
            "gurobi": get_gurobi_version(),
            "oemof_solph": get_package_version("oemof.solph"),
            "pandas": get_package_version("pandas"),
        }

    def build(self, status: str, reason: Optional[str] = None, result: Optional[Mapping] = None) -> Dict:
        """Build the manifest mapping for the given status, optional reason and result."""
        env = self.environment()
        m: Dict = {"run_id": self.run_id}
        if self.prov.model_version is not None:
            m["model_version"] = self.prov.model_version
        if self.prov.git_sha is not None:  # the schema wants a string, a gap must stay visible
            m["git_sha"] = self.prov.git_sha
        m["config_hash"] = config_stack_hash(self.configs)
        m["config_path"] = ", ".join(_repo_relative(p, self.repo_root) for p in self.configs)
        depot = depot_from_path(self.scenario)
        if depot is not None:
            m["depot"] = depot
        m["scenario"] = self.name
        solver = stage_solver(self.out)
        if solver is not None:
            m["solver"] = solver
            version = solver_version_for(solver, env)
            if version is not None:
                m["solver_version"] = version
        m["solve_mode"] = SOLVE_MODE
        m["stages"] = [int(y) for y in self.head.get("years", [])]
        m["started"] = self.started.isoformat()
        m["runtime_s"] = float(time.perf_counter() - self._t0)
        m["runtime_source"] = RUNTIME_MEASURED
        m["status"] = status
        if reason:
            m["status_reason"] = reason
        stage_results = self._policy_stage_results()
        if stage_results:
            m["kpis"] = kpis_from_stage_results(stage_results)
            m["normalised"] = normalised_from_stage_results(stage_results, None)
        m["timing_dp"] = self._timing_block(result)
        m["inputs"] = {
            "configs": [
                {"path": _repo_relative(p, self.repo_root), "sha256": compute_file_hash(p)} for p in self.configs
            ],
            "scenario": {
                "path": _repo_relative(self.scenario, self.repo_root),
                "sha256": compute_file_hash(self.scenario),
            },
        }
        m["run"] = {
            "name": self.name,
            "type": "timing_dp",
            "timestamp": self.started.isoformat(),
            "command": self.command,
        }
        m["git"] = get_git_info(self.repo_root)
        m["environment"] = env
        return m

    def _policy_stage_results(self) -> Dict:
        path = self.out / "policy_chain" / "multi_stage_results.json"
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _timing_block(self, result: Optional[Mapping]) -> Dict:
        keys = (
            "depot",
            "base_variant",
            "space",
            "bands",
            "c3_floor_in_b",
            "tie_break",
            "workers",
            "threads_per_lp",
            "markov",
            "plan",
        )
        block = {k: self.head.get(k) for k in keys}
        if self.head.get("hybrid") is not None:  # hybrid ADP of D97 (b), tandem.plan.timing.hybrid_run
            block.update(
                hybrid=self.head["hybrid"], periods=self.head.get("periods"), grid_nodes=self.head.get("grid_nodes")
            )
        block.update(
            results_file=RESULT_FILE,
            kpis_from="policy_chain/multi_stage_results.json",
            reference_chain_folder="reference_chain",
            policy_chain_folder="policy_chain",
        )
        if result:
            rec = result.get("recomputation") or {}
            markov = result.get("markov_check") or {}
            block.update(
                dp_value_eur=rec.get("dp_value"),
                recomputed_cost_eur=rec.get("recomputed_value"),
                recomputation_gap_eur=rec.get("gap"),
                reference_tco_eur=(result.get("reference_chain") or {}).get("tco_eur"),
                policy_tco_eur=(result.get("policy_chain") or {}).get("tco_eur"),
                policy_tco_vintage_eur=(result.get("policy_chain") or {}).get("tco_vintage_eur"),
                policy_by_truck=result.get("policy_by_truck") or result.get("policy_switch_year_by_truck"),
                markov_verdict=markov.get("verdict"),
            )
        return block

    def write(self, status: str, reason: Optional[str] = None, result: Optional[Mapping] = None) -> Dict:
        """Build the manifest, write it to the output folder and return it."""
        m = self.build(status, reason, result)
        _dump(m, self.path)
        return m


def write_run_md(
    out: Path,
    run_id: str,
    prov: RunProvenance,
    status: str,
    vm: str,
    head: Mapping,
    configs: Sequence[Path],
    scenario: Path,
    repo_root: Path,
    run_variant_module,
    command: str,
    result: Optional[Mapping] = None,
) -> Path:
    """RUN.md of a timing DP run, the layout of run_variant.write_run_md."""
    mod = run_variant_module
    rel_configs = [_repo_relative(c, repo_root) for c in configs]
    version = (
        f"`{prov.model_version}`"
        if prov.model_version
        else "no version tag (`--allow-untagged`), local test only, no paper run"
    )
    start_mode, start_source = mod.vehicle_start_age_summary(rel_configs)
    lines = [
        f"# {run_id}",
        "",
        f"- **Variant:** `{head.get('run_name')}` (timing DP D66, D85, D87, base chain `{head.get('base_variant')}`)",
        f"- **Status:** {status}",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Model version:** {version}",
        f"- **Git commit:** `{prov.git_sha or 'unknown'}`",
        f"- **VM:** {vm}",
        f"- **Decision space:** {head.get('space')}"
        + (f", C3 floor in B: {head.get('c3_floor_in_b')}" if head.get("space") == "B" else ""),
        f"- **Bands:** `{head.get('bands')}`, tie break `{head.get('tie_break')}`",
        f"- **Workers:** {head.get('workers')}, solver threads per LP: "
        f"{head.get('threads_per_lp') or 'solver default'}",
        f"- **Markov sample (D90 pending):** {json.dumps(head.get('markov'))}",
        f"- **Command:** `{command}`",
        "",
        "## Configs as run",
        "",
    ]
    lines += [f"- `{c}`" for c in rel_configs]
    lines += [
        "",
        f"- **Start age of the diesel fleet (D25):** `{start_mode}`"
        + (f", source `{start_source}`" if start_source else ""),
    ]
    lines += [
        "",
        "## Inputs",
        "",
        "Referenced by path and hash, **not** copied: `timeseries/` is only linked into the work",
        "folder, and the stage logs of each LP are deleted after the solve.",
        "",
        f"- `{_repo_relative(scenario, repo_root)}`",
        f"  - SHA-256 `{mod.sha256(scenario)}`",
        "",
    ]
    lines += [
        "## Size",
        "",
        f"- States per stage: {head.get('plan', {}).get('states_per_stage')}",
        f"- LP: {json.dumps({k: v for k, v in (head.get('plan') or {}).items() if k.startswith('lp_')})}",
        "",
    ]
    if result:
        rec = result.get("recomputation") or {}
        lines += [
            "## Result",
            "",
            f"- DP value (cost, EUR): {rec.get('dp_value')}",
            f"- Recomputed (cost, EUR): {rec.get('recomputed_value')}, gap {rec.get('gap')}",
            f"- TCO of the policy: {(result.get('policy_chain') or {}).get('tco_eur')}, with vintage booking "
            f"{(result.get('policy_chain') or {}).get('tco_vintage_eur')}",
            f"- TCO of the reference chain: {(result.get('reference_chain') or {}).get('tco_eur')}",
            f"- Markov check: {(result.get('markov_check') or {}).get('verdict')}",
            f"- Details: `{RESULT_FILE}`",
            "",
        ]
    rows, flagged = mod.parameter_snapshot()
    lines += ["## Parameter snapshot: every value that is not fully sourced", ""]
    lines += mod.snapshot_table_lines(flagged)
    path = Path(out) / "RUN.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
