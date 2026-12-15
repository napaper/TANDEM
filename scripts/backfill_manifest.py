#!/usr/bin/env python3
"""backfill_manifest.py: regenerate a schema-conformant manifest.yaml for an existing
run folder, without re-running anything.

Sources, all inside the run folder:
    RUN.md                     run ID, git commit, variant, config stack, scenario path
    multi_stage_results.json   per-stage results, for status, kpis and normalised
    config_snapshot/           the configs as driven, for config_hash
    revoletion/*/*_log.log     solver name and a derived runtime
    manifest.yaml (old)        start time and environment, kept as they are
    git, at the RUN.md commit  the revoletion block (D96 M4): tree of src/revoletion and the
                               upstream record, when the old block has no tree and the commit
                               is clean and known to the local repository

What it writes is the schema layer of docs/manifest.schema.json on top of the old
manifest, whose nested blocks stay untouched for the dashboard. A field whose source
is missing is left out and reported, never filled with a guess. runtime_s is the
span of the stage logs and is marked as derived (runtime_source).

Dry run by default: prints what would change and the schema check. --write applies
it and keeps the previous file as manifest.pre_backfill.yaml.

Usage:
    python scripts/backfill_manifest.py runs/depot_a_base
    python scripts/backfill_manifest.py runs/depot_a_* --write

Run folders from before D52 (2026-10-19) carry the old run ID <date>_<variant>_<sha> and are
reported INVALID against the current schema, whose run_id pattern ends in the version tag.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tandem.plan.manifest import (  # noqa: E402
    DIRTY_SUFFIX,
    REVOLETION_PACKAGE_PATH,
    REVOLETION_VENDORED_FILE,
    RUNTIME_DERIVED_LOGS,
    STATUS_DONE,
    STATUS_FAILED,
    config_stack_hash,
    depot_from_path,
    kpis_from_stage_results,
    load_schema,
    normalised_from_stage_results,
    solver_from_stage_logs,
    solver_version_for,
    stage_log_span_seconds,
    validate_manifest,
)

SCHEMA = ROOT / "docs" / "manifest.schema.json"

# Order of the schema layer at the top of the file, ahead of the legacy blocks.
SCHEMA_KEYS = [
    "run_id",
    "model_version",
    "git_sha",
    "config_hash",
    "config_path",
    "depot",
    "scenario",
    "solver",
    "solver_version",
    "stages",
    "started",
    "runtime_s",
    "runtime_source",
    "status",
    "kpis",
    "normalised",
    "backfill",
]


def parse_run_md(text: str) -> Dict[str, Any]:
    """The fields run_variant.write_run_md puts into RUN.md."""
    lines = text.splitlines()
    out: Dict[str, Any] = {"configs": []}
    if lines and lines[0].startswith("# "):
        out["run_id"] = lines[0][2:].strip()
    # English labels since v6.0, German labels in older run folders.
    patterns = {
        "variant": r"^- \*\*(?:Variant|Variante):\*\* `([^`]+)`",
        "status": r"^- \*\*Status:\*\* (.+)$",
        "git_commit": r"^- \*\*(?:Git commit|git-Commit):\*\* `([^`]+)`",
        "model_version": r"^- \*\*(?:Model version|Modellversion):\*\* `(v\d+\.\d+)`",
        "vm": r"^- \*\*VM:\*\* (.+)$",
    }
    for line in lines:
        for key, pat in patterns.items():
            m = re.match(pat, line)
            if m and key not in out:
                out[key] = m.group(1).strip()
    section = None
    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        m = re.match(r"^- `([^`]+)`$", line)
        if not m:
            continue
        if section and section.startswith("Configs"):
            out["configs"].append(m.group(1))
        elif section and section.startswith(("Inputs", "Eingangsdaten")) and "scenario" not in out:
            out["scenario"] = m.group(1)
    return out


def _git(repo_root: Path, *args: str) -> Optional[str]:
    try:
        return subprocess.run(
            ["git", *args], cwd=str(repo_root), capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    except Exception:
        return None


def revoletion_block_for_commit(repo_root: Path, sha: Optional[str]) -> Optional[Dict[str, Any]]:
    """D96 (M4): the manifest's revoletion block for a run computed at commit ``sha``, read from
    git: tree of src/revoletion at that commit and the upstream record of its _vendored.py (None
    for commits before D96, which have none). None when the commit is unknown, carries -dirty
    (the copy on disk may have differed) or holds no vendored package (before D12 (a)
    src/revoletion was a submodule). Nothing is guessed."""
    if not sha or sha == "unknown" or sha.endswith(DIRTY_SUFFIX):
        return None
    full = _git(repo_root, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}")
    if not full:
        return None
    if _git(repo_root, "cat-file", "-t", f"{full}:{REVOLETION_PACKAGE_PATH}") != "tree":
        return None
    block: Dict[str, Any] = {
        "source": "vendored",
        "path": REVOLETION_PACKAGE_PATH,
        "initialized": True,
        "upstream_repository": None,
        "upstream_commit": None,
        "upstream_version": None,
        "version": None,
        "commit": full[:12],
        "commit_full": full,
        "tree": _git(repo_root, "rev-parse", f"{full}:{REVOLETION_PACKAGE_PATH}"),
        "dirty": False,
        "dirty_source": "RUN.md git commit",
        "changed_files": None,
        "derived_from": "RUN.md git commit",
    }
    record = _git(repo_root, "show", f"{full}:{REVOLETION_PACKAGE_PATH}/{REVOLETION_VENDORED_FILE}")
    if record:
        namespace: Dict[str, Any] = {}
        exec(compile(record, REVOLETION_VENDORED_FILE, "exec"), namespace)  # constants only
        for key in ("upstream_repository", "upstream_commit", "upstream_version", "version"):
            block[key] = namespace.get(key.upper())
    return block


def snapshot_paths(run_dir: Path, configs: List[str]) -> Tuple[Optional[List[Path]], str]:
    """The config_snapshot copies of the stack in RUN.md order, or None with a reason."""
    if not configs:
        return None, "RUN.md lists no configs"
    names = [Path(c).name for c in configs]
    if len(set(names)) != len(names):
        return None, "two configs share a file name, config_snapshot/ cannot tell them apart"
    paths = [run_dir / "config_snapshot" / n for n in names]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        return None, f"missing in config_snapshot/: {missing}"
    return paths, ""


def build(run_dir: Path, repo_root: Path = ROOT) -> Tuple[Dict[str, Any], List[str]]:
    """New manifest for run_dir and the list of fields that could not be filled."""
    run_dir = Path(run_dir)
    gaps: List[str] = []

    run_md_path = run_dir / "RUN.md"
    if not run_md_path.is_file():
        raise SystemExit(f"{run_dir}: no RUN.md, nothing to backfill from")
    run_md = parse_run_md(run_md_path.read_text(encoding="utf-8"))

    old_path = run_dir / "manifest.yaml"
    old: Dict[str, Any] = {}
    if old_path.is_file():
        old = yaml.safe_load(old_path.read_text(encoding="utf-8")) or {}
    legacy = {k: v for k, v in old.items() if k not in SCHEMA_KEYS}

    results_path = run_dir / "multi_stage_results.json"
    stage_results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}

    new: Dict[str, Any] = {}
    if "run_id" in run_md:
        new["run_id"] = run_md["run_id"]
    else:
        gaps.append("run_id: no heading line in RUN.md")

    # D52: RUN.md names the version tag since 2026-10-19, older run folders have none.
    if "model_version" in run_md:
        new["model_version"] = run_md["model_version"]

    sha = run_md.get("git_commit")
    if sha and sha != "unknown":
        new["git_sha"] = sha
    else:
        gaps.append("git_sha: RUN.md records no commit")

    snaps, why = snapshot_paths(run_dir, run_md.get("configs", []))
    if snaps is not None:
        new["config_hash"] = config_stack_hash(snaps)
        new["config_path"] = ", ".join(run_md["configs"])
    else:
        gaps.append(f"config_hash: {why}")

    if "scenario" in run_md:
        depot = depot_from_path(run_md["scenario"])
        if depot is not None:
            new["depot"] = depot
    if "variant" in run_md:
        new["scenario"] = run_md["variant"]

    solver = solver_from_stage_logs(run_dir)
    if solver is not None:
        new["solver"] = solver
        version = solver_version_for(solver, old.get("environment") or {})
        if version is not None:
            new["solver_version"] = version
        else:
            gaps.append("solver_version: not recorded for this solver")
    else:
        gaps.append("solver: no REVOL-E-TION stage log names one")

    if stage_results:
        new["stages"] = sorted(int(y) for y in stage_results)
    elif (old.get("parameters") or {}).get("stages"):
        new["stages"] = [int(s) for s in old["parameters"]["stages"]]

    started = (old.get("run") or {}).get("timestamp")
    if started:
        new["started"] = str(started)
    else:
        gaps.append("started: the old manifest has no run.timestamp")

    span = stage_log_span_seconds(run_dir)
    if span is not None:
        new["runtime_s"] = span
        new["runtime_source"] = RUNTIME_DERIVED_LOGS
    else:
        gaps.append("runtime_s: fewer than two time stamps in the stage logs")

    ok = bool(stage_results) and all(s.get("status") == "successful" for s in stage_results.values())
    new["status"] = STATUS_DONE if ok else STATUS_FAILED

    if stage_results:
        new["kpis"] = kpis_from_stage_results(stage_results)
        new["normalised"] = normalised_from_stage_results(stage_results)
        if new["normalised"].get("per_vkm_missing"):
            gaps.append(f"normalised.per_vkm: {new['normalised']['per_vkm_missing']}")
        if new["normalised"].get("per_vehicle_missing"):
            gaps.append(f"normalised.per_vehicle: {new['normalised']['per_vehicle_missing']}")
    else:
        gaps.append("kpis, normalised: no multi_stage_results.json")

    # D96 (M4): runs before M4 carry revoletion.commit null. Filled from git at the run's commit.
    if not (legacy.get("revoletion") or {}).get("tree"):
        block = revoletion_block_for_commit(repo_root, sha)
        if block is not None:
            legacy["revoletion"] = block
        else:
            gaps.append("revoletion: commit missing, dirty, unknown here or without vendored package")

    new["backfill"] = {
        "date": date.today().isoformat(),
        "script": "scripts/backfill_manifest.py",
        "sources": [
            "RUN.md",
            "multi_stage_results.json",
            "config_snapshot/",
            "revoletion/*/*_log.log",
            "manifest.yaml (run.timestamp, environment)",
            "git at the RUN.md commit (revoletion block)",
        ],
    }
    return {**new, **legacy}, gaps


def main(argv=None) -> int:
    """Command line entry point: rebuild and validate the manifest of each given run folder.

    Prints the result per folder and writes manifest.yaml only with --write. Returns 1 if any manifest fails the schema,
    else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--write", action="store_true", help="write manifest.yaml (default: dry run, nothing is written)")
    a = ap.parse_args(argv)
    schema = load_schema(SCHEMA)
    invalid = 0
    for run_dir in a.run_dirs:
        manifest, gaps = build(run_dir)
        errors = validate_manifest(manifest, schema)
        invalid += bool(errors)
        print(f"== {run_dir}")
        for key in SCHEMA_KEYS:
            if key in manifest and key not in ("kpis", "normalised", "backfill"):
                print(f"   {key}: {manifest[key]}")
        print(f"   kpis: {sorted(k for k in manifest.get('kpis', {}) if k != 'per_stage')}")
        print(f"   normalised.per_vehicle: {sorted(manifest.get('normalised', {}).get('per_vehicle', {}))}")
        for g in gaps:
            print(f"   not filled: {g}")
        print("   schema: valid" if not errors else "   schema: INVALID")
        for e in errors:
            print(f"     - {e}")
        if a.write:
            target = run_dir / "manifest.yaml"
            if target.is_file():
                shutil.copy2(target, run_dir / "manifest.pre_backfill.yaml")
            with open(target, "w", encoding="utf-8") as f:
                yaml.dump(manifest, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
            print(f"   written: {target}")
    if not a.write:
        print("dry run, nothing written (--write applies)")
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
