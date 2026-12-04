"""The GO prototype writes a manifest.yaml valid against docs/manifest.schema.json (rule 1).

Before 2026-10-15 global_optimum.py wrote only go_results.json, so a GO run had no run ID,
no commit and no config hash (the internal run register, depot_a_go_proto_365d: "Kein Manifest").

No solver and no depot data needed: the input regeneration is replaced by a stub, the run is
--prepare-only. The git stamp comes from a .git_commit file in a directory without git, the
VM case, and since D52 the version from the .model_version stamp next to it. Without a version
the GO run refuses to start unless --allow-untagged.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tandem.plan import global_optimum as go
from tandem.plan.manifest import load_schema, validate_manifest

REPO = Path(__file__).resolve().parents[1]
SCHEMA = load_schema(REPO / "docs" / "manifest.schema.json")
REFERENCE_ID = "2026-10-06_depot_a_run_base_71a05e0"
TEMPLATE_REL = "data/processed/inputs/depot_a/scenarios/base_180d.csv"


def _reference(root: Path, with_manifest: bool) -> Path:
    """A reference run folder with the files ReferenceRun.load reads. Test content only."""
    ref = root / "runs" / "depot_a_run_base"
    ref.mkdir(parents=True)
    (ref / "config_0_base.yaml").write_text((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"),
                                            encoding="utf-8")
    (ref / "RUN.md").write_text(
        f"# {REFERENCE_ID}\n\n## Eingang\n\n- `{TEMPLATE_REL}`\n  - SHA-256 `{'0' * 64}`\n",
        encoding="utf-8")
    (ref / "multi_stage_results.json").write_text("{}", encoding="utf-8")
    if with_manifest:
        (ref / "manifest.yaml").write_text(yaml.safe_dump({"run_id": REFERENCE_ID}), encoding="utf-8")
    template = root / TEMPLATE_REL
    template.parent.mkdir(parents=True)
    template.write_text("block,key,x\nscenario,sim_duration,365\n", encoding="utf-8")
    return ref


@pytest.fixture
def vm_like(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    (tmp_path / ".git_commit").write_text("5b298c4\n", encoding="utf-8")
    (tmp_path / ".model_version").write_text("v1.0\n", encoding="utf-8")

    def fake_regenerate(reference, workdir, verify=True):
        path = workdir / "stage_2025.csv"
        path.write_text("block,key,x\n", encoding="utf-8")
        return {2025: path}

    monkeypatch.setattr(go, "regenerate_reference_stages", fake_regenerate)
    monkeypatch.setattr(go, "write_go_stage_scenarios",
                        lambda files, out_dir, sim_duration_days=None: dict(files))
    return tmp_path


def _manifest(out: Path) -> dict:
    return yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("with_manifest", [True, False])
def test_prepare_only_writes_a_valid_manifest(vm_like, with_manifest):
    ref = _reference(vm_like, with_manifest)
    out = vm_like / "runs" / "_test" / "go_proto_depot_a_365d"
    assert go.main(["--reference", str(ref), "--out", str(out), "--prepare-only"]) == 0

    m = _manifest(out)
    assert validate_manifest(m, SCHEMA) == []
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_go_proto_depot_a_365d_v1\.0", m["run_id"])
    assert m["model_version"] == "v1.0"
    assert m["git_sha"] == "5b298c4"
    assert m["reference_run_id"] == REFERENCE_ID
    assert m["solver"] == "gurobi"
    assert m["solve_mode"] == "global_optimum"
    assert m["depot"] == "depot_a"
    assert m["stages"] == [2025]
    assert m["status"] == "done"
    assert m["prepare_only"] is True
    assert isinstance(m["runtime_s"], float)
    assert (out / "go_results.json").is_file()


def test_explicit_run_id_is_used(vm_like):
    ref = _reference(vm_like, True)
    out = vm_like / "go_out"
    run_id = "2026-10-19_depot_a_go_check_v1.0"
    go.main(["--reference", str(ref), "--out", str(out), "--prepare-only", "--run-id", run_id])
    assert _manifest(out)["run_id"] == run_id


def test_a_failed_run_leaves_a_failed_manifest(vm_like, monkeypatch):
    ref = _reference(vm_like, True)
    out = vm_like / "go_fail"

    def boom(reference, workdir, verify=True):
        raise ValueError("Regenerated stage scenario 2025 differs from the reference run")

    monkeypatch.setattr(go, "regenerate_reference_stages", boom)
    with pytest.raises(ValueError, match="differs"):
        go.main(["--reference", str(ref), "--out", str(out)])
    m = _manifest(out)
    assert m["status"] == "failed"
    assert "differs" in m["status_reason"]
    assert validate_manifest(m, SCHEMA) == []


def test_refuses_without_a_version(vm_like):
    """D52: no .model_version on the VM copy, no run, and nothing is written."""
    (vm_like / ".model_version").unlink()
    ref = _reference(vm_like, True)
    out = vm_like / "go_untagged"
    with pytest.raises(SystemExit) as exc:
        go.main(["--reference", str(ref), "--out", str(out), "--prepare-only"])
    assert "git tag" in str(exc.value.code)
    assert not out.exists()


def test_allow_untagged_gives_an_untagged_id_that_fails_the_schema(vm_like):
    (vm_like / ".model_version").unlink()
    ref = _reference(vm_like, True)
    out = vm_like / "go_local"
    assert go.main(["--reference", str(ref), "--out", str(out), "--prepare-only",
                    "--allow-untagged"]) == 0
    m = _manifest(out)
    assert m["run_id"].endswith("_go_local_untagged_5b298c4")
    assert "model_version" not in m
    assert any("run_id" in e for e in validate_manifest(m, SCHEMA))
