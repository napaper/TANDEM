"""User-facing output of a run is plain English and names the folder the run really ends up in.

Pre-release review 2026-11-30:
1. RUN.md, REMOVED_TELEMATICS.md and the console status of scripts/run_variant.py are English. RUN.md lists what
   the model leaves out instead of the obsolete block on diesel consumption, toll and maintenance as TODO(param),
   which are all modelled.
2. (I8) The launcher lets tandem.plan.main write straight into the prepared runs/<variant>/ folder
   (--output <folder> --into-prepared), so the printed paths are the final ones. tandem.plan.main refuses a
   prepared folder that already holds a run, the collision protection of prepare() stays.
3. (I12) --list shows the runnable example variants first, the paper variants under their own heading.
4. scripts/backfill_manifest.py reads RUN.md in both the English and the older German layout.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tandem.plan import manifest as mf

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rv(tmp_path, monkeypatch):
    mod = _load(ROOT / "scripts" / "run_variant.py", "run_variant_output_test")
    monkeypatch.setattr(mod, "RUNS", tmp_path)
    monkeypatch.setattr(
        mod, "resolve_run_provenance", lambda *_, **__: mf.RunProvenance(git_sha="abcdef0123456789", model_version=None)
    )
    return mod


def test_list_shows_the_examples_first_under_their_own_heading(rv):
    text = rv.list_text()
    lines = text.splitlines()
    assert lines[0].startswith("Example variants")
    paper_heading = "Paper variants (need the confidential depot data under data/):"
    assert paper_heading in lines
    cut = lines.index(paper_heading)
    names_before = {ln.split()[0] for ln in lines[1:cut] if ln.startswith("  ")}
    names_after = [ln.split()[0] for ln in lines[cut + 1 :] if ln.startswith("  ")]
    assert names_before == {"example_base", "example_diesel_only"}
    assert sorted(names_after + sorted(names_before)) == sorted(rv.VARIANTS)  # every name, once, unchanged


def test_run_md_is_english_and_lists_what_the_model_leaves_out(rv):
    folder, _, _ = rv.prepare("example_base")
    text = (folder / "RUN.md").read_text(encoding="utf-8")
    for needle in (
        "- **Variant:** `example_base`",
        "- **Status:** planned",
        "- **Model version:**",
        "- **Git commit:**",
        "## Configs as run",
        "## Inputs",
        "## Not in the model",
        "insurance",
        "battery degradation",
        "recorded stops",
    ):
        assert needle in text, needle
    for german in ("Variante", "Geparkte", "Eingangsdaten", "Datum", "geplant", "TODO(param)"):
        assert german not in text, german


def test_removed_telematics_record_is_english(rv, tmp_path):
    run = tmp_path / "run"
    (run / "stages").mkdir(parents=True)
    (run / "stages" / "bev_log_stage_2025.csv").write_text("x\n", encoding="utf-8")
    rv.strip_telematics(run)
    text = (run / "REMOVED_TELEMATICS.md").read_text(encoding="utf-8")
    assert text.startswith("# Removed telematics files")
    assert "| File | SHA-256 | Bytes |" in text and "`bev_log_stage_2025.csv`" in text


def test_launcher_lets_the_optimizer_write_into_the_prepared_folder(rv, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rv.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=1))
    assert rv.execute("example_base", "(local)", open_flag=False) == 1
    cmd = calls[0]
    folder = tmp_path / "example_base"
    assert cmd[cmd.index("--output") + 1] == str(folder)
    assert "--into-prepared" in cmd
    text = (folder / "RUN.md").read_text(encoding="utf-8")
    assert "- **Status:** FAILED (exit 1)" in text


def _main(args, tmp_path):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "-m", "tandem.plan.main", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env=env,
    )


def _example_args():
    spec = _load(ROOT / "scripts" / "run_variant.py", "run_variant_output_args").VARIANTS["example_base"]
    return ["-c", *[str(ROOT / c) for c in spec["configs"]], "-s", str(ROOT / spec["scenario"])]


def test_main_refuses_a_prepared_folder_that_holds_a_run(tmp_path):
    out = tmp_path / "example_base"
    out.mkdir()
    (out / "manifest.yaml").write_text("run_id: x\n", encoding="utf-8")
    result = _main([*_example_args(), "--name", "example_base", "--output", str(out), "--into-prepared"], tmp_path)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "already holds a run (manifest.yaml)" in result.stdout
    assert sorted(p.name for p in out.iterdir()) == ["manifest.yaml"]  # nothing written
    assert not any(p.name.startswith("example_base_") for p in tmp_path.iterdir())


def test_main_into_prepared_needs_output(tmp_path):
    result = _main([*_example_args(), "--name", "example_base", "--into-prepared"], tmp_path)
    assert result.returncode == 2
    assert "--into-prepared needs --output" in result.stdout


def test_backfill_reads_the_english_run_md(rv):
    bf = _load(ROOT / "scripts" / "backfill_manifest.py", "backfill_output_test")
    folder, run_id, _ = rv.prepare("example_base")
    parsed = bf.parse_run_md((folder / "RUN.md").read_text(encoding="utf-8"))
    assert parsed["run_id"] == run_id
    assert parsed["variant"] == "example_base"
    assert parsed["status"] == "planned"
    assert parsed["git_commit"] == "abcdef0123456789"
    assert parsed["configs"] == rv.VARIANTS["example_base"]["configs"]
    assert parsed["scenario"] == rv.VARIANTS["example_base"]["scenario"]
