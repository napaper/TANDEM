"""Regression for the folder swap of 2026-11-17 (v4.9 Depot C series).

uk_depot_c_diesel_only and uk_depot_c_diesel_only_sens_diesel_green_book started in the same second. The glob
`<variant>_*` of the shorter name also matched the output folder of the longer one, and the newest match won, so
the two results were consolidated into each other's folders. _find_output_dir now selects by the run_id that
tandem.plan.main writes into the manifest.
"""

import importlib.util
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_run_variant():
    spec = importlib.util.spec_from_file_location("run_variant_under_test", ROOT / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_output(runs: Path, folder: str, run_id: str) -> Path:
    d = runs / folder
    d.mkdir(parents=True)
    (d / "multi_stage_results.json").write_text("{}", encoding="utf-8")
    (d / "manifest.yaml").write_text(yaml.safe_dump({"run_id": run_id}), encoding="utf-8")
    return d


def test_twin_with_longer_name_is_not_taken(tmp_path, monkeypatch):
    rv = _load_run_variant()
    monkeypatch.setattr(rv, "RUNS", tmp_path)
    t0 = time.time()
    base = _fake_output(tmp_path, "uk_depot_c_diesel_only_132259", "2026-11-17_uk_depot_c_diesel_only_v4.9")
    twin = _fake_output(
        tmp_path,
        "uk_depot_c_diesel_only_sens_diesel_green_book_132259",
        "2026-11-17_uk_depot_c_diesel_only_sens_diesel_green_book_v4.9",
    )
    # the twin is the newest folder, the old rule picked it for the base variant
    later = time.time() + 2
    import os

    os.utime(twin, (later, later))
    assert rv._find_output_dir("uk_depot_c_diesel_only", t0) == twin  # documents the old behaviour without run_id
    found = rv._find_output_dir("uk_depot_c_diesel_only", t0, "2026-11-17_uk_depot_c_diesel_only_v4.9")
    assert found == base
    found_twin = rv._find_output_dir(
        "uk_depot_c_diesel_only_sens_diesel_green_book",
        t0,
        "2026-11-17_uk_depot_c_diesel_only_sens_diesel_green_book_v4.9",
    )
    assert found_twin == twin


def test_no_folder_with_matching_run_id_returns_none(tmp_path, monkeypatch):
    rv = _load_run_variant()
    monkeypatch.setattr(rv, "RUNS", tmp_path)
    t0 = time.time()
    _fake_output(tmp_path, "x_base_120000", "2026-11-17_x_base_other_v4.9")
    assert rv._find_output_dir("x_base", t0, "2026-11-17_x_base_v4.9") is None
