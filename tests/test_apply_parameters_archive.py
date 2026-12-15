"""scripts/apply_parameters.py on a copy without archive/ (a fresh clone of the public code).

Master rows whose target file lies under archive/ (retired sensitivity configs) count as skipped when the file is
absent, the script still exits 0. A missing target outside archive/ stays drift: reported, exit 1.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "thema",
    "parameter",
    "key_code",
    "wert",
    "einheit",
    "quelle",
    "seite",
    "status",
    "ziel_config",
    "ueberschrieben_je_stufe",
    "anmerkung",
]


def _module():
    spec = importlib.util.spec_from_file_location("apply_parameters_archive", ROOT / "scripts/apply_parameters.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _master(path: Path, targets):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, target in enumerate(targets):
            w.writerow({"thema": "t", "parameter": f"p{i}", "wert": "1.0", "status": "BELEGT", "ziel_config": target})


def _run(monkeypatch, tmp_path, targets):
    mod = _module()
    master = tmp_path / "matrix.csv"
    _master(master, targets)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "MASTER", master)
    monkeypatch.setattr(mod, "SCENARIOS", {})
    monkeypatch.setattr(mod.sys, "argv", ["apply_parameters.py"])
    return mod, mod.main()


def test_absent_archive_targets_are_skipped(monkeypatch, tmp_path, capsys):
    mod, rc = _run(
        monkeypatch,
        tmp_path,
        ["yaml@archive/configs/sensitivity/x.yaml:a.b", "ovr@archive/configs/sensitivity/y.yaml:bev/size"],
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "not found" not in out
    assert out.count("archive/ is not part of this copy") == 2


def test_absent_target_outside_archive_is_still_drift(monkeypatch, tmp_path, capsys):
    mod, rc = _run(monkeypatch, tmp_path, ["yaml@archive/configs/x.yaml:a.b", "yaml@configs/gone.yaml:a.b"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "1 target(s) not found" in out and "configs/gone.yaml" in out
