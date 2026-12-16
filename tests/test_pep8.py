"""PEP 8 and docstring coverage of the published code must not regress (D206, TANDEM v6.1.1).

Every rule of pycodestyle (E, W) and pyflakes (F) holds at line length 120 for the package, the examples, the
figure scripts, the tests and the scripts the quickstart calls. Every public module, class, method and function of
that code outside the tests carries a docstring (pydocstyle D100 to D103), and `ruff format` leaves the files
unchanged. The vendored REVOL-E-TION keeps its upstream style and is left out (pyproject.toml [tool.ruff]).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src/tandem", "examples", "images/src"]
SCRIPTS = [
    "scripts/run_variant.py",
    "scripts/check_runnable.py",
    "scripts/fetch_pvgis.py",
    "scripts/apply_parameters.py",
    "scripts/backfill_manifest.py",
    "analysis/anonymise.py",
    "analysis/results_by_class.py",
    "analysis/run_lookup.py",
    "analysis/tco_comparison.py",
    "analysis/figure_style.py",
]
# Depot-specific preparation scripts of the internal data that the public release does not ship.
INTERNAL_ONLY = ["src/tandem/prepare/depot_a", "src/tandem/prepare/depot_b"]


def _ruff():
    """Return the command that runs ruff, or None if ruff is not installed."""
    try:
        import ruff  # noqa: F401

        return [sys.executable, "-m", "ruff"]
    except ImportError:
        exe = shutil.which("ruff")
        return [exe] if exe else None


def _existing(paths):
    """Keep the paths that exist in this checkout."""
    return [p for p in paths if (ROOT / p).exists()]


def _run(args):
    """Run ruff from the repository root and return the completed process."""
    cmd = _ruff()
    if cmd is None:
        pytest.skip("ruff not installed (pip install -e .[dev])")
    return subprocess.run(
        [*cmd, *args, "--no-cache", "--extend-exclude", ",".join(INTERNAL_ONLY)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_pycodestyle_and_pyflakes_clean():
    r = _run(["check", "--output-format", "concise", "--select", "E,W,F", *_existing(CODE + SCRIPTS + ["tests"])])
    assert r.returncode == 0, r.stdout[-3000:]


def test_public_objects_have_docstrings():
    r = _run(["check", "--output-format", "concise", "--select", "D100,D101,D102,D103", *_existing(CODE + SCRIPTS)])
    assert r.returncode == 0, r.stdout[-3000:]


def test_ruff_format_leaves_the_code_unchanged():
    r = _run(["format", "--check", *_existing(CODE + SCRIPTS + ["tests"])])
    assert r.returncode == 0, r.stdout[-3000:]
