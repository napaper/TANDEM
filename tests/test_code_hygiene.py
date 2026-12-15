"""PEP 8 hygiene that must not regress (audit 2026-11-17).

Undefined names (F821), unused imports (F401), f-strings without placeholders (F541), several imports on one
line (E401) and trailing or blank-line whitespace (W291, W292, W293) stay at zero in TANDEM's own code.
Package __init__ files may re-export on purpose and are left out. Configuration in pyproject.toml [tool.ruff].
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["src/tandem", "scripts", "analysis", "cockpit", "tests", "images/src", "examples"]
RULES = "F821,F401,F541,E401,W291,W292,W293"


def _ruff():
    try:
        import ruff  # noqa: F401

        return [sys.executable, "-m", "ruff"]
    except ImportError:
        exe = shutil.which("ruff")
        return [exe] if exe else None


def test_no_hygiene_regressions():
    cmd = _ruff()
    if cmd is None:
        pytest.skip("ruff not installed (pip install -e .[dev])")
    r = subprocess.run(
        [
            *cmd,
            "check",
            "--no-cache",
            "--output-format",
            "concise",
            "--select",
            RULES,
            "--extend-exclude",
            "__init__.py",
            *[t for t in TARGETS if (ROOT / t).exists()],
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert r.returncode == 0, r.stdout[-3000:]
