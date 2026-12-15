"""Entry points print their symbols (check marks, arrows, the euro sign) under a stdout that is not UTF-8.

Pre-release review 2: ``tandem plan --variant <x>`` crashed with ``UnicodeEncodeError`` in tandem.plan.main under
Git Bash with cp1252, a pipe or a redirection. The entry points now switch stdout and stderr to UTF-8
(tandem.console.utf8_console) and the launcher starts its child Python processes with PYTHONUTF8=1 and
PYTHONIOENCODING=utf-8 (tandem.console.utf8_env).
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

from tandem.console import utf8_console, utf8_env

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = "✓ ✅ € → ⚠️ ❌"


def _cp1252_env() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    return env


def test_plan_entry_survives_cp1252_stdout(tmp_path):
    """The plan entry prints a symbol before it stops on a missing config. Under cp1252 that was a crash."""
    missing = tmp_path / "missing.yaml"
    pr = subprocess.run(
        [sys.executable, "-m", "tandem.plan.main", "-c", str(missing), "-s", str(missing)],
        cwd=ROOT,
        env=_cp1252_env(),
        capture_output=True,
    )
    stderr = pr.stderr.decode("utf-8", "replace")
    assert "UnicodeEncodeError" not in stderr, stderr
    assert pr.returncode == 1
    assert "Config file not found" in pr.stdout.decode("utf-8", "replace")


def test_utf8_console_reconfigures_a_cp1252_stream(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    utf8_console()
    print(SYMBOLS)
    sys.stdout.flush()
    assert SYMBOLS in raw.getvalue().decode("utf-8")


def test_utf8_console_leaves_streams_without_reconfigure_alone(monkeypatch):
    class Plain:
        encoding = "cp1252"

        def write(self, text):
            return len(text)

    monkeypatch.setattr(sys, "stdout", Plain())
    utf8_console()  # no AttributeError


def test_child_env_sets_utf8():
    env = utf8_env({"PATH": "x", "PYTHONIOENCODING": "cp1252"})
    assert env == {"PATH": "x", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def test_launcher_passes_the_utf8_env_to_its_children():
    text = (ROOT / "scripts" / "run_variant.py").read_text(encoding="utf-8")
    launches = [line for line in text.splitlines() if "subprocess.run(cmd" in line]
    assert launches and all("env=utf8_env()" in line for line in launches), launches


def test_entry_points_call_utf8_console():
    for rel in (
        "src/tandem/cli.py",
        "scripts/run_variant.py",
        "src/tandem/plan/main.py",
        "examples/quickstart_summary.py",
    ):
        assert "utf8_console()" in (ROOT / rel).read_text(encoding="utf-8"), rel
