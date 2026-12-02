"""Seam tests for the flat vendoring of REVOL-E-TION (docs/decisions.md D12 (a)).

History. Until D12 the vendored REVOL-E-TION *repository* root sat at ``src/revoletion/``
and the importable package one level deeper at ``src/revoletion/revoletion/``. With
``<repo>/src`` on ``sys.path`` the name ``revoletion`` then bound to the repository root
as an implicit namespace package, and ``revoletion.utils`` resolved to the upstream asset
folder ``utils/`` instead of ``utils.py`` (D-H3). The fix lived at the invocation
boundary in ``tandem.plan.revoletion_env``.

After D12 (a) ``src/revoletion/`` *is* the package. These tests pin that:

* the layout itself (package at ``src/revoletion/``, nothing nested, upstream extras gone,
  LICENSE and NOTICE kept, package data present),
* a fresh interpreter with *no* ``PYTHONPATH`` correction resolves ``revoletion`` to the
  live package in this repo, so the namespace shadow cannot form any more,
* the ``python -m revoletion`` subprocess environment from ``subprocess_env()`` resolves
  to the live tree as well.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
PKG = SRC / "revoletion"

# Upstream repository extras that D12 (a) drops from the vendored copy. They stay
# available in _reference_repos/revoletion_upstream/.
DROPPED_UPSTREAM_EXTRAS = (
    "revoletion",  # the old nested package directory
    "tests",
    "scripts",
    "utils",
    "example",
    "images",
    "Dockerfile",
    ".dockerignore",
    ".pre-commit-config.yaml",
    "pyproject.toml",
    "README.md",
)


def _probe(code: str, env: dict, cwd: Path) -> subprocess.CompletedProcess:
    """Run a short probe in a fresh interpreter."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )


IMPORT_PROBE = """
    import revoletion, revoletion.utils as u
    import importlib.resources, revoletion.data
    print("PKG", revoletion.__file__)
    print("UTILS", u.__file__)
    print("HAS_ERROR", hasattr(u, "RevoletionError"))
    print("SLP", importlib.resources.files(revoletion.data).joinpath("slp_bdew.csv").is_file())
"""


class TestFlatLayout:
    def test_src_revoletion_is_the_package(self):
        assert (PKG / "__init__.py").is_file(), "src/revoletion/ is not the package"
        assert (PKG / "__main__.py").is_file()

    def test_no_nested_package_and_no_upstream_extras(self):
        present = [name for name in DROPPED_UPSTREAM_EXTRAS if (PKG / name).exists()]
        assert not present, f"upstream extras still vendored under src/revoletion/: {present}"

    def test_license_and_notice_are_kept(self):
        assert (PKG / "LICENSE").is_file()
        assert (PKG / "NOTICE").is_file()

    def test_package_data_is_inside_the_package(self):
        assert (PKG / "data" / "__init__.py").is_file()
        assert (PKG / "data" / "slp_bdew.csv").is_file()


class TestFreshInterpreterImport:
    def test_without_any_pythonpath_the_live_package_is_imported(self, tmp_path):
        """No correction at all, run from outside the repo: the install alone must do."""
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = _probe(IMPORT_PROBE, env, cwd=tmp_path)
        assert done.returncode == 0, f"probe failed:\n{done.stderr}"
        assert f"PKG {PKG / '__init__.py'}" in done.stdout, done.stdout
        assert f"UTILS {PKG / 'utils.py'}" in done.stdout, done.stdout
        assert "HAS_ERROR True" in done.stdout, done.stdout
        assert "SLP True" in done.stdout, done.stdout


class TestSubprocessEnv:
    def test_prepends_the_live_src_to_pythonpath(self):
        from tandem.plan.revoletion_env import subprocess_env

        env = subprocess_env({"PYTHONPATH": "/already/here"})
        parts = env["PYTHONPATH"].split(os.pathsep)
        assert parts[0] == str(SRC)
        assert "/already/here" in parts

    def test_with_subprocess_env_the_live_package_is_imported(self, tmp_path):
        from tandem.plan.revoletion_env import subprocess_env

        done = _probe(IMPORT_PROBE, subprocess_env(), cwd=tmp_path)
        assert done.returncode == 0, f"probe failed:\n{done.stderr}"
        assert f"PKG {PKG / '__init__.py'}" in done.stdout, done.stdout
        assert "HAS_ERROR True" in done.stdout, done.stdout

    @pytest.mark.parametrize("module", ["revoletion"])
    def test_python_dash_m_entry_point_starts(self, module, tmp_path):
        from tandem.plan.revoletion_env import subprocess_env

        done = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=300,
            env=subprocess_env(),
        )
        assert done.returncode == 0, done.stderr
        assert "--scenario" in done.stdout
