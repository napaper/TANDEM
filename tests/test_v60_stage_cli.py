"""v6.0 pre-release review: depot lookup of the stage commands, error messages instead of tracebacks, the exit
status of `tandem plan`, release tags with patch level. Fast, no solver."""
from __future__ import annotations

import json
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

from tandem import cli
from tandem.depots import DEFAULT_DEPOT, KNOWN, depot_from_args, resolve

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = KNOWN["example"]


@pytest.fixture()
def outputs(tmp_path, monkeypatch):
    """Stage outputs into a temporary folder instead of outputs/."""
    root = tmp_path / "outputs"
    monkeypatch.setattr(cli, "OUTPUTS", root)
    return root


def _copy_depot(tmp_path: Path, name: str = "my_depot", parts=("depot.yaml", "trips.csv", "toll_shares.csv",
                                                                  "scenarios")) -> Path:
    """A copy of the example depot (without the raw telematics unless asked for)."""
    dst = tmp_path / name
    dst.mkdir()
    for part in parts:
        src = EXAMPLE / part
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, dst / part)
    return dst


class TestDepotLookup:
    def test_default_is_the_example(self):
        d = depot_from_args(Namespace(depot=None, depot_dir=None), "analyze")
        assert d.name == DEFAULT_DEPOT == "example" and d.folder == EXAMPLE

    def test_depot_dir_names_the_depot(self, tmp_path):
        folder = _copy_depot(tmp_path)
        d = depot_from_args(Namespace(depot=None, depot_dir=str(folder)), "analyze")
        assert d.name == "my_depot" and d.folder == folder.resolve()

    @pytest.mark.parametrize("stage", ["prepare", "analyze", "electrify", "rank", "check-data"])
    def test_every_stage_takes_depot_dir(self, stage, tmp_path):
        folder = _copy_depot(tmp_path)
        args = cli.build_parser().parse_args([stage, "--depot-dir", str(folder)])
        assert args.depot is None
        assert depot_from_args(args, stage).name == "my_depot"

    @pytest.mark.parametrize("argv", [["--depot", "no_such_depot"], ["--depot-dir", "no/such/folder"]])
    def test_unknown_depot_is_one_line(self, argv):
        with pytest.raises(SystemExit) as exc:
            depot_from_args(cli.build_parser().parse_args(["analyze", *argv]), "analyze")
        assert str(exc.value.code).startswith("tandem analyze: ") and "\n" not in str(exc.value.code)

    def test_analyze_depot_dir_writes_under_its_name(self, tmp_path, outputs, capsys):
        folder = _copy_depot(tmp_path)
        assert cli.main(["analyze", "--depot-dir", str(folder), "--no-figures"]) == 0
        summary = json.loads((outputs / "my_depot" / "analyze" / "summary.json").read_text(encoding="utf-8"))
        assert summary["meta"]["depot"] == "my_depot"
        assert not (outputs / "example").exists()
        assert "analyze my_depot" in capsys.readouterr().out

    def test_rank_depot_dir_without_variant(self, tmp_path, outputs):
        folder = _copy_depot(tmp_path)
        with pytest.raises(SystemExit) as exc:
            cli.main(["rank", "--depot-dir", str(folder)])
        msg = str(exc.value.code)
        assert msg.startswith("tandem rank: ") and "\n" not in msg
        assert "--variant" in msg and "--config" in msg and "my_depot" in msg


class TestMissingInputs:
    def test_electrify_without_template(self, tmp_path, outputs):
        folder = _copy_depot(tmp_path, parts=("depot.yaml",))
        with pytest.raises(SystemExit) as exc:
            cli.main(["electrify", "--depot-dir", str(folder), "--trips", str(EXAMPLE / "trips.csv")])
        msg = str(exc.value.code)
        assert "scenarios" in msg and "base.csv" in msg and "examples/example_depot" in msg and "\n" not in msg

    def test_analyze_without_toll_shares(self, tmp_path, outputs, capsys):
        folder = _copy_depot(tmp_path, parts=("depot.yaml", "trips.csv", "scenarios"))
        assert cli.main(["analyze", "--depot-dir", str(folder), "--no-figures"]) == 0
        assert "toll_shares.csv" in capsys.readouterr().err
        per_truck = pd.read_csv(outputs / "my_depot" / "analyze" / "per_truck.csv")
        assert per_truck["tolled_share"].isna().all()

    def test_rank_without_toll_shares(self, tmp_path, monkeypatch):
        from tandem.plan import toll
        from tandem.rank import screen as rk
        from tandem.variants import resolve_chain

        def missing(*a, **k):
            raise FileNotFoundError("toll.tolled_share_file x/toll_shares.csv not found")

        monkeypatch.setattr(toll, "load_tolled_shares", missing)
        depot = resolve("example")
        warnings = []
        summ = rk.run_depot(depot, resolve_chain(depot), depot.bev_log, 2025, tmp_path, ROOT, figures=False,
                            warn=warnings.append)
        df = pd.read_csv(tmp_path / "ranking.csv")
        assert df["tolled_share"].isna().all() and summ["fleet_mean_line"]["tolled_share"] == 0.0
        assert len(warnings) == 1 and "toll_shares.csv" in warnings[0]


class TestPlanExitStatus:
    def test_string_system_exit(self, monkeypatch, capsys):
        from tandem.plan import cli as plan_cli

        def refuse(*a, **k):
            raise SystemExit("runs/example_base exists, move it aside first")

        monkeypatch.setattr(plan_cli.runpy, "run_path", refuse)
        args = Namespace(list=False, variant="example_base", no_open=True, allow_untagged=False)
        assert plan_cli.run(args) == 1
        assert "runs/example_base exists" in capsys.readouterr().err

    @pytest.mark.parametrize("code,status", [(None, 0), (0, 0), (2, 2)])
    def test_numeric_codes(self, code, status):
        from tandem.plan.cli import exit_code

        assert exit_code(SystemExit(code)) == status


class TestReleaseTag:
    @pytest.mark.parametrize("tag,version", [("v6.0", "v6.0"), ("v6.0.0", "v6.0"), ("v12.3.4", "v12.3")])
    def test_normalize(self, tag, version):
        from tandem.plan.manifest import MODEL_VERSION_PATTERN, normalize_model_version

        assert MODEL_VERSION_PATTERN.fullmatch(tag) and normalize_model_version(tag) == version

    @pytest.mark.parametrize("tag", ["v6", "v6.0-rc1", "release", "v6.0.0.1"])
    def test_other_tags_do_not_count(self, tag):
        from tandem.plan.manifest import MODEL_VERSION_PATTERN

        assert MODEL_VERSION_PATTERN.fullmatch(tag) is None

    def test_stamp_with_patch(self, tmp_path):
        from tandem.plan.manifest import read_model_version_stamp

        (tmp_path / ".model_version").write_text("v6.0.0\n", encoding="utf-8")
        assert read_model_version_stamp(tmp_path) == "v6.0"

    @pytest.mark.parametrize("tags,version", [(["v6.0.0"], "v6.0"), (["v6.0"], "v6.0"), (["v5.9", "v6.0.0"], "v6.0")])
    def test_git_tag_on_head(self, tmp_path, tags, version):
        from tandem.plan.manifest import build_run_id, resolve_model_version

        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        (tmp_path / "f.txt").write_text("x", encoding="utf-8")
        subprocess.run(git + ["-C", str(tmp_path), "add", "f.txt"], check=True)
        subprocess.run(git + ["-C", str(tmp_path), "commit", "-q", "-m", "c"], check=True)
        for t in tags:
            subprocess.run(git + ["-C", str(tmp_path), "tag", t], check=True)
        got = resolve_model_version(tmp_path)
        assert got == version
        assert build_run_id("example_base", got, "2026-12-01") == f"2026-12-01_example_base_{version}"


def test_quickstart_scripts_run_the_method_order():
    """D193: stage 2 runs right after stage 1 in both quickstart scripts, the .bat stops on a failed plan run."""
    sh = (ROOT / "run_quickstart.sh").read_text(encoding="utf-8")
    bat = (ROOT / "run_quickstart.bat").read_text(encoding="utf-8")
    assert "for stage in prepare analyze electrify rank" in sh
    assert "for %%s in (prepare analyze electrify rank)" in bat
    # the activated venv first, the possible Microsoft Store stub python3 last
    assert sh.index('try_python "$VIRTUAL_ENV/Scripts/python"') < sh.index(
        ".venv/bin/python .venv/Scripts/python .venv312/Scripts/python python python3; do")
    run_line = bat.index("scripts\\run_variant.py --variant")
    assert "if errorlevel 1 exit /b 1" in bat[run_line:run_line + 120]
