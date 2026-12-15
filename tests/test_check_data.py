"""D186 ``tandem check-data``: grades raw telematics and sites (src/tandem/check_data.py). Fast, no solver."""

from __future__ import annotations

import pandas as pd
import pytest

from tandem import check_data as cd
from tandem.cli import build_parser, main
from tests import telematics_support as ts

TZ = "Europe/Berlin"
WEEK = {"observed_window": {"start": "2025-03-03", "end": "2025-03-10"}}


def _files(tmp_path, df, sites=None):
    raw = tmp_path / "raw.csv"
    df.to_csv(raw, index=False)
    path = tmp_path / "sites.csv"
    (sites if sites is not None else ts.sites(20.0)).to_csv(path, index=False)
    return raw, path


def _status(results):
    return {r.criterion: r.status for r in results}


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("clean")
    raw, sites = _files(tmp, ts.week(km=20.0, trucks=("1", "2")))
    return cd.run_checks(raw, sites, TZ, WEEK)


def test_clean_data_pass_every_criterion(clean):
    status = _status(clean)
    assert set(status.values()) == {"OK"}, [r.line() for r in clean if r.status != "OK"]
    for name in (
        "required columns",
        "timestamps with UTC offset",
        "monotonic per truck",
        "sampling interval",
        "driving time in gaps",
        "observed weeks",
        "trips the model accepts",
        "speed range",
        "altitude jumps",
        "depot geofence hits",
    ):
        assert name in status


def test_every_line_names_status_value_and_threshold(clean):
    line = next(r for r in clean if r.criterion == "sampling interval").line()
    assert line.startswith("OK") and "median 1.00 s" in line and "WARN <= 30 s" in line


def test_without_the_observed_window_a_weekday_logger_fails_the_week(tmp_path):
    raw, sites = _files(tmp_path, ts.week(km=20.0))
    status = _status(cd.run_checks(raw, sites, TZ, {}, model_share=False))
    assert status["observed weeks"] == "FAIL"


def test_naive_timestamps_fail(tmp_path):
    df = ts.week(km=20.0)
    df["timestamp"] = df["timestamp"].str.slice(0, 19)
    raw, sites = _files(tmp_path, df)
    status = _status(cd.run_checks(raw, sites, TZ, WEEK))
    assert status["timestamps with UTC offset"] == "FAIL"


def test_missing_altitude_fails_and_missing_speed_warns(tmp_path):
    raw, sites = _files(tmp_path, ts.week(km=20.0).drop(columns=["altitude_m", "speed_kmh"]))
    status = _status(cd.run_checks(raw, sites, TZ, WEEK, model_share=False))
    assert status["altitude_m"] == "FAIL" and status["speed_kmh"] == "WARN"


def test_coarse_sampling_warns_and_gaps_reject_trips(tmp_path):
    df = ts.week(km=20.0)
    raw, sites = _files(tmp_path, df.iloc[::10].reset_index(drop=True))  # 10 s samples
    status = _status(cd.run_checks(raw, sites, TZ, WEEK))
    assert status["sampling interval"] == "WARN"
    assert status["trips the model accepts"] == "FAIL"  # chapter 3 gap ratio rejects every trip


def test_backwards_time_and_implausible_values_warn_or_fail(tmp_path):
    df = ts.week(km=20.0)
    df = pd.concat([df.iloc[100:200], df.iloc[:100], df.iloc[200:]], ignore_index=True)
    df.loc[5000, "speed_kmh"] = -3.0
    df.loc[6000, "altitude_m"] += 200.0
    raw, sites = _files(tmp_path, df)
    status = _status(cd.run_checks(raw, sites, TZ, WEEK, model_share=False))
    assert status["monotonic per truck"] == "WARN"
    assert status["speed range"] == "FAIL"
    assert status["altitude jumps"] == "OK"  # 2 of about 20,000 steps, below the 0.1 % grade


def test_a_truck_that_never_ends_at_the_depot_fails(tmp_path):
    sites = ts.sites(20.0)
    sites.loc[0, "longitude"] += 0.1  # depot geofence elsewhere
    raw, path = _files(tmp_path, ts.week(km=20.0), sites)
    status = _status(cd.run_checks(raw, path, TZ, WEEK, model_share=False))
    assert status["depot geofence hits"] == "FAIL"


def test_the_stage_commands_are_registered():
    parser = build_parser()
    args = parser.parse_args(["check-data", "--raw", "x.csv", "--tz", TZ])
    assert args.func is cd.run
    for stage in ("prepare", "electrify"):
        assert callable(parser.parse_args([stage, "--depot", "example"]).func)
    assert parser.parse_args(["electrify", "--install"]).install


def test_cli_exit_code(tmp_path, capsys):
    raw, sites = _files(tmp_path, ts.week(km=20.0))
    assert main(["check-data", "--raw", str(raw), "--sites", str(sites), "--tz", TZ, "--skip-model"]) == 1  # no week
    out = capsys.readouterr().out
    assert "FAIL  observed weeks" in out and "Requirements: DATA.md" in out
