"""scripts/fetch_pvgis.py: named depots as before, a new depot by --lat, --lon, --year and --out, English output.

The network is never called: request_with_capture, refetch_as_csv and verify are replaced.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BODY = b"Latitude (decimal degrees):\t51.163\r\nfake body\r\n"


def _module():
    spec = importlib.util.spec_from_file_location("fetch_pvgis_test", ROOT / "scripts/fetch_pvgis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def offline(monkeypatch):
    mod = _module()
    calls = {}

    def fake_request(provider, timeframe, attempts=6):
        calls["provider"], calls["timeframe"] = provider, timeframe
        return pd.DataFrame({"p": [0.0] * 3}), {"url": "u", "params": {}}

    monkeypatch.setattr(mod, "request_with_capture", fake_request)
    monkeypatch.setattr(mod, "refetch_as_csv", lambda captured, attempts=6: BODY)
    monkeypatch.setattr(mod, "verify", lambda path, provider, live: None)
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: pytest.fail("network called"))
    return mod, calls


def test_coordinates_write_the_out_file(offline, tmp_path, capsys):
    mod, calls = offline
    out = tmp_path / "my_depot" / "timeseries" / "pvgis_my_depot_2023.csv"
    mod.main(["--lat", "51.163", "--lon", "10.448", "--year", "2023", "--out", str(out)])
    assert out.read_bytes() == BODY
    provider = calls["provider"]
    assert (provider.location.latitude, provider.location.longitude) == (51.163, 10.448)
    assert provider.array.tilt is None and provider.array.azimuth is None
    assert provider.array.rad_database == "pvgis-sarah3"
    tf = calls["timeframe"]
    assert (tf.start.year, tf.end.year) == (2023, 2023)
    assert provider.calc_api_request_shift(timeframe=tf) == 0
    printed = capsys.readouterr().out
    assert "pv,filename,timeseries/pvgis_my_depot_2023.csv" in printed
    assert "written:" in printed and "Scenario rows to set now" in printed


def test_named_depot_keeps_its_output_path(offline, capsys):
    mod, _ = offline
    mod.main(["--depot", "example", "--dry-run"])
    printed = capsys.readouterr().out
    assert "pvgis_example_2023.csv" in printed and "dry run, would write" in printed


@pytest.mark.parametrize("argv", [["--lat", "51", "--lon", "10", "--year", "2023"],
                                  ["--depot", "example", "--lat", "51"],
                                  []])
def test_incomplete_or_mixed_arguments_are_refused(offline, argv):
    mod, _ = offline
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 2


def test_messages_are_english():
    text = (ROOT / "scripts/fetch_pvgis.py").read_text(encoding="utf-8")
    for german in ("Versuch", "warte", "geschrieben", "Szenario", "Trockenlauf", "weicht", "nur zeigen"):
        assert german not in text, german
