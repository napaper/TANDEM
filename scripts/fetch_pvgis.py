#!/usr/bin/env python3
r"""fetch_pvgis.py — download the PVGIS hourly series once and keep it as a run input.

Why this exists. REVOL-E-TION otherwise calls the PVGIS API afresh for every stage
(scenario row `pv | data_source | pvgis api`) and caches nothing. That makes a run
depend on a live external service, which breaks two things at once:

  1. Reproducibility. A number produced from an API call at an unrecorded moment
     cannot be reproduced later. That is rule 1 in the project rules.
  2. Reliability. PVGIS drops rapid successive connections. On 2026-09-29 that
     killed four of six stages of `depot_a_run_base` on the VM before the solver
     ever started. See decision D18 in the internal decision log.

How it stays faithful. The request is issued through REVOL-E-TION's own
`PvgisDataProvider.request_data_from_api`, not through a reimplementation, so the
query parameters are by construction the ones a real run would send. Those exact
parameters are then captured and replayed once more with `outputformat=csv`, and
that response is written to disk byte for byte.

Why CSV and not JSON, although the live path asks for JSON. `load_data_from_file`
reads the file back with `pvlib.iotools.read_pvgis_hourly` and then looks up
`meta["inputs"]["latitude"]`. pvlib only produces that flat key from PVGIS's CSV
output. From JSON it produces `meta["inputs"]["location"]["latitude"]`, so the file
branch raises KeyError on a JSON file. The stored format therefore differs from the
live format by necessity. Everything that determines the numbers, location, array
geometry, radiation database, technology and requested years, is identical, and the
verification below proves the parsed values match the live JSON response exactly.

How it proves itself. The stored file is parsed back and compared against the live
response column by column and value by value. The script refuses to leave a file
behind that it could not verify.

Which year. PVGIS data ends in 2023, so REVOL-E-TION shifts every request back into
the available window and shifts the index forward again afterwards. Every stage of
a TANDEM run shares one `starttime`, so all six stages request the same year and a
single file serves the whole run. The script derives that year the same way
REVOL-E-TION does rather than assuming it.

A harmless warning you will see for depot_b. PVGIS rounds the coordinates in the
CSV header to three decimals, so xx.xxxxx comes back as xx.xxx, and
`load_data_from_file` then logs "PV file location does not equal scenario
location". The gap is about 15 metres and it concerns the echoed header only: the
request itself was issued with the full precision from the scenario. Depot A's
xx.xxx has three decimals anyway and stays quiet.

Two ways to name the site.

  * A named depot (--depot): location, array geometry and simulation window come from
    its scenario template, the file goes to timeseries/pvgis_<depot>_<years>.csv next to
    the scenarios folder.
  * Coordinates of a new depot (--lat, --lon, --year, --out): the script requests the
    calendar year --year (UTC) at that location and writes the file to --out. The array
    geometry is the one of a scenario without explicit pv rows, which is also the one of
    the example depot: optimal tilt and azimuth, free-standing, fixed (no tracking),
    crystalline silicon, radiation database PVGIS-SARAH3. PVGIS covers 2005 to 2023, a
    later --year is shifted back into that window as REVOL-E-TION does. Pick the year
    the scenario will request (its starttime year shifted into the window, --dry-run
    shows the shift), then set the two pv rows the script prints in the scenario.

Usage:
    python scripts/fetch_pvgis.py --depot depot_a
    python scripts/fetch_pvgis.py --depot depot_a --dry-run
    python scripts/fetch_pvgis.py --lat 51.163 --lon 10.448 --year 2023 \
        --out depots/my_depot/timeseries/pvgis_my_depot_2023.csv
    python scripts/fetch_pvgis.py --lat 51.163 --lon 10.448 --year 2023 --out pv.csv --dry-run
"""

import argparse
import csv
import hashlib
import logging
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # src/revoletion/ is the package itself (D12)

from revoletion import data_manager as dm  # noqa: E402
from revoletion import location as loc  # noqa: E402

DEPOTS = {
    "depot_a": "data/processed/inputs/depot_a/scenarios/base_180d.csv",
    "depot_b": "data/processed/inputs/depot_b/scenarios/base_180d.csv",
    "uk_depot_c": "data/processed/inputs/uk_depot_c/scenarios/base.csv",
    # D159: synthetic example depot of the quickstart, generic site, file tracked in git
    "example": "examples/example_depot/scenarios/base.csv",
}


def read_scenario(path: Path) -> dict:
    """Return {(block, key): value} for the first scenario column."""
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        if len(row) >= 3 and row[0]:
            out[(row[0].strip(), row[1].strip())] = row[2].strip()
    return out


def as_optional_float(raw):
    """Return None for an empty or 'None' value, otherwise the value converted to float."""
    if raw in (None, "", "None", "none"):
        return None
    return float(raw)


def build_provider(scn: dict):
    """A provider configured exactly as PVSource.get_ts_data would configure it."""
    latitude = float(scn[("scenario", "latitude")])
    longitude = float(scn[("scenario", "longitude")])
    location = loc.Location(latitude=latitude, longitude=longitude)

    # PVSource lowercases every scenario parameter, so mirror that here.
    array = dm.PvArray(
        tracking_type=int(float(scn.get(("pv", "trackingtype"), 0) or 0)),
        mounting_place=str(scn.get(("pv", "mountingplace"), "free")).lower(),
        type_cell=str(scn.get(("pv", "type_cell"), "crystsi")).lower(),
        rad_database=str(scn.get(("pv", "database"), "pvgis-sarah3")).lower(),
        tilt=as_optional_float(scn.get(("pv", "tilt"))),
        azimuth=as_optional_float(scn.get(("pv", "azimuth"))),
        horizon_custom=None,
    )
    provider = dm.PvgisDataProvider(logger=logging.getLogger("fetch_pvgis"), location=location, array=array)
    return provider, location, array


def build_timeframe(scn: dict):
    """Only .start and .end are read by the provider, both tz-aware."""
    start = pd.Timestamp(datetime.strptime(scn[("scenario", "starttime")], "%d.%m.%Y")).tz_localize("Europe/Berlin")
    days = int(float(scn[("scenario", "sim_duration")]))
    return types.SimpleNamespace(start=start, end=start + pd.Timedelta(days=days))


def request_with_capture(provider, timeframe, attempts=6):
    """Call REVOL-E-TION's own request and keep the raw response body.

    Retries on purpose: this script exists because the API is unreliable, and it
    is the one place where a retry is harmless, since it runs once and offline
    afterwards.
    """
    captured = {}
    original_get = requests.get

    def spy(url, **kwargs):
        response = original_get(url, **kwargs)
        captured["url"] = url
        captured["params"] = dict(kwargs.get("params") or {})
        captured["timeout"] = kwargs.get("timeout", 60)
        return response

    last_error = None
    requests.get = spy
    try:
        for attempt in range(1, attempts + 1):
            try:
                data = provider.request_data_from_api(timeframe=timeframe)
                return data, captured
            except Exception as exc:  # noqa: BLE001 - any transport failure is retryable here
                last_error = exc
                wait = 2**attempt
                print(f"  attempt {attempt}/{attempts} failed ({type(exc).__name__}), waiting {wait} s", flush=True)
                time.sleep(wait)
    finally:
        requests.get = original_get
    raise SystemExit(f"PVGIS not reachable after {attempts} attempts: {last_error}")


def refetch_as_csv(captured: dict, attempts: int = 6) -> bytes:
    """Replay the captured query with outputformat=csv and return the raw bytes.

    Same URL and same parameters as the live call, only the serialisation differs.
    Bytes, not text: writing decoded text would let the platform rewrite the line
    endings, and pvlib's CSV parser reads the header line by line.
    """
    params = dict(captured["params"])
    params["outputformat"] = "csv"
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(captured["url"], params=params, timeout=captured.get("timeout", 60))
            response.raise_for_status()
            return response.content
        except Exception as exc:  # noqa: BLE001 - any transport failure is retryable here
            last_error = exc
            wait = 2**attempt
            print(f"  CSV attempt {attempt}/{attempts} failed ({type(exc).__name__}), waiting {wait} s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"PVGIS (CSV) not reachable after {attempts} attempts: {last_error}")


def verify(path: Path, provider, live: pd.DataFrame) -> None:
    """Parse the written file back and demand it matches the live response."""
    replayed = provider.load_data_from_file(path)
    if list(replayed.columns) != list(live.columns):
        raise SystemExit(f"Columns differ:\n  file: {list(replayed.columns)}\n  API:  {list(live.columns)}")
    if len(replayed) != len(live):
        raise SystemExit(f"Row count differs: file {len(replayed)}, API {len(live)}")
    if not replayed.index.equals(live.index):
        raise SystemExit("Time index differs")
    diff = (replayed[live.columns] - live).abs().max().max()
    if pd.isna(diff) or diff > 1e-9:
        raise SystemExit(f"Values differ, largest deviation {diff}")
    print(f"  verified: {len(replayed)} hours, {len(replayed.columns)} columns, largest deviation {diff:.2e}")


def coordinate_scenario(latitude: float, longitude: float) -> dict:
    """Scenario entries of a new depot given by its coordinates. Without pv rows, build_provider uses the
    array geometry of a scenario without explicit pv rows (see the module docstring)."""
    return {("scenario", "latitude"): str(latitude), ("scenario", "longitude"): str(longitude)}


def year_timeframe(year: int):
    """The calendar year ``year`` in UTC, so that the request covers exactly that year."""
    start = pd.Timestamp(f"{year}-01-01 00:00", tz="UTC")
    end = pd.Timestamp(f"{year}-12-31 23:00", tz="UTC")
    return types.SimpleNamespace(start=start, end=end)


def shown(path: Path) -> str:
    """Path relative to the repository when inside it, else as given."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args(argv=None):
    """Parse the command line and check that either --depot or all of --lat, --lon, --year and --out are given."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--depot",
        choices=sorted(DEPOTS),
        help="named depot, reads location, array and window from its scenario template",
    )
    ap.add_argument("--lat", type=float, help="latitude of a new depot in degrees (with --lon, --year, --out)")
    ap.add_argument("--lon", type=float, help="longitude of a new depot in degrees (with --lat, --year, --out)")
    ap.add_argument(
        "--year",
        type=int,
        help="calendar year of the PVGIS series for a new depot (2005 to 2023, a later year is "
        "shifted back into that window)",
    )
    ap.add_argument(
        "--out", type=Path, help="output CSV file for a new depot, e.g. <depot>/timeseries/pvgis_<depot>_<year>.csv"
    )
    ap.add_argument("--dry-run", action="store_true", help="only show what would be requested, write nothing")
    a = ap.parse_args(argv)
    coords = (a.lat, a.lon, a.year, a.out)
    if a.depot is not None:
        if any(v is not None for v in coords):
            ap.error(
                "--depot takes its site from the scenario template, do not combine it with "
                "--lat, --lon, --year or --out"
            )
    elif any(v is None for v in coords):
        ap.error("either --depot <name> or all of --lat, --lon, --year and --out are required")
    return a


def main(argv=None):
    """Fetch the PVGIS series for a depot or a coordinate, write it as CSV, verify it and print the scenario rows.

    With --dry-run only the planned request and the target path are printed.
    """
    a = parse_args(argv)

    if a.depot is not None:
        scenario_path = ROOT / DEPOTS[a.depot]
        if not scenario_path.is_file():
            raise SystemExit(f"Scenario file missing: {scenario_path}")
        scn = read_scenario(scenario_path)
        timeframe = build_timeframe(scn)
        label = f"Depot {a.depot}"
    else:
        scn = coordinate_scenario(a.lat, a.lon)
        timeframe = year_timeframe(a.year)
        label = f"Site {a.lat}, {a.lon}, year {a.year}"
    provider, location, array = build_provider(scn)
    shift = provider.calc_api_request_shift(timeframe=timeframe)
    # Same two lines the provider itself uses. Note the UTC conversion: a local
    # 01.01. 00:00 is still the previous year in UTC, so the request usually spans
    # two calendar years, and the file has to be named for both.
    api_start = timeframe.start.tz_convert("utc").year + shift
    api_end = timeframe.end.tz_convert("utc").year + shift
    years = f"{api_start}" if api_start == api_end else f"{api_start}_{api_end}"

    print(label)
    print(f"  location  {location.latitude}, {location.longitude} ({location.timezone})")
    print(
        f"  window    {timeframe.start.date()} to {timeframe.end.date()}, "
        f"shift {shift} years, requested years {api_start} to {api_end}"
    )
    print(
        f"  array     tilt={array.tilt} azimuth={array.azimuth} "
        f"tracking={array.tracking_type} {array.type_cell} {array.rad_database} "
        f"{array.mounting_place}"
    )

    if a.depot is not None:
        out_dir = scenario_path.parent.parent / "timeseries"
        out_name = f"pvgis_{a.depot}_{years}.csv"
        out_path = out_dir / out_name
    else:
        out_path = Path(a.out)
        out_dir, out_name = out_path.parent, out_path.name

    if a.dry_run:
        print(f"  dry run, would write: {shown(out_path)}")
        return

    print("  requesting PVGIS the way a run would ...")
    live, captured = request_with_capture(provider, timeframe)
    print(f"  response received, {len(live)} hours")

    print("  fetching the same request once more as CSV ...")
    body = refetch_as_csv(captured)
    if not body.startswith(b"Latitude"):
        raise SystemExit("The CSV response does not start with the PVGIS header as expected")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(body)  # bytes: otherwise Windows rewrites the line endings
    print(f"  written: {shown(out_path)} ({out_path.stat().st_size / 1024:.0f} KB)")

    verify(out_path, provider, live)

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    if a.depot is not None or out_dir.name == "timeseries":
        rel_for_scenario = f"timeseries/{out_name}"
    else:
        rel_for_scenario = f"{out_name}   (path relative to the input folder of the scenario)"
    print()
    print(f"  SHA-256 {digest}")
    print()
    print("  Scenario rows to set now:")
    print("    pv,data_source,pvgis file")
    print(f"    pv,filename,{rel_for_scenario}")


if __name__ == "__main__":
    main()
