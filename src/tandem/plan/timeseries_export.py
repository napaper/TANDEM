"""
Export the stage time series for the back-check of the charging park (D71 (7) and (c)).

With output.save_timeseries the stage's REVOL-E-TION run writes its result time series also in
largescalemode (environment REVOLETION_SAVE_TIMESERIES=1, sixth adaptation, src/revoletion/NOTICE).
This module reduces that file to what the back-check needs and the run folder may keep:

* the depot energy system, every series of the blocks that are not vehicle units (grid, PV,
  storage, demand, fleet bus, markets),
* per BET only the charging flows (depot charging and public AC/DC charging), which the LP decided.

Dropped per BET: state of charge, consumption and the other per-vehicle series that would let the
duty cycle be reconstructed (raw telematics stays out of run folders, runs/README.md). The full
REVOL-E-TION file is deleted after the reduction. The result is
<run>/results_timeseries/stage_<year>.csv.gz, listed with its SHA-256 in the manifest
(manifest.ManifestGenerator.finalize, key outputs.timeseries).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ENV_FLAG = "REVOLETION_SAVE_TIMESERIES"
OUT_DIR = "results_timeseries"
VEHICLE_UNIT = re.compile(r"^bev\d+$")
VEHICLE_KEEP = ("in", "ext_ac", "ext_dc")
"""Per-vehicle flow keys kept: depot charging into the vehicle and the two public channels.
Matched as the key itself or a key starting with it plus '_' (REVOL-E-TION flow names)."""


def _keep(block: str, key: str) -> bool:
    if not VEHICLE_UNIT.match(str(block)):
        return True
    return any(key == k or key.startswith(k + "_") for k in VEHICLE_KEEP) and "soc" not in key


def reduce_results(feather_path: Path) -> pd.DataFrame:
    """Read a REVOL-E-TION result feather file and keep only the exported columns.

    Columns become a (block, key) MultiIndex. Non-vehicle blocks are kept in full, vehicle units only
    with their depot and public charging flows.
    """
    raw = pd.read_feather(feather_path)
    raw = raw.set_index(raw.columns[0])
    tuples = [
        tuple(c.split("/", 1))
        if isinstance(c, str) and "/" in c
        else tuple(c)
        if isinstance(c, tuple)
        else (str(c), "")
        for c in raw.columns
    ]
    raw.columns = pd.MultiIndex.from_tuples(tuples, names=["block", "key"])
    keep = [c for c in raw.columns if _keep(*c)]
    return raw[keep]


def export_stage(result_dir: Path, run_dir: Path, year: int, delete_source: bool = True) -> Optional[Dict]:
    """Reduce the stage's *_results_ts.feather into <run>/results_timeseries/stage_<year>.csv.gz.
    Returns {path, sha256, columns} or None if the stage wrote no time series."""
    hits = sorted(Path(result_dir).glob("*_results_ts.feather"))
    if not hits:
        return None
    df = reduce_results(hits[-1])
    out_dir = Path(run_dir) / OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"stage_{year}.csv.gz"
    df.to_csv(out, compression={"method": "gzip", "mtime": 0})
    if delete_source:
        for h in hits:
            h.unlink()
    return {"path": out.relative_to(run_dir).as_posix(), "sha256": sha256(out), "columns": len(df.columns)}


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_outputs(run_dir: Path) -> List[Dict]:
    """All reduced stage files of a run, for the manifest."""
    folder = Path(run_dir) / OUT_DIR
    if not folder.is_dir():
        return []
    return [
        {"path": p.relative_to(run_dir).as_posix(), "sha256": sha256(p)} for p in sorted(folder.glob("stage_*.csv.gz"))
    ]
