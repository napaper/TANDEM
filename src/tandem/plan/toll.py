"""
German truck toll per truck and drivetrain (decision D25, D26, D31, D44 A4).

What it is. Every truck pays toll on the share of its km that runs on tolled roads (Autobahnen
and Bundesstrassen, BFStrMG). The share is measured per truck from the GPS points of a sample of
its tracks (scripts/toll_share_from_db.py, D31) and read from one file per forwarder, keyed by the
local anonymised vehicle_id of the tracks table. The rate depends on the drivetrain and the stage
year: diesel 0.348 EUR/km real constant, BET 0 until mid-2031 and then the D44 A4 path
(configs/base.yaml block `toll`, docs/parameters_matrix.csv).

    toll of a truck in a stage = annual km x tolled share x rate of its drivetrain in the stage year

over the stage years, discounted exactly like the diesel fuel (D41 b): one payment at the end of
each year inside the stage (diesel_opex.acc_discount_factor, OccursAt.END, the one annuity), then
to the base year with config_loader.discount_factor (via the caller's `to_base`, the one stage
discount formula). The annual km are the ones of the diesel term (diesel_opex.annual_km_from_bev_log).

Where it goes. Reported only, never into the REVOL-E-TION LP:
- stage terms toll_diesel_* and toll_bet_* and their sum in npv_discounted_tco
  (SequentialStageOptimizer._diesel_opex_for_stage), on both sides of the D57 comparison;
- the per-vehicle records (D58, vehicle_records);
- the D55 order: a truck's saving as a BET includes its toll difference, diesel minus BET toll at
  the stage's rates (toll_savings_by_vehicle). The order check M2 prices its sets with the stage
  terms, both come from toll_terms_by_vehicle.

Time-based charge (UK HGV Road User Levy, docs/parameters_matrix.csv. A fixed amount per
truck and year of its drivetrain (toll.diesel_eur_per_vehicle_year, toll.bet_eur_per_vehicle_year_
trajectory) is added to the annual toll of the truck:

    annual toll = annual km x tolled share x rate per km + charge per vehicle and year

and then takes exactly the path above (terms, records, D55 order). Without the keys the charge is 0
and every German run is unchanged. A config without a distance toll (forwarder and share file
null, both per-km rates 0) reads no share file, every truck has the share 0.

Mapping. A model truck bev<i> is position i of the sorted local vehicle_ids of the log
(tandem.prepare.year_profile.fleet_vehicle_ids). The log's sidecar <stem>_vehicle_map.csv holds that
map (written by the builder or scripts/write_vehicle_map.py). It is the only way from a model id to
a share: a missing map, a forwarder other than the config's, or a truck without a share raises.
The one exception is toll.missing_truck 'depot_mean', set explicitly in a config.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import pandas as pd

from .config_loader import TollConfig
from .diesel_opex import _whole_years, acc_discount_factor
from .fleet_state import BET, ICET

__all__ = [
    "VEHICLE_MAP_SUFFIX",
    "TollShares",
    "vehicle_map_path",
    "read_vehicle_map",
    "load_tolled_shares",
    "toll_terms_by_vehicle",
    "toll_stage_terms",
    "toll_savings_by_vehicle",
    "TOLL_VEHICLE_FIELDS",
]

VEHICLE_MAP_SUFFIX = "_vehicle_map.csv"
"""Same suffix as tandem.prepare.bev_log_builder.VEHICLE_MAP_SUFFIX (pinned by a test)."""

TOLL_VEHICLE_FIELDS = (
    "tolled_share",
    "toll_diesel_eur",
    "toll_diesel_discounted_eur",
    "toll_bet_eur",
    "toll_bet_discounted_eur",
)
"""Per-vehicle record fields (D58). EUR real, positive = cost."""


def vehicle_map_path(log_path: Path) -> Path:
    """Path of the vehicle map sidecar next to the given log file."""
    log_path = Path(log_path)
    return log_path.with_name(log_path.stem + VEHICLE_MAP_SUFFIX)


def read_vehicle_map(log_path: Path) -> pd.DataFrame:
    """The sidecar of `log_path`: model_id, vehicle_id, freight_forwarder, one row per truck."""
    path = vehicle_map_path(log_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No vehicle map {path} for the log {Path(log_path).name}. The toll share is keyed by the local "
            "vehicle_id, the model id needs this map. Write it with scripts/write_vehicle_map.py --log "
            f"{Path(log_path).as_posix()} (D31)."
        )
    df = pd.read_csv(path, dtype={"model_id": str, "freight_forwarder": str})
    missing = {"model_id", "vehicle_id", "freight_forwarder"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: columns {sorted(missing)} missing")
    if df["model_id"].duplicated().any() or df["vehicle_id"].duplicated().any():
        raise ValueError(f"{path}: a model_id or vehicle_id occurs twice")
    return df


@dataclass
class TollShares:
    """Tolled share per model truck and where each value came from."""

    share_by_vehicle: Dict[str, float]
    source_by_vehicle: Dict[str, str]  # 'measured' or 'depot_mean'
    local_id_by_vehicle: Dict[str, object]
    file: str
    file_sha256: str
    column: str
    forwarder: str
    depot_mean: float
    n_tracks_by_vehicle: Dict[str, Optional[int]] = field(default_factory=dict)

    def summary(self) -> Dict:
        """Run-level record for multi_stage_results.json and RUN.md, aggregates and ids only."""
        shares = list(self.share_by_vehicle.values())
        return {
            "file": self.file,
            "file_sha256": self.file_sha256,
            "column": self.column,
            "forwarder": self.forwarder,
            "trucks": len(shares),
            "trucks_depot_mean": sorted(v for v, s in self.source_by_vehicle.items() if s == "depot_mean"),
            "share_mean": sum(shares) / len(shares) if shares else None,
            "share_min": min(shares) if shares else None,
            "share_max": max(shares) if shares else None,
            "depot_mean_of_file": self.depot_mean,
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tolled_shares(
    toll: TollConfig, model_ids: Sequence[str], log_path: Path, root: Optional[Path] = None
) -> TollShares:
    """Tolled share of every model truck in `model_ids`, through the vehicle map of `log_path`.

    Raises when the map is missing, its forwarder differs from toll.forwarder, a model id is not
    in the map, the share file lacks the configured column, a share is not in [0, 1], or a truck
    has no share and toll.missing_truck is 'raise'. With 'depot_mean' such a truck gets the
    unweighted mean of the column over the file's trucks, recorded as its source."""
    if toll is None or not toll.enabled:
        raise ValueError("load_tolled_shares needs an enabled toll block")
    todo = toll.unsourced([])
    if todo:
        raise ValueError(f"toll: {todo} still TODO(param), no share can be read (project rule 3)")
    if not toll.reads_shares:
        # no distance toll in this country (unsourced() refuses a per-km rate other than 0): share 0
        return TollShares(
            share_by_vehicle={m: 0.0 for m in model_ids},
            source_by_vehicle={m: "no_distance_toll" for m in model_ids},
            local_id_by_vehicle={},
            file=None,
            file_sha256=None,
            column=None,
            forwarder=None,
            depot_mean=0.0,
            n_tracks_by_vehicle={m: None for m in model_ids},
        )
    root = Path.cwd() if root is None else Path(root)
    share_path = Path(toll.tolled_share_file)
    if not share_path.is_absolute():
        share_path = root / share_path
    if not share_path.is_file():
        raise FileNotFoundError(f"toll.tolled_share_file {share_path} not found (scripts/toll_share_from_db.py, D31)")

    vmap = read_vehicle_map(log_path)
    forwarders = set(vmap["freight_forwarder"].astype(str))
    if forwarders != {str(toll.forwarder)}:
        raise ValueError(
            f"vehicle map of {Path(log_path).name} is for forwarder {sorted(forwarders)}, the "
            f"config says toll.forwarder {toll.forwarder!r}"
        )
    local_of = dict(zip(vmap["model_id"], vmap["vehicle_id"]))
    unknown = [m for m in model_ids if m not in local_of]
    if unknown:
        raise ValueError(f"model trucks {unknown} are not in the vehicle map {vehicle_map_path(log_path)}")

    df = pd.read_csv(share_path)
    for col in ("vehicle_id", toll.share_column):
        if col not in df.columns:
            raise ValueError(f"{share_path}: column {col!r} missing")
    if df["vehicle_id"].duplicated().any():
        raise ValueError(f"{share_path}: a vehicle_id occurs twice")
    values = pd.to_numeric(df[toll.share_column], errors="coerce")
    bad = df.loc[~values.between(0.0, 1.0), "vehicle_id"].tolist()
    if bad:
        raise ValueError(f"{share_path}: {toll.share_column} not a share in [0, 1] for vehicle_id {bad}")
    by_local = dict(zip(df["vehicle_id"].astype(int), values.astype(float)))
    n_tracks = dict(zip(df["vehicle_id"].astype(int), df["n_tracks"])) if "n_tracks" in df.columns else {}
    depot_mean = float(values.mean()) if len(values) else math.nan

    shares: Dict[str, float] = {}
    sources: Dict[str, str] = {}
    missing = []
    for mid in model_ids:
        local = int(local_of[mid])
        if local in by_local:
            shares[mid] = by_local[local]
            sources[mid] = "measured"
        elif toll.missing_truck == "depot_mean" and math.isfinite(depot_mean):
            shares[mid] = depot_mean
            sources[mid] = "depot_mean"
        else:
            missing.append(f"{mid} (vehicle_id {local})")
    if missing:
        raise ValueError(
            f"{share_path}: no {toll.share_column} for {missing}. Wait for the final file, or set "
            "toll.missing_truck 'depot_mean' explicitly in a config (documented fallback)."
        )
    return TollShares(
        share_by_vehicle=shares,
        source_by_vehicle=sources,
        local_id_by_vehicle={m: int(local_of[m]) for m in model_ids},
        file=Path(toll.tolled_share_file).as_posix(),
        file_sha256=_sha256(share_path),
        column=toll.share_column,
        forwarder=str(toll.forwarder),
        depot_mean=depot_mean,
        n_tracks_by_vehicle={
            m: (int(n_tracks[local_of[m]]) if int(local_of[m]) in n_tracks else None) for m in model_ids
        },
    )


def toll_terms_by_vehicle(
    plan_stage: Mapping[str, str],
    annual_km_by_vehicle: Mapping[str, float],
    share_by_vehicle: Mapping[str, float],
    diesel_rate: float,
    bet_rate: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
    diesel_levy: float = 0.0,
    bet_levy: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """THE toll arithmetic. Per truck of `plan_stage` ({vehicle_id: 'ICET' | 'BET'}): its toll in
    the stage, undiscounted (annual toll x stage years) and discounted (end of each year inside the
    stage like the diesel fuel, D41 b, then `to_base`). The term of the other drivetrain is 0.0.
    The annual toll is km x share x rate per km plus the time-based charge of the drivetrain
    (diesel_levy, bet_levy, EUR per truck and year, 0 without one).
    A truck without km or without share raises, there is no silent zero."""
    years = _whole_years(stage_duration_years)
    annuity = acc_discount_factor(years, wacc, occurs_at_begin=False)
    out: Dict[str, Dict[str, float]] = {}
    for vid, powertrain in plan_stage.items():
        if powertrain not in (ICET, BET):
            raise ValueError(f"{vid}: unknown powertrain {powertrain!r}")
        if vid not in annual_km_by_vehicle or vid not in share_by_vehicle:
            raise ValueError(f"toll: {vid} has no annual km or no tolled share")
        share = float(share_by_vehicle[vid])
        per_year = float(annual_km_by_vehicle[vid]) * share * (diesel_rate if powertrain == ICET else bet_rate)
        per_year += float(diesel_levy if powertrain == ICET else bet_levy)
        undiscounted = per_year * years
        discounted = per_year * annuity * to_base
        diesel = powertrain == ICET
        out[vid] = {
            "tolled_share": share,
            "toll_diesel_eur": undiscounted if diesel else 0.0,
            "toll_diesel_discounted_eur": discounted if diesel else 0.0,
            "toll_bet_eur": 0.0 if diesel else undiscounted,
            "toll_bet_discounted_eur": 0.0 if diesel else discounted,
        }
    return out


def toll_stage_terms(
    per_vehicle: Mapping[str, Mapping[str, float]],
    diesel_rate: float,
    bet_rate: float,
    diesel_levy: float = 0.0,
    bet_levy: float = 0.0,
) -> Dict[str, float]:
    """Stage fields: the sums of toll_terms_by_vehicle, so the records add up to them exactly. The
    two charge rates per vehicle and year are reported only when one of them is not 0."""

    def total(key):
        return float(sum(v[key] for v in per_vehicle.values()))

    out = {
        k: total(k)
        for k in ("toll_diesel_eur", "toll_diesel_discounted_eur", "toll_bet_eur", "toll_bet_discounted_eur")
    }
    out["toll_discounted_eur"] = out["toll_diesel_discounted_eur"] + out["toll_bet_discounted_eur"]
    out["toll_diesel_rate_eur_per_km"] = float(diesel_rate)
    out["toll_bet_rate_eur_per_km"] = float(bet_rate)
    if diesel_levy != 0.0 or bet_levy != 0.0:
        out["toll_diesel_levy_eur_per_vehicle_year"] = float(diesel_levy)
        out["toll_bet_levy_eur_per_vehicle_year"] = float(bet_levy)
    return out


def toll_savings_by_vehicle(
    annual_km_by_vehicle: Mapping[str, float],
    share_by_vehicle: Mapping[str, float],
    diesel_rate: float,
    bet_rate: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
    diesel_levy: float = 0.0,
    bet_levy: float = 0.0,
) -> Dict[str, float]:
    """D55: what each truck saves on toll in the stage as a BET instead of an ICET, in EUR of the
    base year: its diesel toll minus its BET toll, both from toll_terms_by_vehicle (the function the
    stage terms and therefore the order check M2 use), time-based charges included."""
    ids = list(annual_km_by_vehicle)
    args = (
        annual_km_by_vehicle,
        share_by_vehicle,
        diesel_rate,
        bet_rate,
        stage_duration_years,
        wacc,
        to_base,
        diesel_levy,
        bet_levy,
    )
    as_icet = toll_terms_by_vehicle({v: ICET for v in ids}, *args)
    as_bet = toll_terms_by_vehicle({v: BET for v in ids}, *args)
    return {v: as_icet[v]["toll_diesel_discounted_eur"] - as_bet[v]["toll_bet_discounted_eur"] for v in ids}
