"""Locate the input files of a depot for the stage commands (D185).

A depot is one folder with a fixed layout (see DATA.md):

    <depot folder>/
        raw/telematics.csv[.gz|.xz] stage 1 input: raw positions per truck (optional for the paper depots)
        raw/sites.csv               depot geofence and known stop sites with their location class
        depot.yaml                  settings of stages 1 and 3: time zone, holidays, observed window, charging
                                    opportunities away from the depot, vehicle map label (optional, CLI flags win)
        trips.csv                   stage 1 output and stage 3 input: one row per trip
        toll_shares.csv             tolled share of the distance per truck
        scenarios/base.csv          REVOL-E-TION scenario template of the depot
        timeseries/bev_log.csv      stage 3 output: the vehicle log the plan stage reads

``--depot example`` is the synthetic example depot under ``examples/example_depot/``. Any other name is looked
up under ``data/processed/inputs/<name>/`` (not in git), and ``--depot-dir <path>`` points at any folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KNOWN = {"example": ROOT / "examples" / "example_depot"}
DATA_INPUTS = ROOT / "data" / "processed" / "inputs"


@dataclass(frozen=True)
class Depot:
    """One depot folder with the fixed file layout of the module docstring."""

    name: str
    folder: Path

    @property
    def raw_dir(self) -> Path:
        """Folder of the raw stage 1 inputs."""
        return self.folder / "raw"

    @property
    def raw_telematics(self) -> Path:
        """Raw telematics file, the first existing of .csv.xz, .csv.gz and .csv, else the .csv.gz path."""
        for name in ("telematics.csv.xz", "telematics.csv.gz", "telematics.csv"):
            if (self.raw_dir / name).exists():
                return self.raw_dir / name
        return self.raw_dir / "telematics.csv.gz"

    @property
    def sites(self) -> Path:
        """Sites file with the depot geofence and known stop sites."""
        return self.raw_dir / "sites.csv"

    @property
    def trips(self) -> Path:
        """Trip table, the stage 1 output."""
        return self.folder / "trips.csv"

    @property
    def toll_shares(self) -> Path:
        """Tolled share of the distance per truck."""
        return self.folder / "toll_shares.csv"

    @property
    def scenario(self) -> Path:
        """REVOL-E-TION scenario template of the depot."""
        return self.folder / "scenarios" / "base.csv"

    @property
    def bev_log(self) -> Path:
        """Vehicle log the plan stage reads."""
        return self.folder / "timeseries" / "bev_log.csv"

    @property
    def settings_file(self) -> Path:
        """Path of the depot.yaml settings file."""
        return self.folder / "depot.yaml"

    def settings(self) -> dict:
        """The depot.yaml of the folder as a dict, empty if the file does not exist."""
        if not self.settings_file.exists():
            return {}
        import yaml

        data = yaml.safe_load(self.settings_file.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{self.settings_file} must hold a mapping")
        return data


DEFAULT_DEPOT = "example"
"""Depot of a stage command without --depot and without --depot-dir: the synthetic example depot."""


def resolve(name: str | None = None, folder: str | Path | None = None) -> Depot:
    """Depot by name (``example`` or a folder under data/processed/inputs/) or by an explicit folder.

    With a folder the depot name is ``name`` if given, else the folder name, so ``--depot-dir X`` writes to
    ``outputs/<X.name>/``. Without either, the example depot."""
    if folder is not None:
        path = Path(folder).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"depot folder {path} not found")
        return Depot(name or path.name, path)
    if name is None:
        name = DEFAULT_DEPOT
    path = KNOWN.get(name, DATA_INPUTS / name)
    if not path.is_dir():
        raise FileNotFoundError(
            f"depot '{name}': folder {path} not found. Known: {', '.join(KNOWN)}, "
            f"or a folder under {DATA_INPUTS}, or --depot-dir <path>"
        )
    return Depot(name, path)


def depot_from_args(args, command: str) -> Depot:
    """The depot of a stage command from its --depot and --depot-dir options (``add_depot_args``), the one call
    every stage command uses. A depot that cannot be found ends the command with a one-line message."""
    try:
        return resolve(getattr(args, "depot", None), getattr(args, "depot_dir", None))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"tandem {command}: {exc}") from None


def add_depot_args(parser) -> None:
    """The two depot options every stage command takes."""
    parser.add_argument(
        "--depot",
        default=None,
        help=f"depot name (default: {DEFAULT_DEPOT}, the synthetic depot, unless --depot-dir is given)",
    )
    parser.add_argument(
        "--depot-dir",
        default=None,
        help="explicit depot folder instead of a name, outputs go to outputs/<folder name>/",
    )
