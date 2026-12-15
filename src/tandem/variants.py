"""Config chain of a depot for the stage commands that need parameters without running the plan (analyze, rank).

The plan stage runs named variants (``scripts/run_variant.py``, ``tandem plan --list``): a stack of YAML configs
plus a scenario template. The screening stages read the same stack, so their parameters are the plan's:
``--variant <name>`` names it, the default is ``<depot>_base`` (``example`` -> ``example_base``). ``--config`` gives an
explicit chain instead (paths from the repository root), the scenario template is then the depot's
``scenarios/base.csv``.
"""

from __future__ import annotations

import runpy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ConfigChain:
    """Config chain of a variant: name, config files in chain order and scenario template."""

    name: str  # variant name, or "custom" for --config
    configs: List[Path]  # absolute paths, in chain order
    scenario: Path  # scenario template


def variants() -> dict:
    """VARIANTS of scripts/run_variant.py (read without running it)."""
    return runpy.run_path(str(ROOT / "scripts" / "run_variant.py"), run_name="tandem_variants")["VARIANTS"]


def resolve_chain(depot, variant: Optional[str] = None, configs: Optional[Sequence[str]] = None) -> ConfigChain:
    """The config chain and template for `depot` (tandem.depots.Depot)."""
    if configs:
        paths = [Path(c) if Path(c).is_absolute() else ROOT / c for c in configs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"config files not found: {missing}")
        return ConfigChain("custom", paths, depot.scenario)
    name = variant or f"{depot.name}_base"
    known = variants()
    if name not in known:
        raise ValueError(
            f"no variant '{name}' in scripts/run_variant.py. Give --variant <name> "
            "(tandem plan --list) or an explicit --config chain."
        )
    spec = known[name]
    scenario = ROOT / spec["scenario"] if "scenario" in spec else depot.scenario
    return ConfigChain(name, [ROOT / c for c in spec["configs"]], scenario)


def load_config(chain: ConfigChain):
    """MultiStageConfig of the chain (tandem.plan.config_loader)."""
    from tandem.plan.config_loader import MultiStageConfig

    return MultiStageConfig.from_yaml_chain([str(p) for p in chain.configs])


def add_chain_args(parser) -> None:
    """Add the --variant and --config options to an argument parser."""
    parser.add_argument(
        "--variant",
        default=None,
        help="plan variant whose config chain supplies the parameters (default: <depot>_base)",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        metavar="YAML",
        help="explicit config chain instead of a variant, repeat in chain order",
    )
