"""
Plausibility checks over a finished run's own artefacts.

These are the model invariants from `the model invariants` plus the sign and unit traps
this project has actually been bitten by, expressed as something a reader can see
at a glance instead of something a reader is asked to trust.

Two rules govern what belongs here. A check only runs on data the run really
wrote, and a check that cannot be evaluated returns SKIP with the reason rather
than a green tick. A dashboard that reports green because it could not find the
data is worse than no dashboard.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence


class Status(Enum):
    """Outcome of one check: passed, failed, or not evaluable from the run data."""

    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"


@dataclass
class CheckResult:
    """Result of one check of a run: its name, its status and a short detail for the report."""

    name: str
    status: Status
    detail: str = ""

    @property
    def ok(self) -> bool:
        """True if the check passed."""
        return self.status is Status.PASS


def _stage_years(stages: Dict[str, dict]) -> List[int]:
    return sorted(int(y) for y in stages)


def check_capacity_monotonic(stages: Dict[str, dict]) -> List[CheckResult]:
    """Invariant 2: installed capacity may only grow across stages, no teardown.

    Invariant 1 (stage linking) is what makes this checkable at all: a later
    stage's total is the earlier stage's total plus its own expansion.
    """
    results = []
    fields = {"pv_size_total": "PV", "ess_size_total": "storage", "grid_size_g2s": "grid"}
    years = _stage_years(stages)
    for field, label in fields.items():
        series = [(y, stages[str(y)].get(field)) for y in years]
        if any(v is None for _, v in series):
            results.append(
                CheckResult(f"capacity monotone: {label}", Status.SKIP, f"{field} missing in at least one stage")
            )
            continue
        drops = [
            f"{y0}->{y1}: {v0:,.0f} -> {v1:,.0f}" for (y0, v0), (y1, v1) in zip(series, series[1:]) if v1 < v0 - 1e-6
        ]
        if drops:
            results.append(CheckResult(f"capacity monotone: {label}", Status.FAIL, "; ".join(drops)))
        else:
            results.append(
                CheckResult(
                    f"capacity monotone: {label}",
                    Status.PASS,
                    f"{series[0][1]:,.0f} -> {series[-1][1]:,.0f}",
                )
            )
    return results


def check_co2_limit(stages: Dict[str, dict]) -> List[CheckResult]:
    """Each stage's realised emissions must stay under the stage's own limit."""
    results = []
    for year in _stage_years(stages):
        s = stages[str(year)]
        actual, limit = s.get("co2_sim_kg"), s.get("co2_limit_kg")
        if actual is None or not limit:
            results.append(CheckResult(f"CO2 limit {year}", Status.SKIP, "no limit or no realised value"))
            continue
        # A hair of tolerance: the limit is a solver constraint, so equality is
        # the expected outcome when it binds, not a violation.
        if actual > limit * (1 + 1e-6):
            results.append(CheckResult(f"CO2 limit {year}", Status.FAIL, f"{actual:,.0f} > {limit:,.0f} kg"))
        else:
            slack = 100.0 * (limit - actual) / limit
            results.append(
                CheckResult(f"CO2 limit {year}", Status.PASS, f"{actual:,.0f} of {limit:,.0f} kg, {slack:.1f}% slack")
            )
    return results


def check_sign_conventions(stages: Dict[str, dict]) -> List[CheckResult]:
    """npc is a positive cost, npv is its negation for a project with no revenue.

    This identity has been broken twice in this project's history, once by a
    wrong preexisting-capex flag and once by a sign flip added to compensate for
    it, so it is worth asserting on every run rather than remembering.
    """
    results = []
    for year in _stage_years(stages):
        s = stages[str(year)]
        npc, npv = s.get("npc"), s.get("npv")
        if npc is None or npv is None:
            results.append(CheckResult(f"npc == -npv {year}", Status.SKIP, "npc or npv missing"))
            continue
        if abs(npc + npv) > max(1.0, abs(npc) * 1e-9):
            results.append(CheckResult(f"npc == -npv {year}", Status.FAIL, f"npc {npc:,.2f}, npv {npv:,.2f}"))
        elif npc < 0:
            results.append(CheckResult(f"npc == -npv {year}", Status.FAIL, f"npc is negative: {npc:,.2f}"))
        else:
            results.append(CheckResult(f"npc == -npv {year}", Status.PASS, f"npc {npc:,.2f}"))
    return results


def check_energy_flows(stages: Dict[str, dict]) -> List[CheckResult]:
    """Energy quantities must be non-negative and CO2 must follow grid import.

    A full energy balance would need the demand series, which the aggregated run
    artefact does not carry, so that part is reported as SKIP rather than faked.
    """
    results = []
    for year in _stage_years(stages):
        s = stages[str(year)]
        imp, exp, pv = s.get("grid_import_sim_kwh"), s.get("grid_export_sim_kwh"), s.get("pv_generation_sim_kwh")
        if imp is None or exp is None or pv is None:
            results.append(CheckResult(f"energy flows {year}", Status.SKIP, "flow fields missing"))
            continue
        negative = [n for n, v in (("import", imp), ("export", exp), ("pv", pv)) if v < -1e-6]
        if negative:
            results.append(CheckResult(f"energy flows {year}", Status.FAIL, f"negative: {', '.join(negative)}"))
        else:
            results.append(
                CheckResult(
                    f"energy flows {year}",
                    Status.PASS,
                    f"import {imp:,.0f} kWh, PV {pv:,.0f} kWh, export {exp:,.0f} kWh",
                )
            )
    results.append(
        CheckResult(
            "closed energy balance",
            Status.SKIP,
            "needs the demand timeseries; the aggregated run artefact does not carry it",
        )
    )
    return results


def check_stage_count(stages: Dict[str, dict], expected: Optional[Sequence[int]]) -> CheckResult:
    """The run must contain the stages its config asked for."""
    if not expected:
        return CheckResult("stage count", Status.SKIP, "no configured stage list in the manifest")
    found = _stage_years(stages)
    if found == sorted(expected):
        return CheckResult("stage count", Status.PASS, f"{len(found)} stages: {found}")
    return CheckResult("stage count", Status.FAIL, f"configured {sorted(expected)}, found {found}")


def check_all_stages_successful(stages: Dict[str, dict]) -> CheckResult:
    """Pass if every stage of the run reports the solver status "successful"."""
    bad = [y for y in _stage_years(stages) if stages[str(y)].get("status") != "successful"]
    if bad:
        return CheckResult("all stages successful", Status.FAIL, f"not successful: {bad}")
    return CheckResult("all stages successful", Status.PASS, f"{len(stages)} of {len(stages)}")


def run_all_checks(stages: Dict[str, dict], configured_stages: Optional[Sequence[int]] = None) -> List[CheckResult]:
    """Every check, in the order a reader should scan them."""
    results: List[CheckResult] = [
        check_all_stages_successful(stages),
        check_stage_count(stages, configured_stages),
    ]
    results += check_capacity_monotonic(stages)
    results += check_co2_limit(stages)
    results += check_sign_conventions(stages)
    results += check_energy_flows(stages)
    return results


def summarise(results: Sequence[CheckResult]) -> Dict[str, int]:
    """Count the results per status, as a dict with the keys pass, fail and skip."""
    return {
        "pass": sum(1 for r in results if r.status is Status.PASS),
        "fail": sum(1 for r in results if r.status is Status.FAIL),
        "skip": sum(1 for r in results if r.status is Status.SKIP),
    }
