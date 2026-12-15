"""Smoke tests for tandem.plan.compare — the largest module without prior tests (R6).

Not a correctness suite: no real sensitivity-sweep runs exist yet (see REQUESTS.md,
D2/D3/D4 block the main runs). What this guards is the thing new code could actually
break: that the house-style tornado renders without crashing and stays leer-tauglich
(no runs = "awaiting runs", never a guessed number) instead of raising or silently
drawing a bar for a variant that was never measured.
"""

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from tandem.plan.compare import extract_summary_metrics, plot_tornado


def _run(npv, capex, co2, fleet_electrified=6):
    results = {
        "2025": {
            "npv": npv,
            "capex_prj": capex,
            "co2_sim_kg": co2,
            "pv_size_total": 100_000,
            "ess_size_total": 200_000,
            "grid_size_total": 300_000,
            "fleet_electrified": fleet_electrified,
        },
        "2050": {
            "npv": npv,
            "capex_prj": capex,
            "co2_sim_kg": co2,
            "pv_size_total": 150_000,
            "ess_size_total": 250_000,
            "grid_size_total": 350_000,
            "fleet_electrified": fleet_electrified,
        },
    }
    return pd.DataFrame(), results


class TestExtractSummaryMetrics:
    def test_reads_final_stage_fleet_electrified(self):
        m = extract_summary_metrics(*_run(1000, 500, 10, fleet_electrified=9))
        assert m["fleet_electrified_final"] == 9

    def test_sums_across_stages(self):
        m = extract_summary_metrics(*_run(1000, 500, 10))
        assert m["npv_total"] == 2000
        assert m["capex_total"] == 1000


class TestPlotTornado:
    def test_no_runs_is_leer_tauglich_not_a_crash(self):
        fig, axes = plot_tornado({}, None)
        assert axes.shape == (2, 2)
        for ax in axes.flat:
            assert not ax.patches

    def test_single_condition_draws_solid_bars_only(self):
        runs = {
            "base": _run(1000, 500, 10),
            "grid_tariff_low": _run(900, 500, 10),
            "grid_tariff_high": _run(1200, 500, 10),
        }
        fig, axes = plot_tornado(runs, None)
        ax = axes.flat[0]  # NPV total
        assert len(ax.patches) == 2  # low + high, without-CO2 bars only
        assert ax.get_yticklabels()

    def test_both_conditions_draw_solid_and_dashed_bars(self):
        runs_no = {
            "base": _run(1000, 500, 10),
            "grid_tariff_low": _run(900, 500, 10),
            "grid_tariff_high": _run(1200, 500, 10),
        }
        runs_co = {
            "base": _run(1100, 500, 8),
            "grid_tariff_low": _run(1000, 500, 8),
            "grid_tariff_high": _run(1300, 500, 8),
        }
        fig, axes = plot_tornado(runs_no, runs_co)
        ax = axes.flat[0]
        assert len(ax.patches) == 4  # low/high x with/without CO2

    def test_missing_variant_is_skipped_not_guessed(self):
        runs = {"base": _run(1000, 500, 10), "grid_tariff_low": _run(900, 500, 10)}
        fig, axes = plot_tornado(runs, None)
        ax = axes.flat[0]
        assert len(ax.patches) == 1  # only 'low' exists, 'high' must not be invented
