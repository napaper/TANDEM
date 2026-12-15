"""Shared utilities for multi-stage optimization."""

from pathlib import Path

import pandas as pd


def infer_freq_str(index):
    """``pd.infer_freq`` as a string on every pandas 3.x. From pandas 3.1 ``infer_freq`` warns that it will return an
    offset object, the option that switches to that behaviour does not exist in 3.0. Returns None for an irregular
    index, as ``infer_freq`` does."""
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            freq = pd.infer_freq(index)
    except (KeyError, pd.errors.OptionError):
        freq = pd.infer_freq(index)
    if freq is None or isinstance(freq, str):
        return freq
    return freq.freqstr


def shown_path(path) -> str:
    """Path as printed on the console: relative to the working directory when inside it."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def get_unit(block_name: str) -> str:
    """
    Get display unit for block type.

    Parameters
    ----------
    block_name : str
        Name of the block (e.g., 'pv1', 'ess1', 'ev_system')

    Returns
    -------
    str
        Display unit: 'kWp' for PV, 'kWh' for ESS/battery, 'vehicles' for EV, 'W' otherwise
    """
    if "pv" in block_name.lower():
        return "kWp"
    elif "ess" in block_name.lower() or "battery" in block_name.lower():
        return "kWh"
    elif "ev" in block_name.lower() or "vehicle" in block_name.lower():
        return "vehicles"
    elif "grid" in block_name.lower():
        return "kW"
    else:
        return "W"
