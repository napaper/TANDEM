"""Depot labels for published tables and figures.

The public repository holds only the anonymised depot keys depot_a, depot_b and uk_depot_c (Depot A, B and C),
so these helpers only format labels and write text files. They keep the interface of the internal module.
"""

from __future__ import annotations

from pathlib import Path

DEPOT_LABELS = {"depot_a": "Depot A", "depot_b": "Depot B", "uk": "Depot C"}


def depot_label(key: str) -> str:
    """Label of a depot key, e.g. ``depot_a`` or ``depot_b_180d`` -> ``Depot A`` or ``Depot B``."""
    k = key.lower()
    if k in DEPOT_LABELS:
        return DEPOT_LABELS[k]
    for name, label in DEPOT_LABELS.items():
        if k.startswith(name + "_"):
            return label
    raise KeyError(f"no label for depot key {key!r}")


def anonymise_label(text: str) -> str:
    """Return the text unchanged (the public keys are already anonymous)."""
    return text


def neutralise_region(text: str) -> str:
    """Return the text unchanged (no regional hints in the public data)."""
    return text


def internal_run_id(published: str) -> str:
    """Return the run ID unchanged (the public run IDs are the only ones)."""
    return published


def leaked_names(text: str) -> list[str]:
    """No name list ships with the public repository, so nothing is reported."""
    return []


def write_public(path, text: str, **kw) -> None:
    """Write a text file (UTF-8 by default)."""
    kw.setdefault("encoding", "utf-8")
    Path(path).write_text(text, **kw)
