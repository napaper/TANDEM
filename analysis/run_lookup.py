"""run_lookup.py: resolve a run folder from variant and series, verify the manifest run ID.

Why. The analysis scripts used to point at fixed folders such as runs/depot_a_base. After a new series is
collected, that folder holds a different model version than the script (and its figure label) assumes, and
the script reads the wrong series without a message. This helper makes the series part of every lookup.

Convention (rule 1, the internal run register, the run collection procedure)
    * A run folder is runs/<variant>/ and its manifest.yaml carries the run ID
      <YYYY-MM-DD>_<variant>_<series>, for example 2026-11-11_depot_a_base_v4.0. The local runs/<variant>/
      always holds the series collected last (after /collect of v4.0 that is v4.0).
    * Before a new series is collected, the previous folders are moved (never deleted) to
      runs/_archive/<date>_vor_<series>/<variant>/. This helper looks there as a fallback, newest archive
      first, so a script pinned to an older series (v3.1, v3.3, v3.11, v3.12) still finds its run after
      v4.0 has replaced it in runs/<variant>/.
    * A folder counts only if its manifest run_id matches <date>_<variant>_<series> exactly. Anything else
      raises SeriesMismatch, with the run ID that was found. There is no fallback to "some other series".
    * the internal run register is the register. resolve_run() reports whether the run ID is listed there in a table
      row (in_index). A series that has not been entered into INDEX yet resolves, but is flagged, because
      a number from an unlisted run must not enter the manuscript (project rule 1).

Mixed series (D119 a, 2026-11-12). The paper series is v4.0 for Depot A and B and v4.9 for Depot C (src unchanged for A
and B,
only Depot C was recomputed; v4.2 until 2026-11-17, D152 to D154). Every ``series`` argument of this module and of all
analysis scripts therefore also
accepts a series SPEC: ``v4.0,C=v4.9`` means base series v4.0 and, for the variants of depot C (prefix uk_depot_c),
series v4.9. Depot letters: A = depot_a, B = depot_b, C = uk_depot_c. The manifest run ID of every folder is still
verified, against the series that applies to its depot. PAPER_SERIES is that spec and the default. A plain tag such
as ``v4.0`` keeps its old meaning (all depots v4.0, Depot C then comes from the archive). Output folders of a spec
are named by series_dir_name(): ``v4.0_C-v4.9_series``.

Public API
    DEFAULT_SERIES                           the series the paper is built on (PAPER_SERIES)
    parse_series(spec) / effective_series(variant, spec) / series_dir_name(spec)   mixed series specs, see below
    resolve_run(variant, series, runs_dir)   -> RunRef (folder, run_id, manifest, in_index, from_archive)
    resolve_folder(variant_or_path, series, runs_dir)   -> Path, for scripts that only need the folder
    pin(variant, series, runs_dir)           -> Path, for figures pinned to a frozen historic series
    resolve_by_run_id(run_id, runs_dir)      -> RunRef, by full run ID
    local_variants(series, runs_dir)         -> {variant: RunRef} of all runs of the series found locally
    series_of(run_id)                        -> 'v4.0'
CLI (diagnostics): python analysis/run_lookup.py --series v4.0 [--variant depot_a_base]

Reads only runs/. Creates no run.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAPER_SERIES = "v4.0,C=v4.9"
DEFAULT_SERIES = PAPER_SERIES
DEPOT_PREFIX = {"A": "depot_a", "B": "depot_b", "C": "uk_depot_c"}
TAG_RE = re.compile(r"^v\d+\.\d+$")
SERIES_RE = re.compile(r"^v\d+\.\d+(,[ABC]=v\d+\.\d+)*$")
RUN_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_(?P<variant>[A-Za-z0-9_]+?)_(?P<series>v\d+\.\d+)$")
_INDEX_ID_RE = re.compile(r"`(\d{4}-\d{2}-\d{2}_[A-Za-z0-9_]+?_v\d+\.\d+)`")
_INDEX_PATH_RE = re.compile(r"`(runs/[^`]+?)/?`")


class RunLookupError(RuntimeError):
    """The run folder is absent or unreadable."""


class SeriesMismatch(RunLookupError):
    """A folder exists but its manifest run ID is not <date>_<variant>_<series>."""


@dataclass(frozen=True)
class RunRef:
    """Resolved run folder of one variant in one series, with its manifest and register flags.

    ``in_index`` tells whether the run ID appears in a table row of the internal run register, ``from_archive`` whether
    the folder was found under runs/_archive/ instead of runs/<variant>/.
    """

    variant: str
    series: str
    folder: Path
    run_id: str
    manifest: dict
    in_index: bool
    from_archive: bool

    def __str__(self) -> str:
        return f"{self.run_id} ({self.folder})"


def parse_series(spec: str) -> tuple[str, dict]:
    """'v4.0,C=v4.9' -> ('v4.0', {'uk_depot_c': 'v4.9'}). A plain tag has no overrides."""
    if not SERIES_RE.match(spec):
        raise ValueError(f"series must look like 'v4.0' or 'v4.0,C=v4.9', got {spec!r}")
    base, *rest = spec.split(",")
    return base, {DEPOT_PREFIX[x.split("=")[0]]: x.split("=")[1] for x in rest}


def _is_depot_variant(variant: str, prefix: str) -> bool:
    return variant == prefix or variant.startswith(prefix + "_")


def effective_series(variant: str, spec: str) -> str:
    """The single series tag that applies to ``variant`` under ``spec``."""
    base, over = parse_series(spec)
    for prefix, tag in over.items():
        if _is_depot_variant(variant, prefix):
            return tag
    return base


def series_tags(spec: str) -> list[str]:
    """All series tags of a spec, base first: 'v4.0,C=v4.9' -> ['v4.0', 'v4.9']."""
    base, over = parse_series(spec)
    return [base] + [t for t in over.values() if t != base]


def series_dir_name(spec: str) -> str:
    """Folder stem of the outputs, analysis/validation/<stem>_series.

    'v4.0' -> 'v4.0', 'v4.0,C=v4.9' -> 'v4.0_C-v4.9'."""
    base, over = parse_series(spec)
    inv = {v: k for k, v in DEPOT_PREFIX.items()}
    return base + "".join(f"_{inv[p]}-{t}" for p, t in over.items())


def series_of(run_id: str) -> str:
    """Return the series tag contained in a run ID, raise ValueError if ``run_id`` is not a run ID."""
    m = RUN_ID_RE.match(run_id)
    if not m:
        raise ValueError(f"not a run ID: {run_id!r}")
    return m.group("series")


def _runs_dir(runs_dir) -> Path:
    p = Path(runs_dir) if runs_dir is not None else RUNS
    return p if p.is_absolute() else ROOT / p


def _manifest(folder: Path) -> dict | None:
    f = folder / "manifest.yaml"
    if not f.is_file():
        return None
    m = yaml.safe_load(f.read_text(encoding="utf-8"))
    return m if isinstance(m, dict) else None


def _run_id_fast(folder: Path) -> str | None:
    """run_id of manifest.yaml without parsing the whole file (the key is one of the first lines)."""
    f = folder / "manifest.yaml"
    if not f.is_file():
        return None
    with f.open(encoding="utf-8") as fh:
        for _, line in zip(range(40), fh):
            if line.startswith("run_id:"):
                return line.split(":", 1)[1].strip().strip("'\"")
    m = _manifest(folder)
    return str(m.get("run_id")) if m and m.get("run_id") is not None else None


@lru_cache(maxsize=None)
def _index_rows(index_path: str) -> dict:
    """run ID -> list of runs/ paths, from the table rows of INDEX.md (first ID of a row is its own)."""
    p = Path(index_path)
    rows: dict[str, list[str]] = {}
    if not p.is_file():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        ids = _INDEX_ID_RE.findall(line)
        if line.lstrip().startswith("|") and ids:
            paths = [x for x in _INDEX_PATH_RE.findall(line) if not x.endswith(".log")]
            rows.setdefault(ids[0], []).extend(paths)
    return rows


def _in_index(runs_dir: Path, run_id: str) -> bool:
    return run_id in _index_rows(str(runs_dir / "INDEX.md"))


def _candidates(runs_dir: Path, variant: str):
    yield runs_dir / variant, False
    arch = runs_dir / "_archive"
    if arch.is_dir():
        for d in sorted((x for x in arch.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True):
            yield d / variant, True


def resolve_run(variant: str, series: str, runs_dir=None) -> RunRef:
    """Folder of ``variant`` in ``series``, manifest run ID verified. Raises RunLookupError/SeriesMismatch."""
    series = effective_series(variant, series)  # also validates the spec
    rd = _runs_dir(runs_dir)
    want = re.compile(r"^\d{4}-\d{2}-\d{2}_" + re.escape(variant) + "_" + re.escape(series) + r"$")
    seen = []
    for folder, arch in _candidates(rd, variant):
        if not folder.is_dir():
            continue
        rid = _run_id_fast(folder)
        if rid and want.match(rid):
            return RunRef(variant, series, folder, rid, _manifest(folder), _in_index(rd, rid), arch)
        seen.append(
            f"{folder.relative_to(rd) if folder.is_relative_to(rd) else folder}: "
            f"{'no manifest.yaml' if rid is None else 'run_id ' + rid}"
        )
    if seen:
        raise SeriesMismatch(f"variant {variant!r} is not available in series {series}; found {'; '.join(seen)}")
    raise RunLookupError(f"variant {variant!r}: no folder in {rd} or {rd / '_archive'}")


def resolve_by_run_id(run_id: str, runs_dir=None) -> RunRef:
    """Resolve the folder of a full run ID and check that the folder carries exactly that run ID.

    Raises ValueError for a malformed run ID and SeriesMismatch if the folder holds the same variant and
    series with a different date.
    """
    m = RUN_ID_RE.match(run_id)
    if not m:
        raise ValueError(f"not a run ID: {run_id!r}")
    ref = resolve_run(m.group("variant"), m.group("series"), runs_dir)
    if ref.run_id != run_id:
        raise SeriesMismatch(f"{run_id}: folder {ref.folder} carries {ref.run_id} (other date)")
    return ref


def resolve_folder(variant_or_path, series: str | None, runs_dir=None) -> Path:
    """Folder for a script argument. A string with a path separator is a CLI override and is returned as is,
    unchecked. A bare variant name is resolved in ``series`` and its manifest run ID is verified. series None
    (``--series any``) switches the check off and returns <runs_dir>/<variant>."""
    s = str(variant_or_path)
    if "/" in s or "\\" in s or Path(s).is_absolute():
        return Path(s)
    if series is None:
        return _runs_dir(runs_dir) / s
    return resolve_run(s, series, runs_dir).folder


def pin(variant: str, series: str, runs_dir=None) -> Path:
    """Folder of ``variant`` in a frozen ``series``. For figure scripts whose input is a fixed historic series
    (v3.1, v3.3, v3.11): the folder is found in runs/ or in the archive, and a wrong series raises."""
    return resolve_run(variant, series, runs_dir).folder


def _local_variants_tag(series: str, rd: Path, include_archive: bool) -> dict:
    out: dict[str, RunRef] = {}
    roots = [(rd, False)]
    arch = rd / "_archive"
    if include_archive and arch.is_dir():
        roots += [
            (d, True) for d in sorted((x for x in arch.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True)
        ]
    for root, is_arch in roots:
        for mf in sorted(root.glob("*/manifest.yaml")):
            rid = _run_id_fast(mf.parent) or ""
            mm = RUN_ID_RE.match(rid)
            if (
                mm
                and mm.group("series") == series
                and mm.group("variant") == mf.parent.name
                and mf.parent.name not in out
            ):
                out[mf.parent.name] = RunRef(
                    mf.parent.name, series, mf.parent, rid, _manifest(mf.parent), _in_index(rd, rid), is_arch
                )
    return out


def local_variants(series: str, runs_dir=None, include_archive: bool = False) -> dict:
    """All runs of ``series`` (tag or spec) found locally by variant: runs/<variant>/ and, with include_archive,
    the archives (newest first). Under a spec each depot contributes the runs of its own series."""
    rd = _runs_dir(runs_dir)
    base, over = parse_series(series)
    out = {
        v: r
        for v, r in _local_variants_tag(base, rd, include_archive).items()
        if not any(_is_depot_variant(v, p) for p in over)
    }
    for prefix, tag in over.items():
        out.update(
            {v: r for v, r in _local_variants_tag(tag, rd, include_archive).items() if _is_depot_variant(v, prefix)}
        )
    return out


def add_argument_series(ap: argparse.ArgumentParser, default: str = DEFAULT_SERIES) -> None:
    """Common --series option of the analysis scripts."""
    ap.add_argument(
        "--series",
        default=default,
        help=f"series tag the run folders must belong to (default {default}). The manifest run ID "
        "of every folder is checked. 'any' switches the check off.",
    )


def series_or_none(value: str) -> str | None:
    """Map the --series value 'any' to None (series check off), return any other value unchanged."""
    return None if value == "any" else value


def main(argv=None) -> int:
    """Command line entry: print the run resolved for --variant, or all local runs of --series.

    Returns the exit code: 0 on success, 1 if the lookup fails or no run of the series is found.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", default=DEFAULT_SERIES)
    ap.add_argument("--variant")
    ap.add_argument("--runs-dir")
    ap.add_argument("--archive", action="store_true", help="also search runs/_archive/")
    a = ap.parse_args(argv)
    if a.variant:
        try:
            r = resolve_run(a.variant, a.series, a.runs_dir)
        except RunLookupError as exc:
            print(f"run_lookup: {exc}", file=sys.stderr)
            return 1
        print(
            f"{r.run_id}\t{r.folder}\tindex={'yes' if r.in_index else 'NO'}\t"
            f"archive={'yes' if r.from_archive else 'no'}"
        )
        return 0
    runs = local_variants(a.series, a.runs_dir, a.archive)
    for v, r in sorted(runs.items()):
        print(
            f"{r.run_id}\t{r.folder}\tindex={'yes' if r.in_index else 'NO'}\t"
            f"archive={'yes' if r.from_archive else 'no'}"
        )
    print(f"{len(runs)} runs of series {a.series}", file=sys.stderr)
    return 0 if runs else 1


if __name__ == "__main__":
    sys.exit(main())
