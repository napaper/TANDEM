#!/usr/bin/env python3
"""Propagate the parameter master docs/parameters_matrix.csv into the configs and scenario templates.

Targeted propagation: only the value token of the target line is replaced, comments stay.
Targets in the column ziel_config:
  yaml:<path>                 -> configs/base.yaml
  yamlM:<path>                -> configs/depots/depot_a.yaml
  yaml@<file>:<path>          -> any YAML file in the repository, e.g.
                                 yaml@configs/sensitivity/pv_capex_low.yaml:technology_costs.pv.base_cost_per_w
  ovr@<file>:<block>/<key>    -> value of a scenario_overrides entry in <file>
  csv:<block>/<key>           -> scenario template of BOTH German depots (Depot A and B)
  csvM:<block>/<key>          -> Depot A only
  csvS:<block>/<key>          -> Depot B only
  ukyaml:<path>               -> configs/countries/uk.yaml (UK country layer, D44 block C)
  ukyaml:scenario_overrides <block>/<key>
                              -> scenario_overrides entry in configs/countries/uk.yaml

ukyaml targets are checked like yaml: and ovr@ and written with --write as long as the target
is a scalar. When the target is a block or a stage path (a row value such as
"0.302 / 0.223 / ..." or a formula), the row is documentation only and is skipped. A path
missing from uk.yaml altogether is reported like any other missing target.
Targets marked "(ueber Kette)" (German for "through the chain") are documentation: for the UK the value comes
through the config chain from configs/base.yaml and has its own master row there.

csv: reaches both depots. Values that differ per depot (charging power, charge point cost
per power level) are two rows with csvM: and csvS:.

When a template lacks a CSV row, --write adds it right after the last row of the same block,
else at the end of the file. New keys therefore enter a template only through the master,
never by hand. YAML keys are never added, only replaced. A missing YAML key is reported.

The templates under data/ are not in git. This script is therefore the only traceable record
of a value change there: the master row plus the commit of the master.

Rows with the status VORBEREITET (prepared) describe a decided switch that may only apply
together with other inputs (D29 and D20: 365 days starting on a Monday, C2 continuous, new
logs). They are skipped by default and applied only with --include-prepared. Afterwards set
the status of those rows to their evidence status, otherwise the row drops out of the next
comparison.

Targets under archive/ (retired sensitivity configs) are compared when the file is there. A copy without
archive/, such as the public code, reports them as skipped and still exits 0. Any other missing target is drift
and makes the script exit 1.

Without arguments: dry run, shows the planned changes only.
With --write: writes the changes.
With --include-prepared: includes the VORBEREITET rows (dry run or --write).
"""

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "docs/parameters_matrix.csv"
BASE = ROOT / "configs/base.yaml"
METZ = ROOT / "configs/depots/depot_a.yaml"
UK = ROOT / "configs/countries/uk.yaml"
VIA_CHAIN = "(ueber Kette)"
SCENARIOS = {
    "M": ROOT / "data/processed/inputs/depot_a/scenarios/base_180d.csv",
    "S": ROOT / "data/processed/inputs/depot_b/scenarios/base_180d.csv",
}
DEPOT_NAME = {"M": "depot_a", "S": "depot_b"}
PREPARED = "VORBEREITET"
# Retired configs (sensitivities of earlier series) live under archive/, which a copy of the public code does not
# carry. An absent target there is skipped and reported, not counted as drift.
ARCHIVE = "archive/"
ARCHIVED_SKIP = "archived target, archive/ is not part of this copy"


def num_eq(a, b):
    """Compare two values numerically within 1e-12, or as stripped strings if either is not a number."""
    try:
        return abs(float(a) - float(b)) < 1e-12
    except (ValueError, TypeError):
        return str(a).strip() == str(b).strip()


def is_placeholder(wert, ziel):
    """Rows without a machine target or with a value that must not be written."""
    return ziel in ("-", "") or wert == "" or wert.startswith("TODO") or wert.startswith("~") or wert == "timeseries"


def rel_is_archived(path):
    """True for a target file under archive/ of the repository."""
    try:
        rel = Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return False
    return rel.startswith(ARCHIVE)


def targets_of(ziel):
    """Which scenario templates a csv target reaches: ['M', 'S'], ['M'], ['S'] or []."""
    if ziel.startswith("csv:"):
        return ["M", "S"]
    if ziel.startswith("csvM:"):
        return ["M"]
    if ziel.startswith("csvS:"):
        return ["S"]
    return []


# ----------------------------------------------------------------------------- YAML


def yaml_locate_and_set(lines, dotted, new, do_write):
    """Find the line of a dotted key via an indent stack and replace its value.

    Returns (old_value, changed). (None, None) means the key was not found or is a
    parent node without a scalar value."""
    target = dotted.split(".")
    stack = []  # (indent, key)
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"^(\s*)([^:#\s][^:]*?):(.*)$", line.rstrip("\n"))
        if not m:
            continue
        indent = len(m.group(1))
        key = m.group(2).strip()
        rest = m.group(3)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, key))
        if [k for _, k in stack] == target:
            vm = re.match(r"^(\s*)([^#]*?)(\s*#.*)?$", rest)
            lead, oldval, comment = vm.group(1) or " ", (vm.group(2) or "").strip(), vm.group(3) or ""
            if oldval == "":
                return None, None
            if num_eq(oldval.strip("\"'"), new.strip("\"'")):
                return oldval, False
            if do_write:
                lines[i] = f"{m.group(1)}{key}:{lead}{new}{comment}\n"
            return oldval, True
    return None, None


def override_locate_and_set(lines, block, key, new, do_write):
    """Replace `value:` of the scenario_overrides item with this block and key.

    Items have the form
        - block: <block>
          key: <key>
          value: <value>   # comment
    in any order inside the item. Returns (old_value, changed) like
    yaml_locate_and_set."""
    items = []  # list of dicts {field: line index}
    current = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            continue
        m = re.match(r"^\s*(-\s+)?(block|key|value)\s*:(.*)$", line.rstrip("\n"))
        if not m:
            if not line.startswith(" ") and not line.startswith("-"):
                current = None
            continue
        if m.group(1):
            current = {}
            items.append(current)
        if current is not None:
            current[m.group(2)] = i
    for item in items:
        if {"block", "key", "value"} - set(item):
            continue

        def scalar(idx):
            rest = lines[idx].split(":", 1)[1]
            return re.match(r"^\s*([^#]*?)\s*(#.*)?$", rest.rstrip("\n")).group(1).strip().strip("\"'")

        if scalar(item["block"]) != block or scalar(item["key"]) != key:
            continue
        idx = item["value"]
        m = re.match(r"^(\s*value:)(\s*)([^#]*?)(\s*#.*)?$", lines[idx].rstrip("\n"))
        oldval = m.group(3).strip()
        if num_eq(oldval.strip("\"'"), new.strip("\"'")):
            return oldval, False
        if do_write:
            lines[idx] = f"{m.group(1)}{m.group(2) or ' '}{new}{m.group(4) or ''}\n"
        return oldval, True
    return None, None


def yaml_node_kind(path, dotted):
    """'scalar', 'block' (dict or list) or None if the dotted path does not exist."""
    import yaml

    node = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        key = next((k for k in node if str(k) == part), None)
        if key is None:
            return None
        node = node[key]
    return "block" if isinstance(node, (dict, list)) else "scalar"


# ----------------------------------------------------------------------------- CSV


class ScenarioTemplate:
    """One depot scenario template, block,key,value rows, written back verbatim."""

    def __init__(self, path):
        self.path = path
        raw = path.read_bytes()
        self.lineterminator = "\r\n" if b"\r\n" in raw else "\n"
        with open(path, newline="") as f:
            self.rows = list(csv.reader(f))

    def index(self):
        """Map (block, key) of every data row with at least three fields to its row number."""
        return {(r[0].strip(), r[1].strip()): n for n, r in enumerate(self.rows) if len(r) >= 3 and n > 0}

    def get(self, block, key):
        """Return the stripped value of the row (block, key), or None if the template has no such row."""
        n = self.index().get((block, key))
        return None if n is None else self.rows[n][2].strip()

    def set(self, block, key, value):
        """Set the value of the row (block, key) in memory.

        A missing row is inserted after the last row of the same block, or appended at the end if the block is new.
        """
        n = self.index().get((block, key))
        if n is not None:
            self.rows[n][2] = value
            return
        width = len(self.rows[0])
        new_row = [block, key, value] + [""] * (width - 3)
        same_block = [i for i, r in enumerate(self.rows) if i > 0 and r and r[0].strip() == block]
        position = (same_block[-1] + 1) if same_block else len(self.rows)
        self.rows.insert(position, new_row)

    def write(self):
        """Write all rows back to the template file with its original line terminator."""
        with open(self.path, "w", newline="") as f:
            csv.writer(f, lineterminator=self.lineterminator).writerows(self.rows)


# ----------------------------------------------------------------------------- plan


@dataclass
class Plan:
    """Result of a comparison run: value changes, missing targets and skipped rows of the master."""

    changes: list = field(default_factory=list)  # (parameter, target, old, new)
    missing: list = field(default_factory=list)  # (parameter, reason) for a target that does not exist
    skips: list = field(default_factory=list)  # (parameter, reason) for rows without a machine target


def load_master():
    """Read docs/parameters_matrix.csv and return its rows as a list of dicts."""
    with open(MASTER, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_prepared(row):
    """A decided switch that must wait for its input data, see module docstring."""
    return row.get("status", "").strip() == PREPARED


def plan(write=False, include_prepared=False):
    """Compare the master with every target. With write=True also write the targets.
    Rows with the status VORBEREITET (prepared) only take part with include_prepared=True."""
    result = Plan()
    yaml_files = {}  # path -> lines

    def yaml_lines(path):
        if path not in yaml_files:
            yaml_files[path] = path.read_text(encoding="utf-8").splitlines(keepends=True)
        return yaml_files[path]

    templates = {code: ScenarioTemplate(p) for code, p in SCENARIOS.items() if p.exists()}

    for r in load_master():
        ziel = r["ziel_config"].strip()
        wert = r["wert"].strip()
        p = r["parameter"]
        if is_prepared(r) and not include_prepared:
            result.skips.append((p, "prepared (VORBEREITET), applies only with the new logs (--include-prepared)"))
            continue
        if is_placeholder(wert, ziel):
            result.skips.append((p, "no machine target or a placeholder"))
            continue
        if VIA_CHAIN in ziel:
            result.skips.append((p, "documentation, the value comes through the config chain from base.yaml"))
            continue
        if ziel.startswith("ukyaml:"):
            spec = ziel[len("ukyaml:") :].strip()
            if not UK.exists():
                result.missing.append((p, f"file missing: {UK.relative_to(ROOT).as_posix()}"))
                continue
            if spec.startswith("scenario_overrides "):
                block, key = spec.split(" ", 1)[1].strip().split("/")
                old, changed = override_locate_and_set(yaml_lines(UK), block, key, wert, write)
                if changed is None:
                    result.missing.append((p, f"scenario_overrides entry missing: {ziel}"))
                elif changed:
                    result.changes.append((p, ziel, old, wert))
                continue
            kind = yaml_node_kind(UK, spec)
            if kind is None:
                result.missing.append((p, f"target key not found: {ziel}"))
            elif kind == "block" or " / " in wert:
                result.skips.append((p, "UK documentation, the target is a block or a stage path, not a scalar"))
            else:
                old, changed = yaml_locate_and_set(yaml_lines(UK), spec, wert, write)
                if changed is None:
                    result.missing.append((p, f"target key not found: {ziel}"))
                elif changed:
                    result.changes.append((p, ziel, old, wert))
            continue
        if ziel.startswith(("yaml:", "yamlM:", "yaml@")):
            if ziel.startswith("yaml@"):
                rel, dotted = ziel[len("yaml@") :].split(":", 1)
                path = ROOT / rel
            else:
                path = METZ if ziel.startswith("yamlM:") else BASE
                dotted = ziel.split(":", 1)[1]
            if not path.exists():
                if rel_is_archived(path):
                    result.skips.append((p, f"{ARCHIVED_SKIP}: {path.relative_to(ROOT).as_posix()}"))
                else:
                    result.missing.append((p, f"file missing: {path.relative_to(ROOT).as_posix()}"))
                continue
            old, changed = yaml_locate_and_set(yaml_lines(path), dotted, wert, write)
            if changed is None:
                result.missing.append((p, f"target key not found: {ziel}"))
            elif changed:
                result.changes.append((p, ziel, old, wert))
        elif ziel.startswith("ovr@"):
            rel, bk = ziel[len("ovr@") :].split(":", 1)
            block, key = bk.split("/")
            path = ROOT / rel
            if not path.exists():
                if rel_is_archived(path):
                    result.skips.append((p, f"{ARCHIVED_SKIP}: {rel}"))
                else:
                    result.missing.append((p, f"file missing: {rel}"))
                continue
            old, changed = override_locate_and_set(yaml_lines(path), block, key, wert, write)
            if changed is None:
                result.missing.append((p, f"scenario_overrides entry missing: {ziel}"))
            elif changed:
                result.changes.append((p, ziel, old, wert))
        elif targets_of(ziel):
            block, key = ziel.split(":", 1)[1].split("/")
            for code in targets_of(ziel):
                template = templates.get(code)
                if template is None:
                    result.skips.append((p, f"template {DEPOT_NAME[code]} missing (no data/ folder)"))
                    continue
                old = template.get(block, key)
                if old is not None and num_eq(old, wert):
                    continue
                label = f"{ziel} [{DEPOT_NAME[code]}]"
                result.changes.append((p, label, "(new row)" if old is None else old, wert))
                if write:
                    template.set(block, key, wert)
        else:
            result.skips.append((p, f"unknown target type: {ziel}"))

    if write:
        for path, lines in yaml_files.items():
            path.write_text("".join(lines), encoding="utf-8")
        for template in templates.values():
            template.write()
    return result


def main():
    """Command line entry: compare (or with --write apply) the master and print changes, missing targets and skips.

    Returns exit code 1 if any target is missing, else 0.
    """
    write = "--write" in sys.argv
    include_prepared = "--include-prepared" in sys.argv
    result = plan(write=write, include_prepared=include_prepared)
    print(f"{'WRITTEN' if write else 'DRY RUN'}: {len(result.changes)} change(s)")
    for p, ziel, old, new in result.changes:
        print(f"  ~ {p:40} {ziel:60} {old} -> {new}")
    if not result.changes:
        print("  (no differences, the configs match the master)")
    if result.missing:
        print(f"\n{len(result.missing)} target(s) not found:")
        for p, why in result.missing:
            print(f"  ! {p:40} {why}")
    if result.skips:
        print(f"\n{len(result.skips)} skipped (placeholder, no target or an archived target):")
        for p, why in result.skips:
            print(f"  . {p:40} {why}")
    return 1 if result.missing else 0


if __name__ == "__main__":
    sys.exit(main())
