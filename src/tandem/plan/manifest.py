"""
Run manifest generation for TANDEM.

Creates a manifest.yaml file capturing all inputs, parameters, and environment
for full traceability and reproducibility of runs.

Two layers live in one file:

* The top-level fields contracted in ``docs/manifest.schema.json`` (``run_id``,
  ``git_sha``, ``config_hash``, ``solver``, ``started``, ``status``, ``kpis``,
  ``normalised`` and the optional ones). These are what ``/collect`` checks.
* The older nested blocks (``run``, ``inputs``, ``parameters``, ``git``,
  ``revoletion``, ``environment``, ``results``), kept unchanged because the
  dashboard (``src/tandem/reporting/dashboard.py``) and ``main.py`` read them. The schema
  does not forbid additional properties. Since D96 (M4) the ``revoletion`` block
  describes the vendored copy (``get_vendored_revoletion_info``) and is typed in the
  schema, the pre-M4 form (``commit: null``) stays valid.

Every value in the schema layer is either recorded at run time or read from the
run's own result files. A key whose value cannot be derived that way is left out
rather than estimated, so an incomplete manifest fails validation visibly instead
of passing with an invented number.
"""

import hashlib
import importlib.util
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml
from dataclasses import dataclass

# Files written by `make sync-up` at the repo root of a VM copy, which has no .git:
# the full commit SHA (with -dirty for a modified tree) and, since D52, the model
# version tag on that commit.
GIT_STAMP_FILE = ".git_commit"
MODEL_VERSION_FILE = ".model_version"
DIRTY_SUFFIX = "-dirty"
SHORT_SHA_LENGTH = 7

# D52: a model version is a git tag v<major>.<minor> on the computed commit, see
# the internal project notes. A release tag v<major>.<minor>.<patch> (v6.0.0) counts as well and
# names the model version v<major>.<minor> (``normalize_model_version``), so the run ID and the
# model_version pattern of docs/manifest.schema.json keep the form v<major>.<minor>.
MODEL_VERSION_PATTERN = re.compile(r"v\d+\.\d+(?:\.\d+)?")


def normalize_model_version(tag: str) -> str:
    """``v<major>.<minor>`` of a version tag with or without patch (``v6.0.0`` -> ``v6.0``)."""
    if not MODEL_VERSION_PATTERN.fullmatch(tag):
        raise ValueError(f"{tag!r} is no version tag v<major>.<minor>[.<patch>]")
    return "v" + ".".join(tag[1:].split(".")[:2])


# Mirrors the `depot` enum of docs/manifest.schema.json. Used only to recognise a
# depot name as an exact path component of the scenario path, never to set a
# value that is not in the path.
SCHEMA_DEPOTS = ("depot_b", "depot_a", "uk")

# Status values of the schema enum. "invalid" is set by /collect, not here.
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"

# How runtime_s was obtained. A run that was timed records the wall clock; a
# manifest regenerated afterwards can only derive it from the stage logs.
RUNTIME_MEASURED = "measured_wall_clock"
RUNTIME_DERIVED_LOGS = "derived_stage_log_span"

_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_LOG_SOLVER = re.compile(r"starting optimization with (\S+)")


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 hash of a file."""
    if not file_path.exists():
        return "file_not_found"

    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()[:16]  # Truncate for readability


def _sha256_full(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_stack_hash(config_paths: Sequence[Path]) -> str:
    """One hash for the whole config stack, as the schema's ``config_hash``.

    Definition: SHA-256 over the full SHA-256 hex digests of the config files,
    in chain order, joined by newlines. Content only, no paths, so the same stack
    hashes identically on this machine and on a VM, and the copies in a run
    folder's ``config_snapshot/`` reproduce it. Order matters because later
    configs override earlier ones.
    """
    digests = [_sha256_full(Path(p)) for p in config_paths]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def read_git_stamp(repo_path: Path) -> Optional[str]:
    """Commit stamp left by `make sync-up` (e.g. the full SHA, or ``d4c8304-dirty``)."""
    stamp = Path(repo_path) / GIT_STAMP_FILE
    if not stamp.is_file():
        return None
    recorded = stamp.read_text(encoding="utf-8").strip()
    # The Makefile writes "unknown" when it could not read the local commit.
    if not recorded or recorded == "unknown":
        return None
    return recorded


def _shorten(sha: str, length: int = SHORT_SHA_LENGTH) -> str:
    """First ``length`` hex digits of a SHA, keeping a ``-dirty`` marker."""
    dirty = sha.endswith(DIRTY_SUFFIX)
    bare = sha[: -len(DIRTY_SUFFIX)] if dirty else sha
    return bare[:length] + (DIRTY_SUFFIX if dirty else "")


def _git_head(repo_path: Path) -> Optional[str]:
    """Full HEAD SHA when ``repo_path`` is inside a git checkout, else None."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_path), capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except Exception:
        return None
    return sha or None


def resolve_git_sha(repo_path: Path, full: bool = False) -> Optional[str]:
    """HEAD SHA, with ``-dirty`` when tracked files differ from HEAD.

    Short (7 digits) by default, the full 40 digits with ``full=True``. The single
    source for the commit a run records, shared by ``run_variant.py`` (RUN.md),
    the GO prototype and this manifest. Without git, which is the VM case, it
    falls back to the ``.git_commit`` stamp written by ``make sync-up``, which
    carries the full SHA since D52 (older stamps carry the short one and are
    returned as they are). Returns None when neither is available, never a
    made-up value. Untracked files do not make a tree dirty, as in the Makefile.
    """
    repo_path = Path(repo_path)
    sha = _git_head(repo_path)
    if sha is None:
        stamp = read_git_stamp(repo_path)
        if stamp is None:
            return None
        return stamp if full else _shorten(stamp)
    if not full:
        sha = sha[:SHORT_SHA_LENGTH]
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        return sha
    return f"{sha}{DIRTY_SUFFIX}" if dirty else sha


def _version_key(tag: str):
    parts = [int(p) for p in tag[1:].split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def read_model_version_stamp(repo_path: Path) -> Optional[str]:
    """Version stamp left by `make sync-up` on the VM (``.model_version``), or None
    when it is missing or not of the form ``v<major>.<minor>[.<patch>]``. A patch level is
    dropped (``normalize_model_version``)."""
    stamp = Path(repo_path) / MODEL_VERSION_FILE
    if not stamp.is_file():
        return None
    recorded = stamp.read_text(encoding="utf-8").strip()
    return normalize_model_version(recorded) if MODEL_VERSION_PATTERN.fullmatch(recorded) else None


def resolve_model_version(repo_path: Path) -> Optional[str]:
    """Model version of the checked out commit, ``v<major>.<minor>`` (D52).

    In a git checkout: the version tag pointing exactly at HEAD. A release tag with patch
    level (``v6.0.0``) counts and gives ``v6.0``. Tags of another form (``v1.0-rc1``,
    ``release``) do not count, and of two version tags on the same commit the higher one
    wins. A tag on an older commit does not count either, the
    version names the code that runs, not its ancestry. A ``.model_version`` file in
    a checkout is ignored, it can only be a stale copy of a sync.

    Without git, which is the VM case, the ``.model_version`` stamp written by
    ``make sync-up``. None when there is no version, never a guessed one. Whether
    the tree is clean is a separate question, see ``resolve_run_provenance``.
    """
    repo_path = Path(repo_path)
    if _git_head(repo_path) is None:
        return read_model_version_stamp(repo_path)
    try:
        out = subprocess.run(
            ["git", "tag", "--points-at", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except Exception:
        return None
    tags = [t.strip() for t in out.splitlines() if MODEL_VERSION_PATTERN.fullmatch(t.strip())]
    return normalize_model_version(max(tags, key=_version_key)) if tags else None


class UntaggedRunError(RuntimeError):
    """A run was about to start from a tree without a clean, tagged commit (D52)."""


@dataclass(frozen=True)
class RunProvenance:
    """What a run records about the code it ran with.

    ``git_sha`` is the full SHA, with ``-dirty`` for a modified tree. ``model_version``
    is set only for a clean tree with a version tag on HEAD, so a run ID that names a
    version always means exactly the tagged code.
    """

    git_sha: Optional[str]
    model_version: Optional[str]

    @property
    def dirty(self) -> bool:
        """True if the git SHA carries the dirty suffix."""
        return bool(self.git_sha) and self.git_sha.endswith(DIRTY_SUFFIX)


def _untagged_message(repo_path: Path, git_sha: Optional[str], version: Optional[str]) -> str:
    if git_sha is None:
        problem = f"No commit found: {repo_path} is not a git checkout and has no {GIT_STAMP_FILE} stamp file."
    elif git_sha.endswith(DIRTY_SUFFIX):
        problem = (
            f"The working tree has uncommitted changes (dirty, {_shorten(git_sha)}). "
            "A run must name the exact code it ran with."
        )
    else:
        where = "HEAD" if _git_head(Path(repo_path)) is not None else f"the {MODEL_VERSION_FILE} stamp of this copy"
        problem = f"No version tag v<major>.<minor> or v<major>.<minor>.<patch> on {where} ({_shorten(git_sha)})."
    return (
        f"{problem}\n"
        "A run starts only from a clean, tagged commit, so that its results name the exact code.\n"
        "  1. Commit every change (git status must list no modified tracked file).\n"
        '  2. Tag the commit:  git tag -a v<major>.<minor> -m "<what changed>"\n'
        "     (v<major>.<minor>.<patch> works as well).\n"
        "  3. Start the run again.\n"
        "For a local run that is not citable, pass --allow-untagged. The run ID then ends in "
        "_untagged_<sha7> and the manifest fails the schema check on purpose."
        + (f"\n(Found version {version}, but the tree is not clean.)" if version else "")
    )


def resolve_run_provenance(repo_path: Path, allow_untagged: bool = False) -> RunProvenance:
    """Commit and model version for a run that is about to start (D52).

    Raises ``UntaggedRunError`` with instructions how to tag, unless the tree is clean
    and HEAD carries a version tag (on the VM: the stamps of ``make sync-up``). With
    ``allow_untagged`` it never raises and returns ``model_version=None`` whenever the
    strict check would have failed, which yields an ``_untagged_<sha7>`` run ID.
    """
    repo_path = Path(repo_path)
    git_sha = resolve_git_sha(repo_path, full=True)
    version = resolve_model_version(repo_path)
    clean = git_sha is not None and not git_sha.endswith(DIRTY_SUFFIX)
    if clean and version is not None:
        return RunProvenance(git_sha=git_sha, model_version=version)
    if allow_untagged:
        return RunProvenance(git_sha=git_sha, model_version=None)
    raise UntaggedRunError(_untagged_message(repo_path, git_sha, version))


def build_run_id(
    name: str, model_version: Optional[str], date: Optional[str] = None, git_sha: Optional[str] = None
) -> str:
    """``<YYYY-MM-DD>_<name>_<model version>``, the run ID format of D52.

    ``name`` is the variant or run name, ``<depot>_<case>`` for a variant, so the ID
    reads ``2026-10-19_depot_a_base_v1.0``. A name that already starts with a date
    (``generate_run_name`` output) is not prefixed a second time.

    Without a version (``--allow-untagged``, local tests) the ID ends in
    ``_untagged_<sha7>``, with ``-dirty`` kept, or ``_untagged_unknown`` without any
    SHA. The schema pattern rejects that form on purpose, so such a run cannot pass
    ``/collect`` as a paper run.
    """
    date = date or datetime.now().strftime("%Y-%m-%d")
    stem = name if re.match(r"^\d{4}-\d{2}-\d{2}_", name) else f"{date}_{name}"
    if model_version:
        return f"{stem}_{model_version}"
    return f"{stem}_untagged_{_shorten(git_sha) if git_sha else 'unknown'}"


def get_git_info(repo_path: Path) -> Dict[str, Any]:
    """Get git repository information.

    Falls back to the ``.git_commit`` stamp when the directory is not a git
    checkout (VM). The branch and the list of changed files are then unknown and
    stay None, the dirty flag comes from the stamp's ``-dirty`` suffix.
    """

    def _from_stamp() -> Dict[str, Any]:
        stamp = read_git_stamp(repo_path)
        if stamp is None:
            return {
                "commit": None,
                "commit_full": None,
                "branch": None,
                "dirty": None,
                "changed_files": None,
            }
        dirty = stamp.endswith("-dirty")
        commit = stamp[: -len("-dirty")] if dirty else stamp
        return {
            "commit": commit,
            "commit_full": None,
            "branch": None,
            "dirty": dirty,
            "changed_files": None,
            "source": GIT_STAMP_FILE,
        }

    try:
        # Get current commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_path), capture_output=True, text=True, timeout=5
        )
        commit = result.stdout.strip() if result.returncode == 0 else None
        if not commit:
            return _from_stamp()

        # Get current branch
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_path), capture_output=True, text=True, timeout=5
        )
        branch = result.stdout.strip() if result.returncode == 0 else None

        # Check if working directory is dirty
        result = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo_path), capture_output=True, text=True, timeout=5
        )
        dirty = bool(result.stdout.strip()) if result.returncode == 0 else None

        # Get short diff if dirty (just file names, not full diff)
        changed_files = None
        if dirty:
            result = subprocess.run(
                ["git", "diff", "--name-only"], cwd=str(repo_path), capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                changed_files = result.stdout.strip().split("\n")

        return {
            "commit": commit[:12] if commit else None,
            "commit_full": commit,
            "branch": branch,
            "dirty": dirty,
            "changed_files": changed_files,
        }
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return _from_stamp()


# --- Vendored REVOL-E-TION (D12 a, D96 M4) ----------------------------------------------

# Since D12 (a) REVOL-E-TION is vendored flat as a package, not a git submodule. Its
# provenance is the upstream record in src/revoletion/_vendored.py plus the git tree of the
# directory as it was on disk when the run started.
REVOLETION_PACKAGE_PATH = "src/revoletion"
REVOLETION_VENDORED_FILE = "_vendored.py"
REVOLETION_SOLVER_STATS_KEYS = (
    "captured",
    "problem_class",
    "optimality_tol",
    "terminated_optimal",
    "objective",
    "solve_seconds",
)

# Never part of the tracked copy: byte code and build metadata (.gitignore). Anything else in
# the directory counts, so a stray file shows up as a different tree, not as a silent match.
_TREE_SKIP_DIRS = ("__pycache__",)
_TREE_SKIP_DIR_SUFFIXES = (".egg-info",)
_TREE_SKIP_FILE_SUFFIXES = (".pyc", ".pyo")


def _git_blob_bytes(data: bytes) -> bytes:
    """The bytes git stores for a working tree file under ``* text=auto eol=lf`` (.gitattributes).

    A text file is stored with LF, so a Windows checkout and the VM copy made from it by
    sync-up (CRLF on disk) hash like the commit. Binary means a NUL byte or a CR that does not
    start a CRLF, as in git's own text detection, and binary content is never converted.
    """
    if b"\x00" in data:
        return data
    crlf = data.count(b"\r\n")
    if data.count(b"\r") != crlf:
        return data
    return data.replace(b"\r\n", b"\n") if crlf else data


def _git_tree_digest(directory: Path) -> Optional[bytes]:
    entries = []
    for child in directory.iterdir():
        name = child.name
        if child.is_dir():
            if name in _TREE_SKIP_DIRS or name.endswith(_TREE_SKIP_DIR_SUFFIXES):
                continue
            sub = _git_tree_digest(child)
            if sub is None:  # git does not record an empty directory
                continue
            # git orders a directory as if its name ended in "/"
            entries.append((name.encode("utf-8") + b"/", b"40000 " + name.encode("utf-8") + b"\x00" + sub))
        elif child.is_file():
            if name.endswith(_TREE_SKIP_FILE_SUFFIXES):
                continue
            data = _git_blob_bytes(child.read_bytes())
            blob = hashlib.sha1(b"blob %d\x00" % len(data) + data).digest()
            entries.append((name.encode("utf-8"), b"100644 " + name.encode("utf-8") + b"\x00" + blob))
    if not entries:
        return None
    entries.sort(key=lambda e: e[0])
    body = b"".join(e[1] for e in entries)
    return hashlib.sha1(b"tree %d\x00" % len(body) + body).digest()


def git_tree_hash(directory: Path) -> Optional[str]:
    """SHA-1 of the git tree object of ``directory`` as it is on disk, computed without git.

    Equal to ``git rev-parse <commit>:<path>`` when the directory holds exactly what that
    commit holds, so a run on the VM (no .git) records a tree that can be checked against
    the repository later. Every file counts as a regular file (mode 100644, the vendored
    copy has no executables or links), byte code and ``*.egg-info`` are skipped, text is
    normalised to LF as git stores it. None for a missing or empty directory.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    digest = _git_tree_digest(directory)
    return digest.hex() if digest is not None else None


def read_vendored_record(package_dir: Path) -> Optional[Dict[str, Any]]:
    """The upstream record of ``<package_dir>/_vendored.py``, None when it is absent.

    Loaded from the file of the tree the run uses, not through ``import revoletion``, which
    would import the whole package (and could resolve to another copy).
    """
    path = Path(package_dir) / REVOLETION_VENDORED_FILE
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_tandem_revoletion_vendored", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        "upstream_repository": getattr(module, "UPSTREAM_REPOSITORY", None),
        "upstream_commit": getattr(module, "UPSTREAM_COMMIT", None),
        "upstream_version": getattr(module, "UPSTREAM_VERSION", None),
        "version": getattr(module, "VERSION", None),
    }


def _git_out(repo_path: Path, *args: str) -> Optional[str]:
    """stdout of a git command in ``repo_path``, None when git fails or is absent."""
    try:
        return subprocess.run(
            ["git", *args], cwd=str(repo_path), capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except Exception:
        return None


def get_vendored_revoletion_info(repo_path: Path) -> Dict[str, Any]:
    """Provenance of the vendored REVOL-E-TION for the manifest's ``revoletion`` block (D96, M4).

    * ``initialized``: the package is present at src/revoletion. Until D12 it was the
      submodule checkout flag, which no longer applies.
    * ``upstream_*``, ``version``: from src/revoletion/_vendored.py.
    * ``commit``, ``commit_full``: the repository commit the copy belongs to, HEAD with git,
      the ``.git_commit`` stamp on the VM. The vendored copy has no commit of its own.
    * ``tree``: git tree hash of src/revoletion as on disk (``git_tree_hash``). Proves the copy
      when it equals ``git rev-parse <commit_full>:src/revoletion``.
    * ``dirty``: with git, true when ``git status`` lists a change under src/revoletion
      (untracked files included) or the tree on disk differs from HEAD's. On the VM the
      stamp's ``-dirty`` marker, which covers the whole tree. ``dirty_source`` says which.

    A value that cannot be determined stays None, nothing is estimated.
    """
    repo_path = Path(repo_path)
    package_dir = repo_path / REVOLETION_PACKAGE_PATH
    info: Dict[str, Any] = {
        "source": "vendored",
        "path": REVOLETION_PACKAGE_PATH,
        "initialized": (package_dir / "__init__.py").is_file(),
        "upstream_repository": None,
        "upstream_commit": None,
        "upstream_version": None,
        "version": None,
        "commit": None,
        "commit_full": None,
        "tree": None,
        "dirty": None,
        "dirty_source": None,
        "changed_files": None,
    }
    if not info["initialized"]:
        return info
    record = read_vendored_record(package_dir)
    if record is not None:
        info.update(record)
    info["tree"] = git_tree_hash(package_dir)

    head = _git_head(repo_path)
    if head is not None:
        info["commit"] = head[:12]
        info["commit_full"] = head
        status = _git_out(repo_path, "status", "--porcelain", "--untracked-files=all", "--", REVOLETION_PACKAGE_PATH)
        head_tree = _git_out(repo_path, "rev-parse", f"HEAD:{REVOLETION_PACKAGE_PATH}")
        if status is not None:
            changed = [line[3:] for line in status.splitlines() if line.strip()]
            info["changed_files"] = changed or None
            info["dirty"] = bool(changed) or (head_tree is not None and head_tree != info["tree"])
            info["dirty_source"] = "git"
        return info

    stamp = read_git_stamp(repo_path)
    if stamp is not None:
        dirty = stamp.endswith(DIRTY_SUFFIX)
        commit = stamp[: -len(DIRTY_SUFFIX)] if dirty else stamp
        info["commit"] = commit[:12]
        info["commit_full"] = commit
        info["dirty"] = dirty
        info["dirty_source"] = GIT_STAMP_FILE
    return info


def revoletion_solver_stats(stage_results: Mapping[Any, Mapping[str, Any]]) -> Dict[str, Any]:
    """V7 (D96): the LP status of every stage that recorded one (``solver_stats`` in the stage
    JSON, written with ``revoletion.debugmode``), reduced to the fields the manifest carries."""
    out: Dict[str, Any] = {}
    for year, stage in sorted(stage_results.items(), key=lambda kv: int(kv[0])):
        stats = (stage or {}).get("solver_stats")
        if isinstance(stats, Mapping):
            out[str(int(year))] = {k: stats.get(k) for k in REVOLETION_SOLVER_STATS_KEYS}
    return out


def get_package_version(package_name: str) -> Optional[str]:
    """Get installed package version."""
    try:
        import importlib.metadata

        return importlib.metadata.version(package_name)
    except Exception:
        return None


def get_gurobi_version() -> Optional[str]:
    """Get Gurobi version if available."""
    try:
        import gurobipy

        return f"{gurobipy.GRB.VERSION_MAJOR}.{gurobipy.GRB.VERSION_MINOR}.{gurobipy.GRB.VERSION_TECHNICAL}"
    except ImportError:
        return None


# --- Evidence read from a run folder ------------------------------------------------


def _stage_logs(run_dir: Path) -> List[Path]:
    revoletion_dir = Path(run_dir) / "revoletion"
    if not revoletion_dir.is_dir():
        return []
    return sorted(revoletion_dir.glob("*/*_log.log"))


def solver_from_stage_logs(run_dir: Path) -> Optional[str]:
    """Solver that actually ran, as REVOL-E-TION logged it for each stage.

    Each stage log carries "starting optimization with <solver>". Returns that name
    when every log that names a solver names the same one, the sorted names joined
    by "+" when stages differ, and None when no log names one.
    """
    names = set()
    for log in _stage_logs(run_dir):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _LOG_SOLVER.search(line)
            if m:
                names.add(m.group(1).strip().lower())
    if not names:
        return None
    return "+".join(sorted(names))


def stage_log_span_seconds(run_dir: Path) -> Optional[float]:
    """Seconds from the first to the last timestamp over all stage logs.

    A derived runtime for manifests regenerated after the fact. It covers the
    first stage's solve to the last stage's result files, so it misses the few
    seconds of setup before stage 1 and the post-processing after the last stage.
    The log stamps are naive local time of the machine that ran, which is fine for
    a difference unless the run crosses a daylight-saving switch.
    """
    stamps = []
    for log in _stage_logs(run_dir):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _LOG_TS.match(line)
            if m:
                stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    if len(stamps) < 2:
        return None
    return (max(stamps) - min(stamps)).total_seconds()


def solver_version_for(solver: Optional[str], environment: Mapping[str, Any]) -> Optional[str]:
    """Version of the solver that ran, where the environment record carries it.

    Only Gurobi is recorded (``environment.gurobi``, the installed gurobipy). For
    any other solver the version is unknown here and None is returned.
    """
    if solver == "gurobi":
        version = environment.get("gurobi")
        return str(version) if version else None
    return None


DEPOT_FOLDER_ALIASES = {"uk_depot_c": "uk"}
"""Input folder name -> schema depot name. Depot C lives in data/processed/inputs/uk_depot_c/."""


def depot_from_path(path: "Path | str") -> Optional[str]:
    """Depot name when it (or a folder alias of it) is an exact component of the path, else None."""
    for part in Path(str(path)).parts:
        name = DEPOT_FOLDER_ALIASES.get(part.lower(), part.lower())
        if name in SCHEMA_DEPOTS:
            return name
    return None


# --- KPIs from multi_stage_results.json --------------------------------------------


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _ordered_stages(stage_results: Mapping[Any, Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [stage_results[k] for k in sorted(stage_results, key=lambda k: int(k))]


def _sum_field(stages: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    """Sum of a stage field, or None unless every stage carries a number."""
    values = [_num(s.get(key)) for s in stages]
    if not values or any(v is None for v in values):
        return None
    return float(sum(values))


def kpis_from_stage_results(stage_results: Mapping[Any, Mapping[str, Any]]) -> Dict[str, Any]:
    """Schema ``kpis`` from the per-stage results of ``multi_stage_results.json``.

    Only quantities that the results carry are filled, under the schema's names
    where the schema defines one:

    * ``npv_total_discounted_eur``: sum of ``npv_discounted``, the same sum as
      ``total_npv`` in ``ResultsParser.aggregate_multi_stage_results``.
    * ``co2_sim_t``: sum of ``co2_sim_kg`` over the simulated periods.
    * ``co2_project_t``: sum of ``co2_prj_kg``, extrapolated to the stage durations. Depot grid
      import only, the meaning it always had.
    * D75 (a): ``co2_depot_grid_project_t`` (= ``co2_project_t``), ``co2_public_charging_project_t``,
      ``co2_diesel_tailpipe_project_t`` and the headline ``co2_ttw_grid_project_t``, their sum
      (tandem.plan.co2_accounting), each also per stage.
    * D76 (a): ``vintage_correction_total_discounted_eur`` (D11, positive = the vintage price basis
      costs more) and ``npv_total_discounted_tco_vintage_eur`` (the TCO with that correction), each
      also per stage. Reported only.
    * ``capex_prj_sum_eur``, ``capex_prj_depot_sum_eur``, ``capex_prj_fleet_sum_eur``:
      undiscounted sums of the stage project CAPEX (``capex_prj``,
      ``capex_prj_depot``, ``capex_prj_fleet``), as ``total_capex`` and its split.
      Not in the schema list, which names CAPEX per component, and the results
      carry no split by component.
    * ``per_stage``: ``npv_stage_eur`` and ``npv_discounted_eur`` (both per stage in
      the schema), with the stage CAPEX, CO2 and electrified vehicle count.
    * D54, only when every stage carries the field (runs with the diesel term on):
      ``npv_total_discounted_incl_diesel_eur`` (sum of ``npv_discounted_incl_diesel``, D41),
      ``diesel_opex_total_discounted_eur``, ``icet_capex_total_discounted_eur`` and
      ``npv_total_discounted_tco_eur`` (sum of ``npv_discounted_tco``, depot, BET, diesel
      operation and ICET capital booked alike), each also per stage.
    * D25, only when every stage carries the field (runs with toll on): ``toll_diesel_total_discounted_eur``,
      ``toll_bet_total_discounted_eur`` and their sum ``toll_total_discounted_eur`` (tandem.plan.toll),
      each also per stage, there with the undiscounted ``toll_diesel_eur`` and ``toll_bet_eur``. With toll on
      ``npv_total_discounted_tco_eur`` and the vintage variant contain the toll.
    * D122 (b), only with the GHG quota on and in scope: ``ghg_quota_revenue_total_discounted_eur``
      (tandem.plan.ghg_quota, positive = revenue, added to ``npv_total_discounted_tco_eur``), also per stage
      with the undiscounted ``ghg_quota_revenue_eur``.

    A run-level total is omitted when any stage lacks the field (failed stage).
    Left out on purpose because the results do not carry them: ``npc_eur``,
    ``npc_delta_vs_icet_eur``, CAPEX by component, ``grid_connection_kw``,
    ``peak_load_kw``, ``annual_energy_mwh``, ``pv_self_supply_share``,
    ``co2_reduction_t``.
    """
    stages = _ordered_stages(stage_results)
    kpis: Dict[str, Any] = {}

    totals = {
        "npv_total_discounted_eur": ("npv_discounted", 1.0),
        "capex_prj_sum_eur": ("capex_prj", 1.0),
        "capex_prj_depot_sum_eur": ("capex_prj_depot", 1.0),
        "capex_prj_fleet_sum_eur": ("capex_prj_fleet", 1.0),
        "co2_sim_t": ("co2_sim_kg", 1000.0),
        "co2_project_t": ("co2_prj_kg", 1000.0),
        # D75 (a): CO2 headline Tank-to-Wheel plus grid and its three parts
        "co2_depot_grid_project_t": ("co2_depot_grid_prj_kg", 1000.0),
        "co2_public_charging_project_t": ("co2_public_charging_prj_kg", 1000.0),
        "co2_diesel_tailpipe_project_t": ("co2_diesel_tailpipe_prj_kg", 1000.0),
        "co2_ttw_grid_project_t": ("co2_ttw_grid_prj_kg", 1000.0),
        # D54
        "npv_total_discounted_incl_diesel_eur": ("npv_discounted_incl_diesel", 1.0),
        "diesel_opex_total_discounted_eur": ("diesel_opex_discounted_eur", 1.0),
        "icet_capex_total_discounted_eur": ("icet_capex_discounted_eur", 1.0),
        "npv_total_discounted_tco_eur": ("npv_discounted_tco", 1.0),
        # D25: toll, diesel and BET apart, positive = cost, part of the TCO
        "toll_diesel_total_discounted_eur": ("toll_diesel_discounted_eur", 1.0),
        "toll_bet_total_discounted_eur": ("toll_bet_discounted_eur", 1.0),
        "toll_total_discounted_eur": ("toll_discounted_eur", 1.0),
        # D122 (b): GHG quota revenue of the BET, positive = revenue, part of the TCO
        "ghg_quota_revenue_total_discounted_eur": ("ghg_quota_revenue_discounted_eur", 1.0),
        # D76 (a): vintage correction D11, reported only
        "vintage_correction_total_discounted_eur": ("vintage_correction_discounted_eur", 1.0),
        "npv_total_discounted_tco_vintage_eur": ("npv_discounted_tco_vintage", 1.0),
    }
    for name, (field, divisor) in totals.items():
        total = _sum_field(stages, field)
        if total is not None:
            kpis[name] = total / divisor

    per_stage: Dict[str, Dict[str, Any]] = {}
    stage_fields = {
        "npv_stage_eur": ("npv", 1.0),
        "npv_discounted_eur": ("npv_discounted", 1.0),
        "capex_prj_depot_eur": ("capex_prj_depot", 1.0),
        "capex_prj_fleet_eur": ("capex_prj_fleet", 1.0),
        "co2_sim_t": ("co2_sim_kg", 1000.0),
        "co2_project_t": ("co2_prj_kg", 1000.0),
        # D75 (a)
        "co2_depot_grid_project_t": ("co2_depot_grid_prj_kg", 1000.0),
        "co2_public_charging_project_t": ("co2_public_charging_prj_kg", 1000.0),
        "co2_diesel_tailpipe_project_t": ("co2_diesel_tailpipe_prj_kg", 1000.0),
        "co2_ttw_grid_project_t": ("co2_ttw_grid_prj_kg", 1000.0),
        # D54
        "npv_discounted_incl_diesel_eur": ("npv_discounted_incl_diesel", 1.0),
        "diesel_opex_discounted_eur": ("diesel_opex_discounted_eur", 1.0),
        "icet_capex_discounted_eur": ("icet_capex_discounted_eur", 1.0),
        "npv_discounted_tco_eur": ("npv_discounted_tco", 1.0),
        # D25
        "toll_diesel_discounted_eur": ("toll_diesel_discounted_eur", 1.0),
        "toll_bet_discounted_eur": ("toll_bet_discounted_eur", 1.0),
        "toll_discounted_eur": ("toll_discounted_eur", 1.0),
        "toll_diesel_eur": ("toll_diesel_eur", 1.0),
        "toll_bet_eur": ("toll_bet_eur", 1.0),
        # D122 (b)
        "ghg_quota_revenue_discounted_eur": ("ghg_quota_revenue_discounted_eur", 1.0),
        "ghg_quota_revenue_eur": ("ghg_quota_revenue_eur", 1.0),
        # D76 (a)
        "vintage_correction_discounted_eur": ("vintage_correction_discounted_eur", 1.0),
        "npv_discounted_tco_vintage_eur": ("npv_discounted_tco_vintage", 1.0),
    }
    for s in stages:
        year = s.get("stage_year")
        if year is None:
            continue
        entry: Dict[str, Any] = {}
        for name, (field, divisor) in stage_fields.items():
            value = _num(s.get(field))
            if value is not None:
                entry[name] = value / divisor
        for count in ("fleet_size", "fleet_electrified", "diesel_icet_count"):
            if isinstance(s.get(count), int) and not isinstance(s.get(count), bool):
                entry[count] = s[count]
        if isinstance(s.get("electrification_classes"), Mapping):
            entry["electrification_classes"] = dict(s["electrification_classes"])  # D37
        if s.get("status") is not None:
            entry["status"] = s["status"]
        per_stage[str(year)] = entry
    if per_stage:
        kpis["per_stage"] = per_stage
    return kpis


def normalised_from_stage_results(
    stage_results: Mapping[Any, Mapping[str, Any]],
    annual_fleet_vkm: Optional[float] = None,
) -> Dict[str, Any]:
    """Schema ``normalised``, the hand-over to stage 5 scaling.

    ``per_vehicle`` divides the run totals of ``kpis_from_stage_results`` by the
    vehicle count the model itself reports (``fleet_size`` in the results). It is
    filled only when that count is the same positive integer in every stage,
    otherwise a single per-vehicle figure would not be defined.

    ``per_vkm`` needs the fleet's annual vehicle-km as an aggregate. Neither the
    results nor the configs carry one, and the only way to compute it in code
    sums per-vehicle distances from the bev_log, which must not enter a manifest.
    It stays an empty object until a caller passes ``annual_fleet_vkm``, and the
    gap is stated in ``per_vkm_missing``.
    """
    stages = _ordered_stages(stage_results)
    kpis = kpis_from_stage_results(stage_results)
    totals = {k: v for k, v in kpis.items() if k != "per_stage"}

    normalised: Dict[str, Any] = {"per_vehicle": {}, "per_vkm": {}}

    sizes = {s.get("fleet_size") for s in stages}
    if len(sizes) == 1:
        size = next(iter(sizes))
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            normalised["vehicle_count"] = size
            normalised["vehicle_count_source"] = "multi_stage_results.json fleet_size"
            normalised["per_vehicle"] = {f"{name}_per_vehicle": value / size for name, value in totals.items()}
    if not normalised["per_vehicle"]:
        normalised["per_vehicle_missing"] = (
            "fleet_size absent or not constant across stages in multi_stage_results.json"
        )

    if annual_fleet_vkm is not None and annual_fleet_vkm > 0:
        n_years = _sum_field(stages, "prj_duration_years")
        if n_years:
            vkm_total = annual_fleet_vkm * n_years
            normalised["vkm_total"] = vkm_total
            normalised["per_vkm"] = {f"{name}_per_vkm": value / vkm_total for name, value in totals.items()}
    if not normalised["per_vkm"]:
        normalised["per_vkm_missing"] = "TODO(param): no fleet vehicle-km aggregate in the results or the configs"
    return normalised


def status_from_results(results: Mapping[str, Any], stage_results: Optional[Mapping[Any, Mapping[str, Any]]]) -> str:
    """``done`` only without an error and with every stage ``successful``."""
    if results.get("error"):
        return STATUS_FAILED
    if not stage_results:
        return STATUS_FAILED
    if any(s.get("status") != "successful" for s in stage_results.values()):
        return STATUS_FAILED
    return STATUS_DONE


# --- Validation -------------------------------------------------------------------


def load_schema(schema_path: Path) -> Dict[str, Any]:
    """Load the manifest JSON schema from schema_path."""
    return json.loads(Path(schema_path).read_text(encoding="utf-8"))


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}


def _minimal_errors(value: Any, schema: Mapping[str, Any], where: str) -> List[str]:
    """Subset of JSON Schema used by docs/manifest.schema.json: type, required,
    properties, items, enum, pattern, format date-time."""
    errors: List[str] = []
    expected = schema.get("type")
    if expected:
        # a list of types (e.g. ["string", "null"]) accepts any of them
        allowed = expected if isinstance(expected, list) else [expected]

        def _is(value, name):
            if name == "null":
                return value is None
            return isinstance(value, _TYPES[name]) and not (name in ("integer", "number") and isinstance(value, bool))

        if not any(_is(value, name) for name in allowed):
            return [f"{where}: expected {' or '.join(allowed)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} not in {schema['enum']}")
    if "pattern" in schema and isinstance(value, str) and not re.search(schema["pattern"], value):
        errors.append(f"{where}: {value!r} does not match {schema['pattern']}")
    if schema.get("format") == "date-time" and isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                errors.append(f"{where}: {value!r} has no time zone offset")
        except ValueError:
            errors.append(f"{where}: {value!r} is not an ISO 8601 date-time")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{where}: missing required '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors += _minimal_errors(value[key], sub, f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors += _minimal_errors(item, schema["items"], f"{where}[{i}]")
    return errors


def validate_manifest(manifest: Mapping[str, Any], schema: Mapping[str, Any]) -> List[str]:
    """Schema violations of a manifest, empty when valid.

    Uses ``jsonschema`` with format checking when it is installed, otherwise the
    minimal checker above, which covers every keyword the manifest schema uses.
    """
    try:
        import jsonschema  # type: ignore
    except ImportError:
        return _minimal_errors(dict(manifest), schema, "manifest")
    validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema, format_checker=validator_cls.FORMAT_CHECKER)
    errors = [
        f"manifest.{'.'.join(str(p) for p in e.absolute_path)}: {e.message}"
        for e in validator.iter_errors(dict(manifest))
    ]
    # jsonschema checks "date-time" only with an optional extra installed; apply
    # the same offset rule as the minimal checker so both agree.
    started = manifest.get("started")
    if isinstance(started, str):
        errors += [e for e in _minimal_errors(started, {"format": "date-time"}, "manifest.started") if e not in errors]
    return errors


# --- Writing ---------------------------------------------------------------------


def _dump(manifest: Mapping[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(dict(manifest), f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def _load(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_status(manifest_path: Path, status: str, reason: Optional[str] = None) -> None:
    """Overwrite the schema status of an existing manifest, e.g. when the caller
    sees a failure the optimizer did not report (crash, missing result file)."""
    manifest = _load(manifest_path)
    manifest["status"] = status
    if reason:
        manifest["status_reason"] = reason
    _dump(manifest, manifest_path)


def _repo_relative(path: Path, repo_root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(path)


class ManifestGenerator:
    """Generates manifest.yaml for run traceability."""

    def __init__(
        self,
        run_name: str,
        run_type: str,
        config_path: "Path | List[Path]",
        scenario_path: Path,
        output_dir: Path,
        command: str,
        settings_path: Optional[Path] = None,
        run_id: Optional[str] = None,
        repo_root: Optional[Path] = None,
    ):
        self.run_name = run_name
        self.run_type = run_type
        # Handle single path or list of paths
        if isinstance(config_path, list):
            self.config_paths = [Path(p).resolve() for p in config_path]
        else:
            self.config_paths = [Path(config_path).resolve()]
        self.scenario_path = Path(scenario_path).resolve()
        # settings.csv is a vestige of an earlier REVOL-E-TION fork (a separate file redirecting
        # REVOL-E-TION's I/O paths); upstream 1.7.1 takes --output/--input directly,
        # so there is no such file to hash for scenarios built against it.
        self.settings_path = Path(settings_path).resolve() if settings_path is not None else None
        self.output_dir = Path(output_dir).resolve()
        self.command = command
        self.timestamp = datetime.now(timezone.utc)

        # Determine repo root (for git info). Path.cwd() rather than
        # Path(__file__).parent.parent: __file__ resolves to wherever this module was
        # installed from (e.g. an editable-install build copy, which is not even a git
        # repo), not necessarily the repo tree tandem.plan is actually invoked from.
        self.repo_root = Path(repo_root) if repo_root is not None else Path.cwd()

        # The run ID given by the caller (run_variant.py passes the ID it wrote into
        # RUN.md, so both name the run identically). Without one it is built the
        # same way from the run name. The start gate of D52 sits in run_variant.py and
        # in the GO prototype, a direct `python -m tandem.plan.main` is not refused but
        # gets an _untagged_ ID unless the tree is clean and tagged, which the schema
        # rejects. The model version is recorded only for a clean, tagged tree.
        provenance = resolve_run_provenance(self.repo_root, allow_untagged=True)
        self.git_sha = provenance.git_sha
        self.model_version = provenance.model_version
        self.run_id = run_id or build_run_id(
            run_name, self.model_version, self.timestamp.astimezone().strftime("%Y-%m-%d"), git_sha=self.git_sha
        )

    def generate(
        self,
        config: Any,  # MultiStageConfig
        results_summary: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Generate complete manifest dictionary.

        Parameters
        ----------
        config : MultiStageConfig
            The loaded configuration object
        results_summary : dict, optional
            Summary of run results (added after run completes)

        Returns
        -------
        dict
            Complete manifest
        """
        # Determine timeseries directory
        timeseries_dir = self.scenario_path.parent / "timeseries"
        if not timeseries_dir.exists():
            timeseries_dir = self.scenario_path.parent  # Fallback to scenario dir

        # Compute hashes for all timeseries files
        timeseries_files = {}
        if timeseries_dir.exists() and timeseries_dir.is_dir():
            for ts_file in sorted(timeseries_dir.glob("*.csv")):
                timeseries_files[ts_file.name] = compute_file_hash(ts_file)

        # Schema layer, docs/manifest.schema.json. solver, runtime_s, kpis and
        # normalised are only known after the run and are added by finalize().
        manifest: Dict[str, Any] = {
            "run_id": self.run_id,
            "git_sha": self.git_sha,
            "config_hash": config_stack_hash(self.config_paths),
            "config_path": ", ".join(_repo_relative(p, self.repo_root) for p in self.config_paths),
        }
        if manifest["git_sha"] is None:
            # Schema requires a string. Leaving the key out makes the gap a
            # validation error instead of a misleading placeholder.
            del manifest["git_sha"]
        if self.model_version is not None:
            manifest["model_version"] = self.model_version
        depot = depot_from_path(self.scenario_path)
        if depot is not None:
            manifest["depot"] = depot
        manifest["scenario"] = self.run_name
        manifest["stages"] = [int(s) for s in config.stages]
        manifest["started"] = self.timestamp.isoformat()
        manifest["status"] = STATUS_RUNNING

        manifest.update(
            {
                "run": {
                    "name": self.run_name,
                    "type": self.run_type,
                    "timestamp": self.timestamp.isoformat(),
                    "command": self.command,
                },
                "inputs": {
                    "configs": [
                        {"path": _repo_relative(p, self.repo_root), "sha256": compute_file_hash(p)}
                        for p in self.config_paths
                    ],
                    "scenario": {
                        "path": _repo_relative(self.scenario_path, self.repo_root),
                        "sha256": compute_file_hash(self.scenario_path),
                    },
                    "settings": (
                        {
                            "path": _repo_relative(self.settings_path, self.repo_root),
                            "sha256": compute_file_hash(self.settings_path),
                        }
                        if self.settings_path is not None
                        else None
                    ),
                    "timeseries_dir": _repo_relative(timeseries_dir, self.repo_root),
                    "timeseries_files": timeseries_files,
                },
                "parameters": {
                    "stages": config.stages,
                    "stage_duration_years": config.stage_duration_years,
                    "wacc": config.wacc,
                    "fleet_size_fixed": config.demand_base_num_vehicles,
                    "dem_growth_rate": config.demand_annual_growth_rate,
                    "fleet_replacement_pathway": config.fleet_replacement.pathway_type,
                    "fleet_replacement_icet_max_age_years": config.fleet_replacement.icet_max_age_years,
                    "fleet_replacement_bet_max_age_years": config.fleet_replacement.bet_max_age_years,
                    # D25, D44 B6: start age mode and its source per depot (None with 'zero').
                    "fleet_replacement_start_age": getattr(config.fleet_replacement, "start_age", "zero"),
                    "vehicle_start_age_source": (
                        config.vehicle_start_age.source
                        if getattr(config, "vehicle_start_age", None) is not None
                        else None
                    ),
                    # D74: maintenance mode and the per-km rates of both drivetrains.
                    "vehicle_maintenance": (
                        config.vehicle_maintenance.to_manifest()
                        if getattr(config, "vehicle_maintenance", None) is not None
                        else None
                    ),
                    # D75: tailpipe factor of the depot's diesel trucks (None without the block).
                    "diesel_tailpipe_co2": (
                        {"kg_per_km": config.diesel_tailpipe_co2.kg_per_km}
                        if getattr(config, "diesel_tailpipe_co2", None) is not None
                        else None
                    ),
                    # D25, D31: toll rates and share source (None without the block, enabled false = off).
                    "toll": (config.toll.to_manifest() if getattr(config, "toll", None) is not None else None),
                    # D122 (b), D123 (b): written only when switched on, so the manifests of every earlier
                    # chain keep their keys.
                    **(
                        {"ghg_quota": config.ghg_quota.to_manifest()}
                        if getattr(config, "ghg_quota", None) is not None and config.ghg_quota.enabled
                        else {}
                    ),
                    **(
                        {"co2_budget_scope": config.emissions_scope}
                        if getattr(config, "emissions_scope", "depot_grid") != "depot_grid"
                        else {}
                    ),
                    # D126 (a): floor of the budget path, written only when set.
                    **(
                        {"co2_final_floor_share": config.emissions_final_floor_share}
                        if getattr(config, "emissions_final_floor_share", None) is not None
                        else {}
                    ),
                    "pv_base_cost": config.tech_costs.get("pv", {}).base_cost if "pv" in config.tech_costs else None,
                    "ess_base_cost": config.tech_costs.get("ess", {}).base_cost if "ess" in config.tech_costs else None,
                    "co2_base_limit_kg": config.emissions_base_limit_kg,
                    "co2_final_limit_kg": config.emissions_final_limit_kg,
                },
                "git": get_git_info(self.repo_root),
                # D96 (M4): provenance of the vendored copy, and whether the stages ran with
                # --debugmode (V7, config key revoletion.debugmode).
                "revoletion": {
                    **get_vendored_revoletion_info(self.repo_root),
                    "debugmode": bool(getattr(config, "revoletion_debugmode", False)),
                },
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "gurobi": get_gurobi_version(),
                    "oemof_solph": get_package_version("oemof.solph"),
                    "pandas": get_package_version("pandas"),
                },
                "results": results_summary
                or {
                    "status": "pending",
                    "stages_completed": 0,
                },
            }
        )

        return manifest

    def save(self, manifest: Dict[str, Any]) -> Path:
        """Save manifest to YAML file in output directory."""
        manifest_path = self.output_dir / "manifest.yaml"
        _dump(manifest, manifest_path)
        return manifest_path

    def update_results(self, manifest_path: Path, results_summary: Dict[str, Any]):
        """Update an existing manifest with results summary (legacy block only)."""
        manifest = _load(manifest_path)
        manifest["results"] = results_summary
        _dump(manifest, manifest_path)

    def finalize(
        self,
        manifest_path: Path,
        results: Mapping[str, Any],
        results_summary: Dict[str, Any],
        annual_fleet_vkm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Complete the schema layer after the run and write it.

        ``results`` is what ``SequentialStageOptimizer.optimize()`` returned. Its
        ``stage_results`` (or ``completed_stages`` after an infeasible stage) are
        the same per-stage dicts that go into multi_stage_results.json, so a
        manifest written here and one regenerated later by
        ``scripts/backfill_manifest.py`` agree.
        """
        manifest = _load(manifest_path)
        manifest["results"] = results_summary

        stage_results = results.get("stage_results") or results.get("completed_stages") or {}
        manifest["status"] = status_from_results(results, stage_results)
        manifest["runtime_s"] = (datetime.now(timezone.utc) - self.timestamp).total_seconds()
        manifest["runtime_source"] = RUNTIME_MEASURED

        solver = solver_from_stage_logs(self.output_dir)
        if solver is not None:
            manifest["solver"] = solver
            version = solver_version_for(solver, manifest.get("environment") or {})
            if version is not None:
                manifest["solver_version"] = version

        if stage_results:
            manifest["kpis"] = kpis_from_stage_results(stage_results)
            manifest["normalised"] = normalised_from_stage_results(stage_results, annual_fleet_vkm)
            # V7 (D96): LP status per stage, only present for a run with revoletion.debugmode
            solver_stats = revoletion_solver_stats(stage_results)
            if solver_stats:
                manifest.setdefault("revoletion", {})["solver_stats"] = solver_stats

        # D71 (7): reduced stage time series kept for the charging park back-check
        from .timeseries_export import list_outputs

        series = list_outputs(self.output_dir)
        if series:
            manifest.setdefault("outputs", {})["timeseries"] = series

        _dump(manifest, manifest_path)
        return manifest


def generate_run_name(config_path: Path, scenario_path: Path, run_type: str = "base") -> str:
    """
    Generate a default run name from config and scenario paths.

    Format: {date}_{type}_{depot}_{scenario}
    Example: 2026-01-07_base_depot_b_test_50d
    """
    date_str = datetime.now().strftime("%Y-%m-%d")

    # Extract depot name from scenario path (e.g., inputs/depot_b/scenarios/test_50d.csv -> depot_b)
    # Try to find 'depot_b', 'depot_a', etc. in the path
    path_parts = scenario_path.parts
    depot_name = "unknown"
    for part in path_parts:
        if part in ["depot_b", "depot_a"]:
            depot_name = part
            break

    # Extract scenario name from filename
    scenario_name = scenario_path.stem
    # Remove common prefixes
    for prefix in ["scenarios_", "scenario_"]:
        if scenario_name.startswith(prefix):
            scenario_name = scenario_name[len(prefix) :]

    return f"{date_str}_{run_type}_{depot_name}_{scenario_name}"
