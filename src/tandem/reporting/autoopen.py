"""Build a run's dashboard and, when it is safe to do so, open it.

"Safe" means: a human is sitting in front of this shell. On a VM, over SSH, in
CI, or with output piped into a file, opening a browser is at best useless and
at worst blocks a batch. The decision is therefore split out into
`should_open()`, which is a pure function of the environment and takes no
action, so it can be tested without a browser anywhere near it.

Exactly one dashboard is opened per run. Nothing here touches REVOL-E-TION's own
plotting: `largescalemode` stays as configured and no renderer is switched to
"browser", which is what used to produce a popup per stage.
"""

import os
import sys
import webbrowser
from pathlib import Path
from typing import Optional, Tuple

# Set any of these and the dashboard is never opened. CI systems set the first
# few themselves; TANDEM_NO_BROWSER is ours, for a machine that is interactive
# but where a popup is still unwanted.
_BATCH_ENV = (
    "CI",
    "CONTINUOUS_INTEGRATION",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "JENKINS_URL",
    "BUILD_NUMBER",
    "TANDEM_NO_BROWSER",
)
# A remote shell: there is a terminal, but the display is somewhere else.
_REMOTE_ENV = ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")


def should_open(explicit: Optional[bool] = None) -> Tuple[bool, str]:
    """Decide whether to open a browser here. Returns (decision, reason).

    `explicit` is the resolved --open/--no-open flag: True forces opening, False
    forbids it, None means "decide from the environment". An explicit True still
    wins over the environment, because someone asking for it on a machine we
    guessed wrong about should get it.
    """
    if explicit is False:
        return False, "--no-open"
    if explicit is True:
        return True, "--open (forced)"

    for var in _BATCH_ENV:
        if os.environ.get(var):
            return False, f"batch environment ({var} is set)"
    for var in _REMOTE_ENV:
        if os.environ.get(var):
            return False, f"remote session ({var} is set)"

    # A POSIX box with no display server is a headless VM. Windows and macOS
    # have no DISPLAY and must not be judged by it.
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False, "no DISPLAY or WAYLAND_DISPLAY (headless)"

    # Output redirected into a file or a pipe: nobody is watching.
    try:
        if not sys.stdout.isatty():
            return False, "stdout is not a terminal (not interactive)"
    except (AttributeError, ValueError):
        return False, "stdout cannot be checked"

    return True, "local interactive session"


def _shown(path: Path) -> str:
    """Path as printed: relative to the working directory when inside it."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def open_path(path: Path) -> bool:
    """Open a local file with the desktop default handler. Never raises."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # noqa: S606 - local file, desktop handler
        else:
            webbrowser.open(path.resolve().as_uri())
        return True
    except Exception as exc:  # a failed popup must never fail a run
        print(f"  Dashboard could not be opened: {exc}")
        return False


def build_and_maybe_open(run_dir: Path, explicit: Optional[bool] = None) -> Optional[Path]:
    """Render the dashboard for `run_dir`, then open it if the environment allows.

    Returns the dashboard path, or None when it could not be built. Building and
    opening are deliberately separate: a headless run still gets its dashboard,
    it just gets the path printed instead of a window.
    """
    if not (run_dir / "multi_stage_results.json").exists():
        return None

    from .dashboard import write_dashboard  # local import: keeps the CLI light

    try:
        path = write_dashboard(run_dir)
    except Exception as exc:
        print(f"  Dashboard could not be built: {exc}")
        return None

    decision, reason = should_open(explicit)
    if decision:
        print(f"  Dashboard: {_shown(path)}  (opening it, {reason})")
        open_path(path)
    else:
        print(f"  Dashboard: {_shown(path)}  (not opened, {reason})")
    return path
