"""Environment for the ``python -m revoletion`` subprocess TANDEM starts per stage.

Since D12 (a) the vendored REVOL-E-TION is flat: ``src/revoletion/`` *is* the package,
next to ``tandem.plan``, ``preprocessing`` and ``reporting``, and it is part of the
``tandem`` distribution. The namespace shadow described in ``the internal decision log`` D-H3
(the name ``revoletion`` binding to the upstream repository root one level above the
real package) can no longer form, so the old correction, which prepended that
repository root to ``PYTHONPATH``, is gone.

What is left is a small guard. ``subprocess_env()`` prepends the live ``src/`` of this
repository to ``PYTHONPATH``. With the normal editable install (a ``.pth`` containing
``<repo>/src``) that is redundant and harmless. It still matters in two cases:

* a strict-mode editable install, where packages are served from a hardlink copy under
  ``build/__editable__...`` that can go stale (``the internal decision log`` D-H2), and
* a caller that only put ``src/`` on its own ``sys.path`` (``scripts/run_variant.py``
  does so), which a child interpreter would not inherit.

In both cases the child must solve with the code in this working tree, not with
whatever an install happens to provide.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional

__all__ = ["live_src_root", "subprocess_env"]


def live_src_root() -> Optional[Path]:
    """Return ``<repo>/src``, the directory that holds the live ``revoletion`` package.

    ``__file__`` is tried first. ``Path.cwd() / "src"`` is the fallback for a strict-mode
    install, where ``__file__`` points into a build copy rather than the repo tree.
    Returns ``None`` when neither contains the package, so callers fall back to the
    installed environment instead of hard-failing.
    """
    candidates = (
        Path(__file__).resolve().parents[2],
        Path.cwd() / "src",
    )
    for candidate in candidates:
        if (candidate / "revoletion" / "__init__.py").is_file():
            return candidate
    return None


def subprocess_env(base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Build the environment for a ``python -m revoletion`` subprocess.

    Prepends the live ``src/`` to ``PYTHONPATH``, any existing ``PYTHONPATH`` is kept
    after it. ``base`` defaults to the current process environment.
    """
    env = dict(os.environ if base is None else base)
    root = live_src_root()
    if root is None:
        return env
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(root), existing]) if existing else str(root)
    return env
