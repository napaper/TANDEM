"""Provenance of this vendored REVOL-E-TION copy (TANDEM, eighth adaptation, see NOTICE).

Since TANDEM decision D12 (a) this directory is the upstream package vendored flat into the
tandem repository, not an installed distribution, so importlib.metadata finds no
'revoletion' package and upstream's version query failed with a warning in every run. The
upstream origin is recorded here once, read by utils.get_revoletion_python_package_version()
(the run,version_revoletion row of every summary) and by TANDEM's run manifest
(multi_stage.manifest). Must agree with NOTICE (tests/test_d96_revoletion_provenance_debugmode.py).

This module is metadata only and imports nothing. It has no effect on any model or result.
"""

UPSTREAM_REPOSITORY = "git@gitlab.lrz.de:energysystemmodelling/revol-e-tion.git"
UPSTREAM_BRANCH = "main"
UPSTREAM_COMMIT = "a5409d74"
# version in the upstream pyproject.toml at UPSTREAM_COMMIT (TANDEM decision D-T1)
UPSTREAM_VERSION = "1.7.1"

# PEP 440 local version: upstream release plus the TANDEM adaptations listed in NOTICE.
VERSION = f"{UPSTREAM_VERSION}+tandem.{UPSTREAM_COMMIT}"
