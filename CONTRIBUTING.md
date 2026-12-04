# Contributing

TANDEM is research code behind a peer-reviewed study. Issues and pull requests are welcome when they keep every
published number reproducible.

## Ground rules

1. **Provenance.** A run that may enter a publication starts from a clean tree whose commit carries a version tag
   (`v<major>.<minor>` or `v<major>.<minor>.<patch>`). Its run ID and manifest name the tag, the commit and every
   input hash.
2. **Parameters carry evidence.** A cost or physical value needs its source in the row of
   `docs/parameters_matrix.csv`. A missing value is marked `TODO(param)`, never guessed.
3. **Confidential data stays out.** Depot telematics belong in `data/`, which git ignores. Texts name the depots of
   the article only as Depot A, B and C.
4. **Invariants of the plan stage.** Stage linking, monotone capacity, residual values and discounting
   ([`src/tandem/plan/README.md`](src/tandem/plan/README.md)) hold for every change. A pull request that changes
   one of them says so and explains why.

## Workflow

```bash
git switch -c <topic>/<short-name>
pytest -q                                # the full suite must stay green
python scripts/apply_parameters.py       # parameter matrix against configs, must show no difference
```

Code and comments are in English. Changes to the vendored REVOL-E-TION under `src/revoletion/` are listed in its
`NOTICE`.

## References to internal documents

Comments and config file names refer to design decisions as `D<number>` (for example `D29` for the year profile).
They point to the project's internal decision log, which is not public. The comment next to each reference states
the decision itself. Comments that name `docs/parameters_matrix.csv` or `docs/*.md` point to internal evidence notes
and working documents in German. The public evidence of every parameter is the source column of
`docs/parameters_matrix.csv` and Appendix C and Table D.2 of the article.
