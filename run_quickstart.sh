#!/usr/bin/env sh
# TANDEM quickstart (D159, D185): run the six stages on the synthetic example depot. Stages 1 to 4 (prepare,
# analyze, electrify, rank) write to outputs/example/, stage 5 solves the electrification path and the diesel
# fleet with the open-source solver HiGHS, then the script prints where the results and the dashboards are.
# Needs only the package installed (pip install -e .), no depot data and no solver licence.
# Illustration of the method on invented data, the numbers are no results. See examples/README.md.
#
#   sh run_quickstart.sh            (PYTHON=/path/to/python sh run_quickstart.sh to pick the interpreter)
set -eu
cd "$(dirname "$0")"

# Interpreter: $PYTHON if set, else the first candidate that can import TANDEM, REVOL-E-TION and HiGHS. The
# activated venv comes first, python3 last, because under Git Bash on Windows python3 may be the Microsoft Store stub.
found=""
first=""
try_python() {
  [ -z "$found" ] && [ -n "$1" ] || return 0
  command -v "$1" >/dev/null 2>&1 || [ -x "$1" ] || [ -x "$1.exe" ] || return 0
  [ -z "$first" ] && first=$1
  if "$1" -c "import tandem.plan, revoletion, highspy" >/dev/null 2>&1; then found=$1; fi
}
if [ -n "${PYTHON:-}" ]; then
  try_python "$PYTHON"
else
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    try_python "$VIRTUAL_ENV/Scripts/python"
    try_python "$VIRTUAL_ENV/bin/python"
  fi
  for p in .venv/bin/python .venv/Scripts/python .venv312/Scripts/python python python3; do try_python "$p"; done
fi
if [ -z "$found" ]; then
  echo "TANDEM is not installed for ${PYTHON:-any interpreter found} (needs: import tandem.plan, revoletion, highspy)."
  echo "Run first:  ${first:-python} -m pip install -e .   (or PYTHON=/path/to/python sh run_quickstart.sh)"
  exit 1
fi
PYTHON=$found
echo "Python: $PYTHON"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# A previous quickstart run is moved aside, run_variant.py never overwrites a finished run.
stamp=$(date +%Y%m%d_%H%M%S)
for v in example_base example_diesel_only; do
  if [ -e "runs/$v" ]; then
    mkdir -p "runs/_archive/quickstart_$stamp"
    mv "runs/$v" "runs/_archive/quickstart_$stamp/$v"
    echo "previous runs/$v moved to runs/_archive/quickstart_$stamp/"
  fi
done

start=$(date +%s)
for stage in prepare analyze electrify rank; do
  echo "== tandem $stage --depot example"
  "$PYTHON" -m tandem.cli "$stage" --depot example
done
for v in example_base example_diesel_only; do
  "$PYTHON" scripts/run_variant.py --variant "$v" --no-open
done
"$PYTHON" examples/quickstart_summary.py
echo "Total wall clock: $(( $(date +%s) - start )) s. Results stay in runs/, which git ignores."
