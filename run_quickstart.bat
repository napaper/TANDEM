@echo off
rem TANDEM quickstart (D159, D185): run the six stages on the synthetic example depot. Stages 1 to 4 (prepare,
rem analyze, electrify, rank) write to outputs\example\, stage 5 solves the electrification path and the diesel
rem fleet with the open-source solver HiGHS, then the script prints where the results and the dashboards are.
rem Needs only the package installed (pip install -e .), no depot data and no solver licence.
rem Illustration of the method on invented data, the numbers are no results. See examples\README.md.
rem
rem   run_quickstart.bat            (set PYTHON=C:\path\to\python.exe first to pick the interpreter)
setlocal
cd /d "%~dp0"

if not defined PYTHON (
  if exist ".venv\Scripts\python.exe" (set "PYTHON=.venv\Scripts\python.exe") else (
    if exist ".venv312\Scripts\python.exe" (set "PYTHON=.venv312\Scripts\python.exe") else (set "PYTHON=python"))
)
"%PYTHON%" -c "import tandem.plan, revoletion, highspy" >nul 2>&1
if errorlevel 1 (
  echo TANDEM is not installed for %PYTHON%. Run first:  %PYTHON% -m pip install -e .
  exit /b 1
)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

rem A previous quickstart run is moved aside, run_variant.py never overwrites a finished run.
for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%t"
for %%v in (example_base example_diesel_only) do (
  if exist "runs\%%v" (
    if not exist "runs\_archive\quickstart_%STAMP%" mkdir "runs\_archive\quickstart_%STAMP%"
    move "runs\%%v" "runs\_archive\quickstart_%STAMP%\%%v" >nul
    echo previous runs\%%v moved to runs\_archive\quickstart_%STAMP%\
  )
)

for %%s in (prepare analyze electrify rank) do (
  echo == tandem %%s --depot example
  "%PYTHON%" -m tandem.cli %%s --depot example
  if errorlevel 1 exit /b 1
)
for %%v in (example_base example_diesel_only) do (
  "%PYTHON%" scripts\run_variant.py --variant %%v --no-open
  if errorlevel 1 exit /b 1
)
"%PYTHON%" examples\quickstart_summary.py
echo Results stay in runs\, which git ignores.
endlocal
