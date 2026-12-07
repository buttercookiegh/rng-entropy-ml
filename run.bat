@echo off
REM One command to reproduce the whole project (Windows):
REM
REM     run.bat                   everything: data, original study, course analyses, report, paper
REM     run.bat --quick           reuse the original study's saved results (about 3 minutes)
REM     run.bat --no-paper        skip the LaTeX build
REM     run.bat --with-reference  also rerun the PyTorch reference network (installs PyTorch)
REM
REM Uses uv if it is installed (exact locked versions); otherwise creates .venv with pip.
setlocal EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

set EXTRA=
for %%A in (%*) do (
    if "%%~A"=="--with-reference" set EXTRA=--extra reference
)

where uv >nul 2>nul
if %ERRORLEVEL%==0 (
    echo ==^> Using uv ^(locked environment^)
    uv sync --locked !EXTRA! || exit /b 1
    uv run --locked !EXTRA! python run_project.py %*
    exit /b !ERRORLEVEL!
)

echo ==^> uv not found; using python + pip in .venv
echo     ^(for exact locked versions install uv: https://docs.astral.sh/uv/^)
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY (
    where python >nul 2>nul && set PY=python
)
if not defined PY (
    echo Python 3.10 or newer is required. 1>&2
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || exit /b 1
if defined EXTRA (
    ".venv\Scripts\python.exe" -m pip install --quiet "torch>=2.14.1" || exit /b 1
)
".venv\Scripts\python.exe" run_project.py %*
exit /b %ERRORLEVEL%
