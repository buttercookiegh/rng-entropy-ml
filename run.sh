#!/usr/bin/env bash
# One command to reproduce the whole project (macOS / Linux):
#
#     ./run.sh                 everything: data, original study, course analyses, report, paper
#     ./run.sh --quick         reuse the original study's saved results (about 3 minutes)
#     ./run.sh --no-paper      skip the LaTeX build
#     ./run.sh --with-reference  also rerun the PyTorch reference network (installs PyTorch)
#
# Uses uv if it is installed (exact locked versions); otherwise creates .venv with pip.
set -euo pipefail
cd "$(dirname "$0")"

extra=()
for arg in "$@"; do
  [[ "$arg" == "--with-reference" ]] && extra=(--extra reference)
done

if command -v uv >/dev/null 2>&1; then
  echo "==> Using uv (locked environment)"
  uv sync --locked ${extra[@]+"${extra[@]}"}
  exec uv run --locked ${extra[@]+"${extra[@]}"} python run_project.py "$@"
fi

echo "==> uv not found; using python + pip in .venv"
echo "    (for exact locked versions install uv: https://docs.astral.sh/uv/)"
PY=""
for candidate in python3.11 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$candidate"; break
  fi
done
if [[ -z "$PY" ]]; then
  echo "Python 3.10 or newer is required." >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
if [[ ${#extra[@]} -gt 0 ]]; then
  .venv/bin/python -m pip install --quiet "torch>=2.14.1"
fi
exec .venv/bin/python run_project.py "$@"
