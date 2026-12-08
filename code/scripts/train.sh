#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -x "$PROJECT_ROOT/.venv-gpu/bin/python" ]]; then
  PY="$PROJECT_ROOT/.venv-gpu/bin/python"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  PY="$PROJECT_ROOT/.venv/bin/python"
else
  echo 'Create a Linux/WSL virtual environment first; do not reuse a Windows venv.' >&2
  exit 1
fi
cd "$PROJECT_ROOT"
exec "$PY" code/train.py "$@"

