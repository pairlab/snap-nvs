#!/usr/bin/env bash
# Create/reuse the repository-local environment and install the release.
# PYTHON selects the interpreter used to create .venv; extra arguments go to pip.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"

"${PYTHON}" -m venv "${PROJECT_ROOT}/.venv"
"${PROJECT_ROOT}/.venv/bin/python" -m pip install --editable "${PROJECT_ROOT}" "$@"
printf 'Installed SNAP. Activate with: source "%s/.venv/bin/activate"\n' "${PROJECT_ROOT}"
