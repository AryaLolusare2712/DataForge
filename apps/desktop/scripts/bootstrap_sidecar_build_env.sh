#!/bin/sh
set -eu

DESKTOP_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${DATAFORGE_DESKTOP_BOOTSTRAP_PYTHON:-python3}
VENV="$DESKTOP_ROOT/.venv"

"$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info[:3] == (3, 12, 14) else "Sidecar builds require Python 3.12.14")'
"$PYTHON" -m venv --clear "$VENV"
"$VENV/bin/python" -m pip install --disable-pip-version-check --no-input -r "$DESKTOP_ROOT/sidecar-build-requirements.txt"
"$VENV/bin/python" -m pip check
"$PYTHON" "$DESKTOP_ROOT/scripts/build_sidecar.py" --check-environment
