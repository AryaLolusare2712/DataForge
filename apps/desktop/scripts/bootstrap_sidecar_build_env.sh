#!/bin/sh
set -eu

DESKTOP_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${DATAFORGE_DESKTOP_BOOTSTRAP_PYTHON:-python3}
VENV="$DESKTOP_ROOT/.venv"
OS_NAME=$(uname -s)

case "$OS_NAME" in
  Darwin) REQUIREMENTS="$DESKTOP_ROOT/sidecar-build-requirements.txt" ;;
  Linux) REQUIREMENTS="$DESKTOP_ROOT/sidecar-build-requirements.linux.txt" ;;
  *) echo "Use python scripts/bootstrap_sidecar_build_env.py on $OS_NAME" >&2; exit 2 ;;
esac

"$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info[:3] == (3, 12, 14) else "Sidecar builds require Python 3.12.14")'
"$PYTHON" -m venv --clear "$VENV"
"$VENV/bin/python" -m pip install --disable-pip-version-check --no-input -r "$REQUIREMENTS"
"$VENV/bin/python" -m pip check
"$PYTHON" "$DESKTOP_ROOT/scripts/build_sidecar.py" --check-environment
