from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from build_sidecar import PINNED_PYTHON, _requirements_path, _venv_python


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def _select_bootstrap_python() -> str:
    override = os.environ.get("DATAFORGE_DESKTOP_BOOTSTRAP_PYTHON", "").strip()
    if override:
        return override
    if sys.version_info[:3] == PINNED_PYTHON:
        return sys.executable
    return shutil.which("python3") or shutil.which("python") or sys.executable


def main() -> int:
    desktop_root = Path(__file__).resolve().parents[1]
    python = _select_bootstrap_python()
    probe = subprocess.run(
        [
            python,
            "-c",
            (
                "import sys; raise SystemExit("
                f"0 if sys.version_info[:3] == {PINNED_PYTHON!r} "
                "else 'Sidecar builds require Python 3.12.14')"
            ),
        ],
        check=False,
    )
    if probe.returncode:
        raise SystemExit(probe.returncode)

    venv_dir = desktop_root / ".venv"
    _run([python, "-m", "venv", "--clear", str(venv_dir)])

    venv_python = _venv_python(desktop_root)
    requirements = _requirements_path(desktop_root)
    if not requirements.is_file():
        raise SystemExit(f"Missing sidecar requirements for {platform.system()}: {requirements.name}")

    _run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "-r",
            str(requirements),
        ]
    )
    _run([str(venv_python), "-m", "pip", "check"])
    _run([python, str(desktop_root / "scripts" / "build_sidecar.py"), "--check-environment"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
