from __future__ import annotations

import hashlib
import time
from pathlib import Path
from types import TracebackType
from typing import Self

from .repository import StateBusyError

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX hosts
    fcntl = None


class RunLockBusyError(StateBusyError):
    """Another local process owns the requested run lock."""


class LocalFileLock:
    """Exclusive local advisory lock; never silently degrades to a no-op."""

    def __init__(self, path: str | Path, *, timeout: float = 0.0, poll_interval: float = 0.02):
        self.path = Path(path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._file = None

    def acquire(self) -> Self:
        if fcntl is None:
            raise StateBusyError("unsupported-lock-backend: POSIX advisory locks unavailable")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = self.path.open("a+b")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._file = file
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    file.close()
                    raise RunLockBusyError(f"local lock is busy: {self.path.name}")
                time.sleep(self.poll_interval)
            except OSError:
                file.close()
                raise

    def release(self) -> None:
        if self._file is None:
            return
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


def _lock_path(lock_root: Path, prefix: str, identity: str) -> Path:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return lock_root / f"{prefix}-{digest}.lock"


def run_lock(lock_root: str | Path, run_id: str, *, timeout: float = 0.0) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "run", run_id), timeout=timeout)


def artifact_lock(
    lock_root: str | Path, artifact_id: str, *, timeout: float = 30.0
) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "artifact", artifact_id), timeout=timeout)


def source_lock(
    lock_root: str | Path, source_id: str, *, timeout: float = 30.0
) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "source", source_id), timeout=timeout)
