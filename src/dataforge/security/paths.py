"""Portable validation for externally supplied relative file names."""

from pathlib import Path, PurePosixPath, PureWindowsPath


def external_relative_path(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    windows = PureWindowsPath(name)
    path = PurePosixPath(normalized)
    if (
        not normalized or "\x00" in normalized or ":" in normalized
        or windows.drive or windows.root or path.is_absolute()
        or any(part in {".", ".."} for part in normalized.rstrip("/").split("/"))
        or not path.parts
    ):
        raise ValueError("Unsafe external relative path")
    return path


def contained_destination(root: Path, name: str) -> Path:
    relative = external_relative_path(name)
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("External path escapes destination")
    return target
