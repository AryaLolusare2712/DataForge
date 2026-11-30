from __future__ import annotations

import codecs
import zipfile
from pathlib import Path
from urllib.parse import unquote

from .errors import stage_error

_MAX_ZIP_ENTRIES = 100_000
_IO_CHUNK = 1024 * 1024


def safe_suffix_hint(source_locator: str, *, metadata_suffix_hint: object = "") -> str:
    """Extract a suffix without resolving or opening the locator."""

    raw = source_locator.split("?", 1)[0].split("#", 1)[0]
    final = unquote(raw.rsplit("/", 1)[-1])
    suffix = Path(final).suffix
    try:
        suffix.encode("ascii")
    except UnicodeEncodeError:
        return ""
    if suffix:
        return suffix.lower()
    if isinstance(metadata_suffix_hint, str):
        metadata_suffix = metadata_suffix_hint.lower()
        if metadata_suffix in {".txt", ".md"}:
            return metadata_suffix
    return ""


def _zip_kind(workfile: Path) -> str | None:
    try:
        with zipfile.ZipFile(workfile) as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise ValueError("zip entry limit")
            names: set[str] = set()
            for info in infos:
                name = info.filename.replace("\\", "/")
                if (
                    info.flag_bits & 0x1
                    or name.startswith("/")
                    or any(part == ".." for part in name.split("/"))
                ):
                    raise ValueError("unsafe zip entry")
                names.add(name)
            has_docx = "[Content_Types].xml" in names and "word/document.xml" in names
            has_pptx = (
                "[Content_Types].xml" in names and "ppt/presentation.xml" in names
            )
            if has_docx and has_pptx:
                raise ValueError("ambiguous OpenXML container")
            if has_docx:
                return "docx"
            if has_pptx:
                return "pptx"
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return None


def _text_encoding(workfile: Path) -> str:
    with workfile.open("rb") as stream:
        prefix = stream.read(3)
    if prefix.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    return "utf-8"


def validate_text_encoding(workfile: Path) -> None:
    encoding = _text_encoding(workfile)
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    with workfile.open("rb") as stream:
        while True:
            chunk = stream.read(_IO_CHUNK)
            if not chunk:
                break
            text = decoder.decode(chunk, final=False)
            if "\x00" in text:
                raise UnicodeDecodeError(
                    encoding, chunk, 0, len(chunk), "NUL character"
                )
        text = decoder.decode(b"", final=True)
        if "\x00" in text:
            raise UnicodeDecodeError(encoding, b"", 0, 0, "NUL character")


def detect_document_type(workfile: Path, *, suffix_hint: str = "") -> str:
    try:
        with workfile.open("rb") as stream:
            prefix = stream.read(5)
            if prefix == b"%PDF-":
                return "pdf"
    except OSError:
        raise stage_error("DF230") from None

    if prefix[:2] == b"PK":
        kind = _zip_kind(workfile)
        if kind is not None:
            return kind
        raise stage_error("DF230")

    if suffix_hint in {".txt", ".md"}:
        return "txt" if suffix_hint == ".txt" else "markdown"

    raise stage_error("DF230")
