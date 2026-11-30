from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

BLOCK_TYPES = frozenset(
    {"heading", "paragraph", "list_item", "table", "caption", "code", "text"}
)


def normalize_text(value: str) -> str:
    value = (
        unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    )
    value = "\n".join(line.rstrip() for line in value.split("\n"))
    return value.strip("\n  \t")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def table_content(rows: Iterable[Iterable[object]]) -> str:
    normalized = [[normalize_text(str(cell)) for cell in row] for row in rows]
    return canonical_json({"rows": normalized})


def safe_extensions(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return {}
    return dict(value)


def heading_path(stack: list[str], level: int, content: str) -> tuple[str, ...]:
    del stack[level - 1 :]
    stack.append(content)
    return tuple(stack)
