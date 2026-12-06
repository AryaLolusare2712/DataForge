"""Versioned multimodal bundle manifests, SQLite asset lineage, and read-only views."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import struct
import wave
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

from dataforge.artifacts.local import LocalArtifactStore
from dataforge.domain.artifact import ArtifactRef
from dataforge.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge.state.repository import SQLiteStateRepository, canonical_json

from .models import StudioError, _workspace_dir, require_text, utc_now_iso

BUNDLE_SCHEMA_VERSION = "dataforge.multimodal.bundle.v1"
STUDIO_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
BundleModality = Literal["text", "vlm", "audio_stt"]
BundleSplit = Literal["train", "val", "test"]
ContentPartType = Literal["text", "image", "audio"]

VALID_BUNDLE_MODALITIES: frozenset[str] = frozenset({"text", "vlm", "audio_stt"})
VALID_BUNDLE_SPLITS: tuple[str, ...] = ("train", "val", "test")
_RESERVED_BUNDLE_TOP_DIRS: frozenset[str] = frozenset({"manifest.json", "shards"})
_STREAM_CHUNK_BYTES = 1024 * 1024


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StudioError("DF618", f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StudioError("DF618", f"{name} must be a non-negative integer")
    return value


def _validate_digest(digest: str, field_name: str = "asset_digest") -> str:
    clean = require_text(digest, field_name, max_chars=128)
    if not clean.startswith("sha256:") or len(clean) != 71:
        raise StudioError("DF618", f"{field_name} must be a sha256:<64-hex> digest")
    hex_part = clean.split(":", 1)[1]
    try:
        int(hex_part, 16)
    except ValueError:
        raise StudioError("DF618", f"{field_name} contains non-hexadecimal characters") from None
    return f"sha256:{hex_part.lower()}"


def _stream_hash_and_size(stream: BinaryIO) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while chunk := stream.read(_STREAM_CHUNK_BYTES):
        digest.update(chunk)
        total += len(chunk)
    return f"sha256:{digest.hexdigest()}", total


def _sniff_png_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
        width, height = struct.unpack(">II", header[16:24])
        if width > 0 and height > 0:
            return width, height
    return None


def _sniff_gif_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) >= 10 and header[:6] in {b"GIF87a", b"GIF89a"}:
        width, height = struct.unpack("<HH", header[6:10])
        if width > 0 and height > 0:
            return width, height
    return None


def _sniff_jpeg_dimensions(stream: BinaryIO) -> tuple[int, int] | None:
    stream.seek(0)
    if stream.read(2) != b"\xff\xd8":
        return None
    while True:
        marker_prefix = stream.read(1)
        if not marker_prefix:
            return None
        if marker_prefix != b"\xff":
            continue
        marker = stream.read(1)
        while marker == b"\xff":
            marker = stream.read(1)
        if not marker:
            return None
        code = marker[0]
        if code in {0xD8, 0xD9, 0x01} or 0xD0 <= code <= 0xD7:
            continue
        raw_len = stream.read(2)
        if len(raw_len) < 2:
            return None
        seg_len = struct.unpack(">H", raw_len)[0]
        if seg_len < 2:
            return None
        if code in {
            0xC0, 0xC1, 0xC2, 0xC3,
            0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB,
            0xCD, 0xCE, 0xCF,
        }:
            sof_hdr = stream.read(5)
            if len(sof_hdr) < 5:
                return None
            height, width = struct.unpack(">HH", sof_hdr[1:5])
            if width > 0 and height > 0:
                return width, height
            return None
        stream.seek(seg_len - 2, os.SEEK_CUR)


def _sniff_image_dimensions(path_handle: BinaryIO) -> tuple[int, int] | None:
    try:
        pos = path_handle.tell()
        header = path_handle.read(32)
        for fn in (_sniff_png_dimensions, _sniff_gif_dimensions):
            dims = fn(header)
            if dims is not None:
                return dims
        if header.startswith(b"\xff\xd8"):
            return _sniff_jpeg_dimensions(path_handle)
        return None
    except Exception:
        return None
    finally:
        path_handle.seek(0)


def _sniff_wav_duration_ms(path_handle: BinaryIO) -> int | None:
    try:
        header = path_handle.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None
        path_handle.seek(0)
        with wave.open(path_handle, "rb") as wav:
            rate = wav.getframerate()
            frames = wav.getnframes()
            if rate > 0 and frames >= 0:
                return int(round((frames * 1000.0) / rate))
        return None
    except Exception:
        return None
    finally:
        path_handle.seek(0)


@dataclass(frozen=True)
class DecodeBudget:
    """Hard decode and size caps enforced during asset registration and bundle compilation."""

    max_image_pixels: int = 16_777_216
    max_asset_bytes: int = 50 * 1024 * 1024
    max_bundle_bytes: int = 10 * 1024 * 1024 * 1024
    max_audio_duration_ms: int = 600_000
    max_shard_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        _positive_int(self.max_image_pixels, "max_image_pixels")
        _positive_int(self.max_asset_bytes, "max_asset_bytes")
        _positive_int(self.max_bundle_bytes, "max_bundle_bytes")
        _positive_int(self.max_audio_duration_ms, "max_audio_duration_ms")
        _positive_int(self.max_shard_bytes, "max_shard_bytes")

    def validate_asset_metadata(
        self,
        *,
        media_type: str,
        byte_size: int,
        metadata: Mapping[str, Any],
        sniffed_image_dims: tuple[int, int] | None = None,
        sniffed_audio_ms: int | None = None,
    ) -> None:
        if byte_size > self.max_asset_bytes:
            raise StudioError(
                "DF618",
                f"Asset size {byte_size} exceeds decode budget max_asset_bytes={self.max_asset_bytes}",
            )
        if media_type.startswith("image/"):
            dims_pairs: list[tuple[int, int]] = []
            width = metadata.get("width")
            height = metadata.get("height")
            if width is not None or height is not None:
                dims_pairs.append((_positive_int(width, "metadata.width"), _positive_int(height, "metadata.height")))
            if sniffed_image_dims is not None:
                dims_pairs.append(sniffed_image_dims)
            for w, h in dims_pairs:
                pixels = w * h
                if pixels > self.max_image_pixels:
                    raise StudioError(
                        "DF618",
                        f"Image pixel count {w}x{h}={pixels} exceeds max_image_pixels={self.max_image_pixels}",
                    )
        if media_type.startswith("audio/"):
            durations: list[int] = []
            if "duration_ms" in metadata and metadata["duration_ms"] is not None:
                durations.append(_non_negative_int(metadata["duration_ms"], "metadata.duration_ms"))
            if sniffed_audio_ms is not None:
                durations.append(sniffed_audio_ms)
            for duration_ms in durations:
                if duration_ms > self.max_audio_duration_ms:
                    raise StudioError(
                        "DF618",
                        f"Audio duration {duration_ms}ms exceeds max_audio_duration_ms={self.max_audio_duration_ms}",
                    )


@dataclass(frozen=True)
class MultimodalAssetRecord:
    """Tracked media asset stored in LocalArtifactStore and indexed in SQLite."""

    asset_digest: str
    artifact_id: str
    media_type: str
    byte_size: int
    metadata: dict[str, Any] = field(default_factory=dict)
    rights: dict[str, Any] = field(default_factory=dict)
    parent_digest: str | None = None
    transform_fingerprint: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "asset_digest", _validate_digest(self.asset_digest))
        object.__setattr__(self, "artifact_id", require_text(self.artifact_id, "artifact_id", max_chars=256))
        object.__setattr__(self, "media_type", require_text(self.media_type, "media_type", max_chars=128).lower())
        _non_negative_int(self.byte_size, "byte_size")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "rights", dict(self.rights))
        if self.parent_digest is not None:
            parent = _validate_digest(self.parent_digest, "parent_digest")
            if parent == self.asset_digest:
                raise StudioError("DF618", "parent_digest cannot reference the asset itself")
            object.__setattr__(self, "parent_digest", parent)
        object.__setattr__(self, "transform_fingerprint", str(self.transform_fingerprint or "").strip())
        object.__setattr__(self, "created_at", str(self.created_at or utc_now_iso()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_digest": self.asset_digest,
            "artifact_id": self.artifact_id,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "metadata": dict(self.metadata),
            "rights": dict(self.rights),
            "parent_digest": self.parent_digest,
            "transform_fingerprint": self.transform_fingerprint,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MultimodalAssetRecord:
        return cls(
            asset_digest=str(raw["asset_digest"]),
            artifact_id=str(raw["artifact_id"]),
            media_type=str(raw["media_type"]),
            byte_size=int(raw["byte_size"]),
            metadata=dict(raw.get("metadata") or {}),
            rights=dict(raw.get("rights") or {}),
            parent_digest=raw.get("parent_digest"),
            transform_fingerprint=str(raw.get("transform_fingerprint") or ""),
            created_at=str(raw.get("created_at") or ""),
        )


@dataclass(frozen=True)
class MultimodalContentPart:
    """Typed content part inside a multimodal conversation turn."""

    type: ContentPartType
    text: str | None = None
    asset_digest: str | None = None
    rel_path: str | None = None
    clip_start_ms: int | None = None
    clip_end_ms: int | None = None

    def __post_init__(self) -> None:
        if self.type not in {"text", "image", "audio"}:
            raise StudioError("DF618", f"Unsupported content part type: {self.type!r}")
        if self.type == "text":
            object.__setattr__(self, "text", require_text(self.text, "part.text", max_chars=262_144))
            return
        if self.asset_digest is not None:
            object.__setattr__(self, "asset_digest", _validate_digest(self.asset_digest, "part.asset_digest"))
        rel = require_text(self.rel_path, "part.rel_path", max_chars=512)
        normalized_rel = external_relative_path(rel).as_posix()
        object.__setattr__(self, "rel_path", normalized_rel)
        if self.clip_start_ms is not None:
            _non_negative_int(self.clip_start_ms, "clip_start_ms")
        if self.clip_end_ms is not None:
            _non_negative_int(self.clip_end_ms, "clip_end_ms")
        if self.clip_start_ms is not None and self.clip_end_ms is not None and self.clip_end_ms < self.clip_start_ms:
            raise StudioError("DF618", "clip_end_ms must be >= clip_start_ms")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.type}
        if self.type == "text":
            payload["text"] = self.text
            return payload
        if self.asset_digest is not None:
            payload["asset_digest"] = self.asset_digest
        if self.rel_path is not None:
            payload["rel_path"] = self.rel_path
        if self.clip_start_ms is not None:
            payload["clip_start_ms"] = self.clip_start_ms
        if self.clip_end_ms is not None:
            payload["clip_end_ms"] = self.clip_end_ms
        return payload


@dataclass(frozen=True)
class MultimodalSample:
    """Canonical training/eval sample referencing registered assets and split groups."""

    sample_id: str
    split: BundleSplit
    split_group: str
    messages: tuple[Mapping[str, Any], ...]
    target: str | None = None
    asset_refs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", require_text(self.sample_id, "sample_id", max_chars=256))
        if self.split not in VALID_BUNDLE_SPLITS:
            raise StudioError("DF618", f"split must be one of {VALID_BUNDLE_SPLITS}")
        object.__setattr__(self, "split_group", require_text(self.split_group, "split_group", max_chars=256))
        if not self.messages:
            raise StudioError("DF618", "MultimodalSample.messages must not be empty")
        normalized_msgs: list[dict[str, Any]] = []
        collected_refs: dict[str, str] = {}
        for asset_digest, rel_path in self.asset_refs:
            digest = _validate_digest(asset_digest, "asset_refs.asset_digest")
            try:
                norm_rel = external_relative_path(rel_path).as_posix()
            except ValueError as exc:
                raise StudioError("DF618", f"Unsafe bundle asset rel_path {rel_path!r}: {exc}") from exc
            if norm_rel.split("/", 1)[0].lower() in _RESERVED_BUNDLE_TOP_DIRS:
                raise StudioError("DF618", f"Asset rel_path uses reserved bundle path: {norm_rel!r}")
            key = destination_key(norm_rel)
            if key in collected_refs and collected_refs[key] != digest:
                raise StudioError("DF618", f"Conflicting asset_digest values for rel_path {norm_rel!r}")
            collected_refs[key] = digest

        rel_by_key: dict[str, tuple[str, str]] = {}
        for asset_digest, rel_path in self.asset_refs:
            digest = _validate_digest(asset_digest, "asset_refs.asset_digest")
            norm_rel = external_relative_path(rel_path).as_posix()
            rel_by_key[destination_key(norm_rel)] = (digest, norm_rel)

        for msg in self.messages:
            if not isinstance(msg, Mapping):
                raise StudioError("DF618", "Each message must be an object")
            role = require_text(msg.get("role"), "message.role", max_chars=64)
            content = msg.get("content")
            if isinstance(content, str):
                normalized_msgs.append({"role": role, "content": content})
                continue
            if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
                raise StudioError("DF618", "message.content must be a string or list of content parts")
            parts_out: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, Mapping):
                    raise StudioError("DF618", "message content part must be an object")
                ptype = str(part.get("type") or "").strip()
                if ptype == "text":
                    norm_part = MultimodalContentPart(type="text", text=part.get("text"))
                elif ptype in {"image", "audio"}:
                    raw_rel = part.get("rel_path") or part.get("path") or part.get("image") or part.get("audio")
                    try:
                        norm_rel = external_relative_path(str(raw_rel or "")).as_posix()
                    except ValueError as exc:
                        raise StudioError("DF618", f"Unsafe content part path {raw_rel!r}: {exc}") from exc
                    if norm_rel.split("/", 1)[0].lower() in _RESERVED_BUNDLE_TOP_DIRS:
                        raise StudioError("DF618", f"Content part rel_path uses reserved path: {norm_rel!r}")
                    raw_digest = part.get("asset_digest")
                    if raw_digest is None:
                        existing = rel_by_key.get(destination_key(norm_rel))
                        if existing is None:
                            raise StudioError(
                                "DF618",
                                f"Content part referencing {norm_rel!r} must include asset_digest or match sample.asset_refs",
                            )
                        raw_digest = existing[0]
                    norm_part = MultimodalContentPart(
                        type=ptype,  # type: ignore[arg-type]
                        asset_digest=str(raw_digest),
                        rel_path=norm_rel,
                        clip_start_ms=part.get("clip_start_ms"),
                        clip_end_ms=part.get("clip_end_ms"),
                    )
                    key = destination_key(norm_rel)
                    assert norm_part.asset_digest is not None
                    if key in rel_by_key and rel_by_key[key][0] != norm_part.asset_digest:
                        raise StudioError("DF618", f"Mismatched asset_digest for {norm_rel!r}")
                    rel_by_key[key] = (norm_part.asset_digest, norm_rel)
                else:
                    raise StudioError("DF618", f"Unsupported message part type: {ptype!r}")
                parts_out.append(norm_part.to_dict())
            normalized_msgs.append({"role": role, "content": parts_out})

        object.__setattr__(self, "messages", tuple(normalized_msgs))
        object.__setattr__(self, "asset_refs", tuple(sorted(rel_by_key.values(), key=lambda pair: pair[1])))
        if self.target is not None:
            object.__setattr__(self, "target", str(self.target))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sample_id": self.sample_id,
            "split": self.split,
            "split_group": self.split_group,
            "messages": [dict(m) for m in self.messages],
            "asset_refs": [
                {"asset_digest": digest, "rel_path": rel_path}
                for digest, rel_path in self.asset_refs
            ],
        }
        if self.target is not None:
            payload["target"] = self.target
        return payload


@dataclass(frozen=True)
class BundleShardRecord:
    """Metadata describing one JSONL shard inside a compiled multimodal bundle."""

    rel_path: str
    artifact_id: str
    sha256: str
    byte_size: int
    sample_count: int
    split_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "artifact_id": self.artifact_id,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "sample_count": self.sample_count,
            "split_counts": dict(self.split_counts),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BundleShardRecord:
        return cls(
            rel_path=str(raw["rel_path"]),
            artifact_id=str(raw["artifact_id"]),
            sha256=_validate_digest(str(raw["sha256"]), "shard.sha256"),
            byte_size=_non_negative_int(raw["byte_size"], "shard.byte_size"),
            sample_count=_non_negative_int(raw["sample_count"], "shard.sample_count"),
            split_counts={str(k): int(v) for k, v in dict(raw.get("split_counts") or {}).items()},
        )


@dataclass(frozen=True)
class BundleAssetEntry:
    """Manifest entry binding a relative bundle path to an immutable asset digest."""

    rel_path: str
    asset_digest: str
    artifact_id: str
    media_type: str
    byte_size: int
    split: BundleSplit
    split_group: str
    parent_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "asset_digest": self.asset_digest,
            "artifact_id": self.artifact_id,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "split": self.split,
            "split_group": self.split_group,
            "parent_digest": self.parent_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BundleAssetEntry:
        split = str(raw["split"])
        if split not in VALID_BUNDLE_SPLITS:
            raise StudioError("DF618", f"Invalid bundle asset split: {split!r}")
        parent = raw.get("parent_digest")
        return cls(
            rel_path=external_relative_path(str(raw["rel_path"])).as_posix(),
            asset_digest=_validate_digest(str(raw["asset_digest"])),
            artifact_id=require_text(raw["artifact_id"], "asset.artifact_id", max_chars=256),
            media_type=require_text(raw["media_type"], "asset.media_type", max_chars=128),
            byte_size=_non_negative_int(raw["byte_size"], "asset.byte_size"),
            split=split,  # type: ignore[arg-type]
            split_group=require_text(raw["split_group"], "asset.split_group", max_chars=256),
            parent_digest=_validate_digest(str(parent), "asset.parent_digest") if parent else None,
        )


def _compute_bundle_digest(
    *,
    schema_version: str,
    modality: str,
    shards: Sequence[BundleShardRecord],
    assets: Sequence[BundleAssetEntry],
    split_counts: Mapping[str, int],
    total_asset_bytes: int,
) -> str:
    payload = {
        "schema_version": schema_version,
        "modality": modality,
        "shards": [s.to_dict() for s in shards],
        "assets": [
            {
                "rel_path": a.rel_path,
                "asset_digest": a.asset_digest,
                "artifact_id": a.artifact_id,
                "byte_size": a.byte_size,
                "split": a.split,
                "split_group": a.split_group,
            }
            for a in sorted(assets, key=lambda item: item.rel_path)
        ],
        "split_counts": {k: int(split_counts.get(k, 0)) for k in VALID_BUNDLE_SPLITS},
        "total_asset_bytes": int(total_asset_bytes),
    }
    encoded = canonical_json(payload).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


@dataclass(frozen=True)
class MultimodalBundleManifest:
    """Immutable manifest describing a verified, split-leak-free multimodal dataset bundle."""

    bundle_id: str
    schema_version: str
    modality: BundleModality
    bundle_digest: str
    manifest_artifact_id: str
    shards: tuple[BundleShardRecord, ...]
    assets: tuple[BundleAssetEntry, ...]
    split_counts: dict[str, int]
    total_asset_bytes: int
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "schema_version": self.schema_version,
            "modality": self.modality,
            "bundle_digest": self.bundle_digest,
            "manifest_artifact_id": self.manifest_artifact_id,
            "shards": [s.to_dict() for s in self.shards],
            "assets": [a.to_dict() for a in self.assets],
            "split_counts": dict(self.split_counts),
            "total_asset_bytes": self.total_asset_bytes,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MultimodalBundleManifest:
        schema_version = require_text(raw.get("schema_version"), "schema_version", max_chars=128)
        if schema_version != BUNDLE_SCHEMA_VERSION:
            raise StudioError("DF618", f"Unsupported bundle schema_version: {schema_version!r}")
        modality = str(raw.get("modality") or "")
        if modality not in VALID_BUNDLE_MODALITIES:
            raise StudioError("DF618", f"Unsupported bundle modality: {modality!r}")
        shards = tuple(BundleShardRecord.from_dict(s) for s in (raw.get("shards") or ()))
        if not shards:
            raise StudioError("DF618", "Bundle manifest must contain at least one shard")
        assets = tuple(BundleAssetEntry.from_dict(a) for a in (raw.get("assets") or ()))
        split_counts = {str(k): int(v) for k, v in dict(raw.get("split_counts") or {}).items()}
        total_asset_bytes = _non_negative_int(raw.get("total_asset_bytes"), "total_asset_bytes")
        bundle_digest = _validate_digest(str(raw.get("bundle_digest")), "bundle_digest")
        expected_digest = _compute_bundle_digest(
            schema_version=schema_version,
            modality=modality,
            shards=shards,
            assets=assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
        )
        if bundle_digest != expected_digest:
            raise StudioError("DF618", "Bundle manifest digest verification failed")
        return cls(
            bundle_id=require_text(raw.get("bundle_id"), "bundle_id", max_chars=128),
            schema_version=schema_version,
            modality=modality,  # type: ignore[arg-type]
            bundle_digest=bundle_digest,
            manifest_artifact_id=require_text(raw.get("manifest_artifact_id"), "manifest_artifact_id", max_chars=256),
            shards=shards,
            assets=assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            created_at=require_text(raw.get("created_at"), "created_at", max_chars=64),
        )


def _restore_writable_tree(root: Path) -> None:
    if not root.exists():
        return
    for current, dirs, files in os.walk(root, topdown=False, followlinks=False):
        current_path = Path(current)
        for name in files:
            target = current_path / name
            if not is_link_metadata(target.lstat()):
                os.chmod(target, 0o600)
        for name in dirs:
            target = current_path / name
            if not is_link_metadata(target.lstat()):
                os.chmod(target, 0o700)
    if not is_link_metadata(root.lstat()):
        os.chmod(root, 0o700)


def cleanup_readonly_view(view_dir: Path | str) -> None:
    """Safely restore owner write bits and remove a materialized read-only bundle view."""
    target = Path(view_dir)
    try:
        meta = target.lstat()
    except FileNotFoundError:
        return
    if is_link_metadata(meta):
        raise StudioError("DF618", "Refusing to clean up symlinked view directory")
    if os.name != "nt":
        _restore_writable_tree(target)
    shutil.rmtree(target)


class MultimodalBundleStore:
    """Durable SQLite asset lineage + immutable ArtifactStore bundle manager."""

    def __init__(
        self,
        state_repo: SQLiteStateRepository,
        artifact_store: LocalArtifactStore,
        *,
        owns_repo: bool = False,
    ) -> None:
        self.state_repo = state_repo
        self.artifact_store = artifact_store
        self._owns_repo = owns_repo

    @classmethod
    def for_workspace(cls, workspace: str | Path) -> MultimodalBundleStore:
        ws = _workspace_dir(workspace)
        state_repo = SQLiteStateRepository(
            ws / "studio" / "multimodal.sqlite",
            migrations_dir=STUDIO_MIGRATIONS_DIR,
        )
        artifact_store = LocalArtifactStore(ws / "artifacts")
        return cls(state_repo, artifact_store, owns_repo=True)

    def close(self) -> None:
        if self._owns_repo:
            self.state_repo.close()

    def __enter__(self) -> MultimodalBundleStore:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def get_asset(self, asset_digest: str) -> MultimodalAssetRecord | None:
        clean_digest = _validate_digest(asset_digest)
        row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_assets WHERE asset_digest = ?",
            (clean_digest,),
        ).fetchone()
        if row is None:
            return None
        return MultimodalAssetRecord(
            asset_digest=row["asset_digest"],
            artifact_id=row["artifact_id"],
            media_type=row["media_type"],
            byte_size=int(row["byte_size"]),
            metadata=json.loads(row["metadata_json"]),
            rights=json.loads(row["rights_json"]),
            parent_digest=row["parent_digest"],
            transform_fingerprint=row["transform_fingerprint"],
            created_at=row["created_at"],
        )

    def resolve_root_lineage(self, asset_digest: str) -> str:
        current = _validate_digest(asset_digest)
        visited: set[str] = set()
        while True:
            if current in visited:
                raise StudioError("DF618", f"Cycle detected in parent_digest lineage at {current}")
            visited.add(current)
            rec = self.get_asset(current)
            if rec is None or rec.parent_digest is None:
                return current
            current = rec.parent_digest

    def register_asset(
        self,
        source_path: str | Path,
        *,
        media_type: str,
        metadata: Mapping[str, Any] | None = None,
        rights: Mapping[str, Any] | None = None,
        parent_digest: str | None = None,
        transform_fingerprint: str = "",
        budget: DecodeBudget | None = None,
    ) -> MultimodalAssetRecord:
        active_budget = budget or DecodeBudget()
        clean_media_type = require_text(media_type, "media_type", max_chars=128).lower()
        meta_dict = dict(metadata or {})
        rights_dict = dict(rights or {})
        norm_parent = _validate_digest(parent_digest, "parent_digest") if parent_digest is not None else None

        src = Path(source_path)
        try:
            source_handle = open_artifact_file(src)
        except FileNotFoundError:
            raise StudioError("DF618", f"Asset source file not found: {src}") from None
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe or unreadable asset path: {exc}") from exc

        temp = self.artifact_store.put_temp()
        try:
            with source_handle:
                sniffed_dims = _sniff_image_dimensions(source_handle) if clean_media_type.startswith("image/") else None
                sniffed_wav_ms = _sniff_wav_duration_ms(source_handle) if clean_media_type.startswith("audio/") else None
                hasher = hashlib.sha256()
                total_bytes = 0
                while chunk := source_handle.read(_STREAM_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > active_budget.max_asset_bytes:
                        raise StudioError(
                            "DF618",
                            f"Asset size exceeds decode budget max_asset_bytes={active_budget.max_asset_bytes}",
                        )
                    hasher.update(chunk)
                    temp.write(chunk)
            temp.close()
            active_budget.validate_asset_metadata(
                media_type=clean_media_type,
                byte_size=total_bytes,
                metadata=meta_dict,
                sniffed_image_dims=sniffed_dims,
                sniffed_audio_ms=sniffed_wav_ms,
            )
            digest_hex = hasher.hexdigest()
            asset_digest = f"sha256:{digest_hex}"
            if norm_parent == asset_digest:
                raise StudioError("DF618", "parent_digest cannot reference the asset itself")
            artifact_id = f"mm-asset:{digest_hex}"
            ref = self.artifact_store.publish_atomic(temp, artifact_id=artifact_id)
        finally:
            temp.discard()

        created_at = utc_now_iso()
        record = MultimodalAssetRecord(
            asset_digest=ref.content_hash,
            artifact_id=ref.artifact_id,
            media_type=clean_media_type,
            byte_size=total_bytes,
            metadata=meta_dict,
            rights=rights_dict,
            parent_digest=norm_parent,
            transform_fingerprint=transform_fingerprint,
            created_at=created_at,
        )
        with self.state_repo.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM multimodal_assets WHERE asset_digest = ?",
                (record.asset_digest,),
            ).fetchone()
            if existing is not None:
                if int(existing["byte_size"]) != record.byte_size or existing["artifact_id"] != record.artifact_id:
                    raise StudioError("DF618", f"Asset digest collision with mismatched metadata: {record.asset_digest}")
                return MultimodalAssetRecord(
                    asset_digest=existing["asset_digest"],
                    artifact_id=existing["artifact_id"],
                    media_type=existing["media_type"],
                    byte_size=int(existing["byte_size"]),
                    metadata=json.loads(existing["metadata_json"]),
                    rights=json.loads(existing["rights_json"]),
                    parent_digest=existing["parent_digest"],
                    transform_fingerprint=existing["transform_fingerprint"],
                    created_at=existing["created_at"],
                )
            conn.execute(
                """
                INSERT INTO multimodal_assets (
                    asset_digest, artifact_id, media_type, byte_size,
                    metadata_json, rights_json, parent_digest, transform_fingerprint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.asset_digest,
                    record.artifact_id,
                    record.media_type,
                    record.byte_size,
                    canonical_json(record.metadata),
                    canonical_json(record.rights),
                    record.parent_digest,
                    record.transform_fingerprint,
                    record.created_at,
                ),
            )
        return record

    def build_bundle(
        self,
        samples: Sequence[MultimodalSample],
        *,
        modality: BundleModality,
        budget: DecodeBudget | None = None,
        max_samples_per_shard: int = 10_000,
    ) -> MultimodalBundleManifest:
        if modality not in VALID_BUNDLE_MODALITIES:
            raise StudioError("DF618", f"Unsupported bundle modality: {modality!r}")
        if not samples:
            raise StudioError("DF618", "Cannot build multimodal bundle from empty samples")
        _positive_int(max_samples_per_shard, "max_samples_per_shard")
        active_budget = budget or DecodeBudget()

        seen_samples: set[str] = set()
        group_splits: dict[str, set[str]] = {}
        digest_splits: dict[str, set[str]] = {}
        root_splits: dict[str, set[str]] = {}
        split_counts: dict[str, int] = {split: 0 for split in VALID_BUNDLE_SPLITS}

        asset_cache: dict[str, MultimodalAssetRecord] = {}
        lineage_root_cache: dict[str, str] = {}
        bundle_assets_by_key: dict[str, BundleAssetEntry] = {}
        unique_asset_bytes: dict[str, int] = {}

        for sample in samples:
            if not isinstance(sample, MultimodalSample):
                raise StudioError("DF618", "All items in samples must be MultimodalSample instances")
            if sample.sample_id in seen_samples:
                raise StudioError("DF618", f"Duplicate sample_id in bundle: {sample.sample_id!r}")
            seen_samples.add(sample.sample_id)
            split_counts[sample.split] = split_counts.get(sample.split, 0) + 1

            groups = group_splits.setdefault(sample.split_group, set())
            groups.add(sample.split)
            if len(groups) > 1:
                raise StudioError(
                    "DF618",
                    f"Split leakage detected for split_group {sample.split_group!r}: {sorted(groups)}",
                )

            for asset_digest, rel_path in sample.asset_refs:
                asset_rec = asset_cache.get(asset_digest)
                if asset_rec is None:
                    asset_rec = self.get_asset(asset_digest)
                    if asset_rec is None:
                        raise StudioError("DF618", f"Unregistered asset_digest referenced in bundle: {asset_digest}")
                    if not self.artifact_store.exists(ArtifactRef(asset_rec.artifact_id, asset_rec.asset_digest)):
                        raise StudioError("DF618", f"Asset bytes missing from ArtifactStore: {asset_digest}")
                    active_budget.validate_asset_metadata(
                        media_type=asset_rec.media_type,
                        byte_size=asset_rec.byte_size,
                        metadata=asset_rec.metadata,
                    )
                    asset_cache[asset_digest] = asset_rec
                    lineage_root_cache[asset_digest] = self.resolve_root_lineage(asset_digest)
                    unique_asset_bytes[asset_digest] = asset_rec.byte_size

                d_splits = digest_splits.setdefault(asset_digest, set())
                d_splits.add(sample.split)
                if len(d_splits) > 1:
                    raise StudioError(
                        "DF618",
                        f"Split leakage detected for asset_digest {asset_digest}: {sorted(d_splits)}",
                    )

                root_digest = lineage_root_cache[asset_digest]
                r_splits = root_splits.setdefault(root_digest, set())
                r_splits.add(sample.split)
                if len(r_splits) > 1:
                    raise StudioError(
                        "DF618",
                        f"Split leakage detected across derivative lineage root {root_digest}: {sorted(r_splits)}",
                    )

                key = destination_key(rel_path)
                existing_entry = bundle_assets_by_key.get(key)
                if existing_entry is not None:
                    if existing_entry.asset_digest != asset_digest:
                        raise StudioError(
                            "DF618",
                            f"Path collision for {rel_path!r} between {existing_entry.asset_digest} and {asset_digest}",
                        )
                else:
                    bundle_assets_by_key[key] = BundleAssetEntry(
                        rel_path=rel_path,
                        asset_digest=asset_digest,
                        artifact_id=asset_rec.artifact_id,
                        media_type=asset_rec.media_type,
                        byte_size=asset_rec.byte_size,
                        split=sample.split,
                        split_group=sample.split_group,
                        parent_digest=asset_rec.parent_digest,
                    )

        total_asset_bytes = sum(unique_asset_bytes.values())
        if total_asset_bytes > active_budget.max_bundle_bytes:
            raise StudioError(
                "DF618",
                f"Total bundle asset bytes {total_asset_bytes} exceeds max_bundle_bytes={active_budget.max_bundle_bytes}",
            )

        shards: list[BundleShardRecord] = []
        current_rows: list[bytes] = []
        current_bytes = 0
        current_splits: dict[str, int] = {}

        def _flush_shard() -> None:
            nonlocal current_rows, current_bytes, current_splits
            if not current_rows:
                return
            shard_idx = len(shards)
            shard_rel = f"shards/shard-{shard_idx:05d}.jsonl"
            temp = self.artifact_store.put_temp()
            hasher = hashlib.sha256()
            byte_count = 0
            try:
                for line_bytes in current_rows:
                    hasher.update(line_bytes)
                    temp.write(line_bytes)
                    byte_count += len(line_bytes)
                temp.close()
                shard_hex = hasher.hexdigest()
                shard_ref = self.artifact_store.publish_atomic(temp, artifact_id=f"mm-shard:{shard_hex}")
            finally:
                temp.discard()
            shards.append(
                BundleShardRecord(
                    rel_path=shard_rel,
                    artifact_id=shard_ref.artifact_id,
                    sha256=shard_ref.content_hash,
                    byte_size=byte_count,
                    sample_count=len(current_rows),
                    split_counts=dict(current_splits),
                )
            )
            current_rows = []
            current_bytes = 0
            current_splits = {}

        for sample in samples:
            encoded_line = (json.dumps(sample.to_dict(), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            if len(encoded_line) > active_budget.max_shard_bytes:
                raise StudioError(
                    "DF618",
                    f"Single JSONL sample {sample.sample_id!r} exceeds max_shard_bytes={active_budget.max_shard_bytes}",
                )
            if current_rows and (
                len(current_rows) >= max_samples_per_shard
                or current_bytes + len(encoded_line) > active_budget.max_shard_bytes
            ):
                _flush_shard()
            current_rows.append(encoded_line)
            current_bytes += len(encoded_line)
            current_splits[sample.split] = current_splits.get(sample.split, 0) + 1
        _flush_shard()

        ordered_assets = tuple(sorted(bundle_assets_by_key.values(), key=lambda entry: entry.rel_path))
        ordered_shards = tuple(shards)
        bundle_digest = _compute_bundle_digest(
            schema_version=BUNDLE_SCHEMA_VERSION,
            modality=modality,
            shards=ordered_shards,
            assets=ordered_assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
        )
        digest_hex = bundle_digest.split(":", 1)[1]
        bundle_id = f"mmb-{digest_hex[:16]}"
        manifest_artifact_id = f"mm-manifest:{digest_hex}"
        created_at = utc_now_iso()

        manifest = MultimodalBundleManifest(
            bundle_id=bundle_id,
            schema_version=BUNDLE_SCHEMA_VERSION,
            modality=modality,
            bundle_digest=bundle_digest,
            manifest_artifact_id=manifest_artifact_id,
            shards=ordered_shards,
            assets=ordered_assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            created_at=created_at,
        )

        # Idempotent return when exact same bundle content was already published.
        existing_row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_bundles WHERE bundle_id = ?",
            (bundle_id,),
        ).fetchone()
        if existing_row is not None:
            if existing_row["bundle_digest"] != bundle_digest:
                raise StudioError("DF618", f"Bundle ID collision with different digest: {bundle_id}")
            return self.load_bundle(bundle_id)

        manifest_bytes = (json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        temp_manifest = self.artifact_store.put_temp()
        try:
            temp_manifest.write(manifest_bytes)
            temp_manifest.close()
            self.artifact_store.publish_atomic(temp_manifest, artifact_id=manifest_artifact_id)
        finally:
            temp_manifest.discard()

        with self.state_repo.transaction() as conn:
            conn.execute(
                """
                INSERT INTO multimodal_bundles (
                    bundle_id, schema_version, modality, bundle_digest,
                    manifest_artifact_id, shard_count, sample_count, total_asset_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.bundle_id,
                    manifest.schema_version,
                    manifest.modality,
                    manifest.bundle_digest,
                    manifest.manifest_artifact_id,
                    len(manifest.shards),
                    len(samples),
                    manifest.total_asset_bytes,
                    manifest.created_at,
                ),
            )
            for asset_entry in manifest.assets:
                conn.execute(
                    """
                    INSERT INTO multimodal_bundle_assets (
                        bundle_id, asset_digest, rel_path, split, split_group
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        manifest.bundle_id,
                        asset_entry.asset_digest,
                        asset_entry.rel_path,
                        asset_entry.split,
                        asset_entry.split_group,
                    ),
                )
        return manifest

    def load_bundle(self, bundle_id: str) -> MultimodalBundleManifest:
        clean_id = require_text(bundle_id, "bundle_id", max_chars=128)
        row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_bundles WHERE bundle_id = ?",
            (clean_id,),
        ).fetchone()
        if row is None:
            raise StudioError("DF102", f"Unknown multimodal bundle: {clean_id}")
        ref = ArtifactRef(row["manifest_artifact_id"], "")
        try:
            with self.artifact_store.open(ref) as stream:
                raw = json.load(stream)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Corrupt or missing bundle manifest for {clean_id}: {exc}") from exc
        manifest = MultimodalBundleManifest.from_dict(raw)
        if manifest.bundle_id != clean_id or manifest.bundle_digest != row["bundle_digest"]:
            raise StudioError("DF618", f"Bundle manifest mismatch against SQLite index for {clean_id}")
        return manifest

    def verify_bundle(self, bundle_id: str) -> dict[str, Any]:
        manifest = self.load_bundle(bundle_id)
        for shard in manifest.shards:
            ref = ArtifactRef(shard.artifact_id, shard.sha256)
            try:
                with self.artifact_store.open(ref) as stream:
                    digest, size = _stream_hash_and_size(stream)
            except (OSError, ValueError) as exc:
                raise StudioError("DF618", f"Missing or unreadable bundle shard {shard.rel_path}: {exc}") from exc
            if digest != shard.sha256 or size != shard.byte_size:
                raise StudioError("DF618", f"Bundle shard integrity mismatch for {shard.rel_path}")

        db_assets = {
            row["rel_path"]: (row["asset_digest"], row["split"], row["split_group"])
            for row in self.state_repo._connection.execute(
                "SELECT rel_path, asset_digest, split, split_group FROM multimodal_bundle_assets WHERE bundle_id = ?",
                (manifest.bundle_id,),
            ).fetchall()
        }
        manifest_assets = {
            a.rel_path: (a.asset_digest, a.split, a.split_group)
            for a in manifest.assets
        }
        if db_assets != manifest_assets:
            raise StudioError("DF618", f"Bundle SQLite asset table disagrees with manifest for {manifest.bundle_id}")

        for asset in manifest.assets:
            ref = ArtifactRef(asset.artifact_id, asset.asset_digest)
            try:
                with self.artifact_store.open(ref) as stream:
                    digest, size = _stream_hash_and_size(stream)
            except (OSError, ValueError) as exc:
                raise StudioError("DF618", f"Missing or unreadable bundle asset {asset.rel_path}: {exc}") from exc
            if digest != asset.asset_digest or size != asset.byte_size:
                raise StudioError("DF618", f"Bundle asset integrity mismatch for {asset.rel_path}")

        return {
            "ok": True,
            "bundle_id": manifest.bundle_id,
            "bundle_digest": manifest.bundle_digest,
            "modality": manifest.modality,
            "shard_count": len(manifest.shards),
            "asset_count": len(manifest.assets),
            "total_asset_bytes": manifest.total_asset_bytes,
            "split_counts": dict(manifest.split_counts),
        }

    def iter_bundle_samples(self, bundle_id: str) -> Iterator[dict[str, Any]]:
        manifest = self.load_bundle(bundle_id)
        for shard in manifest.shards:
            with self.artifact_store.open(ArtifactRef(shard.artifact_id, shard.sha256)) as stream:
                for raw_line in stream:
                    line = raw_line.strip()
                    if line:
                        yield json.loads(line.decode("utf-8"))

    def list_bundles(
        self,
        *,
        modality: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List multimodal bundles stored in this workspace without loading media bytes."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 200):
            raise StudioError("DF618", "limit must be an integer between 1 and 200")
        clean_modality: str | None = None
        if modality is not None:
            if not isinstance(modality, str):
                raise StudioError("DF618", f"modality must be one of {VALID_BUNDLE_MODALITIES}")
            stripped = modality.strip()
            if stripped:
                if stripped not in VALID_BUNDLE_MODALITIES:
                    raise StudioError("DF618", f"modality must be one of {VALID_BUNDLE_MODALITIES}")
                clean_modality = stripped

        query = (
            "SELECT bundle_id, schema_version, modality, bundle_digest, "
            "manifest_artifact_id, shard_count, sample_count, total_asset_bytes, created_at "
            "FROM multimodal_bundles"
        )
        params: list[Any] = []
        if clean_modality is not None:
            query += " WHERE modality = ?"
            params.append(clean_modality)
        query += " ORDER BY created_at DESC, bundle_id DESC LIMIT ?"
        params.append(limit)
        rows = self.state_repo._connection.execute(query, params).fetchall()
        return [
            {
                "bundle_id": row["bundle_id"],
                "schema_version": row["schema_version"],
                "modality": row["modality"],
                "bundle_digest": row["bundle_digest"],
                "manifest_artifact_id": row["manifest_artifact_id"],
                "shard_count": int(row["shard_count"]),
                "sample_count": int(row["sample_count"]),
                "total_asset_bytes": int(row["total_asset_bytes"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_assets(
        self,
        *,
        media_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List registered multimodal asset metadata rows without reading asset payloads."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 500):
            raise StudioError("DF618", "limit must be an integer between 1 and 500")
        clean_media_type: str | None = None
        if media_type is not None:
            if not isinstance(media_type, str):
                raise StudioError("DF618", "media_type must be a string")
            stripped = media_type.strip()
            if stripped:
                clean_media_type = require_text(stripped, "media_type", max_chars=128)

        query = (
            "SELECT asset_digest, artifact_id, media_type, byte_size, metadata_json, "
            "rights_json, parent_digest, transform_fingerprint, created_at "
            "FROM multimodal_assets"
        )
        params: list[Any] = []
        if clean_media_type is not None:
            query += " WHERE media_type = ?"
            params.append(clean_media_type)
        query += " ORDER BY created_at DESC, asset_digest DESC LIMIT ?"
        params.append(limit)
        rows = self.state_repo._connection.execute(query, params).fetchall()
        return [
            MultimodalAssetRecord(
                asset_digest=row["asset_digest"],
                artifact_id=row["artifact_id"],
                media_type=row["media_type"],
                byte_size=int(row["byte_size"]),
                metadata=json.loads(row["metadata_json"]),
                rights=json.loads(row["rights_json"]),
                parent_digest=row["parent_digest"],
                transform_fingerprint=row["transform_fingerprint"],
                created_at=row["created_at"],
            ).to_dict()
            for row in rows
        ]

    def materialize_readonly_view(self, bundle_id: str, destination_dir: str | Path) -> Path:
        """Expose a verified zero-copy (hardlinked) read-only directory view of a bundle."""
        self.verify_bundle(bundle_id)
        manifest = self.load_bundle(bundle_id)
        dest = _workspace_dir(destination_dir)
        for existing_ancestor in (dest, *dest.parents):
            try:
                existing_ancestor.lstat()
            except FileNotFoundError:
                continue
            try:
                reject_link_ancestors(existing_ancestor)
            except ValueError as exc:
                raise StudioError("DF618", str(exc)) from exc
            break
        if dest.exists():
            if any(dest.iterdir()):
                raise StudioError("DF618", f"Read-only bundle destination already exists and is not empty: {dest}")
        else:
            dest.mkdir(parents=True, exist_ok=True)

        created_dirs: set[Path] = {dest}

        def _ensure_parent_dir(target_file: Path) -> None:
            rel_parts = target_file.parent.relative_to(dest).parts
            cur = dest
            for part in rel_parts:
                cur = cur / part
                cur.mkdir(exist_ok=True)
                created_dirs.add(cur)

        manifest_dst = contained_destination(dest, "manifest.json")
        with self.artifact_store.open(ArtifactRef(manifest.manifest_artifact_id, "")) as src, manifest_dst.open("wb") as out:
            shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)

        for shard in manifest.shards:
            shard_dst = contained_destination(dest, shard.rel_path)
            _ensure_parent_dir(shard_dst)
            with self.artifact_store.open(ArtifactRef(shard.artifact_id, shard.sha256)) as src, shard_dst.open("wb") as out:
                shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)
            if os.name != "nt":
                os.chmod(shard_dst, 0o444)

        for asset in manifest.assets:
            asset_dst = contained_destination(dest, asset.rel_path)
            _ensure_parent_dir(asset_dst)
            source_obj = self.artifact_store._path_for_id(asset.artifact_id)
            try:
                os.link(source_obj, asset_dst)
            except OSError as exc:
                if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EACCES}:
                    raise StudioError("DF099", f"Failed to link asset {asset.rel_path}: {exc}") from exc
                with self.artifact_store.open(ArtifactRef(asset.artifact_id, asset.asset_digest)) as src, asset_dst.open("wb") as out:
                    shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)
            if os.name != "nt":
                os.chmod(asset_dst, 0o444)

        if os.name != "nt":
            os.chmod(manifest_dst, 0o444)
            # Lock subdirectories bottom-up so no writes or deletes can happen inside the view.
            for directory in sorted(created_dirs, key=lambda d: len(d.parts), reverse=True):
                os.chmod(directory, 0o555)
        return dest


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "STUDIO_MIGRATIONS_DIR",
    "BundleAssetEntry",
    "BundleModality",
    "BundleShardRecord",
    "BundleSplit",
    "ContentPartType",
    "DecodeBudget",
    "MultimodalAssetRecord",
    "MultimodalBundleManifest",
    "MultimodalBundleStore",
    "MultimodalContentPart",
    "MultimodalSample",
    "cleanup_readonly_view",
]
