"""Pure-stdlib `.safetensors`, LoRA adapter, and steering vector inspector & editor.

Per-layer norm aggregation and tensor distribution statistics are adapted from
`rockerBOO/lora-inspector-rs` (MIT), paired with interactive layer-band editing
aligned with `Extraltodeus/J-Wash` (Apache-2.0). Uses Python stdlib only so the
packaged desktop sidecar stays free of torch/numpy/safetensors runtime bloat.
"""

from __future__ import annotations

import array
import base64
import contextlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .models import StudioError, atomic_write_text

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_FULL_DECODE_NUMEL = 4096
_MAX_SAMPLE_COUNT = 2048
_TILE_DIM = 6
_WEIGHT_HIST_BINS = 12
_VECTOR_HIST_BINS = 24
_VECTOR_PROFILE_BUCKETS = 64
_MAX_INSPECT_JSON_BYTES = 750_000
_MAX_EDIT_SCALE = 3.0
_MIN_EDIT_SCALE = -3.0

_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_EDITABLE_FLOAT_DTYPES = frozenset({"F32", "F16", "BF16", "F64"})

_ENCODER_DECODER_RE = re.compile(r"(?:^|\.)(encoder|decoder)\.layers\.(\d+)\.(.+)$")
_MODEL_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")
_BLOCK_ORDER = {"encoder": 0, "decoder": 1, "model": 2, "other": 3}


def _bf16_u16_to_float(raw_u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", raw_u16 << 16))[0]


def _float_to_bf16_u16(value: float) -> int:
    raw_u32 = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (raw_u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((raw_u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((raw_u32 >> 16) & 1)
    return ((raw_u32 + rounding_bias) >> 16) & 0xFFFF


def parse_tensor_location(name: str) -> tuple[str, int | None, str, str, str]:
    """Return `(block_group, layer_index, layer_key, submodule, lora_side)`."""
    clean = name.strip()
    lora_side = "weight"
    stem = clean
    if stem.endswith(".weight"):
        stem = stem[: -len(".weight")]
    elif stem.endswith(".bias"):
        stem = stem[: -len(".bias")]
        lora_side = "bias"

    for suffix, side_label in (
        (".lora_A", "lora_A"),
        (".lora_B", "lora_B"),
        (".lora_embedding_A", "lora_A"),
        (".lora_embedding_B", "lora_B"),
        (".lora_magnitude_vector", "magnitude"),
    ):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            lora_side = side_label
            break

    # Normalize standard PEFT wrapper prefixes (`base_model.model.model.` etc.).
    stem = re.sub(r"^(?:base_model\.)+(?:model\.)*", "", stem)

    enc_dec = _ENCODER_DECODER_RE.search(stem)
    if enc_dec is not None:
        group = enc_dec.group(1)
        idx = int(enc_dec.group(2))
        submodule = enc_dec.group(3)
        prefix = "E" if group == "encoder" else "D"
        return group, idx, f"{prefix}{idx}", submodule, lora_side

    layer_match = _MODEL_LAYER_RE.search(stem)
    if layer_match is not None:
        idx = int(layer_match.group(1))
        submodule = layer_match.group(2)
        return "model", idx, f"L{idx}", submodule, lora_side

    return "other", None, "Other", stem or clean, lora_side


def _validate_zip_member(member: zipfile.ZipInfo) -> str:
    raw = member.filename.replace("\\", "/")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        raise StudioError("DF618", f"Unsafe zip member path in adapter archive: {member.filename}")
    return raw


def _find_safetensors_in_zip(zf: zipfile.ZipFile) -> str:
    candidates: list[tuple[int, str]] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = _validate_zip_member(info)
        if name.endswith(".safetensors"):
            priority = 0 if PurePosixPath(name).name == "adapter_model.safetensors" else 1
            candidates.append((priority, name))
    if not candidates:
        raise StudioError("DF618", "No .safetensors tensor file found inside archive")
    candidates.sort(key=lambda item: (item[0], len(item[1])))
    return candidates[0][1]


def _read_adapter_config_from_zip(zf: zipfile.ZipFile) -> dict[str, Any] | None:
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = _validate_zip_member(info)
        if PurePosixPath(name).name == "adapter_config.json":
            try:
                parsed = json.loads(zf.read(info).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _parse_safetensors_header(stream: BinaryIO, total_bytes: int | None = None) -> tuple[dict[str, Any], int]:
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise StudioError("DF618", "Corrupt safetensors file: truncated header length")
    header_len = struct.unpack("<Q", prefix)[0]
    if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
        raise StudioError("DF618", f"Invalid safetensors header length: {header_len}")
    if total_bytes is not None and 8 + header_len > total_bytes:
        raise StudioError("DF618", "Corrupt safetensors file: header exceeds file size")
    header_bytes = stream.read(header_len)
    if len(header_bytes) != header_len:
        raise StudioError("DF618", "Corrupt safetensors file: truncated JSON header")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise StudioError("DF618", "Safetensors header must be a JSON object")
    return header, 8 + header_len


def _decode_float_slice(raw: bytes | bytearray | memoryview, dtype: str) -> list[float]:
    if not raw:
        return []
    if dtype == "F32":
        arr = array.array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return list(arr)
    if dtype == "F16":
        count = len(raw) // 2
        return list(struct.unpack(f"<{count}e", raw[: count * 2]))
    if dtype == "BF16":
        count = len(raw) // 2
        arr_u16 = array.array("H")
        arr_u16.frombytes(raw[: count * 2])
        if sys.byteorder != "little":
            arr_u16.byteswap()
        return [_bf16_u16_to_float(u) for u in arr_u16]
    if dtype == "F64":
        arr_d = array.array("d")
        arr_d.frombytes(raw)
        if sys.byteorder != "little":
            arr_d.byteswap()
        return list(arr_d)
    raise StudioError("DF618", f"Unsupported tensor dtype for float decoding: {dtype}")


def _encode_float_slice(values: Sequence[float], dtype: str) -> bytes:
    if not values:
        return b""
    if dtype == "F32":
        arr = array.array("f", values)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()
    if dtype == "F16":
        clamped = [min(max(float(v), -65504.0), 65504.0) for v in values]
        return struct.pack(f"<{len(clamped)}e", *clamped)
    if dtype == "BF16":
        arr_u16 = array.array("H", (_float_to_bf16_u16(float(v)) for v in values))
        if sys.byteorder != "little":
            arr_u16.byteswap()
        return arr_u16.tobytes()
    if dtype == "F64":
        arr_d = array.array("d", values)
        if sys.byteorder != "little":
            arr_d.byteswap()
        return arr_d.tobytes()
    raise StudioError("DF618", f"Unsupported tensor dtype for float encoding: {dtype}")


def _sample_floats_from_bytes(raw: bytes, dtype: str, numel: int) -> tuple[list[float], bool]:
    """Decode all floats when small, or deterministic uniform stride samples when large."""
    elem_size = _DTYPE_SIZES.get(dtype, 0)
    if numel == 0 or elem_size <= 0:
        return [], False
    if numel <= _FULL_DECODE_NUMEL:
        return _decode_float_slice(raw, dtype), False
    step = max(1, numel // _MAX_SAMPLE_COUNT)
    sampled_bytes = bytearray()
    for idx in range(0, numel, step):
        start = idx * elem_size
        end = start + elem_size
        if end > len(raw):
            break
        sampled_bytes.extend(raw[start:end])
        if len(sampled_bytes) // elem_size >= _MAX_SAMPLE_COUNT:
            break
    return _decode_float_slice(bytes(sampled_bytes), dtype), True


def _compute_histogram(values: Sequence[float], bins: int) -> list[dict[str, float | int]]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-12):
        return [{"start": round(lo, 6), "end": round(hi, 6), "count": len(values), "norm": 1.0}]
    span = hi - lo
    counts = [0] * bins
    for v in values:
        pos = int(((v - lo) / span) * bins)
        pos = max(0, min(bins - 1, pos))
        counts[pos] += 1
    peak = max(counts) or 1
    out: list[dict[str, float | int]] = []
    for i, c in enumerate(counts):
        b_start = lo + (span * i) / bins
        b_end = lo + (span * (i + 1)) / bins
        out.append(
            {
                "start": round(b_start, 6),
                "end": round(b_end, 6),
                "count": c,
                "norm": round(c / peak, 4),
            }
        )
    return out


def _compute_2d_tile(
    raw: bytes,
    dtype: str,
    shape: Sequence[int],
    sampled_values: Sequence[float],
) -> list[list[float]]:
    if not sampled_values or not shape:
        return []
    if len(shape) == 1:
        cols = min(_TILE_DIM, len(sampled_values))
        step = max(1, len(sampled_values) // cols)
        row = []
        for c in range(cols):
            chunk = sampled_values[c * step : (c + 1) * step] or [sampled_values[-1]]
            row.append(round(sum(chunk) / len(chunk), 6))
        return [row]

    rows = int(shape[0])
    cols = 1
    for dim in shape[1:]:
        cols *= int(dim)
    if rows <= 0 or cols <= 0:
        return []
    out_r = min(_TILE_DIM, rows)
    out_c = min(_TILE_DIM, cols)
    elem_size = _DTYPE_SIZES[dtype]
    tile: list[list[float]] = []
    # Sample representative coordinates across full 2D matrix so large weights never stall.
    sub_r = max(1, min(2, rows // out_r))
    sub_c = max(1, min(2, cols // out_c))
    tile_chunk = bytearray()
    counts_per_cell: list[int] = []
    for r_bin in range(out_r):
        r_start = (r_bin * rows) // out_r
        r_end = max(r_start + 1, ((r_bin + 1) * rows) // out_r)
        r_indices = [r_start + ((k * (r_end - r_start)) // sub_r) for k in range(sub_r)]
        for c_bin in range(out_c):
            c_start = (c_bin * cols) // out_c
            c_end = max(c_start + 1, ((c_bin + 1) * cols) // out_c)
            c_indices = [c_start + ((k * (c_end - c_start)) // sub_c) for k in range(sub_c)]
            cell_count = 0
            for ri in r_indices:
                row_base = ri * cols
                for ci in c_indices:
                    pos = (row_base + ci) * elem_size
                    if pos + elem_size <= len(raw):
                        tile_chunk.extend(raw[pos : pos + elem_size])
                        cell_count += 1
            counts_per_cell.append(cell_count)

    decoded = _decode_float_slice(bytes(tile_chunk), dtype)
    cursor = 0
    cell_idx = 0
    for _r_bin in range(out_r):
        tile_row: list[float] = []
        for _c_bin in range(out_c):
            n_cell = counts_per_cell[cell_idx]
            cell_idx += 1
            if n_cell > 0:
                vals = decoded[cursor : cursor + n_cell]
                cursor += n_cell
                tile_row.append(round(sum(vals) / n_cell, 6))
            else:
                tile_row.append(0.0)
        tile.append(tile_row)
    return tile


def _summarize_tensor(name: str, entry: Mapping[str, Any], raw: bytes) -> dict[str, Any]:
    dtype = str(entry.get("dtype") or "UNKNOWN")
    raw_shape = entry.get("shape")
    if not isinstance(raw_shape, list):
        raise StudioError("DF618", f"Invalid tensor shape metadata for {name}")
    shape = [int(d) for d in raw_shape]
    numel = 1
    for dim in shape:
        numel *= dim
    block_group, layer_index, layer_key, submodule, lora_side = parse_tensor_location(name)
    base: dict[str, Any] = {
        "name": name,
        "dtype": dtype,
        "shape": shape,
        "numel": numel,
        "bytes": len(raw),
        "block_group": block_group,
        "layer_index": layer_index,
        "layer_key": layer_key,
        "submodule": submodule,
        "lora_side": lora_side,
    }
    if dtype not in _EDITABLE_FLOAT_DTYPES or numel == 0:
        return {
            **base,
            "sampled": False,
            "l2_norm": 0.0,
            "rms": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min_val": 0.0,
            "max_val": 0.0,
            "abs_max": 0.0,
            "zero_fraction": 1.0 if numel > 0 else 0.0,
            "histogram": [],
            "tile": [],
        }

    values, sampled = _sample_floats_from_bytes(raw, dtype, numel)
    finite_vals = [v for v in values if math.isfinite(v)] or [0.0]
    n = len(finite_vals)
    mean_v = sum(finite_vals) / n
    sq_sum = sum(v * v for v in finite_vals)
    rms = math.sqrt(sq_sum / n)
    var = max(0.0, (sq_sum / n) - (mean_v * mean_v))
    std_v = math.sqrt(var)
    min_v = min(finite_vals)
    max_v = max(finite_vals)
    abs_max_v = max(abs(min_v), abs(max_v))
    zeros = sum(1 for v in finite_vals if abs(v) <= 1e-12)
    l2_norm = rms * math.sqrt(numel)
    return {
        **base,
        "sampled": sampled,
        "l2_norm": round(l2_norm, 6),
        "rms": round(rms, 6),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min_val": round(min_v, 6),
        "max_val": round(max_v, 6),
        "abs_max": round(abs_max_v, 6),
        "zero_fraction": round(zeros / n, 4),
        "histogram": _compute_histogram(finite_vals, _WEIGHT_HIST_BINS),
        "tile": _compute_2d_tile(raw, dtype, shape, finite_vals),
    }


def _aggregate_layers(tensors: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], str]:
    by_layer: dict[tuple[str, int | None, str], list[dict[str, Any]]] = defaultdict(list)
    submodules_seen: set[str] = set()
    groups_seen: set[str] = set()

    for t in tensors:
        by_layer[(t["block_group"], t["layer_index"], t["layer_key"])].append(t)
        submodules_seen.add(str(t["submodule"]))
        groups_seen.add(str(t["block_group"]))

    ordered_keys = sorted(
        by_layer.keys(),
        key=lambda k: (_BLOCK_ORDER.get(k[0], 99), k[1] if k[1] is not None else 10**9, k[2]),
    )
    submodules = sorted(submodules_seen)

    layers_out: list[dict[str, Any]] = []
    for block_group, layer_index, layer_key in ordered_keys:
        items = by_layer[(block_group, layer_index, layer_key)]
        sub_map: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "l2_norm": 0.0,
                "rms_sum": 0.0,
                "count": 0,
                "params": 0,
                "lora_a_norm": None,
                "lora_b_norm": None,
                "rank": None,
            }
        )
        total_sq = 0.0
        total_params = 0
        for item in items:
            sub = str(item["submodule"])
            bucket = sub_map[sub]
            norm_v = float(item["l2_norm"])
            total_sq += norm_v * norm_v
            total_params += int(item["numel"])
            bucket["l2_norm"] += norm_v * norm_v
            bucket["rms_sum"] += float(item["rms"])
            bucket["count"] += 1
            bucket["params"] += int(item["numel"])
            if item["lora_side"] == "lora_A":
                bucket["lora_a_norm"] = norm_v
                if len(item["shape"]) == 2:
                    bucket["rank"] = min(int(item["shape"][0]), int(item["shape"][1]))
            elif item["lora_side"] == "lora_B":
                bucket["lora_b_norm"] = norm_v
                if len(item["shape"]) == 2:
                    bucket["rank"] = min(int(item["shape"][0]), int(item["shape"][1]))

        sub_out: dict[str, dict[str, Any]] = {}
        eff_sq = 0.0
        for sub_name, bucket in sub_map.items():
            a_norm = bucket["lora_a_norm"]
            b_norm = bucket["lora_b_norm"]
            if a_norm is not None and b_norm is not None:
                eff_norm = a_norm * b_norm
            else:
                eff_norm = math.sqrt(bucket["l2_norm"])
            eff_sq += eff_norm * eff_norm
            sub_out[sub_name] = {
                "l2_norm": round(math.sqrt(bucket["l2_norm"]), 6),
                "effective_norm": round(eff_norm, 6),
                "rms": round(bucket["rms_sum"] / max(1, bucket["count"]), 6),
                "params": bucket["params"],
                "rank": bucket["rank"],
            }
        layers_out.append(
            {
                "layer_key": layer_key,
                "block_group": block_group,
                "layer_index": layer_index,
                "total_params": total_params,
                "l2_norm": round(math.sqrt(total_sq), 6),
                "effective_norm": round(math.sqrt(eff_sq), 6),
                "submodules": sub_out,
            }
        )

    if "encoder" in groups_seen and "decoder" in groups_seen:
        arch = "Seq2Seq Encoder-Decoder"
    elif "model" in groups_seen:
        arch = "CausalLM Decoder"
    else:
        arch = "Custom Tensor Module"
    return layers_out, submodules, arch


def _parse_tensor_entries(header: Mapping[str, Any]) -> list[tuple[int, str, dict[str, Any], int, int]]:
    parsed: list[tuple[int, str, dict[str, Any], int, int]] = []
    for orig_idx, (name, entry) in enumerate(header.items()):
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise StudioError("DF618", f"Missing data_offsets for tensor {name}")
        off0, off1 = int(offsets[0]), int(offsets[1])
        if off0 < 0 or off1 < off0:
            raise StudioError("DF618", f"Invalid data_offsets for tensor {name}")
        parsed.append((orig_idx, name, entry, off0, off1))
    return parsed


def _inspect_safetensors_stream(
    stream: BinaryIO,
    *,
    total_bytes: int | None,
    source_path: str,
    inner_name: str,
    adapter_config: dict[str, Any] | None,
) -> dict[str, Any]:
    header, data_start = _parse_safetensors_header(stream, total_bytes=total_bytes)
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    parsed_entries = _parse_tensor_entries(header)

    # Read tensors in ascending byte-offset order so deflated ZipExtFile never seeks backwards.
    summaries_by_idx: dict[int, dict[str, Any]] = {}
    cur_pos = data_start
    for orig_idx, name, entry, off0, off1 in sorted(parsed_entries, key=lambda item: (item[3], item[0])):
        target_pos = data_start + off0
        if target_pos != cur_pos:
            stream.seek(target_pos)
            cur_pos = target_pos
        raw = stream.read(off1 - off0)
        cur_pos += len(raw)
        if len(raw) != off1 - off0:
            raise StudioError("DF618", f"Truncated tensor payload for {name}")
        summaries_by_idx[orig_idx] = _summarize_tensor(name, entry, raw)

    tensors: list[dict[str, Any]] = [summaries_by_idx[orig_idx] for orig_idx, *_rest in parsed_entries]
    dtype_counts: dict[str, int] = defaultdict(int)
    total_params = 0
    for summary in tensors:
        dtype_counts[summary["dtype"]] += 1
        total_params += int(summary["numel"])

    layers, submodules, architecture = _aggregate_layers(tensors)
    file_size = Path(source_path).stat().st_size
    report = {
        "source_path": source_path,
        "tensor_file": inner_name,
        "file_bytes": int(file_size),
        "architecture_summary": architecture,
        "total_tensors": len(tensors),
        "total_params": total_params,
        "dtype_counts": dict(dtype_counts),
        "metadata": dict(metadata),
        "adapter_config": adapter_config,
        "submodules": submodules,
        "layers": layers,
        "tensors": tensors,
    }
    # Keep IPC response comfortably under Desktop protocol's 1 MiB frame cap.
    if len(json.dumps(report, separators=(",", ":"))) > _MAX_INSPECT_JSON_BYTES:
        for t in tensors:
            if t["lora_side"] == "lora_A":
                t["tile"] = []
                t["histogram"] = []
    if len(json.dumps(report, separators=(",", ":"))) > _MAX_INSPECT_JSON_BYTES:
        by_norm = sorted(range(len(tensors)), key=lambda i: float(tensors[i]["l2_norm"]), reverse=True)
        keep_detail = set(by_norm[:120])
        for idx, t in enumerate(tensors):
            if idx not in keep_detail:
                t["tile"] = []
                t["histogram"] = []
    return report


def inspect_weights_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a local `.safetensors` file or LoRA adapter `.zip` using stdlib only."""
    target = Path(path)
    if not target.is_file():
        raise StudioError("DF102", f"Weight file not found: {target}")
    suffix = target.suffix.lower()
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(target, "r") as zf:
                member_name = _find_safetensors_in_zip(zf)
                info = zf.getinfo(member_name)
                cfg = _read_adapter_config_from_zip(zf)
                with zf.open(info, "r") as handle:
                    return _inspect_safetensors_stream(
                        handle,
                        total_bytes=info.file_size,
                        source_path=str(target),
                        inner_name=member_name,
                        adapter_config=cfg,
                    )
        except zipfile.BadZipFile as exc:
            raise StudioError("DF618", f"Corrupt adapter zip archive: {exc}") from exc
    if suffix == ".safetensors":
        with target.open("rb") as handle:
            return _inspect_safetensors_stream(
                handle,
                total_bytes=target.stat().st_size,
                source_path=str(target),
                inner_name=target.name,
                adapter_config=None,
            )
    raise StudioError("DF618", f"Unsupported weights file format: {target.suffix or target.name}")


def _validate_scale(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise StudioError("DF618", f"Invalid {label}: {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise StudioError("DF618", f"Invalid {label}: {value!r}") from exc
    if not math.isfinite(parsed) or not (_MIN_EDIT_SCALE <= parsed <= _MAX_EDIT_SCALE):
        raise StudioError("DF618", f"{label} must be finite and within [{_MIN_EDIT_SCALE}, {_MAX_EDIT_SCALE}]")
    return parsed


def _resolve_layer_scale(
    layer_scales: Mapping[str, float],
    *,
    layer_key: str,
    layer_idx: int | None,
    block_group: str,
) -> float:
    if layer_key in layer_scales:
        return float(layer_scales[layer_key])
    if layer_idx is not None:
        idx_str = str(layer_idx)
        if idx_str in layer_scales:
            return float(layer_scales[idx_str])
        if block_group == "model":
            for cand in (f"l{idx_str}", f"L{idx_str}"):
                if cand in layer_scales:
                    return float(layer_scales[cand])
        elif block_group in {"encoder", "decoder"}:
            prefix = "E" if block_group == "encoder" else "D"
            for cand in (f"{prefix.lower()}{idx_str}", f"{prefix}{idx_str}"):
                if cand in layer_scales:
                    return float(layer_scales[cand])
    return 1.0


def _rewrite_safetensors_bytes(
    stream: BinaryIO,
    *,
    total_bytes: int | None,
    global_scale: float,
    layer_scales: Mapping[str, float],
    zero_modules: frozenset[str],
    edit_record: Mapping[str, Any],
) -> tuple[bytes, int, int]:
    header, data_start = _parse_safetensors_header(stream, total_bytes=total_bytes)
    parsed_items = _parse_tensor_entries(header)

    # Scale `lora_B` only when LoRA pairs exist so effective ΔW = B @ A scales linearly.
    has_lora_b = any(parse_tensor_location(name)[4] == "lora_B" for _idx, name, *_rest in parsed_items)

    new_header: dict[str, Any] = {}
    old_meta = header.get("__metadata__")
    meta_copy: dict[str, str] = (
        {str(k): str(v) for k, v in old_meta.items()} if isinstance(old_meta, dict) else {}
    )
    meta_copy["dataforge_weight_edits"] = json.dumps(edit_record, ensure_ascii=False)
    new_header["__metadata__"] = meta_copy

    blobs_by_idx: dict[int, bytes] = {}
    modified_tensors = 0
    zeroed_tensors = 0
    cur_pos = data_start

    for orig_idx, name, entry, off0, off1 in sorted(parsed_items, key=lambda item: (item[3], item[0])):
        dtype = str(entry.get("dtype") or "")
        target_pos = data_start + off0
        if target_pos != cur_pos:
            stream.seek(target_pos)
            cur_pos = target_pos
        raw = stream.read(off1 - off0)
        cur_pos += len(raw)
        if len(raw) != off1 - off0:
            raise StudioError("DF618", f"Truncated tensor payload for {name}")

        block_group, layer_idx, layer_key, submodule, lora_side = parse_tensor_location(name)
        is_zeroed = bool(zero_modules) and _submodule_matches(submodule, zero_modules)
        target_for_scale = (lora_side == "lora_B") if has_lora_b else (lora_side == "weight")
        layer_factor = _resolve_layer_scale(
            layer_scales,
            layer_key=layer_key,
            layer_idx=layer_idx,
            block_group=block_group,
        )
        effective_scale = 0.0 if is_zeroed else (global_scale * layer_factor if target_for_scale else 1.0)

        out_bytes = raw
        if dtype in _EDITABLE_FLOAT_DTYPES and len(raw) > 0 and not math.isclose(effective_scale, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            if math.isclose(effective_scale, 0.0, abs_tol=1e-12):
                out_bytes = bytes(len(raw))
                zeroed_tensors += 1
            else:
                vals = _decode_float_slice(raw, dtype)
                out_bytes = _encode_float_slice([v * effective_scale for v in vals], dtype)
            modified_tensors += 1
        blobs_by_idx[orig_idx] = out_bytes

    payload_chunks: list[bytes] = []
    cursor = 0
    for orig_idx, name, entry, _off0, _off1 in parsed_items:
        out_bytes = blobs_by_idx[orig_idx]
        next_cursor = cursor + len(out_bytes)
        new_header[name] = {
            "dtype": str(entry.get("dtype") or ""),
            "shape": list(entry.get("shape") or []),
            "data_offsets": [cursor, next_cursor],
        }
        payload_chunks.append(out_bytes)
        cursor = next_cursor

    header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    full_blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)
    return full_blob, modified_tensors, zeroed_tensors


def edit_adapter_weights(
    source_path: str | Path,
    output_path: str | Path,
    *,
    global_scale: float = 1.0,
    layer_scales: Mapping[str, float] | None = None,
    zero_modules: Sequence[str] = (),
) -> dict[str, Any]:
    """Scale layers or zero submodules of a `.safetensors` / LoRA `.zip` atomically."""
    src = Path(source_path)
    dst = Path(output_path)
    if not src.is_file():
        raise StudioError("DF102", f"Source weight file not found: {src}")

    g_scale = _validate_scale(global_scale, "global_scale")
    clean_layer_scales: dict[str, float] = {}
    if layer_scales:
        for k, v in layer_scales.items():
            key = str(k).strip()
            if key:
                clean_layer_scales[key] = _validate_scale(v, f"layer_scales[{key}]")
    clean_zero_modules = tuple(sorted({str(m).strip() for m in zero_modules if str(m).strip()}))
    zero_set = frozenset(clean_zero_modules)

    edit_record = {
        "source_path": src.name,
        "global_scale": g_scale,
        "layer_scales": clean_layer_scales,
        "zero_modules": list(clean_zero_modules),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".df_weights_", suffix=dst.suffix, dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        src_suffix = src.suffix.lower()
        if src_suffix == ".zip":
            try:
                with zipfile.ZipFile(src, "r") as z_in:
                    tensor_member = _find_safetensors_in_zip(z_in)
                    info = z_in.getinfo(tensor_member)
                    with z_in.open(info, "r") as handle:
                        new_blob, modified_count, zeroed_count = _rewrite_safetensors_bytes(
                            handle,
                            total_bytes=info.file_size,
                            global_scale=g_scale,
                            layer_scales=clean_layer_scales,
                            zero_modules=zero_set,
                            edit_record=edit_record,
                        )
                    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
                        for member in z_in.infolist():
                            if member.is_dir():
                                continue
                            clean_member = _validate_zip_member(member)
                            if clean_member == tensor_member:
                                z_out.writestr(clean_member, new_blob, compress_type=zipfile.ZIP_STORED)
                            else:
                                z_out.writestr(clean_member, z_in.read(member))
            except zipfile.BadZipFile as exc:
                raise StudioError("DF618", f"Corrupt adapter zip archive: {exc}") from exc
        elif src_suffix == ".safetensors":
            with src.open("rb") as handle:
                new_blob, modified_count, zeroed_count = _rewrite_safetensors_bytes(
                    handle,
                    total_bytes=src.stat().st_size,
                    global_scale=g_scale,
                    layer_scales=clean_layer_scales,
                    zero_modules=zero_set,
                    edit_record=edit_record,
                )
            tmp_path.write_bytes(new_blob)
        else:
            raise StudioError("DF618", f"Unsupported weights file format: {src.suffix or src.name}")

        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "output_path": str(dst),
        "output_bytes": int(dst.stat().st_size),
        "modified_tensors": modified_count,
        "zeroed_tensors": zeroed_count,
        "global_scale": g_scale,
        "layer_scales": clean_layer_scales,
        "zero_modules": list(clean_zero_modules),
    }


def _compute_top_neurons(direction: Sequence[float], top_k: int = 24) -> list[dict[str, Any]]:
    ranked = sorted(enumerate(direction), key=lambda item: abs(item[1]), reverse=True)[:top_k]
    return [
        {
            "neuron_index": idx,
            "weight": round(val, 6),
            "polarity": "positive" if val >= 0 else "negative",
        }
        for idx, val in ranked
    ]


def _downsample_profile(direction: Sequence[float], buckets: int = _VECTOR_PROFILE_BUCKETS) -> list[float]:
    n = len(direction)
    if n == 0:
        return []
    count = min(buckets, n)
    out: list[float] = []
    for i in range(count):
        start = (i * n) // count
        end = max(start + 1, ((i + 1) * n) // count)
        chunk = direction[start:end]
        out.append(round(sum(chunk) / len(chunk), 6))
    return out


def _extract_vector_values(
    payload: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
) -> tuple[list[float], bool]:
    """Extract dense `vector`/`direction` floats, or fallback to sparse `top_neurons` weights."""
    raw = payload.get("vector")
    if not isinstance(raw, list) or not raw:
        raw = payload.get("direction")
    if isinstance(raw, list) and raw:
        vals: list[float] = []
        for x in raw:
            if isinstance(x, bool):
                raise StudioError("DF618", "Steering vector contains non-numeric weights")
            try:
                val = float(x)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"Steering vector contains non-numeric weights: {exc}") from None
            if math.isfinite(val):
                vals.append(val)
        if vals:
            return vals, True
    neurons = payload.get("top_neurons")
    if not isinstance(neurons, list) or not neurons:
        neurons = (meta or {}).get("top_neurons")
    if isinstance(neurons, list) and neurons:
        weights = [
            float(item["weight"])
            for item in neurons
            if isinstance(item, Mapping) and isinstance(item.get("weight"), (int, float))
        ]
        if weights:
            return weights, False
    return [], False


def _optional_finite_float(
    payload: Mapping[str, Any],
    meta: Mapping[str, Any],
    key: str,
) -> float | None:
    """Return rounded finite float for an optional diagnostic field, or None."""
    raw = payload.get(key)
    if raw is None:
        raw = meta.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return round(val, 6) if math.isfinite(val) else None


def inspect_steering_vector(vector_path: str | Path, *, meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compute norm, distribution histogram, downsampled profile, and top neurons for a steering vector."""
    path = Path(vector_path)
    if not path.is_file():
        raise StudioError("DF102", f"Steering vector file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid steering vector JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise StudioError("DF618", "Steering vector JSON must be an object")

    merged_meta = dict(meta) if meta else {}
    direction, has_dense_vector = _extract_vector_values(payload, merged_meta)
    top_neurons = payload.get("top_neurons")
    if not isinstance(top_neurons, list) or not top_neurons:
        raw_meta_neurons = merged_meta.get("top_neurons")
        top_neurons = list(raw_meta_neurons) if isinstance(raw_meta_neurons, list) else []
    if not top_neurons and direction:
        top_neurons = _compute_top_neurons(direction, top_k=24)

    n = int(merged_meta.get("vector_dim") or payload.get("vector_dim") or len(direction))
    if direction:
        sq_sum = sum(v * v for v in direction)
        l2_norm = math.sqrt(sq_sum)
        mean_v = sum(direction) / len(direction)
        std_v = math.sqrt(max(0.0, (sq_sum / len(direction)) - (mean_v * mean_v)))
        min_v = min(direction)
        max_v = max(direction)
        abs_max_v = max(abs(min_v), abs(max_v))
    else:
        l2_norm = mean_v = std_v = min_v = max_v = abs_max_v = 0.0

    return {
        "vector_id": str(merged_meta.get("vector_id") or payload.get("vector_id") or path.stem),
        "trait": str(merged_meta.get("trait") or payload.get("trait") or "unknown"),
        "base_model": str(merged_meta.get("base_model") or payload.get("base_model") or "unknown"),
        "target_layers": list(merged_meta.get("target_layers") or payload.get("target_layers") or []),
        "layer_fraction": float(merged_meta.get("layer_fraction") or payload.get("layer_fraction") or 0.6),
        "vector_path": str(path),
        "has_dense_vector": has_dense_vector,
        "status": str(payload.get("status") or ("ready" if has_dense_vector else "sparse_or_pending")),
        "vector_dim": n,
        "l2_norm": round(l2_norm, 6),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min_val": round(min_v, 6),
        "max_val": round(max_v, 6),
        "abs_max": round(abs_max_v, 6),
        "raw_diff_norm": _optional_finite_float(payload, merged_meta, "raw_diff_norm"),
        "mean_hidden_norm": _optional_finite_float(payload, merged_meta, "mean_hidden_norm"),
        "top_neurons": list(top_neurons[:24]),
        "histogram": _compute_histogram(direction, _VECTOR_HIST_BINS),
        "magnitude_profile": _downsample_profile(direction, _VECTOR_PROFILE_BUCKETS),
    }


def edit_steering_vector(
    source_vector_path: str | Path,
    output_vector_path: str | Path,
    *,
    scale: float = 1.0,
    clamp_abs: float | None = None,
    zero_neuron_indices: Sequence[int] = (),
    keep_top_k: int | None = None,
    normalize: bool = True,
    new_trait: str | None = None,
) -> dict[str, Any]:
    """Transform a steering vector (mute neurons, sparsify top-k, clamp, scale, normalize)."""
    src = Path(source_vector_path)
    dst = Path(output_vector_path)
    if not src.is_file():
        raise StudioError("DF102", f"Source steering vector not found: {src}")
    g_scale = _validate_scale(scale, "scale")
    if clamp_abs is not None:
        if isinstance(clamp_abs, bool):
            raise StudioError("DF618", "clamp_abs must be positive and finite")
        clamp_val = float(clamp_abs)
        if not math.isfinite(clamp_val) or clamp_val <= 0:
            raise StudioError("DF618", "clamp_abs must be positive and finite")
    else:
        clamp_val = None
    if keep_top_k is not None and (isinstance(keep_top_k, bool) or int(keep_top_k) < 1):
        raise StudioError("DF618", "keep_top_k must be >= 1")

    try:
        payload = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid source steering vector JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise StudioError("DF618", "Source steering vector must be a JSON object")

    direction, has_dense = _extract_vector_values(payload)
    if not has_dense or not direction:
        raise StudioError("DF618", "Source steering vector lacks dense float weights (extract on GPU first)")
    dim = len(direction)

    zero_set: set[int] = set()
    for raw_idx in zero_neuron_indices:
        if isinstance(raw_idx, bool):
            raise StudioError("DF618", "zero_neuron_indices must contain integer indices, not booleans")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise StudioError("DF618", f"Invalid neuron index {raw_idx!r}: {exc}") from None
        if 0 <= idx < dim:
            zero_set.add(idx)
    edited = [0.0 if i in zero_set else direction[i] for i in range(dim)]

    if keep_top_k is not None and int(keep_top_k) < dim:
        keep_indices = {
            idx for idx, _ in sorted(enumerate(edited), key=lambda item: abs(item[1]), reverse=True)[: int(keep_top_k)]
        }
        edited = [edited[i] if i in keep_indices else 0.0 for i in range(dim)]

    if clamp_val is not None:
        edited = [max(-clamp_val, min(clamp_val, v)) for v in edited]

    edited = [v * g_scale for v in edited]
    norm = math.sqrt(sum(v * v for v in edited))
    if norm <= 1e-12:
        raise StudioError("DF618", "Edited steering vector collapsed to zero norm")
    if normalize:
        edited = [v / norm for v in edited]

    rounded = [round(v, 8) for v in edited]
    top_neurons = _compute_top_neurons(edited, top_k=24)
    out_payload = dict(payload)
    out_payload["vector"] = rounded
    if "direction" in payload:
        out_payload["direction"] = rounded
    out_payload["vector_dim"] = dim
    out_payload["top_neurons"] = top_neurons
    out_payload["status"] = "ready"
    if new_trait and new_trait.strip():
        out_payload["trait"] = new_trait.strip()
    out_payload["edit_history"] = [
        *list(payload.get("edit_history") or []),
        {
            "scale": g_scale,
            "clamp_abs": clamp_val,
            "zeroed_count": len(zero_set),
            "keep_top_k": int(keep_top_k) if keep_top_k is not None else None,
            "normalized": bool(normalize),
        },
    ]

    atomic_write_text(dst, json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n")
    return inspect_steering_vector(dst, meta=out_payload)


_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
_DEFAULT_SURGERY_SUBMODULES = ("o_proj", "down_proj")


def _try_import_numpy() -> Any | None:
    """Dynamically load numpy inside function scope when installed, keeping sidecar stdlib-pure."""
    try:
        if importlib.util.find_spec("numpy") is None:
            return None
        return importlib.import_module("numpy")
    except (ImportError, OSError, ValueError):
        return None


def _safe_shard_path(root: Path, raw_name: str) -> Path:
    clean = str(raw_name).replace("\\", "/").strip()
    if not clean or "\x00" in clean:
        raise StudioError("DF618", f"Invalid checkpoint shard filename: {raw_name!r}")
    rel = Path(clean)
    if rel.is_absolute() or ".." in rel.parts:
        raise StudioError("DF618", f"Unsafe checkpoint shard path: {raw_name!r}")
    resolved_root = root.resolve()
    resolved = (resolved_root / rel).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise StudioError("DF618", f"Checkpoint shard escapes source directory: {raw_name!r}")
    return resolved


def _resolve_checkpoint_layout(
    source_path: str | Path,
) -> tuple[Path, list[Path], bool, Path | None, dict[str, Any] | None]:
    """Return `(src_dir, shards, is_sharded, index_path, index_payload)` for file or directory."""
    src = Path(source_path)
    if not src.exists():
        raise StudioError("DF102", f"Checkpoint path not found: {src}")
    if src.is_file():
        if src.suffix.lower() != ".safetensors":
            raise StudioError("DF618", f"Expected .safetensors checkpoint file or folder: {src}")
        return src.parent, [src], False, None, None
    if not src.is_dir():
        raise StudioError("DF618", f"Unsupported checkpoint path: {src}")

    index_path = src / "model.safetensors.index.json"
    if not index_path.is_file():
        index_candidates = sorted(src.glob("*.safetensors.index.json"))
        if index_candidates:
            index_path = index_candidates[0]
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Invalid checkpoint index JSON {index_path.name}: {exc}") from exc
        if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
            raise StudioError("DF618", f"Checkpoint index missing weight_map: {index_path.name}")
        shards: list[Path] = []
        seen: set[Path] = set()
        for raw_shard in index_data["weight_map"].values():
            shard_p = _safe_shard_path(src, str(raw_shard))
            if shard_p not in seen:
                if not shard_p.is_file():
                    raise StudioError("DF102", f"Missing checkpoint shard referenced by index: {shard_p}")
                seen.add(shard_p)
                shards.append(shard_p)
        if not shards:
            raise StudioError("DF618", f"Checkpoint index has empty weight_map: {index_path.name}")
        return src, shards, True, index_path, index_data

    single = src / "model.safetensors"
    if single.is_file():
        return src, [single], False, None, None

    shards = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors")
    if not shards:
        raise StudioError("DF102", f"No .safetensors files found in checkpoint folder: {src}")
    return src, shards, len(shards) > 1, None, None


def _submodule_matches(submodule: str, targets: frozenset[str]) -> bool:
    if not targets:
        return True
    if submodule in targets:
        return True
    leaf = submodule.rsplit(".", 1)[-1]
    return leaf in targets


def inspect_checkpoint_directory(path: str | Path) -> dict[str, Any]:
    """Header-only inspection of a sharded or single-file `.safetensors` checkpoint (O(1) RAM)."""
    src_dir, shards, is_sharded, index_path, _index_data = _resolve_checkpoint_layout(path)
    target = Path(path)

    dtype_counts: dict[str, int] = defaultdict(int)
    layer_indices_seen: set[int] = set()
    targetable_submodules: set[str] = set()
    hidden_sizes: set[int] = set()
    total_tensors = 0
    total_params = 0
    total_bytes = 0
    max_tensor_bytes = 0
    shards_summary: list[dict[str, Any]] = []

    for shard_path in shards:
        shard_size = shard_path.stat().st_size
        total_bytes += int(shard_size)
        with shard_path.open("rb") as handle:
            header, _data_start = _parse_safetensors_header(handle, total_bytes=shard_size)
        entries = _parse_tensor_entries(header)
        shard_layers: set[int] = set()
        for _orig_idx, name, entry, off0, off1 in entries:
            total_tensors += 1
            dtype = str(entry.get("dtype") or "UNKNOWN")
            dtype_counts[dtype] += 1
            shape = entry.get("shape") or []
            numel = 1
            for dim in shape:
                numel *= int(dim)
            total_params += numel
            nbytes = off1 - off0
            max_tensor_bytes = max(max_tensor_bytes, nbytes)
            _group, layer_idx, _lkey, submodule, lora_side = parse_tensor_location(name)
            if layer_idx is not None:
                layer_indices_seen.add(layer_idx)
                shard_layers.add(layer_idx)
                targetable_submodules.add(submodule)
                leaf = submodule.rsplit(".", 1)[-1]
                if lora_side == "weight" and len(shape) == 2 and leaf in {"o_proj", "down_proj", "out_proj"}:
                    hidden_sizes.add(int(shape[0]))
        shards_summary.append(
            {
                "name": shard_path.name,
                "bytes": int(shard_size),
                "tensor_count": len(entries),
                "layers": sorted(shard_layers),
            }
        )

    sorted_layers = sorted(layer_indices_seen)
    return {
        "source_path": str(target),
        "checkpoint_dir": str(src_dir),
        "is_sharded": is_sharded,
        "index_file": index_path.name if index_path is not None else None,
        "shard_count": len(shards),
        "shards": shards_summary,
        "total_tensors": total_tensors,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "dtype_counts": dict(dtype_counts),
        "layer_indices": sorted_layers,
        "layer_count": len(sorted_layers),
        "targetable_submodules": sorted(targetable_submodules),
        "hidden_sizes": sorted(hidden_sizes),
        "estimated_peak_ram_bytes": max(4096, max_tensor_bytes * 2),
    }


def _decode_row_major_f32(raw: bytes, dtype: str, rows: int, cols: int, np_mod: Any | None) -> Any:
    if np_mod is not None:
        if dtype == "F32":
            return np_mod.frombuffer(raw, dtype="<f4").reshape(rows, cols).astype(np_mod.float32, copy=True)
        if dtype == "F16":
            return np_mod.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(np_mod.float32)
        if dtype == "BF16":
            u32 = np_mod.frombuffer(raw, dtype="<u2").astype(np_mod.uint32) << np_mod.uint32(16)
            return u32.view(np_mod.float32).reshape(rows, cols).copy()
        if dtype == "F64":
            return np_mod.frombuffer(raw, dtype="<f8").reshape(rows, cols).astype(np_mod.float32)
    return _decode_float_slice(raw, dtype)


def _encode_row_major_f32(matrix: Any, dtype: str, np_mod: Any | None) -> bytes:
    if np_mod is not None:
        arr = np_mod.asarray(matrix, dtype=np_mod.float32).ravel()
        if dtype == "F32":
            return arr.astype("<f4", copy=False).tobytes()
        if dtype == "F16":
            clamped = np_mod.clip(arr, -65504.0, 65504.0)
            return clamped.astype("<f2").tobytes()
        if dtype == "BF16":
            u32 = np_mod.ascontiguousarray(arr, dtype=np_mod.float32).view(np_mod.uint32)
            rounding_bias = np_mod.uint32(0x7FFF) + ((u32 >> np_mod.uint32(16)) & np_mod.uint32(1))
            nan_mask = (u32 & np_mod.uint32(0x7FFFFFFF)) > np_mod.uint32(0x7F800000)
            u16 = ((u32 + rounding_bias) >> np_mod.uint32(16)).astype(np_mod.uint16)
            if bool(nan_mask.any()):
                nan_u16 = (((u32 >> np_mod.uint32(16)) | np_mod.uint32(0x0040)) & np_mod.uint32(0xFFFF)).astype(
                    np_mod.uint16
                )
                u16 = np_mod.where(nan_mask, nan_u16, u16)
            return u16.astype("<u2", copy=False).tobytes()
        if dtype == "F64":
            return arr.astype("<f8").tobytes()
    return _encode_float_slice(matrix, dtype)


_NUMPY_BLOCK_BYTES = 32 * 1024 * 1024
_STDLIB_SCALE_CHUNK_BYTES = 256 * 1024
_LOCAL_NUMPY_MISSING_EXIT = 86

_LOCAL_NUMPY_STREAM_WORKER = r'''from __future__ import annotations

import base64
import contextlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit(86)

_DTYPE_SIZES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
_BLOCK_BYTES = 32 * 1024 * 1024
_STREAM_CHUNK = 4 * 1024 * 1024


def _decode_f32(raw: bytes, dtype: str, rows: int, cols: int):
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).astype(np.float32, copy=True)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(np.float32)
    if dtype == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(rows, cols).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(rows, cols).astype(np.float32)
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _encode_f32(matrix, dtype: str) -> bytes:
    arr = np.asarray(matrix, dtype=np.float32).ravel()
    if dtype == "F32":
        return arr.astype("<f4", copy=False).tobytes()
    if dtype == "F16":
        return np.clip(arr, -65504.0, 65504.0).astype("<f2").tobytes()
    if dtype == "BF16":
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
        if bool(nan_mask.any()):
            nan_u16 = (((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype(np.uint16)
            u16 = np.where(nan_mask, nan_u16, u16)
        return u16.astype("<u2", copy=False).tobytes()
    if dtype == "F64":
        return arr.astype("<f8").tobytes()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _scale_chunk(raw: bytes, dtype: str, scale: float) -> bytes:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        arr *= float(scale)
        return arr.astype("<f4", copy=False).tobytes()
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        arr *= float(scale)
        return _encode_f32(arr, "F16")
    if dtype == "BF16":
        arr = _decode_f32(raw, "BF16", 1, len(raw) // 2)
        arr *= float(scale)
        return _encode_f32(arr, "BF16")
    if dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)
        arr *= float(scale)
        return arr.astype("<f8", copy=False).tobytes()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _stream_ortho(f_in, f_out, offset: int, dtype: str, rows: int, cols: int, u, alpha: float) -> None:
    if rows <= 0 or cols <= 0:
        return
    row_bytes = cols * _DTYPE_SIZES[dtype]
    nbytes = rows * row_bytes
    block_rows = max(1, min(rows, _BLOCK_BYTES // max(1, cols * 4)))
    if block_rows >= rows:
        f_in.seek(offset)
        raw = f_in.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w = _decode_f32(raw, dtype, rows, cols)
        coeff = u @ w
        w -= float(alpha) * np.outer(u, coeff)
        f_out.write(_encode_f32(w, dtype))
        return

    coeff = np.zeros(cols, dtype=np.float32)
    f_in.seek(offset)
    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        chunk_bytes = (r1 - r0) * row_bytes
        raw = f_in.read(chunk_bytes)
        if len(raw) != chunk_bytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w_blk = _decode_f32(raw, dtype, r1 - r0, cols)
        coeff += u[r0:r1] @ w_blk

    f_in.seek(offset)
    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        chunk_bytes = (r1 - r0) * row_bytes
        raw = f_in.read(chunk_bytes)
        if len(raw) != chunk_bytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w_blk = _decode_f32(raw, dtype, r1 - r0, cols)
        w_blk -= float(alpha) * np.outer(u[r0:r1], coeff)
        f_out.write(_encode_f32(w_blk, dtype))


def _stream_scale(f_in, f_out, offset: int, nbytes: int, dtype: str, scale: float) -> None:
    if nbytes <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    chunk_bytes = max(elem_size, (_BLOCK_BYTES // elem_size) * elem_size)
    f_in.seek(offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_bytes, remaining)
        raw = f_in.read(to_read)
        if len(raw) != to_read:
            raise ValueError("Truncated tensor payload during streaming surgery")
        f_out.write(_scale_chunk(raw, dtype, scale))
        remaining -= len(raw)


def _apply_bias(raw: bytes | None, dtype: str, delta) -> bytes:
    if raw is None:
        return _encode_f32(delta, dtype)
    cur = _decode_f32(raw, dtype, 1, int(delta.size)).reshape(-1)
    cur += delta
    return _encode_f32(cur, dtype)


def main() -> None:
    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    u = np.asarray(plan.get("unit_dir") or [], dtype=np.float32)
    delta = np.asarray(plan.get("delta_vec") or [], dtype=np.float32)
    alpha = float(plan.get("alpha", 1.0))
    layer_scale = float(plan.get("layer_scale", 1.0))

    results = []
    for task in plan["tasks"]:
        src_shard = Path(task["src_shard"])
        dst_shard = Path(task["dst_shard"])
        dst_shard.parent.mkdir(parents=True, exist_ok=True)
        data_start = int(task["data_start"])
        ops = task["ops"]
        op_layers = task["op_layers"]
        header_blob = base64.b64decode(task["header_b64"])

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{src_shard.name}.", suffix=".tmp", dir=str(dst_shard.parent))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        task_peak = 0
        task_mod = 0
        task_synth = 0
        task_layers = set()
        try:
            with src_shard.open("rb") as f_in, tmp_path.open("wb") as f_out:
                f_out.write(header_blob)
                f_in.seek(data_start)
                cur_pos = data_start
                for name, off0, off1 in task["entries"]:
                    target_pos = data_start + int(off0)
                    if target_pos != cur_pos:
                        f_in.seek(target_pos)
                        cur_pos = target_pos
                    nbytes = int(off1) - int(off0)
                    op_info = ops.get(name)
                    if op_info is None:
                        remaining = nbytes
                        while remaining > 0:
                            chunk = f_in.read(min(_STREAM_CHUNK, remaining))
                            if not chunk:
                                raise ValueError(f"Truncated tensor payload for {name}")
                            f_out.write(chunk)
                            cur_pos += len(chunk)
                            remaining -= len(chunk)
                        continue
                    task_peak = max(task_peak, nbytes)
                    op_kind, dim0, dim1, dtype = op_info
                    if op_kind == "orthogonalize":
                        _stream_ortho(f_in, f_out, target_pos, dtype, int(dim0), int(dim1), u, alpha)
                    elif op_kind == "bias_shift":
                        raw = f_in.read(nbytes)
                        if len(raw) != nbytes:
                            raise ValueError(f"Truncated tensor payload for {name}")
                        f_out.write(_apply_bias(raw, dtype, delta))
                    else:
                        _stream_scale(f_in, f_out, target_pos, nbytes, dtype, layer_scale)
                    cur_pos = target_pos + nbytes
                    task_mod += 1
                    lidx = op_layers.get(name)
                    if lidx is not None:
                        task_layers.add(int(lidx))

                for bias_name, bias_dtype, bias_len, lidx in task["synthetic_biases"]:
                    out_raw = _apply_bias(None, bias_dtype, delta)
                    task_peak = max(task_peak, len(out_raw))
                    f_out.write(out_raw)
                    task_synth += 1
                    task_mod += 1
                    if lidx is not None:
                        task_layers.add(int(lidx))
                    del bias_name, bias_len

            os.replace(tmp_path, dst_shard)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

        results.append(
            {
                "shard": task["shard_name"],
                "shard_index": int(task["shard_index"]),
                "bytes_written": int(dst_shard.stat().st_size),
                "peak_tensor_bytes": task_peak,
                "modified_tensors": task_mod,
                "synthesized_biases": task_synth,
                "modified_layers": sorted(task_layers),
            }
        )

    print(json.dumps({"shards": results}))


if __name__ == "__main__":
    main()
'''


def _resolve_external_numpy_python(numpy_python: str | None) -> str | None:
    raw = str(numpy_python or "").strip()
    if not raw or "\x00" in raw:
        return None
    cand = Path(raw).expanduser()
    if not cand.is_file():
        found = shutil.which(raw)
        if not found:
            return None
        cand = Path(found)
    cand_preserved = cand.parent.resolve() / cand.name
    cur_exe = Path(sys.executable)
    cur_preserved = cur_exe.parent.resolve() / cur_exe.name
    if cand_preserved == cur_preserved:
        return None
    return str(cand_preserved)


def _run_local_numpy_shard_worker(
    numpy_python: str,
    *,
    unit_dir: list[float],
    delta_vec: list[float],
    alpha: float,
    layer_scale: float,
    tasks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix="df_stream_np_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        worker_py = tmp_root / "worker.py"
        plan_json = tmp_root / "plan.json"
        worker_py.write_text(_LOCAL_NUMPY_STREAM_WORKER, encoding="utf-8")
        plan_json.write_text(
            json.dumps(
                {
                    "unit_dir": unit_dir,
                    "delta_vec": delta_vec,
                    "alpha": alpha,
                    "layer_scale": layer_scale,
                    "tasks": tasks,
                }
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [numpy_python, "-u", str(worker_py), str(plan_json)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    if proc.returncode == _LOCAL_NUMPY_MISSING_EXIT:
        return None
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-320:]
        raise StudioError("DF620", f"Local NumPy streaming worker failed (exit {proc.returncode}): {err_tail}")
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise StudioError("DF620", f"Invalid output from NumPy streaming worker: {exc}") from exc
    return parsed if isinstance(parsed, dict) and isinstance(parsed.get("shards"), list) else None


def _apply_orthogonalize_tensor(
    raw: bytes,
    *,
    dtype: str,
    rows: int,
    cols: int,
    unit_direction: Sequence[float],
    alpha: float,
    np_mod: Any | None,
) -> bytes:
    if np_mod is not None:
        w = _decode_row_major_f32(raw, dtype, rows, cols, np_mod)
        u = np_mod.asarray(unit_direction, dtype=np_mod.float32)
        coeff = u @ w
        w -= float(alpha) * np_mod.outer(u, coeff)
        return _encode_row_major_f32(w, dtype, np_mod)

    elem_size = _DTYPE_SIZES[dtype]
    row_bytes = cols * elem_size
    mv = memoryview(raw)
    dots = array.array("d", [0.0]) * cols
    for r in range(rows):
        ur = float(unit_direction[r])
        if ur == 0.0:
            continue
        start = r * row_bytes
        row_vals = _decode_float_slice(mv[start : start + row_bytes], dtype)
        for c in range(cols):
            dots[c] += ur * row_vals[c]

    out_chunks: list[bytes] = []
    for r in range(rows):
        start = r * row_bytes
        row_view = mv[start : start + row_bytes]
        scale_r = float(alpha) * float(unit_direction[r])
        if scale_r == 0.0:
            out_chunks.append(bytes(row_view))
        else:
            row_vals = _decode_float_slice(row_view, dtype)
            out_chunks.append(
                _encode_float_slice([row_vals[c] - scale_r * dots[c] for c in range(cols)], dtype)
            )
    return b"".join(out_chunks)


def _stream_orthogonalize_tensor(
    f_in: BinaryIO,
    f_out: BinaryIO,
    *,
    tensor_offset: int,
    dtype: str,
    rows: int,
    cols: int,
    unit_direction: Sequence[float],
    alpha: float,
    np_mod: Any | None,
) -> None:
    if rows <= 0 or cols <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    row_bytes = cols * elem_size
    nbytes = rows * row_bytes

    if np_mod is not None:
        u = np_mod.asarray(unit_direction, dtype=np_mod.float32)
        block_rows = max(1, min(rows, _NUMPY_BLOCK_BYTES // max(1, cols * 4)))
        if block_rows >= rows:
            f_in.seek(tensor_offset)
            raw = f_in.read(nbytes)
            if len(raw) != nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            f_out.write(
                _apply_orthogonalize_tensor(
                    raw,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    unit_direction=unit_direction,
                    alpha=alpha,
                    np_mod=np_mod,
                )
            )
            return

        coeff = np_mod.zeros(cols, dtype=np_mod.float32)
        f_in.seek(tensor_offset)
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            chunk_nbytes = (r1 - r0) * row_bytes
            chunk = f_in.read(chunk_nbytes)
            if len(chunk) != chunk_nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            w_blk = _decode_row_major_f32(chunk, dtype, r1 - r0, cols, np_mod)
            coeff += u[r0:r1] @ w_blk

        f_in.seek(tensor_offset)
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            chunk_nbytes = (r1 - r0) * row_bytes
            chunk = f_in.read(chunk_nbytes)
            if len(chunk) != chunk_nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            w_blk = _decode_row_major_f32(chunk, dtype, r1 - r0, cols, np_mod)
            w_blk -= float(alpha) * np_mod.outer(u[r0:r1], coeff)
            f_out.write(_encode_row_major_f32(w_blk, dtype, np_mod))
        return

    dots = array.array("d", [0.0]) * cols
    f_in.seek(tensor_offset)
    for r in range(rows):
        row_raw = f_in.read(row_bytes)
        if len(row_raw) != row_bytes:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        ur = float(unit_direction[r])
        if ur == 0.0:
            continue
        row_vals = _decode_float_slice(row_raw, dtype)
        for c in range(cols):
            dots[c] += ur * row_vals[c]

    f_in.seek(tensor_offset)
    for r in range(rows):
        row_raw = f_in.read(row_bytes)
        if len(row_raw) != row_bytes:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        scale_r = float(alpha) * float(unit_direction[r])
        if scale_r == 0.0:
            f_out.write(row_raw)
        else:
            row_vals = _decode_float_slice(row_raw, dtype)
            updated = [row_vals[c] - scale_r * dots[c] for c in range(cols)]
            f_out.write(_encode_float_slice(updated, dtype))


def _stream_scale_tensor(
    f_in: BinaryIO,
    f_out: BinaryIO,
    *,
    tensor_offset: int,
    nbytes: int,
    dtype: str,
    scale: float,
    np_mod: Any | None,
) -> None:
    if nbytes <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    budget = _NUMPY_BLOCK_BYTES if np_mod is not None else _STDLIB_SCALE_CHUNK_BYTES
    chunk_bytes = max(elem_size, (budget // elem_size) * elem_size)
    f_in.seek(tensor_offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_bytes, remaining)
        chunk = f_in.read(to_read)
        if len(chunk) != to_read:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        f_out.write(_apply_scale_tensor(chunk, dtype=dtype, scale=scale, np_mod=np_mod))
        remaining -= len(chunk)


def _apply_bias_shift_tensor(
    raw: bytes | None,
    *,
    dtype: str,
    delta_vec: Sequence[float],
    np_mod: Any | None,
) -> bytes:
    if np_mod is not None:
        delta = np_mod.asarray(delta_vec, dtype=np_mod.float32)
        if raw is None:
            return _encode_row_major_f32(delta, dtype, np_mod)
        cur = _decode_row_major_f32(raw, dtype, 1, len(delta_vec), np_mod).reshape(-1)
        cur += delta
        return _encode_row_major_f32(cur, dtype, np_mod)

    if raw is None:
        return _encode_float_slice(delta_vec, dtype)
    vals = _decode_float_slice(raw, dtype)
    return _encode_float_slice([v + d for v, d in zip(vals, delta_vec, strict=True)], dtype)


def _apply_scale_tensor(raw: bytes, *, dtype: str, scale: float, np_mod: Any | None) -> bytes:
    if np_mod is not None:
        if dtype == "F32":
            arr = np_mod.frombuffer(raw, dtype="<f4").astype(np_mod.float32, copy=True)
            arr *= float(scale)
            return arr.astype("<f4", copy=False).tobytes()
        if dtype == "F16":
            arr = np_mod.frombuffer(raw, dtype="<f2").astype(np_mod.float32)
            arr *= float(scale)
            return _encode_row_major_f32(arr, "F16", np_mod)
        if dtype == "BF16":
            arr = _decode_row_major_f32(raw, "BF16", 1, len(raw) // 2, np_mod)
            arr *= float(scale)
            return _encode_row_major_f32(arr, "BF16", np_mod)
        if dtype == "F64":
            arr = np_mod.frombuffer(raw, dtype="<f8").astype(np_mod.float64, copy=True)
            arr *= float(scale)
            return arr.astype("<f8", copy=False).tobytes()
    vals = _decode_float_slice(raw, dtype)
    return _encode_float_slice([v * scale for v in vals], dtype)


def stream_bake_checkpoint_weights(
    *,
    source_path: str | Path,
    output_dir: str | Path,
    mode: str = "orthogonalize",
    direction: Sequence[float] | None = None,
    alpha: float = 1.0,
    layer_indices: Sequence[int] | None = None,
    target_submodules: Sequence[str] = _DEFAULT_SURGERY_SUBMODULES,
    layer_scale: float = 1.0,
    create_missing_bias: bool = True,
    numpy_python: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stream-modify sharded or single `.safetensors` checkpoints with O(1 tensor) peak RAM."""
    clean_mode = str(mode or "").strip().lower()
    if clean_mode not in {"orthogonalize", "bias_shift", "layer_scale"}:
        raise StudioError("DF618", "Streaming weight surgery mode must be orthogonalize, bias_shift, or layer_scale")

    if isinstance(alpha, bool):
        raise StudioError("DF618", "alpha must be finite numeric")
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as exc:
        raise StudioError("DF618", f"Invalid alpha: {alpha!r}") from exc
    if not math.isfinite(alpha_val):
        raise StudioError("DF618", "alpha must be finite")
    if clean_mode == "orthogonalize" and not (0.0 <= alpha_val <= 2.0):
        raise StudioError("DF618", "alpha for orthogonalize must be within [0.0, 2.0]")
    if clean_mode == "bias_shift" and not (-10.0 <= alpha_val <= 10.0):
        raise StudioError("DF618", "alpha for bias_shift must be within [-10.0, 10.0]")

    scale_val = _validate_scale(layer_scale, "layer_scale")

    unit_dir: list[float] = []
    delta_vec: list[float] = []
    if clean_mode in {"orthogonalize", "bias_shift"}:
        if not direction or isinstance(direction, (str, bytes)):
            raise StudioError("DF618", f"{clean_mode} mode requires a dense non-empty steering direction vector")
        raw_dir: list[float] = []
        for item in direction:
            if isinstance(item, bool):
                raise StudioError("DF618", "direction contains non-numeric values")
            try:
                val = float(item)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"direction contains non-numeric values: {exc}") from None
            if not math.isfinite(val):
                raise StudioError("DF618", "direction contains non-finite values")
            raw_dir.append(val)
        norm = math.sqrt(sum(v * v for v in raw_dir))
        if norm <= 1e-12:
            raise StudioError("DF618", "direction vector norm must be non-zero")
        unit_dir = [v / norm for v in raw_dir]
        delta_vec = [alpha_val * v for v in raw_dir]

    target_layers: frozenset[int] | None = None
    if layer_indices is not None:
        cleaned_layers: list[int] = []
        for item in layer_indices:
            if isinstance(item, bool):
                raise StudioError("DF618", "layer_indices must contain non-negative integers")
            try:
                idx = int(item)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"Invalid layer index {item!r}: {exc}") from None
            if idx < 0:
                raise StudioError("DF618", "layer_indices must contain non-negative integers")
            cleaned_layers.append(idx)
        if cleaned_layers:
            target_layers = frozenset(cleaned_layers)

    sub_set = frozenset(str(s).strip() for s in target_submodules if str(s).strip())
    src_obj = Path(source_path)
    src_dir, shards, is_sharded, index_path, index_data = _resolve_checkpoint_layout(src_obj)
    out_dir = Path(output_dir)

    src_resolved = src_obj.resolve()
    src_dir_resolved = src_dir.resolve()
    out_resolved = out_dir.resolve()
    if src_resolved.is_dir():
        if out_resolved == src_dir_resolved or out_resolved.is_relative_to(src_dir_resolved):
            raise StudioError("DF618", "Refusing in-place or nested checkpoint overwrite; pick a distinct output_dir")
    elif out_resolved == src_dir_resolved:
        raise StudioError("DF618", "Refusing in-place overwrite inside source checkpoint directory")

    out_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        if (out_resolved / shard.name).resolve() == shard.resolve():
            raise StudioError("DF618", f"Refusing in-place overwrite of shard {shard.name}")

    # Pass 1 (header-only): collect global tensor names + parsed shard headers so missing biases are known safely.
    shard_headers: list[tuple[Path, dict[str, Any], int, list[tuple[int, str, dict[str, Any], int, int]]]] = []
    all_tensor_names: set[str] = set()
    for shard in shards:
        shard_size = shard.stat().st_size
        with shard.open("rb") as handle:
            hdr, data_start = _parse_safetensors_header(handle, total_bytes=shard_size)
        entries = _parse_tensor_entries(hdr)
        shard_headers.append((shard, hdr, data_start, entries))
        for _orig_idx, name, *_rest in entries:
            all_tensor_names.add(name)

    np_mod = _try_import_numpy()
    modified_tensors = 0
    synthesized_biases = 0
    skipped_shape_mismatches = 0
    modified_layers_set: set[int] = set()
    modified_shards = 0
    copied_untouched_shards = 0
    peak_tensor_bytes = 0
    bytes_written = 0
    new_weight_map: dict[str, str] = {}
    new_total_size = 0

    surgery_meta = {
        "mode": clean_mode,
        "alpha": alpha_val,
        "layer_scale": scale_val,
        "layer_indices": sorted(target_layers) if target_layers is not None else "all",
        "target_submodules": sorted(sub_set),
    }

    modified_plans: list[tuple[int, Path, Path, bytes, int, list[tuple[int, str, dict[str, Any], int, int]], dict[str, tuple[str, int, int, str]], dict[str, int], list[tuple[str, str, int, int | None]]]] = []

    for shard_idx, (shard, hdr, data_start, entries) in enumerate(shard_headers):
        dst_shard = out_dir / shard.name
        ordered_entries = sorted(entries, key=lambda item: (item[3], item[0]))

        # Plan exact operations and any newly synthesized biases in this shard before streaming.
        ops: dict[str, tuple[str, int, int, str]] = {}
        op_layers: dict[str, int] = {}
        synthetic_biases: list[tuple[str, str, int, int | None]] = []
        for _orig_idx, name, entry, off0, off1 in ordered_entries:
            dtype = str(entry.get("dtype") or "")
            shape = [int(d) for d in (entry.get("shape") or [])]
            _group, layer_idx, _lkey, submodule, lora_side = parse_tensor_location(name)
            if layer_idx is None:
                continue
            if target_layers is not None and layer_idx not in target_layers:
                continue
            if not _submodule_matches(submodule, sub_set):
                continue
            if dtype not in _EDITABLE_FLOAT_DTYPES:
                continue

            if clean_mode == "orthogonalize":
                if lora_side == "weight" and len(shape) == 2:
                    if shape[0] == len(unit_dir):
                        ops[name] = ("orthogonalize", shape[0], shape[1], dtype)
                        op_layers[name] = layer_idx
                    else:
                        skipped_shape_mismatches += 1
            elif clean_mode == "bias_shift":
                if lora_side == "bias" and len(shape) == 1:
                    if shape[0] == len(delta_vec):
                        ops[name] = ("bias_shift", shape[0], 1, dtype)
                        op_layers[name] = layer_idx
                    else:
                        skipped_shape_mismatches += 1
                elif (
                    create_missing_bias
                    and lora_side == "weight"
                    and len(shape) == 2
                    and name.endswith(".weight")
                ):
                    if shape[0] == len(delta_vec):
                        bias_name = name[: -len(".weight")] + ".bias"
                        if bias_name not in all_tensor_names:
                            all_tensor_names.add(bias_name)
                            synthetic_biases.append((bias_name, dtype, shape[0], layer_idx))
                    else:
                        skipped_shape_mismatches += 1
            elif clean_mode == "layer_scale":
                ops[name] = ("layer_scale", len(shape), 0, dtype)
                op_layers[name] = layer_idx

        if not ops and not synthetic_biases:
            _copy_file_atomic(shard, dst_shard)
            copied_untouched_shards += 1
            shard_out_bytes = dst_shard.stat().st_size
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            for _orig_idx, name, *_rest in entries:
                new_weight_map[name] = shard.name
            if on_progress is not None:
                on_progress(
                    {
                        "shard": shard.name,
                        "shard_index": shard_idx + 1,
                        "shard_count": len(shard_headers),
                        "action": "copied_untouched",
                    }
                )
            continue

        # Build complete new header upfront so tensor payloads stream straight to temp file in 1 pass.
        new_header: dict[str, Any] = {}
        old_meta = hdr.get("__metadata__")
        meta_copy: dict[str, str] = (
            {str(k): str(v) for k, v in old_meta.items()} if isinstance(old_meta, dict) else {}
        )
        meta_copy["dataforge_weight_surgery"] = json.dumps(surgery_meta, ensure_ascii=False)
        new_header["__metadata__"] = meta_copy

        cursor = 0
        for _orig_idx, name, entry, off0, off1 in ordered_entries:
            nbytes = off1 - off0
            new_header[name] = {
                "dtype": str(entry.get("dtype") or ""),
                "shape": list(entry.get("shape") or []),
                "data_offsets": [cursor, cursor + nbytes],
            }
            new_weight_map[name] = shard.name
            cursor += nbytes
        for bias_name, bias_dtype, bias_len, _lidx in synthetic_biases:
            nbytes = bias_len * _DTYPE_SIZES[bias_dtype]
            new_header[bias_name] = {
                "dtype": bias_dtype,
                "shape": [bias_len],
                "data_offsets": [cursor, cursor + nbytes],
            }
            new_weight_map[bias_name] = shard.name
            cursor += nbytes

        header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad
        header_blob = struct.pack("<Q", len(header_bytes)) + header_bytes
        modified_plans.append(
            (shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases)
        )

    executed_with_local_python = False
    used_numpy_fastpath = bool(np_mod is not None)
    worker_report: dict[str, Any] | None = None
    if modified_plans and np_mod is None:
        ext_numpy_py = _resolve_external_numpy_python(numpy_python)
        if ext_numpy_py is not None:
            worker_tasks = [
                {
                    "src_shard": str(shard),
                    "dst_shard": str(dst_shard),
                    "shard_name": shard.name,
                    "shard_index": shard_idx + 1,
                    "data_start": data_start,
                    "header_b64": base64.b64encode(header_blob).decode("ascii"),
                    "entries": [[name, off0, off1] for _oi, name, _entry, off0, off1 in ordered_entries],
                    "ops": {k: list(v) for k, v in ops.items()},
                    "op_layers": op_layers,
                    "synthetic_biases": [[b_name, b_dtype, b_len, lidx] for b_name, b_dtype, b_len, lidx in synthetic_biases],
                }
                for shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases in modified_plans
            ]
            worker_report = _run_local_numpy_shard_worker(
                ext_numpy_py,
                unit_dir=unit_dir,
                delta_vec=delta_vec,
                alpha=alpha_val,
                layer_scale=scale_val,
                tasks=worker_tasks,
            )

    if worker_report is not None:
        executed_with_local_python = True
        used_numpy_fastpath = True
        for item in worker_report["shards"]:
            modified_shards += 1
            shard_out_bytes = int(item["bytes_written"])
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            peak_tensor_bytes = max(peak_tensor_bytes, int(item["peak_tensor_bytes"]))
            modified_tensors += int(item["modified_tensors"])
            synthesized_biases += int(item["synthesized_biases"])
            for lidx in item.get("modified_layers") or ():
                modified_layers_set.add(int(lidx))
            if on_progress is not None:
                on_progress(
                    {
                        "shard": item["shard"],
                        "shard_index": int(item["shard_index"]),
                        "shard_count": len(shard_headers),
                        "action": "stream_modified",
                    }
                )
    else:
        for shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases in modified_plans:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{shard.name}.", suffix=".tmp", dir=str(out_dir))
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                with shard.open("rb") as f_in, tmp_path.open("wb") as f_out:
                    f_out.write(header_blob)
                    f_in.seek(data_start)
                    cur_pos = data_start
                    for _orig_idx, name, _entry, off0, off1 in ordered_entries:
                        target_pos = data_start + off0
                        if target_pos != cur_pos:
                            f_in.seek(target_pos)
                            cur_pos = target_pos
                        nbytes = off1 - off0
                        op_info = ops.get(name)
                        if op_info is None:
                            remaining = nbytes
                            while remaining > 0:
                                chunk = f_in.read(min(_STREAM_CHUNK_BYTES, remaining))
                                if not chunk:
                                    raise StudioError("DF618", f"Truncated tensor payload for {name}")
                                f_out.write(chunk)
                                cur_pos += len(chunk)
                                remaining -= len(chunk)
                            continue

                        peak_tensor_bytes = max(peak_tensor_bytes, nbytes)
                        op_kind, dim0, dim1, dtype = op_info
                        if op_kind == "orthogonalize":
                            _stream_orthogonalize_tensor(
                                f_in,
                                f_out,
                                tensor_offset=target_pos,
                                dtype=dtype,
                                rows=dim0,
                                cols=dim1,
                                unit_direction=unit_dir,
                                alpha=alpha_val,
                                np_mod=np_mod,
                            )
                        elif op_kind == "bias_shift":
                            raw = f_in.read(nbytes)
                            if len(raw) != nbytes:
                                raise StudioError("DF618", f"Truncated tensor payload for {name}")
                            f_out.write(
                                _apply_bias_shift_tensor(
                                    raw,
                                    dtype=dtype,
                                    delta_vec=delta_vec,
                                    np_mod=np_mod,
                                )
                            )
                        else:
                            _stream_scale_tensor(
                                f_in,
                                f_out,
                                tensor_offset=target_pos,
                                nbytes=nbytes,
                                dtype=dtype,
                                scale=scale_val,
                                np_mod=np_mod,
                            )
                        cur_pos = target_pos + nbytes
                        modified_tensors += 1
                        lidx = op_layers.get(name)
                        if lidx is not None:
                            modified_layers_set.add(lidx)

                    for bias_name, bias_dtype, bias_len, lidx in synthetic_biases:
                        out_raw = _apply_bias_shift_tensor(
                            None,
                            dtype=bias_dtype,
                            delta_vec=delta_vec,
                            np_mod=np_mod,
                        )
                        peak_tensor_bytes = max(peak_tensor_bytes, len(out_raw))
                        f_out.write(out_raw)
                        synthesized_biases += 1
                        modified_tensors += 1
                        if lidx is not None:
                            modified_layers_set.add(lidx)
                        del bias_name, bias_len

                os.replace(tmp_path, dst_shard)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise

            modified_shards += 1
            shard_out_bytes = dst_shard.stat().st_size
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            if on_progress is not None:
                on_progress(
                    {
                        "shard": shard.name,
                        "shard_index": shard_idx + 1,
                        "shard_count": len(shard_headers),
                        "action": "stream_modified",
                    }
                )

    # Copy companion metadata files (config.json, tokenizer*, etc.) cleanly.
    if src_obj.is_dir():
        for entry_p in sorted(src_dir.iterdir()):
            if not entry_p.is_file() or entry_p.is_symlink():
                continue
            if entry_p.suffix.lower() == ".safetensors" or entry_p.name.endswith(".safetensors.index.json"):
                continue
            if entry_p.name == "dataforge_weight_surgery_manifest.json":
                continue
            _copy_file_atomic(entry_p, out_dir / entry_p.name)

    if is_sharded:
        out_index_name = index_path.name if index_path is not None else "model.safetensors.index.json"
        out_index: dict[str, Any] = dict(index_data) if isinstance(index_data, dict) else {}
        out_meta = dict(out_index.get("metadata") or {})
        out_meta["total_size"] = new_total_size
        out_index["metadata"] = out_meta
        out_index["weight_map"] = new_weight_map
        atomic_write_text(
            out_dir / out_index_name,
            json.dumps(out_index, indent=2, ensure_ascii=False) + "\n",
        )

    model_type = ""
    cfg_json = src_dir / "config.json"
    if cfg_json.is_file() and not cfg_json.is_symlink():
        with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            cfg_obj = json.loads(cfg_json.read_text(encoding="utf-8"))
            if isinstance(cfg_obj, Mapping):
                model_type = str(cfg_obj.get("model_type") or "").strip()

    bias_reload_supported = synthesized_biases == 0
    warnings: list[str] = []
    if synthesized_biases > 0:
        warnings.append(
            f"Synthesized {synthesized_biases} new .bias tensor(s) (model_type={model_type or 'unknown'}) "
            "that did not exist in the source checkpoint. Architectures without declared bias parameters "
            "(e.g. Qwen2/Qwen2.5/Qwen3/Mistral MLP/o_proj) ignore newly added .bias tensors as unexpected_keys "
            "when reloaded via transformers.AutoModelForCausalLM.from_pretrained(). "
            "Use mode='orthogonalize' for guaranteed reload persistence."
        )

    tbw_pct = round((bytes_written / float(600 * (1024**4))) * 100.0, 6)
    result = {
        "source_path": str(src_obj),
        "output_dir": str(out_dir),
        "mode": clean_mode,
        "alpha": alpha_val,
        "layer_scale": scale_val,
        "is_sharded": is_sharded,
        "shard_count": len(shards),
        "modified_shards": modified_shards,
        "copied_untouched_shards": copied_untouched_shards,
        "modified_tensors": modified_tensors,
        "synthesized_biases": synthesized_biases,
        "skipped_shape_mismatches": skipped_shape_mismatches,
        "modified_layers": sorted(modified_layers_set),
        "target_submodules": sorted(sub_set),
        "peak_tensor_bytes": peak_tensor_bytes,
        "bytes_written": bytes_written,
        "estimated_ssd_tbw_pct_of_600tbw": tbw_pct,
        "used_numpy_fastpath": used_numpy_fastpath,
        "executed_with_local_python": executed_with_local_python,
        "bias_reload_supported": bias_reload_supported,
        "warnings": warnings,
    }
    atomic_write_text(
        out_dir / "dataforge_weight_surgery_manifest.json",
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
    )
    return result


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
