"""Pure-stdlib `.safetensors`, LoRA adapter, and steering vector inspector & editor.

Per-layer norm aggregation and tensor distribution statistics are adapted from
`rockerBOO/lora-inspector-rs` (MIT), paired with interactive layer-band editing
aligned with `Extraltodeus/J-Wash` (Apache-2.0). Uses Python stdlib only so the
packaged desktop sidecar stays free of torch/numpy/safetensors runtime bloat.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import struct
import sys
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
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


def _decode_float_slice(raw: bytes, dtype: str) -> list[float]:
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

        _, _, layer_key, submodule, lora_side = parse_tensor_location(name)
        is_zeroed = submodule in zero_modules
        target_for_scale = (lora_side == "lora_B") if has_lora_b else (lora_side == "weight")
        layer_factor = float(layer_scales.get(layer_key, 1.0)) if layer_key in layer_scales else 1.0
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
