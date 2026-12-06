"""Apple Silicon MLX LoRA fine-tune, compare, and quantization script generators.

All generated scripts use ``AUTO_INSTALL = False`` (never invoke ``pip`` at runtime)
and run inside the user's configured Python environment with ``mlx`` and ``mlx_lm``.
This sidecar module itself uses strictly Python stdlib plus DataForge Studio helpers.
"""

from __future__ import annotations

import json
import os
import re
import stat
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dataforge.security.paths import is_link_metadata, pin_artifact_directory
from dataforge.security.supply_chain import validate_hf_revision

from .finetune_templates import (
    _render_colab_runtime_prelude,
    _render_extract_adapter_helper,
    is_seq2seq_translation_model,
)
from .models import (
    ExportFormat,
    StudioError,
    _workspace_dir,
    normalize_prompt_batch,
    require_text,
)

if TYPE_CHECKING:
    from .finetune import FinetuneJobConfig

_MLX_PACKAGES: tuple[str, ...] = ("mlx", "mlx_lm")
_MLX_PREFERENCE_UNSUPPORTED = (
    "Apple Silicon local_mlx backend currently supports SFT LoRA only; "
    "switch to local (PyTorch/TRL) or Google Colab for DPO/ORPO training."
)
_MLX_QUANT_BITS: dict[str, int] = {
    "mlx_4bit": 4,
    "mlx_8bit": 8,
}

__all__ = [
    "mlx_objective_support",
    "prepare_mlx_preference_dataset",
    "render_mlx_adapter_compare_script",
    "render_mlx_export_script",
    "render_mlx_training_script",
]


def mlx_objective_support(training_objective: str) -> dict[str, Any]:
    """Report which objectives DataForge can run with the local MLX trainer."""
    objective = training_objective.strip().lower()
    if objective not in {"sft", "dpo", "orpo"}:
        raise StudioError("DF618", "training_objective must be sft, dpo, or orpo")
    return {
        "backend": "local_mlx",
        "training_objective": objective,
        "supported": objective == "sft",
        "reason": None if objective == "sft" else _MLX_PREFERENCE_UNSUPPORTED,
        "fallback_modes": [] if objective == "sft" else ["local", "colab_api"],
    }


def prepare_mlx_preference_dataset(
    rows: Sequence[Mapping[str, Any]], output_dir: Path,
) -> dict[str, Any]:
    """Write normalized prompt/chosen/rejected JSONL for the valid preference pairs."""
    lines: list[str] = []
    for row in rows:
        fields = {
            "prompt": row.get("prompt"),
            "chosen": row.get("chosen", row.get("positive_response", row.get("positive"))),
            "rejected": row.get("rejected", row.get("negative_response", row.get("negative"))),
        }
        clean = {key: value.strip() for key, value in fields.items() if isinstance(value, str)}
        if len(clean) == len(fields) and all(clean.values()) and clean["chosen"] != clean["rejected"]:
            lines.append(json.dumps(clean, ensure_ascii=False) + "\n")
    if not lines:
        raise StudioError("DF618", "No valid preference rows with distinct chosen and rejected responses")

    if any(ord(char) < 32 or ord(char) == 127 for char in str(output_dir)):
        raise StudioError("DF618", "Invalid output directory for MLX preference JSONL")
    try:
        output_dir = _workspace_dir(output_dir)
        path = output_dir / "preference.jsonl"
        payload = "".join(lines).encode("utf-8")
        missing_dirs = []
        directory = output_dir
        while not directory.exists():
            if directory == directory.parent:
                raise ValueError("Preference output has no existing root directory")
            missing_dirs.append(directory)
            directory = directory.parent
        for directory in reversed(missing_dirs):
            with pin_artifact_directory(directory.parent) as parent_fd:
                target = directory.name if parent_fd is not None else directory
                try:
                    if parent_fd is None:
                        os.mkdir(target)
                    else:
                        os.mkdir(target, dir_fd=parent_fd)
                except FileExistsError:
                    pass
        with pin_artifact_directory(output_dir) as dir_fd:
            dir_kwargs = {"dir_fd": dir_fd} if dir_fd is not None else {}
            replace_kwargs = {"src_dir_fd": dir_fd, "dst_dir_fd": dir_fd} if dir_fd is not None else {}
            dest = path.name if dir_fd is not None else path
            try:
                metadata = os.stat(dest, follow_symlinks=False, **dir_kwargs)
            except FileNotFoundError:
                pass
            else:
                if is_link_metadata(metadata) or not stat.S_ISREG(metadata.st_mode):
                    raise ValueError("Preference output must be a regular file")
            temp_name = f".preference-{uuid.uuid4().hex}.tmp"
            temp = temp_name if dir_fd is not None else output_dir / temp_name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(temp, flags, 0o600, **dir_kwargs)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                os.replace(temp, dest, **replace_kwargs)
            finally:
                try:
                    os.unlink(temp, **dir_kwargs)
                except FileNotFoundError:
                    pass
    except (OSError, ValueError):
        raise StudioError("DF618", "Could not safely write MLX preference JSONL") from None
    return {
        "path": str(path),
        "valid_count": len(lines),
        "dropped_count": len(rows) - len(lines),
    }


def _safe_slug(raw_name: str, *, fallback: str = "dataforge_model") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw_name or "").strip()).strip(".-")
    return cleaned[:80] or fallback


def _mlx_run_hint(export_format: str, slug: str) -> str:
    if export_format in _MLX_QUANT_BITS:
        return f'mlx_lm.generate --model ./{slug} --prompt "Hello"'
    return f"mlx_lm.convert --hf-path ./{slug} -q --q-bits 4"


def _render_mlx_common_helpers() -> str:
    """Shared MLX script helpers emitted inside generated Apple Silicon scripts."""
    return '''def _guard_non_bnb_checkpoint(base_model: str) -> None:
    lowered = base_model.lower()
    if "bnb-4bit" in lowered or "-bnb-" in lowered:
        raise RuntimeError(
            "4-bit BitsAndBytes checkpoints require NVIDIA CUDA. On Apple Silicon MLX, select a standard Hugging Face CausalLM ID or mlx-community model."
        )


def _resolve_model_ref(base_model: str, model_revision: str) -> str:
    rev = str(model_revision or "").strip()
    if not rev:
        return base_model
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id=base_model, revision=rev))


def _mlx_lm_cmd(subcmd: str, *args: str) -> list[str]:
    if importlib.util.find_spec("mlx_lm.__main__") is not None:
        return [sys.executable, "-m", "mlx_lm", subcmd, *args]
    return [sys.executable, "-m", f"mlx_lm.{subcmd}", *args]


def _sample_mac_hw() -> dict[str, object]:
    hw: dict[str, object] = {"gpu_name": "Apple Silicon MLX"}
    try:
        free_b = shutil.disk_usage(".").free
        hw["disk_free_gb"] = round(float(free_b) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        import mlx.core as mx

        get_active = getattr(mx, "get_active_memory", None) or getattr(getattr(mx, "metal", None), "get_active_memory", None)
        get_peak = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
        if callable(get_peak):
            hw["vram_used_gb"] = round(float(get_peak()) / (1024 ** 3), 2)
        elif callable(get_active):
            hw["vram_used_gb"] = round(float(get_active()) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        if out:
            hw["ram_total_gb"] = round(int(out) / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rss_gb = rss / (1024 ** 3) if rss > 10_000_000 else rss / (1024 ** 2)
        hw["ram_used_gb"] = round(rss_gb, 2)
    except Exception:
        pass
    return hw'''


def render_mlx_training_script(
    config: FinetuneJobConfig,
    *,
    remote_dataset_path: str | None = None,
) -> str:
    """Render an ast-valid Apple Silicon MLX LoRA fine-tuning script emitting DATAFORGE_EVENT telemetry."""
    if config.training_objective in {"dpo", "orpo"}:
        raise StudioError("DF618", _MLX_PREFERENCE_UNSUPPORTED)
    if is_seq2seq_translation_model(config.base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX supports CausalLM architectures. Use execution_mode='local' or 'colab_api' for Seq2Seq models (NLLB/mBART).",
        )
    dataset_path = remote_dataset_path or Path(config.sft_jsonl_path).name
    vaccine_path = Path(config.vaccine_vector_path).name if config.vaccine_vector_path else ""
    cfg_json = json.dumps(
        {
            "base_model": config.base_model,
            "dataset_path": dataset_path,
            "output_name": config.output_name,
            "epochs": int(config.epochs),
            "lora_r": int(config.lora_r),
            "lora_alpha": int(config.lora_alpha),
            "learning_rate": float(config.learning_rate),
            "max_seq_length": int(config.max_seq_length),
            "batch_size": int(config.batch_size),
            "vaccine_vector_path": vaccine_path or None,
            "lisa_layers": int(config.lisa_layers),
            "model_revision": config.model_revision.strip(),
            "trust_remote_code": False,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apple Silicon MLX LoRA)."""
from __future__ import annotations

import math
import re
import time

{prelude}


{helpers}


_ITER_RE = re.compile(
    r"Iter\\s+(?P<step>\\d+)\\s*:\\s*Train\\s+loss\\s+(?P<loss>[0-9eE.+\\-]+)"
    r"(?:.*?Learning\\s+Rate\\s+(?P<lr>[0-9eE.+\\-]+))?"
    r"(?:.*?It/sec\\s+(?P<its>[0-9eE.+\\-]+))?"
    r"(?:.*?Peak\\s+mem\\s+(?P<mem>[0-9eE.+\\-]+)\\s*GB)?",
    re.IGNORECASE,
)


def load_sft_records(path: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _prepare_mlx_dataset(rows: list[dict[str, object]], data_dir: Path) -> tuple[int, int]:
    if not rows:
        raise RuntimeError("No SFT rows available for MLX training.")
    formatted: list[str] = []
    for row in rows:
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            formatted.append(json.dumps({{"messages": msgs}}, ensure_ascii=False))
        else:
            formatted.append(json.dumps({{"text": str(row.get("text") or "")}}, ensure_ascii=False))
    data_dir.mkdir(parents=True, exist_ok=True)
    if len(formatted) == 1:
        train_lines = formatted
        valid_lines = formatted
    else:
        val_count = max(1, min(len(formatted) // 10 or 1, len(formatted) - 1))
        train_lines = formatted[:-val_count]
        valid_lines = formatted[-val_count:]
    (data_dir / "train.jsonl").write_text("\\n".join(train_lines) + "\\n", encoding="utf-8")
    (data_dir / "valid.jsonl").write_text("\\n".join(valid_lines) + "\\n", encoding="utf-8")
    return len(train_lines), len(valid_lines)


def main() -> None:
    ensure_dependencies()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])

    if CONFIG.get("vaccine_vector_path"):
        emit(
            "vaccine_warning",
            message="Steering Vaccine LoRA hook is PyTorch-only and was skipped on Apple Silicon MLX; train proceeds cleanly on Unified Memory.",
        )

    out_dir = Path("dataforge_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "mlx_data"
    adapter_dir = out_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    rows = load_sft_records(CONFIG["dataset_path"])
    train_count, _valid_count = _prepare_mlx_dataset(rows, data_dir)

    batch_size = max(1, int(CONFIG.get("batch_size") or 1))
    epochs = max(1, int(CONFIG.get("epochs") or 1))
    steps_per_epoch = max(1, math.ceil(train_count / batch_size))
    total_iters = max(1, epochs * steps_per_epoch)
    lisa_layers = int(CONFIG.get("lisa_layers") or 0)
    num_layers = lisa_layers if lisa_layers > 0 else 8
    lora_r = int(CONFIG["lora_r"])
    lora_alpha = float(CONFIG.get("lora_alpha") or lora_r)

    emit(
        "loading_model",
        base_model=CONFIG["base_model"],
        device="mlx",
        backend="local_mlx",
    )
    model_ref = _resolve_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))

    # JSON is valid YAML 1.2, so mlx_lm accepts lora_config.json without needing extra deps.
    lora_cfg_path = out_dir / "lora_config.json"
    lora_cfg = {{
        "model": model_ref,
        "train": True,
        "data": str(data_dir),
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": total_iters,
        "learning_rate": float(CONFIG["learning_rate"]),
        "max_seq_length": int(CONFIG.get("max_seq_length") or 2048),
        "steps_per_report": 1,
        "steps_per_eval": max(10, total_iters),
        "val_batches": 1,
        "save_every": total_iters,
        "adapter_path": str(adapter_dir),
        "lora_parameters": {{
            "rank": lora_r,
            "alpha": lora_alpha,
            "dropout": 0.0,
            "scale": round(lora_alpha / max(1, lora_r), 4),
        }},
    }}
    lora_cfg_path.write_text(json.dumps(lora_cfg, indent=2), encoding="utf-8")

    hw_begin = _sample_mac_hw()
    emit("train_begin", total_steps=total_iters, **hw_begin)
    emit("training_started", epochs=epochs, lora_r=lora_r, backend="local_mlx")

    cmd = _mlx_lm_cmd("lora", "-c", str(lora_cfg_path))
    started_at = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    loss_history: list[dict[str, object]] = []
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\\n")
        if line:
            tail_lines.append(line)
            if len(tail_lines) > 40:
                del tail_lines[:-40]
            print(line, flush=True)
        match = _ITER_RE.search(line)
        if not match:
            continue
        step_val = int(match.group("step"))
        loss_val = round(float(match.group("loss")), 4)
        lr_raw = match.group("lr")
        its_raw = match.group("its")
        mem_raw = match.group("mem")
        loss_history.append({{"step": step_val, "loss": loss_val}})
        elapsed = max(1e-3, time.monotonic() - started_at)
        steps_per_sec = round(float(its_raw), 3) if its_raw else round(step_val / elapsed, 3)
        eta_s = round(max(0, total_iters - step_val) / max(1e-3, steps_per_sec), 1)
        ev_fields: dict[str, object] = {{
            "step": step_val,
            "total_steps": total_iters,
            "epoch": round(min(float(epochs), step_val / max(1, steps_per_epoch)), 3),
            "loss": loss_val,
            "steps_per_sec": steps_per_sec,
            "eta_s": eta_s,
            "gpu_name": "Apple Silicon MLX",
        }}
        if lr_raw:
            ev_fields["learning_rate"] = float(lr_raw)
        if mem_raw:
            ev_fields["vram_used_gb"] = round(float(mem_raw), 2)
        ev_fields.update(_sample_mac_hw())
        if mem_raw:
            ev_fields["vram_used_gb"] = round(float(mem_raw), 2)
        emit("train_step", **ev_fields)

    returncode = proc.wait()
    if returncode != 0:
        detail = " | ".join(tail_lines[-6:])
        raise RuntimeError(f"mlx_lm lora exited with code {{returncode}}: {{detail}}")

    meta_path = adapter_dir / "dataforge_adapter_meta.json"
    meta_path.write_text(
        json.dumps(
            {{
                "backend": "local_mlx",
                "adapter_format": "mlx_lora",
                "base_model": CONFIG["base_model"],
                "lora_r": lora_r,
            }},
            indent=2,
        ),
        encoding="utf-8",
    )
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    final_loss = loss_history[-1]["loss"] if loss_history else 0.0
    summary_path = out_dir / "training_summary.json"
    summary = {{
        "output_name": CONFIG["output_name"],
        "base_model": CONFIG["base_model"],
        "backend": "local_mlx",
        "train_rows": train_count,
        "epochs": epochs,
        "lora_r": lora_r,
        "train_loss": final_loss,
        "loss_history": loss_history,
        "adapter_dir": str(adapter_dir),
        "adapter_zip_path": str(adapter_zip),
        "adapter_zip_bytes": int(adapter_zip.stat().st_size),
        "summary_path": str(summary_path),
    }}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    emit("training_completed", **summary)


if __name__ == "__main__":
    main()
'''


def render_mlx_adapter_compare_script(
    *,
    base_model: str,
    adapter_zip_path: str,
    prompt: str,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 192,
    model_revision: str = "",
) -> str:
    """Render Apple Silicon MLX Base vs LoRA adapter A/B comparison script."""
    require_text(base_model, "base_model", max_chars=256)
    require_text(adapter_zip_path, "adapter_zip_path", max_chars=2048)
    if is_seq2seq_translation_model(base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX adapter compare supports CausalLM architectures only.",
        )
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    eval_prompts = normalize_prompt_batch(prompt, prompts)
    tokens = int(max_new_tokens)
    if tokens < 16 or tokens > 1024:
        raise StudioError("DF618", "max_new_tokens must be between 16 and 1024")
    adapter_zip_name = Path(adapter_zip_path).name

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "adapter_zip_name": adapter_zip_name,
            "prompt": eval_prompts[0],
            "prompts": eval_prompts,
            "max_new_tokens": tokens,
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Apple Silicon MLX Base vs LoRA Adapter)."""
from __future__ import annotations

import gc

{prelude}


{helpers}


{extract_helper}


def _format_mlx_prompt(tokenizer, raw_prompt: str) -> str:
    messages = [{{"role": "user", "content": raw_prompt}}]
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    return f"Prompt:\\n{{raw_prompt}}\\nResponse:"


def _generate_mlx(mlx_lm_mod, model, tokenizer, formatted_prompt: str, max_tokens: int) -> str:
    try:
        out = mlx_lm_mod.generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=int(max_tokens),
            verbose=False,
        )
    except TypeError:
        out = mlx_lm_mod.generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=int(max_tokens),
        )
    return str(out or "").strip()


def main() -> None:
    ensure_dependencies()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])
    import mlx.core as mx
    import mlx_lm

    adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    emit(
        "loading_model",
        base_model=CONFIG["base_model"],
        device="mlx",
        prompt_count=len(eval_prompts),
    )
    model_ref = _resolve_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))

    base_model, base_tok = mlx_lm.load(
        model_ref,
        tokenizer_config={{"trust_remote_code": False}},
    )
    formatted_base = [_format_mlx_prompt(base_tok, item) for item in eval_prompts]
    base_outputs = [
        _generate_mlx(mlx_lm, base_model, base_tok, prompt_str, CONFIG["max_new_tokens"])
        for prompt_str in formatted_base
    ]

    del base_model
    gc.collect()
    clear_cache = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if callable(clear_cache):
        clear_cache()

    ft_model, ft_tok = mlx_lm.load(
        model_ref,
        adapter_path=str(adapter_dir),
        tokenizer_config={{"trust_remote_code": False}},
    )
    formatted_ft = [_format_mlx_prompt(ft_tok, item) for item in eval_prompts]
    ft_outputs = [
        _generate_mlx(mlx_lm, ft_model, ft_tok, prompt_str, CONFIG["max_new_tokens"])
        for prompt_str in formatted_ft
    ]

    batch_results = [
        {{
            "index": idx,
            "prompt": p_item,
            "base_output": b_out,
            "finetuned_output": f_out,
            "changed": b_out.strip() != f_out.strip(),
        }}
        for idx, (p_item, b_out, f_out) in enumerate(zip(eval_prompts, base_outputs, ft_outputs))
    ]
    result = {{
        "prompt": eval_prompts[0],
        "base_output": base_outputs[0],
        "finetuned_output": ft_outputs[0],
        "prompt_count": len(batch_results),
        "changed_count": sum(1 for item in batch_results if item["changed"]),
        "batch_results": batch_results,
    }}
    Path("adapter_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit("adapter_comparison_completed", **result)


if __name__ == "__main__":
    main()
'''


def render_mlx_export_script(
    *,
    base_model: str,
    export_format: ExportFormat = "mlx_4bit",
    adapter_zip_name: str | None = None,
    output_name: str = "dataforge_model",
    model_revision: str = "",
) -> str:
    """Render Apple Silicon MLX adapter-fuse and 4-bit/8-bit quantization export script."""
    require_text(base_model, "base_model", max_chars=256)
    if is_seq2seq_translation_model(base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX export supports CausalLM architectures only.",
        )
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    if export_format not in {"mlx_4bit", "mlx_8bit", "hf_merged"}:
        raise StudioError(
            "DF618",
            "Apple Silicon MLX export supports mlx_4bit, mlx_8bit, or hf_merged.",
        )
    adapter_file = Path(adapter_zip_name).name if adapter_zip_name and adapter_zip_name.strip() else None
    slug = _safe_slug(output_name)
    q_bits = _MLX_QUANT_BITS.get(export_format)
    hint = _mlx_run_hint(export_format, slug)

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "export_format": export_format,
            "q_bits": q_bits,
            "adapter_zip_name": adapter_file,
            "slug": slug,
            "local_run_hint": hint,
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Apple Silicon MLX Exporter & Quantizer."""
from __future__ import annotations

{prelude}


{helpers}


{extract_helper}


def main() -> None:
    ensure_dependencies()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])

    slug = CONFIG["slug"]
    exports_dir = Path("dataforge_exports")
    exports_dir.mkdir(parents=True, exist_ok=True)
    emit(
        "export_started",
        base_model=CONFIG["base_model"],
        export_format=CONFIG["export_format"],
        output_name=slug,
        device="mlx",
    )

    model_ref = _resolve_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))
    source_ref = model_ref
    fused_dir = exports_dir / f"{{slug}}_merged_hf"
    if fused_dir.exists():
        shutil.rmtree(fused_dir)

    if CONFIG.get("adapter_zip_name"):
        adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
        fuse_args = [
            "--model",
            model_ref,
            "--adapter-path",
            str(adapter_dir),
            "--save-path",
            str(fused_dir),
        ]
        if CONFIG["export_format"] == "hf_merged":
            fuse_args.append("--de-quantize")
        res_fuse = subprocess.run(
            _mlx_lm_cmd("fuse", *fuse_args),
            capture_output=True,
            text=True,
            check=False,
        )
        if res_fuse.returncode != 0:
            detail = (res_fuse.stderr or res_fuse.stdout or "").strip()[-400:]
            raise RuntimeError(f"mlx_lm fuse failed (code {{res_fuse.returncode}}): {{detail}}")
        emit("adapter_fused", export_format=CONFIG["export_format"], path=str(fused_dir))
        source_ref = str(fused_dir)

    q_bits = CONFIG.get("q_bits")
    if q_bits:
        final_dir = exports_dir / f"{{slug}}_mlx_{{q_bits}}bit"
        if final_dir.exists():
            shutil.rmtree(final_dir)
        convert_args = [
            "--hf-path",
            source_ref,
            "--mlx-path",
            str(final_dir),
            "-q",
            "--q-bits",
            str(int(q_bits)),
            "--q-group-size",
            "64",
        ]
        res_conv = subprocess.run(
            _mlx_lm_cmd("convert", *convert_args),
            capture_output=True,
            text=True,
            check=False,
        )
        if res_conv.returncode != 0:
            detail = (res_conv.stderr or res_conv.stdout or "").strip()[-400:]
            raise RuntimeError(f"mlx_lm convert failed (code {{res_conv.returncode}}): {{detail}}")
        emit(
            "model_quantized",
            export_format=CONFIG["export_format"],
            q_bits=int(q_bits),
            path=str(final_dir),
        )
    else:
        final_dir = fused_dir
        if not final_dir.exists():
            res_copy = subprocess.run(
                _mlx_lm_cmd("convert", "--hf-path", source_ref, "--mlx-path", str(final_dir)),
                capture_output=True,
                text=True,
                check=False,
            )
            if res_copy.returncode != 0:
                detail = (res_copy.stderr or res_copy.stdout or "").strip()[-400:]
                raise RuntimeError(f"mlx_lm convert failed (code {{res_copy.returncode}}): {{detail}}")

    dir_bytes = sum(item.stat().st_size for item in final_dir.rglob("*") if item.is_file())
    emit(
        "model_exported",
        export_format=CONFIG["export_format"],
        artifact_path=str(final_dir),
        size_bytes=int(dir_bytes),
        is_directory=True,
        local_run_hint=CONFIG["local_run_hint"],
    )


if __name__ == "__main__":
    main()
'''
