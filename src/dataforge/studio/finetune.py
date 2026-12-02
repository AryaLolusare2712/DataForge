"""Unsloth LoRA fine-tune script and 1-click Colab notebook generator.

Strictly uses Apache-2.0 unsloth core + standard HF/PyTorch dependencies on remote
Colab runtimes. Never embeds or invokes AGPL unsloth-studio packages.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import (
    BakeMode,
    ExportFormat,
    StudioError,
    atomic_write_text,
    normalize_prompt_batch,
    require_text,
)

_SEQ2SEQ_MODEL_MARKERS: tuple[str, ...] = (
    "nllb",
    "m2m100",
    "mbart",
    "opus-mt",
    "helsinki-nlp/",
    "mt5",
)
_UNSLOTH_PACKAGES: tuple[str, ...] = (
    "unsloth",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
)
_SEQ2SEQ_PACKAGES: tuple[str, ...] = (
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "sentencepiece",
    "safetensors",
)
_LOCAL_CAUSAL_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
)
_LOCAL_SEQ2SEQ_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "safetensors",
)


def is_seq2seq_translation_model(base_model: str) -> bool:
    """Return True when `base_model` identifies a Seq2Seq translation architecture."""
    lowered = base_model.strip().lower()
    return any(marker in lowered for marker in _SEQ2SEQ_MODEL_MARKERS)


@dataclass(frozen=True)
class FinetuneJobConfig:
    """Bounded configuration for an Unsloth LoRA or Seq2Seq translation job (Colab or local)."""

    base_model: str
    sft_jsonl_path: str
    output_name: str
    epochs: int = 1
    lora_r: int = 16
    lora_alpha: int = 16
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    batch_size: int = 2
    runtime_spec: str = "gpu_t4"
    vaccine_vector_path: str | None = None
    src_lang: str = "jpn_Jpan"
    tgt_lang: str = "vie_Latn"
    lisa_layers: int = 0

    def __post_init__(self) -> None:
        require_text(self.base_model, "base_model", max_chars=256)
        require_text(self.sft_jsonl_path, "sft_jsonl_path", max_chars=2048)
        require_text(self.output_name, "output_name", max_chars=128)
        require_text(self.src_lang, "src_lang", max_chars=64)
        require_text(self.tgt_lang, "tgt_lang", max_chars=64)
        if self.epochs < 1 or self.epochs > 20:
            raise StudioError("DF618", "epochs must be between 1 and 20")
        if self.lora_r not in {4, 8, 16, 32, 64, 128}:
            raise StudioError("DF618", "lora_r must be one of 4, 8, 16, 32, 64, 128")
        if not 1e-6 <= self.learning_rate <= 1e-2:
            raise StudioError("DF618", "learning_rate out of safe range (1e-6..1e-2)")
        if isinstance(self.lisa_layers, bool) or self.lisa_layers < 0 or self.lisa_layers > 64:
            raise StudioError("DF618", "lisa_layers must be between 0 and 64")


def build_ipynb_notebook(title: str, cells: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Build a valid nbformat 4.5 Jupyter notebook dict from (cell_type, source) tuples."""
    formatted_cells: list[dict[str, Any]] = []
    for cell_type, source in cells:
        lines = source.splitlines(keepends=True)
        if cell_type == "markdown":
            formatted_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            formatted_cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": lines,
                }
            )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": title, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": formatted_cells,
    }


def _render_colab_runtime_prelude(
    cfg_json: str,
    *,
    required_packages: Sequence[str] = _UNSLOTH_PACKAGES,
    auto_install: bool = True,
) -> str:
    """Shared CONFIG/emit/ensure_dependencies prelude for Colab or local execution scripts."""
    pkgs_literal = tuple(required_packages)
    return f'''import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONFIG = json.loads({cfg_json!r})
AUTO_INSTALL = {bool(auto_install)!r}


def emit(stage: str, **fields: object) -> None:
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": stage, **fields}}, ensure_ascii=False), flush=True)


def _prune_incompatible_torchao() -> None:
    try:
        torchao_ver = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    parts: list[int] = []
    for raw_part in torchao_ver.strip().split(".")[:3]:
        digits = ""
        for ch in raw_part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        return
    while len(parts) < 3:
        parts.append(0)
    if tuple(parts[:3]) < (0, 16, 0):
        # Colab images may preinstall torchao 0.10.x, which causes peft/transformers import checks to abort.
        emit("removing_incompatible_torchao", version=torchao_ver)
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
            check=False,
        )
        importlib.invalidate_caches()


def ensure_dependencies() -> None:
    required = {pkgs_literal!r}
    if AUTO_INSTALL:
        _prune_incompatible_torchao()
    missing = [mod for mod in required if importlib.util.find_spec(mod) is None]
    if missing:
        if not AUTO_INSTALL:
            emit("missing_dependencies", packages=missing)
            raise RuntimeError(
                "Missing required local Python ML packages: "
                + ", ".join(missing)
                + ". Install them in your configured local Python environment first."
            )
        emit("installing_dependencies", packages=missing)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-input",
                "--progress-bar",
                "off",
                *missing,
            ],
            check=True,
        )
        importlib.invalidate_caches()
        emit("dependencies_ready", packages=list(required))'''


def _render_seq2seq_helpers() -> str:
    return '''def extract_source_text(raw: str) -> str:
    text = raw.strip()
    if text.endswith("\\n\\nResponse:"):
        text = text[: -len("\\n\\nResponse:")].strip()
    elif text.endswith("\\nResponse:"):
        text = text[: -len("\\nResponse:")].strip()
    if text.startswith("Instruction:\\n"):
        text = text[len("Instruction:\\n") :].strip()
    if "\\n" in text:
        head, tail = text.split("\\n", 1)
        head_l = head.strip().lower()
        if (head_l.startswith("dịch") or head_l.startswith("translate")) and head.strip().endswith((":", "：")):
            if tail.strip():
                text = tail.strip()
    return text


def resolve_forced_bos_id(tokenizer, tgt_lang: str) -> int | None:
    lang_map = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_map, dict) and tgt_lang in lang_map:
        return int(lang_map[tgt_lang])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        cand = tokenizer.convert_tokens_to_ids(tgt_lang)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if cand is not None and cand != unk_id and int(cand) >= 0:
            return int(cand)
    return None


def load_seq2seq_tokenizer(base_model_or_dir: str, src_lang: str, tgt_lang: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(base_model_or_dir, src_lang=src_lang, tgt_lang=tgt_lang)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(base_model_or_dir)
        if hasattr(tok, "src_lang"):
            tok.src_lang = src_lang
        if hasattr(tok, "tgt_lang"):
            tok.tgt_lang = tgt_lang
        return tok'''


def _render_extract_adapter_helper() -> str:
    return '''def extract_adapter_safe(zip_name: str, dest_dir: Path) -> Path:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_name, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, target.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
    if (dest_dir / "adapter_config.json").is_file():
        return dest_dir
    nested = list(dest_dir.rglob("adapter_config.json"))
    return nested[0].parent if nested else dest_dir'''


def _render_train_telemetry_callback() -> str:
    return '''def _build_telemetry_callback():
    import os
    import shutil
    import time
    from transformers import TrainerCallback

    def _sample_hw() -> dict[str, object]:
        hw: dict[str, object] = {}
        try:
            du = shutil.disk_usage("/")
            hw["disk_free_gb"] = round(du.free / (1024**3), 1)
            hw["disk_total_gb"] = round(du.total / (1024**3), 1)
        except Exception:
            pass
        try:
            if os.path.isfile("/proc/meminfo"):
                total_kb = avail_kb = 0
                with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            total_kb = int(line.split()[1])
                        elif line.startswith("MemAvailable:"):
                            avail_kb = int(line.split()[1])
                if total_kb > 0:
                    hw["ram_total_gb"] = round(total_kb / (1024**2), 2)
                    if avail_kb > 0:
                        hw["ram_used_gb"] = round(max(0, total_kb - avail_kb) / (1024**2), 2)
        except Exception:
            pass
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                free_b, total_b = _torch.cuda.mem_get_info()
                hw["vram_total_gb"] = round(total_b / (1024**3), 2)
                hw["vram_used_gb"] = round(max(0, total_b - free_b) / (1024**3), 2)
                hw["gpu_name"] = str(_torch.cuda.get_device_name(0))
            elif hasattr(_torch, "mps") and _torch.mps.is_available():
                if hasattr(_torch.mps, "current_allocated_memory"):
                    hw["vram_used_gb"] = round(_torch.mps.current_allocated_memory() / (1024**3), 2)
                hw["gpu_name"] = "Apple MPS"
        except Exception:
            pass
        return hw

    class _DataForgeTelemetryCallback(TrainerCallback):
        def __init__(self):
            super().__init__()
            self._started_at = None

        def on_train_begin(self, args, state, control, **kwargs):
            self._started_at = time.monotonic()
            total_steps = int(getattr(state, "max_steps", 0) or 0)
            fields: dict[str, object] = {}
            if total_steps > 0:
                fields["total_steps"] = total_steps
            fields.update(_sample_hw())
            emit("train_begin", **fields)
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if isinstance(logs, dict):
                loss_raw = logs.get("loss")
                if isinstance(loss_raw, (int, float)):
                    step = int(getattr(state, "global_step", 0) or 0)
                    total_steps = int(getattr(state, "max_steps", 0) or 0)
                    fields: dict[str, object] = {
                        "step": step,
                        "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 3),
                        "loss": round(float(loss_raw), 4),
                    }
                    if total_steps > 0:
                        fields["total_steps"] = total_steps
                    lr_raw = logs.get("learning_rate")
                    if isinstance(lr_raw, (int, float)):
                        fields["learning_rate"] = round(float(lr_raw), 8)
                    gn_raw = logs.get("grad_norm")
                    if isinstance(gn_raw, (int, float)):
                        fields["grad_norm"] = round(float(gn_raw), 4)
                    if self._started_at is not None and step > 0:
                        elapsed_s = max(0.001, time.monotonic() - self._started_at)
                        sps = step / elapsed_s
                        fields["elapsed_s"] = round(elapsed_s, 1)
                        fields["steps_per_sec"] = round(sps, 2)
                        if total_steps > step and sps > 0:
                            fields["eta_s"] = round((total_steps - step) / sps, 1)
                    fields.update(_sample_hw())
                    emit("train_step", **fields)
            return control

    return _DataForgeTelemetryCallback()'''


def _render_layer_and_dtype_helpers() -> str:
    return '''def _resolve_layers(model):
    candidates = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.extend([getattr(base_model, "model", None), base_model])
    for root in (
        *candidates,
        getattr(model, "model", None),
        getattr(model, "transformer", None),
        getattr(model, "gpt_neox", None),
    ):
        if root is None:
            continue
        for attr in ("layers", "h"):
            cand = getattr(root, attr, None)
            if cand is not None and len(cand) > 0:
                return cand
    raise ValueError("Unsupported CausalLM architecture: no transformer layers found")


def _select_device(torch_mod) -> str:
    pref = str(os.environ.get("DATAFORGE_LOCAL_DEVICE") or "auto").strip().lower()
    cuda_ok = bool(torch_mod.cuda.is_available())
    mps_mod = getattr(getattr(torch_mod, "backends", None), "mps", None)
    mps_ok = bool(mps_mod is not None and callable(getattr(mps_mod, "is_available", None)) and mps_mod.is_available())
    if pref == "cuda" and cuda_ok:
        return "cuda"
    if pref == "mps" and mps_ok:
        return "mps"
    if pref == "cpu":
        return "cpu"
    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"


def _select_torch_dtype(torch_mod, device: str | None = None):
    dev = device or _select_device(torch_mod)
    if dev == "cuda":
        if torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        return torch_mod.float16
    if dev == "mps":
        return torch_mod.float16
    return torch_mod.float32'''


def _render_lisa_callback_helper() -> str:
    return '''def _build_lisa_callback(model, active_layers: int):
    import random
    import re
    from transformers import TrainerCallback

    layer_re = re.compile(r"\\.(?:layers|h|blocks)\\.(\\d+)\\.")
    buckets: dict[int, list[object]] = {}
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        match = layer_re.search(name)
        if match is not None:
            buckets.setdefault(int(match.group(1)), []).append(param)
    sorted_ids = sorted(buckets)
    keep = max(1, min(int(active_layers), len(sorted_ids))) if sorted_ids else 0

    def _activate(step_val: int) -> None:
        if keep <= 0 or keep >= len(sorted_ids):
            return
        rng = random.Random(42 + int(step_val))
        chosen = set(rng.sample(sorted_ids, keep))
        for lid, params in buckets.items():
            req = lid in chosen
            for p in params:
                p.requires_grad = req
                if not req:
                    p.grad = None
        emit("lisa_active_layers", step=int(step_val), layers=sorted(chosen), total_layers=len(sorted_ids))

    class _LisaLayerCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            _activate(0)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            step = int(getattr(state, "global_step", 0) or 0)
            if step > 0 and step % 20 == 0:
                _activate(step)
            return control

    return _LisaLayerCallback()'''


def _render_seq2seq_training_script(
    config: FinetuneJobConfig,
    *,
    dataset_path: str,
    execution_mode: str = "colab_api",
) -> str:
    is_local = execution_mode == "local"
    req_pkgs = _LOCAL_SEQ2SEQ_PACKAGES if is_local else _SEQ2SEQ_PACKAGES
    cfg_json = json.dumps(
        {
            "base_model": config.base_model,
            "dataset_path": dataset_path,
            "output_name": config.output_name,
            "epochs": config.epochs,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "learning_rate": config.learning_rate,
            "max_seq_length": min(512, config.max_seq_length),
            "batch_size": max(4, config.batch_size),
            "src_lang": config.src_lang,
            "tgt_lang": config.tgt_lang,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=req_pkgs,
        auto_install=(not is_local),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    seq2seq_helpers = _render_seq2seq_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Seq2Seq Translation LoRA)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{seq2seq_helpers}


{telemetry_helper}


def load_translation_pairs(path: str) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            raw_src = str(row.get("source") or row.get("ja") or row.get("input") or row.get("instruction") or "")
            raw_tgt = str(row.get("target") or row.get("vi") or row.get("output") or "")
            if (not raw_src or not raw_tgt) and isinstance(row.get("messages"), list):
                msgs = row["messages"]
                if not raw_src and len(msgs) >= 1 and isinstance(msgs[0], dict):
                    raw_src = str(msgs[0].get("content") or "")
                if not raw_tgt and len(msgs) >= 2 and isinstance(msgs[-1], dict):
                    raw_tgt = str(msgs[-1].get("content") or "")
            src_text = extract_source_text(raw_src)
            tgt_text = raw_tgt.strip()
            if src_text and tgt_text:
                pairs.append({{"source": src_text, "target": tgt_text}})
    return pairs


def main() -> None:
    ensure_dependencies()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    device = _select_device(torch)
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device, architecture="seq2seq")
    tokenizer = load_seq2seq_tokenizer(CONFIG["base_model"], CONFIG["src_lang"], CONFIG["tgt_lang"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base_model"]).to(device)
    forced_bos_id = resolve_forced_bos_id(tokenizer, CONFIG["tgt_lang"])
    if forced_bos_id is not None and hasattr(model, "config"):
        model.config.forced_bos_token_id = forced_bos_id

    available_linear = [
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    ]
    preferred = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    target_modules = [m for m in preferred if m in available_linear] or sorted(set(available_linear) - {{"lm_head", "shared"}})

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=int(CONFIG["lora_r"]),
        lora_alpha=int(CONFIG["lora_alpha"]),
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    pairs = load_translation_pairs(CONFIG["dataset_path"])
    if not pairs:
        raise RuntimeError("No valid source/target translation pairs found for Seq2Seq training")
    raw_ds = Dataset.from_list(pairs)
    max_len = int(CONFIG["max_seq_length"])

    def tokenize_batch(batch):
        try:
            model_inputs = tokenizer(
                batch["source"],
                text_target=batch["target"],
                max_length=max_len,
                truncation=True,
            )
        except TypeError:
            model_inputs = tokenizer(batch["source"], max_length=max_len, truncation=True)
            with tokenizer.as_target_tokenizer():
                labels = tokenizer(batch["target"], max_length=max_len, truncation=True)
            model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tok_ds = raw_ds.map(tokenize_batch, batched=True, remove_columns=["source", "target"])
    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    args_sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    train_kwargs = {{
        "output_dir": str(out_dir / "checkpoints"),
        "per_device_train_batch_size": int(CONFIG["batch_size"]),
        "gradient_accumulation_steps": 2,
        "num_train_epochs": int(CONFIG["epochs"]),
        "learning_rate": float(CONFIG["learning_rate"]),
        "fp16": bool(device == "cuda" and not torch.cuda.is_bf16_supported()),
        "bf16": bool(device == "cuda" and torch.cuda.is_bf16_supported()),
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
    }}
    if "dataloader_pin_memory" in args_sig and device != "cuda":
        train_kwargs["dataloader_pin_memory"] = False
    if "use_cpu" in args_sig and device == "cpu":
        train_kwargs["use_cpu"] = True
    if "predict_with_generate" in args_sig:
        train_kwargs["predict_with_generate"] = False
    training_args = Seq2SeqTrainingArguments(**train_kwargs)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100)
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs = {{
        "model": model,
        "args": training_args,
        "train_dataset": tok_ds,
        "data_collator": collator,
    }}
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    telemetry_cb = _build_telemetry_callback()
    if "callbacks" in trainer_sig:
        trainer_kwargs["callbacks"] = [telemetry_cb]

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    if "callbacks" not in trainer_sig and hasattr(trainer, "add_callback"):
        trainer.add_callback(telemetry_cb)
    emit("training_started", epochs=CONFIG["epochs"], lora_r=CONFIG["lora_r"], pair_count=len(pairs), architecture="seq2seq")
    train_result = trainer.train()
    emit("training_finished", metrics=getattr(train_result, "metrics", {{}}))

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    loss_val = getattr(train_result, "training_loss", None)
    if loss_val is None:
        loss_val = getattr(train_result, "metrics", {{}}).get("train_loss")
    emit(
        "training_completed",
        output_name=CONFIG["output_name"],
        base_model=CONFIG["base_model"],
        architecture="seq2seq",
        epochs=CONFIG["epochs"],
        lora_r=CONFIG["lora_r"],
        train_loss=float(loss_val) if loss_val is not None else None,
        adapter_dir=str(adapter_dir),
        adapter_zip_path=str(adapter_zip),
        adapter_zip_bytes=int(adapter_zip.stat().st_size),
    )


if __name__ == "__main__":
    main()
'''


def render_unsloth_training_script(
    config: FinetuneJobConfig,
    *,
    remote_dataset_path: str | None = None,
    execution_mode: str = "colab_api",
) -> str:
    """Render an ast-valid Python training script (Unsloth/PEFT CausalLM or Seq2Seq translation)."""
    dataset_path = remote_dataset_path or Path(config.sft_jsonl_path).name
    if is_seq2seq_translation_model(config.base_model):
        return _render_seq2seq_training_script(
            config,
            dataset_path=dataset_path,
            execution_mode=execution_mode,
        )
    is_local = execution_mode == "local"
    vaccine_path = Path(config.vaccine_vector_path).name if config.vaccine_vector_path else ""
    cfg_json = json.dumps(
        {
            "base_model": config.base_model,
            "dataset_path": dataset_path,
            "output_name": config.output_name,
            "epochs": config.epochs,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "learning_rate": config.learning_rate,
            "max_seq_length": config.max_seq_length,
            "batch_size": config.batch_size,
            "vaccine_vector_path": vaccine_path or None,
            "lisa_layers": int(config.lisa_layers),
        },
        indent=2,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_LOCAL_CAUSAL_PACKAGES if is_local else _UNSLOTH_PACKAGES,
        auto_install=(not is_local),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    lisa_helper = _render_lisa_callback_helper()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apache-2.0 unsloth core)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{telemetry_helper}


{lisa_helper}


def load_sft_records(path: str) -> list[dict[str, object]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ensure_dependencies()
    import torch
    import trl
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model

    device = _select_device(torch)
    has_unsloth = device == "cuda" and importlib.util.find_spec("unsloth") is not None
    used_4bit = False
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device)

    if has_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["base_model"],
            max_seq_length=CONFIG["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=CONFIG["lora_r"],
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=CONFIG["lora_alpha"],
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
        )
        used_4bit = True
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        lower_name = CONFIG["base_model"].lower()
        if device != "cuda" and ("bnb-4bit" in lower_name or "unsloth-bnb" in lower_name):
            raise RuntimeError(
                "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID (e.g., Qwen/Qwen3-0.6B or Qwen/Qwen2.5-3B-Instruct)."
            )
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        load_kwargs = {{"torch_dtype": _select_torch_dtype(torch, device)}}
        if device == "cuda" and importlib.util.find_spec("bitsandbytes") is not None:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=_select_torch_dtype(torch, device),
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
            used_4bit = True
            model = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"], **load_kwargs)
            model = prepare_model_for_kbit_training(model)
        else:
            model = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"], **load_kwargs)
            model = model.to(device)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        available_linear = [
            name.rsplit(".", 1)[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        ]
        preferred = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        target_modules = [m for m in preferred if m in available_linear] or sorted(set(available_linear) - {{"lm_head"}})
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(CONFIG["lora_r"]),
            lora_alpha=int(CONFIG["lora_alpha"]),
            lora_dropout=0,
            bias="none",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)

    from transformers import TrainingArguments
    from trl import SFTTrainer

    vaccine_handle = None
    vaccine_path = CONFIG.get("vaccine_vector_path")
    if vaccine_path and Path(vaccine_path).is_file():
        vec_meta = json.loads(Path(vaccine_path).read_text(encoding="utf-8"))
        direction = torch.tensor(vec_meta["vector"], dtype=torch.float32)
        direction = direction / (direction.norm() + 1e-8)
        layer_idx = int(vec_meta["target_layers"][0])
        layers = _resolve_layers(model)
        if 0 <= layer_idx < len(layers):
            def _vaccine_hook(_module, _inp, output):
                hidden = output[0] if isinstance(output, tuple) else output
                d = direction.to(device=hidden.device, dtype=hidden.dtype)
                proj = (hidden @ d).unsqueeze(-1) * d
                cleaned = hidden - 0.15 * proj
                return (cleaned, *output[1:]) if isinstance(output, tuple) else cleaned

            vaccine_handle = layers[layer_idx].register_forward_hook(_vaccine_hook)
            emit("vaccine_attached", layer_index=layer_idx, trait=vec_meta.get("trait"))

    rows = load_sft_records(CONFIG["dataset_path"])
    texts = []
    for row in rows:
        if "messages" in row and getattr(tokenizer, "chat_template", None):
            try:
                rendered = tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=False
                )
            texts.append(rendered)
        elif "messages" in row:
            texts.append(
                "\\n".join(
                    f"{{m.get('role', 'user')}}: {{m.get('content', '')}}"
                    for m in row["messages"]
                    if isinstance(m, dict)
                )
            )
        else:
            texts.append(f"### Instruction:\\n{{row.get('instruction', '')}}\\n\\n### Response:\\n{{row.get('output', '')}}")
    dataset = Dataset.from_dict({{"text": texts}})
    emit("dataset_ready", record_count=len(dataset))

    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_sig = inspect.signature(SFTTrainer.__init__).parameters
    cuda_bf16 = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    batch_sz = max(1, int(CONFIG["batch_size"]))
    grad_accum = 1 if len(dataset) <= (batch_sz * 4) else (2 if len(dataset) <= (batch_sz * 16) else 4)
    eff_batch = batch_sz * grad_accum
    steps_per_epoch = max(1, (len(dataset) + eff_batch - 1) // eff_batch)
    total_steps = max(1, steps_per_epoch * max(1, int(CONFIG["epochs"])))
    warmup_steps = 0 if total_steps < 5 else min(5, total_steps // 5)
    common_args = {{
        "per_device_train_batch_size": batch_sz,
        "gradient_accumulation_steps": grad_accum,
        "warmup_steps": warmup_steps,
        "num_train_epochs": CONFIG["epochs"],
        "learning_rate": CONFIG["learning_rate"],
        "fp16": bool(device == "cuda" and not cuda_bf16),
        "bf16": cuda_bf16,
        "optim": "paged_adamw_8bit" if used_4bit else "adamw_torch",
        "logging_steps": 1,
        "output_dir": str(out_dir / "checkpoints"),
        "report_to": "none",
    }}
    if device != "cuda":
        common_args["dataloader_pin_memory"] = False
    if hasattr(trl, "SFTConfig") and "args" in sft_sig:
        cfg_sig = inspect.signature(trl.SFTConfig.__init__).parameters
        if device == "cpu" and ("use_cpu" in cfg_sig or "use_cpu" in ta_sig):
            common_args["use_cpu"] = True
        if "dataset_text_field" in cfg_sig:
            common_args["dataset_text_field"] = "text"
        if "max_seq_length" in cfg_sig:
            common_args["max_seq_length"] = CONFIG["max_seq_length"]
        elif "max_length" in cfg_sig:
            common_args["max_length"] = CONFIG["max_seq_length"]
        training_args = trl.SFTConfig(**common_args)
    else:
        if device == "cpu" and "use_cpu" in ta_sig:
            common_args["use_cpu"] = True
        training_args = TrainingArguments(**common_args)

    trainer_kwargs = {{"model": model, "train_dataset": dataset, "args": training_args}}
    if "processing_class" in sft_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sft_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in sft_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in sft_sig:
        trainer_kwargs["max_seq_length"] = CONFIG["max_seq_length"]
    callbacks = [_build_telemetry_callback()]
    lisa_k = int(CONFIG.get("lisa_layers") or 0)
    if lisa_k > 0:
        callbacks.append(_build_lisa_callback(model, lisa_k))
    if "callbacks" in sft_sig:
        trainer_kwargs["callbacks"] = callbacks

    trainer = SFTTrainer(**trainer_kwargs)
    if "callbacks" not in sft_sig and hasattr(trainer, "add_callback"):
        for cb in callbacks:
            trainer.add_callback(cb)
    emit("training_started", epochs=CONFIG["epochs"], lora_r=CONFIG["lora_r"])
    stats = trainer.train()
    if vaccine_handle is not None:
        vaccine_handle.remove()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    loss_history = [
        {{"step": int(entry["step"]), "loss": round(float(entry["loss"]), 4)}}
        for entry in getattr(trainer.state, "log_history", [])
        if isinstance(entry, dict) and "loss" in entry and "step" in entry
    ]
    summary_path = out_dir / "training_summary.json"
    summary = {{
        "output_name": CONFIG["output_name"],
        "base_model": CONFIG["base_model"],
        "train_rows": len(dataset),
        "epochs": CONFIG["epochs"],
        "lora_r": CONFIG["lora_r"],
        "train_loss": round(float(getattr(stats, "training_loss", 0.0)), 4),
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


def write_unsloth_notebook(config: FinetuneJobConfig, destination: str | Path) -> Path:
    """Write a self-contained 1-click Google Colab .ipynb for Unsloth LoRA fine-tuning."""
    dest = Path(destination)
    dataset_name = Path(config.sft_jsonl_path).name
    script_text = render_unsloth_training_script(config, remote_dataset_path=dataset_name)
    is_seq2seq = is_seq2seq_translation_model(config.base_model)
    pip_pkgs = " ".join(_SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"))
    runtime_note = (
        "HuggingFace `transformers` + `peft` Seq2Seq LoRA runtime."
        if is_seq2seq
        else "Apache-2.0 `unsloth` core runtime only."
    )
    cells = [
        (
            "markdown",
            (
                f"# Data-Forge Studio: LoRA Fine-tune (`{config.output_name}`)\n\n"
                f"- **Base model:** `{config.base_model}`\n"
                f"- **SFT dataset file:** `{dataset_name}`\n"
                f"- **License boundary:** {runtime_note}"
            ),
        ),
        (
            "code",
            (
                "!nvidia-smi\n"
                f"%pip install -q {pip_pkgs}\n"
            ),
        ),
        (
            "code",
            (
                "from pathlib import Path\n"
                f"DATASET_FILE = Path({dataset_name!r})\n"
                "if not DATASET_FILE.exists():\n"
                "    from google.colab import files\n"
                "    uploaded = files.upload()\n"
                "    print('Uploaded:', list(uploaded))\n"
            ),
        ),
        ("code", script_text),
        (
            "code",
            (
                "import shutil\n"
                f"archive = shutil.make_archive({config.output_name!r}, 'zip', f'dataforge_outputs/{config.output_name}/adapter')\n"
                "print('Ready adapter archive:', archive)\n"
                "try:\n"
                "    from google.colab import files\n"
                "    files.download(archive)\n"
                "except Exception as exc:\n"
                "    print('Download skipped:', exc)\n"
            ),
        ),
    ]
    notebook = build_ipynb_notebook(f"DataForge_Unsloth_{config.output_name}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    return dest


def _render_seq2seq_adapter_compare_script(
    *,
    base_model: str,
    adapter_zip_name: str,
    prompts: Sequence[str],
    max_new_tokens: int,
    src_lang: str,
    tgt_lang: str,
    execution_mode: str = "colab_api",
) -> str:
    prompt_list = list(prompts)
    is_local = execution_mode == "local"
    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "adapter_zip_name": adapter_zip_name,
            "prompt": prompt_list[0],
            "prompts": prompt_list,
            "max_new_tokens": max_new_tokens,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_LOCAL_SEQ2SEQ_PACKAGES if is_local else _SEQ2SEQ_PACKAGES,
        auto_install=(not is_local),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    extract_helper = _render_extract_adapter_helper()
    seq2seq_helpers = _render_seq2seq_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Seq2Seq Base vs LoRA Adapter)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{extract_helper}


{seq2seq_helpers}


def generate_translation(model, tokenizer, source_text: str, max_tokens: int, forced_bos_id: int | None) -> str:
    import torch

    device = getattr(model, "device", _select_device(torch))
    inputs = tokenizer([source_text], return_tensors="pt", truncation=True, max_length=512).to(device)
    gen_kwargs = {{
        "max_new_tokens": max_tokens,
        "num_beams": 4,
        "do_sample": False,
    }}
    if forced_bos_id is not None:
        gen_kwargs["forced_bos_token_id"] = forced_bos_id
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def main() -> None:
    ensure_dependencies()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM

    adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    device_name = _select_device(torch)
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device_name, architecture="seq2seq", prompt_count=len(eval_prompts))
    device = torch.device(device_name)
    tokenizer = load_seq2seq_tokenizer(CONFIG["base_model"], CONFIG["src_lang"], CONFIG["tgt_lang"])
    forced_bos_id = resolve_forced_bos_id(tokenizer, CONFIG["tgt_lang"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base_model"]).to(device)
    model.eval()
    sources = [extract_source_text(item) for item in eval_prompts]
    base_outputs = [
        generate_translation(model, tokenizer, src_txt, CONFIG["max_new_tokens"], forced_bos_id)
        for src_txt in sources
    ]

    peft_model = PeftModel.from_pretrained(model, str(adapter_dir)).to(device)
    peft_model.eval()
    ft_outputs = [
        generate_translation(peft_model, tokenizer, src_txt, CONFIG["max_new_tokens"], forced_bos_id)
        for src_txt in sources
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


def render_adapter_compare_script(
    *,
    base_model: str,
    adapter_zip_path: str,
    prompt: str,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 192,
    src_lang: str = "jpn_Jpan",
    tgt_lang: str = "vie_Latn",
    execution_mode: str = "colab_api",
) -> str:
    """Render Colab or local script comparing base model vs trained LoRA adapter output."""
    require_text(base_model, "base_model", max_chars=256)
    require_text(adapter_zip_path, "adapter_zip_path", max_chars=2048)
    eval_prompts = normalize_prompt_batch(prompt, prompts)
    tokens = int(max_new_tokens)
    if tokens < 16 or tokens > 1024:
        raise StudioError("DF618", "max_new_tokens must be between 16 and 1024")
    adapter_zip_name = Path(adapter_zip_path).name
    is_local = execution_mode == "local"
    if is_seq2seq_translation_model(base_model):
        return _render_seq2seq_adapter_compare_script(
            base_model=base_model,
            adapter_zip_name=adapter_zip_name,
            prompts=eval_prompts,
            max_new_tokens=tokens,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            execution_mode=execution_mode,
        )
    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "adapter_zip_name": adapter_zip_name,
            "prompt": eval_prompts[0],
            "prompts": eval_prompts,
            "max_new_tokens": tokens,
        },
        indent=2,
        ensure_ascii=False,
    )
    local_pkgs = ("torch", "transformers", "peft", "accelerate", "safetensors")
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=local_pkgs if is_local else _UNSLOTH_PACKAGES,
        auto_install=(not is_local),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Base vs LoRA Adapter)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{extract_helper}


def format_eval_prompt(tokenizer, raw_prompt: str) -> str:
    messages = [{{"role": "user", "content": raw_prompt}}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                return raw_prompt
        except Exception:
            return raw_prompt
    return raw_prompt


def generate_text(model, tokenizer, formatted_prompt: str, max_tokens: int) -> str:
    import torch

    device = getattr(model, "device", _select_device(torch))
    inputs = tokenizer([formatted_prompt], return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    ensure_dependencies()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    device = _select_device(torch)
    has_unsloth = device == "cuda" and importlib.util.find_spec("unsloth") is not None
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device, prompt_count=len(eval_prompts))
    if has_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["base_model"],
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        formatted_list = [format_eval_prompt(tokenizer, p_item) for p_item in eval_prompts]
        base_outputs = [generate_text(model, tokenizer, fmt_p, CONFIG["max_new_tokens"]) for fmt_p in formatted_list]
        try:
            peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
            try:
                FastLanguageModel.for_inference(peft_model)
            except Exception:
                pass
            ft_outputs = [
                generate_text(peft_model, tokenizer, fmt_p, CONFIG["max_new_tokens"])
                for fmt_p in formatted_list
            ]
        except Exception:
            del model
            torch.cuda.empty_cache()
            peft_model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(adapter_dir),
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(peft_model)
            formatted_ft = [format_eval_prompt(tokenizer, p_item) for p_item in eval_prompts]
            ft_outputs = [
                generate_text(peft_model, tokenizer, fmt_p, CONFIG["max_new_tokens"])
                for fmt_p in formatted_ft
            ]
    else:
        lower_name = CONFIG["base_model"].lower()
        if device != "cuda" and ("bnb-4bit" in lower_name or "unsloth-bnb" in lower_name):
            raise RuntimeError(
                "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID."
            )
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            CONFIG["base_model"],
            torch_dtype=_select_torch_dtype(torch, device),
        ).to(device)
        model.eval()
        formatted_list = [format_eval_prompt(tokenizer, p_item) for p_item in eval_prompts]
        base_outputs = [generate_text(model, tokenizer, fmt_p, CONFIG["max_new_tokens"]) for fmt_p in formatted_list]
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir)).to(device)
        peft_model.eval()
        ft_outputs = [
            generate_text(peft_model, tokenizer, fmt_p, CONFIG["max_new_tokens"])
            for fmt_p in formatted_list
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


def write_adapter_compare_notebook(
    *,
    base_model: str,
    adapter_zip_path: str,
    prompt: str,
    destination: str | Path,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 192,
) -> Path:
    """Write a self-contained 1-click Colab .ipynb comparing base vs LoRA adapter output."""
    dest = Path(destination)
    zip_name = Path(adapter_zip_path).name
    script_text = render_adapter_compare_script(
        base_model=base_model,
        adapter_zip_path=adapter_zip_path,
        prompt=prompt,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
    )
    is_seq2seq = is_seq2seq_translation_model(base_model)
    pip_pkgs = " ".join(_SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"))
    runtime_note = (
        "HuggingFace `transformers` + `peft` Seq2Seq LoRA runtime."
        if is_seq2seq
        else "Apache-2.0 `unsloth` + `peft` runtime only."
    )
    cells = [
        (
            "markdown",
            (
                f"# Data-Forge Eval Lab: Base vs LoRA Adapter (`{zip_name}`)\n\n"
                f"- **Base model:** `{base_model}`\n"
                f"- **Adapter archive:** `{zip_name}`\n"
                f"- **License boundary:** {runtime_note}"
            ),
        ),
        (
            "code",
            (
                "!nvidia-smi\n"
                f"%pip install -q {pip_pkgs}\n"
            ),
        ),
        (
            "code",
            (
                "from pathlib import Path\n"
                f"ADAPTER_ZIP = Path({zip_name!r})\n"
                "if not ADAPTER_ZIP.exists():\n"
                "    from google.colab import files\n"
                "    uploaded = files.upload()\n"
                "    print('Uploaded:', list(uploaded))\n"
            ),
        ),
        ("code", script_text),
    ]
    notebook = build_ipynb_notebook(f"DataForge_AdapterEval_{Path(zip_name).stem}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    return dest


_GGUF_QUANT_METHODS: dict[str, str] = {
    "gguf_q4_k_m": "q4_k_m",
    "gguf_q8_0": "q8_0",
    "gguf_f16": "f16",
}


def safe_export_slug(raw_name: str, *, fallback: str = "dataforge_model") -> str:
    """Normalize a user/run output name into a safe single-segment filesystem slug."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw_name or "").strip()).strip(".-")
    return (cleaned[:80] or fallback)


def default_local_run_hint(
    *,
    base_model: str,
    export_format: ExportFormat,
    output_name: str,
) -> str:
    """Return a concrete local inference setup command matching the exported model format."""
    slug = safe_export_slug(output_name)
    if export_format == "hf_merged":
        if is_seq2seq_translation_model(base_model):
            return f"ct2-transformers-converter --model ./{slug} --quantization int8 --output_dir ./{slug}_ct2"
        return f"mlx_lm.convert --hf-path ./{slug} -q --q-bits 4"
    return f"ollama create {slug} -f {slug}.Modelfile && ollama run {slug}"


def render_model_export_script(
    *,
    base_model: str,
    export_format: ExportFormat = "gguf_q4_k_m",
    adapter_zip_name: str | None = None,
    vector_json_name: str | None = None,
    bake_mode: BakeMode = "none",
    alpha: float = 1.0,
    output_name: str = "dataforge_model",
    execution_mode: str = "colab_api",
) -> str:
    """Render Colab or local script merging LoRA / baking steering into standalone HF or GGUF weights."""
    require_text(base_model, "base_model", max_chars=256)
    if export_format not in {"hf_merged", "gguf_q4_k_m", "gguf_q8_0", "gguf_f16"}:
        raise StudioError("DF618", f"Unsupported export_format: {export_format}")
    if bake_mode not in {"none", "orthogonalize", "bias_shift"}:
        raise StudioError("DF618", "bake_mode must be none, orthogonalize, or bias_shift")
    if isinstance(alpha, bool):
        raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or not -20.0 <= alpha_val <= 20.0:
        raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")

    adapter_file = Path(adapter_zip_name).name if adapter_zip_name and adapter_zip_name.strip() else None
    vector_file = Path(vector_json_name).name if vector_json_name and vector_json_name.strip() else None
    has_bake = bool(vector_file and bake_mode != "none")
    if bake_mode != "none" and not vector_file:
        raise StudioError("DF618", "vector_json_name is required when bake_mode is not none")
    if vector_file and bake_mode == "none":
        raise StudioError("DF618", "bake_mode must be orthogonalize or bias_shift when baking a vector")
    if not adapter_file and not has_bake:
        raise StudioError("DF618", "Provide adapter_zip_name and/or a steering vector with bake_mode")

    seq2seq = is_seq2seq_translation_model(base_model)
    if seq2seq and export_format != "hf_merged":
        raise StudioError(
            "DF618",
            "Seq2Seq translation models (NLLB/mBART) support hf_merged export only (no GGUF export)",
        )
    if seq2seq and bake_mode != "none":
        raise StudioError("DF618", "Steering weight baking requires a CausalLM base model")

    slug = safe_export_slug(output_name)
    hint = default_local_run_hint(base_model=base_model, export_format=export_format, output_name=slug)
    quant_method = _GGUF_QUANT_METHODS.get(export_format)
    lowered = base_model.lower()
    is_local = execution_mode == "local"
    if seq2seq:
        req_pkgs: tuple[str, ...] = (
            ("torch", "transformers", "peft", "accelerate", "safetensors")
            if is_local
            else ("transformers", "peft", "accelerate", "sentencepiece", "safetensors")
        )
    elif is_local:
        req_pkgs = ("torch", "transformers", "peft", "accelerate", "safetensors")
    elif export_format != "hf_merged":
        req_pkgs = ("unsloth", "peft", "accelerate", "safetensors")
    elif "bnb" in lowered or "4bit" in lowered:
        req_pkgs = ("transformers", "peft", "accelerate", "safetensors", "bitsandbytes")
    else:
        req_pkgs = ("transformers", "peft", "accelerate", "safetensors")

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "export_format": export_format,
            "quant_method": quant_method,
            "adapter_zip_name": adapter_file,
            "vector_json_name": vector_file,
            "bake_mode": bake_mode,
            "alpha": alpha_val,
            "slug": slug,
            "is_seq2seq": seq2seq,
            "local_run_hint": hint,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=req_pkgs,
        auto_install=(not is_local),
    )
    extract_helper = _render_extract_adapter_helper()
    layer_helpers = _render_layer_and_dtype_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Standalone Local Model Exporter."""
from __future__ import annotations

{prelude}


{extract_helper}


{layer_helpers}


def main() -> None:
    ensure_dependencies()
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    slug = CONFIG["slug"]
    device = _select_device(torch)
    exports_dir = Path("dataforge_exports")
    exports_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = exports_dir / f"{{slug}}_merged_hf"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)

    emit(
        "export_started",
        base_model=CONFIG["base_model"],
        export_format=CONFIG["export_format"],
        bake_mode=CONFIG["bake_mode"],
        output_name=slug,
        device=device,
    )

    if CONFIG["export_format"] != "hf_merged" and (
        device != "cuda" or importlib.util.find_spec("unsloth") is None
    ):
        raise RuntimeError(
            "GGUF conversion requires NVIDIA CUDA + 'unsloth'. Use export_format='hf_merged' on Apple MPS/CPU (then convert with mlx_lm or llama.cpp), or run on Google Colab."
        )

    if CONFIG["is_seq2seq"]:
        adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("export_adapter"))
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
        base = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base_model"])
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(stage_dir))
        tokenizer.save_pretrained(str(stage_dir))
        del merged, peft_model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        if device != "cuda" and ("bnb-4bit" in CONFIG["base_model"].lower() or "unsloth-bnb" in CONFIG["base_model"].lower()):
            raise RuntimeError(
                "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID."
            )
        if CONFIG.get("adapter_zip_name"):
            adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("export_adapter"))
            used_unsloth_merge = False
            if device == "cuda" and importlib.util.find_spec("unsloth") is not None:
                try:
                    from unsloth import FastLanguageModel

                    lower_base = CONFIG["base_model"].lower()
                    load_4bit = ("bnb" in lower_base) or ("4bit" in lower_base)
                    umodel, utok = FastLanguageModel.from_pretrained(
                        model_name=str(adapter_dir),
                        max_seq_length=2048,
                        dtype=None,
                        load_in_4bit=load_4bit,
                    )
                    umodel.save_pretrained_merged(str(stage_dir), utok, save_method="merged_16bit")
                    tokenizer = utok
                    used_unsloth_merge = True
                    del umodel
                except Exception:
                    used_unsloth_merge = False
            if not used_unsloth_merge:
                tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
                base = AutoModelForCausalLM.from_pretrained(
                    CONFIG["base_model"],
                    torch_dtype=_select_torch_dtype(torch, device),
                )
                peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
                merged = peft_model.merge_and_unload()
                merged.save_pretrained(str(stage_dir))
                tokenizer.save_pretrained(str(stage_dir))
                del merged, peft_model, base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
            base = AutoModelForCausalLM.from_pretrained(
                CONFIG["base_model"],
                torch_dtype=_select_torch_dtype(torch, device),
            )
            base.save_pretrained(str(stage_dir))
            tokenizer.save_pretrained(str(stage_dir))
            del base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if CONFIG.get("vector_json_name") and CONFIG["bake_mode"] != "none":
            vec_meta = json.loads(Path(CONFIG["vector_json_name"]).read_text(encoding="utf-8"))
            raw_vec = vec_meta.get("vector")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError("Steering vector JSON missing dense 'vector' weights")
            raw_direction = torch.tensor(raw_vec, dtype=torch.float32)
            unit_direction = raw_direction / (raw_direction.norm() + 1e-8)

            model = AutoModelForCausalLM.from_pretrained(
                str(stage_dir),
                torch_dtype=_select_torch_dtype(torch, device),
                device_map="auto" if device == "cuda" else None,
            )
            layers = _resolve_layers(model)
            target_layers = [int(x) for x in (vec_meta.get("target_layers") or []) if 0 <= int(x) < len(layers)]
            default_layer = int(round((len(layers) - 1) * float(vec_meta.get("layer_fraction", 0.6))))
            layer_idx = max(0, min(len(layers) - 1, target_layers[0] if target_layers else default_layer))
            bake_layers = (
                target_layers
                if len(target_layers) > 1
                else [i for i in range(max(0, layer_idx - 2), min(len(layers), layer_idx + 3))]
            )

            if CONFIG["bake_mode"] == "orthogonalize":
                tensors_modified = 0
                for b_idx in bake_layers:
                    for mod in (
                        getattr(getattr(layers[b_idx], "mlp", None), "down_proj", None),
                        getattr(getattr(layers[b_idx], "mlp", None), "c_proj", None),
                        getattr(getattr(layers[b_idx], "self_attn", None), "o_proj", None),
                        getattr(getattr(layers[b_idx], "attn", None), "c_proj", None),
                    ):
                        if mod is not None and getattr(mod, "weight", None) is not None and mod.weight.shape[0] == unit_direction.numel():
                            with torch.no_grad():
                                d = unit_direction.to(device=mod.weight.device, dtype=mod.weight.dtype)
                                coeff = d.unsqueeze(0) @ mod.weight
                                mod.weight.sub_(d.unsqueeze(1) @ coeff)
                            tensors_modified += 1
                emit(
                    "weights_baked",
                    bake_mode="orthogonalize",
                    layer_index=layer_idx,
                    layers_modified=bake_layers,
                    tensors_modified=tensors_modified,
                )
            elif CONFIG["bake_mode"] == "bias_shift":
                down_proj = getattr(getattr(layers[layer_idx], "mlp", None), "down_proj", None)
                if down_proj is not None:
                    had_bias = down_proj.bias is not None
                    with torch.no_grad():
                        d = raw_direction.to(device=down_proj.weight.device, dtype=down_proj.weight.dtype)
                        shift = float(CONFIG["alpha"]) * d
                        if not had_bias:
                            down_proj.bias = torch.nn.Parameter(shift)
                            if hasattr(model.config, "mlp_bias"):
                                model.config.mlp_bias = True
                        else:
                            down_proj.bias.add_(shift)
                    persisted = bool(had_bias or getattr(model.config, "mlp_bias", False))
                    model_type = str(getattr(model.config, "model_type", "") or "unknown")
                    bake_warning = (
                        f"Synthesized down_proj.bias on layer {{layer_idx}} (model_type={{model_type}}) without architecture mlp_bias support; transformers.AutoModelForCausalLM.from_pretrained() will ignore it as unexpected_keys. Use bake_mode='orthogonalize' for persistent reload."
                        if not persisted
                        else ""
                    )
                    emit(
                        "weights_baked",
                        bake_mode="bias_shift",
                        layer_index=layer_idx,
                        bias_created=(not had_bias),
                        mlp_bias_persisted=bool(had_bias or getattr(model.config, "mlp_bias", False)),
                        warning=bake_warning,
                    )

            model.save_pretrained(str(stage_dir))
            tokenizer.save_pretrained(str(stage_dir))
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if CONFIG["export_format"] == "hf_merged":
        if os.environ.get("DATAFORGE_LOCAL_MODE") == "1":
            dir_bytes = sum(item.stat().st_size for item in stage_dir.rglob("*") if item.is_file())
            emit(
                "model_exported",
                export_format="hf_merged",
                artifact_path=str(stage_dir),
                size_bytes=int(dir_bytes),
                is_directory=True,
                local_run_hint=CONFIG["local_run_hint"],
            )
            return
        archive_path = exports_dir / f"{{slug}}_hf_merged.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for item in sorted(stage_dir.rglob("*")):
                if item.is_file() and not item.is_symlink():
                    zf.write(item, arcname=item.relative_to(stage_dir).as_posix())
        emit(
            "model_exported",
            export_format="hf_merged",
            artifact_path=str(archive_path),
            size_bytes=int(archive_path.stat().st_size),
            local_run_hint=CONFIG["local_run_hint"],
        )
        return

    if device != "cuda" or importlib.util.find_spec("unsloth") is None:
        raise RuntimeError(
            "GGUF conversion requires NVIDIA CUDA + 'unsloth'. Use export_format='hf_merged' on Apple MPS/CPU (then convert with mlx_lm or llama.cpp), or run on Google Colab."
        )
    from unsloth import FastLanguageModel

    quant = str(CONFIG["quant_method"])
    gguf_dir = exports_dir / f"{{slug}}_gguf"
    if gguf_dir.exists():
        shutil.rmtree(gguf_dir)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gmodel, gtok = FastLanguageModel.from_pretrained(
        model_name=str(stage_dir),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False,
    )
    save_res = gmodel.save_pretrained_gguf(str(gguf_dir), gtok, quantization_method=quant)
    ret_paths = []
    search_dirs = [gguf_dir, Path(f"{{gguf_dir}}_gguf")]
    if isinstance(save_res, dict):
        for raw_p in save_res.get("gguf_files") or ():
            if raw_p:
                ret_paths.append(Path(str(raw_p)))
        raw_dir = save_res.get("gguf_directory")
        if raw_dir:
            search_dirs.insert(0, Path(str(raw_dir)))
    elif isinstance(save_res, (list, tuple)):
        ret_paths.extend(Path(str(p)) for p in save_res if p)
    elif isinstance(save_res, (str, os.PathLike)):
        ret_paths.append(Path(save_res))
    candidates = [p for p in ret_paths if p.is_file() and p.suffix.lower() == ".gguf"]
    if not candidates:
        seen_cands = []
        for sdir in [*search_dirs, exports_dir, Path(".")]:
            if sdir.is_dir():
                for found in sorted(sdir.rglob("*.gguf")):
                    if ".unsloth-intermediate" not in found.name and found not in seen_cands:
                        seen_cands.append(found)
        candidates = seen_cands
    if not candidates:
        raise RuntimeError(f"GGUF export did not produce a .gguf artifact in {{gguf_dir}}")
    gguf_src = candidates[0]
    gguf_dst = exports_dir / f"{{slug}}-{{quant}}.gguf"
    if gguf_src.resolve() != gguf_dst.resolve():
        shutil.move(str(gguf_src), str(gguf_dst))
    modelfile_path = exports_dir / f"{{slug}}.Modelfile"
    modelfile_path.write_text(f"FROM ./{{gguf_dst.name}}\\n", encoding="utf-8")
    emit(
        "model_exported",
        export_format=CONFIG["export_format"],
        artifact_path=str(gguf_dst),
        modelfile_path=str(modelfile_path),
        size_bytes=int(gguf_dst.stat().st_size),
        local_run_hint=CONFIG["local_run_hint"],
    )


if __name__ == "__main__":
    main()
'''


def write_model_export_notebook(
    *,
    base_model: str,
    destination: str | Path,
    export_format: ExportFormat = "gguf_q4_k_m",
    adapter_zip_name: str | None = None,
    vector_json_name: str | None = None,
    bake_mode: BakeMode = "none",
    alpha: float = 1.0,
    output_name: str = "dataforge_model",
) -> Path:
    """Write a self-contained 1-click Colab .ipynb exporting HF merged or GGUF local weights."""
    dest = Path(destination)
    slug = safe_export_slug(output_name)
    script_text = render_model_export_script(
        base_model=base_model,
        export_format=export_format,
        adapter_zip_name=adapter_zip_name,
        vector_json_name=vector_json_name,
        bake_mode=bake_mode,
        alpha=alpha,
        output_name=slug,
    )
    is_seq2seq = is_seq2seq_translation_model(base_model)
    if is_seq2seq:
        pip_pkgs = "transformers peft accelerate sentencepiece safetensors"
    elif export_format != "hf_merged":
        pip_pkgs = "unsloth peft accelerate safetensors"
    else:
        pip_pkgs = "transformers peft accelerate safetensors"
    hint = default_local_run_hint(base_model=base_model, export_format=export_format, output_name=slug)
    upload_lines = ["from pathlib import Path"]
    for label, fname in (("ADAPTER_ZIP", adapter_zip_name), ("VECTOR_JSON", vector_json_name)):
        if fname and fname.strip():
            bname = Path(fname).name
            upload_lines.extend(
                [
                    f"{label} = Path({bname!r})",
                    f"if not {label}.exists():",
                    "    from google.colab import files",
                    "    files.upload()",
                ]
            )
    cells = [
        (
            "markdown",
            (
                f"# Data-Forge Local Model Export (`{slug}`)\n\n"
                f"- **Base model:** `{base_model}`\n"
                f"- **Export format:** `{export_format}` | **Bake mode:** `{bake_mode}`\n"
                f"- **Local run hint:** `{hint}`"
            ),
        ),
        ("code", f"!nvidia-smi\n%pip install -q {pip_pkgs}\n"),
        ("code", "\n".join(upload_lines) + "\n"),
        ("code", script_text),
    ]
    notebook = build_ipynb_notebook(f"DataForge_Export_{slug}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    return dest
