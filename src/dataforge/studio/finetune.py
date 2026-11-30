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


def is_seq2seq_translation_model(base_model: str) -> bool:
    """Return True when `base_model` identifies a Seq2Seq translation architecture."""
    lowered = base_model.strip().lower()
    return any(marker in lowered for marker in _SEQ2SEQ_MODEL_MARKERS)


@dataclass(frozen=True)
class FinetuneJobConfig:
    """Bounded configuration for an Unsloth LoRA or Seq2Seq translation job on Colab."""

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
) -> str:
    """Shared CONFIG/emit/ensure_dependencies prelude for Colab execution scripts."""
    pkgs_literal = tuple(required_packages)
    return f'''import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONFIG = json.loads({cfg_json!r})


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
    _prune_incompatible_torchao()
    required = {pkgs_literal!r}
    missing = [mod for mod in required if importlib.util.find_spec(mod) is None]
    if missing:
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
    from transformers import TrainerCallback

    class _DataForgeTelemetryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if isinstance(logs, dict):
                loss_raw = logs.get("loss")
                if isinstance(loss_raw, (int, float)):
                    emit(
                        "train_step",
                        step=int(getattr(state, "global_step", 0) or 0),
                        epoch=round(float(getattr(state, "epoch", 0.0) or 0.0), 3),
                        loss=round(float(loss_raw), 4),
                    )
            return control

    return _DataForgeTelemetryCallback()'''


def _render_layer_and_dtype_helpers() -> str:
    return '''def _resolve_layers(model):
    for root in (
        getattr(model, "model", None),
        getattr(model, "transformer", None),
        getattr(model, "gpt_neox", None),
        model,
    ):
        for attr in ("layers", "h"):
            cand = getattr(root, attr, None)
            if cand is not None and len(cand) > 0:
                return cand
    raise ValueError("Unsupported CausalLM architecture: no transformer layers found")


def _select_torch_dtype(torch_mod):
    if not torch_mod.cuda.is_available():
        return torch_mod.float32
    if torch_mod.cuda.is_bf16_supported():
        return torch_mod.bfloat16
    return torch_mod.float16'''


def _render_seq2seq_training_script(
    config: FinetuneJobConfig,
    *,
    dataset_path: str,
) -> str:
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
    prelude = _render_colab_runtime_prelude(cfg_json, required_packages=_SEQ2SEQ_PACKAGES)
    seq2seq_helpers = _render_seq2seq_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Seq2Seq Translation LoRA)."""
from __future__ import annotations

{prelude}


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

    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), architecture="seq2seq")
    tokenizer = load_seq2seq_tokenizer(CONFIG["base_model"], CONFIG["src_lang"], CONFIG["tgt_lang"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base_model"])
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
        "fp16": bool(torch.cuda.is_available()),
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
    }}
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
) -> str:
    """Render an ast-valid Python training script (Unsloth CausalLM or Seq2Seq translation)."""
    dataset_path = remote_dataset_path or Path(config.sft_jsonl_path).name
    if is_seq2seq_translation_model(config.base_model):
        return _render_seq2seq_training_script(config, dataset_path=dataset_path)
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
        },
        indent=2,
    )
    prelude = _render_colab_runtime_prelude(cfg_json)
    telemetry_helper = _render_train_telemetry_callback()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apache-2.0 unsloth core)."""
from __future__ import annotations

{prelude}


{telemetry_helper}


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
    from unsloth import FastLanguageModel
    import torch
    import trl
    from datasets import Dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer

    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available())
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

    vaccine_handle = None
    vaccine_path = CONFIG.get("vaccine_vector_path")
    if vaccine_path and Path(vaccine_path).is_file():
        vec_meta = json.loads(Path(vaccine_path).read_text(encoding="utf-8"))
        direction = torch.tensor(vec_meta["vector"], dtype=torch.float32)
        direction = direction / (direction.norm() + 1e-8)
        layer_idx = int(vec_meta["target_layers"][0])
        layers = getattr(getattr(model, "model", model), "layers", [])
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
        if "messages" in row and hasattr(tokenizer, "apply_chat_template"):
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
        else:
            texts.append(f"### Instruction:\\n{{row.get('instruction', '')}}\\n\\n### Response:\\n{{row.get('output', '')}}")
    dataset = Dataset.from_dict({{"text": texts}})
    emit("dataset_ready", record_count=len(dataset))

    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_sig = inspect.signature(SFTTrainer.__init__).parameters
    common_args = {{
        "per_device_train_batch_size": CONFIG["batch_size"],
        "gradient_accumulation_steps": 4,
        "warmup_steps": min(5, max(1, len(dataset) // 8)),
        "num_train_epochs": CONFIG["epochs"],
        "learning_rate": CONFIG["learning_rate"],
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "logging_steps": 1,
        "output_dir": str(out_dir / "checkpoints"),
        "report_to": "none",
    }}
    if hasattr(trl, "SFTConfig") and "args" in sft_sig:
        cfg_sig = inspect.signature(trl.SFTConfig.__init__).parameters
        if "dataset_text_field" in cfg_sig:
            common_args["dataset_text_field"] = "text"
        if "max_seq_length" in cfg_sig:
            common_args["max_seq_length"] = CONFIG["max_seq_length"]
        elif "max_length" in cfg_sig:
            common_args["max_length"] = CONFIG["max_seq_length"]
        training_args = trl.SFTConfig(**common_args)
    else:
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
    telemetry_cb = _build_telemetry_callback()
    if "callbacks" in sft_sig:
        trainer_kwargs["callbacks"] = [telemetry_cb]

    trainer = SFTTrainer(**trainer_kwargs)
    if "callbacks" not in sft_sig and hasattr(trainer, "add_callback"):
        trainer.add_callback(telemetry_cb)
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
) -> str:
    prompt_list = list(prompts)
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
    prelude = _render_colab_runtime_prelude(cfg_json, required_packages=_SEQ2SEQ_PACKAGES)
    extract_helper = _render_extract_adapter_helper()
    seq2seq_helpers = _render_seq2seq_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Seq2Seq Base vs LoRA Adapter)."""
from __future__ import annotations

{prelude}


{extract_helper}


{seq2seq_helpers}


def generate_translation(model, tokenizer, source_text: str, max_tokens: int, forced_bos_id: int | None) -> str:
    import torch

    device = getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu")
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
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), architecture="seq2seq", prompt_count=len(eval_prompts))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
) -> str:
    """Render Colab GPU script comparing base model vs trained LoRA adapter output."""
    require_text(base_model, "base_model", max_chars=256)
    require_text(adapter_zip_path, "adapter_zip_path", max_chars=2048)
    eval_prompts = normalize_prompt_batch(prompt, prompts)
    tokens = int(max_new_tokens)
    if tokens < 16 or tokens > 1024:
        raise StudioError("DF618", "max_new_tokens must be between 16 and 1024")
    adapter_zip_name = Path(adapter_zip_path).name
    if is_seq2seq_translation_model(base_model):
        return _render_seq2seq_adapter_compare_script(
            base_model=base_model,
            adapter_zip_name=adapter_zip_name,
            prompts=eval_prompts,
            max_new_tokens=tokens,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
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
    prelude = _render_colab_runtime_prelude(cfg_json)
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Base vs LoRA Adapter)."""
from __future__ import annotations

{prelude}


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

    device = getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu")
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
    from unsloth import FastLanguageModel
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), prompt_count=len(eval_prompts))
    if torch.cuda.is_available():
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
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
        model = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"])
        model.eval()
        formatted_list = [format_eval_prompt(tokenizer, p_item) for p_item in eval_prompts]
        base_outputs = [generate_text(model, tokenizer, fmt_p, CONFIG["max_new_tokens"]) for fmt_p in formatted_list]
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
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
) -> str:
    """Render Colab GPU script merging LoRA / baking steering into standalone HF or GGUF weights."""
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
    if seq2seq:
        req_pkgs: tuple[str, ...] = ("transformers", "peft", "accelerate", "sentencepiece", "safetensors")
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
    prelude = _render_colab_runtime_prelude(cfg_json, required_packages=req_pkgs)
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
        if CONFIG.get("adapter_zip_name"):
            adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("export_adapter"))
            used_unsloth_merge = False
            if torch.cuda.is_available() and importlib.util.find_spec("unsloth") is not None:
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
                    torch_dtype=_select_torch_dtype(torch),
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
                torch_dtype=_select_torch_dtype(torch),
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
                torch_dtype=_select_torch_dtype(torch),
                device_map="auto" if torch.cuda.is_available() else None,
            )
            layers = _resolve_layers(model)
            target_layers = vec_meta.get("target_layers") or []
            default_layer = int(round((len(layers) - 1) * float(vec_meta.get("layer_fraction", 0.6))))
            layer_idx = max(0, min(len(layers) - 1, int(target_layers[0]) if target_layers else default_layer))

            if CONFIG["bake_mode"] == "orthogonalize":
                for mod in (
                    getattr(getattr(layers[layer_idx], "mlp", None), "down_proj", None),
                    getattr(getattr(layers[layer_idx], "self_attn", None), "o_proj", None),
                ):
                    if mod is not None and getattr(mod, "weight", None) is not None:
                        with torch.no_grad():
                            d = unit_direction.to(device=mod.weight.device, dtype=mod.weight.dtype)
                            coeff = d.unsqueeze(0) @ mod.weight
                            mod.weight.sub_(d.unsqueeze(1) @ coeff)
                emit("weights_baked", bake_mode="orthogonalize", layer_index=layer_idx)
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
                    emit(
                        "weights_baked",
                        bake_mode="bias_shift",
                        layer_index=layer_idx,
                        bias_created=(not had_bias),
                        mlp_bias_persisted=bool(had_bias or getattr(model.config, "mlp_bias", False)),
                    )

            model.save_pretrained(str(stage_dir))
            tokenizer.save_pretrained(str(stage_dir))
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if CONFIG["export_format"] == "hf_merged":
        archive_path = Path(shutil.make_archive(str(exports_dir / f"{{slug}}_hf_merged"), "zip", str(stage_dir)))
        emit(
            "model_exported",
            export_format="hf_merged",
            artifact_path=str(archive_path),
            size_bytes=int(archive_path.stat().st_size),
            local_run_hint=CONFIG["local_run_hint"],
        )
        return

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
    gmodel.save_pretrained_gguf(str(gguf_dir), gtok, quantization_method=quant)
    candidates = sorted(gguf_dir.rglob("*.gguf")) + sorted(Path(".").glob(f"*{{slug}}*.gguf"))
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
