"""Unsloth LoRA fine-tune script and 1-click Colab notebook generator.

Strictly uses Apache-2.0 unsloth core + standard HF/PyTorch dependencies on remote
Colab runtimes. Never embeds or invokes AGPL unsloth-studio packages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dataforge.security.paths import external_relative_path
from dataforge.security.supply_chain import validate_hf_revision

from .finetune_export import (
    _GGUF_QUANT_METHODS,
    _render_seq2seq_adapter_compare_script,
    default_local_run_hint,
    render_adapter_compare_script,
    render_model_export_script,
    safe_export_slug,
    write_adapter_compare_notebook,
    write_model_export_notebook,
)
from .finetune_mlx import (
    mlx_objective_support,
    render_mlx_adapter_compare_script,
    render_mlx_export_script,
    render_mlx_training_script,
)
from .finetune_templates import (
    _LOCAL_CAUSAL_PACKAGES,
    _LOCAL_SEQ2SEQ_PACKAGES,
    _SEQ2SEQ_MODEL_MARKERS,
    _SEQ2SEQ_PACKAGES,
    _UNSLOTH_PACKAGES,
    _render_colab_runtime_prelude,
    _render_extract_adapter_helper,
    _render_layer_and_dtype_helpers,
    _render_lisa_callback_helper,
    _render_preference_loader,
    _render_seq2seq_helpers,
    _render_train_telemetry_callback,
    _render_training_resume_helper,
    build_ipynb_notebook,
    is_seq2seq_translation_model,
)
from .models import (
    DEFAULT_COLAB_FALLBACK_ORDER,
    StudioError,
    atomic_write_text,
    normalize_colab_fallback_order,
    require_text,
    validate_checkpoint_path,
)

__all__ = [
    "_GGUF_QUANT_METHODS",
    "_LOCAL_CAUSAL_PACKAGES",
    "_LOCAL_SEQ2SEQ_PACKAGES",
    "_SEQ2SEQ_MODEL_MARKERS",
    "_SEQ2SEQ_PACKAGES",
    "_UNSLOTH_PACKAGES",
    "FinetuneJobConfig",
    "_render_colab_runtime_prelude",
    "_render_extract_adapter_helper",
    "_render_layer_and_dtype_helpers",
    "_render_lisa_callback_helper",
    "_render_seq2seq_adapter_compare_script",
    "_render_seq2seq_helpers",
    "_render_seq2seq_training_script",
    "_render_train_telemetry_callback",
    "build_ipynb_notebook",
    "default_local_run_hint",
    "is_seq2seq_translation_model",
    "render_adapter_compare_script",
    "render_mlx_adapter_compare_script",
    "render_mlx_export_script",
    "render_mlx_training_script",
    "render_model_export_script",
    "render_unsloth_training_script",
    "safe_export_slug",
    "write_adapter_compare_notebook",
    "write_model_export_notebook",
    "write_unsloth_notebook",
]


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
    model_revision: str = ""
    training_objective: Literal["sft", "dpo", "orpo"] = "sft"
    beta: float = 0.1
    preference_source: Literal["pairs", "dataset"] = "pairs"
    pair_trait_filter: str | None = None
    resume_from_checkpoint: str | None = None
    colab_gpu_fallback_order: tuple[str, ...] = DEFAULT_COLAB_FALLBACK_ORDER

    def __post_init__(self) -> None:
        require_text(self.base_model, "base_model", max_chars=256)
        require_text(self.sft_jsonl_path, "sft_jsonl_path", max_chars=2048)
        require_text(self.output_name, "output_name", max_chars=128)
        try:
            if external_relative_path(self.output_name).parts != (self.output_name,):
                raise ValueError("Expected a single filename component")
        except ValueError:
            raise StudioError("DF618", "output_name must be a safe single filename") from None
        require_text(self.src_lang, "src_lang", max_chars=64)
        require_text(self.tgt_lang, "tgt_lang", max_chars=64)
        if self.model_revision.strip():
            validate_hf_revision(self.model_revision, required=True)
        if self.epochs < 1 or self.epochs > 20:
            raise StudioError("DF618", "epochs must be between 1 and 20")
        if self.lora_r not in {4, 8, 16, 32, 64, 128}:
            raise StudioError("DF618", "lora_r must be one of 4, 8, 16, 32, 64, 128")
        if not 1e-6 <= self.learning_rate <= 1e-2:
            raise StudioError("DF618", "learning_rate out of safe range (1e-6..1e-2)")
        if isinstance(self.lisa_layers, bool) or self.lisa_layers < 0 or self.lisa_layers > 64:
            raise StudioError("DF618", "lisa_layers must be between 0 and 64")
        if self.training_objective not in ("sft", "dpo", "orpo"):
            raise StudioError("DF618", "training_objective must be sft, dpo, or orpo")
        if isinstance(self.beta, bool) or not isinstance(self.beta, (int, float)) or not 0.01 <= self.beta <= 5.0:
            raise StudioError("DF618", "beta must be a finite number between 0.01 and 5.0")
        if self.preference_source not in ("pairs", "dataset"):
            raise StudioError("DF618", "preference_source must be pairs or dataset")
        trait = self.pair_trait_filter
        if isinstance(trait, str):
            trait = trait.strip() or None
        if trait is not None:
            trait = require_text(trait, "pair_trait_filter", max_chars=128)
        object.__setattr__(self, "pair_trait_filter", trait)
        if self.resume_from_checkpoint is not None:
            validate_checkpoint_path(self.resume_from_checkpoint)
        if not isinstance(self.colab_gpu_fallback_order, tuple):
            raise StudioError("DF618", "colab_gpu_fallback_order must be a tuple")
        object.__setattr__(
            self, "colab_gpu_fallback_order",
            normalize_colab_fallback_order(self.colab_gpu_fallback_order),
        )


def _training_objective_payload(config: FinetuneJobConfig) -> dict[str, object]:
    return {
        "training_objective": config.training_objective,
        "beta": float(config.beta),
        "preference_source": config.preference_source,
        "pair_trait_filter": config.pair_trait_filter,
        "resume_from_checkpoint": config.resume_from_checkpoint,
        "colab_gpu_fallback_order": list(config.colab_gpu_fallback_order),
    }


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
            "model_revision": config.model_revision.strip(),
            "trust_remote_code": False,
            "use_safetensors": True,
            **_training_objective_payload(config),
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=req_pkgs,
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    seq2seq_helpers = _render_seq2seq_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    resume_helper = _render_training_resume_helper()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Seq2Seq Translation LoRA)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{seq2seq_helpers}


{telemetry_helper}


{resume_helper}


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
    resolved_ckpt = resolve_resume_checkpoint()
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
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CONFIG["base_model"], **_hf_load_kwargs(use_safetensors=True)
    ).to(device)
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
    train_result = trainer.train(resume_from_checkpoint=resolved_ckpt) if resolved_ckpt else trainer.train()
    if resolved_ckpt:
        emit("checkpoint_resumed", path=resolved_ckpt)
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
    is_seq2seq = is_seq2seq_translation_model(config.base_model)
    if is_seq2seq and config.training_objective in {"dpo", "orpo"}:
        raise StudioError(
            "DF618",
            "DPO and ORPO training are only supported for causal language models, not Seq2Seq translation models",
        )
    if execution_mode == "local_mlx":
        capability = mlx_objective_support(config.training_objective)
        if not capability["supported"]:
            raise StudioError("DF618", capability["reason"])
        if (config.resume_from_checkpoint or "").strip():
            raise StudioError("DF618", "Checkpoint resume requires the PyTorch training runtime")
        return render_mlx_training_script(
            config,
            remote_dataset_path=remote_dataset_path,
        )
    if is_seq2seq:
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
            "model_revision": config.model_revision.strip(),
            "trust_remote_code": False,
            "use_safetensors": True,
            **_training_objective_payload(config),
        },
        indent=2,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_LOCAL_CAUSAL_PACKAGES if is_local else _UNSLOTH_PACKAGES,
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    lisa_helper = _render_lisa_callback_helper()
    preference_loader = _render_preference_loader()
    resume_helper = _render_training_resume_helper()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apache-2.0 unsloth core)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{telemetry_helper}


{lisa_helper}


{preference_loader}


{resume_helper}


def load_sft_records(path: str) -> list[dict[str, object]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    resolved_ckpt = resolve_resume_checkpoint()
    objective = CONFIG["training_objective"]
    ensure_dependencies()
    import torch

    device = _select_device(torch)
    has_unsloth = device == "cuda" and importlib.util.find_spec("unsloth") is not None
    if has_unsloth:
        from unsloth import FastLanguageModel

        if objective == "dpo":
            from unsloth import PatchDPOTrainer

            PatchDPOTrainer()

    import trl
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model

    used_4bit = False
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device)

    if has_unsloth:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["base_model"],
            max_seq_length=CONFIG["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
            **_hf_load_kwargs(),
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
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], **_hf_load_kwargs())
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        load_kwargs = _hf_load_kwargs(use_safetensors=True, extra={{"torch_dtype": _select_torch_dtype(torch, device)}})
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

    if objective == "sft":
        rows = load_sft_records(CONFIG["dataset_path"])
        texts = []
        for row in rows:
            if "messages" in row and getattr(tokenizer, "chat_template", None):
                rendered = _safe_apply_chat_template(
                    tokenizer,
                    row["messages"],
                    add_generation_prompt=False,
                    enable_thinking=False,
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
    else:
        records = load_preference_records(CONFIG["dataset_path"])
        if not records:
            raise RuntimeError("No valid prompt/chosen/rejected preference records found")
        dataset = Dataset.from_list([_format_preference_record(tokenizer, row) for row in records])
    emit("dataset_ready", record_count=len(dataset))

    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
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
    if objective == "dpo":
        trainer_class, config_class = trl.DPOTrainer, trl.DPOConfig
    elif objective == "orpo":
        try:
            trainer_class, config_class = trl.ORPOTrainer, trl.ORPOConfig
        except AttributeError:
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer

            trainer_class, config_class = ORPOTrainer, ORPOConfig
    else:
        trainer_class = trl.SFTTrainer
        config_class = getattr(trl, "SFTConfig", TrainingArguments)

    trainer_sig = inspect.signature(trainer_class.__init__).parameters
    if objective == "sft" and "args" not in trainer_sig:
        config_class = TrainingArguments
    cfg_sig = inspect.signature(config_class.__init__).parameters
    if device == "cpu" and ("use_cpu" in cfg_sig or "use_cpu" in ta_sig):
        common_args["use_cpu"] = True
    if objective != "sft" or config_class is not TrainingArguments:
        if objective == "sft" and "dataset_text_field" in cfg_sig:
            common_args["dataset_text_field"] = "text"
        if "max_seq_length" in cfg_sig:
            common_args["max_seq_length"] = CONFIG["max_seq_length"]
        elif "max_length" in cfg_sig:
            common_args["max_length"] = CONFIG["max_seq_length"]
    if objective != "sft":
        max_seq = CONFIG["max_seq_length"]
        if "max_prompt_length" in cfg_sig:
            common_args["max_prompt_length"] = min(max_seq - 1, 512, max(64, max_seq // 2))
        common_args.update(beta=CONFIG["beta"], save_strategy="steps", save_steps=50, save_total_limit=2)
    training_args = config_class(**common_args)

    trainer_kwargs = {{"model": model, "train_dataset": dataset, "args": training_args}}
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    if objective == "sft" and "dataset_text_field" in trainer_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if objective == "sft" and "max_seq_length" in trainer_sig:
        trainer_kwargs["max_seq_length"] = CONFIG["max_seq_length"]
    callbacks = [_build_telemetry_callback(save_final_checkpoint=objective != "sft")]
    lisa_k = int(CONFIG.get("lisa_layers") or 0)
    if lisa_k > 0:
        callbacks.append(_build_lisa_callback(model, lisa_k))
    if "callbacks" in trainer_sig:
        trainer_kwargs["callbacks"] = callbacks

    trainer = trainer_class(**trainer_kwargs)
    if "callbacks" not in trainer_sig and hasattr(trainer, "add_callback"):
        for cb in callbacks:
            trainer.add_callback(cb)
    emit("training_started", epochs=CONFIG["epochs"], lora_r=CONFIG["lora_r"])
    stats = trainer.train(resume_from_checkpoint=resolved_ckpt) if resolved_ckpt else trainer.train()
    if resolved_ckpt:
        emit("checkpoint_resumed", path=resolved_ckpt)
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


def _notebook_upload_cell(filename: str) -> str:
    return (
        "from pathlib import Path\n"
        f"if not Path({filename!r}).is_file():\n"
        "    from google.colab import files\n"
        "    files.upload()\n"
        f"    if not Path({filename!r}).is_file():\n"
        f"        raise FileNotFoundError({f'Upload {filename} to continue.'!r})\n"
    )


def write_unsloth_notebook(config: FinetuneJobConfig, destination: str | Path) -> Path:
    """Write a self-contained 1-click Google Colab .ipynb for Unsloth LoRA fine-tuning."""
    dest = Path(destination)
    dataset_name = Path(config.sft_jsonl_path).name
    script_text = render_unsloth_training_script(config, remote_dataset_path=dataset_name)
    is_seq2seq = is_seq2seq_translation_model(config.base_model)
    is_preference = config.training_objective != "sft"
    objective = config.training_objective.upper()
    dataset_label = "Preference dataset" if is_preference else "SFT dataset"
    metadata = [
        f"# Data-Forge Studio {objective} LoRA Fine-tune (`{config.output_name}`)",
        "",
        f"- **Base model** `{config.base_model}`",
        f"- **{dataset_label} file** `{dataset_name}`",
    ]
    if is_preference:
        metadata.append(f"- **`beta`** `{config.beta}`")
        metadata.append("- **JSONL fields** `prompt`, `chosen`, `rejected`")
    if config.resume_from_checkpoint and config.resume_from_checkpoint.strip():
        metadata.append(f"- **`resume_from_checkpoint`** `{config.resume_from_checkpoint}`")
    pip_pkgs = " ".join(_SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"))
    runtime_note = (
        "HuggingFace `transformers` + `peft` Seq2Seq LoRA runtime."
        if is_seq2seq
        else "Apache-2.0 `unsloth` core runtime only."
    )
    metadata.append(f"- **Runtime** {runtime_note}")
    adapter_dir = f"dataforge_outputs/{config.output_name}/adapter"
    upload_cell = _notebook_upload_cell(dataset_name)
    if config.vaccine_vector_path:
        upload_cell += "\n" + _notebook_upload_cell(Path(config.vaccine_vector_path).name)
    cells = [
        ("markdown", "\n".join(metadata)),
        (
            "code",
            (
                "!nvidia-smi\n"
                f"%pip install -q {pip_pkgs}\n"
            ),
        ),
        (
            "code",
            upload_cell,
        ),
        (
            "code",
            (
                "import subprocess\n"
                "import sys\n"
                "from pathlib import Path\n\n"
                "script_path = Path('training_script.py')\n"
                f"script_path.write_text({script_text!r}, encoding='utf-8')\n"
                "subprocess.run([sys.executable, str(script_path)], check=True)\n"
            ),
        ),
        (
            "code",
            (
                "import shutil\n"
                f"archive = shutil.make_archive({config.output_name!r}, 'zip', {adapter_dir!r})\n"
                "print('Ready adapter archive:', archive)\n"
                "try:\n"
                "    from google.colab import files\n"
                "    files.download(archive)\n"
                "except Exception as exc:\n"
                "    print('Download skipped:', exc)\n"
            ),
        ),
    ]
    notebook_prefix = f"DataForge_{objective}" if is_preference else "DataForge_Unsloth"
    notebook = build_ipynb_notebook(f"{notebook_prefix}_{config.output_name}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    return dest
