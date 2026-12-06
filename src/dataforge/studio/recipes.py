"""Declarative training recipe compiler and verified output-manifest contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from dataforge.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
    open_artifact_file,
)
from dataforge.security.supply_chain import validate_hf_revision
from dataforge.state.repository import canonical_json

from .bundles import DecodeBudget, MultimodalBundleManifest
from .finetune import (
    FinetuneJobConfig,
    build_ipynb_notebook,
    render_unsloth_training_script,
    write_unsloth_notebook,
)
from .finetune_templates import _render_colab_runtime_prelude
from .models import (
    LOCAL_EXECUTION_MODES,
    ExecutionMode,
    StudioError,
    _workspace_dir,
    require_text,
)

RecipeTask = Literal["text_sft", "text_dpo", "text_orpo", "text_seq2seq", "vlm_sft"]
_STREAM_CHUNK_BYTES = 1024 * 1024
_VLM_APACHE_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "pillow",
    "safetensors",
)
_SUPPORTED_VLM_FAMILIES: frozenset[str] = frozenset({
    "vlm",
    "qwen_vl",
    "llama_vision",
    "gemma_vlm",
})


@dataclass(frozen=True)
class RecipeCapabilities:
    """Target runtime capability and policy snapshot consumed during recipe compilation."""

    execution_mode: ExecutionMode
    has_cuda: bool = False
    has_mps: bool = False
    has_mlx: bool = False
    packages: Mapping[str, str | None] = field(default_factory=dict)
    allow_unsloth_lgpl: bool = False
    allow_network: bool = False


@dataclass(frozen=True)
class OutputManifestSpec:
    """Required and optional files verified inside a completed run's output_manifest.json."""

    required_files: tuple[str, ...]
    optional_files: tuple[str, ...] = ()
    manifest_filename: str = "output_manifest.json"


@dataclass(frozen=True)
class JobPlan:
    """Self-contained execution plan produced by a ``TrainingRecipe``."""

    recipe_id: str
    recipe_version: str
    task: RecipeTask
    model_family: str
    bundle_id: str | None
    bundle_digest: str
    model_revision: str
    options: Mapping[str, Any]
    script_text: str
    notebook_dict: dict[str, Any] | None
    uploads: tuple[tuple[str, bytes | Path], ...]
    readonly_mount_dirs: tuple[Path, ...]
    expected_outputs: OutputManifestSpec
    environment_lock: Mapping[str, str | None]
    allow_network: bool
    plan_digest: str


def compute_plan_digest(
    *,
    dataset_digest: str,
    recipe_id: str,
    recipe_version: str,
    model_revision: str,
    options: Mapping[str, Any],
) -> str:
    """Compute a deterministic SHA-256 digest for a compiled recipe invocation."""
    encoded = canonical_json(
        {
            "dataset_digest": str(dataset_digest),
            "recipe_id": str(recipe_id),
            "recipe_version": str(recipe_version),
            "model_revision": str(model_revision),
            "options": dict(options),
        }
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _stream_sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with open_artifact_file(path) as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def verify_output_manifest(
    output_dir: str | Path,
    spec: OutputManifestSpec,
    *,
    expected_bundle_digest: str | None = None,
    expected_plan_digest: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of output_manifest.json against expected files and SHA-256 hashes."""
    root = _workspace_dir(output_dir)
    if not root.is_dir():
        raise StudioError("DF618", f"Output directory does not exist: {root}")
    manifest_path = root / spec.manifest_filename
    try:
        with open_artifact_file(manifest_path) as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise StudioError("DF618", f"Missing required output manifest: {spec.manifest_filename}") from None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Unreadable or invalid output manifest: {exc}") from exc

    if not isinstance(manifest, Mapping):
        raise StudioError("DF618", "Output manifest root must be a JSON object")
    if expected_bundle_digest is not None:
        actual_bundle_digest = str(manifest.get("bundle_digest") or "").strip()
        if actual_bundle_digest != expected_bundle_digest:
            raise StudioError(
                "DF618",
                f"Output manifest bundle_digest mismatch (expected {expected_bundle_digest}, got {actual_bundle_digest!r})",
            )
    if expected_plan_digest is not None:
        actual_plan_digest = str(manifest.get("plan_digest") or "").strip()
        if actual_plan_digest != expected_plan_digest:
            raise StudioError(
                "DF618",
                f"Output manifest plan_digest mismatch (expected {expected_plan_digest}, got {actual_plan_digest!r})",
            )
    raw_files = manifest.get("files")
    if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes)) or not raw_files:
        raise StudioError("DF618", "Output manifest must contain a non-empty 'files' array")

    verified_by_rel: dict[str, dict[str, Any]] = {}
    seen_keys: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, Mapping):
            raise StudioError("DF618", "Output manifest file entry must be an object")
        raw_rel = str(entry.get("rel_path") or "")
        try:
            rel = external_relative_path(raw_rel).as_posix()
            norm_key = destination_key(rel)
        except ValueError as exc:
            raise StudioError("DF618", f"Unsafe output manifest path {raw_rel!r}: {exc}") from exc
        if norm_key in seen_keys:
            raise StudioError("DF618", f"Duplicate output manifest path: {rel!r}")
        seen_keys.add(norm_key)

        expected_sha = str(entry.get("sha256") or "").lower()
        if not expected_sha.startswith("sha256:") or len(expected_sha) != 71:
            raise StudioError("DF618", f"Invalid output sha256 digest for {rel!r}")
        expected_size = entry.get("byte_size")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise StudioError("DF618", f"Invalid output byte_size for {rel!r}")

        try:
            target = contained_destination(root, rel)
            actual_sha, actual_size = _stream_sha256_file(target)
        except FileNotFoundError:
            raise StudioError("DF618", f"Output manifest references missing file: {rel}") from None
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe or unreadable output file {rel}: {exc}") from exc
        if actual_sha != expected_sha or actual_size != expected_size:
            raise StudioError("DF618", f"Output file integrity mismatch for {rel}")
        verified_by_rel[rel] = {"rel_path": rel, "sha256": actual_sha, "byte_size": actual_size}

    for required in spec.required_files:
        norm_req = external_relative_path(required).as_posix()
        if norm_req not in verified_by_rel:
            raise StudioError("DF618", f"Output manifest missing required output file: {norm_req}")

    return {
        **dict(manifest),
        "verified": True,
        "verified_files": verified_by_rel,
    }


@runtime_checkable
class TrainingRecipe(Protocol):
    """Protocol implemented by Studio training recipe compilers."""

    recipe_id: str
    recipe_version: str

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        ...

    def compile(
        self,
        *,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        ...


class _LegacyTextRecipeBase:
    """Shared compiler wrapper preserving existing CausalLM, Seq2Seq, and MLX text contracts."""

    recipe_id: str
    recipe_version: str = "1.0.0"
    _tasks: frozenset[str]
    _families: frozenset[str]
    _modes: frozenset[str]

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        return (
            task in self._tasks
            and model_family in self._families
            and execution_mode in self._modes
        )

    def compile(
        self,
        *,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        if not isinstance(bundle, FinetuneJobConfig):
            raise StudioError("DF618", f"{self.recipe_id} requires a FinetuneJobConfig")
        mode = capabilities.execution_mode
        renderer = script_renderer or render_unsloth_training_script
        writer = notebook_writer or write_unsloth_notebook
        script_text = renderer(bundle, execution_mode=mode)
        if notebook_destination is not None:
            writer(bundle, notebook_destination)

        bundle_digest = str(options.get("dataset_digest") or "").strip() or (
            f"sha256:{hashlib.sha256(bundle.sft_jsonl_path.encode('utf-8')).hexdigest()}"
        )
        plan_opts = {
            "base_model": bundle.base_model,
            "epochs": bundle.epochs,
            "lora_r": bundle.lora_r,
            "lora_alpha": bundle.lora_alpha,
            "learning_rate": bundle.learning_rate,
            "training_objective": bundle.training_objective,
            "execution_mode": mode,
        }
        return JobPlan(
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            task=str(options.get("task") or "text_sft"),  # type: ignore[arg-type]
            model_family=str(options.get("model_family") or "causal_lm"),
            bundle_id=str(options["bundle_id"]) if options.get("bundle_id") else None,
            bundle_digest=bundle_digest,
            model_revision=bundle.model_revision,
            options=plan_opts,
            script_text=script_text,
            notebook_dict=None,
            uploads=(),
            readonly_mount_dirs=(),
            expected_outputs=OutputManifestSpec(required_files=("adapter_config.json",)),
            environment_lock=dict(capabilities.packages),
            allow_network=capabilities.allow_network,
            plan_digest=compute_plan_digest(
                dataset_digest=bundle_digest,
                recipe_id=self.recipe_id,
                recipe_version=self.recipe_version,
                model_revision=bundle.model_revision,
                options=plan_opts,
            ),
        )


class TextCausalRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.causal.v1"
    _tasks = frozenset({"text_sft", "text_dpo", "text_orpo"})
    _families = frozenset({"causal_lm"})
    _modes = frozenset({"local", "colab_api", "notebook_fallback", "ssh_remote"})


class TextSeq2SeqRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.seq2seq.v1"
    _tasks = frozenset({"text_seq2seq", "text_sft", "text_dpo", "text_orpo"})
    _families = frozenset({"seq2seq"})
    _modes = frozenset({"local", "colab_api", "notebook_fallback", "ssh_remote"})


class TextMlxRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.mlx.v1"
    _tasks = frozenset({"text_sft", "text_dpo", "text_orpo", "text_seq2seq"})
    _families = frozenset({"causal_lm", "seq2seq"})
    _modes = frozenset({"local_mlx"})


def _render_vlm_sft_script(
    cfg_payload: Mapping[str, Any],
    *,
    auto_install: bool,
    plan_digest: str = "",
) -> str:
    cfg_json = json.dumps(dict(cfg_payload), indent=2, ensure_ascii=False)
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_VLM_APACHE_PACKAGES,
        auto_install=auto_install,
    )
    return f'''"""Auto-generated by Data-Forge Studio (Apache-2.0 TRL + PEFT VLM SFT)."""
from __future__ import annotations

import hashlib
from PIL import Image

{prelude}
PLAN_DIGEST = {plan_digest!r}


def _resolve_bundle_root() -> Path:
    raw = os.environ.get("DATAFORGE_BUNDLE_ROOT") or CONFIG.get("bundle_root") or "."
    root = Path(raw).resolve()
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing multimodal bundle manifest in {{root}}")
    return root


def _load_bundle_splits(bundle_root: Path):
    manifest = json.loads((bundle_root / "manifest.json").read_text(encoding="utf-8"))
    max_pixels = int(CONFIG["max_pixels"])
    train_rows = []
    val_rows = []
    for shard in manifest.get("shards", ()):
        shard_path = (bundle_root / shard["rel_path"]).resolve()
        if shard_path.is_symlink() or not shard_path.is_relative_to(bundle_root):
            raise ValueError(f"Shard path escapes bundle root or is symlinked: {{shard['rel_path']}}")
        with open(shard_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                split = row.get("split", "train")
                hydrated_msgs = []
                for msg in row.get("messages", ()):
                    content = msg.get("content")
                    if isinstance(content, list):
                        parts = []
                        for part in content:
                            if part.get("type") == "image":
                                img_path = (bundle_root / part["rel_path"]).resolve()
                                if not img_path.is_relative_to(bundle_root):
                                    raise ValueError("Image asset escapes bundle root")
                                with Image.open(img_path) as im:
                                    w, h = im.size
                                    if w * h > max_pixels:
                                        raise ValueError(f"Image {{part['rel_path']}} exceeds max_pixels={{max_pixels}}")
                                    parts.append({{"type": "image", "image": im.convert("RGB")}})
                            else:
                                parts.append(part)
                        hydrated_msgs.append({{"role": msg["role"], "content": parts}})
                    else:
                        hydrated_msgs.append(msg)
                entry = {{"messages": hydrated_msgs, "sample_id": row.get("sample_id")}}
                if split == "train":
                    train_rows.append(entry)
                elif split == "val":
                    val_rows.append(entry)
    if not train_rows:
        raise RuntimeError("VLM bundle contains zero train samples")
    return manifest, train_rows, val_rows


def _write_output_manifest(output_dir: Path, manifest: dict, model_revision: str) -> None:
    files_meta = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name == "output_manifest.json":
            continue
        rel = path.relative_to(output_dir).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files_meta.append({{
            "rel_path": rel,
            "sha256": f"sha256:{{digest}}",
            "byte_size": path.stat().st_size,
        }})
    env_versions = {{}}
    for pkg in ("torch", "transformers", "peft", "trl", "accelerate", "safetensors"):
        try:
            env_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            env_versions[pkg] = None
    out_manifest = {{
        "recipe_id": CONFIG["recipe_id"],
        "recipe_version": CONFIG["recipe_version"],
        "bundle_id": manifest.get("bundle_id"),
        "bundle_digest": manifest.get("bundle_digest"),
        "plan_digest": PLAN_DIGEST,
        "model_revision": model_revision,
        "files": files_meta,
        "environment_lock": env_versions,
    }}
    (output_dir / "output_manifest.json").write_text(
        json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dependencies()
    bundle_root = _resolve_bundle_root()
    manifest, train_rows, val_rows = _load_bundle_splits(bundle_root)
    emit("loading_model", model=CONFIG["base_model"], use_unsloth=bool(CONFIG["use_unsloth"]))

    import torch
    from peft import LoraConfig
    from transformers import AutoProcessor, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer
    try:
        from transformers import AutoModelForImageTextToText as AutoVlmModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVlmModel

    load_kwargs = {{
        "trust_remote_code": False,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    }}
    rev = str(CONFIG.get("model_revision") or "").strip()
    if rev:
        load_kwargs["revision"] = rev

    if CONFIG.get("use_unsloth"):
        from unsloth import FastVisionModel
        model, processor = FastVisionModel.from_pretrained(
            CONFIG["base_model"],
            load_in_4bit=bool(CONFIG.get("load_in_4bit", True)),
            revision=rev or None,
            trust_remote_code=False,
        )
    else:
        if bool(CONFIG.get("load_in_4bit", False)) and torch.cuda.is_available():
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        processor = AutoProcessor.from_pretrained(
            CONFIG["base_model"],
            revision=rev or None,
            min_pixels=int(CONFIG["min_pixels"]),
            max_pixels=int(CONFIG["max_pixels"]),
            trust_remote_code=False,
        )
        model = AutoVlmModel.from_pretrained(CONFIG["base_model"], **load_kwargs)

    peft_cfg = LoraConfig(
        r=int(CONFIG["lora_r"]),
        lora_alpha=int(CONFIG["lora_alpha"]),
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    out_root = Path("dataforge_outputs") / CONFIG["output_name"] / "adapter"
    ckpt_root = Path("dataforge_outputs") / CONFIG["output_name"] / "checkpoints"
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(ckpt_root),
        num_train_epochs=int(CONFIG["epochs"]),
        per_device_train_batch_size=int(CONFIG["batch_size"]),
        learning_rate=float(CONFIG["learning_rate"]),
        max_seq_length=int(CONFIG["max_seq_length"]),
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={{"skip_prepare_dataset": True}},
        logging_steps=1,
        report_to="none",
        eval_strategy="epoch" if val_rows else "no",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        peft_config=peft_cfg,
        train_dataset=train_rows,
        eval_dataset=val_rows or None,
        args=sft_args,
    )
    emit("training_started", train_rows=len(train_rows), val_rows=len(val_rows))
    result = trainer.train()
    trainer.save_model(str(out_root))
    processor.save_pretrained(str(out_root))
    _write_output_manifest(out_root, manifest, rev)
    emit(
        "training_completed",
        train_rows=len(train_rows),
        val_rows=len(val_rows),
        train_loss=getattr(result, "training_loss", None),
        adapter_dir=str(out_root),
    )


if __name__ == "__main__":
    main()
'''


class TrlVlmSftRecipe:
    """Apache-2.0 TRL + Transformers + PEFT Vision-Language SFT recipe."""

    recipe_id: str = "vlm.trl_sft.v1"
    recipe_version: str = "1.0.0"

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        return (
            task == "vlm_sft"
            and model_family in _SUPPORTED_VLM_FAMILIES
            and execution_mode in {"local", "ssh_remote", "colab_api", "notebook_fallback"}
        )

    def compile(
        self,
        *,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        mode = capabilities.execution_mode
        if mode == "local_mlx":
            raise StudioError(
                "DF618",
                "VLM training on local_mlx is Preview-only; use local (CUDA), ssh_remote, or colab_api with TRL + PEFT.",
            )
        if not isinstance(bundle, MultimodalBundleManifest):
            raise StudioError("DF618", "TrlVlmSftRecipe requires a verified MultimodalBundleManifest")
        if bundle.modality != "vlm":
            raise StudioError("DF618", f"TrlVlmSftRecipe requires modality='vlm', got {bundle.modality!r}")
        if int(bundle.split_counts.get("train", 0)) < 1:
            raise StudioError("DF618", "Multimodal VLM bundle must contain at least one train sample")

        base_model = require_text(options.get("base_model"), "base_model", max_chars=256)
        output_name = require_text(options.get("output_name"), "output_name", max_chars=128)
        if external_relative_path(output_name).parts != (output_name,):
            raise StudioError("DF618", "output_name must be a safe single filename")
        raw_rev = str(options.get("model_revision") or "").strip()
        model_revision = validate_hf_revision(raw_rev, required=bool(options.get("require_pinned_revision"))) or ""

        epochs = int(options.get("epochs", 1))
        lora_r = int(options.get("lora_r", 16))
        lora_alpha = int(options.get("lora_alpha", lora_r))
        learning_rate = float(options.get("learning_rate", 2e-4))
        batch_size = int(options.get("batch_size", 1))
        max_seq_length = int(options.get("max_seq_length", 2048))
        budget = DecodeBudget()
        min_pixels = int(options.get("min_pixels", 256 * 28 * 28))
        max_pixels = int(options.get("max_pixels", 1024 * 28 * 28))

        if epochs < 1 or epochs > 20:
            raise StudioError("DF618", "epochs must be between 1 and 20")
        if lora_r not in {4, 8, 16, 32, 64, 128}:
            raise StudioError("DF618", "lora_r must be one of 4, 8, 16, 32, 64, 128")
        if not 1e-6 <= learning_rate <= 1e-2:
            raise StudioError("DF618", "learning_rate out of safe range (1e-6..1e-2)")
        if min_pixels < 256 or max_pixels < min_pixels or max_pixels > budget.max_image_pixels:
            raise StudioError("DF618", f"min_pixels/max_pixels must fall within 256..{budget.max_image_pixels}")

        # Gate Unsloth explicitly behind LGPL acknowledgement + installed package check.
        use_unsloth = bool(capabilities.allow_unsloth_lgpl and capabilities.packages.get("unsloth"))
        load_in_4bit = bool(options.get("load_in_4bit", False))

        raw_mount = options.get("readonly_view_dir")
        readonly_mounts: tuple[Path, ...] = ()
        bundle_root = str(options.get("bundle_root") or "")
        if raw_mount is not None:
            mount_path = _workspace_dir(raw_mount)
            readonly_mounts = (mount_path,)
            if not bundle_root:
                bundle_root = str(mount_path)
        elif not bundle_root:
            bundle_root = f"./bundles/{bundle.bundle_id}"

        compiled_opts: dict[str, Any] = {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "base_model": base_model,
            "model_revision": model_revision,
            "output_name": output_name,
            "epochs": epochs,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_seq_length": max_seq_length,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "load_in_4bit": load_in_4bit,
            "use_unsloth": use_unsloth,
            "bundle_id": bundle.bundle_id,
            "bundle_digest": bundle.bundle_digest,
            "bundle_root": bundle_root,
            "trust_remote_code": False,
        }
        plan_digest = compute_plan_digest(
            dataset_digest=bundle.bundle_digest,
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            model_revision=model_revision,
            options=compiled_opts,
        )
        auto_install = mode not in LOCAL_EXECUTION_MODES and mode != "ssh_remote"
        script_text = _render_vlm_sft_script(compiled_opts, auto_install=auto_install, plan_digest=plan_digest)
        notebook_dict = build_ipynb_notebook(
            f"Data-Forge VLM SFT ({output_name})",
            [
                ("markdown", f"# Data-Forge VLM SFT (`{base_model}`)\n\n- Bundle: `{bundle.bundle_id}`\n- Baseline: Apache-2.0 TRL + PEFT"),
                ("code", f"import subprocess, sys\nfrom pathlib import Path\nPath('vlm_sft.py').write_text({script_text!r}, encoding='utf-8')\nsubprocess.run([sys.executable, 'vlm_sft.py'], check=True)\n"),
            ],
        )
        if notebook_destination is not None:
            notebook_destination.parent.mkdir(parents=True, exist_ok=True)
            notebook_destination.write_text(json.dumps(notebook_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        model_family = str(options.get("model_family") or "vlm")
        return JobPlan(
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            task="vlm_sft",
            model_family=model_family,
            bundle_id=bundle.bundle_id,
            bundle_digest=bundle.bundle_digest,
            model_revision=model_revision,
            options=compiled_opts,
            script_text=script_text,
            notebook_dict=notebook_dict,
            uploads=(),
            readonly_mount_dirs=readonly_mounts,
            expected_outputs=OutputManifestSpec(
                required_files=("adapter_config.json", "adapter_model.safetensors"),
                optional_files=("preprocessor_config.json", "tokenizer_config.json"),
            ),
            environment_lock=dict(capabilities.packages),
            allow_network=capabilities.allow_network,
            plan_digest=plan_digest,
        )


class RecipeRegistry:
    """Declarative registry mapping (task, model_family, execution_mode) to TrainingRecipe compilers."""

    def __init__(self) -> None:
        self._recipes: list[TrainingRecipe] = []

    def register(self, recipe: TrainingRecipe) -> None:
        recipe_id = str(getattr(recipe, "recipe_id", "") or "").strip()
        if not recipe_id:
            raise StudioError("DF618", "TrainingRecipe must define a non-empty recipe_id")
        self._recipes = [r for r in self._recipes if r.recipe_id != recipe_id]
        self._recipes.append(recipe)

    def resolve(self, task: str, model_family: str, execution_mode: str) -> TrainingRecipe:
        for recipe in self._recipes:
            if recipe.supports(task, model_family, execution_mode):
                return recipe
        if task == "vlm_sft" and execution_mode == "local_mlx":
            raise StudioError(
                "DF618",
                "VLM training on local_mlx is Preview-only; use local (CUDA), ssh_remote, or colab_api with TRL + PEFT.",
            )
        raise StudioError(
            "DF618",
            f"No training recipe supports task={task!r}, model_family={model_family!r}, execution_mode={execution_mode!r}",
        )

    def compile(
        self,
        *,
        task: str,
        model_family: str,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any] | None = None,
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        recipe = self.resolve(task, model_family, capabilities.execution_mode)
        merged_opts = {"task": task, "model_family": model_family, **dict(options or {})}
        return recipe.compile(
            bundle=bundle,
            capabilities=capabilities,
            options=merged_opts,
            notebook_destination=notebook_destination,
            script_renderer=script_renderer,
            notebook_writer=notebook_writer,
        )

    def recipes(self) -> tuple[str, ...]:
        return tuple(recipe.recipe_id for recipe in self._recipes)


def build_default_recipe_registry() -> RecipeRegistry:
    """Construct the default Studio RecipeRegistry (text baselines + Apache-2.0 TRL VLM)."""
    registry = RecipeRegistry()
    registry.register(TextCausalRecipe())
    registry.register(TextSeq2SeqRecipe())
    registry.register(TextMlxRecipe())
    registry.register(TrlVlmSftRecipe())
    return registry


__all__ = [
    "JobPlan",
    "OutputManifestSpec",
    "RecipeCapabilities",
    "RecipeRegistry",
    "RecipeTask",
    "TextCausalRecipe",
    "TextMlxRecipe",
    "TextSeq2SeqRecipe",
    "TrainingRecipe",
    "TrlVlmSftRecipe",
    "build_default_recipe_registry",
    "compute_plan_digest",
    "verify_output_manifest",
]
