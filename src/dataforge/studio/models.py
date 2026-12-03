"""Domain models and 5-pillar consolidation map for Data-Forge v2 Studio."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ExecutionMode = Literal["colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote"]
VALID_EXECUTION_MODES: tuple[str, ...] = (
    "colab_api",
    "notebook_fallback",
    "local",
    "local_mlx",
    "ssh_remote",
)
LOCAL_EXECUTION_MODES: frozenset[str] = frozenset({"local", "local_mlx"})
SshHostKeyPolicy = Literal["strict", "accept_new"]

_SSH_HOST_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SSH_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]{1,253}$")
_SSH_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SSH_REMOTE_PYTHON_RE = re.compile(r"^[A-Za-z0-9_./~+-]{1,512}$")
_SSH_UNSAFE_REMOTE_DIR_RE = re.compile(r"[\x00\r\n;|&$`'\"\\]")
RunKind = Literal[
    "finetune",
    "steering_extract",
    "steering_eval",
    "steering_bake",
    "adapter_eval",
    "model_export",
    "weight_surgery",
]
BakeMode = Literal["none", "orthogonalize", "bias_shift"]
ExportFormat = Literal["hf_merged", "gguf_q4_k_m", "gguf_q8_0", "gguf_f16", "mlx_4bit", "mlx_8bit"]
LocalDevicePreference = Literal["auto", "cuda", "mps", "cpu"]

STUDIO_PILLARS: dict[str, tuple[str, ...]] = {
    "ingest": (
        "sources",
        "connectors",
        "documents",
        "subtitles",
        "media",
        "segmenters",
        "video",
    ),
    "workbench": (
        "domain",
        "pipeline",
        "executors",
        "artifacts",
        "cache",
        "state",
        "datasets",
        "reviews",
        "studio.pairs",
    ),
    "model_studio": (
        "studio.colab",
        "studio.finetune",
        "studio.steering",
        "studio.service",
        "students",
    ),
    "eval_lab": (
        "studio.steering",
        "studio.service",
    ),
    "app_shell": (
        "cli",
        "desktop",
    ),
}

FROZEN_TRACK_B_MODULES: tuple[str, ...] = (
    "re",
    "plugins",
    "parsers",
    "multiworker",
    "youtube_inbox",
)

DEFAULT_BASE_MODELS: tuple[str, ...] = (
    "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
    "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "unsloth/gemma-2-2b-it-bnb-4bit",
    "facebook/nllb-200-distilled-600M",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
)


class StudioError(RuntimeError):
    """Structured error raised by Data-Forge v2 Studio operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_digest(prefix: str, payload: Any) -> str:
    """Return a deterministic content-addressed identifier."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{prefix}-{digest}"


def require_text(value: object, field_name: str, *, max_chars: int = 8192) -> str:
    """Validate and normalize a required non-empty string."""
    if not isinstance(value, str):
        raise StudioError("DF618", f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_chars or "\x00" in cleaned:
        raise StudioError("DF618", f"{field_name} is empty or out of bounds")
    return cleaned


_MAX_BATCH_EVAL_PROMPTS = 16


def normalize_prompt_batch(prompt: str, prompts: Sequence[str] | None = None) -> list[str]:
    """Validate and normalize single or multi-prompt eval inputs (max 16)."""
    clean_primary = require_text(prompt, "prompt", max_chars=8192)
    if prompts is None:
        return [clean_primary]
    if isinstance(prompts, str):
        raise StudioError("DF618", "prompts must be a sequence of strings")
    cleaned: list[str] = []
    for raw_item in prompts:
        if not isinstance(raw_item, str):
            raise StudioError("DF618", "Each batch prompt must be a string")
        stripped = raw_item.strip()
        if not stripped:
            continue
        if len(stripped) > 4096 or "\x00" in stripped:
            raise StudioError("DF618", "Batch prompt exceeds max length (4096 chars)")
        cleaned.append(stripped)
    if len(cleaned) > _MAX_BATCH_EVAL_PROMPTS:
        raise StudioError(
            "DF618",
            f"Batch evaluation supports at most {_MAX_BATCH_EVAL_PROMPTS} prompts per run",
        )
    return cleaned or [clean_primary]


@dataclass(frozen=True)
class ContrastivePair:
    """Positive vs negative behavioral example used to extract steering vectors."""

    pair_id: str
    trait: str
    prompt: str
    positive_response: str
    negative_response: str
    source_dataset_id: str | None = None
    source_record_id: str | None = None
    tags: tuple[str, ...] = ()
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "trait": self.trait,
            "prompt": self.prompt,
            "positive_response": self.positive_response,
            "negative_response": self.negative_response,
            "source_dataset_id": self.source_dataset_id,
            "source_record_id": self.source_record_id,
            "tags": list(self.tags),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ContrastivePair:
        return cls(
            pair_id=require_text(raw.get("pair_id"), "pair_id", max_chars=128),
            trait=require_text(raw.get("trait"), "trait", max_chars=128),
            prompt=require_text(raw.get("prompt"), "prompt", max_chars=16384),
            positive_response=require_text(
                raw.get("positive_response"), "positive_response", max_chars=16384
            ),
            negative_response=require_text(
                raw.get("negative_response"), "negative_response", max_chars=16384
            ),
            source_dataset_id=(
                str(raw["source_dataset_id"]) if raw.get("source_dataset_id") is not None else None
            ),
            source_record_id=(
                str(raw["source_record_id"]) if raw.get("source_record_id") is not None else None
            ),
            tags=tuple(str(item) for item in raw.get("tags", ())),
            created_at=str(raw.get("created_at") or utc_now_iso()),
        )


@dataclass(frozen=True)
class SftExportBundle:
    """Metadata describing an exported Unsloth-ready SFT JSONL file."""

    bundle_id: str
    dataset_name: str
    format_version: str
    record_count: int
    sft_jsonl_path: str
    source_manifest_id: str | None
    sha256: str
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "dataset_name": self.dataset_name,
            "format_version": self.format_version,
            "record_count": self.record_count,
            "sft_jsonl_path": self.sft_jsonl_path,
            "source_manifest_id": self.source_manifest_id,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class SshHostConfig:
    """Validated SSH remote GPU host profile (contains zero secrets)."""

    host_id: str = "default"
    hostname: str = ""
    port: int = 22
    username: str = "root"
    remote_work_dir: str = "~/dataforge_studio"
    remote_python: str = "python3"
    host_key_policy: SshHostKeyPolicy = "strict"
    known_hosts_path: str = ""
    connect_timeout_s: int = 15

    def __post_init__(self) -> None:
        clean_id = str(self.host_id or "").strip()
        if not _SSH_HOST_ID_RE.fullmatch(clean_id) or clean_id.startswith("-"):
            raise StudioError(
                "DF618",
                "host_id must match [A-Za-z0-9_.-]{1,64} and cannot start with '-'",
            )
        clean_host = str(self.hostname or "").strip()
        if clean_host and (clean_host.startswith("-") or not _SSH_HOSTNAME_RE.fullmatch(clean_host)):
            raise StudioError(
                "DF618",
                "hostname contains invalid characters or starts with '-'",
            )
        if (
            isinstance(self.port, bool)
            or not isinstance(self.port, int)
            or self.port < 1
            or self.port > 65535
        ):
            raise StudioError("DF618", "port must be an integer between 1 and 65535")
        clean_user = str(self.username or "").strip()
        if not _SSH_USERNAME_RE.fullmatch(clean_user) or clean_user.startswith("-"):
            raise StudioError(
                "DF618",
                "username must match [A-Za-z0-9_.-]{1,64} and cannot start with '-'",
            )
        clean_dir = str(self.remote_work_dir or "").strip()
        if (
            not clean_dir
            or len(clean_dir) > 512
            or _SSH_UNSAFE_REMOTE_DIR_RE.search(clean_dir)
            or ".." in posixpath.normpath(clean_dir).split("/")
        ):
            raise StudioError("DF618", "remote_work_dir is empty or contains unsafe characters")
        clean_py = str(self.remote_python or "").strip()
        if not _SSH_REMOTE_PYTHON_RE.fullmatch(clean_py) or clean_py.startswith("-"):
            raise StudioError("DF618", "remote_python contains invalid characters")
        if self.host_key_policy not in {"strict", "accept_new"}:
            raise StudioError("DF618", "host_key_policy must be strict or accept_new")
        clean_kh = str(self.known_hosts_path or "").strip()
        if clean_kh and (
            "\x00" in clean_kh
            or "\r" in clean_kh
            or "\n" in clean_kh
            or len(clean_kh) > 4096
            or not Path(clean_kh).is_absolute()
        ):
            raise StudioError("DF618", "known_hosts_path must be a valid absolute path")
        if (
            isinstance(self.connect_timeout_s, bool)
            or not isinstance(self.connect_timeout_s, int)
            or self.connect_timeout_s < 3
            or self.connect_timeout_s > 120
        ):
            raise StudioError("DF618", "connect_timeout_s must be an integer between 3 and 120")

        object.__setattr__(self, "host_id", clean_id)
        object.__setattr__(self, "hostname", clean_host)
        object.__setattr__(self, "username", clean_user)
        object.__setattr__(self, "remote_work_dir", clean_dir)
        object.__setattr__(self, "remote_python", clean_py)
        object.__setattr__(self, "known_hosts_path", clean_kh)

    def is_configured(self) -> bool:
        return bool(self.hostname)

    def display_target(self) -> str:
        if not self.hostname:
            return "(unconfigured)"
        return f"{self.username}@{self.hostname}:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "hostname": self.hostname,
            "port": self.port,
            "username": self.username,
            "remote_work_dir": self.remote_work_dir,
            "remote_python": self.remote_python,
            "host_key_policy": self.host_key_policy,
            "known_hosts_path": self.known_hosts_path,
            "connect_timeout_s": self.connect_timeout_s,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> SshHostConfig:
        if not isinstance(raw, Mapping):
            return cls()
        raw_port = raw.get("port", 22)
        if isinstance(raw_port, bool):
            raise StudioError("DF618", "port must be an integer between 1 and 65535")
        try:
            port = 22 if raw_port in (None, "") else int(raw_port)
        except (TypeError, ValueError):
            raise StudioError("DF618", "port must be an integer between 1 and 65535") from None
        raw_timeout = raw.get("connect_timeout_s", 15)
        if isinstance(raw_timeout, bool):
            raise StudioError("DF618", "connect_timeout_s must be an integer between 3 and 120")
        try:
            connect_timeout_s = 15 if raw_timeout in (None, "") else int(raw_timeout)
        except (TypeError, ValueError):
            raise StudioError("DF618", "connect_timeout_s must be an integer between 3 and 120") from None
        raw_policy = str(raw.get("host_key_policy") or "strict").strip().lower()
        return cls(
            host_id=str(raw.get("host_id") or "default").strip(),
            hostname=str(raw.get("hostname") or "").strip(),
            port=port,
            username=str(raw.get("username") or "root").strip(),
            remote_work_dir=str(raw.get("remote_work_dir") or "~/dataforge_studio").strip(),
            remote_python=str(raw.get("remote_python") or "python3").strip(),
            host_key_policy=raw_policy,  # type: ignore[arg-type]
            known_hosts_path=str(raw.get("known_hosts_path") or "").strip(),
            connect_timeout_s=connect_timeout_s,
        )


@dataclass(frozen=True)
class ColabConfig:
    """BYO-account Google Colab, local-compute, and SSH remote execution configuration."""

    client_id: str = ""
    default_spec: str = "gpu_t4"
    execution_mode: ExecutionMode = "notebook_fallback"
    byo_account_only: bool = True
    keep_alive: bool = False
    allow_gpu_fallback: bool = False
    local_python: str = ""
    local_device: LocalDevicePreference = "auto"
    idle_timeout_minutes: int = 30
    ssh_host: SshHostConfig = field(default_factory=SshHostConfig)

    def __post_init__(self) -> None:
        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise StudioError(
                "DF618",
                "execution_mode must be colab_api, notebook_fallback, local, local_mlx, or ssh_remote",
            )
        if not self.byo_account_only:
            raise StudioError("DF618", "byo_account_only must remain true under Google Colab ToS")
        if not isinstance(self.default_spec, str) or not self.default_spec.strip():
            raise StudioError("DF618", "default_spec must be a non-empty string")
        if not isinstance(self.local_python, str) or "\x00" in self.local_python or len(self.local_python) > 4096:
            raise StudioError("DF618", "local_python must be a bounded valid path string")
        if self.local_device not in {"auto", "cuda", "mps", "cpu"}:
            raise StudioError("DF618", "local_device must be auto, cuda, mps, or cpu")
        if (
            isinstance(self.idle_timeout_minutes, bool)
            or not isinstance(self.idle_timeout_minutes, int)
            or self.idle_timeout_minutes < 0
            or self.idle_timeout_minutes > 240
        ):
            raise StudioError("DF618", "idle_timeout_minutes must be an integer between 0 and 240")

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "default_spec": self.default_spec,
            "execution_mode": self.execution_mode,
            "byo_account_only": self.byo_account_only,
            "keep_alive": self.keep_alive,
            "allow_gpu_fallback": self.allow_gpu_fallback,
            "local_python": self.local_python,
            "local_device": self.local_device,
            "idle_timeout_minutes": self.idle_timeout_minutes,
            "ssh_host": self.ssh_host.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ColabConfig:
        mode = str(raw.get("execution_mode") or "notebook_fallback")
        local_device = str(raw.get("local_device") or "auto").strip().lower() or "auto"
        raw_idle = raw.get("idle_timeout_minutes", 30)
        if isinstance(raw_idle, bool):
            raise StudioError("DF618", "idle_timeout_minutes must be an integer between 0 and 240")
        if raw_idle is None or raw_idle == "":
            idle_timeout = 30
        else:
            try:
                idle_timeout = int(raw_idle)
            except (TypeError, ValueError):
                raise StudioError("DF618", "idle_timeout_minutes must be an integer between 0 and 240") from None
        return cls(
            client_id=str(raw.get("client_id") or "").strip(),
            default_spec=str(raw.get("default_spec") or "gpu_t4").strip(),
            execution_mode=mode,  # type: ignore[arg-type]
            byo_account_only=bool(raw.get("byo_account_only", True)),
            keep_alive=bool(raw.get("keep_alive", False)),
            allow_gpu_fallback=bool(raw.get("allow_gpu_fallback", False)),
            local_python=str(raw.get("local_python") or "").strip(),
            local_device=local_device,  # type: ignore[arg-type]
            idle_timeout_minutes=idle_timeout,
            ssh_host=SshHostConfig.from_dict(raw.get("ssh_host")),
        )


@dataclass(frozen=True)
class SteeringVectorArtifact:
    """Extracted activation/persona/neuron steering vector metadata."""

    vector_id: str
    trait: str
    base_model: str
    target_layers: tuple[int, ...]
    layer_fraction: float
    pair_count: int
    vector_dim: int
    top_neurons: tuple[dict[str, Any], ...]
    vector_path: str
    notebook_path: str | None = None
    source: str = "colab_or_local"
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "trait": self.trait,
            "base_model": self.base_model,
            "target_layers": list(self.target_layers),
            "layer_fraction": self.layer_fraction,
            "pair_count": self.pair_count,
            "vector_dim": self.vector_dim,
            "top_neurons": list(self.top_neurons),
            "vector_path": self.vector_path,
            "notebook_path": self.notebook_path,
            "source": self.source,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SteeringVectorArtifact:
        return cls(
            vector_id=require_text(raw.get("vector_id"), "vector_id", max_chars=128),
            trait=require_text(raw.get("trait"), "trait", max_chars=128),
            base_model=require_text(raw.get("base_model"), "base_model", max_chars=256),
            target_layers=tuple(int(x) for x in raw.get("target_layers", ())),
            layer_fraction=float(raw.get("layer_fraction", 0.6)),
            pair_count=int(raw.get("pair_count", 0)),
            vector_dim=int(raw.get("vector_dim", 0)),
            top_neurons=tuple(dict(item) for item in raw.get("top_neurons", ())),
            vector_path=str(raw.get("vector_path") or ""),
            notebook_path=(
                str(raw["notebook_path"]) if raw.get("notebook_path") is not None else None
            ),
            source=str(raw.get("source") or "colab_or_local"),
            created_at=str(raw.get("created_at") or utc_now_iso()),
        )


@dataclass(frozen=True)
class SteeringComparisonResult:
    """Side-by-side Base vs Steered vs Fine-tuned evaluation outcome."""

    vector_id: str
    prompt: str
    alpha: float
    bake_mode: BakeMode
    base_output: str
    steered_output: str
    finetuned_output: str | None
    trait_score_base: float
    trait_score_steered: float
    top_neurons: tuple[dict[str, Any], ...]
    execution_mode: ExecutionMode
    mode: str
    notebook_path: str | None = None
    script_path: str | None = None
    batch_results: tuple[dict[str, Any], ...] = ()
    batch_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "prompt": self.prompt,
            "alpha": self.alpha,
            "bake_mode": self.bake_mode,
            "base_output": self.base_output,
            "steered_output": self.steered_output,
            "finetuned_output": self.finetuned_output,
            "trait_score_base": self.trait_score_base,
            "trait_score_steered": self.trait_score_steered,
            "trait_score_delta": round(self.trait_score_steered - self.trait_score_base, 4),
            "top_neurons": list(self.top_neurons),
            "execution_mode": self.execution_mode,
            "mode": self.mode,
            "notebook_path": self.notebook_path,
            "script_path": self.script_path,
            "batch_results": list(self.batch_results),
            "batch_summary": dict(self.batch_summary) if self.batch_summary is not None else None,
        }


@dataclass(frozen=True)
class AdapterComparisonResult:
    """Side-by-side Base vs Fine-tuned LoRA adapter evaluation outcome."""

    run_id: str
    base_model: str
    adapter_zip_path: str
    prompt: str
    base_output: str
    finetuned_output: str
    execution_mode: ExecutionMode
    mode: str
    notebook_path: str | None = None
    script_path: str | None = None
    train_loss: float | None = None
    batch_results: tuple[dict[str, Any], ...] = ()
    batch_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "base_model": self.base_model,
            "adapter_zip_path": self.adapter_zip_path,
            "prompt": self.prompt,
            "base_output": self.base_output,
            "finetuned_output": self.finetuned_output,
            "execution_mode": self.execution_mode,
            "mode": self.mode,
            "notebook_path": self.notebook_path,
            "script_path": self.script_path,
            "train_loss": self.train_loss,
            "batch_results": list(self.batch_results),
            "batch_summary": dict(self.batch_summary) if self.batch_summary is not None else None,
        }


@dataclass(frozen=True)
class StudioRunRecord:
    """Persisted record of a Fine-tune or Steering run."""

    run_id: str
    kind: RunKind
    status: str
    execution_mode: ExecutionMode
    base_model: str
    runtime_spec: str
    created_at: str
    updated_at: str
    config_summary: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    events: tuple[dict[str, Any], ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": self.status,
            "execution_mode": self.execution_mode,
            "base_model": self.base_model,
            "runtime_spec": self.runtime_spec,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "config_summary": dict(self.config_summary),
            "artifacts": dict(self.artifacts),
            "events": list(self.events),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StudioRunRecord:
        return cls(
            run_id=require_text(raw.get("run_id"), "run_id", max_chars=128),
            kind=str(raw.get("kind") or "finetune"),  # type: ignore[arg-type]
            status=str(raw.get("status") or "unknown"),
            execution_mode=str(raw.get("execution_mode") or "notebook_fallback"),  # type: ignore[arg-type]
            base_model=str(raw.get("base_model") or ""),
            runtime_spec=str(raw.get("runtime_spec") or "gpu_t4"),
            created_at=str(raw.get("created_at") or utc_now_iso()),
            updated_at=str(raw.get("updated_at") or utc_now_iso()),
            config_summary=dict(raw.get("config_summary") or {}),
            artifacts={str(k): str(v) for k, v in dict(raw.get("artifacts") or {}).items()},
            events=tuple(dict(item) for item in raw.get("events", ())),
            error=str(raw["error"]) if raw.get("error") is not None else None,
        )


def atomic_write_text(path: Any, text: str) -> None:
    """Atomically write UTF-8 text to disk using a unique temp file."""
    import os
    import threading
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def filter_tags(tags: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize optional tag tuples."""
    if not tags:
        return ()
    cleaned = [item.strip() for item in tags if isinstance(item, str) and item.strip()]
    return tuple(dict.fromkeys(cleaned))
