"""Unified Data-Forge v2 All-in-One Studio orchestration service."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import re
import shlex
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dataforge.desktop.data_pages import DatasetReviewService, DesktopDataError

from .colab import (
    DEFAULT_COLAB_SPECS,
    GPU_FALLBACK_ORDER,
    ColabApiClient,
    ColabTokenStore,
    load_google_desktop_client_json,
    parse_dataforge_events,
    run_loopback_oauth_login,
    to_colab_runtime_key,
)
from .finetune import (
    _SEQ2SEQ_PACKAGES,
    _UNSLOTH_PACKAGES,
    FinetuneJobConfig,
    build_ipynb_notebook,
    default_local_run_hint,
    is_seq2seq_translation_model,
    render_adapter_compare_script,
    render_model_export_script,
    render_unsloth_training_script,
    safe_export_slug,
    write_adapter_compare_notebook,
    write_model_export_notebook,
    write_unsloth_notebook,
)
from .local import (
    StudioRunCancelled,
    probe_local_compute,
    resolve_local_python,
    run_local_script,
    terminate_local_process_tree,
)
from .models import (
    DEFAULT_BASE_MODELS,
    FROZEN_TRACK_B_MODULES,
    STUDIO_PILLARS,
    AdapterComparisonResult,
    BakeMode,
    ColabConfig,
    ExecutionMode,
    ExportFormat,
    LocalDevicePreference,
    SteeringComparisonResult,
    SteeringVectorArtifact,
    StudioError,
    StudioRunRecord,
    atomic_write_text,
    normalize_prompt_batch,
    require_text,
    stable_digest,
    utc_now_iso,
)
from .pairs import (
    StudioPairStore,
    export_unsloth_sft_jsonl,
    import_pairs_from_dataset,
    import_sft_pairs_file,
)
from .steering import (
    render_steering_compare_script,
    render_steering_extract_script,
    write_steering_notebook,
)
from .weights import (
    edit_adapter_weights,
    edit_steering_vector,
    inspect_checkpoint_directory,
    inspect_steering_vector,
    inspect_weights_artifact,
    stream_bake_checkpoint_weights,
)

ColabClientFactory = Callable[[str], ColabApiClient]
LocalRunner = Callable[..., dict[str, Any]]

_ACTIVE_RUN_LOCK = threading.Lock()
_ACTIVE_RUN_HANDLES: dict[tuple[str, str], dict[str, Any]] = {}
_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled"})

_TOKEN_SECRET_RE = re.compile(r"(ya29\.|1//)[A-Za-z0-9\-._~+/]+=*")
_AUTH_HEADER_RE = re.compile(r"(?i)(bearer\s+|client_secret\s*[:=]\s*)\S+")
_USER_HOME_RE = re.compile(r"/(Users|home)/[^/\s'\"]+")


def _sanitize_studio_error(message: str) -> str:
    """Strip local user paths and any OAuth/proxy token patterns from run errors."""
    cleaned = " ".join(str(message or "Studio execution failed").split())
    cleaned = _TOKEN_SECRET_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _USER_HOME_RE.sub(r"/\1/[USER]", cleaned)
    if len(cleaned) > 320:
        return cleaned[:317] + "..."
    return cleaned


def _to_jupyter_contents_path(remote_path: str, *, in_colab: bool) -> str:
    clean = remote_path.lstrip("/")
    if in_colab:
        return clean if clean.startswith("content/") else f"content/{clean}"
    return clean.removeprefix("content/")


_EXPORT_DIRECT_DOWNLOAD_CAP_BYTES = 512 * 1024 * 1024


def _extract_bake_warning(events: Sequence[Mapping[str, Any]]) -> str:
    baked_ev = next(
        (ev for ev in reversed(events) if isinstance(ev, Mapping) and ev.get("stage") == "weights_baked"),
        {},
    )
    return str(baked_ev.get("warning") or "").strip()


def _build_eval_batch(
    comp_ev: Mapping[str, Any],
    fallback_rows: Sequence[Mapping[str, Any]],
    *,
    is_steering: bool,
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    raw_batch = comp_ev.get("batch_results")
    rows: list[dict[str, Any]] = []
    if isinstance(raw_batch, list) and raw_batch:
        for idx, item in enumerate(raw_batch):
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            row.setdefault("index", idx)
            rows.append(row)
    if not rows:
        rows = [dict(r) for r in fallback_rows]

    n = len(rows)
    changed_count = sum(1 for r in rows if bool(r.get("changed")))
    changed_pct = round(100.0 * changed_count / max(1, n), 1)
    summary: dict[str, Any] = {
        "prompt_count": n,
        "evaluated_count": n,
        "changed_count": changed_count,
        "changed_vs_base_pct": changed_pct,
    }
    if is_steering:
        mean_base = round(sum(float(r.get("trait_score_base", 0.0)) for r in rows) / max(1, n), 4)
        mean_steered = round(
            sum(float(r.get("trait_score_steered", 0.0)) for r in rows) / max(1, n), 4
        )
        summary.update(
            {
                "mean_trait_score_base": mean_base,
                "mean_trait_score_steered": mean_steered,
                "mean_trait_score_delta": round(mean_steered - mean_base, 4),
            }
        )
    else:
        summary.update(
            {
                "mean_base_chars": round(
                    sum(len(str(r.get("base_output") or "")) for r in rows) / max(1, n), 1
                ),
                "mean_finetuned_chars": round(
                    sum(len(str(r.get("finetuned_output") or "")) for r in rows) / max(1, n), 1
                ),
            }
        )
    return tuple(rows), summary


class StudioService:
    """Coordinates Ingest -> Workbench -> Colab Fine-tune + Steering -> Eval Lab."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        colab_client_factory: ColabClientFactory | None = None,
        local_runner: LocalRunner | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.studio_dir = self.workspace / "studio"
        self.runs_dir = self.studio_dir / "runs"
        self.vectors_dir = self.studio_dir / "vectors"
        self.notebooks_dir = self.studio_dir / "notebooks"
        self.scripts_dir = self.studio_dir / "scripts"
        self.exports_dir = self.studio_dir / "exports"
        self.config_path = self.studio_dir / "config.json"
        self.active_runtime_path = self.studio_dir / "active_colab_runtime.json"
        self.scratchpad_dir = self.studio_dir / "scratchpad"
        self.token_store = ColabTokenStore(self.workspace)
        self.pair_store = StudioPairStore(self.workspace)
        self._colab_client_factory = colab_client_factory or (
            lambda token: ColabApiClient(token)
        )
        self._local_runner = local_runner or run_local_script

    def get_config(self) -> ColabConfig:
        if not self.config_path.is_file():
            return ColabConfig()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ColabConfig()
        return ColabConfig.from_dict(raw)

    def _save_config(self, config: ColabConfig) -> None:
        atomic_write_text(
            self.config_path,
            json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    def _save_run(self, run: StudioRunRecord) -> None:
        atomic_write_text(
            self.runs_dir / f"{run.run_id}.json",
            json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    def _save_vector(self, vector: SteeringVectorArtifact) -> None:
        atomic_write_text(
            self.vectors_dir / f"{vector.vector_id}.json",
            json.dumps(vector.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    def _load_vector(self, vector_id: str) -> SteeringVectorArtifact:
        clean_id = require_text(vector_id, "vector_id", max_chars=128)
        path = self.vectors_dir / f"{clean_id}.json"
        if not path.is_file():
            raise StudioError("DF475", f"Unknown steering vector: {clean_id}")
        return SteeringVectorArtifact.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def _load_run(self, run_id: str) -> StudioRunRecord:
        clean_id = require_text(run_id, "run_id", max_chars=128)
        if Path(clean_id).name != clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
            raise StudioError("DF618", f"Invalid run_id: {clean_id}")
        path = self.runs_dir / f"{clean_id}.json"
        if not path.is_file():
            raise StudioError("DF102", f"Unknown studio run: {clean_id}")
        return StudioRunRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def _load_active_runtime(self) -> dict[str, Any] | None:
        if not self.active_runtime_path.is_file():
            return None
        try:
            raw = json.loads(self.active_runtime_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return dict(raw) if isinstance(raw, Mapping) else None

    def _save_active_runtime(self, payload: Mapping[str, Any] | None) -> None:
        if payload is None:
            with contextlib.suppress(OSError):
                self.active_runtime_path.unlink(missing_ok=True)
            return
        atomic_write_text(
            self.active_runtime_path,
            json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n",
        )
        with contextlib.suppress(OSError):
            os.chmod(self.studio_dir, 0o700)
            os.chmod(self.active_runtime_path, 0o600)

    def _redacted_active_runtime(self, cfg: ColabConfig | None = None) -> dict[str, Any]:
        resolved_cfg = cfg or self.get_config()
        timeout_min = resolved_cfg.idle_timeout_minutes
        raw = self._load_active_runtime()
        if not raw or not str(raw.get("runtime_name") or "").strip():
            return {
                "active": False,
                "runtime_name": "",
                "spec_id": "",
                "started_at": None,
                "last_used_at": None,
                "idle_timeout_minutes": timeout_min,
                "idle_seconds": 0,
                "expires_in_seconds": timeout_min * 60 if timeout_min > 0 else None,
                "expired": False,
            }
        started_at = str(raw.get("started_at") or "").strip() or None
        last_used_at = str(raw.get("last_used_at") or started_at or "").strip() or None
        idle_seconds = 0
        if last_used_at:
            try:
                parsed = datetime.fromisoformat(last_used_at.replace("Z", "+00:00"))
                idle_seconds = max(0, int((datetime.now(UTC) - parsed).total_seconds()))
            except ValueError:
                idle_seconds = 0
        timeout_secs = timeout_min * 60
        expires_in = max(0, timeout_secs - idle_seconds) if timeout_min > 0 else None
        expired = timeout_min > 0 and idle_seconds >= timeout_secs
        short_name = str(raw.get("runtime_name") or "").strip().rsplit("/", 1)[-1]
        return {
            "active": True,
            "runtime_name": short_name,
            "spec_id": str(raw.get("spec_id") or resolved_cfg.default_spec),
            "started_at": started_at,
            "last_used_at": last_used_at,
            "idle_timeout_minutes": timeout_min,
            "idle_seconds": idle_seconds,
            "expires_in_seconds": expires_in,
            "expired": expired,
        }

    def _oauth_checklist(
        self,
        cfg: ColabConfig,
        token_status: Mapping[str, Any],
        active_runtime: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        has_client_id = bool(cfg.client_id)
        is_connected = bool(token_status.get("connected"))
        runtime_ready = cfg.execution_mode == "local" or (has_client_id and is_connected)
        client_suffix = cfg.client_id[-12:] if len(cfg.client_id) > 12 else cfg.client_id
        return [
            {
                "id": "client_id",
                "ok": has_client_id,
                "detail": f"Configured (*{client_suffix})" if has_client_id else "Add Google Desktop OAuth Client ID",
            },
            {
                "id": "sign_in",
                "ok": is_connected,
                "detail": (
                    f"Active until {token_status.get('expires_at')}"
                    if is_connected and token_status.get("expires_at")
                    else ("Authenticated" if is_connected else "Sign in with Google BYO account")
                ),
            },
            {
                "id": "runtime_ready",
                "ok": runtime_ready,
                "detail": (
                    f"Warm session: {active_runtime.get('spec_id') or cfg.default_spec}"
                    if active_runtime.get("active")
                    else (
                        f"Local mode ({cfg.local_device})"
                        if cfg.execution_mode == "local"
                        else (f"Ready ({cfg.default_spec})" if runtime_ready else "Complete OAuth setup")
                    )
                ),
            },
        ]

    def colab_status(self) -> dict[str, Any]:
        cfg = self.get_config()
        token_status = self.token_store.redacted_status()
        active_runtime = self._redacted_active_runtime(cfg)
        return {
            **cfg.to_dict(),
            **token_status,
            "oauth_ready": bool(cfg.client_id),
            "specs_count": len(DEFAULT_COLAB_SPECS),
            "active_runtime": active_runtime,
            "oauth_checklist": self._oauth_checklist(cfg, token_status, active_runtime),
        }

    def colab_configure(
        self,
        *,
        client_id: str | None = None,
        default_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
        allow_gpu_fallback: bool | None = None,
        local_python: str | None = None,
        local_device: LocalDevicePreference | None = None,
        idle_timeout_minutes: int | None = None,
    ) -> dict[str, Any]:
        prev = self.get_config()
        resolved_client_id = prev.client_id if client_id is None else client_id.strip()
        resolved_spec = (
            prev.default_spec
            if default_spec is None
            else require_text(default_spec, "default_spec", max_chars=64)
        )
        resolved_mode: ExecutionMode = (
            prev.execution_mode if execution_mode is None else execution_mode
        )
        resolved_local_py = prev.local_python if local_python is None else str(local_python).strip()
        resolved_local_dev = (
            prev.local_device
            if local_device is None
            else (str(local_device).strip().lower() or "auto")
        )
        resolved_idle_timeout = (
            prev.idle_timeout_minutes if idle_timeout_minutes is None else idle_timeout_minutes
        )
        cfg = ColabConfig(
            client_id=resolved_client_id,
            default_spec=resolved_spec,
            execution_mode=resolved_mode,
            byo_account_only=True,
            keep_alive=False,
            allow_gpu_fallback=(
                prev.allow_gpu_fallback
                if allow_gpu_fallback is None
                else bool(allow_gpu_fallback)
            ),
            local_python=resolved_local_py,
            local_device=resolved_local_dev,  # type: ignore[arg-type]
            idle_timeout_minutes=resolved_idle_timeout,
        )
        self._save_config(cfg)
        return self.colab_status()

    def local_probe(self, *, python_executable: str = "") -> dict[str, Any]:
        cfg = self.get_config()
        target_py = str(python_executable or "").strip() or cfg.local_python
        report = probe_local_compute(target_py)
        return {
            **report,
            "configured_local_python": cfg.local_python,
            "configured_local_device": cfg.local_device,
            "execution_mode": cfg.execution_mode,
        }

    def colab_login(
        self,
        *,
        client_id: str | None = None,
        client_secret: str = "",
        client_id_file: str | Path | None = None,
        open_browser: bool = True,
        timeout_s: int = 180,
        readonly: bool = False,
        transport: Any = None,
        on_authorize_url: Callable[[str], None] | None = None,
        server_factory: Any = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        resolved_secret = client_secret.strip()
        saved_oauth = self.workspace / ".secrets" / "google_oauth_client.json"
        if client_id_file is not None:
            resolved_id, file_secret = load_google_desktop_client_json(client_id_file)
            if not resolved_secret:
                resolved_secret = file_secret
            atomic_write_text(
                saved_oauth,
                json.dumps(
                    {"installed": {"client_id": resolved_id, "client_secret": resolved_secret}},
                    indent=2,
                )
                + "\n",
            )
            os.chmod(saved_oauth.parent, 0o700)
            os.chmod(saved_oauth, 0o600)
        else:
            resolved_id = (client_id or cfg.client_id).strip()
            if saved_oauth.is_file():
                try:
                    saved_id, saved_secret = load_google_desktop_client_json(saved_oauth)
                    if not resolved_id:
                        resolved_id = saved_id
                    if resolved_id == saved_id and not resolved_secret:
                        resolved_secret = saved_secret
                except StudioError:
                    pass
        if not resolved_id:
            raise StudioError(
                "DF618",
                "Provide --client-id-file (Google Desktop OAuth JSON) or --client-id",
            )
        run_loopback_oauth_login(
            workspace=self.workspace,
            client_id=resolved_id,
            client_secret=resolved_secret,
            readonly=readonly,
            open_browser=open_browser,
            timeout_s=timeout_s,
            transport=transport,
            on_authorize_url=on_authorize_url,
            server_factory=server_factory,
        )
        updated = ColabConfig(
            client_id=resolved_id,
            default_spec=cfg.default_spec,
            execution_mode="colab_api",
            byo_account_only=True,
            keep_alive=False,
            allow_gpu_fallback=cfg.allow_gpu_fallback,
            local_python=cfg.local_python,
            local_device=cfg.local_device,
            idle_timeout_minutes=cfg.idle_timeout_minutes,
        )
        self._save_config(updated)
        return self.colab_status()

    def colab_disconnect(self, *, suppress_errors: bool = True) -> dict[str, Any]:
        """Release any warm interactive Colab runtime and clear cached session state."""
        cfg = self.get_config()
        raw = self._load_active_runtime()
        full_name = str(raw.get("runtime_name") or "").strip() if raw else ""
        short_name = full_name.rsplit("/", 1)[-1]
        had_active = bool(full_name)
        if full_name:
            token: str | None = None
            try:
                token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
            except StudioError:
                if not suppress_errors:
                    raise
            if token:
                client = self._colab_client_factory(token)
                self._release_colab_runtime(
                    client=client,
                    token=token,
                    runtime_name=full_name,
                    suppress_errors=suppress_errors,
                )
        self._save_active_runtime(None)
        return {
            "disconnected": had_active,
            "runtime_name": short_name,
            "colab_status": self.colab_status(),
        }

    def colab_exec_cell(
        self,
        *,
        code: str,
        execution_mode: str = "",
        runtime_spec: str = "",
        timeout_s: int = 120,
        reset_runtime: bool = False,
    ) -> dict[str, Any]:
        """Execute an interactive Python scratchpad cell on warm Colab runtime or local Python."""
        if not isinstance(code, str) or "\x00" in code or not code.strip() or len(code) > 65536:
            raise StudioError("DF618", "code must be a non-empty Python snippet up to 65536 chars")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, int)
            or timeout_s < 5
            or timeout_s > 600
        ):
            raise StudioError("DF618", "timeout_s must be an integer between 5 and 600")
        cfg = self.get_config()
        mode_clean = (execution_mode or "").strip()
        if mode_clean and mode_clean not in {"colab_api", "notebook_fallback", "local"}:
            raise StudioError("DF618", "execution_mode must be colab_api, notebook_fallback, or local")
        effective_mode = mode_clean or cfg.execution_mode
        resolved_spec = (runtime_spec or "").strip() or cfg.default_spec

        redacted = self._redacted_active_runtime(cfg)
        if reset_runtime or (redacted.get("active") and redacted.get("expired")):
            self.colab_disconnect(suppress_errors=True)
        elif effective_mode == "colab_api" and redacted.get("active") and redacted.get("spec_id") != resolved_spec:
            self.colab_disconnect(suppress_errors=True)

        started_ms = time.monotonic()
        if effective_mode == "colab_api":
            res = self._exec_scratchpad_colab(
                cfg=cfg,
                code=code,
                spec_id=resolved_spec,
                timeout_s=timeout_s,
            )
            elapsed_ms = max(1, int((time.monotonic() - started_ms) * 1000))
            return {
                "ok": bool(res["ok"]),
                "execution_mode": effective_mode,
                "runtime_spec": res["spec_id"],
                "reused_runtime": bool(res["reused"]),
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "events": res["events"],
                "duration_ms": elapsed_ms,
                "active_runtime": self._redacted_active_runtime(cfg),
            }

        res = self._exec_scratchpad_local(cfg=cfg, code=code, timeout_s=timeout_s)
        elapsed_ms = max(1, int((time.monotonic() - started_ms) * 1000))
        return {
            "ok": bool(res["ok"]),
            "execution_mode": effective_mode,
            "runtime_spec": f"local_{cfg.local_device}",
            "reused_runtime": False,
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "events": res["events"],
            "duration_ms": elapsed_ms,
            "active_runtime": self._redacted_active_runtime(cfg),
        }

    def _exec_scratchpad_colab(
        self,
        *,
        cfg: ColabConfig,
        code: str,
        spec_id: str,
        timeout_s: int = 120,
    ) -> dict[str, Any]:
        token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        if not token:
            raise StudioError(
                "DF618",
                "Google Colab OAuth is not connected. Sign in with `dforge studio colab-login` or pass `--mode local`.",
            )
        client = self._colab_client_factory(token)
        cached = self._load_active_runtime()
        reused = False
        res: dict[str, Any] | None = None
        resolved_spec_id = spec_id

        if (
            cached
            and str(cached.get("spec_id") or "") == spec_id
            and isinstance(cached.get("connection_info"), Mapping)
            and str(cached.get("runtime_name") or "").strip()
        ):
            try:
                res = client.execute_code_on_jupyter(
                    dict(cached["connection_info"]),
                    code,
                    job_tag="scratchpad_cell",
                    timeout_s=float(timeout_s),
                )
                reused = True
                self._save_active_runtime(
                    {
                        **cached,
                        "last_used_at": utc_now_iso(),
                    }
                )
            except StudioError:
                self.colab_disconnect(suppress_errors=True)
                cached = None

        if res is None:
            fallback_keys: list[dict[str, str]] | None = None
            primary_key = to_colab_runtime_key(spec_id)
            if cfg.allow_gpu_fallback and primary_key["variant"] == "VARIANT_GPU":
                candidates = [cand for cand in GPU_FALLBACK_ORDER if cand != spec_id]
                if candidates:
                    fallback_keys = [to_colab_runtime_key(cand) for cand in candidates]
            runtime = client.create_runtime(primary_key, fallback_specs=fallback_keys)
            resolved_spec_id = str(runtime.get("_resolved_spec_id") or spec_id)
            runtime_name = str(runtime.get("name") or "").strip()
            conn_info = runtime.get("connectionInfo")
            if not runtime_name or not isinstance(conn_info, Mapping):
                if runtime_name:
                    with contextlib.suppress(StudioError):
                        client.delete_runtime(runtime_name)
                raise StudioError("DF099", "Colab runtime missing connection info")
            now_iso = utc_now_iso()
            self._save_active_runtime(
                {
                    "runtime_name": runtime_name,
                    "spec_id": resolved_spec_id,
                    "started_at": now_iso,
                    "last_used_at": now_iso,
                    "connection_info": dict(conn_info),
                }
            )
            res = client.execute_code_on_jupyter(
                dict(conn_info),
                code,
                job_tag="scratchpad_cell",
                timeout_s=float(timeout_s),
            )
            self._save_active_runtime(
                {
                    "runtime_name": runtime_name,
                    "spec_id": resolved_spec_id,
                    "started_at": now_iso,
                    "last_used_at": utc_now_iso(),
                    "connection_info": dict(conn_info),
                }
            )

        stdout = str(res.get("stdout") or "").replace("\x00", "")[:65536]
        ws_stderr = str(res.get("stderr") or "").replace("\x00", "").strip()
        ws_err = str(res.get("error") or "").replace("\x00", "").strip()
        raw_result = res.get("result")
        result_err = ""
        if isinstance(raw_result, Mapping):
            err_name = str(raw_result.get("ename") or "").strip()
            err_val = str(raw_result.get("evalue") or "").strip()
            if err_name or err_val:
                result_err = f"{err_name}: {err_val}".strip(": ")
        kernel_err = ws_err or result_err
        stderr_parts: list[str] = []
        if ws_stderr:
            stderr_parts.append(ws_stderr)
        for part in (ws_err, result_err):
            if part and not any(part in existing for existing in stderr_parts):
                stderr_parts.append(part)
        stderr = "\n".join(stderr_parts)[:65536]
        events = list(res.get("events") or parse_dataforge_events(stdout))
        status_ok = str(res.get("status") or "ok").lower() == "ok" and not kernel_err
        return {
            "ok": status_ok,
            "spec_id": resolved_spec_id,
            "reused": reused,
            "stdout": stdout,
            "stderr": stderr,
            "events": events,
        }

    def _exec_scratchpad_local(
        self,
        *,
        cfg: ColabConfig,
        code: str,
        timeout_s: int,
    ) -> dict[str, Any]:
        python_exe = resolve_local_python(cfg.local_python)
        if not python_exe and not getattr(sys, "frozen", False) and sys.executable:
            python_exe = sys.executable
        if not python_exe:
            raise StudioError(
                "DF618",
                "No local Python interpreter found. Configure Local Python or select Colab API mode.",
            )
        self.scratchpad_dir.mkdir(parents=True, exist_ok=True)
        script_path = self.scratchpad_dir / "scratchpad_cell.py"
        atomic_write_text(script_path, code.rstrip() + "\n")
        try:
            completed = subprocess.run(
                [python_exe, str(script_path)],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            return {
                "ok": False,
                "stdout": out_s.replace("\x00", "")[:65536],
                "stderr": f"Scratchpad execution timed out after {timeout_s}s.",
                "events": parse_dataforge_events(out_s),
            }
        except OSError as exc:
            raise StudioError("DF099", f"Local scratchpad launch failed: {exc}") from None
        stdout = (completed.stdout or "").replace("\x00", "")[:65536]
        stderr = (completed.stderr or "").replace("\x00", "")[:65536]
        return {
            "ok": completed.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "events": parse_dataforge_events(stdout),
        }

    def export_colab_notebook(
        self,
        *,
        base_model: str,
        manifest_artifact_id: str = "",
        epochs: str = "1",
        lora_r: str = "16",
        learning_rate: str = "0.0002",
        runtime_spec: str = "",
        vaccine_vector_id: str = "",
        lisa_layers: str = "",
        scratchpad_code: str = "",
    ) -> dict[str, Any]:
        """Generate and save a standalone nbformat 4.5 Colab notebook for Studio fine-tuning."""
        clean_model = require_text(base_model, "base_model", max_chars=256)
        cfg = self.get_config()
        resolved_spec = (runtime_spec or "").strip() or cfg.default_spec
        try:
            epochs_i = int((epochs or "1").strip() or "1")
            lora_r_i = int((lora_r or "16").strip() or "16")
            lr_f = float((learning_rate or "0.0002").strip() or "0.0002")
            lisa_i = int((lisa_layers or "0").strip() or "0")
        except ValueError:
            raise StudioError("DF618", "epochs, lora_r, learning_rate, and lisa_layers must be numeric") from None
        if epochs_i < 1 or lora_r_i < 1 or not math.isfinite(lr_f) or lr_f <= 0 or lisa_i < 0:
            raise StudioError("DF618", "Notebook hyperparameters are out of valid range")

        slug = safe_export_slug(clean_model.split("/")[-1], fallback="dataforge_colab")
        dataset_name = "sft_dataset.jsonl"
        if manifest_artifact_id.strip():
            with contextlib.suppress(StudioError, DesktopDataError):
                bundle = export_unsloth_sft_jsonl(
                    self.workspace,
                    manifest_artifact_id=manifest_artifact_id.strip(),
                )
                dataset_name = Path(bundle.sft_jsonl_path).name

        vaccine_path: str | None = None
        if vaccine_vector_id.strip():
            with contextlib.suppress(StudioError):
                vaccine_path = self._load_vector(vaccine_vector_id.strip()).vector_path

        ft_cfg = FinetuneJobConfig(
            base_model=clean_model,
            sft_jsonl_path=dataset_name,
            output_name=slug,
            epochs=epochs_i,
            lora_r=lora_r_i,
            learning_rate=lr_f,
            runtime_spec=resolved_spec,
            vaccine_vector_path=vaccine_path,
            lisa_layers=lisa_i,
        )
        script_text = render_unsloth_training_script(ft_cfg, remote_dataset_path=dataset_name)
        is_seq2seq = is_seq2seq_translation_model(clean_model)
        pip_pkgs = " ".join(_SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"))
        cells: list[tuple[str, str]] = [
            (
                "markdown",
                (
                    f"# DataForge Studio: Colab Fine-Tune (`{slug}`)\n\n"
                    f"- **Base model:** `{clean_model}`\n"
                    f"- **Target runtime:** `{resolved_spec}` | **Epochs:** `{epochs_i}` | **LoRA r:** `{lora_r_i}` | **LR:** `{lr_f}`"
                ),
            ),
            (
                "code",
                f"!nvidia-smi\n%pip install -q {pip_pkgs}\n",
            ),
            ("code", script_text),
        ]
        if scratchpad_code.strip():
            cells.append(("code", scratchpad_code.rstrip() + "\n"))

        filename = f"{slug}_colab.ipynb"
        notebook = build_ipynb_notebook(filename, cells)
        notebook_json = json.dumps(notebook, indent=2, ensure_ascii=False) + "\n"
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)
        dest = self.notebooks_dir / filename
        atomic_write_text(dest, notebook_json)
        return {
            "filename": filename,
            "relative_path": f"studio/notebooks/{filename}",
            "cell_count": len(cells),
            "notebook_json": notebook_json,
        }

    def colab_list_specs(self) -> dict[str, Any]:
        cfg = self.get_config()
        if cfg.execution_mode == "colab_api":
            try:
                token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
            except StudioError as exc:
                return {
                    "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
                    "source": "cached_catalog",
                    "warning": _sanitize_studio_error(exc.message),
                }
            if token:
                try:
                    client = self._colab_client_factory(token)
                    live_specs = client.list_runtime_specs()
                    if live_specs:
                        return {"specs": live_specs, "source": "live_api"}
                except StudioError as exc:
                    return {
                        "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
                        "source": "cached_catalog",
                        "warning": _sanitize_studio_error(exc.message),
                    }
        return {
            "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
            "source": "cached_catalog",
        }

    def import_sft_file(
        self,
        *,
        source_path: str | Path,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Import a .jsonl, .csv, or .tsv SFT pairs file directly into a verified M11 dataset."""
        return import_sft_pairs_file(
            self.workspace,
            source_path,
            display_name=display_name,
        )

    def pairs_list(self, *, trait: str | None = None) -> dict[str, Any]:
        pairs = self.pair_store.list_pairs(trait=trait)
        traits = sorted({item.trait for item in self.pair_store.list_pairs()})
        return {
            "pairs": [item.to_dict() for item in pairs],
            "traits": traits,
            "total": len(pairs),
        }

    def pairs_add(
        self,
        *,
        trait: str,
        prompt: str,
        positive_response: str,
        negative_response: str,
        tags: Sequence[str] = (),
    ) -> dict[str, Any]:
        pair, created = self.pair_store.add_pair(
            trait=trait,
            prompt=prompt,
            positive_response=positive_response,
            negative_response=negative_response,
            tags=tags,
        )
        return {"pair": pair.to_dict(), "created": created}

    def pairs_delete(self, *, pair_id: str) -> dict[str, Any]:
        deleted = self.pair_store.delete_pair(pair_id)
        return {"pair_id": pair_id, "deleted": deleted}

    def pairs_from_dataset(
        self,
        *,
        manifest_artifact_id: str,
        trait: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        return import_pairs_from_dataset(
            self.workspace,
            manifest_artifact_id,
            trait=trait,
            limit=limit,
        )

    def vectors_list(self) -> dict[str, Any]:
        if not self.vectors_dir.is_dir():
            return {"vectors": []}
        vectors = [
            SteeringVectorArtifact.from_dict(json.loads(path.read_text(encoding="utf-8"))).to_dict()
            for path in sorted(self.vectors_dir.glob("*.json"))
        ]
        vectors.sort(key=lambda item: item["created_at"], reverse=True)
        return {"vectors": vectors}

    def runs_list(self) -> dict[str, Any]:
        if not self.runs_dir.is_dir():
            return {"runs": []}
        runs = [
            StudioRunRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))).to_dict()
            for path in sorted(self.runs_dir.glob("*.json"))
        ]
        runs.sort(key=lambda item: item["updated_at"], reverse=True)
        return {"runs": runs}

    def cancel_run(self, *, run_id: str) -> dict[str, Any]:
        """Cancel an active Studio run, terminate any local worker, and persist terminal state."""
        clean_id = require_text(run_id, "run_id", max_chars=128)
        run = self._load_run(clean_id)
        if run.status in _TERMINAL_RUN_STATUSES:
            return {"run": run.to_dict(), "already_terminal": True}

        key = (str(self.workspace.resolve()), clean_id)
        with _ACTIVE_RUN_LOCK:
            handle = _ACTIVE_RUN_HANDLES.get(key)
            proc = handle.get("proc") if handle is not None else None
            if handle is not None:
                handle["cancel_event"].set()
        if proc is not None:
            terminate_local_process_tree(proc)

        events = list(run.events)
        if not events or events[-1].get("stage") != "cancelled":
            events.append({"stage": "cancelled", "message": "Cancelled by user"})
            if len(events) > 50:
                del events[:-50]
        updated = StudioRunRecord(
            run_id=run.run_id,
            kind=run.kind,
            status="cancelled",
            execution_mode=run.execution_mode,
            base_model=run.base_model,
            runtime_spec=run.runtime_spec,
            created_at=run.created_at,
            updated_at=utc_now_iso(),
            config_summary=dict(run.config_summary),
            artifacts=dict(run.artifacts),
            events=tuple(events),
            error=run.error,
        )
        self._save_run(updated)
        return {"run": updated.to_dict(), "already_terminal": False}

    def overview(self) -> dict[str, Any]:
        datasets: list[dict[str, Any]] = []
        state_db = self.workspace / "state" / "dataforge.sqlite"
        artifacts_dir = self.workspace / "artifacts"
        if state_db.is_file() and artifacts_dir.is_dir():
            try:
                page = DatasetReviewService(state_db, artifacts_dir).dataset_list(
                    limit="20",
                    cursor="",
                )
                datasets = list(page.get("datasets", []))
            except DesktopDataError:
                datasets = []
        pairs = self.pair_store.list_pairs()
        vectors = self.vectors_list()["vectors"]
        runs = self.runs_list()["runs"]
        colab_st = self.colab_status()
        return {
            "pillars": {k: list(v) for k, v in STUDIO_PILLARS.items()},
            "frozen_modules": list(FROZEN_TRACK_B_MODULES),
            "base_models": list(DEFAULT_BASE_MODELS),
            "colab": colab_st,
            "local": {
                "local_python": colab_st.get("local_python", ""),
                "local_device": colab_st.get("local_device", "auto"),
            },
            "datasets": datasets,
            "counts": {
                "datasets": len(datasets),
                "pairs": len(pairs),
                "vectors": len(vectors),
                "runs": len(runs),
            },
            "vectors": vectors,
            "runs": runs[:20],
        }

    def _resolve_execution(self, requested_mode: ExecutionMode | None) -> tuple[ExecutionMode, str | None]:
        cfg = self.get_config()
        mode: ExecutionMode = requested_mode or cfg.execution_mode
        if mode not in {"colab_api", "notebook_fallback", "local"}:
            raise StudioError("DF618", "execution_mode must be colab_api, notebook_fallback, or local")
        if mode in {"notebook_fallback", "local"}:
            return mode, None
        token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        return mode, token

    def _run_local_compute(
        self,
        *,
        uploads: Sequence[tuple[str, bytes]],
        script: str,
        job_tag: str,
        download_dir: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        on_process_start: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        work_dir = self.studio_dir / "local_work" / job_tag
        kwargs: dict[str, Any] = {
            "script": script,
            "work_dir": work_dir,
            "uploads": uploads,
            "python_executable": cfg.local_python,
            "job_tag": job_tag,
            "device_preference": cfg.local_device,
            "download_dir": download_dir,
            "on_stage": on_stage,
            "on_event": on_event,
        }
        try:
            params = inspect.signature(self._local_runner).parameters
            accepts_var_kw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            if cancel_event is not None and (accepts_var_kw or "cancel_event" in params):
                kwargs["cancel_event"] = cancel_event
            if on_process_start is not None and (accepts_var_kw or "on_process_start" in params):
                kwargs["on_process_start"] = on_process_start
        except (TypeError, ValueError):
            pass
        return self._local_runner(**kwargs)

    def _run_remote_colab(
        self,
        *,
        token: str,
        spec_id: str,
        uploads: Sequence[tuple[str, bytes]],
        script: str,
        job_tag: str,
        download_dir: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        allow_gpu_fallback: bool = False,
    ) -> dict[str, Any]:
        client = self._colab_client_factory(token)
        if on_stage is not None:
            on_stage("allocating_gpu")
        primary_key = to_colab_runtime_key(spec_id)
        fallback_keys: list[dict[str, str]] | None = None
        if allow_gpu_fallback and primary_key["variant"] == "VARIANT_GPU":
            eligible_ids: set[str] | None = None
            with contextlib.suppress(StudioError):
                specs = client.list_runtime_specs()
                if specs:
                    eligible_ids = {
                        str(item.get("spec_id") or "")
                        for item in specs
                        if item.get("eligible") is True
                    }
            candidates = [
                cand
                for cand in GPU_FALLBACK_ORDER
                if cand != spec_id and (eligible_ids is None or cand in eligible_ids)
            ]
            if candidates:
                fallback_keys = [to_colab_runtime_key(cand) for cand in candidates]
        try:
            runtime = client.create_runtime(primary_key, fallback_specs=fallback_keys)
        except StudioError as exc:
            upper = exc.message.upper()
            transient = any(
                marker in upper
                for marker in ("NO_RUNTIMES", "RESOURCE_EXHAUSTED", "HTTP 429", "HTTP 503", "UNAVAILABLE")
            )
            if transient and not allow_gpu_fallback:
                raise StudioError(
                    exc.code,
                    f"{exc.message} — Enable Auto GPU fallback or select another eligible GPU (e.g. gpu_t4_highmem, gpu_l4).",
                ) from None
            raise
        resolved_spec_id = str(runtime.get("_resolved_spec_id") or spec_id)
        runtime_name = str(runtime.get("name") or "")
        connection_info = runtime.get("connectionInfo")
        if not isinstance(connection_info, Mapping):
            if runtime_name:
                with contextlib.suppress(StudioError):
                    client.delete_runtime(runtime_name)
            raise StudioError("DF099", "Colab runtime missing connectionInfo")
        had_error = False
        try:
            base_url = str(connection_info.get("url") or connection_info.get("baseUrl") or "").lower()
            in_colab = "colab.dev" in base_url
            if on_stage is not None:
                on_stage("uploading_dataset")
            for remote_name, content in uploads:
                target_path = _to_jupyter_contents_path(remote_name, in_colab=in_colab)
                client.upload_file_to_jupyter(connection_info, target_path, content)
            if on_stage is not None:
                on_stage("running_training")
            res = client.execute_code_on_jupyter(
                connection_info,
                script,
                job_tag=job_tag,
                on_event=on_event,
            )
            downloaded: dict[str, str] = {}
            if download_dir is not None:
                events = res.get("events") or ()
                targets: list[tuple[str, str]] = []
                completed_ev = next(
                    (
                        ev
                        for ev in reversed(events)
                        if isinstance(ev, Mapping) and ev.get("stage") == "training_completed"
                    ),
                    {},
                )
                for local_key, remote_key in (
                    ("adapter_zip_path", "adapter_zip_path"),
                    ("training_summary_path", "summary_path"),
                ):
                    remote_p = completed_ev.get(remote_key)
                    if isinstance(remote_p, str) and remote_p.strip():
                        targets.append((local_key, remote_p))
                extracted_ev = next(
                    (
                        ev
                        for ev in reversed(events)
                        if isinstance(ev, Mapping) and ev.get("stage") == "steering_extracted"
                    ),
                    {},
                )
                vec_remote_p = extracted_ev.get("vector_json_path")
                if isinstance(vec_remote_p, str) and vec_remote_p.strip():
                    targets.append(("vector_json_path", vec_remote_p))
                exported_ev = next(
                    (
                        ev
                        for ev in reversed(events)
                        if isinstance(ev, Mapping) and ev.get("stage") == "model_exported"
                    ),
                    {},
                )
                modelfile_p = exported_ev.get("modelfile_path")
                if isinstance(modelfile_p, str) and modelfile_p.strip():
                    targets.append(("modelfile_path", modelfile_p))
                export_remote_p = exported_ev.get("artifact_path")
                export_size = exported_ev.get("size_bytes")
                if isinstance(export_remote_p, str) and export_remote_p.strip():
                    # shortcut: direct Jupyter download capped at 512 MiB, upgrade to chunked/Drive streaming for >=1B FP16 models
                    if (
                        isinstance(export_size, int)
                        and not isinstance(export_size, bool)
                        and export_size > _EXPORT_DIRECT_DOWNLOAD_CAP_BYTES
                    ):
                        res["download_skipped_reason"] = "artifact_exceeds_512mib_direct_download_cap"
                        res["remote_artifact_path"] = export_remote_p
                    else:
                        targets.append(("exported_model_path", export_remote_p))

                if targets:
                    if on_stage is not None:
                        if completed_ev:
                            on_stage("downloading_adapter")
                        elif exported_ev:
                            on_stage("downloading_artifacts")
                        else:
                            on_stage("downloading_artifacts")
                    download_dir.mkdir(parents=True, exist_ok=True)
                    for local_key, remote_p in targets:
                        jpath = _to_jupyter_contents_path(remote_p, in_colab=in_colab)
                        raw_bytes = client.download_file_from_jupyter(connection_info, jpath)
                        local_path = download_dir / Path(remote_p).name
                        tmp_path = local_path.with_name(
                            f".{local_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                        )
                        tmp_path.write_bytes(raw_bytes)
                        tmp_path.replace(local_path)
                        downloaded[local_key] = str(local_path)
            if downloaded:
                res["downloaded_artifacts"] = downloaded
            res["resolved_runtime_spec"] = resolved_spec_id
            res["gpu_auto_shutdown"] = True
            return res
        except Exception:
            had_error = True
            raise
        finally:
            if runtime_name:
                self._release_colab_runtime(
                    client=client,
                    token=token,
                    runtime_name=runtime_name,
                    suppress_errors=had_error,
                )

    def _record_failed_colab_run(
        self,
        *,
        run_id: str,
        kind: str,
        execution_mode: ExecutionMode,
        base_model: str,
        runtime_spec: str,
        created_at: str,
        config_summary: dict[str, Any],
        artifacts: dict[str, Any],
        error: str,
    ) -> StudioRunRecord:
        failed_run = StudioRunRecord(
            run_id=run_id,
            kind=kind,  # type: ignore[arg-type]
            status="failed",
            execution_mode=execution_mode,
            base_model=base_model,
            runtime_spec=runtime_spec,
            created_at=created_at,
            updated_at=utc_now_iso(),
            config_summary=config_summary,
            artifacts=artifacts,
            error=_sanitize_studio_error(error),
        )
        self._save_run(failed_run)
        return failed_run

    @staticmethod
    def _apply_colab_runtime_metadata(
        summary: dict[str, Any],
        *,
        requested_spec: str,
        remote_res: Mapping[str, Any],
    ) -> str:
        final_spec = str(remote_res.get("resolved_runtime_spec") or requested_spec)
        if remote_res.get("local_compute"):
            summary["local_compute"] = True
            summary["gpu_auto_shutdown"] = False
            return final_spec
        summary["gpu_auto_shutdown"] = bool(remote_res.get("gpu_auto_shutdown"))
        if final_spec != requested_spec:
            summary["requested_runtime_spec"] = requested_spec
            summary["gpu_fallback_used"] = True
        return final_spec

    def _release_colab_runtime(
        self,
        *,
        client: ColabApiClient,
        token: str,
        runtime_name: str,
        suppress_errors: bool,
    ) -> None:
        """Delete the ephemeral Colab runtime right after execution, refreshing expired tokens if needed."""
        try:
            client.delete_runtime(runtime_name)
            return
        except StudioError:
            cfg_now = self.get_config()
            fresh_token: str | None = None
            with contextlib.suppress(StudioError):
                fresh_token = self.token_store.ensure_fresh_access_token(
                    client_id=cfg_now.client_id,
                    within_seconds=4000,
                )
            if fresh_token and fresh_token != token:
                try:
                    self._colab_client_factory(fresh_token).delete_runtime(runtime_name)
                    return
                except StudioError:
                    if suppress_errors:
                        return
                    raise
            if not suppress_errors:
                raise

    def finetune_launch(
        self,
        *,
        base_model: str,
        manifest_artifact_id: str | None = None,
        records: Sequence[Mapping[str, Any]] | None = None,
        epochs: int = 1,
        lora_r: int = 16,
        learning_rate: float = 2e-4,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
        vaccine_vector_id: str | None = None,
        output_name: str | None = None,
        lisa_layers: int = 0,
        async_mode: bool = False,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        resolved_mode, token = self._resolve_execution(execution_mode)
        resolved_spec = (
            f"local_{cfg.local_device}"
            if resolved_mode == "local"
            else (runtime_spec or cfg.default_spec)
        )

        sft_bundle = export_unsloth_sft_jsonl(
            self.workspace,
            manifest_artifact_id=manifest_artifact_id,
            records=records,
        )
        vaccine_vec_path: str | None = None
        if vaccine_vector_id:
            vec = self._load_vector(vaccine_vector_id)
            vaccine_vec_path = vec.vector_path

        now = utc_now_iso()
        run_id = stable_digest(
            "ft",
            {
                "base_model": base_model,
                "sft_sha": sft_bundle.sha256,
                "epochs": epochs,
                "lora_r": lora_r,
                "lr": learning_rate,
                "lisa_layers": int(lisa_layers),
                "ts": now,
            },
        )
        resolved_out_name = output_name or run_id
        ft_cfg = FinetuneJobConfig(
            base_model=base_model,
            sft_jsonl_path=sft_bundle.sft_jsonl_path,
            output_name=resolved_out_name,
            epochs=epochs,
            lora_r=lora_r,
            learning_rate=learning_rate,
            runtime_spec=resolved_spec,
            vaccine_vector_path=vaccine_vec_path,
            lisa_layers=int(lisa_layers),
        )
        script_text = render_unsloth_training_script(ft_cfg, execution_mode=resolved_mode)
        script_path = self.scripts_dir / f"{run_id}_unsloth.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_unsloth_notebook(ft_cfg, self.notebooks_dir / f"{run_id}_unsloth.ipynb")

        artifacts: dict[str, str] = {
            "sft_jsonl_path": sft_bundle.sft_jsonl_path,
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
        }
        base_cfg_summary: dict[str, Any] = {
            "epochs": epochs,
            "lora_r": lora_r,
            "learning_rate": learning_rate,
            "record_count": sft_bundle.record_count,
            "vaccine_vector_id": vaccine_vector_id,
        }
        if int(lisa_layers) > 0:
            base_cfg_summary["lisa_layers"] = int(lisa_layers)

        def _make_record(
            cur_status: str,
            *,
            events: tuple[dict[str, Any], ...] = (),
            extra_artifacts: Mapping[str, str] | None = None,
            error: str | None = None,
            actual_runtime_spec: str | None = None,
            gpu_auto_shutdown: bool = False,
            local_compute: bool = False,
        ) -> StudioRunRecord:
            merged_artifacts = dict(artifacts)
            if extra_artifacts:
                merged_artifacts.update(extra_artifacts)
            merged_summary = dict(base_cfg_summary)
            final_runtime_spec = resolved_spec
            if local_compute:
                merged_summary["local_compute"] = True
                merged_summary["gpu_auto_shutdown"] = False
                if actual_runtime_spec:
                    final_runtime_spec = actual_runtime_spec
            else:
                if actual_runtime_spec and actual_runtime_spec != resolved_spec:
                    final_runtime_spec = actual_runtime_spec
                    merged_summary["requested_runtime_spec"] = resolved_spec
                    merged_summary["gpu_fallback_used"] = True
                if gpu_auto_shutdown:
                    merged_summary["gpu_auto_shutdown"] = True
            completed_ev = next(
                (
                    ev
                    for ev in reversed(events)
                    if isinstance(ev, Mapping) and ev.get("stage") == "training_completed"
                ),
                {},
            )
            if "train_loss" in completed_ev:
                merged_summary["train_loss"] = completed_ev["train_loss"]
            else:
                step_ev = next(
                    (
                        ev
                        for ev in reversed(events)
                        if isinstance(ev, Mapping)
                        and ev.get("stage") == "train_step"
                        and isinstance(ev.get("loss"), (int, float))
                    ),
                    None,
                )
                if step_ev is not None:
                    merged_summary["train_loss"] = step_ev["loss"]
            if "train_rows" in completed_ev:
                merged_summary["train_rows"] = completed_ev["train_rows"]
            rec = StudioRunRecord(
                run_id=run_id,
                kind="finetune",
                status=cur_status,
                execution_mode=resolved_mode,
                base_model=base_model,
                runtime_spec=final_runtime_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=merged_summary,
                artifacts=merged_artifacts,
                events=events,
                error=error,
            )
            self._save_run(rec)
            return rec

        can_execute_live = (resolved_mode == "colab_api" and bool(token)) or (resolved_mode == "local")
        if can_execute_live:
            uploads: list[tuple[str, bytes]] = [
                (
                    Path(sft_bundle.sft_jsonl_path).name,
                    Path(sft_bundle.sft_jsonl_path).read_bytes(),
                )
            ]
            if vaccine_vec_path and Path(vaccine_vec_path).is_file():
                uploads.append((Path(vaccine_vec_path).name, Path(vaccine_vec_path).read_bytes()))
            download_dir = self.studio_dir / "adapters" / run_id

            def _execute_live(
                on_stage_cb: Callable[[str], None] | None = None,
                on_event_cb: Callable[[dict[str, Any]], None] | None = None,
                cancel_event: threading.Event | None = None,
                on_process_start: Callable[[Any], None] | None = None,
            ) -> dict[str, Any]:
                if resolved_mode == "local":
                    return self._run_local_compute(
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                        download_dir=download_dir,
                        on_stage=on_stage_cb,
                        on_event=on_event_cb,
                        cancel_event=cancel_event,
                        on_process_start=on_process_start,
                    )
                return self._run_remote_colab(
                    token=str(token),
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script_text,
                    job_tag=run_id,
                    download_dir=download_dir,
                    on_stage=on_stage_cb,
                    on_event=on_event_cb,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                )

            if async_mode:
                live_events: list[dict[str, Any]] = []
                initial_stage = "running_training" if resolved_mode == "local" else "allocating_gpu"
                stage_state = {"status": initial_stage}
                live_lock = threading.Lock()
                run_key = (str(self.workspace.resolve()), run_id)
                cancel_event = threading.Event()
                handle: dict[str, Any] = {"cancel_event": cancel_event, "proc": None}
                with _ACTIVE_RUN_LOCK:
                    _ACTIVE_RUN_HANDLES[run_key] = handle
                initial_run = _make_record(initial_stage, local_compute=(resolved_mode == "local"))

                def _on_process_start(proc: Any) -> None:
                    terminate_now = False
                    with _ACTIVE_RUN_LOCK:
                        handle["proc"] = proc
                        if cancel_event.is_set():
                            terminate_now = True
                    if terminate_now:
                        terminate_local_process_tree(proc)

                def _is_cancelled() -> bool:
                    if cancel_event.is_set():
                        return True
                    with contextlib.suppress(StudioError, OSError, json.JSONDecodeError):
                        if self._load_run(run_id).status == "cancelled":
                            cancel_event.set()
                            return True
                    return False

                def _on_stage(stage: str) -> None:
                    with live_lock:
                        if _is_cancelled():
                            return
                        stage_state["status"] = stage
                        _make_record(
                            stage,
                            events=tuple(live_events),
                            local_compute=(resolved_mode == "local"),
                        )

                def _on_event(ev: dict[str, Any]) -> None:
                    with live_lock:
                        if _is_cancelled():
                            return
                        live_events.append(dict(ev))
                        if len(live_events) > 50:
                            del live_events[:-50]
                        _make_record(
                            stage_state["status"],
                            events=tuple(live_events),
                            local_compute=(resolved_mode == "local"),
                        )

                def _save_cancelled() -> None:
                    cancelled_events = list(live_events)
                    if not cancelled_events or cancelled_events[-1].get("stage") != "cancelled":
                        cancelled_events.append({"stage": "cancelled", "message": "Cancelled by user"})
                        if len(cancelled_events) > 50:
                            del cancelled_events[:-50]
                    _make_record(
                        "cancelled",
                        events=tuple(cancelled_events),
                        local_compute=(resolved_mode == "local"),
                    )

                def _worker() -> None:
                    try:
                        remote_res = _execute_live(
                            on_stage_cb=_on_stage,
                            on_event_cb=_on_event,
                            cancel_event=cancel_event,
                            on_process_start=_on_process_start,
                        )
                        events = tuple(remote_res.get("events") or live_events)
                        downloaded = remote_res.get("downloaded_artifacts")
                        with live_lock:
                            if _is_cancelled():
                                _save_cancelled()
                                return
                            _make_record(
                                "completed",
                                events=events,
                                extra_artifacts=downloaded if isinstance(downloaded, Mapping) else None,
                                actual_runtime_spec=str(remote_res.get("resolved_runtime_spec") or resolved_spec),
                                gpu_auto_shutdown=bool(remote_res.get("gpu_auto_shutdown")),
                                local_compute=bool(remote_res.get("local_compute") or resolved_mode == "local"),
                            )
                    except StudioRunCancelled:
                        with live_lock:
                            _save_cancelled()
                    except Exception as exc:  # noqa: BLE001 - sanitize remote/local error into run record.
                        with live_lock:
                            if _is_cancelled():
                                _save_cancelled()
                                return
                            _make_record(
                                "failed",
                                events=tuple(live_events),
                                error=_sanitize_studio_error(str(exc)),
                                local_compute=(resolved_mode == "local"),
                            )
                    finally:
                        with _ACTIVE_RUN_LOCK:
                            _ACTIVE_RUN_HANDLES.pop(run_key, None)

                threading.Thread(
                    target=_worker,
                    name=f"dataforge-studio-{run_id}",
                    daemon=True,
                ).start()
                return {
                    "run": initial_run.to_dict(),
                    "sft_bundle": sft_bundle.to_dict(),
                    "requires_oauth_for_live_api": False,
                }

            try:
                remote_res = _execute_live()
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=run_id,
                    kind="finetune",
                    execution_mode=resolved_mode,
                    base_model=base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(base_cfg_summary),
                    artifacts=dict(artifacts),
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            downloaded = remote_res.get("downloaded_artifacts")
            run = _make_record(
                "completed",
                events=events,
                extra_artifacts=downloaded if isinstance(downloaded, Mapping) else None,
                actual_runtime_spec=str(remote_res.get("resolved_runtime_spec") or resolved_spec),
                gpu_auto_shutdown=bool(remote_res.get("gpu_auto_shutdown")),
                local_compute=bool(remote_res.get("local_compute") or resolved_mode == "local"),
            )
            return {
                "run": run.to_dict(),
                "sft_bundle": sft_bundle.to_dict(),
                "requires_oauth_for_live_api": False,
            }

        requires_oauth = resolved_mode == "colab_api" and not token
        run = _make_record("ready_for_colab_notebook")
        return {
            "run": run.to_dict(),
            "sft_bundle": sft_bundle.to_dict(),
            "requires_oauth_for_live_api": requires_oauth,
        }

    def steering_extract(
        self,
        *,
        base_model: str,
        trait: str,
        layer_fraction: float = 0.6,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        clean_trait = require_text(trait, "trait", max_chars=128)
        resolved_mode, token = self._resolve_execution(execution_mode)
        resolved_spec = (
            f"local_{cfg.local_device}"
            if resolved_mode == "local"
            else (runtime_spec or cfg.default_spec)
        )
        pairs = self.pair_store.list_pairs(trait=clean_trait)
        if not pairs:
            raise StudioError(
                "DF618",
                f"No contrastive pairs found for trait '{clean_trait}'. Add or import pairs first.",
            )

        pairs_path = self.pair_store.export_contrastive_jsonl(trait=clean_trait)
        script_text = render_steering_extract_script(
            base_model=base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=clean_trait,
            layer_fraction=layer_fraction,
            execution_mode=resolved_mode,
        )
        now = utc_now_iso()
        vector_id = stable_digest(
            "vec",
            {
                "trait": clean_trait,
                "base_model": base_model,
                "layer_fraction": round(float(layer_fraction), 3),
                "pair_ids": [p.pair_id for p in pairs],
            },
        )
        run_id = stable_digest("stx", {"vector_id": vector_id, "ts": now})
        script_path = self.scripts_dir / f"{run_id}_extract.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_steering_notebook(
            base_model=base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=clean_trait,
            destination=self.notebooks_dir / f"{run_id}_steering.ipynb",
            layer_fraction=layer_fraction,
            sample_prompt=pairs[0].prompt,
        )
        raw_vector_path = self.vectors_dir / "weights" / f"{vector_id}.json"

        top_neurons: tuple[dict[str, Any], ...] = ()
        target_layers: tuple[int, ...] = ()
        vector_dim = 0
        source = "notebook_fallback_pending_gpu"
        status = "ready_for_colab_notebook"
        events: tuple[dict[str, Any], ...] = ()
        requires_oauth = False
        run_summary: dict[str, Any] = {
            "trait": clean_trait,
            "layer_fraction": float(layer_fraction),
            "pair_count": len(pairs),
            "vector_id": vector_id,
        }
        run_artifacts: dict[str, Any] = {
            "pairs_jsonl_path": str(pairs_path),
            "vector_path": str(raw_vector_path),
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
        }

        if (resolved_mode == "colab_api" and token) or resolved_mode == "local":
            uploads = [(pairs_path.name, pairs_path.read_bytes())]
            try:
                if resolved_mode == "local":
                    remote_res = self._run_local_compute(
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                        download_dir=self.vectors_dir / "weights",
                    )
                else:
                    remote_res = self._run_remote_colab(
                        token=str(token),
                        spec_id=resolved_spec,
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                        download_dir=self.vectors_dir / "weights",
                        allow_gpu_fallback=cfg.allow_gpu_fallback,
                    )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=run_id,
                    kind="steering_extract",
                    execution_mode=resolved_mode,
                    base_model=base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(run_summary),
                    artifacts=dict(run_artifacts),
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            resolved_spec = self._apply_colab_runtime_metadata(
                run_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            extracted = next(
                (ev for ev in events if ev.get("stage") == "steering_extracted"),
                {},
            )
            dl_vec_path = (remote_res.get("downloaded_artifacts") or {}).get("vector_json_path")
            dl_payload: dict[str, Any] = {}
            if isinstance(dl_vec_path, str) and dl_vec_path:
                dl_file = Path(dl_vec_path)
                if dl_file.is_file():
                    try:
                        loaded = json.loads(dl_file.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            dl_payload = loaded
                    except (OSError, json.JSONDecodeError):
                        dl_payload = {}

            dl_layers = dl_payload.get("target_layers")
            if isinstance(dl_layers, list) and dl_layers:
                target_layers = tuple(int(x) for x in dl_layers)
            else:
                target_layers = (int(extracted.get("layer_index", 16)),)

            vector_vals = dl_payload.get("vector")
            if not isinstance(vector_vals, list) or not vector_vals:
                vector_vals = extracted.get("vector", [])
            if not isinstance(vector_vals, list):
                vector_vals = []

            raw_neurons = dl_payload.get("top_neurons")
            if not isinstance(raw_neurons, list) or not raw_neurons:
                raw_neurons = extracted.get("top_neurons", [])
            top_neurons = tuple(
                dict(item) for item in raw_neurons if isinstance(item, Mapping)
            )
            vector_dim = int(
                dl_payload.get("vector_dim")
                or extracted.get("vector_dim")
                or len(vector_vals)
                or 2048
            )
            vec_payload: dict[str, Any] = {
                "vector_id": vector_id,
                "trait": clean_trait,
                "base_model": base_model,
                "layer_fraction": float(layer_fraction),
                "pair_count": len(pairs),
                "vector_dim": vector_dim,
                "target_layers": list(target_layers),
                "top_neurons": list(top_neurons),
                "vector": vector_vals,
            }
            for diag_key in ("raw_diff_norm", "mean_hidden_norm"):
                diag_val = dl_payload.get(diag_key)
                if diag_val is None:
                    diag_val = extracted.get(diag_key)
                if isinstance(diag_val, (int, float)) and not isinstance(diag_val, bool):
                    rounded = round(float(diag_val), 6)
                    vec_payload[diag_key] = rounded
                    run_summary[diag_key] = rounded
            atomic_write_text(
                raw_vector_path,
                json.dumps(vec_payload, indent=2, ensure_ascii=False) + "\n",
            )
            if isinstance(dl_vec_path, str) and dl_vec_path and Path(dl_vec_path) != raw_vector_path:
                Path(dl_vec_path).unlink(missing_ok=True)
            source = "local_compute_live" if resolved_mode == "local" else "colab_api_live"
            status = "completed"
        else:
            if resolved_mode == "colab_api":
                requires_oauth = True
            atomic_write_text(
                raw_vector_path,
                json.dumps(
                    {
                        "vector_id": vector_id,
                        "trait": clean_trait,
                        "status": "pending_colab_execution",
                        "target_layers": [],
                        "pair_count": len(pairs),
                    },
                    indent=2,
                )
                + "\n",
            )

        vector = SteeringVectorArtifact(
            vector_id=vector_id,
            trait=clean_trait,
            base_model=base_model,
            target_layers=target_layers,
            layer_fraction=float(layer_fraction),
            pair_count=len(pairs),
            vector_dim=vector_dim,
            top_neurons=top_neurons,
            vector_path=str(raw_vector_path),
            notebook_path=str(nb_path),
            source=source,
            created_at=now,
        )
        self._save_vector(vector)

        run = StudioRunRecord(
            run_id=run_id,
            kind="steering_extract",
            status=status,
            execution_mode=resolved_mode,
            base_model=base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=run_summary,
            artifacts=run_artifacts,
            events=events,
        )
        self._save_run(run)
        return {
            "vector": vector.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": requires_oauth,
        }

    def steering_compare(
        self,
        *,
        vector_id: str,
        prompt: str,
        prompts: Sequence[str] | None = None,
        alpha: float = 1.0,
        bake_mode: BakeMode = "none",
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        vec = self._load_vector(vector_id)
        eval_prompts = normalize_prompt_batch(prompt, prompts)
        clean_prompt = eval_prompts[0]
        if isinstance(alpha, bool):
            raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")
        alpha_val = float(alpha)
        if not math.isfinite(alpha_val) or not -20.0 <= alpha_val <= 20.0:
            raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")
        if bake_mode not in {"none", "orthogonalize", "bias_shift"}:
            raise StudioError("DF618", "bake_mode must be none, orthogonalize, or bias_shift")
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        resolved_spec = f"local_{cfg.local_device}" if resolved_mode == "local" else cfg.default_spec

        script_text = render_steering_compare_script(
            base_model=vec.base_model,
            vector_path=vec.vector_path,
            prompt=clean_prompt,
            prompts=eval_prompts,
            alpha=alpha_val,
            bake_mode=bake_mode,
            execution_mode=resolved_mode,
        )
        now = utc_now_iso()
        run_id = stable_digest(
            "cmp",
            {
                "vector_id": vec.vector_id,
                "prompt": clean_prompt,
                "prompt_count": len(eval_prompts),
                "alpha": alpha_val,
                "ts": now,
            },
        )
        script_path = self.scripts_dir / f"{run_id}_compare.py"
        atomic_write_text(script_path, script_text)

        pairs = self.pair_store.list_pairs(trait=vec.trait)
        pairs_path = (
            self.pair_store.export_contrastive_jsonl(trait=vec.trait)
            if pairs
            else Path(vec.vector_path)
        )
        nb_path = write_steering_notebook(
            base_model=vec.base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=vec.trait,
            destination=self.notebooks_dir / f"{run_id}_compare.ipynb",
            layer_fraction=vec.layer_fraction,
            sample_prompt=clean_prompt,
            prompts=eval_prompts,
            alpha=alpha_val,
            bake_mode=bake_mode,
        )

        if (resolved_mode == "colab_api" and token) or resolved_mode == "local":
            inspected_vec = inspect_steering_vector(vec.vector_path, meta=vec.to_dict())
            if not inspected_vec.get("has_dense_vector"):
                raise StudioError(
                    "DF618",
                    "Steering vector lacks dense weights; extract on GPU before live compare.",
                )
            compare_kind = "steering_bake" if bake_mode != "none" else "steering_eval"
            compare_summary: dict[str, Any] = {
                "vector_id": vec.vector_id,
                "alpha": alpha_val,
                "bake_mode": bake_mode,
                "prompt_count": len(eval_prompts),
            }
            compare_artifacts: dict[str, Any] = {
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
            }
            uploads = [(Path(vec.vector_path).name, Path(vec.vector_path).read_bytes())]
            try:
                if resolved_mode == "local":
                    remote_res = self._run_local_compute(
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                    )
                else:
                    remote_res = self._run_remote_colab(
                        token=str(token),
                        spec_id=resolved_spec,
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                        allow_gpu_fallback=cfg.allow_gpu_fallback,
                    )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=run_id,
                    kind=compare_kind,
                    execution_mode=resolved_mode,
                    base_model=vec.base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(compare_summary),
                    artifacts=dict(compare_artifacts),
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            final_spec = self._apply_colab_runtime_metadata(
                compare_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            comp_ev = next(
                (ev for ev in events if ev.get("stage") == "comparison_completed"),
                {},
            )
            bake_warning = _extract_bake_warning(events)
            if bake_warning:
                compare_summary["bake_warning"] = bake_warning
            base_out_0 = str(comp_ev.get("base_output") or "")
            steered_out_0 = str(comp_ev.get("steered_output") or "")
            score_base_0 = float(comp_ev.get("trait_score_base", 0.0))
            score_steered_0 = float(comp_ev.get("trait_score_steered", 0.0))
            fallback_row = {
                "index": 0,
                "prompt": clean_prompt,
                "base_output": base_out_0,
                "steered_output": steered_out_0,
                "trait_score_base": round(score_base_0, 4),
                "trait_score_steered": round(score_steered_0, 4),
                "trait_score_delta": round(score_steered_0 - score_base_0, 4),
                "changed": base_out_0.strip() != steered_out_0.strip(),
            }
            batch_rows, batch_summary = _build_eval_batch(comp_ev, [fallback_row], is_steering=True)
            comparison = SteeringComparisonResult(
                vector_id=vec.vector_id,
                prompt=clean_prompt,
                alpha=alpha_val,
                bake_mode=bake_mode,
                base_output=base_out_0,
                steered_output=steered_out_0,
                finetuned_output=(
                    str(comp_ev["finetuned_output"])
                    if comp_ev.get("finetuned_output") is not None
                    else None
                ),
                trait_score_base=score_base_0,
                trait_score_steered=score_steered_0,
                top_neurons=tuple(vec.top_neurons),
                execution_mode=resolved_mode,
                mode="live_local" if resolved_mode == "local" else "live_colab",
                notebook_path=str(nb_path),
                script_path=str(script_path),
                batch_results=batch_rows,
                batch_summary=batch_summary,
            )
            run = StudioRunRecord(
                run_id=run_id,
                kind=compare_kind,
                status="completed",
                execution_mode=resolved_mode,
                base_model=vec.base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=compare_summary,
                artifacts=compare_artifacts,
                events=events,
            )
            self._save_run(run)
            return {
                "comparison": comparison.to_dict(),
                "run": run.to_dict(),
                "requires_oauth_for_live_api": False,
            }

        # Honest dry-run preview when Colab OAuth is not active (no fabricated model text)
        base_score = 0.0
        steered_score = round(alpha_val * 1.0, 4)
        sample_pos = pairs[0].positive_response if pairs else "(no sample pair)"
        sample_neg = pairs[0].negative_response if pairs else "(no sample pair)"
        dry_base = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or run the generated .ipynb "
            f"to evaluate {vec.base_model} live]\nReference unsteered trait pattern: {sample_neg}"
        )
        dry_steered = (
            "[DRY-RUN PREVIEW — Expected shift for trait "
            f"'{vec.trait}' at alpha={alpha_val:+.2f}, bake={bake_mode}]\n"
            f"Target aligned pattern: {sample_pos}"
        )
        dry_rows = [
            {
                "index": idx,
                "prompt": p_item,
                "base_output": dry_base,
                "steered_output": dry_steered,
                "trait_score_base": base_score,
                "trait_score_steered": steered_score,
                "trait_score_delta": round(steered_score - base_score, 4),
                "changed": True,
            }
            for idx, p_item in enumerate(eval_prompts)
        ]
        batch_rows, batch_summary = _build_eval_batch({}, dry_rows, is_steering=True)
        comparison = SteeringComparisonResult(
            vector_id=vec.vector_id,
            prompt=clean_prompt,
            alpha=alpha_val,
            bake_mode=bake_mode,
            base_output=dry_base,
            steered_output=dry_steered,
            finetuned_output=None,
            trait_score_base=base_score,
            trait_score_steered=steered_score,
            top_neurons=vec.top_neurons,
            execution_mode=resolved_mode,
            mode="dry_run_preview",
            notebook_path=str(nb_path),
            script_path=str(script_path),
            batch_results=batch_rows,
            batch_summary=batch_summary,
        )
        run = StudioRunRecord(
            run_id=run_id,
            kind="steering_bake" if bake_mode != "none" else "steering_eval",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=vec.base_model,
            runtime_spec=cfg.default_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary={
                "vector_id": vec.vector_id,
                "alpha": alpha_val,
                "bake_mode": bake_mode,
                "prompt_count": len(eval_prompts),
            },
            artifacts={"notebook_path": str(nb_path), "script_path": str(script_path)},
        )
        self._save_run(run)
        return {
            "comparison": comparison.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }

    def adapter_compare(
        self,
        *,
        run_id: str,
        prompt: str,
        prompts: Sequence[str] | None = None,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        source_run = self._load_run(run_id)
        if source_run.kind != "finetune":
            raise StudioError("DF618", f"Run {source_run.run_id} is not a finetune run")
        adapter_zip_raw = source_run.artifacts.get("adapter_zip_path")
        if not adapter_zip_raw:
            raise StudioError(
                "DF102",
                f"Fine-tune run {source_run.run_id} does not have a downloaded LoRA adapter .zip",
            )
        adapter_path = Path(adapter_zip_raw)
        try:
            st = adapter_path.lstat()
        except OSError:
            raise StudioError("DF102", f"Adapter archive not found: {adapter_zip_raw}") from None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or adapter_path.suffix.lower() != ".zip":
            raise StudioError("DF102", f"Adapter archive must be a regular .zip file: {adapter_zip_raw}")

        eval_prompts = normalize_prompt_batch(prompt, prompts)
        clean_prompt = eval_prompts[0]
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        resolved_spec = (
            f"local_{cfg.local_device}"
            if resolved_mode == "local"
            else (runtime_spec or cfg.default_spec)
        )

        train_loss: float | None = None
        raw_loss = source_run.config_summary.get("train_loss")
        if isinstance(raw_loss, (int, float)):
            train_loss = float(raw_loss)
        else:
            summary_raw = source_run.artifacts.get("training_summary_path")
            if summary_raw and Path(summary_raw).is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
                    summary_data = json.loads(Path(summary_raw).read_text(encoding="utf-8"))
                    if isinstance(summary_data, Mapping) and isinstance(summary_data.get("train_loss"), (int, float)):
                        train_loss = float(summary_data["train_loss"])

        now = utc_now_iso()
        eval_run_id = stable_digest(
            "eval",
            {
                "source_run_id": source_run.run_id,
                "prompt": clean_prompt,
                "prompt_count": len(eval_prompts),
                "ts": now,
            },
        )
        script_text = render_adapter_compare_script(
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            prompts=eval_prompts,
            execution_mode=resolved_mode,
        )
        script_path = self.scripts_dir / f"{eval_run_id}_adapter_compare.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_adapter_compare_notebook(
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            prompts=eval_prompts,
            destination=self.notebooks_dir / f"{eval_run_id}_adapter_compare.ipynb",
        )

        if (resolved_mode == "colab_api" and token) or resolved_mode == "local":
            uploads = [(adapter_path.name, adapter_path.read_bytes())]
            try:
                if resolved_mode == "local":
                    remote_res = self._run_local_compute(
                        uploads=uploads,
                        script=script_text,
                        job_tag=eval_run_id,
                    )
                else:
                    remote_res = self._run_remote_colab(
                        token=str(token),
                        spec_id=resolved_spec,
                        uploads=uploads,
                        script=script_text,
                        job_tag=eval_run_id,
                        allow_gpu_fallback=cfg.allow_gpu_fallback,
                    )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=eval_run_id,
                    kind="adapter_eval",
                    execution_mode=resolved_mode,
                    base_model=source_run.base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary={
                        "source_run_id": source_run.run_id,
                        "prompt_count": len(eval_prompts),
                    },
                    artifacts={
                        "adapter_zip_path": str(adapter_path),
                        "notebook_path": str(nb_path),
                        "script_path": str(script_path),
                    },
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            comp_ev = next(
                (ev for ev in events if ev.get("stage") == "adapter_comparison_completed"),
                {},
            )
            eval_summary: dict[str, Any] = {
                "source_run_id": source_run.run_id,
                "prompt_count": len(eval_prompts),
            }
            final_spec = self._apply_colab_runtime_metadata(
                eval_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            base_out_0 = str(comp_ev.get("base_output") or "")
            ft_out_0 = str(comp_ev.get("finetuned_output") or "")
            fallback_row = {
                "index": 0,
                "prompt": clean_prompt,
                "base_output": base_out_0,
                "finetuned_output": ft_out_0,
                "changed": base_out_0.strip() != ft_out_0.strip(),
            }
            batch_rows, batch_summary = _build_eval_batch(comp_ev, [fallback_row], is_steering=False)
            comparison = AdapterComparisonResult(
                run_id=source_run.run_id,
                base_model=source_run.base_model,
                adapter_zip_path=str(adapter_path),
                prompt=clean_prompt,
                base_output=base_out_0,
                finetuned_output=ft_out_0,
                execution_mode=resolved_mode,
                mode="live_local" if resolved_mode == "local" else "live_colab",
                notebook_path=str(nb_path),
                script_path=str(script_path),
                train_loss=train_loss,
                batch_results=batch_rows,
                batch_summary=batch_summary,
            )
            run = StudioRunRecord(
                run_id=eval_run_id,
                kind="adapter_eval",
                status="completed",
                execution_mode=resolved_mode,
                base_model=source_run.base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=eval_summary,
                artifacts={
                    "adapter_zip_path": str(adapter_path),
                    "notebook_path": str(nb_path),
                    "script_path": str(script_path),
                },
                events=events,
            )
            self._save_run(run)
            return {
                "comparison": comparison.to_dict(),
                "run": run.to_dict(),
                "requires_oauth_for_live_api": False,
            }

        dry_base = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or run the generated .ipynb "
            f"to generate base output for {source_run.base_model}]"
        )
        dry_ft = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or upload "
            f"{adapter_path.name} into the generated .ipynb to compare the fine-tuned LoRA adapter live]"
        )
        dry_rows = [
            {
                "index": idx,
                "prompt": p_item,
                "base_output": dry_base,
                "finetuned_output": dry_ft,
                "changed": True,
            }
            for idx, p_item in enumerate(eval_prompts)
        ]
        batch_rows, batch_summary = _build_eval_batch({}, dry_rows, is_steering=False)
        comparison = AdapterComparisonResult(
            run_id=source_run.run_id,
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            base_output=dry_base,
            finetuned_output=dry_ft,
            execution_mode=resolved_mode,
            mode="dry_run_preview",
            notebook_path=str(nb_path),
            script_path=str(script_path),
            train_loss=train_loss,
            batch_results=batch_rows,
            batch_summary=batch_summary,
        )
        run = StudioRunRecord(
            run_id=eval_run_id,
            kind="adapter_eval",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=source_run.base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary={"source_run_id": source_run.run_id, "prompt_count": len(eval_prompts)},
            artifacts={
                "adapter_zip_path": str(adapter_path),
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
            },
        )
        self._save_run(run)
        return {
            "comparison": comparison.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }

    def _resolve_weights_target(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
    ) -> tuple[Path, StudioRunRecord | None]:
        clean_run = (run_id or "").strip()
        clean_path = (artifact_path or "").strip()
        if clean_run:
            source_run = self._load_run(clean_run)
            if source_run.kind != "finetune":
                raise StudioError("DF618", f"Run {source_run.run_id} is not a finetune run")
            raw = source_run.artifacts.get("adapter_zip_path") or source_run.artifacts.get("edited_weights_path")
            if not raw:
                raise StudioError(
                    "DF102",
                    f"Fine-tune run {source_run.run_id} does not have a local weights artifact",
                )
            target = Path(raw)
        elif clean_path:
            source_run = None
            target = Path(clean_path)
            if not target.is_absolute():
                raise StudioError("DF618", "Weight artifact path must be absolute")
        else:
            raise StudioError("DF618", "Provide either run_id or path to inspect weights")

        try:
            st = target.lstat()
        except OSError:
            raise StudioError("DF102", f"Weights file not found: {target}") from None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise StudioError("DF103", f"Weights path must be a regular non-symlink file: {target}")
        if target.suffix.lower() not in {".safetensors", ".zip"}:
            raise StudioError("DF103", f"Unsupported weights file suffix: {target.suffix}")
        return target, source_run

    def weights_inspect(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
    ) -> dict[str, Any]:
        clean_run = (run_id or "").strip()
        clean_path = (artifact_path or "").strip()
        if not clean_run and clean_path:
            target_dir = Path(clean_path)
            if not target_dir.is_absolute():
                raise StudioError("DF618", "Weight artifact path must be absolute")
            try:
                st = target_dir.lstat()
            except OSError:
                raise StudioError("DF102", f"Weights path not found: {target_dir}") from None
            if stat.S_ISLNK(st.st_mode):
                raise StudioError("DF103", f"Weights path must not be a symlink: {target_dir}")
            if stat.S_ISDIR(st.st_mode):
                inspection = inspect_checkpoint_directory(target_dir)
                inferred_base: str | None = None
                cfg_json = target_dir / "config.json"
                if cfg_json.is_file():
                    with contextlib.suppress(OSError, json.JSONDecodeError):
                        cfg_data = json.loads(cfg_json.read_text(encoding="utf-8"))
                        if isinstance(cfg_data, Mapping):
                            raw_b = cfg_data.get("_name_or_path") or cfg_data.get("model_type")
                            if isinstance(raw_b, str) and raw_b.strip():
                                inferred_base = raw_b.strip()
                return {
                    **inspection,
                    "run_id": None,
                    "base_model": inferred_base,
                }
        target, source_run = self._resolve_weights_target(run_id=run_id, artifact_path=artifact_path)
        inspection = inspect_weights_artifact(target)
        cfg = inspection.get("adapter_config")
        inferred_base = cfg.get("base_model_name_or_path") if isinstance(cfg, Mapping) else None
        return {
            **inspection,
            "run_id": source_run.run_id if source_run else None,
            "base_model": source_run.base_model if source_run else inferred_base,
        }

    def weights_edit(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
        output_name: str,
        global_scale: float = 1.0,
        layer_scales: Mapping[str, float] | None = None,
        zero_modules: Sequence[str] = (),
    ) -> dict[str, Any]:
        target, source_run = self._resolve_weights_target(run_id=run_id, artifact_path=artifact_path)
        clean_output = require_text(output_name, "output_name", max_chars=128)
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_output).strip("._-") or "edited"
        now = utc_now_iso()
        new_run_id = stable_digest(
            "ft-edit",
            {"source": str(target), "output_name": clean_output, "ts": now},
        )
        suffix = target.suffix.lower()
        dst_path = self.studio_dir / "adapters" / new_run_id / f"{safe_slug}_adapter{suffix}"
        edit_summary = edit_adapter_weights(
            target,
            dst_path,
            global_scale=global_scale,
            layer_scales=layer_scales,
            zero_modules=zero_modules,
        )
        inspection = inspect_weights_artifact(dst_path)
        cfg = inspection.get("adapter_config")
        base_model = (
            source_run.base_model
            if source_run is not None
            else str((cfg or {}).get("base_model_name_or_path") or DEFAULT_BASE_MODELS[0])
        )
        artifacts: dict[str, Any] = {"source_run_id": source_run.run_id if source_run else ""}
        if suffix == ".zip":
            artifacts["adapter_zip_path"] = str(dst_path)
        else:
            artifacts["edited_weights_path"] = str(dst_path)

        run = StudioRunRecord(
            run_id=new_run_id,
            kind="finetune",
            status="completed",
            execution_mode=source_run.execution_mode if source_run else "notebook_fallback",
            base_model=base_model,
            runtime_spec="local_weight_edit",
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary={
                "output_name": clean_output,
                "edited_from": source_run.run_id if source_run else str(target),
                "global_scale": float(edit_summary["global_scale"]),
                "layer_scales": dict(edit_summary["layer_scales"]),
                "zero_modules": list(edit_summary["zero_modules"]),
                "modified_tensors": int(edit_summary["modified_tensors"]),
            },
            artifacts=artifacts,
        )
        self._save_run(run)
        return {
            "run": run.to_dict(),
            "edit_summary": edit_summary,
            "inspection": {
                **inspection,
                "run_id": new_run_id,
                "base_model": base_model,
            },
        }

    def weights_stream_bake(
        self,
        *,
        source_path: str,
        mode: str = "orthogonalize",
        output_name: str = "",
        vector_id: str | None = None,
        alpha: float = 1.0,
        layer_indices: Sequence[int] | None = None,
        target_submodules: Sequence[str] = ("o_proj", "down_proj"),
        layer_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Run O(1) RAM shard-by-shard multi-layer weight surgery on local HF checkpoints."""
        clean_src = require_text(source_path, "source_path", max_chars=2048)
        src_path = Path(clean_src)
        try:
            st = src_path.lstat()
        except OSError:
            raise StudioError("DF102", f"Checkpoint path not found: {src_path}") from None
        if stat.S_ISLNK(st.st_mode):
            raise StudioError("DF103", f"Checkpoint path must not be a symlink: {src_path}")

        clean_mode = str(mode or "orthogonalize").strip().lower()
        clean_vec_id = (vector_id or "").strip()
        direction: list[float] | None = None
        vec: SteeringVectorArtifact | None = None
        if clean_vec_id:
            vec = self._load_vector(clean_vec_id)
            try:
                vec_payload = json.loads(Path(vec.vector_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise StudioError("DF618", f"Invalid steering vector payload: {exc}") from exc
            raw_dir = vec_payload.get("vector") if isinstance(vec_payload, Mapping) else None
            if not isinstance(raw_dir, list) or not raw_dir:
                raw_dir = vec_payload.get("direction") if isinstance(vec_payload, Mapping) else None
            if isinstance(raw_dir, list) and raw_dir:
                direction = [float(x) for x in raw_dir]
        if clean_mode in {"orthogonalize", "bias_shift"} and not direction:
            raise StudioError(
                "DF618",
                f"Streaming {clean_mode} requires a vector_id with dense steering weights",
            )

        now = utc_now_iso()
        run_id = stable_digest(
            "surg",
            {
                "source": str(src_path),
                "mode": clean_mode,
                "vector_id": clean_vec_id or None,
                "output_name": output_name.strip() or None,
                "ts": now,
            },
        )
        slug = safe_export_slug(output_name.strip() or f"{src_path.name}-{clean_mode}", fallback=run_id)
        out_dir = self.exports_dir / f"{run_id}_{slug}"

        cfg = self.get_config()
        surgery = stream_bake_checkpoint_weights(
            source_path=src_path,
            output_dir=out_dir,
            mode=clean_mode,
            direction=direction,
            alpha=float(alpha) if not isinstance(alpha, bool) else float("nan"),
            layer_indices=layer_indices,
            target_submodules=target_submodules,
            layer_scale=layer_scale,
            numpy_python=resolve_local_python(cfg.local_python),
        )

        base_model = vec.base_model if vec is not None else src_path.name
        cfg_file = (src_path if src_path.is_dir() else src_path.parent) / "config.json"
        if vec is None and cfg_file.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg_data, Mapping):
                    cand = cfg_data.get("_name_or_path") or cfg_data.get("model_type")
                    if isinstance(cand, str) and cand.strip():
                        base_model = cand.strip()

        run = StudioRunRecord(
            run_id=run_id,
            kind="weight_surgery",
            status="completed",
            execution_mode="local",
            base_model=base_model,
            runtime_spec="local_streaming_surgery",
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=dict(surgery),
            artifacts={
                "source_path": str(src_path),
                "output_dir": str(out_dir),
                "manifest_path": str(out_dir / "dataforge_weight_surgery_manifest.json"),
            },
        )
        self._save_run(run)
        return {
            "run": run.to_dict(),
            "surgery": surgery,
            "output_dir": str(out_dir),
        }

    def vector_inspect(self, *, vector_id: str) -> dict[str, Any]:
        vec = self._load_vector(vector_id)
        return inspect_steering_vector(vec.vector_path, meta=vec.to_dict())

    def vector_edit(
        self,
        *,
        vector_id: str,
        new_trait_name: str | None = None,
        scale: float = 1.0,
        clamp_abs: float | None = None,
        zero_neuron_indices: Sequence[int] = (),
        keep_top_k: int | None = None,
        normalize: bool = True,
    ) -> dict[str, Any]:
        src_vec = self._load_vector(vector_id)
        clean_trait = (
            require_text(new_trait_name, "new_trait_name", max_chars=128)
            if new_trait_name and new_trait_name.strip()
            else f"{src_vec.trait}-edited"
        )
        now = utc_now_iso()
        new_vector_id = stable_digest(
            "vec",
            {
                "source_vector_id": src_vec.vector_id,
                "trait": clean_trait,
                "ts": now,
            },
        )
        dst_weights_path = self.vectors_dir / "weights" / f"{new_vector_id}.json"
        inspection = edit_steering_vector(
            src_vec.vector_path,
            dst_weights_path,
            scale=scale,
            clamp_abs=clamp_abs,
            zero_neuron_indices=zero_neuron_indices,
            keep_top_k=keep_top_k,
            normalize=normalize,
            new_trait=clean_trait,
        )
        new_artifact = SteeringVectorArtifact(
            vector_id=new_vector_id,
            trait=clean_trait,
            base_model=src_vec.base_model,
            target_layers=src_vec.target_layers,
            layer_fraction=src_vec.layer_fraction,
            pair_count=src_vec.pair_count,
            vector_dim=int(inspection["vector_dim"]),
            top_neurons=tuple(inspection["top_neurons"]),
            vector_path=str(dst_weights_path),
            notebook_path=src_vec.notebook_path,
            source="local_vector_edit",
            created_at=now,
        )
        self._save_vector(new_artifact)
        return {
            "vector": new_artifact.to_dict(),
            "inspection": {**inspection, "vector_id": new_vector_id},
        }

    def model_export(
        self,
        *,
        run_id: str | None = None,
        vector_id: str | None = None,
        export_format: ExportFormat = "gguf_q4_k_m",
        bake_mode: BakeMode = "none",
        alpha: float = 1.0,
        output_name: str | None = None,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        """Merge a LoRA adapter and/or bake a steering vector into a standalone HF or GGUF model."""
        clean_run_id = (run_id or "").strip()
        clean_vec_id = (vector_id or "").strip()
        if not clean_run_id and not clean_vec_id:
            raise StudioError("DF618", "Provide at least a finetune run_id or a steering vector_id to export")

        adapter_path: Path | None = None
        source_run: StudioRunRecord | None = None
        if clean_run_id:
            adapter_path, source_run = self._resolve_weights_target(run_id=clean_run_id)
            if adapter_path.suffix.lower() != ".zip":
                raise StudioError("DF618", "Model export requires a LoRA adapter .zip run artifact")

        vec: SteeringVectorArtifact | None = None
        if clean_vec_id:
            vec = self._load_vector(clean_vec_id)
            inspected_vec = inspect_steering_vector(vec.vector_path, meta=vec.to_dict())
            if not inspected_vec.get("has_dense_vector"):
                raise StudioError(
                    "DF618",
                    "Steering vector lacks dense weights; extract on GPU before exporting baked weights.",
                )
            if bake_mode not in {"orthogonalize", "bias_shift"}:
                raise StudioError(
                    "DF618",
                    "Select bake_mode ('orthogonalize' or 'bias_shift') when exporting with a steering vector",
                )
        elif bake_mode != "none":
            raise StudioError("DF618", "Select a steering vector_id when bake_mode is enabled")

        base_model = source_run.base_model if source_run is not None else vec.base_model  # type: ignore[union-attr]
        raw_slug = (output_name or "").strip() or (
            f"{clean_run_id or 'model'}-{clean_vec_id or export_format}"
        )
        slug = safe_export_slug(raw_slug)
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        if (
            resolved_mode == "local"
            and export_format != "hf_merged"
            and (sys.platform == "darwin" or cfg.local_device in {"mps", "cpu"})
        ):
            raise StudioError(
                "DF618",
                "GGUF conversion requires NVIDIA CUDA + 'unsloth'. Use export_format='hf_merged' on Apple MPS/CPU, or run with execution_mode='colab_api'.",
            )
        resolved_spec = (
            f"local_{cfg.local_device}"
            if resolved_mode == "local"
            else (runtime_spec or cfg.default_spec)
        )
        alpha_val = float(alpha) if not isinstance(alpha, bool) else float("nan")

        script_text = render_model_export_script(
            base_model=base_model,
            export_format=export_format,
            adapter_zip_name=adapter_path.name if adapter_path is not None else None,
            vector_json_name=Path(vec.vector_path).name if vec is not None else None,
            bake_mode=bake_mode,
            alpha=alpha_val,
            output_name=slug,
            execution_mode=resolved_mode,
        )
        hint = default_local_run_hint(
            base_model=base_model,
            export_format=export_format,
            output_name=slug,
        )
        now = utc_now_iso()
        export_run_id = stable_digest(
            "exp",
            {
                "run_id": clean_run_id or None,
                "vector_id": clean_vec_id or None,
                "export_format": export_format,
                "bake_mode": bake_mode,
                "alpha": alpha_val,
                "slug": slug,
                "ts": now,
            },
        )
        script_path = self.scripts_dir / f"{export_run_id}_export.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_model_export_notebook(
            base_model=base_model,
            destination=self.notebooks_dir / f"{export_run_id}_export.ipynb",
            export_format=export_format,
            adapter_zip_name=adapter_path.name if adapter_path is not None else None,
            vector_json_name=Path(vec.vector_path).name if vec is not None else None,
            bake_mode=bake_mode,
            alpha=alpha_val,
            output_name=slug,
        )

        export_summary: dict[str, Any] = {
            "source_run_id": clean_run_id or None,
            "vector_id": clean_vec_id or None,
            "export_format": export_format,
            "bake_mode": bake_mode,
            "alpha": alpha_val,
            "output_name": slug,
            "local_run_hint": hint,
        }
        export_artifacts: dict[str, Any] = {
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
        }
        if adapter_path is not None:
            export_artifacts["adapter_zip_path"] = str(adapter_path)
        if vec is not None:
            export_artifacts["vector_path"] = vec.vector_path

        if (resolved_mode == "colab_api" and token) or resolved_mode == "local":
            uploads: list[tuple[str, bytes]] = []
            if adapter_path is not None:
                uploads.append((adapter_path.name, adapter_path.read_bytes()))
            if vec is not None:
                vec_path = Path(vec.vector_path)
                uploads.append((vec_path.name, vec_path.read_bytes()))
            try:
                if resolved_mode == "local":
                    remote_res = self._run_local_compute(
                        uploads=uploads,
                        script=script_text,
                        job_tag=export_run_id,
                        download_dir=self.exports_dir / export_run_id,
                    )
                else:
                    remote_res = self._run_remote_colab(
                        token=str(token),
                        spec_id=resolved_spec,
                        uploads=uploads,
                        script=script_text,
                        job_tag=export_run_id,
                        download_dir=self.exports_dir / export_run_id,
                        allow_gpu_fallback=cfg.allow_gpu_fallback,
                    )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=export_run_id,
                    kind="model_export",
                    execution_mode=resolved_mode,
                    base_model=base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(export_summary),
                    artifacts=dict(export_artifacts),
                    error=exc.message,
                )
                raise

            events = tuple(remote_res.get("events") or ())
            final_spec = self._apply_colab_runtime_metadata(
                export_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            exported_ev = next(
                (ev for ev in reversed(events) if ev.get("stage") == "model_exported"),
                {},
            )
            bake_warning = _extract_bake_warning(events)
            if bake_warning:
                export_summary["bake_warning"] = bake_warning
            if isinstance(exported_ev.get("size_bytes"), int):
                export_summary["size_bytes"] = exported_ev["size_bytes"]
            if exported_ev.get("local_run_hint"):
                hint = str(exported_ev["local_run_hint"])
                export_summary["local_run_hint"] = hint
            if remote_res.get("download_skipped_reason"):
                export_summary["download_skipped_reason"] = str(remote_res["download_skipped_reason"])
            if remote_res.get("remote_artifact_path"):
                export_summary["remote_artifact_path"] = str(remote_res["remote_artifact_path"])

            downloaded = remote_res.get("downloaded_artifacts")
            if isinstance(downloaded, Mapping):
                for key, val in downloaded.items():
                    if isinstance(val, str) and val:
                        export_artifacts[key] = val

            if export_format == "hf_merged" and resolved_mode == "local":
                exported_raw = export_artifacts.get("exported_model_path")
                if exported_raw:
                    exported_p = Path(exported_raw)
                    if exported_p.is_dir():
                        hint = re.sub(
                            rf"(?<!\S)\./{re.escape(slug)}(?!\S)",
                            lambda _m: shlex.quote(str(exported_p)),
                            hint,
                        )
                        export_summary["local_run_hint"] = hint

            run = StudioRunRecord(
                run_id=export_run_id,
                kind="model_export",
                status="completed",
                execution_mode=resolved_mode,
                base_model=base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=export_summary,
                artifacts=export_artifacts,
                events=events,
            )
            self._save_run(run)
            return {
                "run": run.to_dict(),
                "export_format": export_format,
                "output_name": slug,
                "exported_model_path": export_artifacts.get("exported_model_path"),
                "modelfile_path": export_artifacts.get("modelfile_path"),
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
                "local_run_hint": hint,
                "size_bytes": export_summary.get("size_bytes"),
                "download_skipped_reason": export_summary.get("download_skipped_reason"),
                "remote_artifact_path": export_summary.get("remote_artifact_path"),
                "requires_oauth_for_live_api": False,
            }

        run = StudioRunRecord(
            run_id=export_run_id,
            kind="model_export",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=export_summary,
            artifacts=export_artifacts,
        )
        self._save_run(run)
        return {
            "run": run.to_dict(),
            "export_format": export_format,
            "output_name": slug,
            "exported_model_path": None,
            "modelfile_path": None,
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
            "local_run_hint": hint,
            "size_bytes": None,
            "download_skipped_reason": None,
            "remote_artifact_path": None,
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }
