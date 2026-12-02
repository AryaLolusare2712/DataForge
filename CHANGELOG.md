# Changelog

All notable changes to **DataForge** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-02

### Added
- **VS Code × Google Colab Hybrid Desktop Workbench:** Editor tab strip with close/reopen (`+`), sticky breadcrumbs, collapsible sidebar, bottom status bar (workspace switcher, local engine status, quick `EN`/`VI` toggle, `Auto`/`Light`/`Dark` theme cycler), Split View, invalid workspace recovery card, and in-app CLI overlay.
- **Pure-CLI Agent v2 (`dforge` · `dataforge.live.v1`) & Embedded Terminal:** Complete **67/67 RPC** parity via Desktop Live IPC or `--headless` bundled sidecar, on-demand `agent-brief` / `schema`, token-saving output filters (`--fields`, `--limit`, `--max-bytes`, `--summary`, `-c`), `--dry-run` / `--yes` confirmation guardrails on 9 destructive RPCs, `--wait` NDJSON polling, `$steps[i]` batch chaining, semantic exit codes (`0/1/2/3/4/5/10`), and one-click CLI installation from Settings.
- **Live Studio Telemetry, Cancellation & Batch Evaluation:** Real-time WebSocket/IPC run progress updates, cooperative run cancellation, persistent UI/Studio drafts, SFT `.jsonl`/`.csv`/`.tsv` import with QA diagnostics, and batch `--prompts` comparison across `eval steer`, `eval adapter`, and `studio compare-adapter`.
- **In-App Update Checker & Installer (`Settings`):** Check GitHub Releases (`v*`), verify release host and SHA-256 metadata, and install updates in-app.

### Fixed
- **Batch `--prompts` Comparison & CLI Forwarding:** Allowed empty `prompt` when `prompts` batch inputs are supplied on `studio.steering.compare` / `studio.adapter.compare` and wired `--prompts` across `eval steer`, `eval adapter`, and `studio compare-adapter`.
- **Fail-Closed `--yes` Guardrail on Plugin Admin RPCs:** Marked `plugin.developer_mode.set`, `plugin.repository.install`, `plugin.capability.install`, and `plugin.trust_revision` as destructive so CLI invocations require explicit `-y` / `--yes` confirmation.
- **Plugin Compatibility Range:** Updated built-in plugin manifests (`dataforge_compatibility = ">=0.1.0,<1.0.0"`) and passed `DATAFORGE_VERSION` explicitly to `PluginRegistry`.

## [0.1.0] - 2026-11-30

### Added
- **Cross-Platform Desktop Installers (macOS Apple Silicon `arm64`, Windows `x64`, Linux `x64` / `amd64`):** Automated 3-OS release pipeline in [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) producing `.dmg`, `.exe` (NSIS), `.msi`, `.deb`, `.AppImage`, and `SHA256SUMS.txt`.
- **Stage 3A Local Compute Execution (`mps` / `cuda` / `cpu`):** Run LoRA/QLoRA fine-tuning, contrastive steering vector extraction, and evaluation locally via `StudioService`, the Desktop JSON-RPC bridge, and the desktop app (`execution_mode="local"`), alongside Google Colab OAuth 2.0 and `.ipynb` notebook export.
- **LISA (Layer-wise Importance Sampled Activation):** Selective layer fine-tuning support via `lisa_layers` to reduce VRAM pressure.
- **Multi-Layer Abliteration & Contrastive Steering:** Refusal suppression across configured transformer layer ranges and prompt-level before/after output comparison.
- **O(1)-RAM Streaming Weight Surgery (`studio.weights.stream_bake`):** Out-of-core `.safetensors` layer editing via a 32 MiB chunked streaming worker and pure-stdlib fallback for single- and multi-shard checkpoints.
- **Standalone Export Targets:** Export fine-tuned/steered models directly to **GGUF** (with `Modelfile` for Ollama / `llama.cpp`) or **HuggingFace Merged** directories (`hf_merged` for MLX / CTranslate2).
- **VS Code-Style Rounded Tab Strip:** Refined desktop window tab styling for clearer navigation across tabs.
- **AI Agent Operation Guide (`AGENTS.md`) & Quick-Start Examples (`examples/`):** Dedicated operational manual and runnable sample files for coding/desktop AI agents and new users.

### Fixed
- **Cross-Platform Path & Pipe Handling:** Replaced POSIX-only `/` path checks in desktop protocol/capability validation with `Path.is_absolute()`, added Windows pipe line-reading timeout support, and added non-POSIX symlink/junction safety checks in local file ingestion.
- **Checkpoint Directory Picker & Inspection (`BUG-UI-01`):** Allowed selecting both checkpoint directories and individual files in Desktop UI validation and file browsing.
- **`bias_shift` Reload Diagnostics (`BUG-ARCH-01`):** Surfaced explicit runtime diagnostics instead of silent no-ops on `bias_shift` reload constraints.
- **Direct Directory `hf_merged` Export (`BUG-API-01`):** Streamlined local `hf_merged` export directly to the selected destination directory.
- **Chunked Streaming Math & Small-Dataset Warmup (`PERF-01`, `PERF-02`):** Eliminated full-tensor memory spikes in safetensors streaming and fixed zero-LR warmup edge cases on small datasets.

### Security
- **Local-Only Credentials & Stdlib Sidecar:** OAuth credentials remain isolated in `<workspace>/.secrets/` (`0600`) with automatic log redaction; packaged sidecar contains only Python 3.12 stdlib modules verified at build time.
