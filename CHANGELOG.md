# Changelog

All notable changes to **DataForge** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
