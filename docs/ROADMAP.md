# DataForge Public Roadmap

DataForge is an open-source desktop app and CLI for taking raw, messy local files all the way to QA-verified datasets, LoRA/DPO/ORPO fine-tunes, activation steering, O(1)-RAM `.safetensors` weight surgery, and standalone GGUF / HuggingFace Merged exports.

For full details on what has already shipped, see [`CHANGELOG.md`](../CHANGELOG.md). To pick up a task or propose a change, see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions).

---

## Shipped Baseline — `v0.5.0` (Current Latest)

- **Five-Pillar Studio Workbench:** `Ingest -> Workbench -> Model Studio -> Eval Lab -> App Shell` backed by SQLite dataset lineage, content-addressed artifacts, and dual-language Desktop UI (`EN` / `VI`).
- **SFT, DPO, ORPO & Multimodal VLM Foundation:** Preference dataset export & QA (`chosen` / `rejected` preservation), CausalLM/Seq2Seq/MLX training across local hardware (`mps` / `cuda` / `cpu`), **SSH remote GPUs** (Linux & Windows OpenSSH), and **BYO Google Colab**, plus versioned **Multimodal Bundle Manifests** ([`studio/migrations/0001_multimodal_bundles.sql`](../src/dataforge/studio/migrations/0001_multimodal_bundles.sql)), zero-copy read-only local bundle views, resumable O(1)-RAM chunked SSH staging, and a declarative `RecipeRegistry` compiler (`vlm.trl_sft.v1` Apache-2.0 baseline) with fail-closed output manifest verification.
- **Eval Lab & Streaming Weight Surgery:** Deterministic **9-rule offline rubric engine**, multi-run metric & regression diffs, batch prompt comparisons, and 32 MiB chunked O(1)-RAM `.safetensors` weight editing (`orthogonalize`, `scale`, `bias_shift`).
- **Standalone Exports & Hub Safety:** Export to **GGUF** (`q4_k_m`, `q8_0`, `f16` + Ollama `Modelfile`) or **`hf_merged`**, with Hugging Face 40-char commit-SHA pinning and pre-download supply-chain checks.
- **Zero-Bloat Stdlib Sidecar, 87-RPC Live IPC & Native MCP Server:** Pure Python stdlib core & desktop sidecar (`src/dataforge/`), OS Keychain secret storage (`com.dataforge.desktop`), macOS Seatbelt / Linux Landlock subprocess sandboxing, **87-RPC Live IPC** (`dataforge.desktop.v1`), `dforge` CLI parity, native **`dforge mcp` stdio MCP server** (`15` compact `snake_case` tools, [`docs/mcp.md`](mcp.md)), and native 3-OS installers (macOS `arm64`, Windows `x64`, Linux `x64`).

---

## Pre-1.0 Focus — `v0.5.x` -> `v0.6.x` (Live VLM Verification, VQA UI & Audio)

Following architecture and security review, DataForge expands beyond text-only fine-tuning incrementally — keeping the core Python sidecar 100% stdlib, preserving zero AGPL/GPL dependencies, and proving each transport and recipe end-to-end before freezing contracts.

### Phase 1 — `v0.5.x`: Live VLM Verification, Desktop VQA UI & Packaging (`RFC Open` / `Help Wanted`)
- **Live CUDA VLM SFT End-to-End Verification:** Exercise `vlm.trl_sft.v1` against real Linux/Windows CUDA GPU nodes and real Hugging Face VLM weights (`trust_remote_code=False`, commit-SHA pinning, bounded pixel budgets, PEFT adapter + processor reload). (Optional `Unsloth` fast-path gated behind explicit LGPL/wheel audit; `mlx-vlm` kept in Preview.)
- **Desktop VQA & Held-Out Eval:** Thumbnail and VQA Workbench flows backed by bundle/asset IDs (respecting 1 MiB IPC frame limits) plus offline held-out evaluation.
- **PyPI Distribution & Code Modularization (`Help Wanted`):** Publish clean `pip install dataforge` releases and split oversized modules (`lib.rs`, `cli/main.py`, `apps/desktop/src/`).

### Phase 2 — `v0.6.x`: Audio Verification First (FFmpeg + Whisper STT)
- **Waveform Review & Offline WER/CER:** Reuse existing `src/dataforge/media/` (`ffmpeg` normalization + `faster-whisper` ASR) for waveform inspection and human-reference WER/CER evaluation before introducing training.
- **Focused Whisper STT Recipe (Conditional):** Ship one Whisper LoRA/SFT recipe if measured WER/CER gaps warrant it; defer TTS (`Orpheus`/`CSM`) and generic audio wrappers.

### Contributor-Friendly Studio Extensions (`Help Wanted`)
- **Additional Eval Lab Rubric Rules:** Extend deterministic offline grading rules (for example `word_count` or `json_keys_present`) in [`eval_lab.py`](../src/dataforge/studio/eval_lab.py).
- **Ingest & Subtitle Edge-Case Coverage:** Harden SRT/VTT/ASS subtitle parsing and SFT/preference `.jsonl`/`.csv`/`.tsv` ingestion with broader fixture coverage.
- **Desktop Localization & Examples:** Add community UI translations in [`i18n.tsx`](../apps/desktop/src/i18n.tsx) and [`evalV4Strings.ts`](../apps/desktop/src/evalV4Strings.ts), plus sample bundles under [`examples/`](../examples/README.md).
- **Hardware & OS Verification Matrix:** Expand real-device smoke testing on Windows `x64`, Linux `x64`, and Apple Silicon Macs.

---

## Target Milestone — `v1.0.0` (Production GA) & Post-1.0

`v1.0.0` marks the stability guarantee for everyday local workstations, teams, and external agent integrations:

- **Frozen Proven Contracts:** Lock JSON-RPC (`dataforge.desktop.v1` / `dataforge.live.v1`), `dforge` CLI, multimodal bundle manifests, and verified output manifests for text + VLM workflows under strict Semantic Versioning guarantees.
- **Signed Desktop Distribution & OS Parity:** Add macOS Developer ID notarization and Windows Authenticode signing alongside `SHA256SUMS.txt`, Minisign signatures, and SLSA build provenance, with a public documentation site (`homepageUrl`).
- **Post-1.0 Extensions (Outside `v1.0.0` GA Gate):** Auto-captioning, image/video diffusion (`diffusers` Apache-2.0 recipe when demand warrants it), and multi-node/Omni orchestration (`ms-swift` once scheduler isolation and license audits pass). Copyleft runners (`SimpleTuner` AGPL-3.0, `diffusion-pipe` GPL-3.0) remain permanently excluded.

---

## How to Get Involved

- **Browse newcomer-friendly tasks:** Check open [`good first issue`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22help+wanted%22) tickets.
- **Propose a feature or RFC:** Start a thread in [GitHub Discussions → Ideas](https://github.com/rikkurea-boop/DataForge/discussions/categories/ideas).
- **Share your hardware results:** Log your OS/GPU setup in the [Hardware Compatibility Discussion](https://github.com/rikkurea-boop/DataForge/discussions).
- **Start coding in 5 minutes:** Follow the independent dev tracks in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
