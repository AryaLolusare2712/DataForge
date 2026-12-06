# DataForge Public Roadmap

DataForge is an open-source desktop app and CLI for taking raw, messy local files all the way to QA-verified datasets, LoRA/DPO/ORPO fine-tunes, activation steering, O(1)-RAM `.safetensors` weight surgery, and standalone GGUF / HuggingFace Merged exports.

For full details on what has already shipped, see [`CHANGELOG.md`](../CHANGELOG.md). To pick up a task or propose a change, see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions).

---

## Shipped Baseline — `v0.4.0` (Current Latest)

- **Five-Pillar Studio Workbench:** `Ingest -> Workbench -> Model Studio -> Eval Lab -> App Shell` backed by SQLite dataset lineage, content-addressed artifacts, and dual-language Desktop UI (`EN` / `VI`).
- **SFT, DPO & ORPO Alignment:** Preference dataset export & QA (`chosen` / `rejected` preservation) plus CausalLM, Seq2Seq, and Apple Silicon **MLX** training flows across local hardware (`mps` / `cuda` / `cpu`), **SSH remote GPUs**, and **BYO Google Colab** (OAuth 2.0 + `.ipynb` notebook fallback with GPU fallback order & checkpoint resumption).
- **Eval Lab & Streaming Weight Surgery:** Deterministic **9-rule offline rubric engine**, multi-run metric & regression diffs, batch prompt comparisons, and 32 MiB chunked O(1)-RAM `.safetensors` weight editing (`orthogonalize`, `scale`, `bias_shift`).
- **Standalone Exports & Hub Safety:** Export to **GGUF** (`q4_k_m`, `q8_0`, `f16` + Ollama `Modelfile`) or **`hf_merged`**, with Hugging Face 40-char commit-SHA pinning and pre-download supply-chain checks.
- **Zero-Bloat Stdlib Sidecar & 4-Layer Security:** Pure Python stdlib core & desktop sidecar (`src/dataforge/`), OS Keychain secret storage (`com.dataforge.desktop`), macOS Seatbelt / Linux Landlock subprocess sandboxing, **81-RPC Live IPC** (`dataforge.desktop.v1`), `dforge` CLI parity, and native 3-OS installers (macOS `arm64`, Windows `x64`, Linux `x64`).

---

## Pre-1.0 Focus — `v0.5.x` (Open for Community Input)

The items below are actively scoped for upcoming pre-1.0 releases. Items marked **Help Wanted** or **RFC Open** are ready for community feedback and external pull requests.

### 1. AI-Agent & Ecosystem Distribution (`RFC Open` / `Help Wanted`)
- **PyPI Package Release (`pip install dataforge`):** Publish the zero-bloat CLI and core package via GitHub Trusted Publishing so Python users can try DataForge in seconds.
- **Compact MCP Server (`feat/mcp-server`):** Expose core DataForge workflows to external coding agents using a compact `snake_case` MCP tool surface built on top of Live IPC / CLI contracts.
- **Model & Notebook Presets (`Help Wanted`):** Add curated Colab and MLX training templates for widely used open-weight families (e.g., Qwen3, Llama 3.2, Gemma 3, DeepSeek).

### 2. Contributor-Friendly Studio Extensions (`Help Wanted`)
- **Additional Eval Lab Rubric Rules:** Extend deterministic offline grading rules (for example `word_count` or `json_keys_present`) in [`eval_lab.py`](../src/dataforge/studio/eval_lab.py).
- **Ingest & Subtitle Edge-Case Coverage:** Harden SRT/VTT/ASS subtitle parsing and SFT/preference `.jsonl`/`.csv`/`.tsv` ingestion with broader fixture coverage.
- **Desktop Localization:** Add community-maintained UI translations beyond English and Vietnamese in [`i18n.tsx`](../apps/desktop/src/i18n.tsx) and [`evalV4Strings.ts`](../apps/desktop/src/evalV4Strings.ts).
- **Quick-Start Examples:** Add end-to-end sample bundles for DPO/ORPO preference training and Eval Lab rubric suites under [`examples/`](../examples/README.md).

### 3. Cross-Platform Polish & Onboarding (`Help Wanted`)
- **Hardware & OS Verification Matrix:** Expand real-device smoke testing on Windows `x64`, Linux `x64` (Ubuntu/Fedora/Arch), and Apple Silicon Macs.
- **Walkthrough Media & Docs:** Add short workflow GIFs/clips and step-by-step guides for local GGUF + Ollama and free Colab workflows.

---

## Target Milestone — `v1.0.0` (Production GA)

`v1.0.0` marks the stability guarantee for everyday local workstations, teams, and external agent integrations:

- **Frozen Contracts:** Lock the JSON-RPC (`dataforge.desktop.v1` / `dataforge.live.v1`), `dforge` CLI, and workspace artifact schemas under strict Semantic Versioning guarantees.
- **Signed Desktop Distribution:** Add macOS Developer ID notarization and Windows Authenticode signing alongside existing `SHA256SUMS.txt`, Minisign signatures, and SLSA build provenance.
- **Public Documentation Site & Multi-OS Parity:** Launch a dedicated documentation site (`homepageUrl`) and verified compatibility across macOS Apple Silicon, Windows `x64`, and Linux `x64`.

---

## How to Get Involved

- **Browse newcomer-friendly tasks:** Check open [`good first issue`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22help+wanted%22) tickets.
- **Propose a feature or RFC:** Start a thread in [GitHub Discussions → Ideas](https://github.com/rikkurea-boop/DataForge/discussions/categories/ideas).
- **Share your hardware results:** Log your OS/GPU setup in the [Hardware Compatibility Discussion](https://github.com/rikkurea-boop/DataForge/discussions).
- **Start coding in 5 minutes:** Follow the independent dev tracks in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
