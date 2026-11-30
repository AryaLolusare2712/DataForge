[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-Tauri_v2_%2B_React-24C8DB.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** is a local-first training data workbench and open-weight model optimization studio. Bring your own raw text, subtitles, documents, or SFT JSONL/CSV/TSV pairs, run deterministic quality checks and human review locally, launch **LoRA fine-tuning (with optional LISA layer sampling)** or **Anthropic-style activation/neuron steering** either **locally (Apple Silicon MPS, NVIDIA CUDA, or CPU)** or on **Google Colab GPU**, run **O(1)-RAM Streaming Weight Surgery** across sharded Safetensors checkpoints, benchmark up to 16 prompts in a single session, and export standalone **GGUF** or **HuggingFace Merged** models for local inference (Ollama, MLX, `llama.cpp`, CTranslate2).

---

## Key Capabilities

- **Step 1 · Local-First Ingestion & SFT Import:** Ingest TXT, Markdown, SRT/VTT/ASS subtitles, PDF/DOCX/PPTX documents, audio/video transcripts, or ready-made SFT `.jsonl`/`.csv`/`.tsv` pairs with pre-flight QA warnings into content-addressed immutable artifacts tracked by SQLite.
- **Step 2 · Review, Repair & Dataset Export:** Inspect flagged items, record human corrections with automatic re-validation, search datasets workspace-wide, export clean SFT datasets, and hand off directly into **Model Studio**.
- **Step 3 · Model Studio (Local MPS/CUDA/CPU & Google Colab GPU):**
  - **Dual Compute Backends:** Probe your local machine and Python ML runtime (`studio.local.probe`) to run directly on **Apple Silicon MPS**, **NVIDIA CUDA**, or **CPU** (`execution_mode="local"` via Desktop UI / RPC / `StudioService`), or connect to your own **Google Colab GPU** runtime via OAuth 2.0 or 1-click `.ipynb` notebooks.
  - **LoRA Fine-Tuning + LISA Layer Sampling:** Presets for compact & mid-size CausalLM models (`Qwen3 0.6B`, `Qwen2.5 0.5B/3B/7B`, `Llama 3.2 1B/3B`, `Gemma 2 2B`, or custom HuggingFace/Unsloth IDs) plus `facebook/nllb-200-distilled-600M` (`Seq2SeqTrainer` + Encoder/Decoder LoRA). Configure **LISA (`lisa_layers`)** to freeze intermediate layers and lower optimizer memory on constrained VRAM or Apple Unified Memory.
  - **Anthropic-Style Contrastive Steering & Persona Vaccine:** Extract layer steering vectors and Top-K MLP neuron attributions from positive/negative prompt pairs, or inject a **Persona Vaccine** vector into LoRA training.
  - **Live Telemetry & GPU Auto-Shutdown:** Stream `DATAFORGE_EVENT` training loss/step updates over local subprocess pipes or Colab Jupyter WebSocket, and enforce `keep_alive=False` automatic Colab VM termination after completion.
- **Step 4 · Eval Lab, Streaming Weight Surgery & Standalone Export:**
  - **O(1)-RAM Streaming Weight Surgery (`studio.weights.stream_bake`):** Surgically bake steering vectors (`orthogonalize` across `o_proj`/`down_proj`/`c_proj`, `bias_shift`, or `layer_scale`) shard-by-shard into multi-shard `.safetensors` checkpoints (designed for 30B–70B+ class checkpoints without loading the full model into RAM). Uses a 32 MiB row-block external `local_python` NumPy worker when configured, with a pure-stdlib O(1)-row fallback.
  - **Honest `bias_shift` Diagnostics & Multi-Layer Abliteration:** Inspects `config.json` (`model_type`) and warns explicitly (`bias_reload_supported: false`) when synthesizing `.bias` tensors on architectures without native MLP bias (`qwen2`, `qwen3`, `mistral`), recommending `orthogonalize` for persistent reloads.
  - **Weight & Vector Inspector:** Inspect single `.safetensors` adapters (unified `L0`/`0`/`E0`/`D0` layer & submodule matching, 6×6 weight tiles, norm heatmaps) or O(1) header-only summaries of multi-shard checkpoint directories, and stabilize steering vectors via `clamp_abs` (recommended `0.05`), `keep_top_k`, and neuron muting.
  - **Side-by-Side, 16-Prompt Batch Eval & Standalone Export (`studio.model.export`):** Sweep `α` in `[-20.0, +20.0]`, run up to 16 prompts in one session, and export `gguf_q4_k_m` / `gguf_q8_0` / `gguf_f16` (with `.Modelfile`) or `hf_merged` (emitted directly as a directory in Local mode via O(1) move without slow deflate archiving, or stored `.zip` up to 512 MiB on Colab).

---

## Bring Your Own Data

DataForge intentionally does **not** bundle synthetic sample datasets—testing with your own domain text, subtitle corpus, or prompt-response pairs gives an accurate measure of data QA, fine-tuning gain, and steering behavior from the first run.

Accepted formats out of the box:
- Plain text & Markdown (`.txt`, `.md`)
- Subtitles (`.srt`, `.vtt`, `.ass`, `.ssa`)
- Quick SFT pairs (`.jsonl`, `.csv`, `.tsv` with instruction/input/output fields)
- Documents & Media (`.pdf`, `.docx`, `.pptx`, audio/video via optional extras listed below)

---

## Quickstart (CLI & Python)

Requires **Python 3.11+**. The core install uses pure Python standard library (`sqlite3`, `http.client`, `json`) without heavy ML runtime bloat:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Verify installation:

```bash
dataforge --help
dataforge studio --help
```

### 1. Local Data Ingestion, QA & Export

```bash
# Initialize a local workspace
dataforge init --workspace ./my-workspace

# Ingest and validate your own text or subtitle file
dataforge run --workspace ./my-workspace --source ./your-notes.txt --profile text
# or subtitles:
dataforge run --workspace ./my-workspace --source ./your-captions.srt --profile subtitle

# Check run status, verify dataset contracts, and export verified records
dataforge status --workspace ./my-workspace
dataforge verify --workspace ./my-workspace --run RUN_ID
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
dataforge dataset verify MANIFEST_ARTIFACT_ID --workspace ./my-workspace
```

### 2. Model Studio & Steering CLI

```bash
# Connect your own Google OAuth 2.0 Desktop credentials for Colab API
# (omit this step to generate 1-click .ipynb bundles instead)
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Inspect Studio status
dataforge studio overview --workspace ./my-workspace

# Launch Unsloth LoRA fine-tuning (or pass --execution-mode notebook_fallback)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest MANIFEST_ARTIFACT_ID \
  --epochs 1 --lora-r 16 --learning-rate 0.0002

# Add contrastive pairs, extract a steering vector, and run an A/B comparison
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise_technical \
  --prompt "Explain KV cache cleanly." \
  --positive "Concise bullet summary with exact memory formula." \
  --negative "Long rambling introduction before mentioning memory."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise_technical \
  --layer-fraction 0.6

dataforge studio steer-compare \
  --workspace ./my-workspace \
  --vector-id VECTOR_ID \
  --prompt "Summarize LoRA rank selection." \
  --alpha 10.0 --bake-mode bias_shift
```

> Full interactive workflows—including Quick SFT Import, Local Hardware Probe (`MPS`/`CUDA`/`CPU`), LISA layer sampling, NLLB-200 translation training, O(1)-RAM Streaming Weight Surgery, Weight/Vector Inspector, 16-prompt Batch Eval, and GGUF/HF Merged export—are built into the Desktop App UI (`DataForge.app`) and `StudioService` Python API.

---

## Running Exported Models Locally

After exporting a standalone model from **Eval Lab**:

- **Ollama / `llama.cpp` (CausalLM GGUF Q4_K_M / Q8_0 / F16):**
  ```bash
  ollama create my-custom-model -f ./studio/exports/my-custom-model.Modelfile
  ollama run my-custom-model
  ```
- **MLX on Apple Silicon (`hf_merged`):** Point `mlx_lm` directly at the exported folder (Local mode) or extracted Safetensors directory (Colab `.zip`).
- **CTranslate2 (`facebook/nllb-200-distilled-600M` → `hf_merged`):** Convert the merged Seq2Seq checkpoint directory with `ct2-transformers-converter` (`int8`) for fast local translation.

---

## Desktop App (`DataForge.app` — macOS Apple Silicon)

Download the latest prebuilt `DataForge_0.1.0_aarch64.dmg` from [GitHub Releases](../../releases) (unsigned/ad-hoc signed open-source build: right-click `DataForge.app` → **Open** on first launch), or build from source.

The native desktop shell combines Tauri v2 (Rust), React 19, and a frozen Python 3.12 stdlib sidecar. See [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md) for full prerequisites, build steps, and signing details:

```bash
cd apps/desktop
npm ci
sh scripts/bootstrap_sidecar_build_env.sh
npm run build:release
```

Generated bundles are written under `apps/desktop/src-tauri/target/release/bundle/`.

---

## Optional Runtime Extras

Core TXT/Markdown/subtitle pipelines, O(1)-row Streaming Weight Surgery, and the Colab bridge work with zero extras in the core sidecar. For **Local GPU/MPS Compute** (`execution_mode="local"`), point DataForge's **Local Python Path** setting to a Python environment containing PyTorch/Transformers/PEFT/TRL/Safetensors (verified via **Probe Hardware**). Install optional document/media CLI dependencies separately when needed:

```bash
python -m pip install ".[docling]"        # PDF/DOCX/PPTX via Docling
python -m pip install ".[unstructured]"   # Fallback document parsing
python -m pip install ".[asr]"            # Local FasterWhisper ASR
python -m pip install ".[nllb]"           # Local NLLB teacher translation
```

Check environment readiness at any time:

```bash
dataforge doctor --workspace ./my-workspace --documents
dataforge doctor --workspace ./my-workspace --media --asr-model /path/to/whisper-model
```

---

## Security, Privacy & Colab Boundaries

- **Credentials stay local:** Google OAuth client secrets and tokens are stored only inside `<workspace>/.secrets/` (`0600`) and automatically redacted from logs, diagnostics, and IPC messages.
- **No proxy or account sharing:** DataForge connects directly from your machine to Google Colab using your own Google account, or generates standalone `.ipynb` files for manual execution.
- **License isolation:** Remote Colab scripts strictly install Apache-2.0 `unsloth` and standard ecosystem packages (`transformers`, `peft`, `trl`, `datasets`, `safetensors`, `torch`).
- **Strict sidecar stdlib isolation:** `DataForge.app` bundles only pure Python stdlib modules; heavy local ML workloads (`execution_mode="local"`) and optional NumPy shard surgery workers run strictly inside your configured external Python subprocess (`local_python`).
- **Workspace separation:** Uninstalling `DataForge.app` leaves your workspaces, SQLite state, trained adapters, steering vectors, and exported models untouched.

---

## Documentation & License

- Architecture & dataflow overview: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- macOS Desktop build & release notes: [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)
- License: [`Apache License 2.0`](LICENSE)
