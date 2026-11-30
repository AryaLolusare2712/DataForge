[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-Tauri_v2_%2B_React-24C8DB.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** is a local-first training data workbench and open-weight model optimization studio. Bring your own raw text, subtitles, documents, or SFT JSONL/CSV/TSV pairs, run deterministic quality checks and human review locally, launch **Unsloth LoRA fine-tuning** or **Anthropic-style activation/neuron steering** on your own Google Colab GPU runtime, inspect and surgically edit layer weights or steering neurons, benchmark up to 16 prompts in a single VM session, and export standalone **GGUF** or **HuggingFace Merged** models for local inference (Ollama, MLX, `llama.cpp`, CTranslate2).

---

## Key Capabilities

- **Step 1 · Local-First Ingestion & SFT Import:** Ingest TXT, Markdown, SRT/VTT/ASS subtitles, PDF/DOCX/PPTX documents, audio/video transcripts, or ready-made SFT `.jsonl`/`.csv`/`.tsv` pairs with pre-flight QA warnings into content-addressed immutable artifacts tracked by SQLite.
- **Step 2 · Review, Repair & Dataset Export:** Inspect flagged items, record human corrections with automatic re-validation, search datasets workspace-wide, export clean SFT datasets, and hand off directly into **Model Studio**.
- **Step 3 · Model Studio (Google Colab GPU Bridge):**
  - **Unsloth LoRA Fine-Tuning (CausalLM):** Presets for compact & mid-size models (`Qwen3 0.6B`, `Qwen2.5 0.5B/3B/7B`, `Llama 3.2 1B/3B`, `Gemma 2 2B`, or custom HuggingFace/Unsloth IDs) using Apache-2.0 `unsloth` + `trl`.
  - **Seq2Seq Translation Fine-Tuning:** First-class support for `facebook/nllb-200-distilled-600M` (`Seq2SeqTrainer` + LoRA across Encoder & Decoder).
  - **Anthropic-Style Contrastive Steering:** Extract layer steering vectors and Top-K MLP neuron attributions from positive/negative prompt pairs, or inject a **Persona Vaccine** vector into LoRA training.
  - **Live Telemetry & GPU Auto-Shutdown:** Stream `DATAFORGE_EVENT` training loss/step updates over Jupyter WebSocket, enforce `keep_alive=False` automatic VM termination after completion, or use 1-click self-contained `.ipynb` notebooks when offline.
- **Step 4 · Eval Lab, Weight/Vector Surgery & Standalone Export:**
  - **Side-by-Side & Batch Evaluation:** Tune steering strength `α` in `[-20.0, +20.0]`, switch between inference-only hooks or permanent baking (`orthogonalize` `down_proj` / `bias_shift`), and run single-prompt or **up to 16-prompt Batch Eval** on one Colab VM.
  - **Weight & Vector Inspector:** Visualize layer × submodule norm heatmaps, inspect 6×6 weight tiles and histograms, scale/ablate LoRA layers (including Encoder/Decoder splits), or stabilize steering vectors via `clamp_abs` (recommended `0.05`), `keep_top_k`, and neuron muting.
  - **Standalone Local Model Export (`studio.model.export`):** Merge LoRA weights and/or bake a steering vector directly into `gguf_q4_k_m`, `gguf_q8_0`, `gguf_f16` (with an auto-generated Ollama `.Modelfile`), or `hf_merged` `.zip` (for MLX & CTranslate2), guarded by a 512 MiB direct download cap.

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

> Full interactive workflows—including Quick SFT Import, NLLB-200 translation training, live telemetry timeline, Weight/Vector Surgery Inspector, 16-prompt Batch Eval, and GGUF/HF Merged export—are built into the Desktop App UI (`DataForge.app`).

---

## Running Exported Models Locally

After exporting a standalone model from **Eval Lab**:

- **Ollama / `llama.cpp` (CausalLM GGUF Q4_K_M / Q8_0 / F16):**
  ```bash
  ollama create my-custom-model -f ./studio/exports/my-custom-model.Modelfile
  ollama run my-custom-model
  ```
- **MLX on Apple Silicon (`hf_merged` `.zip`):** Extract the merged Safetensors directory and run or quantize with `mlx_lm`.
- **CTranslate2 (`facebook/nllb-200-distilled-600M` → `hf_merged` `.zip`):** Extract and convert the merged Seq2Seq checkpoint with `ct2-transformers-converter` (`int8`) for fast local translation.

---

## Desktop App (`DataForge.app` — macOS Apple Silicon)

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

Core TXT/Markdown/subtitle pipelines and the Model Studio / Colab bridge work with zero extras. Install optional dependencies separately when needed:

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
- **Workspace separation:** Uninstalling `DataForge.app` leaves your workspaces, SQLite state, trained adapters, steering vectors, and exported models untouched.

---

## Documentation & License

- Architecture & dataflow overview: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- macOS Desktop build & release notes: [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)
- License: [`Apache License 2.0`](LICENSE)
