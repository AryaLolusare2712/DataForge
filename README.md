[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** is a desktop app and CLI for preparing training datasets, fine-tuning and steering open-weight models, and exporting standalone checkpoints — running on your own machine (**Apple Silicon, NVIDIA GPU, CPU**) or on **Google Colab**.

[Releases](https://github.com/rikkurea-boop/DataForge/releases) · [Architecture](docs/ARCHITECTURE.md) · [Desktop Build Guide](docs/DESKTOP_RELEASE.md) · [AI Agent Guide](AGENTS.md)

---

## Features

- **Dataset preparation:** Ingest text, Markdown, subtitles, documents, or SFT files (`.jsonl`, `.csv`, `.tsv`), run quality checks and human review, and export clean training sets.
- **Hybrid compute:** Run jobs directly on local hardware (MPS, CUDA, CPU) or on your own Google Colab GPU via OAuth 2.0 or exported `.ipynb` notebooks.
- **Fine-tuning & steering:** Train LoRA adapters (CausalLM and Seq2Seq), extract contrastive steering vectors, and inspect weights/neurons.
- **Low-memory weight surgery:** Edit sharded `.safetensors` checkpoints shard by shard without loading full models into RAM.
- **Evaluation & export:** Compare base, steered, and fine-tuned outputs (single or batch prompts) and export standalone **GGUF** (Ollama, `llama.cpp`) or **HuggingFace Merged** (MLX, CTranslate2) models.
- **Zero-bloat core:** Pure Python standard-library core and desktop sidecar; heavy ML dependencies remain in your external Python environment or Colab.

---

## Installation

### Desktop App (macOS, Windows & Linux)

Installers are built natively per OS via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) and published on [GitHub Releases](https://github.com/rikkurea-boop/DataForge/releases) (or built locally from source):

- **macOS (Apple Silicon `arm64`):** Download `DataForge_0.1.0_aarch64.dmg`. *The open-source build is ad-hoc signed — on first launch, right-click `DataForge.app` → **Open**.*
- **Windows (`x64`):** Download the NSIS `.exe` setup or `.msi` installer (when attached to the release) or build natively on Windows from source; WebView2 Bootstrapper is included.
- **Linux (`x64` / `arm64`):** Download `.deb` (`sudo apt install ./DataForge_*.deb`) or `.AppImage` (`chmod +x` and run) when attached to the release, or build natively on Linux from source.

### CLI & Python Package

Requires **Python 3.11+** (works natively on **macOS**, **Linux**, and **Windows**):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
```

Optional CLI extras (install only what you need):

```bash
python -m pip install ".[docling]"        # PDF/DOCX/PPTX parsing
python -m pip install ".[unstructured]"   # Fallback document parsing
python -m pip install ".[asr]"            # Local Whisper transcription
python -m pip install ".[nllb]"           # Local NLLB translation
```

For local GPU/MPS execution in `DataForge.app`, point **Local Python Path** to a Python environment with PyTorch, Transformers, PEFT, TRL, and Safetensors.

---

## Quick Start

### Prepare & Export a Dataset

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

### Fine-Tune & Steer (CLI)

```bash
# Optional: authenticate with your own Google OAuth Desktop credentials for Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Launch fine-tuning (add --execution-mode notebook_fallback for .ipynb export)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest MANIFEST_ARTIFACT_ID

# Extract a steering vector and compare outputs
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise \
  --prompt "Explain KV cache." \
  --positive "Concise summary with memory formula." \
  --negative "Long rambling introduction."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise
```

> Local MPS/CUDA/CPU execution, streaming weight surgery, weight/vector inspection, batch evaluation, and model export are available through `DataForge.app` and the `StudioService` Python API.

### Run Exported Models

```bash
# Ollama (GGUF export)
ollama create my-model -f ./studio/exports/my-model.Modelfile
ollama run my-model
```

Exported `hf_merged` directories can be loaded directly with `mlx_lm` or converted with `ct2-transformers-converter`.

---

## Build from Source

Requires Node.js, Rust, and Python 3.12.14 on the target OS (**macOS**, **Windows**, or **Linux**, see [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):

```bash
cd apps/desktop
npm ci
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Security & Privacy

- **Local credentials:** OAuth secrets and tokens are stored only in `<workspace>/.secrets/` (`0600`) and redacted from logs and diagnostics.
- **Direct BYO-account Colab:** Connects directly to your own Google account with automatic VM shutdown after jobs finish.
- **Isolated runtime:** The packaged desktop app bundles only pure Python stdlib; uninstalling the app leaves your workspaces and exported models intact.

---

## Documentation & License

- [AI Agent Operation Guide (`AGENTS.md`)](AGENTS.md) — Step-by-step Desktop tab manual, CLI `--json` flags, `StudioService` API, and error recovery
- [Architecture & Technical Reference](docs/ARCHITECTURE.md)
- [Cross-Platform Desktop Build & Release Guide](docs/DESKTOP_RELEASE.md)
- Licensed under [Apache License 2.0](LICENSE)
