# DataForge Architecture

DataForge combines a **local-first training-data workbench** with a **Google Colab GPU Studio** so you can move from raw files to verified datasets, LoRA fine-tunes, activation/neuron steering vectors, weight surgery, and standalone local models (GGUF / HuggingFace Merged) in one guided pipeline.

---

## 1. Five Core Pillars

| # | Pillar | Core Packages (`src/dataforge/`) | Responsibility |
|---|---|---|---|
| **1** | **Ingest** | `sources`, `connectors`, `documents`, `subtitles`, `media`, `segmenters` | Ingest TXT, Markdown, SRT/VTT/ASS subtitles, PDF/DOCX/PPTX documents, and media into content-addressed immutable artifacts. |
| **2** | **Workbench** | `domain`, `pipeline`, `executors`, `artifacts`, `cache`, `state`, `datasets`, `reviews`, `studio/pairs.py` | Track dataset lineage in SQLite, run deterministic QA/review/repair workflows, export Unsloth SFT JSONL, and manage contrastive pairs. |
| **3** | **Model Studio** | `studio/colab.py`, `studio/finetune.py`, `studio/steering.py`, `studio/service.py`, `studio/weights.py` | Connect to user-owned Google Colab runtimes (OAuth 2.0 + 1-click `.ipynb` fallback) for LoRA fine-tuning, steering vector extraction, and standalone model export. |
| **4** | **Eval Lab & Surgery** | `studio/steering.py`, `studio/weights.py`, `apps/desktop/src/StudioPages.tsx`, `apps/desktop/src/WeightVectorInspector.tsx` | Compare Base vs. Steered vs. Fine-tuned outputs (single prompt or up to 16-prompt Batch Eval on one VM), tune `alpha` across `[-20.0, 20.0]`, inspect safetensors heatmaps, and scale/ablate/clamp weights & vectors locally. |
| **5** | **App Shell** | `cli/`, `desktop/`, `apps/desktop/` | Native macOS desktop app (Tauri v2 + React + pure-stdlib frozen Python sidecar) and `dataforge` CLI. |

---

## 2. Two Complementary Optimization Paths

1. **LoRA Fine-Tuning (CausalLM + Seq2Seq):**
   - **CausalLM** (e.g. Qwen 3 0.6B, Qwen 2.5, Llama 3.2, Gemma 2) generates remote scripts using Apache-2.0 `unsloth` + `trl` `SFTTrainer`, with optional Persona Vaccine projection cleanup during training.
   - **Seq2Seq translation** (`facebook/nllb-200-distilled-600M` and compatible mBART/NLLB checkpoints) auto-routes to HuggingFace `AutoModelForSeq2SeqLM` + `peft` `LoraConfig(TaskType.SEQ_2_SEQ_LM)` + `Seq2SeqTrainer`, supporting both Encoder and Decoder target modules.

2. **Contrastive Activation & Neuron Steering:**
   - Extract layer activations from positive vs. negative behavior pairs to isolate trait directions and top contributing MLP neurons without full weight retraining.
   - Evaluate via non-destructive forward hooks (`bake_mode="none"`) or bake directly into weights (`orthogonalize` MLP `down_proj` or `bias_shift` permanent residual bias) across `alpha` in `[-20.0, +20.0]`.
   - Use local **Vector Inspector** controls (`clamp_abs` e.g. `0.05`, `scale`, `keep_top_k`, `zero_neuron_indices`, `normalize`) to prevent activation spikes on compact models.

---

## 3. Standalone Local Model Export (`studio.model.export`)

Exported runs can merge a downloaded LoRA adapter and/or bake a steering vector into a single self-contained model ready for local Apple Silicon or CPU/GPU inference:

| Format Key | Output Artifact | Target Local Runtimes |
|---|---|---|
| `gguf_q4_k_m` | 4-bit quantized `.gguf` + `.Modelfile` | Ollama (`ollama create <slug> -f <slug>.Modelfile`), `llama.cpp` |
| `gguf_q8_0` | 8-bit quantized `.gguf` + `.Modelfile` | Ollama, `llama.cpp` |
| `gguf_f16` | 16-bit full-precision `.gguf` + `.Modelfile` | Ollama, `llama.cpp`, downstream quantization |
| `hf_merged` | Merged HuggingFace Safetensors `.zip` | MLX (`mlx_lm`), CTranslate2 (`ct2-transformers-converter`), vLLM |

*Note:* Seq2Seq models (NLLB/mBART) export to `hf_merged`; GGUF conversion and MLP steering baking apply to CausalLM checkpoints. Direct browser/sidecar artifact download is capped at **512 MiB** (`536,870,912` bytes); larger exported artifacts remain on the Colab runtime workspace with their remote path recorded in run metadata.

---

## 4. Colab Bridge, Telemetry & Security Boundaries

- **BYO-Account Only:** Connects strictly with the user's own Google OAuth 2.0 Desktop credentials (PKCE loopback login) or generates self-contained `.ipynb` notebooks for manual upload/execution.
- **GPU Cost Control & Auto-Shutdown:** `keep_alive=False` is enforced by default — Colab VMs allocate only on job launch and are automatically deleted after completion. Opt-in multi-GPU fallback (`T4 High-RAM / L4 / G4`) stays disabled unless explicitly enabled.
- **Live Telemetry:** Colab Jupyter WebSocket streams parse `DATAFORGE_EVENT:{...}` lines in real time (emitting `train_step` loss/epoch and stage transitions into the desktop Run Monitor).
- **Local Secret Isolation:** OAuth client credentials and refresh/access tokens live exclusively under `<workspace>/.secrets/` (`0600` permissions) and are scrubbed from diagnostics, RPC responses, and logs.
- **Apache-2.0 License Hygiene:** Remote scripts install and invoke Apache-2.0 `unsloth` and standard ecosystem libraries (`transformers`, `peft`, `trl`, `datasets`, `safetensors`, `torch`); AGPL components remain excluded.
- **Stdlib Sidecar Guarantee:** The desktop Python sidecar (`src/dataforge/**`) stays pure Python standard library at import time — heavy ML/document libraries never enter the packaged desktop binary.
