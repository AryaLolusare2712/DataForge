# DataForge Architecture

DataForge combines a **local-first training-data workbench** with a **dual-mode Model Studio (Local Apple Silicon MPS / NVIDIA CUDA / CPU & Google Colab GPU)** so you can move from raw files to verified datasets, LoRA fine-tunes (with optional LISA layer sampling), activation/neuron steering vectors, O(1)-RAM streaming weight surgery, and standalone local models (GGUF / HuggingFace Merged) in one guided pipeline.

---

## 1. Five Core Pillars

| # | Pillar | Core Packages (`src/dataforge/`) | Responsibility |
|---|---|---|---|
| **1** | **Ingest** | `sources`, `connectors`, `documents`, `subtitles`, `media`, `segmenters` | Ingest TXT, Markdown, SRT/VTT/ASS subtitles, PDF/DOCX/PPTX documents, and media into content-addressed immutable artifacts. |
| **2** | **Workbench** | `domain`, `pipeline`, `executors`, `artifacts`, `cache`, `state`, `datasets`, `reviews`, `studio/pairs.py` | Track dataset lineage in SQLite, run deterministic QA/review/repair workflows, export Unsloth SFT JSONL, and manage contrastive pairs. |
| **3** | **Model Studio** | `studio/local.py`, `studio/colab.py`, `studio/finetune.py`, `studio/steering.py`, `studio/service.py`, `studio/weights.py` | Probe local hardware/Python ML runtimes (`studio.local.probe`) or connect to user-owned Google Colab runtimes (OAuth 2.0 + 1-click `.ipynb` fallback) for LoRA fine-tuning (including LISA layer sampling), steering extraction, and standalone export. |
| **4** | **Eval Lab & Surgery** | `studio/steering.py`, `studio/weights.py`, `apps/desktop/src/StudioPages.tsx`, `apps/desktop/src/WeightVectorInspector.tsx` | Compare Base vs. Steered vs. Fine-tuned outputs (single prompt or up to 16-prompt Batch Eval), tune `alpha` across `[-20.0, 20.0]`, run O(1)-RAM shard-by-shard Streaming Weight Surgery (`studio.weights.stream_bake`), inspect `.safetensors` files or checkpoint directories, and clamp/mute steering vectors locally. |
| **5** | **App Shell** | `cli/`, `desktop/`, `apps/desktop/` | Native macOS desktop app (Tauri v2 + React + pure-stdlib frozen Python sidecar) and `dataforge` CLI. |

---

## 2. Two Complementary Optimization Paths

1. **LoRA Fine-Tuning (CausalLM + Seq2Seq across Local & Colab):**
   - **Local Compute (`execution_mode="local"`)** runs scripts directly inside the user's configured external Python environment (`local_python`) targeting Apple Silicon **MPS**, NVIDIA **CUDA**, or **CPU**, using HuggingFace `transformers` + `peft` + `trl` (and optional **LISA layer sampling** `lisa_layers` to freeze intermediate layers per run and cut optimizer memory on constrained VRAM/unified memory).
   - **Colab CausalLM** (e.g. Qwen 3 0.6B, Qwen 2.5, Llama 3.2, Gemma 2) generates remote scripts using Apache-2.0 `unsloth` + `trl` `SFTTrainer`, with optional Persona Vaccine projection cleanup during training.
   - **Seq2Seq translation** (`facebook/nllb-200-distilled-600M` and compatible mBART/NLLB checkpoints) auto-routes to HuggingFace `AutoModelForSeq2SeqLM` + `peft` `LoraConfig(TaskType.SEQ_2_SEQ_LM)` + `Seq2SeqTrainer`, supporting both Encoder and Decoder target modules (`L0`/`0`/`E0`/`D0`).

2. **Contrastive Activation, Multi-Layer Abliteration & O(1)-RAM Streaming Weight Surgery:**
   - Extract layer activations from positive vs. negative behavior pairs to isolate trait directions and top contributing MLP neurons without full weight retraining.
   - Evaluate via non-destructive forward hooks (`bake_mode="none"`), remote multi-layer projection (`o_proj`, `down_proj`, `c_proj`), or local **Streaming Weight Surgery (`studio.weights.stream_bake`)**, which parses Safetensors headers byte-by-byte and rewrites sharded multi-GB/30B–70B+ checkpoints shard-by-shard (`orthogonalize`, `scale`, or `bias_shift`).
   - **Accelerated & Pure-Stdlib Surgery:** Automatically delegates shard processing to an external `local_python` NumPy worker (32 MiB row blocks) when available, with an O(1)-row 2-pass pure-stdlib fallback (`256 KiB` scale chunks) so the desktop sidecar stays dependency-free.
   - **Reload Compatibility Diagnostics:** Inspects `config.json` (`model_type`); if `bias_shift` synthesizes new `.bias` tensors on architectures without native bias weights (e.g. `qwen2`, `qwen3`, `mistral`), DataForge flags `bias_reload_supported: false` and recommends `orthogonalize` for persistent reloads.
   - Use local **Vector Inspector** controls (`clamp_abs` e.g. `0.05`, `scale`, `keep_top_k`, `zero_neuron_indices`, `normalize`) to prevent activation spikes on compact models.

---

## 3. Standalone Local Model Export (`studio.model.export`)

Exported runs can merge a downloaded LoRA adapter and/or bake a steering vector into a single self-contained model ready for local Apple Silicon or CPU/GPU inference:

| Format Key | Output Artifact | Target Local Runtimes |
|---|---|---|
| `gguf_q4_k_m` | 4-bit quantized `.gguf` + `.Modelfile` | Ollama (`ollama create <slug> -f <slug>.Modelfile`), `llama.cpp` |
| `gguf_q8_0` | 8-bit quantized `.gguf` + `.Modelfile` | Ollama, `llama.cpp` |
| `gguf_f16` | 16-bit full-precision `.gguf` + `.Modelfile` | Ollama, `llama.cpp`, downstream quantization |
| `hf_merged` | Merged HuggingFace Safetensors directory (Local mode, O(1) directory move without zipping) or stored `.zip` (Colab mode) | MLX (`mlx_lm`), CTranslate2 (`ct2-transformers-converter`), vLLM |

*Note:* Seq2Seq models (NLLB/mBART) export to `hf_merged`; GGUF conversion and MLP steering baking apply to CausalLM checkpoints. Direct browser/sidecar artifact download from Colab is capped at **512 MiB** (`536,870,912` bytes); larger remote exports remain on the Colab workspace, whereas local `hf_merged` exports write directly to disk under `studio/exports/`.

---

## 4. Runtime Isolation, Colab Bridge & Security Boundaries

- **Sidecar Stdlib Guarantee & External Local Worker:** The frozen desktop Python sidecar (`src/dataforge/**`) stays pure Python standard library at import time — heavy ML/document libraries never enter `DataForge.app`. Local training, steering, and optional NumPy streaming weight surgery run cleanly inside the user's configured `local_python` subprocess.
- **BYO-Account Only (Colab):** Connects strictly with the user's own Google OAuth 2.0 Desktop credentials (PKCE loopback login) or generates self-contained `.ipynb` notebooks for manual upload/execution.
- **GPU Cost Control & Auto-Shutdown:** `keep_alive=False` is enforced by default — Colab VMs allocate only on job launch and are automatically deleted after completion. Opt-in multi-GPU fallback (`T4 High-RAM / L4 / G4`) stays disabled unless explicitly enabled.
- **Live Telemetry:** Both local subprocess stdout/stderr and Colab Jupyter WebSocket streams parse `DATAFORGE_EVENT:{...}` lines in real time (emitting `train_step` loss/epoch and stage transitions into the desktop Run Monitor).
- **Local Secret Isolation:** OAuth client credentials and refresh/access tokens live exclusively under `<workspace>/.secrets/` (`0600` permissions) and are scrubbed from diagnostics, RPC responses, and logs.
- **Apache-2.0 License Hygiene:** Remote scripts install and invoke Apache-2.0 `unsloth` and standard ecosystem libraries (`transformers`, `peft`, `trl`, `datasets`, `safetensors`, `torch`); AGPL components remain excluded.
