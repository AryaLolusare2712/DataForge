[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-Tauri_v2_%2B_React-24C8DB.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** là công cụ chuẩn bị dữ liệu huấn luyện chạy cục bộ (local-first) kết hợp phòng tinh chỉnh và tối ưu mô hình mở (**LoRA + LISA Fine-Tuning**, **Anthropic-style Activation/Neuron Steering**, và **Streaming Weight Surgery O(1) RAM**). Người dùng đưa trực tiếp dữ liệu thật của mình vào kiểm tra chất lượng và rà soát cục bộ, huấn luyện hoặc trích xuất vector điều hướng ngay trên **máy cá nhân (Apple Silicon MPS, NVIDIA CUDA, CPU)** hoặc **GPU Google Colab**, thực hiện phẫu thuật trọng số từng shard trên checkpoint cỡ lớn mà không nạp toàn bộ mô hình vào RAM, chấm đối chiếu tối đa 16 prompt trên một phiên, rồi xuất thành mô hình độc lập (**GGUF** / **HuggingFace Merged**) chạy offline mượt trên Ollama, MLX và CTranslate2.

---

## Tính năng cốt lõi (Quy trình 4 bước)

- **Bước 1 · Nhập & chuẩn hóa dữ liệu cục bộ:** Nhận tệp `.txt`, `.md`, phụ đề `.srt`/`.vtt`/`.ass`, tài liệu PDF/DOCX/PPTX, bản ghi audio/video hoặc tệp cặp SFT `.jsonl`/`.csv`/`.tsv` (kèm cảnh báo QA tiền trạm), lưu trữ bằng Artifact bất biến và quản lý trạng thái bằng SQLite.
- **Bước 2 · Kiểm duyệt & Xuất tập dữ liệu:** Rà soát các mục cần kiểm tra, sửa nội dung kèm chạy lại QA tự động, tìm kiếm toàn workspace, xuất dataset sạch và chuyển thẳng sang **Model Studio** chỉ bằng 1 chạm.
- **Bước 3 · Model Studio (Cục bộ MPS/CUDA/CPU & Cầu nối Google Colab):**
  - **Hai chế độ thực thi (Local & Colab):** Dò phần cứng và môi trường Python ML cục bộ (`studio.local.probe`) để chạy trực tiếp trên **Apple Silicon MPS**, **NVIDIA CUDA** hoặc **CPU** (`execution_mode="local"` qua Desktop UI / RPC / `StudioService`), hoặc kết nối **Google Colab GPU** qua OAuth 2.0 và sổ tay `.ipynb` 1 chạm.
  - **Fine-tune LoRA + Lấy mẫu tầng LISA (`lisa_layers`):** Sẵn cấu hình cho các mô hình gọn nhẹ đến tầm trung (`Qwen3 0.6B`, `Qwen2.5 0.5B/3B/7B`, `Llama 3.2 1B/3B`, `Gemma 2 2B`, hoặc ID HuggingFace/Unsloth tùy chỉnh) cùng dịch thuật `facebook/nllb-200-distilled-600M` (`Seq2SeqTrainer` + LoRA trên cả Encoder & Decoder). Hỗ trợ **LISA** đóng băng các tầng trung gian để giảm tải bộ nhớ optimizer trên VRAM/Unified Memory hạn chế.
  - **Điều hướng hành vi (Contrastive Steering & Persona Vaccine):** Trích xuất steering vector và Top-K neuron MLP từ cặp câu hỏi/trả lời tích cực – tiêu cực, hoặc gắn làm **Persona Vaccine** bảo toàn hành vi trong lúc fine-tune.
  - **Giám sát thời gian thực & Tự tắt GPU:** Stream `DATAFORGE_EVENT` (`train_step`, loss, epoch) qua tiến trình cục bộ hoặc WebSocket Jupyter, mặc định `keep_alive=False` tự giải phóng Colab GPU ngay khi xong việc.
- **Bước 4 · Eval Lab, Streaming Weight Surgery & Xuất mô hình độc lập:**
  - **Streaming Weight Surgery O(1) Tensor RAM (`studio.weights.stream_bake`):** Phẫu thuật trọng số từng shard trực tiếp trên thư mục `.safetensors` (hỗ trợ `orthogonalize` đa tầng `o_proj`/`down_proj`/`c_proj`, `bias_shift`, `layer_scale`) dành cho cả checkpoint lớp 30B–70B+ mà không nạp toàn bộ trọng số vào RAM; tự động tăng tốc theo khối hàng 32 MiB qua worker NumPy của `local_python` hoặc fallback thuần stdlib từng hàng O(1).
  - **Cảnh báo tương thích `bias_shift` & Abliteration đa tầng:** Kiểm tra `config.json` (`model_type`) và cảnh báo rõ ràng (`bias_reload_supported: false`) nếu `bias_shift` tổng hợp tensor `.bias` mới trên kiến trúc không hỗ trợ sẵn MLP bias (`qwen2`, `qwen3`, `mistral`), khuyến nghị dùng `orthogonalize` để tải lại bền vững.
  - **Trình mổ xẻ trọng số & vector:** Xem heatmap norm, lưới trọng số 6×6 cho file LoRA `.safetensors` (khớp đồng nhất khóa tầng `L0`/`0`/`E0`/`D0` và tên module lá) lẫn tóm tắt O(1) header cho cả thư mục checkpoint nhiều shard; hỗ trợ `clamp_abs` (gợi ý `0.05`), lọc `keep_top_k` và tắt neuron nhiễu.
  - **Đối chiếu A/B, Batch Eval 16 prompt & Xuất mô hình (`studio.model.export`):** Thanh trượt `α` từ `-20.0` đến `+20.0`, xuất `gguf_q4_k_m`, `gguf_q8_0`, `gguf_f16` (kèm `.Modelfile` cho Ollama) hoặc `hf_merged` (ghi thẳng thư mục không nén chậm bằng thao tác di chuyển O(1) ở chế độ Local, hoặc `.zip` tối đa 512 MiB trên Colab).

---

## Dùng trực tiếp trên dữ liệu thật của bạn

DataForge chủ động **không** đính kèm bộ dữ liệu mẫu giả lập — kiểm nghiệm trực tiếp trên văn bản, phụ đề hoặc cặp SFT thực tế của chính bạn sẽ phản ánh đúng chất lượng QA, độ ổn định khi steering và hiệu quả fine-tuning.

Các định dạng được hỗ trợ sẵn:
- Văn bản & Markdown (`.txt`, `.md`)
- Phụ đề (`.srt`, `.vtt`, `.ass`, `.ssa`)
- Cặp hội thoại / dịch SFT (`.jsonl`, `.csv`, `.tsv`)
- Tài liệu & Media (`.pdf`, `.docx`, `.pptx`, audio/video khi cài thêm optional extras bên dưới)

---

## Cài đặt & Chạy nhanh qua CLI

Yêu cầu **Python 3.11+**. Phần lõi chỉ sử dụng thư viện chuẩn Python (`sqlite3`, `http.client`, `json`), không ép tải thư viện ML nặng về máy cá nhân:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Kiểm tra nhanh:

```bash
dataforge --help
dataforge studio --help
```

### 1. Xử lý dữ liệu & kiểm tra chất lượng cục bộ

```bash
# Khởi tạo workspace cục bộ
dataforge init --workspace ./my-workspace

# Nạp và kiểm tra tệp văn bản hoặc phụ đề của bạn
dataforge run --workspace ./my-workspace --source ./du-lieu-cua-ban.txt --profile text
# hoặc phụ đề:
dataforge run --workspace ./my-workspace --source ./phu-de.srt --profile subtitle

# Xem trạng thái, xác minh và xuất dataset sạch
dataforge status --workspace ./my-workspace
dataforge verify --workspace ./my-workspace --run RUN_ID
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
dataforge dataset verify MANIFEST_ARTIFACT_ID --workspace ./my-workspace
```

### 2. Model Studio & Điều hướng vector qua CLI

```bash
# Đăng nhập Google OAuth 2.0 bằng thông tin Desktop của chính bạn
# (có thể bỏ qua bước này nếu chỉ muốn xuất file .ipynb chạy thủ công)
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Kiểm tra trạng thái Studio
dataforge studio overview --workspace ./my-workspace

# Chạy fine-tune Unsloth LoRA (hoặc thêm --execution-mode notebook_fallback)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest MANIFEST_ARTIFACT_ID \
  --epochs 1 --lora-r 16 --learning-rate 0.0002

# Thêm cặp đối lập, trích xuất steering vector và chạy so sánh A/B
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise_technical \
  --prompt "Giải thích ngắn gọn cơ chế KV cache." \
  --positive "Tóm tắt gạch đầu dòng kèm công thức bộ nhớ rõ ràng." \
  --negative "Mở bài dài dòng, lan man trước khi đi vào trọng tâm."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise_technical \
  --layer-fraction 0.6

dataforge studio steer-compare \
  --workspace ./my-workspace \
  --vector-id VECTOR_ID \
  --prompt "Khi nào nên chọn LoRA rank r=16?" \
  --alpha 10.0 --bake-mode bias_shift
```

> Toàn bộ giao diện trực quan — gồm Nhập nhanh SFT, Dò phần cứng cục bộ (`MPS`/`CUDA`/`CPU`), LISA, dịch NLLB-200, Streaming Weight Surgery O(1) RAM, Weight/Vector Inspector, Batch Eval 16 prompt và xuất GGUF/HF Merged — được tích hợp sẵn trong ứng dụng desktop `DataForge.app` và API Python `StudioService`.

---

## Chạy mô hình đã xuất trên máy cá nhân

Sau khi xuất mô hình độc lập tại **Eval Lab**:

- **Ollama / `llama.cpp` (CausalLM GGUF Q4_K_M / Q8_0 / F16):**
  ```bash
  ollama create my-custom-model -f ./studio/exports/my-custom-model.Modelfile
  ollama run my-custom-model
  ```
- **MLX trên Apple Silicon (`hf_merged`):** Trỏ `mlx_lm` trực tiếp vào thư mục đã xuất (chế độ Local) hoặc thư mục Safetensors sau khi giải nén `.zip` (chế độ Colab).
- **CTranslate2 (`facebook/nllb-200-distilled-600M` → `hf_merged`):** Chuyển đổi thư mục Seq2Seq đã gộp sang `int8` bằng `ct2-transformers-converter` để dịch cực nhanh trên CPU/Apple Silicon.

---

## Ứng dụng Desktop (`DataForge.app` — macOS Apple Silicon)

Tải sẵn bộ cài `DataForge_0.1.0_aarch64.dmg` tại mục [GitHub Releases](../../releases) (bản mã nguồn mở ký ad-hoc: lần đầu mở hãy chuột phải `DataForge.app` → **Open**), hoặc tự đóng gói từ mã nguồn.

Ứng dụng gốc được xây dựng bằng Tauri v2 (Rust), React 19 và sidecar Python 3.12 đóng băng thuần stdlib. Xem chi tiết yêu cầu môi trường và đóng gói tại [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md):

```bash
cd apps/desktop
npm ci
sh scripts/bootstrap_sidecar_build_env.sh
npm run build:release
```

Bản đóng gói `.app` và `.dmg` được tạo tại `apps/desktop/src-tauri/target/release/bundle/`.

---

## Gói mở rộng tùy chọn

Luồng TXT/Markdown/phụ đề, Streaming Weight Surgery O(1) thuần stdlib và cầu nối Colab chạy trực tiếp không cần thư viện ngoài trong sidecar. Với chế độ **Tính toán cục bộ GPU/MPS** (`execution_mode="local"`), hãy trỏ mục **Local Python Path** tới môi trường Python đã cài sẵn PyTorch/Transformers/PEFT/TRL/Safetensors (kiểm tra bằng nút **Probe Hardware**). Cài thêm các gói CLI tùy chọn khác khi cần:

```bash
python -m pip install ".[docling]"        # PDF/DOCX/PPTX qua Docling
python -m pip install ".[unstructured]"   # Fallback phân tích tài liệu
python -m pip install ".[asr]"            # Bóc băng ASR cục bộ bằng FasterWhisper
python -m pip install ".[nllb]"           # Teacher NLLB chạy cục bộ
```

Kiểm tra khả năng đáp ứng môi trường trước khi chạy:

```bash
dataforge doctor --workspace ./my-workspace --documents
dataforge doctor --workspace ./my-workspace --media --asr-model /path/to/whisper-model
```

---

## Bảo mật, Quyền riêng tư & Điều khoản Colab

- **Token & khóa bí mật ở lại máy bạn:** Thông tin OAuth client và token Colab chỉ lưu trong `<workspace>/.secrets/` (`0600`), tự động che khỏi log, chẩn đoán và RPC.
- **Không dùng proxy hay tài khoản dùng chung:** Giao tiếp thẳng từ máy cá nhân tới runtime Colab thuộc tài khoản Google của chính người dùng, hoặc chạy qua file `.ipynb` độc lập.
- **Tách bạch bản quyền thư viện từ xa:** Script sinh ra trên Colab chỉ cài `unsloth` bản `Apache-2.0` cùng hệ sinh thái tiêu chuẩn (`transformers`, `peft`, `trl`, `datasets`, `safetensors`, `torch`).
- **Tách bạch sidecar thuần stdlib:** Bên trong `DataForge.app` chỉ đóng gói thư viện chuẩn Python; mọi tác vụ ML cục bộ (`execution_mode="local"`) và worker NumPy cho phẫu thuật trọng số đều chạy tách biệt qua tiến trình con `local_python` do người dùng cấu hình.
- **Tách riêng dữ liệu khi gỡ app:** Việc xóa `DataForge.app` không ảnh hưởng tới workspace SQLite, adapter, steering vector hay mô hình đã xuất.

---

## Tài liệu & Giấy phép

- Kiến trúc hệ thống v2: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Hướng dẫn build & phát hành Desktop macOS: [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)
- Giấy phép phát hành: [`Apache License 2.0`](LICENSE)
