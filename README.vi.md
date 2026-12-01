[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** là ứng dụng desktop và CLI hỗ trợ chuẩn bị dữ liệu huấn luyện, tinh chỉnh và điều chỉnh hành vi mô hình mã nguồn mở, đồng thời xuất mô hình độc lập — chạy trên **máy cá nhân (Apple Silicon, NVIDIA GPU, CPU)** hoặc **Google Colab**.

[Bản phát hành](https://github.com/rikkurea-boop/DataForge/releases) · [Kiến trúc hệ thống](docs/ARCHITECTURE.md) · [Hướng dẫn build Desktop](docs/DESKTOP_RELEASE.md) · [Hướng dẫn cho AI Agent](AGENTS.md)

---

## Tính năng chính

- **Chuẩn bị dữ liệu:** Nhập văn bản, Markdown, phụ đề, tài liệu hoặc tệp SFT (`.jsonl`, `.csv`, `.tsv`), kiểm tra chất lượng, duyệt thủ công và xuất tập huấn luyện sạch.
- **Chạy linh hoạt Local & Colab:** Thực thi trực tiếp trên phần cứng cá nhân (MPS, CUDA, CPU) hoặc kết nối GPU Google Colab của chính bạn qua OAuth 2.0 và tệp `.ipynb`.
- **Tinh chỉnh & điều hướng mô hình:** Huấn luyện adapter LoRA (CausalLM và Seq2Seq), trích xuất vector điều hướng và kiểm tra trọng số/neuron.
- **Chỉnh sửa trọng số tiết kiệm RAM:** Xử lý trực tiếp checkpoint `.safetensors` chia mảnh theo từng shard mà không cần nạp toàn bộ mô hình vào RAM.
- **Đánh giá & xuất mô hình:** So sánh đầu ra theo từng prompt hoặc theo lô, xuất trực tiếp sang **GGUF** (Ollama, `llama.cpp`) hoặc **HuggingFace Merged** (MLX, CTranslate2).
- **Nhân nhẹ không phụ thuộc nặng:** Phần lõi và sidecar desktop chỉ dùng thư viện chuẩn Python; các thư viện ML nặng nằm tách biệt trong môi trường Python ngoài hoặc trên Colab.

### Tại sao chọn DataForge?

| Điểm mạnh | Giá trị thực tế |
| :--- | :--- |
| **App bản địa siêu nhẹ (~20 MB)** | Sidecar chỉ dùng thư viện chuẩn Python — không nhồi sẵn hàng GB PyTorch vào bộ cài desktop. |
| **Chỉnh sửa trọng số O(1)-RAM & Steering UI** | Xử lý `.safetensors` theo từng shard tiết kiệm RAM, trích xuất và so sánh steering vector trực quan. |
| **Chạy linh hoạt Local & Colab** | Chạy trực tiếp trên Apple Silicon (MPS), NVIDIA CUDA, CPU — hoặc kết nối GPU Google Colab cá nhân. |
| **Sẵn sàng cho AI Agent** | Tích hợp sẵn [`AGENTS.md`](AGENTS.md) để AI agent của bạn tự thao tác các tab, lệnh CLI `--json` và API `StudioService` an toàn. |

---

## Cài đặt

### Ứng dụng Desktop (macOS, Windows & Linux)

Bộ cài từng hệ điều hành được build trực tiếp qua [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) và phát hành tại [GitHub Releases (`v0.1.0`)](https://github.com/rikkurea-boop/DataForge/releases/tag/v0.1.0) (hoặc tự build từ mã nguồn):

| Nền tảng | Kiến trúc | Bộ cài / Tải trực tiếp | Lưu ý lần chạy đầu |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_0.1.0_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/DataForge_0.1.0_aarch64.dmg) | Ký ad-hoc — chuột phải `DataForge.app` → **Open** (hoặc `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_0.1.0_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/DataForge_0.1.0_x64-setup.exe) · [`DataForge_0.1.0_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/DataForge_0.1.0_x64_en-US.msi) | Có sẵn WebView2 bootstrapper; nếu SmartScreen cảnh báo bản chưa ký, chọn **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_0.1.0_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/DataForge_0.1.0_amd64.deb) · [`DataForge_0.1.0_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/DataForge_0.1.0_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_0.1.0_amd64.deb` · `.AppImage`: `chmod +x` rồi chạy (cần WebKitGTK 4.1) |

Kiểm tra toàn vẹn tệp tải về bằng [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.1.0/SHA256SUMS.txt). Máy macOS Intel (`x86_64`) và Linux `arm64` có thể tự build từ mã nguồn theo hướng dẫn bên dưới.

### CLI & Gói Python

Yêu cầu **Python 3.11+** (chạy trực tiếp trên **macOS**, **Linux** và **Windows**):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
```

Gói mở rộng tùy chọn (chỉ cài khi cần):

```bash
python -m pip install ".[docling]"        # Đọc PDF/DOCX/PPTX
python -m pip install ".[unstructured]"   # Bộ đọc tài liệu dự phòng
python -m pip install ".[asr]"            # Bóc băng Whisper cục bộ
python -m pip install ".[nllb]"           # Dịch NLLB cục bộ
```

Để chạy huấn luyện trên GPU/MPS cục bộ trong `DataForge.app`, trỏ **Local Python Path** tới môi trường Python đã cài PyTorch, Transformers, PEFT, TRL và Safetensors.

---

## Bắt đầu nhanh

### Chuẩn bị & xuất dữ liệu

Thư mục [`examples/`](examples/README.md) đi kèm sẵn dữ liệu mẫu (`sample_notes.txt`, `sample_sft.jsonl`, `sample_steering_pairs.jsonl`) để chạy thử ngay:

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

### Tinh chỉnh & điều hướng (CLI)

```bash
# Tùy chọn: đăng nhập Google OAuth Desktop bằng tài khoản của bạn cho Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Chạy fine-tune (thêm --execution-mode notebook_fallback để xuất .ipynb)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest MANIFEST_ARTIFACT_ID

# Thêm cặp đối lập và trích xuất steering vector
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise \
  --prompt "Giải thích ngắn gọn KV cache." \
  --positive "Tóm tắt súc tích kèm công thức bộ nhớ." \
  --negative "Mở bài dài dòng lan man."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise
```

> Chế độ chạy cục bộ MPS/CUDA/CPU, chỉnh sửa trọng số từng shard, kiểm tra trọng số/vector, đánh giá hàng loạt và xuất mô hình được tích hợp trong `DataForge.app` và API Python `StudioService`.

### Chạy mô hình đã xuất

```bash
# Ollama (định dạng GGUF)
ollama create my-model -f ./studio/exports/my-model.Modelfile
ollama run my-model
```

Thư mục `hf_merged` đã xuất có thể dùng trực tiếp với `mlx_lm` hoặc chuyển đổi bằng `ct2-transformers-converter`.

---

## Build từ mã nguồn

Yêu cầu Node.js, Rust và Python 3.12.14 trên hệ điều hành đích (**macOS**, **Windows** hoặc **Linux**, xem [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):

```bash
cd apps/desktop
npm ci
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Bảo mật & Quyền riêng tư

- **Thông tin xác thực ở lại máy bạn:** Khóa OAuth và token chỉ lưu trong `<workspace>/.secrets/` (`0600`), tự động ẩn khỏi log và chẩn đoán.
- **Kết nối thẳng tài khoản Colab cá nhân:** Không qua máy chủ trung gian; tự động tắt GPU VM sau khi hoàn tất.
- **Tách biệt môi trường chạy:** Ứng dụng Desktop chỉ đóng gói thư viện chuẩn Python; gỡ ứng dụng không ảnh hưởng đến workspace và mô hình đã xuất.

---

## Tài liệu & Giấy phép

- [Bộ dữ liệu mẫu chạy thử (`examples/`)](examples/README.md) — Tệp văn bản, SFT JSONL và cặp steering mẫu
- [Hướng dẫn vận hành cho AI Agent (`AGENTS.md`)](AGENTS.md) — Chỉ dẫn từng tab trên Desktop, lệnh CLI `--json`, API `StudioService` và xử lý mã lỗi
- [Kiến trúc & Tài liệu kỹ thuật](docs/ARCHITECTURE.md)
- [Hướng dẫn build & phát hành Desktop đa nền tảng](docs/DESKTOP_RELEASE.md)
- [Nhật ký thay đổi (`CHANGELOG.md`)](CHANGELOG.md) · [Đóng góp (`CONTRIBUTING.md`)](CONTRIBUTING.md) · [Chính sách bảo mật (`SECURITY.md`)](SECURITY.md)
- Phát hành theo giấy phép [Apache License 2.0](LICENSE)
