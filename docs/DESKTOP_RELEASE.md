# DataForge Desktop Release Notes

## Product & Support Scope

- **Application:** `DataForge.app` (`com.dataforge.desktop`)
- **Current version:** `0.1.0` (defined in `apps/desktop/src-tauri/tauri.conf.json`)
- **Primary desktop target:** macOS Apple Silicon (`arm64`), minimum macOS `11.0`. Windows is not packaged yet (see the Windows roadmap below).
- **Local-first execution & compute isolation:** TXT, Markdown, and SRT/VTT/ASS subtitle curation, O(1)-RAM Streaming Weight Surgery (`studio.weights.stream_bake`), and checkpoint directory inspection run locally inside the chosen workspace. Optional Local GPU/MPS LoRA & steering runs (`execution_mode="local"`) execute in the user's configured external Python ML environment (`local_python`), keeping the packaged desktop sidecar pure Python stdlib. Google Colab GPU integration activates only when configured by the user with their own Google OAuth 2.0 credentials (or via exported `.ipynb` notebooks).
- **Optional runtimes:** Missing optional dependencies (Docling, Unstructured, FFmpeg/FasterWhisper, local NLLB weights) are reported explicitly through diagnostics and never silently downloaded on startup.
- **Quality & verification labels:** Deterministic schema/QA checks (such as `SILVER`) confirm structural and validation rules on your dataset, not human translation accuracy or legal rights clearance.

---

## Reproducible macOS (`arm64`) Build

### Prerequisites

- macOS on Apple Silicon (`arm64`) with Xcode Command Line Tools
- Rust & Cargo (matching `apps/desktop/src-tauri/Cargo.lock`)
- Node.js & npm (matching `apps/desktop/package-lock.json`)
- Python **3.12.14** for building the standalone PyInstaller sidecar (build-time only inside ignored `apps/desktop/.venv`, never required by end users running `.app`)

### Build Commands

From the repository root:

```bash
cd apps/desktop
npm ci
sh scripts/bootstrap_sidecar_build_env.sh
npm run build:release
```

What `npm run build:release` executes:
1. Validates Python `3.12.14` and the exact pinned sidecar build dependencies in `apps/desktop/sidecar-build-requirements.txt`.
2. Builds a clean PyInstaller stdlib sidecar (`src/dataforge/desktop/__main__.py` + SQLite migrations) and rejects accidental heavy ML/document dependencies (`torch`, `transformers`, `docling`, etc.) from the sidecar bundle.
3. Type-checks and builds the React/TypeScript UI (`tsc --noEmit && vite build`).
4. Compiles the Tauri v2 shell with source-path remapping (`HOME`, `CARGO_HOME`, `TMPDIR`, repo root) so local developer filesystem paths are not embedded in the release binaries.
5. Verifies `codesign --verify --deep --strict`, inspects `Info.plist` / binary SHA-256 parity between `.app` and `.dmg`, and scans the packaged bundle for leaked local paths.

Generated outputs appear in:
- `apps/desktop/src-tauri/target/release/bundle/macos/DataForge.app`
- `apps/desktop/src-tauri/target/release/bundle/dmg/DataForge_0.1.0_aarch64.dmg`

---

## Signing, Notarization & Gatekeeper

By default, local source builds use Tauri's ad-hoc signature identity (`-`):
- `DEVELOPER ID SIGNING`: Not established for generic source builds (`Signature=adhoc`)
- `NOTARIZATION`: Not performed without Apple Developer ID credentials
- `codesign --verify --deep --strict` confirms binary integrity of the packaged bundle; macOS Gatekeeper may require right-click -> **Open** on first launch for locally unsigned builds.

---

## Installation, Removal & Data Separation

- Drag `DataForge.app` from the DMG into `/Applications` (or copy the generated bundle).
- Removing `DataForge.app` never deletes or alters your selected workspace (`state/` SQLite database, `artifacts/`, `studio/`, exports, or `.secrets/`).
- App preferences (`desktop-preferences.json`, storing the active workspace path) are managed in macOS Application Support under `com.dataforge.desktop`.

---

## Windows Roadmap (Planned)

1. Replace POSIX `fcntl` file locking with cross-platform file locking while keeping SQLite state authoritative.
2. Bundle a matching frozen Windows Python sidecar under the same stdlib-only audit gate.
3. Validate WebView2 packaging, native dialogs, Unicode path handling, and MSI/NSIS installation cleanly isolated from user workspaces.
