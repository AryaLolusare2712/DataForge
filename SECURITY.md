# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` (in development) | Yes |
| `0.2.x` | Yes |
| `0.1.x` | Security fixes only |
| `< 0.1.0` | No |

## Security Architecture

DataForge is designed to run local-first without external telemetry or relay servers, using a 4-layer security model:

- **OS Keychain & RAM zeroization:** Workspace secrets (Google Colab OAuth credentials, Hugging Face tokens, and SSH host keys) are stored in the host OS Keychain (`com.dataforge.desktop` via macOS Keychain, Linux Secret Service `secret-tool`, and Windows Credential Manager up to 2,560 bytes per entry) with RAM zeroization (`SecretValue` in Python and `secrecy`/`zeroize` in Rust), automatic log redaction, one-way migration plus zero-overwrite wiping of legacy `<workspace>/.secrets/` plaintext files, and an atomic `0600` file fallback only when no OS keyring is available.
- **AI model supply-chain guardrails:** Model loading defaults to `safetensors`-only with `trust_remote_code=False`, enforces immutable 40-character lowercase Commit-SHA pinning for Hugging Face revisions, statically inspects `.safetensors`, `.zip`, `.gguf` (including large-vocab tokenizers), `.jinja`/`.j2`, and legacy pickle artifacts for disguised pickle payloads, CVE-2024-34359 SSTI expressions, oversized templates, path traversal, and symlinks, and renders chat templates inside `jinja2.sandbox.ImmutableSandboxedEnvironment`.
- **OS kernel subprocess sandboxing:** Local training/eval scripts and plugins run under a credential-stripped environment allowlist (`sanitized_subprocess_env`) inside OS kernel containment (macOS Seatbelt `sandbox-exec` and Linux Landlock LSM, with fail-closed `DATAFORGE_SANDBOX_MODE=enforce` support; Windows currently uses sanitized environment isolation).
- **Minimal desktop sidecar, Tauri hardening & CI audits:** The packaged desktop sidecar uses only Python 3.12 standard library modules (`apps/desktop/scripts/build_release.py` rejects heavy ML libraries and scans binaries for leaked local filesystem paths). The Tauri desktop shell enforces a strict CSP (`default-src 'self'`, `script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`), minimal `core:event:default` capabilities, and `SecretString` IPC bearer tokens. Automated CI gates run via [`.github/workflows/security-audit.yml`](.github/workflows/security-audit.yml) (`cargo-deny`, `osv-scanner`, `gitleaks`, `zizmor`, and a zero-AGPL/GPL license gate), and signed releases are built via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) with `SHA256SUMS.txt`, optional Minisign Ed25519 signatures, and SLSA build provenance attestations.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues or Discussions.**

Instead, use GitHub Private Vulnerability Reporting:

- Open a private advisory at: <https://github.com/rikkurea-boop/DataForge/security/advisories/new>

Include in your report:
1. Affected component (`Desktop app`, `Python sidecar`, `CLI`, or `Google Colab integration`) and DataForge version (e.g. `0.2.0` / `0.3.0`).
2. Operating system and architecture (e.g., macOS Apple Silicon, Windows x64, Linux x64).
3. Step-by-step reproduction instructions, proof-of-concept, or impact assessment.

We aim to acknowledge new reports within **3 business days** and coordinate disclosure once a fix is verified and released.
