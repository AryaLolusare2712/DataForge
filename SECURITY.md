# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.2.x` | Yes |
| `0.1.x` | Security fixes only |
| `< 0.1.0` | No |

## Security Architecture

DataForge is designed to run local-first without external telemetry or relay servers:

- **Credential isolation:** Google Colab OAuth secrets and tokens are stored strictly inside `<workspace>/.secrets/` with restrictive (`0600` on POSIX) file permissions and automatically redacted from logs, desktop diagnostics, and error reports.
- **Minimal desktop sidecar:** The packaged desktop sidecar includes only Python 3.12 standard library modules (`apps/desktop/scripts/build_release.py` rejects heavy ML libraries and scans binaries for leaked local filesystem paths).
- **Verified releases:** Official installers are built on GitHub-hosted runners via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) with `SHA256SUMS.txt` published alongside every release.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues or Discussions.**

Instead, use GitHub Private Vulnerability Reporting:

- Open a private advisory at: <https://github.com/rikkurea-boop/DataForge/security/advisories/new>

Include in your report:
1. Affected component (`Desktop app`, `Python sidecar`, `CLI`, or `Google Colab integration`) and DataForge version (`0.2.0`).
2. Operating system and architecture (e.g., macOS Apple Silicon, Windows x64, Linux x64).
3. Step-by-step reproduction instructions, proof-of-concept, or impact assessment.

We aim to acknowledge new reports within **3 business days** and coordinate disclosure once a fix is verified and released.
