# Contributing to DataForge

Thank you for helping improve **DataForge**! Contributions of all kinds are welcome: bug reports (especially real-device testing on Windows & Linux desktop builds), documentation/translation fixes, example datasets, and code pull requests.

---

## Ways to Contribute

- **Report bugs:** Use the [Bug Report form](https://github.com/rikkurea-boop/DataForge/issues/new?template=bug_report.yml) and specify your OS, compute mode (`mps`, `cuda`, `cpu`, or Colab), and DataForge version.
- **Request features or share ideas:** Open a thread in [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions) or submit a [Feature Request](https://github.com/rikkurea-boop/DataForge/issues/new?template=feature_request.yml).
- **Improve docs & AI agent guides:** Updates to [`README.md`](README.md), [`README.vi.md`](README.vi.md), [`AGENTS.md`](AGENTS.md), and [`examples/`](examples/README.md) are always appreciated.

---

## Local Development Setup

### 1. Python Core & CLI

Requires **Python 3.11+**:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

### 2. Desktop Frontend & Tauri Shell

Requires Node.js, Rust/Cargo, and Python **3.12.14** for building the standalone sidecar (see [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md) for OS prerequisites):

```bash
cd apps/desktop
npm ci
npm run check
```

To build a full release bundle on your target OS:

```bash
cd apps/desktop
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Engineering & PR Guidelines

1. **Keep the core & sidecar zero-bloat:** Modules under `src/dataforge/` must remain pure Python standard library on the default path. Heavy ML/document libraries belong only behind optional extras in [`pyproject.toml`](pyproject.toml) or inside external user Python / Colab runtimes.
2. **Maintain cross-platform safety:** Use `pathlib.Path` rather than POSIX-only `/` prefix checks, keep POSIX/Windows locking compatible (`fcntl` / `msvcrt`), and avoid Unix-only assumptions in subprocess or pipe handling.
3. **Protect user privacy:** Never log credentials, OAuth tokens, or unredacted user paths inside bundled binaries (`build_release.py` checks for leaked host paths).
4. **Stay consistent with architecture docs:** Review [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before modifying state schema, JSON-RPC sidecar protocol, or artifact contracts.
5. **Keep PRs focused:** Use [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) and list exact verification commands you ran.
