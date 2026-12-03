# Changelog

All notable changes to Runprint (`runprint` / `qr`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.14] - 2026-12-04

### Added
- **Machine-Readable CLI JSON Output (`--json`)**:
  - Added `src/qr/cli_reports.py` and `--json` support (`schema_version: 1`) to `qr show` and `qr diff` for scripting and AI agent workflows.
  - `qr show <run_id> --json`: separates `status` from wrapped `exit_code`, includes `error_evidence` excerpts and available log paths.
  - `qr diff <baseline> <current> --json`: outputs structured comparison (`changed`, `unchanged`, `unknown`) across run metadata, parameters, latest metrics, dependency snapshots, and dataset fingerprints.
- **Brand Identity Icon & Web UI Refresh**:
  - Added the Runprint product icon (`assets/runprint-icon.png` and `src/qr/ui/static/runprint-icon.png`).
  - Updated Runprint Hub (`qr ui`) with browser favicon, header brand icon, and `/static/runprint-icon.png` / `/favicon.ico` serving routes.
  - Updated `README.md` with centered hero branding, updated test badge, and `--json` usage documentation.
- **Version Synchronization**:
  - Synchronized package version (`0.1.14`) across `pyproject.toml`, `qr.__version__`, and `runprint.__version__`.

---

## [0.1.13] - 2026-11-05

### Added
- **Intelligent CUDA Anomaly & Swallowed Failure Scanner**:
  - Automatically inspects the trailing tail of execution logs (zero RAM bloat, <5ms) upon run completion.
  - Detects swallowed CUDA fatal errors and silent crashes where user training loops or queue runners caught `except Exception:` without re-raising or setting a non-zero OS exit code.
  - Recognized fatal patterns:
    - CUDA Out of Memory (`torch.OutOfMemoryError`, `CUDA out of memory`)
    - CUDA Kernel Launch Timeout (`CUDA_ERROR_LAUNCH_TIMEOUT`, `the launch timed out`)
    - CUDA Launch Failure & Internal Assertions (`device-side assert triggered`, `an illegal memory access was encountered`)
    - CUBLAS / cuDNN runtime errors (`CUBLAS_STATUS_EXECUTION_FAILED`, `CUDNN_STATUS_INTERNAL_ERROR`)
    - PyTorch DDP / NCCL collective communication timeouts (`NCCL watchdog thread detected failure`, `Watchdog caught collective operation timeout`)
    - Segmentation faults, core dumps, and uncaught fatal Python tracebacks.
  - Overrides run status from false `completed` to `failed`.
  - Captures exact error message in `manifest.error_reason` and SQLite `runs.error_reason`.
  - Added CLI flag `--ignore-log-errors` to `qr run` to preserve OS exit code if log matches are intentional.
  - CLI `qr show`: Displays prominent `Failure Cause` and red error banner when run failed due to log anomaly.
  - CLI `qr doctor --fix`: Automatically scans historical runs in `.qr/index.sqlite`, discovers swallowed errors, repairs run status to `failed`, updates `error_reason`, and recalculates restorability score.
  - Web UI: Shows status badges `failed (exit=0 override)`, warning icons in table views, and full anomaly detail banner on the run overview page.

---

## [Unreleased]

### Added
- **`qr sync` Command & Cache Synchronization Engine**:
  - High-performance incremental synchronization between `.qr/runs/` (Source of Truth) and `.qr/index.sqlite` (Query Cache).
  - External run merging via `qr sync --from <path>` enabling seamless importing of runs from other machines, USB drives, or backups without overwriting project metadata or SQLite tables.
  - Automatic dangling run pruning (`--prune/--no-prune`) when runs are deleted from disk.
  - Automatic Restorability score calculation and backfilling for unindexed manifests.
- **Zero-Friction Auto-Sync**:
  - Automatically detects filesystem run additions/deletions on `qr list` and Web UI (`/api/runs`) requests and triggers fast incremental sync.
  - Added `POST /api/sync` REST endpoint for programmatic and UI cache synchronization.

---

## [0.1.9] - 2026-09-19 (Beta Release)

### Added
- **Dedicated Full-Page Launch Studio & Live Cockpit**:
  - Replaced legacy pop-up modal with a full-page Two-Pane studio architecture (44% preflight & AST configuration, 56% live execution cockpit).
  - Real-time progress bar (0% to 100%) with dynamic regex parser supporting `tqdm` iterations, ETA estimation, and speed calculation (`it/s`).
  - Dual Server-Sent Events (SSE) stream (`/api/stream/<run_id>`) dual-streaming raw terminal stdout lines and live `metrics.jsonl` data points.
  - Three real-time responsive SVG sparklines: `Loss`, `Accuracy`, and `Rate / Step`.
  - Dark JetBrains Mono live terminal output stream with text search filter, auto-scroll toggle, copy to clipboard, and log download.
  - Emergency process abort (`Stop Process`) via `ProcessSupervisor` with SIGTERM/Taskkill handling.
  - Synthesized Web Audio API completion chimes and desktop Web Notifications.
- **Craft-Floor Design & Anti-Slop Enforcement**:
  - Fully compliant with `design-taste-frontend` and `impeccable` craft-floor principles.
  - Banned all unicode emoji icon stand-ins (`🚀`, `🛑`, `📋`, `⚡`, `💾`, `🎮`, `🌳`, `🔒`, `⚠️`, `💡`, `🔄`).
  - Authored crisp 1.5–2px stroke SVGs for play actions, process termination, hardware metrics, tree views, package views, and lineage links.
  - Standardized technical status tokens: `MATCH`, `DELTA`, `MODIFIED`.

---

## [0.1.8] - 2026-09-19 (Beta Release)

### Added
- **New SDK Aliases**:
  - `qr.metric` as a convenient direct alias for `qr.log_metric`.
  - `qr.dataset` as a direct alias for `qr.log_dataset`.
  - Corresponding `r.metric(...)` and `r.dataset(...)` methods on `RunContext`.
- **Reproducibility Helper (`qr.seed`)**:
  - `qr.seed(seed=42, deterministic=True)` automatically seeds Python `random`, `numpy`, and `torch` (including CUDA seeds).
  - Configures `torch.backends.cudnn.deterministic = True` and deterministic algorithms when requested.
  - Automatically persists seed and determinism metadata to run configuration.
- **Distributed Training & Multi-GPU Guard (`is_main_process`)**:
  - Automatically detects PyTorch DDP / `torchrun` (`RANK`, `LOCAL_RANK`), SLURM (`SLURM_PROCID`), Horovod, and DeepSpeed.
  - Suppresses duplicate run creation and prevents interleaved log writes from non-zero worker ranks.
- **SQLite Concurrency & WAL Mode**:
  - Enables `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=10000;` on `.qr/index.sqlite`.
  - Allows simultaneous read queries (Web UI, `qr list`, `qr diff`) while active experiments write.
- **PyPI Trusted Publishing**:
  - Added GitHub Actions OIDC workflow (`.github/workflows/publish.yml`) for cryptographic release provenance.
- **Documentation**:
  - Added `TESTING.md` documenting the 68 automated test suite.
  - Added `SECURITY.md` establishing air-gapped guarantees and zero-telemetry policy.
  - Added Architecture Mental Model Diagram to `README.md`.

### Changed
- **Adaptive Fsync I/O Optimization**:
  - `qr.log_metric()` now buffers at OS stream level and applies rate-limited fsyncing (on epoch milestones, explicit `sync=True`, or maximum once per second).
  - Eliminates NVMe disk write bottlenecks during high-frequency batch training loops.
- **Documentation Clarity**:
  - Refined claims from "100% byte-for-byte reproducibility" to "high-fidelity deterministic environment reconstruction".
  - Defined "Sister Run" explicitly as runs sharing the same code/commit but differing in hyperparameters.
  - Clarified that "Restorability Score" is an audit completeness heuristic.
  - Upgraded PyPI classifier to `Development Status :: 4 - Beta`.

---

## [0.1.7] - 2026-09-18

### Added
- Multi-dimensional execution fingerprinting and duplicate preflight audits (Identical runs, Sister runs, Code drift).
- CPU signed driver version detection (`Win32_PnPSignedDriver`) and RAM bus speed queries.
- Sister Runs comparison table in Web UI Lineage tab.
- AST direct package import detection (`direct-packages.txt`).

### Fixed
- Web UI Hardware Diagnostics modal attribute mappings for CPU driver and memory bus speed.
- In-code activation lifecycle management with automatic `atexit` finalization.

---

## [0.1.6] - 2026-09-14

### Added
- Dynamic AST argument discovery in Launch Run modal.
- Zero-dependency platform queries for Windows hardware specs.

---

## [0.1.0] - 2026-09-13

### Added
- Initial release of Runprint (`qr`): Execution wrapper, Git diff snapshotting, SQLite index, and CLI suite.
