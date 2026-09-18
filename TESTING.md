# Test Suite & Quality Assurance Audit

Runprint maintains an exhaustive automated test suite with **100% pass rate** across all functional areas.

## Test Summary

```text
============================= test session starts =============================
platform win32 -- Python 3.13.14, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\nguye\Project\Runprint
plugins: anyio-4.13.0
collected 71 items

tests/integration/test_run_lifecycle.py .                                [  1%]
tests/unit/test_auto_reconcile.py ...                                    [  5%]
tests/unit/test_cli.py ...                                               [ 10%]
tests/unit/test_dataset_preflight.py ..                                  [ 13%]
tests/unit/test_diff.py .                                                [ 14%]
tests/unit/test_doctor.py .                                              [ 16%]
tests/unit/test_env_allowlist.py ...                                     [ 20%]
tests/unit/test_env_diff.py ....                                         [ 26%]
tests/unit/test_git_snapshot.py ..                                       [ 29%]
tests/unit/test_lineage_and_diagnostics.py .......                       [ 39%]
tests/unit/test_manifest.py .                                            [ 41%]
tests/unit/test_realtime_logging.py ...                                  [ 45%]
tests/unit/test_restore_env.py .......                                   [ 55%]
tests/unit/test_scoring.py .....                                         [ 63%]
tests/unit/test_sdk.py .................                                 [ 85%]
tests/unit/test_tags_and_filtering.py .                                  [ 87%]
tests/unit/test_ui_inspector.py ....                                     [ 92%]
tests/unit/test_ui_server.py .                                           [ 94%]
tests/unit/test_versioned_run_id.py .....                                [100%]

======================= 71 passed ========================
```

---

## Detailed Test Coverage Areas

### 1. Run Lifecycle & Process Isolation (`test_run_lifecycle.py`, `test_cli.py`)
- Verifies `qr run -- <cmd>` end-to-end execution.
- Validates exit code propagation (success `0` vs failed `1`).
- Validates environment variable injection (`QR_RUN_ID`, `QR_RUN_DIR`).
- Verifies output stream capture (`stdout.log` and `stderr.log`).

### 2. Git Provenance & Dirty State Capture (`test_git_snapshot.py`, `test_diff.py`)
- Captures active commit SHA, branch name, and status.
- Generates uncommitted working tree diff patch (`git.diff`).
- Captures new untracked source files into snapshot archive.
- Correctly skips binary or oversized files during diff generation.

### 3. AST Core Dependency Detection (`test_env_allowlist.py`, `test_env_diff.py`)
- Parses Python scripts with `ast.parse` to extract top-level import statements.
- Filters out Python standard library modules (`sys.stdlib_module_names`).
- Maps imports to installed PyPI distribution names (`direct-packages.txt`).
- Compares active Python virtual environment against historical `pip-freeze.txt` to detect package drift.

### 4. Deterministic Fingerprint & Duplicate Auditing (`test_lineage_and_diagnostics.py`)
- Computes multi-dimensional SHA-256 fingerprints across Code, Parameters, Datasets, and Runtime Environment.
- Identifies **Identical Runs** (100% match) and alerts via CLI / Web UI.
- Identifies **Sister Runs** (same script/commit with hyperparameter deltas).
- Identifies **Code Drift** (modified working tree or new commit).

### 5. Lineage DAG & Linear Versioning (`test_versioned_run_id.py`, `test_run_lifecycle.py`)
- Parent-child lineage linking (`parent_run_id`).
- Linear version generation: `QR-YYYYMMDD-XXXX-v1` ➔ `QR-YYYYMMDD-XXXX-v2`.
- Correct parent association during `--reproduce` and `--isolated` reruns.

### 6. Restorability Scoring Rubric (`test_scoring.py`)
- Audits 3 pillars (Source Code: 35 pts, Environment: 35 pts, Data: 30 pts).
- Validates score degradation on missing commits, uncommitted changes, or undeclared datasets.
- Tests status classifications: `HIGHLY_RESTORABLE`, `PARTIALLY_RESTORABLE`, `LOW_RESTORABILITY`.

### 7. Integrity Auto-Repair & Reconcile (`test_doctor.py`, `test_auto_reconcile.py`)
- Auto-detects interrupted or crashed runs (e.g. killed process or power failure).
- Reconciles missing finish timestamps, computes duration, and recalculates scores.
- Rebuilds corrupted or missing SQLite indexes from `manifest.json` source-of-truth.

### 8. Python SDK Instrumentation (`test_sdk.py`, `test_realtime_logging.py`)
- Universal logging dispatcher: `qr.log(..., type=...)`.
- Metric logging with adaptive fsync rate-limiting: `qr.log_metric()` / `qr.metric()`.
- Hyperparameter logging: `qr.log_config()` / `qr.params()`.
- Dataset declaration and streaming SHA-256 hashing: `qr.log_dataset()` / `qr.dataset()`.
- Output artifact registration: `qr.log_artifact()` / `qr.artifact()`.
- Context managers: `with qr.run() as run:`.
- Reproducibility helper: `qr.seed(seed, deterministic=True)`.
- Distributed training guard: `is_main_process()`.

### 9. Web UI & Real-Time SSE Streaming (`test_ui_server.py`, `test_ui_inspector.py`)
- Built-in zero-dependency HTTP server (`qr.ui.server`).
- Server-Sent Events (SSE) `/api/stream/<run_id>` for live console output.
- REST endpoints for runs, diffs, lineage trees, diagnostics, and duplicate preflight checks.

---

## Running the Test Suite Locally

Install development dependencies:
```bash
pip install -e ".[dev]"
```

Run tests with pytest:
```bash
pytest
```

Run specific test suites:
```bash
pytest tests/unit/test_sdk.py -v
pytest tests/integration/test_run_lifecycle.py -v
```
