# Runprint (`qr`)

**Lightweight, Local-First Experiment & Reproducibility Platform for AI & Scientific Research**

> *"Run anything. Capture everything needed to reproduce it."*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/runprint.svg)](https://pypi.org/project/runprint/)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://pypi.org/project/runprint/)

Runprint (`qr`) is an unobtrusive, production-grade, framework-agnostic execution wrapper for machine learning, deep learning, and computational research. It sits outside your code, executes any process, and automatically captures complete code state (including uncommitted Git diffs and untracked files), runtime environment, hardware architecture, execution logs, and structured metrics into an auditable, reproducible run manifest.

---

## ⚡ Key Capabilities

- **Zero Code Changes Needed**: Wrap any command (`qr run -- python train.py`, Bash, C++, simulation binaries) without editing your training loops.
- **100% Local-First & Self-Contained**: Stored directly in your project under `.qr/`. Zero cloud accounts, zero telemetry, zero external database servers.
- **Complete Code State & Untracked File Snapshotting**: Captures exact Git commit SHA, branch, full uncommitted `git.diff` patch, and newly created untracked source files without dirtying your Git index.
- **Deterministic Execution Fingerprinting & Provenance DAG**: Computes SHA-256 fingerprint across Code, Parameters, Datasets, and Runtime Environment. Automatically classifies and alerts on **Identical Runs** (`100% match`), **Sister Runs** (parameter sweeps with delta diffs), and **Code Drift**.
- **AST Direct Dependencies vs. Full 190+ Lockfile**: Automatically parses your script imports using Python's Abstract Syntax Tree (AST), ignores standard library modules, and identifies direct core dependencies (`direct-packages.txt`) while keeping the complete environment lock (`pip-freeze.txt`) for byte-for-byte reproducibility.
- **Deep Hardware & OS Diagnostics**: Captures processor driver version, physical cores & logical threads, max clock, L3 cache, RAM bus speed (MHz/MTs), per-slot RAM module topology, GPU compute capabilities, GPU driver, and VRAM.
- **Interactive Web UI Hub (`qr ui`)**: Zero-dependency local dashboard with real-time log streaming via Server-Sent Events (SSE), Tree View by Script & Commit DAG, interactive parameter auto-forms, and side-by-side run comparisons.
- **1-Click Exact Reproduction (`qr rerun --reproduce`)**: Recreates past experiments in an isolated temporary Git worktree with an isolated reconstructed virtual environment.
- **0–100 Restorability Scoring**: Granular 3-pillar audit scoring (Source Code 35 pts, Environment 35 pts, Data & Inputs 30 pts) with actionable checklists in `qr show`.
- **Tiny Python SDK & IDE Activation (`qr.activate()`)**: Run directly from your IDE's Run/Debug button, run hyperparameter loops with `with qr.run()`, log structured metrics (`qr.log`), measure execution intervals (`qr.timer`), and declare input datasets (`qr.input_dataset`).

---

## 📦 Installation

### From PyPI (Recommended)
```bash
pip install runprint
```
*(Both `qr` and `runprint` commands are registered globally. You can also invoke them via `python -m qr` or `python -m runprint`).*

### From GitHub
```bash
pip install git+https://github.com/minhquang0407/Runprint.git
```

### Local Development
```bash
git clone https://github.com/minhquang0407/Runprint.git
cd Runprint
pip install -e ".[dev]"
```

---

## 🚀 Quickstart in 60 Seconds

### 1. Initialize a Project
Initialize tracking in your repository root:
```bash
qr init
```
This sets up `.qr/`, `project.json`, and the local SQLite index.

### 2. Execute an Experiment
Prefix any command with `qr run --`:
```bash
qr run --tag baseline -- python train.py --epochs 10 --batch-size 32 --lr 0.001
```

If your working tree has uncommitted modifications, `qr` automatically captures the patch:
```text
[!] Working tree contains uncommitted changes. Snapshotting diff:
  - train.py
  - model.py

Run QR-20260918-E90F-v1 [baseline] started (13:30:15)
... live stdout & stderr logged in real-time ...
Run completed: exit=0, duration=12.4s (QR-20260918-E90F-v1)
```

### 3. Launch the Web UI Hub
Start the local dashboard:
```bash
qr ui
```
Open **`http://127.0.0.1:8765`** in your browser to inspect runs, view live terminal logs, compare metrics, and navigate the experiment lineage DAG.

---

## 🛠️ Comprehensive CLI Guide

### 1. `qr run` — Execute & Snapshot

```bash
# Basic run
qr run -- python train.py

# Run with tags and research notes
qr run --tag vision --tag resnet --notes "Trained with AdamW on Augmented CIFAR" -- python train.py

# Run an arbitrary bash script or binary
qr run --tag eval -- bash scripts/evaluate.sh
```

#### Multi-Dimensional Provenance & Duplicate Preflight Audit
When you launch a run, `qr` automatically compares all 4 dimensions:
1. **Code**: Script path, Git commit SHA, and uncommitted working tree diff.
2. **Parameters**: Extracted command-line flags and hyperparameters.
3. **Datasets**: Input dataset references and checksums.
4. **Environment**: OS platform and Python version.

- **Identical Run (100% Match)**: Warns that an identical run already exists. You can inspect it, rerun it as a linear version (`v2`), or pass `--force` to run independently.
- **Sister Run (Parameter Sweep)**: Identifies sibling runs sharing the same code:
  ```text
  [🧬 Sister Run Detected] Shares identical script code with QR-20260918-E90F-v1 | Parameter sweep: lr: 0.001 -> 0.05
  ```
- **Code Drift**: Warns if the script file has been modified since the previous run.

---

### 2. `qr list` — Search & Filter Runs

```bash
# List recent runs
qr list

# Filter by tag
qr list --tag baseline

# Limit results
qr list --limit 20
```

```text
                               QR Experiment Runs                               
┌──────────────────────┬───────────┬──────────┬───────────┬──────────┬─────────┬───────┬─────────────────────┐
│ Run ID               │ Status    │ Tags     │ Command   │ Duration │ Commit  │ Dirty │ Started             │
├──────────────────────┼───────────┼──────────┼───────────┼──────────┼─────────┼───────┼─────────────────────┤
│ QR-20260918-E90F-v1  │ completed │ baseline │ python... │    12.4s │ b02ad01 │  yes  │ 2026-09-18 13:30:15 │
│ QR-20260918-1A96-v2  │ completed │ sweep    │ python... │    11.8s │ b02ad01 │  yes  │ 2026-09-18 13:34:26 │
└──────────────────────┴───────────┴──────────┴───────────┴──────────┴─────────┴───────┴─────────────────────┘
```

---

### 3. `qr show` — Provenance & Restorability Audit

Inspect full metadata, execution environment, hardware, outputs, and the **0–100 Restorability Score**:

```bash
qr show QR-20260918-E90F-v1
```

**Restorability Scoring Rubric:**
- **Source Code (35 pts)**: Valid Git commit (+10), clean tree or complete `git.diff` (+15), untracked source files captured (+10).
- **Environment (35 pts)**: Pinned Python version (+10), package lockfile recorded (+15), zero non-standard local dependencies (+10).
- **Data & Inputs (30 pts)**: Pure compute (+30), OR all datasets declared (+10) with verified SHA-256 fingerprints (+20).

**Score Bands:**
- `90 - 100`: `HIGHLY_RESTORABLE` (Green)
- `70 - 89`: `PARTIALLY_RESTORABLE` (Yellow)
- `< 70`: `LOW_RESTORABILITY` (Red)

---

### 4. `qr rerun` — 1-Click Reproduction Engine

Rerun any historical experiment with automated preflight integrity validation:

```bash
# 1-Click full reproduction (isolated git worktree + isolated virtualenv)
qr rerun QR-20260918-E90F-v1 --reproduce

# Restore the exact virtual environment from recorded lockfile into .qr/envs/
qr rerun QR-20260918-E90F-v1 --restore-env

# Isolated rerun in a dedicated temporary Git worktree
qr rerun QR-20260918-E90F-v1 --isolated

# Bypass dataset fingerprint check if data was intentionally updated
qr rerun QR-20260918-E90F-v1 --allow-dataset-mismatch

# Bypass environment drift check
qr rerun QR-20260918-E90F-v1 --allow-env-mismatch
```

Reruns create a linear version child linked in the experiment lineage DAG (`Lineage: Parent=QR-20260918-E90F-v1` ➔ `QR-20260918-E90F-v2`).

---

### 5. `qr diff` — Side-by-Side Experiment Comparison

Compare code, parameters, duration, and numerical metrics between any two runs:

```bash
qr diff QR-20260918-E90F-v1 QR-20260918-1A96-v2
```

```text
┌───────────────────────┬──────────────────────────┬──────────────────────────┐
│ Property              │ QR-20260918-E90F-v1      │ QR-20260918-1A96-v2      │
├───────────────────────┼──────────────────────────┼──────────────────────────┤
│ Status                │ completed (exit=0)       │ completed (exit=0)       │
│ Duration              │ 12.4s                    │ 11.8s (-0.6s)            │
│ Param: --lr           │ 0.001                    │ 0.01 (+0.009)            │
│ Metric: accuracy      │ 0.9250                   │ 0.9480 (+0.0230)         │
│ Metric: loss          │ 0.1850                   │ 0.1420 (-0.0430)         │
└───────────────────────┴──────────────────────────┴──────────────────────────┘
```

---

### 6. `qr env` — Environment Drift & Virtualenv Caching

```bash
# Inspect version drift between recorded run and your active environment
qr env diff QR-20260918-E90F-v1

# List cached virtual environments in .qr/envs/
qr env list

# Reclaim disk space by cleaning cached environments
qr env clean --all
```

---

### 7. `qr doctor` — Integrity Diagnostics & Auto-Repair

Check repository health, reconcile interrupted runs, backfill restorability scores, and rebuild the SQLite index:

```bash
qr doctor --fix
```

---

## 🌐 Interactive Web UI Hub (`qr ui`)

Launch the built-in local dashboard:
```bash
qr ui
# Or specify custom port
qr ui --port 9000
```

### Features:
1. **Master Column Views**:
   - **`[ ≡ Flat View ]`**: Chronological run list with status badges and quick search.
   - **`[ 🌳 Tree View ]`**: Grouped hierarchically by **Script Entrypoint** (e.g. `📄 train.py (5 runs)`) ➔ **Git Commit & Dirty state** ➔ **Run Cards** with nested version lineage.
2. **Real-Time Log Streaming**: Live stdout/stderr inspection via Server-Sent Events (SSE) while runs are executing.
3. **AST Parameter Auto-Form**: Automatically parses script arguments via AST; typing a command generates interactive parameter fields.
4. **Multi-Dimensional Provenance Alerts**:
   - ⚠️ **Exact Duplicate Run Detected**: Displays audit pills (`Code`, `Params`, `Env`) with options to View Existing Run, Rerun as v2, or Proceed as New Run.
   - 🧬 **Sister Run Detected**: Highlights parameter differences (e.g. `• lr: 0.001 ➔ 0.05`) and links into the lineage DAG.
   - 📝 **Code Drift**: Warns when the script has uncommitted code changes since its previous execution.
5. **Deep Hardware & OS Diagnostics**: Dedicated modal showing CPU driver, physical cores/threads, max clock, RAM speed/topology, and GPU compute capabilities with a **1-click Markdown specs exporter**.
6. **Side-by-Side Run Comparison**: Interactive parameter and metric diff viewer.

---

## 🐍 Python SDK Guide

Runprint provides a lightweight SDK that works seamlessly with standard Python, PyTorch, TensorFlow, Scikit-learn, and JAX.

### 1. In-Code Activation (`qr.activate()`)
Run your script directly from your IDE's **Run / Debug** button without opening the terminal:

```python
import qr

def train():
    # 1. Declare dataset input (auto-calculates SHA-256 fingerprint)
    qr.input_dataset("cifar10", "data/cifar10", version="1.0")

    # 2. Record hyperparameters
    qr.params({"learning_rate": 0.001, "batch_size": 32, "model": "resnet18"})

    # 3. Measure specific training block duration
    with qr.timer("pure_train_seconds"):
        for epoch in range(10):
            # ... training step ...
            qr.log({"epoch": epoch, "loss": 0.24, "val_acc": 0.942})

    # 4. Register output artifacts (tracks file size & sha256 checksum)
    qr.artifact("checkpoints/model_best.pt", kind="weights")

    # 5. Save experiment snapshot right before exit
    qr.activate(tag="baseline")

if __name__ == "__main__":
    train()
```

*Note: If you later execute this script via `qr run -- python train.py`, `qr.activate()` automatically detects the CLI session and seamlessly acts as a no-op.*

---

### 2. Hyperparameter Sweeps with `with qr.run()`

For GridSearch, Optuna, or K-Fold validation, isolate every trial into its own linked run:

```python
import qr
from sklearn.ensemble import RandomForestClassifier

param_grid = [
    {"n_estimators": 50, "max_depth": 3},
    {"n_estimators": 100, "max_depth": 3},
    {"n_estimators": 50, "max_depth": 6},
    {"n_estimators": 100, "max_depth": 6},
]

# Parent Session
with qr.run(tag="rf_gridsearch", params={"trials": len(param_grid)}) as session:
    qr.input_dataset("cancer_data", "data/cancer_dataset.csv")

    for i, params in enumerate(param_grid, start=1):
        # Child Run: Automatically linked to parent session
        with qr.run(tag="trial", params=params) as trial:
            model = RandomForestClassifier(**params)
            model.fit(X_train, y_train)
            acc = model.score(X_test, y_test)
            qr.log({"trial": i, "accuracy": acc})
            qr.artifact(f"models/rf_{i}.pkl", kind="model")
```

---

## 📂 Repository & Storage Layout

All metadata is stored locally inside your project root under `.qr/`:

```text
my-project/
├── train.py
├── configs/
├── .git/
└── .qr/
    ├── project.json            # Project identification and configuration
    ├── index.sqlite            # Fast local search index (auto-rebuildable)
    ├── envs/                   # Cached virtual environments for reproduction
    ├── worktrees/              # Temporary checkouts for isolated reruns
    └── runs/
        └── QR-20260918-E90F-v1/
            ├── manifest.json   # Machine-readable provenance manifest (Schema v0.1)
            ├── git.diff        # Uncommitted diff patch (binary & untracked files)
            ├── stdout.log      # Complete stdout stream
            ├── stderr.log      # Complete stderr stream
            ├── metrics.jsonl   # Streaming metrics records
            ├── artifacts.json  # Registered artifact checksums and sizes
            └── environment/
                ├── direct-packages.txt  # Core dependencies imported by script
                ├── direct-packages.json # AST-resolved package distribution mapping
                └── pip-freeze.txt       # Complete environment freeze
```

---

## 🧪 Testing

Run the automated unit and integration test suite:

```bash
pytest tests/ -v
```

---

## 📄 License

Licensed under the [Apache License, Version 2.0](LICENSE).
