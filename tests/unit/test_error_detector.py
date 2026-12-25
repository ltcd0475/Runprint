"""
Unit tests for Intelligent Failure & CUDA Anomaly Scanner
=========================================================
Tests error detection for swallowed exceptions, CUDA OOM, launch timeouts,
segfaults, CLI override behavior, and doctor auto-repair.
"""

from __future__ import annotations

import json
from pathlib import Path
from click.testing import CliRunner
import pytest

from qr.cli import main
from qr.error_detector import scan_logs_for_fatal_errors, scan_file_for_fatal_errors
from qr.manifest import RunManifest, Timestamps, RuntimeSnapshot, HardwareSnapshot, RunInputs
from qr.project import init_project
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage


def test_detect_cuda_oom(tmp_path: Path):
    """Verify detection of PyTorch and CUDA out of memory exceptions."""
    err_file = tmp_path / "stderr.log"
    err_file.write_text(
        "Epoch 1: training step 10/100\n"
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 160.00 MiB. GPU 0 has 94.97 GiB total.\n",
        encoding="utf-8",
    )
    match = scan_file_for_fatal_errors(err_file)
    assert match is not None
    assert match.category == "cuda_oom"
    assert "CUDA Out of Memory" in match.summary
    assert match.source_file == "stderr.log"


def test_detect_cuda_launch_timeout(tmp_path: Path):
    """Verify detection of CUDA launch timeouts matching the real MBVLF cluster failure."""
    err_file = tmp_path / "stderr.log"
    out_file = tmp_path / "stdout.log"
    err_file.write_text("All normal in stderr\n", encoding="utf-8")
    out_file.write_text(
        "RUNNING: Modular Pure Risk-FiLM [4B, 12EP]\n"
        "ERROR: CUDA error: the launch timed out and was terminated\n"
        "Sticky error detected\n"
        "Returning 702 (CUDA_ERROR_LAUNCH_TIMEOUT) from cuStreamGetCaptureInfo_v3\n"
        "GRAND QUEUE EXECUTION SUMMARY\n",
        encoding="utf-8",
    )
    match = scan_logs_for_fatal_errors(err_file, out_file)
    assert match is not None
    assert match.category == "cuda_launch_timeout"
    assert "Launch Timeout" in match.summary
    assert match.source_file == "stdout.log"


def test_detect_cuda_assert_and_segfault(tmp_path: Path):
    """Verify detection of device-side assert and segmentation fault."""
    f1 = tmp_path / "assert.log"
    f1.write_text("RuntimeError: CUDA error: device-side assert triggered\n", encoding="utf-8")
    m1 = scan_file_for_fatal_errors(f1)
    assert m1 is not None
    assert m1.category == "cuda_assert"

    f2 = tmp_path / "segfault.log"
    f2.write_text("Fatal Python error: Segmentation fault\n", encoding="utf-8")
    m2 = scan_file_for_fatal_errors(f2)
    assert m2 is not None
    assert m2.category == "segfault"


def test_clean_log_no_false_positive(tmp_path: Path):
    """Ensure normal CUDA initialization and status logs do NOT trigger false positives."""
    log_file = tmp_path / "normal.log"
    log_file.write_text(
        "[INFO] CUDA device count: 1\n"
        "[INFO] Using device: NVIDIA GeForce RTX 4090 (CUDA 12.4)\n"
        "[INFO] CUDA memory allocated: 2.1 GB\n"
        "Epoch 1/10 | loss: 0.421 | accuracy: 0.912\n"
        "Training finished successfully with exit code 0\n",
        encoding="utf-8",
    )
    match = scan_file_for_fatal_errors(log_file)
    assert match is None


def test_cli_run_overrides_exit_code_zero(tmp_path: Path, monkeypatch):
    """Simulate a user script that swallows a CUDA error and exits 0; qr must mark it FAILED."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])

    script_path = tmp_path / "swallow_cuda.py"
    script_path.write_text(
        "import sys\n"
        "try:\n"
        "    raise RuntimeError('CUDA error: the launch timed out and was terminated')\n"
        "except Exception as e:\n"
        "    print(f'Swallowed error: {e}', file=sys.stderr)\n"
        "print('Continuing script and exiting cleanly with code 0')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )

    result = runner.invoke(main, ["run", "--", "python", "swallow_cuda.py"])
    # Phase 2: swallowed fatal error behind child exit=0 returns OS exit code 42
    assert result.exit_code == 42
    # Output must indicate failure override
    assert "FATAL LOG ERROR DETECTED" in result.output
    assert "Run failed" in result.output

    # Inspect manifest on disk (manifest.exit_code preserves original child exit 0)
    qr_dir = tmp_path / ".qr"
    index = RunIndex(qr_dir / "index.sqlite")
    runs = index.list_runs(limit=1)
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert runs[0]["exit_code"] == 0
    assert "Launch Timeout" in str(runs[0]["error_reason"])


def test_cli_run_ignore_log_errors_flag(tmp_path: Path, monkeypatch):
    """With --ignore-log-errors, exit code 0 is preserved as completed."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])

    script_path = tmp_path / "swallow_cuda2.py"
    script_path.write_text(
        "import sys\n"
        "try:\n"
        "    raise RuntimeError('CUDA error: out of memory')\n"
        "except Exception as e:\n"
        "    print(f'Swallowed: {e}', file=sys.stderr)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )

    result = runner.invoke(main, ["run", "--ignore-log-errors", "--", "python", "swallow_cuda2.py"])
    assert result.exit_code == 0
    assert "Run completed" in result.output

    qr_dir = tmp_path / ".qr"
    index = RunIndex(qr_dir / "index.sqlite")
    runs = index.list_runs(limit=1)
    assert runs[0]["status"] == "completed"


def test_doctor_fix_repairs_swallowed_cuda_runs(tmp_path: Path, monkeypatch):
    """Verify qr doctor --fix finds and repairs past runs that were falsely marked completed."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    qr_dir = tmp_path / ".qr"

    run_id = "QR-261103-1410-O1NMyrwO-v1"
    storage = RunStorage(qr_dir, run_id)
    storage.init_run_dir()

    # Create dummy manifest marked completed with exit 0
    manifest = RunManifest(
        run_id=run_id,
        command=["python", "run_queue.py"],
        cwd=str(tmp_path),
        timestamps=Timestamps(started_at="2026-11-03T16:09:23Z", finished_at="2026-11-04T01:11:08Z"),
        runtime=RuntimeSnapshot(os="Linux", python_version="3.12", python_executable="python"),
        hardware=HardwareSnapshot(cpu="AMD Ryzen 7"),
        inputs=RunInputs(),
        status="completed",
        exit_code=0,
        restorability_score=90,
    )
    storage.save_manifest(manifest)
    storage.stderr_path.write_text(
        "ERROR: CUDA error: the launch timed out and was terminated\n",
        encoding="utf-8",
    )

    index = RunIndex(qr_dir / "index.sqlite")
    index.upsert_run(manifest)

    # 1. Run doctor (detect only)
    doc_res = runner.invoke(main, ["doctor"])
    assert "Execution Integrity" in doc_res.output
    assert "FATAL LOGS" in doc_res.output

    # 2. Run doctor --fix (repair)
    fix_res = runner.invoke(main, ["doctor", "--fix"])
    assert "REPAIRED" in fix_res.output

    # Check updated manifest on disk
    updated_manifest = storage.load_manifest()
    assert updated_manifest.status == "failed"
    assert "Launch Timeout" in str(updated_manifest.error_reason)

    # Check SQLite index
    db_row = index.get_run(run_id)
    assert db_row["status"] == "failed"
    assert "Launch Timeout" in str(db_row["error_reason"])
