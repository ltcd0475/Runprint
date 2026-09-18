"""
Unit tests for real-time crash-proof snapshotting and semantic logging.
Verifies that manifest, configs, datasets, and metrics are written to disk
immediately upon call (surviving unhandled interruptions or power loss).
"""

import json
from pathlib import Path
import pytest
from click.testing import CliRunner

import qr
from qr.cli import main as cli_main
from qr.manifest import RunManifest
from qr.storage.local import RunStorage


def test_init_realtime_persistence(monkeypatch, tmp_path):
    """Calling qr.init() creates manifest.json and registers running state immediately."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    run_id = qr.init(tag="realtime-test", cwd=tmp_path)
    assert run_id is not None

    qr_dir = tmp_path / ".qr"
    run_dir = qr_dir / "runs" / run_id
    manifest_path = run_dir / "manifest.json"

    # Verify manifest was written immediately with status='running'
    assert manifest_path.exists()
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert mf["status"] == "running"
    assert "realtime-test" in mf["tags"]

    # 1. Test real-time config_log
    qr.config_log({"learning_rate": 0.0001, "batch_size": 64})
    mf_after_config = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert mf_after_config["inputs"]["parameters"]["learning_rate"] == 0.0001
    assert mf_after_config["inputs"]["parameters"]["batch_size"] == 64
    assert (run_dir / "config.json").exists()

    # 2. Test real-time input_dataset
    dummy_data = tmp_path / "dataset.csv"
    dummy_data.write_text("a,b,c\n1,2,3", encoding="utf-8")
    qr.input_dataset("train_csv", str(dummy_data), version="v1.0", fingerprint="abc123sha")

    mf_after_dataset = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(mf_after_dataset["inputs"]["datasets"]) == 1
    assert mf_after_dataset["inputs"]["datasets"][0]["name"] == "train_csv"
    assert mf_after_dataset["inputs"]["datasets"][0]["fingerprint"] == "abc123sha"

    # 3. Test real-time metric_log
    qr.metric_log({"loss": 1.25, "accuracy": 0.65}, step=1, epoch=1)
    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    m_lines = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(m_lines) == 1
    assert m_lines[0]["loss"] == 1.25
    assert m_lines[0]["accuracy"] == 0.65
    assert m_lines[0]["step"] == 1
    assert m_lines[0]["epoch"] == 1

    # 4. Finish the run explicitly
    qr.finish(status="completed", exit_code=0)
    mf_final = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert mf_final["status"] == "completed"
    assert mf_final["exit_code"] == 0
    assert mf_final["restorability_score"] is not None


def test_crash_tolerance_interrupted_run(monkeypatch, tmp_path):
    """An interrupted run (no clean exit) retains all logged data and can be inspected via qr show."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    # Simulate beginning of training
    run_id = qr.activate(tag="crash-sim", cwd=tmp_path)

    qr.config_log({"epochs": 10, "optimizer": "AdamW"})
    qr.metric_log({"train_loss": 2.50, "eval_accuracy": 0.40}, step=1)
    qr.metric_log({"train_loss": 1.80, "eval_accuracy": 0.55}, step=2)
    qr.note("Checkpoint step 2 saved")

    # Simulate abrupt power outage: we do NOT call qr.finish() or let atexit run
    # The run directory remains with status='running'
    monkeypatch.setattr("qr.cli.find_project_root", lambda *args, **kwargs: tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli_main, ["show", run_id])
    assert result.exit_code == 0
    # Should render without error, showing RUNNING status and tables
    assert "RUNNING" in result.output or "running" in result.output
    assert "Config & Parameters" in result.output
    assert "epochs" in result.output
    assert "Metrics Summary" in result.output
    assert "train_loss" in result.output
    assert "eval_accuracy" in result.output


def test_metric_log_extrema_and_formatting(monkeypatch, tmp_path):
    """qr show correctly formats metrics table with min/max extrema and decimal rounding."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)
    monkeypatch.setattr("qr.cli.find_project_root", lambda *args, **kwargs: tmp_path)

    run_id = qr.init(tag="metrics-test", cwd=tmp_path)

    # Log 3 steps with varying metrics
    qr.metric_log({"loss": 0.852341, "accuracy": 0.710012, "val_f1": 0.650012}, step=1)
    qr.metric_log({"loss": 0.651239, "accuracy": 0.820045, "val_f1": 0.780012}, step=2)
    qr.metric_log({"loss": 0.420199, "accuracy": 0.930055, "val_f1": 0.910012}, step=3)

    qr.finish()

    runner = CliRunner()
    result = runner.invoke(cli_main, ["show", run_id])
    assert result.exit_code == 0
    # Verify numbers are rounded to 4 decimals
    assert "0.4202" in result.output  # 0.420199 -> 0.4202
    assert "0.9301" in result.output  # 0.930055 -> 0.9301
    assert "Loss" in result.output
    assert "Accuracy" in result.output
    assert "F1-Score" in result.output

