"""Unit tests for automatic status reconciliation of orphaned/interrupted runs."""

import json
import os
from pathlib import Path
import qr
from qr.manifest import RunManifest
from qr.sdk import _get_run_dir, _reset_sdk_state
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage
from qr.subprocess_runner import is_pid_alive


def test_is_pid_alive():
    """Verify is_pid_alive identifies current process as alive and non-existent PID as dead."""
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(99999999) is False
    assert is_pid_alive(None) is False
    assert is_pid_alive(-1) is False


def test_auto_reconcile_dead_process(tmp_path: Path):
    """
    Simulate a power outage or crash where a run was left with status='running',
    but the process is no longer alive. Calling list_runs() or reconcile_active_runs()
    must automatically transition status to 'interrupted' and update SQLite + manifest.json.
    """
    _reset_sdk_state()
    qr.init(tag="crash_sim", cwd=tmp_path)
    qr.log_metric({"loss": 0.50}, step=1)
    
    run_dir = _get_run_dir()
    assert run_dir is not None
    run_id = run_dir.name

    qr_dir = tmp_path / ".qr"
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    # 1. Simulate process death: overwrite pid with a dead PID (e.g. 99999999)
    storage = RunStorage(qr_dir, run_id)
    manifest = storage.load_manifest()
    assert manifest.status == "running"
    
    dead_pid = 99999999
    manifest.pid = dead_pid
    manifest.runtime.pid = dead_pid
    storage.save_manifest(manifest)
    (storage.run_dir / "run.pid").write_text(str(dead_pid), encoding="utf-8")
    index.upsert_run(manifest)

    # Verify initial state is stuck at 'running'
    rows_before = index.list_runs(auto_reconcile=False)
    assert len(rows_before) == 1
    assert rows_before[0]["status"] == "running"

    # 2. Trigger auto-reconciliation via list_runs() (simulating opening dashboard or qr list)
    rows_after = index.list_runs(auto_reconcile=True)
    assert len(rows_after) == 1
    assert rows_after[0]["status"] == "interrupted"
    assert rows_after[0]["finished_at"] is not None
    assert rows_after[0]["duration_seconds"] is not None

    # 3. Verify manifest.json on disk was also updated
    reconciled_manifest = storage.load_manifest()
    assert reconciled_manifest.status == "interrupted"
    assert reconciled_manifest.timestamps.finished_at is not None
    assert reconciled_manifest.restorability_score is not None

    _reset_sdk_state()


def test_auto_reconcile_leaves_live_process_running(tmp_path: Path):
    """Runs with currently alive PIDs must NOT be transitioned to interrupted."""
    _reset_sdk_state()
    qr.init(tag="live_run", cwd=tmp_path)
    
    run_dir = _get_run_dir()
    assert run_dir is not None
    run_id = run_dir.name

    qr_dir = tmp_path / ".qr"
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    # Current process is alive!
    rows = index.list_runs(auto_reconcile=True)
    assert len(rows) == 1
    assert rows[0]["status"] == "running"

    qr.finish()
    _reset_sdk_state()
