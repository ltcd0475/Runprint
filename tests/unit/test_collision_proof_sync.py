import json
import os
import re
import socket
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import pytest

from qr.manifest import RunManifest, Timestamps, RunInputs, RuntimeSnapshot, HardwareSnapshot
from qr.project import init_project
from qr.storage.index import RunIndex, copy_runs_from_source
from qr.storage.local import RunStorage, generate_run_id, get_node_id, extract_base_run_id
from qr.ui.server import create_server


def test_node_id_generation_and_override(monkeypatch):
    """Verify node ID generation and custom environment overrides."""
    node = get_node_id()
    assert len(node) >= 2
    assert node.isalnum()

    # Test override via QR_NODE_ID
    monkeypatch.setenv("QR_NODE_ID", "GPU1")
    assert get_node_id() == "GPU1"

    # Test override via QR_MACHINE_ID
    monkeypatch.delenv("QR_NODE_ID", raising=False)
    monkeypatch.setenv("QR_MACHINE_ID", "COLAB")
    assert get_node_id() == "COLA"  # Truncated to 4 chars


def test_generate_run_id_machine_and_fingerprint():
    """Verify run ID format and base run ID extraction under new hybrid architecture."""
    # Custom fingerprint and custom node
    rid = generate_run_id(version=1, fingerprint="a1b2c3d4e5f6", node="M1")
    assert re.match(r"^QR-\d{6}-\d{4}-[0-9a-zA-Z]{8}-v1$", rid)

    # Base ID extraction
    base = extract_base_run_id(rid)
    assert re.match(r"^QR-\d{6}-\d{4}-[0-9a-zA-Z]{8}$", base)
    assert "-v1" not in base


def _create_dummy_run(qr_dir: Path, run_id: str, fingerprint: str, started_at: str, loss: float) -> RunManifest:
    storage = RunStorage(qr_dir, run_id)
    run_dir = storage.init_run_dir()
    manifest = RunManifest(
        run_id=run_id,
        command=["python", "train.py"],
        cwd=str(qr_dir.parent),
        execution_fingerprint=fingerprint,
        timestamps=Timestamps(started_at=started_at, finished_at=started_at),
        runtime=RuntimeSnapshot(os="test", python_version="3.13", python_executable="python"),
        hardware=HardwareSnapshot(cpu="test"),
        inputs=RunInputs(parameters={"lr": 0.01}),
        status="completed",
        exit_code=0,
    )
    storage.save_manifest(manifest)
    metrics_path = storage.metrics_path
    metrics_path.write_text(json.dumps({"loss": loss}) + "\n", encoding="utf-8")
    return manifest


def test_sync_clean_duplicate_skip(tmp_path):
    """Verify that importing an exact duplicate run cleanly skips copying."""
    target_proj = tmp_path / "target"
    target_proj.mkdir()
    init_project(target_proj)
    target_qr = target_proj / ".qr"

    source_proj = tmp_path / "source"
    source_proj.mkdir()
    init_project(source_proj)
    source_qr = source_proj / ".qr"

    run_id = "QR-20261006-A1B2-N1-v1"
    fp = "fingerprint_12345"
    started = "2026-10-06T12:00:00Z"

    # Create identical run in both target and source
    _create_dummy_run(target_qr, run_id, fp, started, loss=0.5)
    _create_dummy_run(source_qr, run_id, fp, started, loss=0.5)

    # Perform copy_runs_from_source
    copied = copy_runs_from_source(source_qr, target_qr)
    # Since it's identical, it must be de-duplicated without re-copying
    assert len(copied) == 0


def test_sync_collision_auto_disambiguation(tmp_path):
    """Verify that importing a conflicting run with different execution auto-disambiguates to next version."""
    target_proj = tmp_path / "target"
    target_proj.mkdir()
    init_project(target_proj)
    target_qr = target_proj / ".qr"

    source_proj = tmp_path / "source"
    source_proj.mkdir()
    init_project(source_proj)
    source_qr = source_proj / ".qr"

    run_id = "QR-20261006-A1B2-N1-v1"

    # Target run: trained at 10:00 with loss 0.5
    _create_dummy_run(target_qr, run_id, "fp_target_aaa", "2026-10-06T10:00:00Z", loss=0.5)

    # Source run (from other machine): same run ID but different training run at 11:00 with loss 0.2
    _create_dummy_run(source_qr, run_id, "fp_source_bbb", "2026-10-06T11:00:00Z", loss=0.2)

    # Perform sync copy
    copied = copy_runs_from_source(source_qr, target_qr)
    # Must disambiguate to v2
    assert len(copied) == 1
    new_run_id = copied[0]
    assert new_run_id == "QR-20261006-A1B2-N1-v2"

    # Verify both v1 and v2 exist in target
    storage_v1 = RunStorage(target_qr, run_id)
    storage_v2 = RunStorage(target_qr, new_run_id)
    assert storage_v1.manifest_path.exists()
    assert storage_v2.manifest_path.exists()

    # Verify v2 manifest was updated with new run_id and provenance note
    m2 = storage_v2.load_manifest()
    assert m2.run_id == new_run_id
    assert "Imported via qr sync" in (m2.notes or "")

    # Synchronize SQLite index and verify both runs are indexed
    index = RunIndex(target_qr / "index.sqlite")
    report = index.sync_with_filesystem(target_qr)
    assert index.get_run(run_id) is not None
    assert index.get_run(new_run_id) is not None


def test_ui_port_auto_fallback(tmp_path):
    """Verify create_server automatically binds to next available port if default is occupied."""
    init_project(tmp_path)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        base_port = sock.getsockname()[1]
        sock.listen(1)
        # Now create_server on base_port
        server = create_server(host="127.0.0.1", port=base_port, project_root=tmp_path, max_port_attempts=5)
        try:
            assert base_port < server.server_port < base_port + 5
        finally:
            server.server_close()
    finally:
        sock.close()
