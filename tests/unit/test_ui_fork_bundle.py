"""
Unit tests for Code Time-Machine (/fork) and Bundle (/bundle) UI Server Endpoints.
"""

from __future__ import annotations

import io
import json
import socket
import threading
import time
import urllib.request
import urllib.error
import zipfile
from pathlib import Path
import pytest

from qr.manifest import HardwareSnapshot, RunInputs, RunManifest, RuntimeSnapshot, Timestamps
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage
from qr.ui.server import create_server


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture
def ui_test_server(tmp_path: Path):
    proj_root = tmp_path / "project"
    proj_root.mkdir()
    qr_dir = proj_root / ".qr"
    qr_dir.mkdir()
    (qr_dir / "runs").mkdir()

    # Create dummy entrypoint in project
    (proj_root / "train.py").write_text("print('hello')", encoding="utf-8")

    run_id = "QR-UI-TEST-001"
    storage = RunStorage(qr_dir, run_id)
    storage.init_run_dir()
    storage.init_code_dir()

    # Write code snapshot and manifest
    (storage.code_dir / "train.py").write_text("print('snapshot train')", encoding="utf-8")
    code_manifest = {
        "entrypoint": "train.py",
        "total_files": 1,
        "total_bytes": 22,
        "files": [
            {"path": "train.py", "size": 22, "sha256": "abc1234567890"}
        ],
        "external_imports": ["torch", "numpy"],
    }
    storage.code_manifest_path.write_text(json.dumps(code_manifest, indent=2), encoding="utf-8")

    manifest = RunManifest(
        run_id=run_id,
        entrypoint="train.py",
        command=["python", "train.py"],
        cwd=str(proj_root),
        status="completed",
        timestamps=Timestamps(started_at="2026-09-30T00:00:00Z"),
        runtime=RuntimeSnapshot(os="Test OS", python_version="3.11.0", python_executable="python"),
        hardware=HardwareSnapshot(cpu="Test CPU", cpu_count=4, ram_gb=16.0),
        inputs=RunInputs(parameters={"lr": 0.01}),
    )
    storage.save_manifest(manifest)

    # Initialize index
    idx = RunIndex(qr_dir / "index.sqlite")
    idx.upsert_run(manifest)

    port = get_free_port()
    server = create_server(host="127.0.0.1", port=port, project_root=proj_root, qr_dir=qr_dir)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(0.3)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url, run_id, proj_root

    server.shutdown()
    server.server_close()
    server_thread.join(timeout=2.0)


def test_ui_code_endpoint(ui_test_server):
    base_url, run_id, _ = ui_test_server
    url = f"{base_url}/api/runs/{run_id}/code"

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["has_code"] is True
        assert data["total_files"] == 1
        assert data["files"][0]["path"] == "train.py"
        assert "torch" in data["external_imports"]


def test_ui_bundle_download_endpoint(ui_test_server):
    base_url, run_id, _ = ui_test_server
    url = f"{base_url}/api/runs/{run_id}/bundle"

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type") == "application/zip"
        assert f"bundle_{run_id}.zip" in resp.headers.get("Content-Disposition", "")
        body = resp.read()
        assert len(body) > 0

        # Verify it's a valid zip file
        with zipfile.ZipFile(io.BytesIO(body), "r") as zf:
            namelist = zf.namelist()
            assert any("manifest.json" in n for n in namelist)
            assert any("run_reproduce.bat" in n for n in namelist)


def test_ui_fork_safety_endpoint(ui_test_server):
    base_url, run_id, _ = ui_test_server
    url = f"{base_url}/api/runs/{run_id}/fork-safety"

    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert "is_safe" in data


def test_ui_fork_execution_endpoint(ui_test_server):
    base_url, run_id, proj_root = ui_test_server
    url = f"{base_url}/api/runs/{run_id}/fork"

    payload = json.dumps({"branch_name": "reproduce-test", "force": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["success"] is True
        assert data["fallback_restored"] is True
        assert "train.py" in data["patched_files"]
