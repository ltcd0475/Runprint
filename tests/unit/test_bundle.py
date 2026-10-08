"""
Unit tests for Standalone Reproducibility Bundle ZIP packager and unpacker.
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile
import pytest

from qr.bundle import create_reproducibility_bundle, unpack_reproducibility_bundle
from qr.manifest import HardwareSnapshot, RunInputs, RunManifest, RuntimeSnapshot, Timestamps
from qr.storage.index import RunIndex


def test_create_and_unpack_bundle(tmp_path: Path):
    repo_root = tmp_path / "project"
    repo_root.mkdir()
    (repo_root / "train.py").write_text("print('hello')", encoding="utf-8")

    run_dir = tmp_path / "runs" / "QR-BUNDLE-001"
    run_dir.mkdir(parents=True)

    # Prepare minimal code snapshot
    code_dir = run_dir / "code_snapshot"
    code_dir.mkdir()
    (code_dir / "train.py").write_text("print('hello from bundle')", encoding="utf-8")

    # Prepare environment lock & logs
    (run_dir / "packages.lock").write_text("torch==2.0.0\nnumpy==1.24.0\n", encoding="utf-8")
    (run_dir / "stdout.log").write_text("Epoch 1: loss 0.42\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text('{"loss": 0.42, "step": 1}\n', encoding="utf-8")

    manifest = RunManifest(
        run_id="QR-BUNDLE-001",
        command=["python", "train.py", "--epochs", "10"],
        cwd=str(repo_root),
        entrypoint="train.py",
        timestamps=Timestamps(started_at="2026-09-30T00:00:00Z"),
        runtime=RuntimeSnapshot(
            os="Windows 11",
            python_version="3.11.0",
            python_executable="python.exe",
            packages_lock="packages.lock",
        ),
        hardware=HardwareSnapshot(cpu="Test CPU", cpu_count=8, ram_gb=16.0),
        inputs=RunInputs(parameters={"epochs": 10}),
        status="completed",
    )
    (run_dir / "manifest.json").write_text(manifest.to_json(indent=2), encoding="utf-8")

    # 1. Package bundle
    out_zip = repo_root / "bundle_QR-BUNDLE-001.zip"
    created_zip = create_reproducibility_bundle(
        manifest=manifest,
        repo_root=repo_root,
        run_dir=run_dir,
        output_zip_path=out_zip,
    )

    assert created_zip.is_file()
    assert created_zip == out_zip

    # Inspect zip contents
    with zipfile.ZipFile(created_zip, "r") as zf:
        namelist = zf.namelist()
        prefix = "bundle_QR-BUNDLE-001"
        assert f"{prefix}/metadata/manifest.json" in namelist
        assert f"{prefix}/code_snapshot/train.py" in namelist
        assert f"{prefix}/environment/packages.lock" in namelist
        assert f"{prefix}/logs/stdout.log" in namelist
        assert f"{prefix}/logs/metrics.jsonl" in namelist
        assert f"{prefix}/README.md" in namelist
        assert f"{prefix}/run_reproduce.bat" in namelist
        assert f"{prefix}/run_reproduce.sh" in namelist

        bat_text = zf.read(f"{prefix}/run_reproduce.bat").decode("utf-8")
        assert "python train.py --epochs 10" in bat_text
        assert ".repro_venv" in bat_text

    # 2. Unpack bundle into another clean QR repository
    destination_qr_dir = tmp_path / "imported_qr"
    destination_qr_dir.mkdir()
    (destination_qr_dir / "runs").mkdir()

    imported_id = unpack_reproducibility_bundle(created_zip, destination_qr_dir)
    assert imported_id == "QR-BUNDLE-001"

    imported_run_dir = destination_qr_dir / "runs" / imported_id
    assert (imported_run_dir / "manifest.json").is_file()
    assert (imported_run_dir / "code_snapshot" / "train.py").is_file()
    assert (imported_run_dir / "stdout.log").is_file()
    assert (imported_run_dir / "packages.lock").is_file()

    # Verify SQLite index has the imported run
    idx = RunIndex(destination_qr_dir / "index.sqlite")
    all_runs = idx.list_runs()
    assert len(all_runs) == 1
    assert all_runs[0]["run_id"] == "QR-BUNDLE-001"
    assert all_runs[0]["status"] == "completed"
