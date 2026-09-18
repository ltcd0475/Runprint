import json
import sys
from pathlib import Path
import pytest

from qr.manifest import HardwareSnapshot, RunManifest, RuntimeSnapshot, Timestamps
from qr.snapshot.hardware import capture_hardware_snapshot, _get_detailed_cpu, _get_detailed_ram
from qr.snapshot.runtime import extract_direct_packages, extract_os_details
from qr.storage.index import RunIndex, compute_execution_fingerprint, extract_entrypoint


def test_extract_os_details():
    os_info = extract_os_details()
    assert isinstance(os_info, dict)
    assert "system" in os_info
    assert "architecture" in os_info
    if sys.platform == "win32":
        assert os_info["system"] == "Windows"
        assert "build" in os_info


def test_hardware_details():
    cpu_info = _get_detailed_cpu()
    assert isinstance(cpu_info, dict)
    assert "physical_cores" in cpu_info
    assert "logical_processors" in cpu_info

    ram_info = _get_detailed_ram()
    assert isinstance(ram_info, dict)
    assert "module_count" in ram_info


def test_extract_direct_packages(tmp_path):
    # Create a dummy script importing json, math (stdlib) and pytest (installed)
    script_path = tmp_path / "dummy_script.py"
    script_path.write_text(
        "import json\nimport math\nimport pytest\nfrom typing import Dict\nprint('hello')\n",
        encoding="utf-8"
    )

    env_dir = tmp_path / "env"
    env_dir.mkdir()

    direct, rel_file = extract_direct_packages(script_path, env_dir)
    assert isinstance(direct, list)
    assert rel_file == "environment/direct-packages.txt"

    # stdlib (json, math, typing) should NOT be in direct packages
    direct_mods = [p["module"] for p in direct]
    assert "json" not in direct_mods
    assert "math" not in direct_mods
    assert "typing" not in direct_mods
    # pytest should be identified
    assert "pytest" in direct_mods

    # Check that direct-packages files were created
    assert (env_dir / "direct-packages.json").exists()
    assert (env_dir / "direct-packages.txt").exists()


def test_execution_fingerprint_and_deduplication(tmp_path):
    db_path = tmp_path / "index.sqlite"
    index = RunIndex(db_path)

    cmd = ["python", "train.py", "--batch-size", "32", "--lr", "0.001"]
    fp1 = compute_execution_fingerprint(cmd, parameters={"batch-size": 32, "lr": 0.001})

    # Order of parameters shouldn't change deterministic fingerprint
    fp2 = compute_execution_fingerprint(cmd, parameters={"lr": 0.001, "batch-size": 32})
    assert fp1 == fp2

    # Different parameter -> different fingerprint
    fp3 = compute_execution_fingerprint(cmd, parameters={"batch-size": 64, "lr": 0.001})
    assert fp1 != fp3

    manifest = RunManifest(
        run_id="QR-TEST-001-v1",
        command=cmd,
        cwd=str(tmp_path),
        timestamps=Timestamps(started_at="2026-09-18T10:00:00Z", finished_at="2026-09-18T10:05:00Z"),
        duration_seconds=300.0,
        status="completed",
        entrypoint="train.py",
        execution_fingerprint=fp1,
        tags=["test"],
        notes="First run",
        restorability_score=95,
        restorability_status="passed",
        runtime=RuntimeSnapshot(
            os="Windows 11",
            python_version="3.13.0",
            python_executable=sys.executable,
        ),
        hardware=HardwareSnapshot(
            cpu="Test CPU",
            cpu_count=8,
            ram_gb=16.0,
        ),
    )
    index.upsert_run(manifest)

    # Test find_duplicate_run
    dup = index.find_duplicate_run(fp1)
    assert dup is not None
    assert dup["run_id"] == "QR-TEST-001-v1"
    assert dup["status"] == "completed"

    # Different fp should not find duplicate
    dup_none = index.find_duplicate_run(fp3)
    assert dup_none is None


def test_extract_entrypoint():
    assert extract_entrypoint(["python", "train.py", "--epochs", "10"]) == "train.py"
    assert extract_entrypoint(["python", "-m", "pytest", "tests/"]) == "pytest"
    assert extract_entrypoint(["./scripts/run.sh", "arg1"]) == "./scripts/run.sh"
    assert extract_entrypoint([]) is None


def test_find_runs_by_entrypoint(tmp_path):
    db_path = tmp_path / "index.sqlite"
    index = RunIndex(db_path)

    manifest = RunManifest(
        run_id="QR-TEST-002-v1",
        command=["python", "dummy_train.py", "--lr", "0.01"],
        cwd=str(tmp_path),
        timestamps=Timestamps(),
        entrypoint="dummy_train.py",
        runtime=RuntimeSnapshot(os="Windows", python_version="3.13.0", python_executable=sys.executable),
        hardware=HardwareSnapshot(cpu="Test CPU", cpu_count=8, ram_gb=16.0, cpu_driver="10.0.26100.9278"),
    )
    index.upsert_run(manifest)

    runs = index.find_runs_by_entrypoint("dummy_train.py")
    assert len(runs) == 1
    assert runs[0]["run_id"] == "QR-TEST-002-v1"

    # Also matches path variant
    runs2 = index.find_runs_by_entrypoint("scripts/dummy_train.py")
    assert len(runs2) == 1


def test_hardware_snapshot_driver_and_normalization():
    hw = capture_hardware_snapshot()
    assert isinstance(hw, HardwareSnapshot)
    assert hw.cpu_count is not None
    if hw.cpu_details:
        assert "logical_threads" in hw.cpu_details or "logical_processors" in hw.cpu_details
    if hw.ram_details:
        assert "bus_speed_mhz" in hw.ram_details or "speed_mhz" in hw.ram_details
    if hw.gpu_details:
        for g in hw.gpu_details:
            assert "driver" in g or "driver_version" in g
            assert "vram_mb" in g or "vram_total_mb" in g
