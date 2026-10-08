"""
Unit tests for AST Code Tree Sniffer (Minimal Execution Footprint).
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from qr.snapshot.code_sniffer import CodeTreeSniffer, compute_sha256


def test_code_sniffer_discovers_nested_local_dependencies(tmp_path: Path):
    repo_root = tmp_path / "my_project"
    repo_root.mkdir()

    # Create local source tree
    # main.py imports my_utils and models.network
    (repo_root / "main.py").write_text(
        """
import os
import sys
import numpy as np
import my_utils
from models.network import MyNet

def train():
    net = MyNet()
    my_utils.helper()
""",
        encoding="utf-8",
    )

    (repo_root / "my_utils.py").write_text(
        """
import json
from shared.config import get_cfg

def helper():
    return get_cfg()
""",
        encoding="utf-8",
    )

    models_dir = repo_root / "models"
    models_dir.mkdir()
    (models_dir / "__init__.py").write_text("", encoding="utf-8")
    (models_dir / "network.py").write_text(
        """
class MyNet:
    pass
""",
        encoding="utf-8",
    )

    shared_dir = repo_root / "shared"
    shared_dir.mkdir()
    (shared_dir / "__init__.py").write_text("", encoding="utf-8")
    (shared_dir / "config.py").write_text(
        """
def get_cfg():
    return {}
""",
        encoding="utf-8",
    )

    # Create dummy junk directory that should NOT be touched
    venv_dir = repo_root / ".venv" / "lib"
    venv_dir.mkdir(parents=True)
    (venv_dir / "dummy_venv.py").write_text("# junk", encoding="utf-8")

    unrelated_dir = repo_root / "tests"
    unrelated_dir.mkdir()
    (unrelated_dir / "test_unrelated.py").write_text("# not imported", encoding="utf-8")

    # Create config file passed via CLI
    config_file = repo_root / "configs" / "baseline.yaml"
    config_file.parent.mkdir()
    config_file.write_text("batch_size: 32\nlr: 0.001\n", encoding="utf-8")

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()

    sniffer = CodeTreeSniffer(repo_root, run_dir)
    meta = sniffer.sniff_and_package(
        entrypoint="main.py",
        cmd_list=["python", "main.py", "--config", "configs/baseline.yaml"],
    )

    assert meta is not None
    assert meta["entrypoint"] == "main.py"
    assert meta["total_files"] >= 5

    sniffed_paths = {f["path"] for f in meta["files"]}
    assert "main.py" in sniffed_paths
    assert "my_utils.py" in sniffed_paths
    assert "models/network.py" in sniffed_paths
    assert "shared/config.py" in sniffed_paths
    assert "configs/baseline.yaml" in sniffed_paths

    # Verify junk was NOT included
    for p in sniffed_paths:
        assert not p.startswith(".venv")
        assert not p.startswith("tests")

    # Verify code_snapshot directory exists and files exist
    code_snapshot_dir = run_dir / "code_snapshot"
    assert (code_snapshot_dir / "main.py").is_file()
    assert (code_snapshot_dir / "my_utils.py").is_file()
    assert (code_snapshot_dir / "models" / "network.py").is_file()
    assert (code_snapshot_dir / "configs" / "baseline.yaml").is_file()

    # Verify code_manifest.json
    manifest_path = run_dir / "code_manifest.json"
    assert manifest_path.is_file()
    on_disk_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk_meta["entrypoint"] == "main.py"
    assert "numpy" in on_disk_meta["external_imports"]


def test_code_sniffer_handles_missing_or_invalid_entrypoint(tmp_path: Path):
    repo_root = tmp_path / "empty_repo"
    repo_root.mkdir()
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir()

    sniffer = CodeTreeSniffer(repo_root, run_dir)
    res = sniffer.sniff_and_package("non_existent.py")
    assert res is None

    res2 = sniffer.sniff_and_package(None)
    assert res2 is None


def test_compute_sha256(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("hello runprint", encoding="utf-8")
    h = compute_sha256(sample)
    assert isinstance(h, str)
    assert len(h) == 64
