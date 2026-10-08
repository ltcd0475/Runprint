"""
Unit tests for Code Time-Machine Engine (1-Click Fork & Time Travel).
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import pytest

from qr.manifest import GitSnapshot, HardwareSnapshot, RunManifest, RuntimeSnapshot
from qr.time_machine import check_workspace_safety, fork_run_to_workspace


def _init_git_repo(path: Path) -> str:
    """Initialize a git repo with an initial commit and return the commit SHA."""
    subprocess.run(["git", "init"], cwd=str(path), check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@runprint.ai"], cwd=str(path), check=True)
    subprocess.run(["git", "config", "user.name", "Runprint Test"], cwd=str(path), check=True)

    test_file = path / "train.py"
    test_file.write_text("print('baseline')\n", encoding="utf-8")
    subprocess.run(["git", "add", "train.py"], cwd=str(path), check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=str(path), check=True)

    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(path), capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def test_check_workspace_safety_non_git(tmp_path: Path):
    safe, msg, dirty = check_workspace_safety(tmp_path)
    assert safe is True
    assert dirty == []


def test_check_workspace_safety_git(tmp_path: Path):
    _init_git_repo(tmp_path)
    safe, msg, dirty = check_workspace_safety(tmp_path)
    assert safe is True
    assert dirty == []

    # Modify train.py
    (tmp_path / "train.py").write_text("print('modified')\n", encoding="utf-8")
    safe, msg, dirty = check_workspace_safety(tmp_path)
    assert safe is False
    assert len(dirty) == 1
    assert "train.py" in dirty[0]


def test_fork_run_git_branch_and_patch(tmp_path: Path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    commit_sha = _init_git_repo(repo_root)

    # Now make an uncommitted change and record its diff
    (repo_root / "train.py").write_text("print('sota_improvement')\n", encoding="utf-8")
    diff_proc = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, check=True)
    diff_content = diff_proc.stdout

    # Reset repo back to clean commit
    subprocess.run(["git", "checkout", "--", "."], cwd=str(repo_root), check=True)
    assert (repo_root / "train.py").read_text(encoding="utf-8") == "print('baseline')\n"

    # Prepare run_dir with recorded git.diff
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    (run_dir / "git.diff").write_text(diff_content, encoding="utf-8")

    rt = RuntimeSnapshot(os="Test OS", python_version="3.11.0", python_executable="python")
    hw = HardwareSnapshot(cpu="Test CPU", cpu_count=4, ram_gb=16.0)

    manifest = RunManifest(
        run_id="QR-TEST-001",
        command=["python", "train.py"],
        cwd=str(repo_root),
        runtime=rt,
        hardware=hw,
        git=GitSnapshot(
            commit=commit_sha,
            branch="main",
            dirty=True,
            diff_file="git.diff",
            modified_files=["train.py"],
        ),
    )

    # Execute fork
    res = fork_run_to_workspace(
        manifest=manifest,
        repo_root=repo_root,
        run_dir=run_dir,
        branch_name="reproduce/QR-TEST-001",
        force=False,
    )

    assert res["success"] is True
    assert res["branch"] == "reproduce/QR-TEST-001"
    assert "train.py" in res["patched_files"]

    # Verify working tree in repo is now the sota_improvement version!
    assert (repo_root / "train.py").read_text(encoding="utf-8") == "print('sota_improvement')\n"


def test_fork_run_blocks_when_dirty_without_force(tmp_path: Path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    commit_sha = _init_git_repo(repo_root)

    # Dirty change in repo
    (repo_root / "train.py").write_text("print('uncommitted')", encoding="utf-8")

    run_dir = tmp_path / "run_002"
    run_dir.mkdir()

    rt = RuntimeSnapshot(os="Test OS", python_version="3.11.0", python_executable="python")
    hw = HardwareSnapshot(cpu="Test CPU", cpu_count=4, ram_gb=16.0)

    manifest = RunManifest(
        run_id="QR-TEST-002",
        command=["python", "train.py"],
        cwd=str(repo_root),
        runtime=rt,
        hardware=hw,
        git=GitSnapshot(commit=commit_sha),
    )

    # Calling without force should fail safely
    res = fork_run_to_workspace(manifest, repo_root, run_dir, force=False)
    assert res["success"] is False
    assert "uncommitted" in res["message"].lower()

    # Calling with force should succeed
    res_forced = fork_run_to_workspace(manifest, repo_root, run_dir, branch_name="force_branch", force=True)
    assert res_forced["success"] is True
    assert res_forced["branch"] == "force_branch"


def test_fork_run_fallback_to_code_snapshot(tmp_path: Path):
    # Non-git folder with missing commit
    repo_root = tmp_path / "nongit_repo"
    repo_root.mkdir()
    (repo_root / "main.py").write_text("# original", encoding="utf-8")

    run_dir = tmp_path / "run_nongit"
    code_dir = run_dir / "code_snapshot"
    code_dir.mkdir(parents=True)
    (code_dir / "main.py").write_text("# restored from snapshot", encoding="utf-8")
    (code_dir / "helper.py").write_text("# new helper", encoding="utf-8")

    rt = RuntimeSnapshot(os="Test OS", python_version="3.11.0", python_executable="python")
    hw = HardwareSnapshot(cpu="Test CPU", cpu_count=4, ram_gb=16.0)

    manifest = RunManifest(
        run_id="QR-NON-GIT-001",
        command=["python", "main.py"],
        cwd=str(repo_root),
        runtime=rt,
        hardware=hw,
        git=None,
    )

    res = fork_run_to_workspace(manifest, repo_root, run_dir)
    assert res["success"] is True
    assert res["fallback_restored"] is True
    assert "main.py" in res["patched_files"]
    assert "helper.py" in res["patched_files"]

    assert (repo_root / "main.py").read_text(encoding="utf-8") == "# restored from snapshot"
    assert (repo_root / "helper.py").read_text(encoding="utf-8") == "# new helper"
