"""
Code Time-Machine Engine
========================
Provides safe, 1-click historical workspace restoration and branching.
Restores working tree to the exact code state (Git commit + binary uncommitted patch)
associated with any historical Run, or falls back to AST Minimal Code Snapshot.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from qr.manifest import RunManifest
from qr.snapshot.git import is_git_repository


def _run_git(args: List[str], cwd: Path) -> Tuple[int, str, str]:
    """Run git command and return (code, stdout, stderr)."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (FileNotFoundError, PermissionError) as e:
        return -1, "", str(e)


def check_workspace_safety(repo_root: Path) -> Tuple[bool, str, List[str]]:
    """
    Check if the current git working tree is clean.
    Returns (is_clean, description_message, list_of_modified_files).
    """
    if not is_git_repository(repo_root):
        return True, "Workspace is not a Git repository (non-git mode).", []

    code, stdout, stderr = _run_git(["status", "--porcelain"], cwd=repo_root)
    if code != 0:
        return False, f"Git status error: {stderr}", []

    raw_lines = [line for line in stdout.splitlines() if line.strip()]
    if not raw_lines:
        return True, "Working tree is clean.", []

    dirty_files = [
        f for f in (line[2:].strip() for line in raw_lines if len(line) > 2)
        if not f.startswith(".qr") and not f.startswith(".git")
    ]
    if not dirty_files:
        return True, "Working tree is clean.", []

    summary = f"Working tree has {len(dirty_files)} uncommitted file(s). Commit or stash your changes first, or use --force."
    return False, summary, dirty_files


def fork_run_to_workspace(
    manifest: RunManifest,
    repo_root: Path,
    run_dir: Path,
    branch_name: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Fork a historical run into the current workspace.
    1. Validates workspace safety (unless force=True).
    2. Checks out Git commit on a dedicated branch (e.g. `reproduce/<run_id>`).
    3. Applies recorded git.diff (uncommitted changes at execution time).
    4. Falls back to minimal code_snapshot if Git commit is unavailable.
    """
    repo_root = repo_root.resolve()
    run_dir = run_dir.resolve()

    # 1. Safety Check
    if not force:
        is_safe, safety_msg, dirty_files = check_workspace_safety(repo_root)
        if not is_safe:
            return {
                "success": False,
                "message": safety_msg,
                "dirty_files": dirty_files,
                "branch": None,
                "commit": None,
                "patched_files": [],
                "fallback_restored": False,
                "suggested_command": " ".join(manifest.command) if manifest.command else "",
            }

    # 2. Git Branch & Commit Checkout
    if is_git_repository(repo_root) and manifest.git and manifest.git.commit:
        commit_sha = manifest.git.commit

        # Verify commit exists in local git history
        code, _, _ = _run_git(["cat-file", "-t", commit_sha], cwd=repo_root)
        if code == 0:
            target_branch = branch_name or f"reproduce/{manifest.run_id}"

            # Check if branch exists
            b_code, _, _ = _run_git(["rev-parse", "--verify", target_branch], cwd=repo_root)
            if b_code == 0:
                if force:
                    # Reset branch to target commit
                    checkout_code, _, checkout_err = _run_git(["checkout", "-B", target_branch, commit_sha], cwd=repo_root)
                else:
                    # Generate a unique alternative branch name
                    idx = 1
                    while True:
                        cand = f"{target_branch}-{idx}"
                        c_code, _, _ = _run_git(["rev-parse", "--verify", cand], cwd=repo_root)
                        if c_code != 0:
                            target_branch = cand
                            break
                        idx += 1
                    checkout_code, _, checkout_err = _run_git(["checkout", "-b", target_branch, commit_sha], cwd=repo_root)
            else:
                checkout_code, _, checkout_err = _run_git(["checkout", "-b", target_branch, commit_sha], cwd=repo_root)

            if checkout_code != 0:
                return {
                    "success": False,
                    "message": f"Failed to checkout Git branch '{target_branch}' at commit {commit_sha[:8]}: {checkout_err}",
                    "branch": None,
                    "commit": commit_sha,
                    "patched_files": [],
                    "fallback_restored": False,
                    "suggested_command": " ".join(manifest.command) if manifest.command else "",
                }

            # 3. Apply Git Diff Patch
            patched_files: List[str] = []
            patch_applied = False
            patch_warning: Optional[str] = None

            if manifest.git.dirty and manifest.git.diff_file:
                diff_path = run_dir / manifest.git.diff_file
                if diff_path.is_file() and diff_path.stat().st_size > 0:
                    check_code, _, check_err = _run_git(["apply", "--check", "--binary", str(diff_path)], cwd=repo_root)
                    apply_args = ["apply", "--binary", str(diff_path)]
                    if check_code != 0:
                        # Fallback for Windows/POSIX newline normalization
                        fallback_code, _, fallback_err = _run_git(["apply", "--check", "--binary", "--ignore-whitespace", str(diff_path)], cwd=repo_root)
                        if fallback_code == 0:
                            check_code = 0
                            apply_args = ["apply", "--binary", "--ignore-whitespace", str(diff_path)]
                        else:
                            check_err = fallback_err

                    if check_code == 0:
                        apply_code, _, apply_err = _run_git(apply_args, cwd=repo_root)
                        if apply_code == 0:
                            patch_applied = True
                            patched_files = manifest.git.modified_files
                        else:
                            patch_warning = f"git apply failed: {apply_err}"
                    else:
                        patch_warning = f"git apply --check reported conflict: {check_err}"

            msg = f"Successfully forked run {manifest.run_id} to branch '{target_branch}' at commit {commit_sha[:8]}."
            if patch_applied:
                msg += f" Applied historical patch ({len(patched_files)} file(s) restored)."
            elif patch_warning:
                msg += f" Note: {patch_warning}"

            return {
                "success": True,
                "message": msg,
                "branch": target_branch,
                "commit": commit_sha,
                "patched_files": patched_files,
                "fallback_restored": False,
                "suggested_command": " ".join(manifest.command) if manifest.command else "",
                "parameters": manifest.inputs.parameters if manifest.inputs else {},
            }

    # 4. Fallback: Restore from Minimal Code Snapshot
    code_dir = run_dir / "code_snapshot"
    if code_dir.is_dir() and any(code_dir.iterdir()):
        restored: List[str] = []
        for src_file in code_dir.rglob("*"):
            if src_file.is_file():
                rel = src_file.relative_to(code_dir)
                dest = repo_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)
                restored.append(str(rel).replace("\\", "/"))

        return {
            "success": True,
            "message": f"Restored {len(restored)} file(s) directly from Minimal Code Snapshot for run {manifest.run_id}.",
            "branch": None,
            "commit": manifest.git.commit if manifest.git else None,
            "patched_files": restored,
            "fallback_restored": True,
            "suggested_command": " ".join(manifest.command) if manifest.command else "",
            "parameters": manifest.inputs.parameters if manifest.inputs else {},
        }

    return {
        "success": False,
        "message": f"Cannot fork run {manifest.run_id}: Git commit not found in repository and no code_snapshot available.",
        "branch": None,
        "commit": manifest.git.commit if manifest.git else None,
        "patched_files": [],
        "fallback_restored": False,
        "suggested_command": " ".join(manifest.command) if manifest.command else "",
    }
