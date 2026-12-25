"""
Git Provenance Collector
========================
Captures Git commit hash, active branch, remote URL, uncommitted dirty status,
and writes full uncommitted patch into `git.diff` (including untracked source files)
without mutating the repository's live `.git/index` (lock-free via GIT_INDEX_FILE).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from qr.manifest import GitSnapshot

# Empty Git tree SHA-1 used to diff unborn HEAD repos (git init with 0 commits)
GIT_EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

# Default file extensions ignored for untracked patch generation
DEFAULT_IGNORED_EXTENSIONS: Set[str] = {
    ".csv",
    ".tsv",
    ".parquet",
    ".h5",
    ".hdf5",
    ".feather",
    ".arrow",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".onnx",
    ".pkl",
    ".pickle",
    ".weights",
    ".safetensors",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".zip",
    ".7z",
    ".mp4",
    ".avi",
    ".png",
    ".jpg",
    ".jpeg",
}

# 5 MB threshold for including untracked source files in git patch
MAX_UNTRACKED_FILE_SIZE_BYTES = 5 * 1024 * 1024


def _run_git(
    args: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    input_bytes: Optional[bytes] = None,
) -> Tuple[int, str]:
    """Run a git command and return (returncode, stdout_string stripped)."""
    code, out_bytes = _run_git_bytes(args, cwd=cwd, env=env, input_bytes=input_bytes)
    return code, out_bytes.decode("utf-8", errors="replace").strip()


def _run_git_bytes(
    args: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    input_bytes: Optional[bytes] = None,
) -> Tuple[int, bytes]:
    """Run a git command and return (returncode, raw stdout bytes)."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            input=input_bytes,
        )
        return proc.returncode, proc.stdout
    except (FileNotFoundError, PermissionError):
        return -1, b""


def is_git_repository(path: Path) -> bool:
    """Check if the given directory is inside a Git working tree."""
    code, out = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=path)
    return code == 0 and out == "true"


def load_qrignore_patterns(repo_root: Path) -> List[str]:
    """Load ignore patterns from .qrignore if present."""
    ignore_file = repo_root / ".qrignore"
    patterns: List[str] = []
    if ignore_file.exists():
        try:
            for line in ignore_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    patterns.append(line)
        except Exception:
            pass
    return patterns


def _is_qr_internal_path(rel_path: str) -> bool:
    """Return True for any `.qr` metadata directory at repo root or any monorepo subdirectory."""
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    parts = [p for p in norm.split("/") if p]
    return ".qr" in parts


def should_ignore_untracked(file_path: Path, repo_root: Path, custom_patterns: List[str]) -> bool:
    """Determine whether an untracked file should be excluded from git.diff patch."""
    rel_path = str(file_path.relative_to(repo_root)).replace("\\", "/")
    if _is_qr_internal_path(rel_path):
        return True

    # Check extension
    suffix = file_path.suffix.lower()
    if suffix in DEFAULT_IGNORED_EXTENSIONS:
        return True

    # Check custom patterns
    for pat in custom_patterns:
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(file_path.name, pat):
            return True

    # Check file size (> 5MB)
    try:
        if file_path.stat().st_size > MAX_UNTRACKED_FILE_SIZE_BYTES:
            return True
    except Exception:
        return True

    return False


def _parse_porcelain_v2_status(
    raw: bytes,
) -> Tuple[Optional[str], Optional[str], List[str], List[str]]:
    """
    Parse `git -c core.quotepath=false status --porcelain=v2 --branch -z` bytes.
    Returns (commit, branch, modified_files, untracked_files), excluding `.qr/`.
    """
    commit: Optional[str] = None
    branch: Optional[str] = None
    modified_files: List[str] = []
    untracked_files: List[str] = []

    tokens = raw.split(b"\x00")
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        i += 1
        if not tok:
            continue
        entry = tok.decode("utf-8", errors="replace")

        if entry.startswith("# "):
            if entry.startswith("# branch.oid "):
                oid = entry[len("# branch.oid "):].strip()
                commit = None if oid == "(initial)" else oid
            elif entry.startswith("# branch.head "):
                head = entry[len("# branch.head "):].strip()
                branch = "HEAD" if head == "(detached)" else head
            continue

        if entry.startswith("1 "):
            parts = entry.split(" ", 8)
            if len(parts) >= 9:
                path_str = parts[8]
                if not _is_qr_internal_path(path_str):
                    modified_files.append(path_str)
        elif entry.startswith("2 "):
            # Renamed/copied entry: followed by an extra NUL-terminated <origPath> token
            parts = entry.split(" ", 9)
            if i < n:
                i += 1  # consume origPath token
            if len(parts) >= 10:
                path_str = parts[9]
                if not _is_qr_internal_path(path_str):
                    modified_files.append(path_str)
        elif entry.startswith("u "):
            parts = entry.split(" ", 10)
            if len(parts) >= 11:
                path_str = parts[10]
                if not _is_qr_internal_path(path_str):
                    modified_files.append(path_str)
        elif entry.startswith("? "):
            path_str = entry[2:]
            if not _is_qr_internal_path(path_str):
                modified_files.append(path_str)
                untracked_files.append(path_str)

    return commit, branch, modified_files, untracked_files


def _resolve_git_toplevel(repo_root: Path) -> Path:
    """
    Resolve the Git working-tree top-level directory.
    Fast-paths standard repo roots & worktrees where `.git` exists directly;
    falls back to `git rev-parse --show-toplevel` for subdirectories in monorepos.
    """
    if (repo_root / ".git").exists():
        return repo_root
    code, out = _run_git(["rev-parse", "--show-toplevel"], cwd=repo_root)
    if code == 0 and out:
        return Path(out)
    return repo_root


def _classify_untracked_files(
    git_root: Path,
    untracked_files: List[str],
    qrignore_root: Optional[Path] = None,
) -> Tuple[List[str], List[str]]:
    """
    Split untracked entries into `(eligible_untracked, untracked_ignored)`,
    honoring `.gitignore` via `git ls-files --others --exclude-standard` and skipping nested `.git` repos.
    """
    custom_patterns = load_qrignore_patterns(qrignore_root or git_root)
    if qrignore_root and qrignore_root.resolve() != git_root.resolve():
        for pat in load_qrignore_patterns(git_root):
            if pat not in custom_patterns:
                custom_patterns.append(pat)

    eligible_untracked: List[str] = []
    untracked_ignored: List[str] = []

    untracked_dirs: List[str] = []
    for uf in untracked_files:
        clean_uf = uf.rstrip("/")
        if _is_qr_internal_path(clean_uf):
            continue
        full_p = git_root / clean_uf
        if full_p.is_file():
            if should_ignore_untracked(full_p, git_root, custom_patterns):
                untracked_ignored.append(clean_uf)
            else:
                eligible_untracked.append(clean_uf)
        elif full_p.is_dir():
            # Skip nested git repositories / submodules
            if (full_p / ".git").exists():
                continue
            untracked_dirs.append(clean_uf)

    if untracked_dirs:
        # Batch all untracked dirs in a single `git ls-files` call so .gitignore rules are respected natively
        ls_code, ls_out = _run_git_bytes(
            ["-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "-z", "--", *untracked_dirs],
            cwd=git_root,
        )
        if ls_code == 0:
            for raw_tok in ls_out.split(b"\x00"):
                if not raw_tok:
                    continue
                sub_rel = raw_tok.decode("utf-8", errors="replace").replace("\\", "/")
                if _is_qr_internal_path(sub_rel):
                    continue
                sub = git_root / sub_rel
                if not sub.is_file():
                    continue
                if should_ignore_untracked(sub, git_root, custom_patterns):
                    untracked_ignored.append(sub_rel)
                else:
                    eligible_untracked.append(sub_rel)
        else:
            for clean_uf in untracked_dirs:
                full_p = git_root / clean_uf
                for dirpath, dirnames, filenames in os.walk(full_p):
                    dp = Path(dirpath)
                    dirnames[:] = [
                        d for d in dirnames
                        if d != ".git" and d != ".qr" and not (dp / d / ".git").exists()
                    ]
                    for fname in filenames:
                        sub = dp / fname
                        sub_rel = str(sub.relative_to(git_root)).replace("\\", "/")
                        if should_ignore_untracked(sub, git_root, custom_patterns):
                            untracked_ignored.append(sub_rel)
                        else:
                            eligible_untracked.append(sub_rel)

    eligible_untracked.sort()
    untracked_ignored.sort()
    return eligible_untracked, untracked_ignored


_ORIGIN_SECTION_RE = re.compile(r'^\[[rR][eE][mM][oO][tT][eE]\s+"origin"\]\s*(?:[#;].*)?$')


def _get_origin_remote_url(git_root: Path) -> str:
    """Fast-read remote.origin.url from .git/config when safe, else fall back to `git config`."""
    git_dir = git_root / ".git"
    cfg_file = git_dir / "config"
    if git_dir.is_dir() and cfg_file.is_file():
        try:
            raw = cfg_file.read_text(encoding="utf-8", errors="replace")
            if "[include" not in raw.lower():
                in_origin = False
                for line in raw.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("["):
                        in_origin = bool(_ORIGIN_SECTION_RE.match(stripped))
                        continue
                    if in_origin and stripped.lower().startswith("url"):
                        k, sep, v = stripped.partition("=")
                        if sep and k.strip().lower() == "url":
                            val = v.strip()
                            # Fall back to `git config` if quotes or escape sequences appear
                            if '"' in val or "\\" in val:
                                break
                            # Strip unquoted inline comments (# or ;)
                            for comment_ch in ("#", ";"):
                                if comment_ch in val:
                                    val = val.split(comment_ch, 1)[0].strip()
                            return val
                else:
                    return ""
        except Exception:
            pass
    _, remote = _run_git(["config", "--get", "remote.origin.url"], cwd=git_root)
    return remote


_STATUS_EXCLUDE_QR_ARGS = [
    "--",
    ":(top)",
    ":(top,exclude).qr",
    ":(top,exclude).qr/**",
    ":(glob,exclude)**/.qr",
    ":(glob,exclude)**/.qr/**",
]
_DIFF_EXCLUDE_QR_ARGS = [
    "--",
    ".",
    ":(exclude).qr",
    ":(exclude).qr/**",
    ":(exclude,glob)**/.qr",
    ":(exclude,glob)**/.qr/**",
]


def _build_working_tree_diff(
    git_root: Path,
    eligible_untracked: List[str],
    has_head: bool,
) -> bytes:
    """
    Generate raw binary `git diff` bytes including `eligible_untracked` using an isolated
    temporary `GIT_INDEX_FILE` copy so the repository's live `.git/index` is never mutated.
    Excludes `.qr/` even if `.qr/` files were tracked in Git.
    """
    diff_target = "HEAD" if has_head else GIT_EMPTY_TREE_SHA

    if not eligible_untracked:
        code, diff_bytes = _run_git_bytes(
            ["diff", "--binary", diff_target, *_DIFF_EXCLUDE_QR_ARGS], cwd=git_root
        )
        if code != 0:
            code, diff_bytes = _run_git_bytes(["diff", "--binary", diff_target], cwd=git_root)
        if code != 0:
            _, diff_bytes = _run_git_bytes(["diff", "--binary"], cwd=git_root)
        return diff_bytes

    # Resolve real git index path (fast path for standard .git dir; git rev-parse fallback for worktrees/subdirs)
    real_index: Optional[Path] = None
    direct_git_dir = git_root / ".git"
    if direct_git_dir.is_dir():
        cand = direct_git_dir / "index"
        if cand.is_file():
            real_index = cand
    else:
        idx_code, idx_str = _run_git(["rev-parse", "--git-path", "index"], cwd=git_root)
        if idx_code == 0 and idx_str:
            idx_p = Path(idx_str)
            real_index = idx_p if idx_p.is_absolute() else (git_root / idx_p)

    with tempfile.TemporaryDirectory(prefix="qr_git_idx_") as tmp_dir:
        tmp_index = Path(tmp_dir) / "index"
        if real_index and real_index.is_file():
            shutil.copy2(str(real_index), str(tmp_index))

        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(tmp_index)

        # Stage intent-to-add via stdin NUL-delimited pathspecs (avoids Windows 32KB argv limit)
        nul_pathspecs = b"\x00".join(p.encode("utf-8") for p in eligible_untracked) + b"\x00"
        add_code, _ = _run_git_bytes(
            ["add", "-N", "--pathspec-from-file=-", "--pathspec-file-nul"],
            cwd=git_root,
            env=env,
            input_bytes=nul_pathspecs,
        )
        if add_code != 0:
            # Fallback for very old git (<2.25) without --pathspec-from-file
            chunk_size = 50
            for start in range(0, len(eligible_untracked), chunk_size):
                chunk = eligible_untracked[start : start + chunk_size]
                _run_git_bytes(["add", "-N", "--", *chunk], cwd=git_root, env=env)

        code, diff_bytes = _run_git_bytes(
            ["diff", "--binary", diff_target, *_DIFF_EXCLUDE_QR_ARGS], cwd=git_root, env=env
        )
        if code != 0:
            code, diff_bytes = _run_git_bytes(["diff", "--binary", diff_target], cwd=git_root, env=env)
        if code != 0:
            _, diff_bytes = _run_git_bytes(["diff", "--binary"], cwd=git_root, env=env)
        return diff_bytes


def compute_git_patch_hash(diff_path: Optional[Path]) -> Optional[str]:
    """Compute canonical 64-char SHA-256 hex digest of a saved `git.diff` file."""
    if not diff_path or not diff_path.is_file():
        return None
    try:
        raw = diff_path.read_bytes()
        if not raw:
            return None
        return hashlib.sha256(raw).hexdigest()
    except Exception:
        return None


def compute_working_tree_patch_hash(repo_root: Path) -> Optional[str]:
    """
    Compute the canonical 64-char SHA-256 hex digest of the current dirty working tree diff,
    using the exact same lock-free diff pipeline as `capture_git_snapshot()`.
    """
    code, raw_status = _run_git_bytes(
        ["-c", "core.quotepath=false", "status", "--porcelain=v2", "--branch", "-z", *_STATUS_EXCLUDE_QR_ARGS],
        cwd=repo_root,
    )
    if code != 0:
        code, raw_status = _run_git_bytes(
            ["-c", "core.quotepath=false", "status", "--porcelain=v2", "--branch", "-z"],
            cwd=repo_root,
        )
    if code != 0:
        return None
    commit, _, modified_files, untracked_files = _parse_porcelain_v2_status(raw_status)
    if not modified_files:
        return None
    git_root = _resolve_git_toplevel(repo_root)
    eligible_untracked, _ = _classify_untracked_files(git_root, untracked_files, qrignore_root=repo_root)
    diff_bytes = _build_working_tree_diff(git_root, eligible_untracked, has_head=bool(commit))
    if not diff_bytes:
        return None
    return hashlib.sha256(diff_bytes).hexdigest()


def capture_git_snapshot(repo_root: Path, run_dir: Path) -> Optional[GitSnapshot]:
    """
    Capture git state for the given repository:
      - HEAD commit SHA
      - Branch name
      - Remote URL
      - Dirty status (modified/staged/untracked, excluding `.qr/`)
      - Writes full raw `git.diff` if dirty via lock-free temporary `GIT_INDEX_FILE`
    """
    code, raw_status = _run_git_bytes(
        ["-c", "core.quotepath=false", "status", "--porcelain=v2", "--branch", "-z", *_STATUS_EXCLUDE_QR_ARGS],
        cwd=repo_root,
    )
    if code != 0:
        code, raw_status = _run_git_bytes(
            ["-c", "core.quotepath=false", "status", "--porcelain=v2", "--branch", "-z"],
            cwd=repo_root,
        )
    if code != 0:
        return None

    git_root = _resolve_git_toplevel(repo_root)
    commit, branch, modified_files, untracked_files = _parse_porcelain_v2_status(raw_status)
    remote = _get_origin_remote_url(git_root)

    is_dirty = bool(modified_files)
    eligible_untracked, untracked_ignored = (
        _classify_untracked_files(git_root, untracked_files, qrignore_root=repo_root)
        if is_dirty
        else ([], [])
    )

    diff_file_rel: Optional[str] = None
    if is_dirty:
        diff_bytes = _build_working_tree_diff(git_root, eligible_untracked, has_head=bool(commit))
        if diff_bytes:
            run_dir.mkdir(parents=True, exist_ok=True)
            diff_path = run_dir / "git.diff"
            diff_path.write_bytes(diff_bytes)
            diff_file_rel = "git.diff"

    return GitSnapshot(
        commit=commit if commit else None,
        branch=branch if branch else None,
        dirty=is_dirty,
        diff_file=diff_file_rel,
        remote_url=remote if remote else None,
        modified_files=modified_files,
        untracked_ignored=untracked_ignored,
    )
