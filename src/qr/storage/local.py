"""
Local Run Storage Manager
=========================
Manages filesystem paths, run directory layout, atomic manifest persistence,
and run ID allocation.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from qr.manifest import RunManifest

BASE62_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def is_safe_run_id(run_id: Optional[str]) -> bool:
    """
    Strict allowlist check for run_id directory names.
    Rejects path separators, shell metacharacters, CRLF, leading/trailing dots/spaces,
    and Windows reserved device names (CON, NUL, COM1-9, LPT1-9, etc.).
    """
    if not run_id or not isinstance(run_id, str):
        return False
    if not _SAFE_RUN_ID_RE.fullmatch(run_id):
        return False
    if run_id.endswith(".") or ".." in run_id:
        return False
    stem = run_id.split(".", 1)[0].upper()
    if stem in _WIN_RESERVED_NAMES:
        return False
    return True


def validate_safe_run_id(run_id: str) -> str:
    """Validate run_id against strict allowlist; raise ValueError if unsafe."""
    if not is_safe_run_id(run_id):
        raise ValueError(f"Unsafe or invalid run_id: {run_id!r}")
    return run_id


def safe_relative_path(base_dir: Path, rel_path: str) -> Path:
    """
    Resolve a relative path strictly inside `base_dir`.
    Rejects NUL bytes, colons anywhere (blocks drive letters & Windows NTFS ADS),
    leading slashes, '.'/'..' traversal, trailing dots/spaces, and Windows reserved names.
    """
    if not rel_path or not isinstance(rel_path, str) or "\x00" in rel_path:
        raise ValueError(f"Unsafe empty or NUL path: {rel_path!r}")
    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized:
        raise ValueError(f"Absolute path, drive prefix, or NTFS ADS not allowed: {rel_path!r}")
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        raise ValueError(f"Empty path after normalization: {rel_path!r}")
    for part in parts:
        if part in (".", "..") or part.endswith((".", " ")) or part.startswith(" "):
            raise ValueError(f"Unsafe path component {part!r} in {rel_path!r}")
        if part.split(".", 1)[0].rstrip(" ").upper() in _WIN_RESERVED_NAMES:
            raise ValueError(f"Reserved device name {part!r} in {rel_path!r}")
    base_resolved = base_dir.resolve()
    dest = (base_resolved / Path(*parts)).resolve()
    try:
        dest.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: {rel_path!r}") from exc
    return dest


def _encode_base62(num: int, length: int = 8) -> str:
    """Encode an integer into a fixed-length Base62 string."""
    if num == 0:
        return BASE62_ALPHABET[0] * length
    digits = []
    base = len(BASE62_ALPHABET)
    while num > 0:
        num, rem = divmod(num, base)
        digits.append(BASE62_ALPHABET[rem])
    encoded = "".join(reversed(digits))
    return encoded.zfill(length)


def _harvest_environment_entropy(custom_seed: Optional[str] = None) -> bytes:
    """
    Harvest multi-tier distributed environment entropy:
      1. Cloud & container environment variables (Kaggle, Colab, Slurm, AWS, GCP, Azure).
      2. Machine & process fingerprints (hostname, pid, platform, OS username).
      3. High-resolution monotonic perf counter.
      4. Cryptographic random bytes from OS CSPRNG.
    """
    fingerprint = []
    cloud_env_keys = [
        "KAGGLE_CONTAINER_NAME", "KAGGLE_URL_BASE", "KAGGLE_DOCKER_IMAGE",
        "COLAB_GPU", "COLAB_RELEASE_TAG",
        "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID",
        "AWS_EXECUTION_ENV", "GCP_PROJECT", "AZURE_HTTP_USER_AGENT",
        "QR_NODE_ID", "QR_MACHINE_ID",
    ]
    for key in cloud_env_keys:
        val = os.environ.get(key)
        if val:
            fingerprint.append(f"{key}={val}")

    if custom_seed:
        fingerprint.append(f"seed={custom_seed}")

    try:
        import socket
        fingerprint.append(f"hostname={socket.gethostname()}")
    except Exception:
        fingerprint.append("hostname=unknown")

    fingerprint.append(f"pid={os.getpid()}")
    try:
        import platform
        fingerprint.append(f"platform={platform.platform()}")
    except Exception:
        pass
    fingerprint.append(f"user={os.environ.get('USER', os.environ.get('USERNAME', 'unknown'))}")
    fingerprint.append(f"perf_counter={time.perf_counter_ns()}")

    crypto_bytes = secrets.token_bytes(16)
    return "|".join(fingerprint).encode("utf-8") + crypto_bytes


def generate_entropy_hash(length: int = 8, seed: Optional[str] = None) -> str:
    """Generate an 8-character Base62 collision-proof entropy token using BLAKE2b."""
    raw = _harvest_environment_entropy(custom_seed=seed)
    digest = hashlib.blake2b(raw, digest_size=6).digest()
    num = int.from_bytes(digest, byteorder="big") % (62 ** length)
    return _encode_base62(num, length=length)


def get_node_id() -> str:
    """
    Get a stable 2-4 character machine/node identifier.
    Can be overridden via QR_NODE_ID or QR_MACHINE_ID env vars.
    Otherwise derives a stable 2-byte hex hash from hostname.
    """
    custom = os.environ.get("QR_NODE_ID") or os.environ.get("QR_MACHINE_ID")
    if custom:
        clean = re.sub(r"[^A-Za-z0-9]", "", custom).upper()
        return clean[:4] if clean else "ND"

    try:
        import socket
        raw = socket.gethostname() or "node"
    except Exception:
        raw = "node"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:2].upper()


def generate_run_id(
    version: int = 1,
    fingerprint: Optional[str] = None,
    node: Optional[str] = None,
    include_node: bool = True,
) -> str:
    """
    Generate a collision-proof human-readable run identifier:
    Format: QR-YYMMDD-HHMM-[Entropy8]-vN
    Example: QR-261007-0132-7IJdTapI-v1
    """
    now = datetime.now(timezone.utc)
    date_time_str = now.strftime("%y%m%d-%H%M")

    seed_parts = []
    if fingerprint:
        seed_parts.append(f"fp={fingerprint}")
    if node:
        seed_parts.append(f"node={node}")
    seed = ":".join(seed_parts) if seed_parts else None

    entropy = generate_entropy_hash(length=8, seed=seed)
    return f"QR-{date_time_str}-{entropy}-v{version}"


def extract_base_run_id(run_id: str) -> str:
    """Strip trailing -v<number> suffix if present (e.g. QR-261007-0132-7IJdTapI-v2 -> QR-261007-0132-7IJdTapI)."""
    return re.sub(r"-v\d+$", "", run_id)


def generate_next_version_run_id(parent_run_id: str, qr_dir: Path) -> str:
    """
    Generate the next linear versioned run ID for a rerun family (e.g. v1 -> v2 -> v3).
    Scans existing runs in .qr/runs/ matching base_id to compute max(existing) + 1.
    """
    base_id = extract_base_run_id(parent_run_id)
    runs_dir = qr_dir / "runs"
    max_ver = 1
    if runs_dir.is_dir():
        for item in runs_dir.iterdir():
            if item.is_dir() and item.name.startswith(base_id):
                m = re.search(r"-v(\d+)$", item.name)
                if m:
                    max_ver = max(max_ver, int(m.group(1)))
                elif item.name == base_id:
                    max_ver = max(max_ver, 1)

    return f"{base_id}-v{max_ver + 1}"


def resolve_run_id(qr_dir: Path, query: str) -> str:
    """
    Resolve a user query to an existing run ID in a single directory scan.
    Supports exact match, shorthand without -v (resolves to highest version),
    partial/shorthand substring matching, or returns query as-is.
    """
    runs_dir = qr_dir / "runs"
    if not runs_dir.is_dir() or not query:
        return query

    # 1. Exact match (O(1) stat)
    if (runs_dir / query).is_dir():
        return query

    # 2. Single-pass scan for version-family prefix matches and fuzzy substring matches
    version_candidates = []
    partial_matches = []
    q_lower = query.lower()
    prefix_v = f"{query}-v"

    for item in runs_dir.iterdir():
        if not item.is_dir():
            continue
        name = item.name
        if name == query or name.startswith(prefix_v):
            m = re.search(r"-v(\d+)$", name)
            ver = int(m.group(1)) if m else 1
            version_candidates.append((ver, name))
        elif q_lower in name.lower():
            m = re.search(r"-v(\d+)$", name)
            ver = int(m.group(1)) if m else 1
            partial_matches.append((ver, name))

    if version_candidates:
        version_candidates.sort(key=lambda x: x[0], reverse=True)
        return version_candidates[0][1]

    if len(partial_matches) == 1:
        return partial_matches[0][1]
    elif len(partial_matches) > 1:
        base_runs = {extract_base_run_id(name) for _, name in partial_matches}
        if len(base_runs) == 1:
            partial_matches.sort(key=lambda x: x[0], reverse=True)
            return partial_matches[0][1]

    return query



def atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write text content using a temporary file and replace with Windows NTFS retry."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f".{target_path.name}.tmp_{secrets.token_hex(4)}")
    try:
        temp_path.write_text(content, encoding="utf-8")
        # os.replace is atomic on POSIX and Windows; retry briefly on Windows NTFS sharing contention
        for attempt in range(5):
            try:
                os.replace(temp_path, target_path)
                return
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.015 * (attempt + 1))
                    continue
                raise
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


class RunStorage:
    """Manages the folder and file assets for a single run inside `.qr/runs/<run_id>`."""

    def __init__(self, qr_dir: Path, run_id: str):
        self.qr_dir = qr_dir
        self.run_id = run_id
        self.run_dir = qr_dir / "runs" / run_id
        self.manifest_path = self.run_dir / "manifest.json"
        self.stdout_path = self.run_dir / "stdout.log"
        self.stderr_path = self.run_dir / "stderr.log"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.telemetry_path = self.run_dir / "telemetry.jsonl"
        self.artifacts_path = self.run_dir / "artifacts.json"
        self.git_diff_path = self.run_dir / "git.diff"
        self.notes_path = self.run_dir / "notes.jsonl"
        self.eval_dir = self.run_dir / "eval"
        self.confusion_matrix_path = self.eval_dir / "confusion_matrix.json"
        self.classification_report_path = self.eval_dir / "classification_report.json"
        self.tables_path = self.eval_dir / "tables.json"
        self.code_dir = self.run_dir / "code_snapshot"
        self.code_manifest_path = self.run_dir / "code_manifest.json"

    def init_run_dir(self) -> Path:
        """Create the directory structure for this run."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir

    def init_eval_dir(self) -> Path:
        """Create the eval directory structure for this run."""
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        return self.eval_dir

    def init_code_dir(self) -> Path:
        """Create the code snapshot directory for this run."""
        self.code_dir.mkdir(parents=True, exist_ok=True)
        return self.code_dir

    def save_manifest(self, manifest: RunManifest) -> None:
        """Atomically persist manifest to manifest.json."""
        atomic_write_text(self.manifest_path, manifest.to_json(indent=2))

    def load_manifest(self) -> RunManifest:
        """Load RunManifest from disk."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found for run {self.run_id} at {self.manifest_path}")
        return RunManifest.from_file(self.manifest_path)

    @staticmethod
    def list_all_runs(qr_dir: Path) -> List[RunManifest]:
        """Scan .qr/runs/ and load all valid manifests, sorted by start time desc."""
        runs_dir = qr_dir / "runs"
        if not runs_dir.exists():
            return []

        manifests: List[RunManifest] = []
        for child in runs_dir.iterdir():
            if child.is_dir():
                mf_file = child / "manifest.json"
                if mf_file.is_file():
                    try:
                        manifests.append(RunManifest.from_file(mf_file))
                    except Exception:
                        # Corrupted or unfinalized run
                        pass

        # Sort descending by start time
        manifests.sort(key=lambda m: m.timestamps.started_at, reverse=True)
        return manifests
