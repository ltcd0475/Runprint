"""
SQLite Run Index
================
Maintains a local SQLite cache for fast `qr list` queries and run lookups.
Manifest files remain the source of truth; the index can be fully rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
from qr.manifest import RunManifest


@dataclass
class SyncReport:
    """Summary of changes applied during a filesystem sync."""
    scanned_disk: int = 0
    already_indexed: int = 0
    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    pruned: List[str] = field(default_factory=list)
    scored: int = 0

    @property
    def total_changes(self) -> int:
        return len(self.added) + len(self.updated) + len(self.pruned) + self.scored


class RunIndex:
    """Manages `.qr/index.sqlite` cache."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
        except Exception:
            pass
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    parent_run_id TEXT,
                    status TEXT NOT NULL,
                    command TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_seconds REAL,
                    exit_code INTEGER,
                    git_commit TEXT,
                    git_branch TEXT,
                    git_dirty INTEGER,
                    tags TEXT,
                    cwd TEXT NOT NULL,
                    error_reason TEXT
                )
                """
            )
            # Migration check: add columns if missing in older databases
            cursor = conn.execute("PRAGMA table_info(runs)")
            cols = [row["name"] for row in cursor.fetchall()]
            if "tags" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN tags TEXT")
            if "restorability_score" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN restorability_score INTEGER")
            if "restorability_status" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN restorability_status TEXT")
            if "pid" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN pid INTEGER")
            if "entrypoint" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN entrypoint TEXT")
            if "fingerprint" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN fingerprint TEXT")
            if "error_reason" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN error_reason TEXT")
            conn.commit()

    def upsert_run(self, manifest: RunManifest) -> None:
        """Insert or update a run entry in the index."""
        tags_str = ",".join(manifest.tags) if manifest.tags else ""
        resolved_pid = getattr(manifest, "pid", None) or (manifest.runtime.pid if manifest.runtime else None)
        entrypoint = getattr(manifest, "entrypoint", None) or extract_entrypoint(manifest.command)
        fingerprint = getattr(manifest, "execution_fingerprint", None)
        error_reason = getattr(manifest, "error_reason", None)

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, parent_run_id, status, command, started_at, finished_at,
                    duration_seconds, exit_code, git_commit, git_branch, git_dirty, tags, cwd,
                    restorability_score, restorability_status, pid, entrypoint, fingerprint, error_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.run_id,
                    manifest.parent_run_id,
                    manifest.status,
                    " ".join(manifest.command),
                    manifest.timestamps.started_at,
                    manifest.timestamps.finished_at,
                    manifest.duration_seconds,
                    manifest.exit_code,
                    manifest.git.commit if manifest.git else None,
                    manifest.git.branch if manifest.git else None,
                    1 if (manifest.git and manifest.git.dirty) else 0,
                    tags_str,
                    manifest.cwd,
                    manifest.restorability_score,
                    manifest.restorability_status,
                    resolved_pid,
                    entrypoint,
                    fingerprint,
                    error_reason,
                ),
            )
            conn.commit()

    def reconcile_active_runs(self, qr_dir: Optional[Path] = None) -> List[str]:
        """
        Auto-reconcile orphaned runs. If a run has status == 'running' but its PID
        is no longer active (power loss, system crash, terminal closed), transition
        it to 'interrupted', determine finished_at and restorability score, and sync DB.
        """
        from qr.subprocess_runner import is_pid_alive
        from qr.scoring import calculate_restorability_score
        from qr.storage.local import RunStorage
        from datetime import datetime, timezone
        import json

        target_qr_dir = qr_dir or self.db_path.parent
        reconciled = []

        with self._get_connection() as conn:
            cursor = conn.execute("SELECT run_id, pid FROM runs WHERE status = 'running'")
            running_rows = [dict(r) for r in cursor.fetchall()]

        for row in running_rows:
            run_id = row["run_id"]
            pid = row.get("pid")
            storage = RunStorage(target_qr_dir, run_id)
            if not storage.manifest_path.exists():
                continue

            try:
                manifest = storage.load_manifest()
            except Exception:
                continue

            if pid is None:
                pid_file = storage.run_dir / "run.pid"
                if pid_file.exists():
                    try:
                        pid = int(pid_file.read_text(encoding="utf-8").strip())
                    except Exception:
                        pid = None
                if pid is None:
                    pid = getattr(manifest, "pid", None) or (manifest.runtime.pid if manifest.runtime else None)

            # If PID is still alive, process is legitimately executing
            if pid and is_pid_alive(pid):
                continue

            # Process is dead -> auto-transition to 'interrupted'
            manifest.status = "interrupted"
            if not manifest.timestamps.finished_at:
                last_ts = None
                if storage.metrics_path.exists():
                    try:
                        lines = [l.strip() for l in storage.metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                        if lines:
                            last_item = json.loads(lines[-1])
                            if "timestamp" in last_item:
                                last_ts = datetime.fromtimestamp(last_item["timestamp"], tz=timezone.utc).isoformat()
                    except Exception:
                        pass
                manifest.timestamps.finished_at = last_ts or datetime.now(timezone.utc).isoformat()

            if manifest.duration_seconds is None:
                try:
                    t0 = datetime.fromisoformat(manifest.timestamps.started_at)
                    t1 = datetime.fromisoformat(manifest.timestamps.finished_at)
                    manifest.duration_seconds = max(0.0, round((t1 - t0).total_seconds(), 2))
                except Exception:
                    pass

            try:
                rep = calculate_restorability_score(manifest, storage.run_dir)
                manifest.restorability_score = rep.score
                manifest.restorability_status = rep.status
            except Exception:
                pass

            storage.save_manifest(manifest)
            self.upsert_run(manifest)
            reconciled.append(run_id)

        return reconciled

    def list_runs(self, limit: int = 50, tag: Optional[str] = None, auto_reconcile: bool = True) -> List[Dict[str, Any]]:
        """Retrieve recent runs ordered by start time desc, optionally filtered by tag."""
        if auto_reconcile:
            try:
                self.reconcile_active_runs()
            except Exception:
                pass

        with self._get_connection() as conn:
            if tag:
                cursor = conn.execute(
                    """
                    SELECT run_id, parent_run_id, status, command, started_at, finished_at,
                           duration_seconds, exit_code, git_commit, git_dirty, tags,
                           restorability_score, restorability_status, pid, entrypoint, fingerprint, error_reason
                    FROM runs
                    WHERE (',' || tags || ',') LIKE ?
                    ORDER BY started_at DESC
                    LIMIT ?
                    """,
                    (f"%,{tag},%", limit),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT run_id, parent_run_id, status, command, started_at, finished_at,
                           duration_seconds, exit_code, git_commit, git_dirty, tags,
                           restorability_score, restorability_status, pid, entrypoint, fingerprint, error_reason
                    FROM runs
                    ORDER BY started_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            return [dict(row) for row in cursor.fetchall()]

    def find_duplicate_run(self, fingerprint: str) -> Optional[Dict[str, Any]]:
        """Find the latest matching run with identical execution fingerprint."""
        if not fingerprint:
            return None
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT run_id, parent_run_id, status, command, started_at, finished_at,
                       duration_seconds, exit_code, git_commit, git_dirty, tags,
                       restorability_score, restorability_status, pid, entrypoint, fingerprint
                FROM runs
                WHERE fingerprint = ?
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (fingerprint,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def find_runs_by_entrypoint(self, entrypoint: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Find recent runs sharing the exact or normalized entrypoint script."""
        if not entrypoint:
            return []
        norm = entrypoint.replace("\\", "/").strip()
        script_name = Path(norm).name
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT run_id, parent_run_id, status, command, started_at, finished_at,
                       duration_seconds, exit_code, git_commit, git_dirty, tags,
                       restorability_score, restorability_status, pid, entrypoint, fingerprint
                FROM runs
                WHERE entrypoint = ? OR entrypoint LIKE ? OR entrypoint LIKE ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (norm, f"%/{script_name}", f"%{script_name}", limit),
            )
            return [dict(row) for row in cursor.fetchall()]

    def rebuild_from_manifests(self, manifests: List[RunManifest]) -> None:
        """Wipe and rebuild the SQLite index from manifests."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM runs")
            conn.commit()
        for mf in manifests:
            self.upsert_run(mf)

    def delete_run(self, run_id: str) -> None:
        """Delete a run from the SQLite index."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.commit()

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get a single run by its exact run ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def sync_with_filesystem(self, qr_dir: Path, prune: bool = True) -> SyncReport:
        """
        Incrementally synchronize SQLite index cache with experiment runs on disk (.qr/runs).
        Detects new runs, updates missing metadata/scores, and prunes deleted runs.
        """
        from qr.scoring import calculate_restorability_score
        from qr.storage.local import RunStorage

        report = SyncReport()
        runs_dir = qr_dir / "runs"
        disk_runs_map: Dict[str, Path] = {}

        if runs_dir.is_dir():
            for child in runs_dir.iterdir():
                if child.is_dir():
                    mf_file = child / "manifest.json"
                    if mf_file.is_file():
                        disk_runs_map[child.name] = mf_file

        report.scanned_disk = len(disk_runs_map)

        with self._get_connection() as conn:
            cursor = conn.execute("SELECT run_id, restorability_score FROM runs")
            db_runs = {row["run_id"]: row["restorability_score"] for row in cursor.fetchall()}

        disk_ids = set(disk_runs_map.keys())
        db_ids = set(db_runs.keys())

        added_ids = sorted(disk_ids - db_ids)
        dangling_ids = sorted(db_ids - disk_ids)
        existing_ids = sorted(disk_ids & db_ids)

        # 1. Process added runs
        for r_id in added_ids:
            mf_path = disk_runs_map[r_id]
            try:
                manifest = RunManifest.from_file(mf_path)
                storage = RunStorage(qr_dir, r_id)
                if manifest.restorability_score is None:
                    try:
                        rep = calculate_restorability_score(manifest, storage.run_dir)
                        manifest.restorability_score = rep.score
                        manifest.restorability_status = rep.status
                        storage.save_manifest(manifest)
                        report.scored += 1
                    except Exception:
                        pass
                self.upsert_run(manifest)
                report.added.append(r_id)
            except Exception:
                pass

        # 2. Process existing runs (check for missing scores or updates)
        for r_id in existing_ids:
            score_in_db = db_runs.get(r_id)
            if score_in_db is None:
                mf_path = disk_runs_map[r_id]
                try:
                    manifest = RunManifest.from_file(mf_path)
                    storage = RunStorage(qr_dir, r_id)
                    if manifest.restorability_score is None:
                        try:
                            rep = calculate_restorability_score(manifest, storage.run_dir)
                            manifest.restorability_score = rep.score
                            manifest.restorability_status = rep.status
                            storage.save_manifest(manifest)
                            report.scored += 1
                        except Exception:
                            pass
                    self.upsert_run(manifest)
                    report.updated.append(r_id)
                except Exception:
                    report.already_indexed += 1
            else:
                report.already_indexed += 1

        # 3. Prune dangling runs
        if prune:
            for r_id in dangling_ids:
                self.delete_run(r_id)
                report.pruned.append(r_id)

        return report


def resolve_runs_directory(source_path: Path) -> Optional[Path]:
    """Find the runs folder within source_path (e.g. .qr/runs, runs, or direct folder)."""
    if not source_path.exists():
        return None
    if (source_path / "runs").is_dir():
        return source_path / "runs"
    if (source_path / ".qr" / "runs").is_dir():
        return source_path / ".qr" / "runs"
    if source_path.is_dir():
        for child in source_path.iterdir():
            if child.is_dir() and (child / "manifest.json").is_file():
                return source_path
    return None


def copy_runs_from_source(source_path: Path, target_qr_dir: Path) -> List[str]:
    """
    Safely copy run folders from an external source directory into target_qr_dir / runs.
    Does not copy or overwrite target project.json or index.sqlite.
    If a run ID already exists:
    - If execution fingerprint & metadata match exactly, it is skipped as a clean duplicate.
    - If executions differ, automatically disambiguates to a new version (e.g. -v2)
      to guarantee ZERO data loss.
    Returns list of newly copied/disambiguated run IDs.
    """
    source_runs_dir = resolve_runs_directory(source_path)
    if not source_runs_dir or not source_runs_dir.is_dir():
        return []

    target_runs_dir = target_qr_dir / "runs"
    target_runs_dir.mkdir(parents=True, exist_ok=True)

    from qr.storage.local import generate_next_version_run_id

    copied_run_ids: List[str] = []
    for item in sorted(source_runs_dir.iterdir()):
        if item.is_dir() and (item / "manifest.json").is_file():
            run_id = item.name
            dest_dir = target_runs_dir / run_id

            if not dest_dir.exists():
                shutil.copytree(str(item), str(dest_dir))
                copied_run_ids.append(run_id)
            else:
                # Target run directory already exists. Inspect both manifests.
                try:
                    src_manifest = RunManifest.from_file(item / "manifest.json")
                    dst_manifest = RunManifest.from_file(dest_dir / "manifest.json")

                    # Check if exact duplicate
                    src_fp = src_manifest.execution_fingerprint
                    dst_fp = dst_manifest.execution_fingerprint
                    src_start = src_manifest.timestamps.started_at if src_manifest.timestamps else None
                    dst_start = dst_manifest.timestamps.started_at if dst_manifest.timestamps else None
                    src_finish = src_manifest.timestamps.finished_at if src_manifest.timestamps else None
                    dst_finish = dst_manifest.timestamps.finished_at if dst_manifest.timestamps else None

                    is_identical = (
                        src_fp == dst_fp
                        and src_start == dst_start
                        and src_finish == dst_finish
                        and src_manifest.status == dst_manifest.status
                    )

                    if is_identical:
                        # Clean de-duplication: exact same run already present
                        continue

                    # Collision detected: Different execution sharing the same run ID!
                    # Auto-disambiguate to prevent data loss:
                    disambiguated_id = generate_next_version_run_id(run_id, target_qr_dir)
                    new_dest_dir = target_runs_dir / disambiguated_id
                    while new_dest_dir.exists():
                        disambiguated_id = generate_next_version_run_id(disambiguated_id, target_qr_dir)
                        new_dest_dir = target_runs_dir / disambiguated_id

                    shutil.copytree(str(item), str(new_dest_dir))

                    # Update manifest in newly copied directory
                    src_manifest.run_id = disambiguated_id
                    sync_note = f"[Imported via qr sync] Originally '{run_id}'. Auto-disambiguated to prevent collision."
                    if src_manifest.notes:
                        src_manifest.notes = f"{sync_note} | {src_manifest.notes}"
                    else:
                        src_manifest.notes = sync_note
                    (new_dest_dir / "manifest.json").write_text(src_manifest.model_dump_json(indent=2), encoding="utf-8")

                    copied_run_ids.append(disambiguated_id)
                except Exception:
                    pass

    return copied_run_ids


def extract_entrypoint(command: List[str]) -> Optional[str]:
    """Identify the executed script path or entrypoint from command tokens."""
    if not command:
        return None
    for i, arg in enumerate(command):
        if arg == "-m" and i + 1 < len(command):
            return command[i + 1]
        if arg.endswith(".py") or arg.endswith(".sh") or arg.endswith(".bash"):
            return arg.replace("\\", "/")
    if len(command) > 1 and command[0] in ("python", "python3", "bash", "sh"):
        if command[1] == "-m" and len(command) > 2:
            return command[2]
        return command[1].replace("\\", "/")
    return None


def compute_execution_fingerprint(
    command: List[str],
    git_commit: Optional[str] = None,
    git_dirty: bool = False,
    git_patch_hash: Optional[str] = None,
    parameters: Optional[Dict[str, Any]] = None,
    datasets: Optional[List[Any]] = None,
) -> str:
    """Deterministic hash of command, code state, parameters, and input datasets."""
    import hashlib
    import json

    ds_signatures = []
    for d in (datasets or []):
        name = getattr(d, "name", str(d))
        fp = getattr(d, "sha256", None) or getattr(d, "fingerprint", None) or ""
        ds_signatures.append((name, fp))
    ds_signatures.sort()

    parts = [
        " ".join(command),
        git_commit or "",
        "dirty" if git_dirty else "clean",
        git_patch_hash or "",
        json.dumps(parameters or {}, sort_keys=True),
        json.dumps(ds_signatures, sort_keys=True),
    ]
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
