"""
SQLite Run Index
================
Maintains a local SQLite cache for fast `qr list` queries and run lookups.
Manifest files remain the source of truth; the index can be fully rebuilt.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from qr.manifest import RunManifest

_INIT_LOCK = threading.Lock()
_SCHEMA_VERSION = 2
# Maps resolved db_path -> (st_dev, st_ino, st_ctime_ns) for initialized non-empty DBs (with st_ino != 0)
_INITIALIZED_DBS: Dict[Path, Tuple[int, int, int]] = {}


def _clear_init_cache() -> None:
    """Clear the process-level schema-init cache (intended for unit tests)."""
    with _INIT_LOCK:
        _INITIALIZED_DBS.clear()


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


def _read_last_metric_timestamp(metrics_path: Path, max_bytes: int = 65536) -> Optional[float]:
    """Read the last valid JSON line containing 'timestamp' via a 64KB tail binary seek."""
    if not metrics_path.is_file():
        return None
    try:
        file_size = metrics_path.stat().st_size
        if file_size == 0:
            return None
        if file_size <= max_bytes:
            lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            with open(metrics_path, "rb") as f:
                f.seek(file_size - max_bytes)
                chunk = f.read(max_bytes).decode("utf-8", errors="replace")
            raw_lines = chunk.splitlines()
            lines = raw_lines[1:] if len(raw_lines) > 1 else raw_lines

        for line in reversed(lines):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("timestamp"), (int, float)):
                    return float(obj["timestamp"])
            except Exception:
                continue
    except Exception:
        pass
    return None


class RunIndex:
    """Manages `.qr/index.sqlite` cache."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._ensure_initialized()

    def _get_connection(self, autocommit_mode: bool = False) -> sqlite3.Connection:
        kwargs: Dict[str, Any] = {"timeout": 30.0}
        if autocommit_mode:
            kwargs["isolation_level"] = None
        conn = sqlite3.connect(str(self.db_path), **kwargs)
        conn.row_factory = sqlite3.Row
        try:
            # busy_timeout is per-connection and must always be applied
            conn.execute("PRAGMA busy_timeout=10000;")
        except Exception:
            pass
        return conn

    @contextlib.contextmanager
    def _connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        """
        Open a connection, manage transaction commit/rollback, and explicitly close on exit.
        When `write=True`, acquires `BEGIN IMMEDIATE` so WAL write contention properly
        respects `busy_timeout` instead of failing immediately on read-to-write upgrade.
        """
        conn = self._get_connection(autocommit_mode=write)
        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            else:
                with conn:
                    yield conn
        finally:
            conn.close()

    def _db_identity(self) -> Optional[Tuple[int, int, int]]:
        try:
            st = self.db_path.stat()
            if st.st_size <= 0 or st.st_ino == 0:
                return None
            return (st.st_dev, st.st_ino, st.st_ctime_ns)
        except OSError:
            return None

    def _ensure_initialized(self) -> None:
        resolved = self.db_path.resolve()
        ident = self._db_identity()
        if ident is not None:
            with _INIT_LOCK:
                if _INITIALIZED_DBS.get(resolved) == ident:
                    return
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Fast-path check PRAGMA user_version before taking a write lock
        conn = self._get_connection(autocommit_mode=True)
        try:
            try:
                ver_row = conn.execute("PRAGMA user_version").fetchone()
                cur_ver = int(ver_row[0]) if ver_row else 0
            except Exception:
                cur_ver = 0

            if cur_ver < _SCHEMA_VERSION:
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                except Exception:
                    pass
                conn.execute("BEGIN IMMEDIATE")
                try:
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
                            restorability_score INTEGER,
                            restorability_status TEXT,
                            pid INTEGER,
                            entrypoint TEXT,
                            fingerprint TEXT,
                            error_reason TEXT,
                            manifest_mtime_ns INTEGER
                        )
                        """
                    )
                    cursor = conn.execute("PRAGMA table_info(runs)")
                    cols = {row["name"] for row in cursor.fetchall()}
                    migrations = [
                        ("tags", "TEXT"),
                        ("restorability_score", "INTEGER"),
                        ("restorability_status", "TEXT"),
                        ("pid", "INTEGER"),
                        ("entrypoint", "TEXT"),
                        ("fingerprint", "TEXT"),
                        ("error_reason", "TEXT"),
                        ("manifest_mtime_ns", "INTEGER"),
                    ]
                    for col_name, col_type in migrations:
                        if col_name not in cols:
                            try:
                                conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_type}")
                            except sqlite3.OperationalError as exc:
                                if "duplicate column name" not in str(exc).lower():
                                    raise

                    # Secondary indexes for fast ordering, duplicate lookup, sister-run lookup, and reconciliation
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_started_at ON runs(started_at DESC)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_fingerprint ON runs(fingerprint)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_entrypoint ON runs(entrypoint, started_at DESC)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs(parent_run_id)")
                    conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
                    conn.execute("COMMIT")
                except BaseException:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
        finally:
            conn.close()

        ident = self._db_identity()
        if ident is not None:
            resolved = self.db_path.resolve()
            with _INIT_LOCK:
                _INITIALIZED_DBS[resolved] = ident

    def _stat_manifest_mtime_ns(self, run_id: str) -> Optional[int]:
        try:
            mf = self.db_path.parent / "runs" / run_id / "manifest.json"
            if mf.is_file():
                return mf.stat().st_mtime_ns
        except OSError:
            pass
        return None

    def _upsert_manifest_on_conn(
        self,
        conn: sqlite3.Connection,
        manifest: RunManifest,
        manifest_mtime_ns: Optional[int] = None,
    ) -> None:
        tags_str = ",".join(manifest.tags) if manifest.tags else ""
        resolved_pid = getattr(manifest, "pid", None) or (manifest.runtime.pid if manifest.runtime else None)
        entrypoint = getattr(manifest, "entrypoint", None) or extract_entrypoint(manifest.command)
        fingerprint = getattr(manifest, "execution_fingerprint", None)
        error_reason = getattr(manifest, "error_reason", None)
        mtime_ns = manifest_mtime_ns if manifest_mtime_ns is not None else self._stat_manifest_mtime_ns(manifest.run_id)

        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, parent_run_id, status, command, started_at, finished_at,
                duration_seconds, exit_code, git_commit, git_branch, git_dirty, tags, cwd,
                restorability_score, restorability_status, pid, entrypoint, fingerprint,
                error_reason, manifest_mtime_ns
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                mtime_ns,
            ),
        )

    def upsert_run(self, manifest: RunManifest, manifest_mtime_ns: Optional[int] = None) -> None:
        """Insert or update a run entry in the index."""
        try:
            with self._connect(write=True) as conn:
                self._upsert_manifest_on_conn(conn, manifest, manifest_mtime_ns=manifest_mtime_ns)
        except sqlite3.OperationalError as exc:
            if "no such" in str(exc).lower():
                with _INIT_LOCK:
                    _INITIALIZED_DBS.pop(self.db_path.resolve(), None)
                self._init_db()
                with self._connect(write=True) as conn:
                    self._upsert_manifest_on_conn(conn, manifest, manifest_mtime_ns=manifest_mtime_ns)
            else:
                raise

    def update_run_pid(self, run_id: str, pid: int) -> None:
        """Update only the recorded child PID for an active run without touching manifest.json."""
        with self._connect(write=True) as conn:
            conn.execute("UPDATE runs SET pid = ? WHERE run_id = ?", (int(pid), run_id))

    def count_runs(self) -> int:
        """Return total number of indexed runs (read-only, no row cap)."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM runs").fetchone()
            return int(row[0]) if row else 0

    def reconcile_active_runs(self, qr_dir: Optional[Path] = None) -> List[str]:
        """
        Auto-reconcile orphaned runs. If a run has status == 'running' on both SQLite
        and manifest.json and ALL recorded PIDs (child + wrapper) are dead, transition
        it to 'interrupted' using a conditional SQLite update to prevent TOCTOU races.
        """
        from datetime import datetime, timezone
        from qr.scoring import calculate_restorability_score
        from qr.storage.local import RunStorage
        from qr.subprocess_runner import is_pid_alive

        target_qr_dir = qr_dir or self.db_path.parent
        reconciled: List[str] = []

        with self._connect() as conn:
            cursor = conn.execute("SELECT run_id, pid FROM runs WHERE status = 'running'")
            running_rows = [dict(r) for r in cursor.fetchall()]

        if not running_rows:
            return reconciled

        to_update: List[Tuple[RunManifest, Optional[int]]] = []
        for row in running_rows:
            run_id = row["run_id"]
            storage = RunStorage(target_qr_dir, run_id)
            if not storage.manifest_path.exists():
                continue

            try:
                manifest = storage.load_manifest()
            except Exception:
                continue

            # TOCTOU guard: skip if manifest already finalized on disk (completed/failed/interrupted)
            if manifest.status != "running":
                continue

            # Collect ALL candidate PIDs (child + wrapper) so a run finalizing in CLI wrapper isn't marked dead
            candidate_pids: List[int] = []
            for cand in (
                row.get("pid"),
                getattr(manifest, "pid", None),
                manifest.runtime.pid if manifest.runtime else None,
            ):
                if cand and int(cand) not in candidate_pids:
                    candidate_pids.append(int(cand))

            pid_file = storage.run_dir / "run.pid"
            if pid_file.exists():
                try:
                    pf_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    if pf_pid not in candidate_pids:
                        candidate_pids.append(pf_pid)
                except Exception:
                    pass

            if any(is_pid_alive(p) for p in candidate_pids):
                continue

            # Re-verify manifest on disk before mutating to minimize TOCTOU window
            try:
                fresh_manifest = storage.load_manifest()
                if fresh_manifest.status != "running":
                    continue
                manifest = fresh_manifest
            except Exception:
                continue

            manifest.status = "interrupted"
            if not manifest.timestamps.finished_at:
                last_ts_num = _read_last_metric_timestamp(storage.metrics_path)
                last_ts = (
                    datetime.fromtimestamp(last_ts_num, tz=timezone.utc).isoformat()
                    if last_ts_num is not None
                    else None
                )
                manifest.timestamps.finished_at = last_ts or datetime.now(timezone.utc).isoformat()

            if manifest.duration_seconds is None and manifest.timestamps.started_at and manifest.timestamps.finished_at:
                try:
                    t0 = datetime.fromisoformat(manifest.timestamps.started_at.replace("Z", "+00:00"))
                    t1 = datetime.fromisoformat(manifest.timestamps.finished_at.replace("Z", "+00:00"))
                    if t0.tzinfo is None:
                        t0 = t0.replace(tzinfo=timezone.utc)
                    if t1.tzinfo is None:
                        t1 = t1.replace(tzinfo=timezone.utc)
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
            mtime_ns = self._stat_manifest_mtime_ns(run_id)
            to_update.append((manifest, mtime_ns))
            reconciled.append(run_id)

        if to_update:
            with self._connect(write=True) as conn:
                for mf, mtime_ns in to_update:
                    conn.execute(
                        """
                        UPDATE runs
                        SET status = ?, finished_at = ?, duration_seconds = ?,
                            restorability_score = ?, restorability_status = ?, manifest_mtime_ns = ?
                        WHERE run_id = ? AND status = 'running'
                        """,
                        (
                            mf.status,
                            mf.timestamps.finished_at,
                            mf.duration_seconds,
                            mf.restorability_score,
                            mf.restorability_status,
                            mtime_ns,
                            mf.run_id,
                        ),
                    )

        return reconciled

    def list_runs(self, limit: int = 50, tag: Optional[str] = None, auto_reconcile: bool = True) -> List[Dict[str, Any]]:
        """Retrieve recent runs ordered by start time desc, optionally filtered by tag."""
        if auto_reconcile:
            try:
                self.reconcile_active_runs()
            except Exception:
                pass

        with self._connect() as conn:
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
        with self._connect() as conn:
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
        with self._connect() as conn:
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

    def has_prior_sister_with_metrics(
        self,
        qr_dir: Path,
        entrypoint: Optional[str],
        exclude_run_id: str,
        limit: int = 20,
    ) -> bool:
        """
        Check whether any recent prior run with the exact same normalized entrypoint
        produced a non-empty `metrics.jsonl` file. Skips generic commands (`-c`, `python`, etc.).
        """
        if not entrypoint:
            return False
        norm = entrypoint.replace("\\", "/").strip()
        if not norm or norm.lower() in {"-c", "python", "python3", "python.exe", "echo", "bash", "sh", "pwsh", "powershell"}:
            return False
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT run_id FROM runs
                WHERE entrypoint = ? AND run_id != ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (norm, exclude_run_id, limit),
            )
            rows = cursor.fetchall()
        runs_dir = qr_dir / "runs"
        for row in rows:
            m_path = runs_dir / row["run_id"] / "metrics.jsonl"
            try:
                if m_path.is_file() and m_path.stat().st_size > 0:
                    return True
            except OSError:
                continue
        return False

    def rebuild_from_manifests(self, manifests: List[RunManifest]) -> None:
        """Wipe and rebuild the SQLite index from manifests in a single transaction."""
        with self._connect(write=True) as conn:
            conn.execute("DELETE FROM runs")
            for mf in manifests:
                self._upsert_manifest_on_conn(conn, mf)

    def delete_run(self, run_id: str) -> None:
        """Delete a run from the SQLite index."""
        with self._connect(write=True) as conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get a single run by its exact run ID."""
        with self._connect() as conn:
            cursor = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def sync_with_filesystem(self, qr_dir: Path, prune: bool = True) -> SyncReport:
        """
        Incrementally synchronize SQLite index cache with experiment runs on disk (.qr/runs)
        in a single SQLite transaction. Tracks `manifest_mtime_ns` to detect external edits.
        """
        from qr.scoring import calculate_restorability_score
        from qr.storage.local import RunStorage, is_safe_run_id

        report = SyncReport()
        runs_dir = qr_dir / "runs"
        disk_runs_map: Dict[str, Path] = {}

        if runs_dir.is_dir():
            for child in runs_dir.iterdir():
                if child.is_dir() and is_safe_run_id(child.name):
                    mf_file = child / "manifest.json"
                    if mf_file.is_file():
                        disk_runs_map[child.name] = mf_file

        report.scanned_disk = len(disk_runs_map)

        with self._connect() as conn:
            cursor = conn.execute("SELECT run_id, restorability_score, manifest_mtime_ns FROM runs")
            db_runs = {
                row["run_id"]: (row["restorability_score"], row["manifest_mtime_ns"])
                for row in cursor.fetchall()
            }

        disk_ids = set(disk_runs_map.keys())
        db_ids = set(db_runs.keys())

        added_ids = sorted(disk_ids - db_ids)
        dangling_ids = sorted(db_ids - disk_ids)
        existing_ids = sorted(disk_ids & db_ids)

        pending_upserts: List[Tuple[RunManifest, Optional[int]]] = []
        pending_deletes: List[str] = []

        # 1. Process added runs
        for r_id in added_ids:
            mf_path = disk_runs_map[r_id]
            try:
                manifest = RunManifest.from_file(mf_path)
                if not is_safe_run_id(manifest.run_id):
                    continue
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
                # Always stat AFTER any potential save_manifest() so mtime_ns stays idempotent
                mtime_ns = mf_path.stat().st_mtime_ns if mf_path.is_file() else None
                pending_upserts.append((manifest, mtime_ns))
                report.added.append(r_id)
            except Exception:
                pass

        # 2. Process existing runs (check for missing scores or disk manifest updates)
        for r_id in existing_ids:
            score_in_db, mtime_in_db = db_runs[r_id]
            mf_path = disk_runs_map[r_id]
            try:
                disk_mtime_ns = mf_path.stat().st_mtime_ns
            except OSError:
                report.already_indexed += 1
                continue

            needs_update = score_in_db is None or (
                mtime_in_db is not None and disk_mtime_ns != mtime_in_db
            )
            if needs_update:
                try:
                    manifest = RunManifest.from_file(mf_path)
                    if not is_safe_run_id(manifest.run_id):
                        report.already_indexed += 1
                        continue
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
                    fresh_mtime_ns = mf_path.stat().st_mtime_ns if mf_path.is_file() else disk_mtime_ns
                    pending_upserts.append((manifest, fresh_mtime_ns))
                    report.updated.append(r_id)
                except Exception:
                    report.already_indexed += 1
            else:
                # Backfill NULL manifest_mtime_ns quietly without counting as an external update
                if mtime_in_db is None:
                    try:
                        manifest = RunManifest.from_file(mf_path)
                        pending_upserts.append((manifest, disk_mtime_ns))
                    except Exception:
                        pass
                report.already_indexed += 1

        # 3. Prune dangling runs
        if prune and dangling_ids:
            pending_deletes.extend(dangling_ids)
            report.pruned.extend(dangling_ids)

        # Commit all mutations in a single SQLite transaction
        if pending_upserts or pending_deletes:
            with self._connect(write=True) as conn:
                for mf, mtime_ns in pending_upserts:
                    self._upsert_manifest_on_conn(conn, mf, manifest_mtime_ns=mtime_ns)
                for r_id in pending_deletes:
                    conn.execute("DELETE FROM runs WHERE run_id = ?", (r_id,))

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
                try:
                    src_manifest = RunManifest.from_file(item / "manifest.json")
                    dst_manifest = RunManifest.from_file(dest_dir / "manifest.json")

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
                        continue

                    disambiguated_id = generate_next_version_run_id(run_id, target_qr_dir)
                    new_dest_dir = target_runs_dir / disambiguated_id
                    while new_dest_dir.exists():
                        disambiguated_id = generate_next_version_run_id(disambiguated_id, target_qr_dir)
                        new_dest_dir = target_runs_dir / disambiguated_id

                    shutil.copytree(str(item), str(new_dest_dir))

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
