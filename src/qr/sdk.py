"""
Tiny Python SDK
===============
Provides semantic logging, artifact registration, dataset declarations, and
in-process experiment tracking for Python scripts.

Can be run via:
1. CLI wrapper: `qr run -- python train.py`
2. In-code activation: Call `qr.init()` or `qr.activate()` at the start of `train.py`.
3. Context manager: `with qr.run(...) as r:` for GridSearch / multi-run loops.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, IO, List, Optional, Tuple, Union

ENV_RUN_ID = "QR_RUN_ID"
ENV_RUN_DIR = "QR_RUN_DIR"

# Global session state
_SDK_LOCK = threading.RLock()
_PROCESS_START_PERF = time.perf_counter()
_PROCESS_START_ISO = datetime.now(timezone.utc).isoformat()
_HAS_PREVIOUSLY_FINALIZED: bool = False
_METRIC_FH: Optional[Tuple[Path, IO[str]]] = None


def _close_metric_handle(target_dir: Optional[Path] = None) -> None:
    """Close persistent metrics.jsonl file handle (optionally scoped to a specific run_dir)."""
    global _METRIC_FH
    with _SDK_LOCK:
        if _METRIC_FH is None:
            return
        fh_path, fh = _METRIC_FH
        if target_dir is not None and fh_path.parent != target_dir:
            return
        try:
            fh.flush()
        except Exception:
            pass
        try:
            fh.close()
        except Exception:
            pass
        _METRIC_FH = None


atexit.register(_close_metric_handle)

_BUFFERED_METRICS: List[Dict[str, Any]] = []
_BUFFERED_ARTIFACTS: List[Dict[str, Any]] = []
_BUFFERED_DATASETS: List[Dict[str, Any]] = []
_BUFFERED_NOTES: List[Dict[str, Any]] = []
_BUFFERED_PARAMS: Dict[str, Any] = {}
_BUFFERED_CONFUSION_MATRIX: Optional[Dict[str, Any]] = None
_BUFFERED_CLASSIFICATION_REPORT: Optional[Dict[str, Any]] = None
_BUFFERED_TABLES: List[Dict[str, Any]] = []

_ACTIVE_RUN_ID: Optional[str] = None
_ACTIVE_RUN_STORAGE: Optional[Any] = None
_ACTIVE_RUN_DIR: Optional[Path] = None
_ACTIVE_MANIFEST: Optional[Any] = None
_ACTIVE_TELEMETRY: Optional[Any] = None
_ACTIVE_INSPECTOR: Optional[Any] = None
_MANAGED_BY_CLI: bool = False
_ATEXIT_REGISTERED: bool = False
_IS_FINALIZED: bool = False
_LAST_FSYNC_TIME: float = 0.0


class _RunState:
    """Tracks state of an individual active run (used for stack-based nesting)."""

    def __init__(
        self,
        run_id: str,
        run_dir: Path,
        storage: Any,
        manifest: Any,
        start_perf: float,
        start_iso: str,
        telemetry_monitor: Optional[Any] = None,
        live_inspector: Optional[Any] = None,
    ):
        self.run_id = run_id
        self.run_dir = run_dir
        self.storage = storage
        self.manifest = manifest
        self.start_perf = start_perf
        self.start_iso = start_iso
        self.telemetry_monitor = telemetry_monitor
        self.live_inspector = live_inspector
        self.is_finalized = False


_RUN_STACK: List[_RunState] = []

_ORIGINAL_EXCEPHOOK = sys.excepthook
_ORIGINAL_STDOUT = sys.stdout
_ORIGINAL_STDERR = sys.stderr


class _TeeStream:
    """Tee a stream to both its original destination and a log file, optionally feeding a live line callback."""

    def __init__(
        self,
        original: Any,
        file_path: Path,
        stream_name: Optional[str] = None,
        on_line: Optional[Any] = None,
    ):
        self._original = original
        self._file = open(file_path, "a", encoding="utf-8", errors="replace")
        self._stream_name = stream_name
        self._on_line = on_line
        self._line_buf = ""

    def _emit_lines(self, data: str) -> None:
        if not self._on_line or not self._stream_name or not data:
            return
        try:
            text = self._line_buf + str(data)
            parts = text.split("\n")
            self._line_buf = parts[-1][-65536:]
            for line in parts[:-1]:
                self._on_line(self._stream_name, line.rstrip("\r"))
        except Exception:
            pass

    def write(self, data: str):
        try:
            self._original.write(data)
        except Exception:
            pass
        try:
            self._file.write(data)
            self._file.flush()
        except Exception:
            pass
        self._emit_lines(data)

    def flush(self):
        try:
            self._original.flush()
        except Exception:
            pass
        try:
            self._file.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return getattr(self._original, "isatty", lambda: False)()

    def close(self):
        if self._on_line and self._stream_name and self._line_buf:
            try:
                self._on_line(self._stream_name, self._line_buf.rstrip("\r"))
            except Exception:
                pass
            self._line_buf = ""
        try:
            self._file.close()
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


class _StreamStack:
    """Maintains a stack of tee streams for nested run contexts."""

    def __init__(self):
        self._stack: List[tuple] = []

    def push(self, stdout_path: Path, stderr_path: Path, on_line: Optional[Any] = None) -> bool:
        stdout_tee: Optional[_TeeStream] = None
        stderr_tee: Optional[_TeeStream] = None
        try:
            orig_stdout, orig_stderr = sys.stdout, sys.stderr
            stdout_tee = _TeeStream(orig_stdout, stdout_path, stream_name="stdout.log", on_line=on_line)
            stderr_tee = _TeeStream(orig_stderr, stderr_path, stream_name="stderr.log", on_line=on_line)
            self._stack.append((orig_stdout, orig_stderr, stdout_tee, stderr_tee))
            sys.stdout = stdout_tee
            sys.stderr = stderr_tee
            return True
        except Exception:
            if stdout_tee is not None:
                stdout_tee.close()
            if stderr_tee is not None:
                stderr_tee.close()
            return False

    def pop(self):
        if not self._stack:
            return
        orig_stdout, orig_stderr, stdout_tee, stderr_tee = self._stack.pop()
        stdout_tee.close()
        stderr_tee.close()
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr


_STREAM_STACK = _StreamStack()
_TEE_STDOUT: Optional[_TeeStream] = None
_TEE_STDERR: Optional[_TeeStream] = None


def _restore_streams():
    global _TEE_STDOUT, _TEE_STDERR
    if _TEE_STDOUT:
        sys.stdout = _TEE_STDOUT._original
        _TEE_STDOUT.close()
        _TEE_STDOUT = None
    if _TEE_STDERR:
        sys.stderr = _TEE_STDERR._original
        _TEE_STDERR.close()
        _TEE_STDERR = None


def is_main_process() -> bool:
    """
    Check whether the current process is the primary rank in distributed execution.
    Supports PyTorch DDP / torchrun (RANK, LOCAL_RANK), SLURM (SLURM_PROCID),
    Horovod, DeepSpeed, and Accelerate.
    Returns True if primary rank (rank 0) or non-distributed execution.
    """
    for var in ("RANK", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None and str(val).strip() != "0":
            return False
    slurm_procid = os.environ.get("SLURM_PROCID")
    if slurm_procid is not None and str(slurm_procid).strip() != "0":
        return False
    return True


def _get_run_dir() -> Optional[Path]:
    """Get active run directory from run stack, environment, or in-process session."""
    if _RUN_STACK:
        return _RUN_STACK[-1].run_dir
    run_dir_str = os.environ.get(ENV_RUN_DIR)
    if run_dir_str:
        p = Path(run_dir_str)
        if p.exists():
            return p
    if _ACTIVE_RUN_DIR and _ACTIVE_RUN_DIR.exists():
        return _ACTIVE_RUN_DIR
    return None


def _get_run_id() -> Optional[str]:
    """Get active run ID."""
    if _RUN_STACK:
        return _RUN_STACK[-1].run_id
    return os.environ.get(ENV_RUN_ID) or _ACTIVE_RUN_ID


def _calculate_file_checksum(file_path: Path) -> Optional[str]:
    """Calculate SHA256 of file using 1MB streaming chunks."""
    try:
        if file_path.is_file():
            hasher = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
    except Exception:
        pass
    return None


_HASH_CACHE_MIN_BYTES = 1024 * 1024  # 1 MB threshold avoids Windows NTFS ~15.6ms mtime staleness on small files


def _resolve_hash_cache_file(target: Path) -> Path:
    """Use `.qr/hash_cache.json` ONLY if `.qr/` already exists; never create a stray `.qr/` dir."""
    from qr.cache import get_user_cache_dir

    try:
        search_start = target if target.is_dir() else target.parent
        for parent in [search_start, *search_start.parents]:
            qr_dir = parent / ".qr"
            if qr_dir.is_dir():
                return qr_dir / "hash_cache.json"
        cwd_qr = Path.cwd() / ".qr"
        if cwd_qr.is_dir():
            return cwd_qr / "hash_cache.json"
    except Exception:
        pass
    return get_user_cache_dir() / "hash_cache.json"


def calculate_path_fingerprint(target: Path) -> Optional[str]:
    """
    Calculate deterministic SHA256 fingerprint for a file or directory.
    Uses 1MB streaming chunks with NTFS-safe `(path, size, mtime_ns)` caching for
    targets >= 1 MB (bypassable via QR_NO_CACHE=1).
    """
    from qr.cache import is_cache_disabled, read_json_cache, write_json_cache_atomic

    try:
        p = Path(target)
        if not p.exists():
            return None
        resolved_str = str(p.resolve())
        cache_enabled = not is_cache_disabled()

        if p.is_file():
            st = p.stat()
            cache_key: Optional[str] = None
            cache_file: Optional[Path] = None
            if cache_enabled and st.st_size >= _HASH_CACHE_MIN_BYTES:
                cache_key = f"file|{resolved_str}|{st.st_size}|{st.st_mtime_ns}"
                cache_file = _resolve_hash_cache_file(p)
                cached = read_json_cache(cache_file)
                if cached and isinstance(cached.get(cache_key), str):
                    return cached[cache_key]

            hasher = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = f"sha256:{hasher.hexdigest()}"

            if cache_key and cache_file:
                # Re-stat after hashing to avoid caching a file mutated mid-read
                st_after = p.stat()
                if st_after.st_size == st.st_size and st_after.st_mtime_ns == st.st_mtime_ns:
                    cached = read_json_cache(cache_file) or {}
                    if len(cached) >= 256 and cache_key not in cached:
                        cached.pop(next(iter(cached)), None)
                    cached[cache_key] = digest
                    write_json_cache_atomic(cache_file, cached)
            return digest

        elif p.is_dir():
            files = sorted([item for item in p.rglob("*") if item.is_file()])
            if len(files) > 1000:
                hasher = hashlib.sha256()
                for f in files[:1000]:
                    rel = str(f.relative_to(p)).replace("\\", "/")
                    hasher.update(f"{rel}:{f.stat().st_size}".encode("utf-8"))
                return f"sha256:{hasher.hexdigest()}"

            total_size = 0
            meta_parts: List[str] = []
            for f in files:
                rel = str(f.relative_to(p)).replace("\\", "/")
                st = f.stat()
                total_size += st.st_size
                meta_parts.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")

            cache_key = None
            cache_file = None
            if cache_enabled and total_size >= _HASH_CACHE_MIN_BYTES:
                meta_sig = hashlib.sha256("\n".join(meta_parts).encode("utf-8")).hexdigest()[:24]
                cache_key = f"dir|{resolved_str}|{total_size}|{meta_sig}"
                cache_file = _resolve_hash_cache_file(p)
                cached = read_json_cache(cache_file)
                if cached and isinstance(cached.get(cache_key), str):
                    return cached[cache_key]

            hasher = hashlib.sha256()
            for f in files:
                rel = str(f.relative_to(p)).replace("\\", "/")
                hasher.update(rel.encode("utf-8"))
                with open(f, "rb") as fp:
                    for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                        hasher.update(chunk)
            digest = f"sha256:{hasher.hexdigest()}"

            if cache_key and cache_file:
                # Re-stat directory entries after hashing to avoid caching concurrent mutations
                after_parts: List[str] = []
                after_size = 0
                for f in files:
                    rel = str(f.relative_to(p)).replace("\\", "/")
                    st_a = f.stat()
                    after_size += st_a.st_size
                    after_parts.append(f"{rel}:{st_a.st_size}:{st_a.st_mtime_ns}")
                if after_size == total_size and after_parts == meta_parts:
                    cached = read_json_cache(cache_file) or {}
                    if len(cached) >= 256 and cache_key not in cached:
                        cached.pop(next(iter(cached)), None)
                    cached[cache_key] = digest
                    write_json_cache_atomic(cache_file, cached)
            return digest
    except Exception:
        pass
    return None


def _resolve_dataset_path(uri: str) -> Optional[Path]:
    """Resolve a URI or local path string to an existing Path if possible."""
    clean_uri = uri
    if clean_uri.startswith("file:///"):
        clean_uri = clean_uri[8:]
    elif clean_uri.startswith("file://"):
        clean_uri = clean_uri[7:]
    
    p = Path(clean_uri)
    if p.exists():
        return p
    try:
        from qr.project import find_project_root
        proj = find_project_root(Path.cwd())
        if proj:
            cand = proj / clean_uri
            if cand.exists():
                return cand
    except Exception:
        pass
    return None


def _inspect_dataset_samples_and_preview(
    path_or_uri: Optional[str],
    explicit_samples: Optional[int] = None,
    explicit_preview: Optional[Any] = None,
) -> tuple[Optional[int], Optional[Any]]:
    """Inspect a dataset file to detect sample count and extract preview rows."""
    samples = explicit_samples
    preview = explicit_preview

    # If user provided preview as a DataFrame or object with head/to_dict
    if preview is not None:
        try:
            if hasattr(preview, "to_dict"):
                preview = preview.head(5).to_dict(orient="records") if hasattr(preview, "head") else preview.to_dict()
            elif hasattr(preview, "__iter__") and not isinstance(preview, (str, bytes, dict)):
                preview = list(preview)[:5]
        except Exception:
            pass

    resolved_p = _resolve_dataset_path(path_or_uri) if path_or_uri else None
    if not resolved_p or not resolved_p.exists() or not resolved_p.is_file():
        return samples, preview

    try:
        suffix = resolved_p.suffix.lower()
        file_size = resolved_p.stat().st_size

        # 1. Preview extraction if not provided
        if preview is None and file_size > 0:
            if suffix in (".csv", ".tsv"):
                import csv
                sep = "\t" if suffix == ".tsv" else ","
                rows = []
                with open(resolved_p, "r", encoding="utf-8", errors="ignore") as f:
                    reader = csv.DictReader(f, delimiter=sep)
                    for i, r in enumerate(reader):
                        if i >= 5:
                            break
                        clean_r = {k: (v[:80] if isinstance(v, str) and len(v) > 80 else v) for k, v in r.items()}
                        rows.append(clean_r)
                if rows:
                    preview = rows
            elif suffix == ".jsonl":
                rows = []
                with open(resolved_p, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i >= 5:
                            break
                        line = line.strip()
                        if line:
                            try:
                                rows.append(json.loads(line))
                            except Exception:
                                rows.append({"text": line[:100]})
                if rows:
                    preview = rows
            elif suffix == ".json":
                if file_size < 1_000_000:
                    with open(resolved_p, "r", encoding="utf-8", errors="ignore") as f:
                        jdata = json.load(f)
                        if isinstance(jdata, list):
                            preview = jdata[:5]
                        elif isinstance(jdata, dict):
                            preview = [{k: v for i, (k, v) in enumerate(jdata.items()) if i < 10}]

        # 2. Sample count detection if not provided
        if samples is None and file_size > 0:
            if suffix in (".csv", ".tsv") and file_size < 100_000_000:
                count = 0
                with open(resolved_p, "rb") as f:
                    for _ in f:
                        count += 1
                samples = max(0, count - 1)
            elif suffix == ".jsonl" and file_size < 100_000_000:
                count = 0
                with open(resolved_p, "rb") as f:
                    for _ in f:
                        count += 1
                samples = count
            elif suffix == ".json" and file_size < 5_000_000:
                with open(resolved_p, "r", encoding="utf-8", errors="ignore") as f:
                    jdata = json.load(f)
                    if isinstance(jdata, list):
                        samples = len(jdata)
    except Exception:
        pass

    return samples, preview


TAG_FLAG_KEYS = {"tag", "tags", "run_tag", "run-tag", "runtags", "run_tags", "t"}


def canonical_param_key(k: str) -> str:
    """Normalize parameter key: strip leading dashes and convert hyphens to underscores."""
    clean = k.lstrip("-")
    return clean.replace("-", "_")


def _normalize_tags(raw_tag: Any, raw_tags: Any = None) -> List[str]:
    """Helper to parse tags from single string, list of strings, or comma-delimited strings."""
    combined: List[str] = []
    for item in (raw_tag, raw_tags):
        if item is None:
            continue
        if isinstance(item, str):
            for part in item.split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in combined:
                    combined.append(cleaned)
        elif isinstance(item, (list, tuple, set)):
            for sub in item:
                for part in str(sub).split(","):
                    cleaned = part.strip()
                    if cleaned and cleaned not in combined:
                        combined.append(cleaned)
    return combined


def log_metric(
    metrics: Union[str, Dict[str, Any], None] = None,
    val_or_step: Optional[Any] = None,
    step: Optional[Union[int, float]] = None,
    epoch: Optional[Union[int, float]] = None,
    sync: Optional[bool] = None,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    main: Optional[Union[str, List[str]]] = None,
    value: Optional[Any] = None,
    **kwargs: Any,
) -> None:
    """
    Append structured training/evaluation metrics to `metrics.jsonl`.
    Flushes to OS buffer immediately for real-time Web UI streaming.
    Applies adaptive fsync rate-limiting (fsyncs on epoch milestones, explicit sync=True,
    or at most once per second) to eliminate disk I/O bottlenecks in tight training loops.

    Args:
        metrics: Dictionary of numerical metric key-values OR metric key string.
        val_or_step: Metric value (if metrics is str) or step (if metrics is dict).
        step: Optional batch / iteration step index.
        epoch: Optional epoch index (displayed 1-based in UI).
        sync: Optional explicit fsync to disk.
        tag: Optional stage tag ('train', 'val', 'test', etc.).
        phase: Alias for tag.
        split: Alias for tag.
        main: Key name or list of key names to highlight as primary metrics in UI charts.
        value: Explicit metric value (if metrics is str).
    """
    if not is_main_process():
        return

    global _LAST_FSYNC_TIME

    metric_dict: Dict[str, Any] = {}
    actual_step = step
    actual_epoch = epoch

    if isinstance(metrics, dict):
        metric_dict.update(metrics)
        if actual_step is None and isinstance(val_or_step, (int, float)):
            actual_step = val_or_step
    elif isinstance(metrics, str):
        if value is not None:
            metric_dict[metrics] = value
            if actual_step is None and isinstance(val_or_step, (int, float)):
                actual_step = val_or_step
        else:
            metric_dict[metrics] = val_or_step
    elif metrics is None and kwargs:
        pass
    elif metrics is not None:
        metric_dict[str(metrics)] = val_or_step

    if kwargs:
        metric_dict.update(kwargs)

    stage_tag = tag or phase or split
    if not stage_tag:
        for k in ("tag", "phase", "split", "stage"):
            if k in metric_dict:
                stage_tag = metric_dict.pop(k)
                break

    if main is None and "main" in metric_dict:
        main = metric_dict.pop("main")

    payload: Dict[str, Any] = {"timestamp": time.time()}
    if actual_step is not None:
        payload["step"] = _to_serializable(actual_step)
    if actual_epoch is not None:
        payload["epoch"] = _to_serializable(actual_epoch)

    if stage_tag:
        payload["tag"] = str(stage_tag).strip()

    if main is not None:
        if isinstance(main, str):
            payload["main"] = [main.strip()]
        elif isinstance(main, (list, tuple, set)):
            payload["main"] = [str(m).strip() for m in main if str(m).strip()]

    payload.update(_to_serializable(metric_dict))

    run_dir = _get_run_dir()
    if run_dir:
        global _METRIC_FH
        metrics_path = run_dir / "metrics.jsonl"
        try:
            line = json.dumps(payload) + "\n"
            with _SDK_LOCK:
                if _METRIC_FH is not None and (
                    _METRIC_FH[0] != metrics_path
                    or _METRIC_FH[1].closed
                    or not metrics_path.exists()
                ):
                    _close_metric_handle()
                if _METRIC_FH is None:
                    metrics_path.parent.mkdir(parents=True, exist_ok=True)
                    _METRIC_FH = (metrics_path, open(metrics_path, "a", encoding="utf-8"))
                f = _METRIC_FH[1]
                f.write(line)
                f.flush()
                now = time.time()
                should_fsync = (
                    sync is True
                    or (sync is None and actual_epoch is not None)
                    or (sync is None and (now - _LAST_FSYNC_TIME >= 1.0))
                )
                if should_fsync:
                    try:
                        os.fsync(f.fileno())
                        _LAST_FSYNC_TIME = now
                    except OSError:
                        pass
        except Exception:
            _close_metric_handle()
    else:
        with _SDK_LOCK:
            _BUFFERED_METRICS.append(payload)


# Primary and backward-compatible aliases
metric_log = log_metric
metric = log_metric


def log_model_summary(
    model_stats: Dict[str, Any],
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """
    Log static model architecture parameters (e.g. parameter counts, layer sizes)
    to a dedicated model_summary.json file, preventing distortion of training loss curves.
    """
    if not is_main_process():
        return
    stage_tag = tag or phase or split or kwargs.get("stage")
    data = _to_serializable(dict(model_stats))
    if stage_tag:
        data["tag"] = str(stage_tag).strip()
    run_dir = _get_run_dir()
    if run_dir:
        summary_path = run_dir / "model_summary.json"
        try:
            summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass


# Backward-compatible aliases
model_summary = log_model_summary
model_stats = log_model_summary


def log_config(
    parameters: Union[str, Dict[str, Any], None] = None,
    value: Any = None,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """
    Log hyperparameters and configuration parameters.
    Atomically updates manifest.json and writes config.json immediately.
    """
    if not is_main_process():
        return

    global _BUFFERED_PARAMS
    active_manifest = None
    active_storage = None
    if _RUN_STACK:
        active_manifest = _RUN_STACK[-1].manifest
        active_storage = _RUN_STACK[-1].storage
    elif _ACTIVE_MANIFEST:
        active_manifest = _ACTIVE_MANIFEST
        active_storage = _ACTIVE_RUN_STORAGE
    else:
        # Check if executing under qr run CLI wrapper
        cli_run_dir = os.environ.get(ENV_RUN_DIR)
        if cli_run_dir:
            try:
                target = Path(cli_run_dir)
                mf_path = target / "manifest.json"
                if mf_path.exists():
                    from qr.manifest import RunManifest
                    from qr.storage.local import RunStorage
                    from qr.project import find_project_root, get_qr_dir
                    active_manifest = RunManifest.from_file(mf_path)
                    proj_root = find_project_root(target) or Path.cwd()
                    q_dir = get_qr_dir(proj_root)
                    active_storage = RunStorage(q_dir, active_manifest.run_id)
            except Exception:
                pass

    param_dict: Dict[str, Any] = {}
    if isinstance(parameters, dict):
        param_dict.update(parameters)
        if value is not None and not tag and isinstance(value, str):
            tag = value
    elif isinstance(parameters, str):
        param_dict[parameters] = value
    elif parameters is None and kwargs:
        pass
    if kwargs:
        param_dict.update(kwargs)

    stage_tag = tag or phase or split
    if not stage_tag:
        for k in ("tag", "phase", "split", "stage"):
            if k in param_dict:
                stage_tag = param_dict.pop(k)
                break

    param_dict = _to_serializable(param_dict)
    with _SDK_LOCK:
        _BUFFERED_PARAMS.update(param_dict)

    if active_manifest:
        overrides = active_manifest.inputs.parameter_overrides or {}
        sources_map = overrides.get("_sources", {}) if isinstance(overrides, dict) else {}
        for pk, pv in param_dict.items():
            canon_pk = canonical_param_key(pk)
            # If explicitly provided on CLI, keep CLI value and mark override
            if sources_map.get(canon_pk) == "cli" and canon_pk in active_manifest.inputs.parameters:
                cli_val = active_manifest.inputs.parameters[canon_pk]
                if str(cli_val) != str(pv):
                    if not isinstance(active_manifest.inputs.parameter_overrides, dict):
                        active_manifest.inputs.parameter_overrides = {}
                    active_manifest.inputs.parameter_overrides[canon_pk] = {
                        "cli_value": cli_val,
                        "code_value": pv,
                    }
            else:
                active_manifest.inputs.parameters[canon_pk] = pv

        if stage_tag and str(stage_tag).strip() not in active_manifest.tags:
            active_manifest.tags.append(str(stage_tag).strip())
        if active_storage:
            try:
                active_storage.save_manifest(active_manifest)
                config_path = active_storage.run_dir / "config.json"
                config_path.write_text(json.dumps(active_manifest.inputs.parameters, indent=2), encoding="utf-8")
            except Exception:
                pass


# Backward-compatible aliases
config_log = log_config
params = log_config
config = log_config


def log_artifact(
    path: str,
    kind: Optional[str] = "generic",
    metadata: Optional[Dict[str, Any]] = None,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """
    Register an output artifact reference (model checkpoint, eval report, plot, etc.).
    Records path, size, checksum, and optional tag.
    Immediately persists to manifest.json and artifacts.json on disk.
    """
    if not is_main_process():
        return

    stage_tag = tag or phase or split or kwargs.get("stage")
    file_path = Path(path)
    size_bytes = file_path.stat().st_size if file_path.is_file() else None
    checksum = _calculate_file_checksum(file_path)

    record: Dict[str, Any] = {
        "path": str(path),
        "kind": kind or "generic",
        "size_bytes": size_bytes,
        "checksum": checksum,
        "metadata": _to_serializable(metadata or {}),
    }
    if stage_tag:
        record["tag"] = str(stage_tag).strip()

    run_dir = _get_run_dir()
    if run_dir:
        artifacts_path = run_dir / "artifacts.json"
        artifacts_list = []
        if artifacts_path.exists():
            try:
                artifacts_list = json.loads(artifacts_path.read_text(encoding="utf-8"))
            except Exception:
                artifacts_list = []
        artifacts_list.append(record)
        try:
            artifacts_path.write_text(json.dumps(artifacts_list, indent=2), encoding="utf-8")
        except Exception:
            pass
    else:
        _BUFFERED_ARTIFACTS.append(record)


# Backward-compatible aliases
artifact = log_artifact
artifact_log = log_artifact


def log_dataset(
    name: Optional[Union[str, Dict[str, Any]]] = None,
    uri: Optional[str] = None,
    version: Optional[str] = None,
    fingerprint: Optional[str] = None,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    samples: Optional[int] = None,
    preview: Optional[Any] = None,
    **kwargs: Any,
) -> None:
    """
    Declare an input dataset reference, version, fingerprint, sample count, and preview.
    Automatically calculates SHA256 fingerprint for local files or directories
    if fingerprint is not explicitly provided.
    Inspects tabular files (CSV, JSONL) for sample counts and preview rows.
    Immediately updates manifest.json and inputs_datasets.json on disk.
    """
    if not is_main_process():
        return

    stage_tag = tag or phase or split or kwargs.get("stage")
    explicit_samples = samples if samples is not None else (
        kwargs.get("num_samples") or kwargs.get("size") or kwargs.get("count")
    )
    explicit_preview = preview if preview is not None else (
        kwargs.get("sample") or kwargs.get("data_sample")
    )

    if isinstance(name, dict):
        d_name = name.get("name")
        d_uri = name.get("uri", name.get("path", ""))
        d_version = name.get("version", version)
        d_fp = name.get("fingerprint", fingerprint)
        if explicit_samples is None:
            explicit_samples = name.get("samples") or name.get("num_samples") or name.get("size") or name.get("count")
        if explicit_preview is None:
            explicit_preview = name.get("preview") or name.get("sample")
        if not stage_tag:
            stage_tag = name.get("tag") or name.get("phase") or name.get("split") or name.get("stage")
    else:
        d_name = str(name) if name is not None else kwargs.get("name")
        d_uri = str(uri) if uri is not None else kwargs.get("path", "")
        d_version = version or kwargs.get("version")
        d_fp = fingerprint or kwargs.get("fingerprint")

    # If user provided a dataset object in kwargs, e.g. qr.dataset(data=my_df, tag="train")
    data_obj = kwargs.get("data") or kwargs.get("dataset")
    if explicit_samples is None and data_obj is not None and hasattr(data_obj, "__len__"):
        try:
            explicit_samples = len(data_obj)
        except Exception:
            pass
    if explicit_preview is None and data_obj is not None:
        explicit_preview = data_obj

    if not d_name:
        if stage_tag:
            d_name = f"{stage_tag}_dataset"
        elif d_uri:
            d_name = Path(d_uri).stem or "dataset"
        else:
            d_name = "dataset"

    # Inspect file for sample count & preview snippet if needed
    det_samples, det_preview = _inspect_dataset_samples_and_preview(d_uri, explicit_samples, explicit_preview)

    fp = d_fp
    if fp and not fp.startswith("sha256:") and len(fp) == 64:
        fp = f"sha256:{fp}"

    if not fp:
        resolved_p = _resolve_dataset_path(d_uri)
        if resolved_p:
            fp = calculate_path_fingerprint(resolved_p)

    record: Dict[str, Any] = {
        "name": d_name,
        "uri": str(d_uri),
        "version": d_version,
        "fingerprint": fp,
    }
    if stage_tag:
        record["tag"] = str(stage_tag).strip()
    if det_samples is not None:
        try:
            record["samples"] = int(det_samples)
        except Exception:
            pass
    if det_preview is not None:
        record["preview"] = _to_serializable(det_preview)

    run_dir = _get_run_dir()
    if run_dir:
        datasets_path = run_dir / "inputs_datasets.json"
        datasets_list = []
        if datasets_path.exists():
            try:
                datasets_list = json.loads(datasets_path.read_text(encoding="utf-8"))
            except Exception:
                datasets_list = []
        datasets_list.append(record)
        try:
            datasets_path.write_text(json.dumps(datasets_list, indent=2), encoding="utf-8")
        except Exception:
            pass

        active_manifest = None
        active_storage = None
        if _RUN_STACK:
            active_manifest = _RUN_STACK[-1].manifest
            active_storage = _RUN_STACK[-1].storage
        elif _ACTIVE_MANIFEST:
            active_manifest = _ACTIVE_MANIFEST
            active_storage = _ACTIVE_RUN_STORAGE

        if active_manifest and active_storage:
            try:
                from qr.manifest import DatasetInput
                ds_item = DatasetInput(**record)
                replaced = False
                for i, existing in enumerate(active_manifest.inputs.datasets):
                    if existing.name == ds_item.name:
                        active_manifest.inputs.datasets[i] = ds_item
                        replaced = True
                        break
                if not replaced:
                    active_manifest.inputs.datasets.append(ds_item)
                active_storage.save_manifest(active_manifest)
            except Exception:
                pass
    else:
        _BUFFERED_DATASETS.append(record)


# Primary and backward-compatible aliases
input_dataset = log_dataset
dataset_log = log_dataset
data_log = log_dataset
dataset = log_dataset


def log_note(
    text: str,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Append an annotation to notes.jsonl with immediate flush and fsync."""
    if not is_main_process():
        return
    stage_tag = tag or phase or split or kwargs.get("stage")
    payload: Dict[str, Any] = {"timestamp": time.time(), "text": str(text)}
    if stage_tag:
        payload["tag"] = str(stage_tag).strip()
    run_dir = _get_run_dir()
    if run_dir:
        notes_path = run_dir / "notes.jsonl"
        try:
            with open(notes_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        except Exception:
            pass
    else:
        _BUFFERED_NOTES.append(payload)


# Backward-compatible alias
note = log_note
note_log = log_note


def _to_serializable(val: Any, _seen: Optional[set] = None, _depth: int = 0) -> Any:
    """Recursively convert NumPy/PyTorch tensors, scalars, Paths, or custom types to JSON-safe Python primitives."""
    if _depth > 32:
        return str(val)
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        return str(val)
    if _seen is None:
        _seen = set()
    obj_id = id(val)
    if obj_id in _seen:
        return "<circular>"
    if hasattr(val, "item") and callable(getattr(val, "item")):
        try:
            return _to_serializable(val.item(), _seen, _depth + 1)
        except Exception:
            pass
    if hasattr(val, "tolist") and callable(getattr(val, "tolist")):
        try:
            _seen.add(obj_id)
            try:
                return _to_serializable(val.tolist(), _seen, _depth + 1)
            finally:
                _seen.discard(obj_id)
        except Exception:
            pass
    if hasattr(val, "to_dict") and callable(getattr(val, "to_dict")):
        try:
            _seen.add(obj_id)
            try:
                return _to_serializable(val.to_dict(orient="records"), _seen, _depth + 1)
            finally:
                _seen.discard(obj_id)
        except Exception:
            try:
                _seen.add(obj_id)
                try:
                    return _to_serializable(val.to_dict(), _seen, _depth + 1)
                finally:
                    _seen.discard(obj_id)
            except Exception:
                pass
    if isinstance(val, (list, tuple, set, frozenset)):
        _seen.add(obj_id)
        try:
            return [_to_serializable(x, _seen, _depth + 1) for x in val]
        finally:
            _seen.discard(obj_id)
    if isinstance(val, dict):
        _seen.add(obj_id)
        try:
            return {str(k): _to_serializable(v, _seen, _depth + 1) for k, v in val.items()}
        finally:
            _seen.discard(obj_id)
    if hasattr(val, "__float__"):
        try:
            return float(val)
        except Exception:
            pass
    return str(val)


def log_confusion_matrix(
    matrix: Any = None,
    labels: Optional[List[str]] = None,
    title: Optional[str] = None,
    stage: Optional[str] = None,
    epoch: Optional[Union[int, float]] = None,
    step: Optional[Union[int, float]] = None,
    **kwargs: Any,
) -> None:
    """Log an N x N confusion matrix for classification evaluation."""
    if not is_main_process():
        return

    raw_mat = _to_serializable(matrix if matrix is not None else kwargs.pop("cm", None))
    if not isinstance(raw_mat, list):
        return

    n_rows = len(raw_mat)
    if labels is None:
        labels = [str(i) for i in range(n_rows)]
    else:
        labels = [str(l) for l in labels]

    payload = {
        "matrix": raw_mat,
        "labels": labels,
        "title": title or "Confusion Matrix",
        "stage": stage or kwargs.get("tag") or kwargs.get("phase") or kwargs.get("split") or "eval",
        "timestamp": time.time(),
    }
    if epoch is not None:
        payload["epoch"] = _to_serializable(epoch)
    if step is not None:
        payload["step"] = _to_serializable(step)

    run_dir = _get_run_dir()
    if run_dir:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        cm_path = eval_dir / "confusion_matrix.json"
        try:
            cm_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
    else:
        global _BUFFERED_CONFUSION_MATRIX
        _BUFFERED_CONFUSION_MATRIX = payload


# Aliases without 'log_'
confusion_matrix = log_confusion_matrix
confusion_matrix_log = log_confusion_matrix


def log_classification_report(
    report: Any = None,
    title: Optional[str] = None,
    stage: Optional[str] = None,
    epoch: Optional[Union[int, float]] = None,
    step: Optional[Union[int, float]] = None,
    **kwargs: Any,
) -> None:
    """Log a classification report containing precision, recall, f1-score, and support per class."""
    if not is_main_process():
        return

    raw_rep = _to_serializable(report if report is not None else kwargs.pop("cr", None))
    if not isinstance(raw_rep, dict):
        return

    classes: Dict[str, Any] = {}
    accuracy: Optional[float] = None
    macro_avg: Optional[Dict[str, Any]] = None
    weighted_avg: Optional[Dict[str, Any]] = None

    for k, v in raw_rep.items():
        k_str = str(k).strip()
        if k_str == "accuracy":
            if isinstance(v, (int, float)):
                accuracy = float(v)
            elif isinstance(v, dict) and "precision" in v:
                accuracy = float(v.get("precision", 0.0))
        elif k_str in ("macro avg", "macro_avg"):
            macro_avg = v if isinstance(v, dict) else {}
        elif k_str in ("weighted avg", "weighted_avg"):
            weighted_avg = v if isinstance(v, dict) else {}
        else:
            if isinstance(v, dict):
                classes[k_str] = v

    payload = {
        "classes": classes,
        "accuracy": accuracy,
        "macro_avg": macro_avg,
        "weighted_avg": weighted_avg,
        "raw": raw_rep,
        "report": raw_rep,
        "title": title or "Classification Report",
        "stage": stage or kwargs.get("tag") or kwargs.get("phase") or kwargs.get("split") or "eval",
        "timestamp": time.time(),
    }
    if isinstance(raw_rep, dict):
        for rk, rv in raw_rep.items():
            if rk not in payload:
                payload[rk] = rv
    if epoch is not None:
        payload["epoch"] = _to_serializable(epoch)
    if step is not None:
        payload["step"] = _to_serializable(step)

    run_dir = _get_run_dir()
    if run_dir:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        cr_path = eval_dir / "classification_report.json"
        try:
            cr_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
    else:
        global _BUFFERED_CLASSIFICATION_REPORT
        _BUFFERED_CLASSIFICATION_REPORT = payload


# Aliases without 'log_'
classification_report = log_classification_report
classification_report_log = log_classification_report


def log_table(
    name: str = "custom_table",
    columns: Optional[List[str]] = None,
    rows: Optional[Any] = None,
    title: Optional[str] = None,
    stage: Optional[str] = None,
    epoch: Optional[Union[int, float]] = None,
    step: Optional[Union[int, float]] = None,
    **kwargs: Any,
) -> None:
    """Log an arbitrary evaluation table (e.g. per-class IoU, sample predictions, error analysis)."""
    if not is_main_process():
        return

    if rows is None and "data" in kwargs:
        rows = kwargs.pop("data")

    cols: List[str] = []
    data_rows: List[List[Any]] = []

    if rows is None and columns is not None and isinstance(columns, (list, tuple)) and len(columns) > 0 and isinstance(columns[0], dict):
        rows = columns
        columns = list(rows[0].keys())

    if rows is not None and hasattr(rows, "columns") and hasattr(rows, "values"):
        cols = [str(c) for c in rows.columns]
        val_list = rows.values.tolist() if hasattr(rows.values, "tolist") else list(rows.values)
        data_rows = _to_serializable(val_list)
    elif isinstance(rows, (list, tuple)):
        if rows and isinstance(rows[0], dict):
            cols = [str(c) for c in (columns or list(rows[0].keys()))]
            for r in rows:
                data_rows.append([_to_serializable(r.get(c, "")) for c in cols])
        else:
            cols = [str(c) for c in (columns or [f"col_{i}" for i in range(len(rows[0]) if rows and isinstance(rows[0], (list, tuple)) else 0)])]
            data_rows = _to_serializable(rows)
    else:
        cols = [str(c) for c in (columns or [])]
        data_rows = []

    table_item = {
        "name": str(name),
        "title": title or str(name),
        "columns": cols,
        "rows": data_rows,
        "data": data_rows,
        "stage": stage or kwargs.get("tag") or kwargs.get("phase") or kwargs.get("split") or "eval",
        "timestamp": time.time(),
    }
    if epoch is not None:
        table_item["epoch"] = _to_serializable(epoch)
    if step is not None:
        table_item["step"] = _to_serializable(step)

    run_dir = _get_run_dir()
    if run_dir:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        tables_path = eval_dir / "tables.json"
        existing_tables: List[Dict[str, Any]] = []
        if tables_path.exists():
            try:
                content = json.loads(tables_path.read_text(encoding="utf-8"))
                if isinstance(content, dict) and "tables" in content:
                    existing_tables = content["tables"]
                elif isinstance(content, list):
                    existing_tables = content
            except Exception:
                existing_tables = []
        idx = next((i for i, t in enumerate(existing_tables) if t.get("name") == name), -1)
        if idx >= 0:
            existing_tables[idx] = table_item
        else:
            existing_tables.append(table_item)
        try:
            tables_path.write_text(json.dumps(existing_tables, indent=2), encoding="utf-8")
        except Exception:
            pass
    else:
        global _BUFFERED_TABLES
        idx = next((i for i, t in enumerate(_BUFFERED_TABLES) if t.get("name") == name), -1)
        if idx >= 0:
            _BUFFERED_TABLES[idx] = table_item
        else:
            _BUFFERED_TABLES.append(table_item)


# Aliases without 'log_'
table = log_table
table_log = log_table


def log(
    data: Any = None,
    val_or_type: Optional[Any] = None,
    type: Optional[str] = None,
    step: Optional[Union[int, float]] = None,
    epoch: Optional[Union[int, float]] = None,
    tag: Optional[str] = None,
    phase: Optional[str] = None,
    split: Optional[str] = None,
    main: Optional[Union[str, List[str]]] = None,
    **kwargs: Any,
) -> None:
    """
    Universal logging entrypoint supporting tag, phase, split, and main across all categories.
    Automatically detects evaluation artifacts (confusion_matrix, classification_report, table).
    """
    extra_kw = dict(kwargs)
    t = type.lower() if type else None

    # 1. Automatic Recognition via Keyword Arguments or Explicit Type
    if "confusion_matrix" in extra_kw or "matrix" in extra_kw or t in ("confusion_matrix", "matrix"):
        cm_val = extra_kw.pop("confusion_matrix", extra_kw.pop("matrix", data))
        labels_val = extra_kw.pop("labels", None)
        log_confusion_matrix(cm_val, labels=labels_val, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
        return

    if "classification_report" in extra_kw or "report" in extra_kw or t in ("classification_report", "report"):
        cr_val = extra_kw.pop("classification_report", extra_kw.pop("report", data))
        log_classification_report(cr_val, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
        return

    if "table" in extra_kw or t == "table":
        tbl_val = extra_kw.pop("table", data)
        name_val = extra_kw.pop("name", extra_kw.pop("table_name", "custom_table"))
        cols_val = extra_kw.pop("columns", None)
        rows_val = extra_kw.pop("rows", tbl_val)
        if isinstance(tbl_val, dict):
            name_val = tbl_val.get("name", tbl_val.get("title", name_val))
            cols_val = tbl_val.get("columns", cols_val)
            rows_val = tbl_val.get("rows", tbl_val.get("data", rows_val))
        log_table(name=name_val, columns=cols_val, rows=rows_val, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
        return

    # 2. Structural Auto-Detection on `data`
    if isinstance(data, dict):
        if "macro avg" in data or "macro_avg" in data or "weighted avg" in data or "weighted_avg" in data:
            log_classification_report(data, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
            return
        if len(data) > 0 and all(isinstance(v, dict) and ("f1-score" in v or "f1" in v) for v in data.values()):
            log_classification_report(data, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
            return
    elif isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (list, tuple)):
        if all(isinstance(r, (list, tuple)) and len(r) == len(data) for r in data):
            labels_val = extra_kw.pop("labels", None)
            log_confusion_matrix(data, labels=labels_val, step=step, epoch=epoch, tag=tag, phase=phase, split=split, **extra_kw)
            return

    val_or_step = val_or_type

    if t is None:
        if isinstance(val_or_type, str) and val_or_type.lower() in (
            "metric", "config", "dataset", "artifact", "note", "model_stats", "model_summary"
        ):
            t = val_or_type.lower()
            val_or_step = None
        elif isinstance(data, dict):
            t = "metric"
        elif isinstance(data, str) and val_or_step is not None:
            t = "metric"
        elif data is None and kwargs:
            t = "metric"
        elif isinstance(data, str):
            t = "note"
        else:
            t = "metric"

    if t in ("model_stats", "model_summary"):
        payload = data if isinstance(data, dict) else extra_kw
        log_model_summary(payload, tag=tag, phase=phase, split=split)
    elif t == "metric":
        log_metric(
            metrics=data,
            val_or_step=val_or_step,
            step=step,
            epoch=epoch,
            tag=tag,
            phase=phase,
            split=split,
            main=main,
            **extra_kw,
        )
    elif t == "config":
        log_config(parameters=data, value=val_or_step, tag=tag, phase=phase, split=split, **extra_kw)
    elif t == "dataset":
        if isinstance(data, dict):
            log_dataset(data, tag=tag, phase=phase, split=split, **extra_kw)
        else:
            uri_val = val_or_step or extra_kw.pop("uri", str(data))
            ver_val = extra_kw.pop("version", None)
            fp_val = extra_kw.pop("fingerprint", None)
            log_dataset(
                name=str(data),
                uri=uri_val,
                version=ver_val,
                fingerprint=fp_val,
                tag=tag,
                phase=phase,
                split=split,
                **extra_kw,
            )
    elif t == "artifact":
        kind_val = extra_kw.pop("kind", "generic")
        meta_val = extra_kw.pop("metadata", None)
        log_artifact(path=str(data), kind=kind_val, metadata=meta_val, tag=tag, phase=phase, split=split, **extra_kw)
    elif t == "note":
        log_note(text=str(data), tag=tag, phase=phase, split=split, **extra_kw)
    else:
        if isinstance(data, dict):
            log_metric(data, step=step, epoch=epoch, tag=tag, phase=phase, split=split, main=main, **extra_kw)
        else:
            log_note(str(data), tag=tag, phase=phase, split=split, **extra_kw)



@contextlib.contextmanager
def timer(name: str = "training_duration_seconds"):
    """
    Context manager to measure and automatically log execution time of a block.
    Saves the elapsed duration in seconds to metrics.jsonl.
    """
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = round(time.perf_counter() - t0, 4)
        log({name: elapsed})


def seed(seed: int = 42, deterministic: bool = True) -> int:
    """
    Set random seeds across Python random, NumPy, and PyTorch (if installed)
    and configure deterministic algorithm execution when supported.
    Automatically logs `random_seed` and `deterministic` flags to run configuration.
    """
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    torch_deterministic = False
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch, "use_deterministic_algorithms"):
                try:
                    torch.use_deterministic_algorithms(True)
                    torch_deterministic = True
                except Exception:
                    pass
    except ImportError:
        pass

    log_config({
        "random_seed": seed,
        "deterministic": deterministic,
        "torch_deterministic_algorithms": torch_deterministic,
    })
    return seed


def _coerce_param_value(val: str) -> Any:
    """Convert numeric string to float/int if possible."""
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _extract_cli_parameters(cmd_list: List[str]) -> Tuple[List[str], Dict[str, Any], List[str]]:
    """Extract config files, CLI flags/parameters, and tags from command."""
    configs: List[str] = []
    params_dict: Dict[str, Any] = {}
    detected_tags: List[str] = []
    skip_next = False

    for i, arg in enumerate(cmd_list):
        if skip_next:
            skip_next = False
            continue

        if arg in ("--config", "-c", "--cfg", "--config-file") and i + 1 < len(cmd_list):
            configs.append(cmd_list[i + 1])
            skip_next = True
        elif arg.startswith("--config=") or arg.startswith("--cfg="):
            configs.append(arg.split("=", 1)[1])
        elif arg.startswith("--"):
            key_part = arg[2:]
            if "=" in key_part:
                raw_k, raw_v = key_part.split("=", 1)
                canon_k = canonical_param_key(raw_k)
                if canon_k in TAG_FLAG_KEYS:
                    for t in raw_v.split(","):
                        ct = t.strip()
                        if ct and ct not in detected_tags:
                            detected_tags.append(ct)
                else:
                    params_dict[canon_k] = _coerce_param_value(raw_v)
            elif i + 1 < len(cmd_list) and not cmd_list[i + 1].startswith("-"):
                canon_k = canonical_param_key(key_part)
                raw_v = cmd_list[i + 1]
                if canon_k in TAG_FLAG_KEYS:
                    for t in raw_v.split(","):
                        ct = t.strip()
                        if ct and ct not in detected_tags:
                            detected_tags.append(ct)
                else:
                    params_dict[canon_k] = _coerce_param_value(raw_v)
                skip_next = True
            else:
                canon_k = canonical_param_key(key_part)
                if canon_k not in TAG_FLAG_KEYS:
                    params_dict[canon_k] = True
        elif arg.startswith("-") and len(arg) == 2:
            short_k = arg[1]
            if short_k in ("t",):
                if i + 1 < len(cmd_list) and not cmd_list[i + 1].startswith("-"):
                    for t in cmd_list[i + 1].split(","):
                        ct = t.strip()
                        if ct and ct not in detected_tags:
                            detected_tags.append(ct)
                    skip_next = True
    return configs, params_dict, detected_tags


def _format_timestamp(iso_str: Optional[str]) -> str:
    if not iso_str:
        return "-"
    clean = iso_str.replace("T", " ")
    if "." in clean:
        clean = clean.split(".")[0]
    elif "+" in clean:
        clean = clean.split("+")[0]
    return clean


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.2f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}m {s:.1f}s ({seconds:.1f}s)"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m {s:.0f}s ({seconds:.1f}s)"


def _flush_buffers_to_dir(target_dir: Path) -> None:
    """Flush any buffered in-memory items to target run directory safely under _SDK_LOCK."""
    global _BUFFERED_METRICS, _BUFFERED_ARTIFACTS, _BUFFERED_DATASETS, _BUFFERED_NOTES
    global _BUFFERED_CONFUSION_MATRIX, _BUFFERED_CLASSIFICATION_REPORT, _BUFFERED_TABLES

    with _SDK_LOCK:
        metrics_to_flush = list(_BUFFERED_METRICS)
        _BUFFERED_METRICS.clear()
        if metrics_to_flush:
            _close_metric_handle(target_dir)
            metrics_path = target_dir / "metrics.jsonl"
            try:
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with open(metrics_path, "a", encoding="utf-8") as f:
                    for m in metrics_to_flush:
                        f.write(json.dumps(_to_serializable(m)) + "\n")
            except Exception:
                pass

    if _BUFFERED_ARTIFACTS:
        artifacts_path = target_dir / "artifacts.json"
        artifacts_list = []
        if artifacts_path.exists():
            try:
                artifacts_list = json.loads(artifacts_path.read_text(encoding="utf-8"))
            except Exception:
                artifacts_list = []
        artifacts_list.extend(_BUFFERED_ARTIFACTS)
        try:
            artifacts_path.write_text(json.dumps(artifacts_list, indent=2), encoding="utf-8")
        except Exception:
            pass
        _BUFFERED_ARTIFACTS.clear()

    if _BUFFERED_DATASETS:
        datasets_path = target_dir / "inputs_datasets.json"
        datasets_list = []
        if datasets_path.exists():
            try:
                datasets_list = json.loads(datasets_path.read_text(encoding="utf-8"))
            except Exception:
                datasets_list = []
        datasets_list.extend(_BUFFERED_DATASETS)
        try:
            datasets_path.write_text(json.dumps(datasets_list, indent=2), encoding="utf-8")
        except Exception:
            pass
        _BUFFERED_DATASETS.clear()

    if _BUFFERED_NOTES:
        notes_path = target_dir / "notes.jsonl"
        try:
            with open(notes_path, "a", encoding="utf-8") as f:
                for n in _BUFFERED_NOTES:
                    f.write(json.dumps(n) + "\n")
        except Exception:
            pass
        _BUFFERED_NOTES.clear()

    if _BUFFERED_CONFUSION_MATRIX or _BUFFERED_CLASSIFICATION_REPORT or _BUFFERED_TABLES:
        eval_dir = target_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if _BUFFERED_CONFUSION_MATRIX:
            cm_path = eval_dir / "confusion_matrix.json"
            try:
                cm_path.write_text(json.dumps(_BUFFERED_CONFUSION_MATRIX, indent=2), encoding="utf-8")
            except Exception:
                pass
            _BUFFERED_CONFUSION_MATRIX = None

        if _BUFFERED_CLASSIFICATION_REPORT:
            cr_path = eval_dir / "classification_report.json"
            try:
                cr_path.write_text(json.dumps(_BUFFERED_CLASSIFICATION_REPORT, indent=2), encoding="utf-8")
            except Exception:
                pass
            _BUFFERED_CLASSIFICATION_REPORT = None

        if _BUFFERED_TABLES:
            tables_path = eval_dir / "tables.json"
            try:
                tables_path.write_text(json.dumps(_BUFFERED_TABLES, indent=2), encoding="utf-8")
            except Exception:
                pass
            _BUFFERED_TABLES.clear()


def _classify_exit_exc(
    exc_type: Optional[type],
    exc_val: Optional[BaseException],
    exc_tb: Optional[Any],
) -> tuple:
    """Map context-manager / excepthook exception info into `(status, exit_code, exc_info)`."""
    if exc_type is None:
        return "completed", 0, None
    if issubclass(exc_type, KeyboardInterrupt):
        return "interrupted", 130, None
    if issubclass(exc_type, SystemExit):
        code = getattr(exc_val, "code", 0)
        if code is None or code == 0:
            return "completed", 0, None
        if isinstance(code, int):
            return "failed", code, None
        return "failed", 1, (exc_type, exc_val, exc_tb)
    return "failed", 1, (exc_type, exc_val, exc_tb)


def _finalize_state(
    state: _RunState,
    status: str = "completed",
    exit_code: int = 0,
    exc_info: Optional[tuple] = None,
) -> None:
    """Finalize a specific run state, run integrity analysis, persist manifest and update index."""
    if state.is_finalized:
        return

    _flush_buffers_to_dir(state.run_dir)
    _close_metric_handle(state.run_dir)

    # Stop opt-in telemetry monitor if attached to this state
    tel_summary = None
    tel_diags: List[Any] = []
    wrote_tel = False
    if state.telemetry_monitor is not None:
        try:
            tel_summary, tel_diags, wrote_tel = state.telemetry_monitor.stop()
        except Exception:
            tel_summary, tel_diags, wrote_tel = None, [], False
        state.telemetry_monitor = None

    now_iso = datetime.now(timezone.utc).isoformat()
    duration = max(0.01, round(time.perf_counter() - state.start_perf, 2))

    state.manifest.timestamps.finished_at = now_iso
    state.manifest.duration_seconds = duration
    state.manifest.exit_code = exit_code
    state.manifest.status = status
    state.manifest.telemetry_summary = tel_summary
    state.manifest.telemetry_file = "telemetry.jsonl" if wrote_tel else None

    # Re-collect datasets if registered
    datasets_file = state.run_dir / "inputs_datasets.json"
    if datasets_file.exists():
        try:
            from qr.manifest import DatasetInput
            ds_data = json.loads(datasets_file.read_text(encoding="utf-8"))
            state.manifest.inputs.datasets = [DatasetInput(**item) for item in ds_data]
        except Exception:
            pass

    # Run Execution Integrity v2 (Layer 2 log/metrics/artifacts/exception/zero-work analysis)
    try:
        from qr.error_detector import analyze_run_integrity, load_ignore_patterns

        sister_has_metrics = False
        if exit_code == 0 and status == "completed" and state.manifest.entrypoint:
            try:
                from qr.storage.index import RunIndex
                sister_has_metrics = RunIndex(state.storage.qr_dir / "index.sqlite").has_prior_sister_with_metrics(
                    state.storage.qr_dir,
                    state.manifest.entrypoint,
                    state.run_id,
                )
            except Exception:
                sister_has_metrics = False

        ignore_pats = load_ignore_patterns(state.storage.qr_dir)
        live_diags = None
        if state.live_inspector is not None:
            try:
                live_diags = state.live_inspector.finalize(exit_code=exit_code)
            except Exception:
                live_diags = None
        diags = analyze_run_integrity(
            exit_code=exit_code,
            stderr_path=state.storage.stderr_path,
            stdout_path=state.storage.stdout_path,
            metrics_path=state.storage.metrics_path,
            artifacts_path=state.storage.artifacts_path,
            manifest_cwd=Path(state.manifest.cwd) if state.manifest.cwd else None,
            live_diagnostics=live_diags,
            telemetry_diagnostics=tel_diags,
            exc_info=exc_info,
            ignore_patterns=ignore_pats,
            interrupted=(status == "interrupted"),
            sister_has_metrics=sister_has_metrics,
        )
        state.manifest.diagnostics = diags
        fatal_diags = [d for d in diags if d.severity == "fatal"]
        if state.manifest.status == "completed" and fatal_diags:
            state.manifest.status = "failed"
        if state.manifest.status == "failed" and diags:
            state.manifest.error_reason = (fatal_diags[0] if fatal_diags else diags[0]).summary
        else:
            state.manifest.error_reason = None
    except Exception:
        pass

    # Calculate Restorability Score
    report = None
    try:
        from qr.scoring import calculate_restorability_score
        report = calculate_restorability_score(state.manifest, state.run_dir)
        state.manifest.restorability_score = report.score
        state.manifest.restorability_status = report.status
    except Exception:
        pass

    state.storage.save_manifest(state.manifest)

    try:
        pid_file = state.run_dir / "run.pid"
        if pid_file.exists():
            pid_file.unlink()
    except OSError:
        pass

    # Update SQLite index
    try:
        from qr.storage.index import RunIndex
        db_path = state.storage.qr_dir / "index.sqlite"
        index = RunIndex(db_path)
        index.upsert_run(state.manifest)
    except Exception:
        pass

    # Print completion summary banner using final state.manifest.status (not stale parameter)
    final_status = state.manifest.status
    try:
        from rich.console import Console
        console = Console()
        status_color = "green" if final_status == "completed" else "red"
        score_msg = ""
        if report:
            score_msg = f", restorability={report.score}/100 [{report.status_color}]({report.status})[/{report.status_color}]"
        console.print(
            f"\n[bold {status_color}]Run {final_status}: exit={exit_code}[/bold {status_color}], "
            f"duration={_format_duration(duration)}, "
            f"ended={_format_timestamp(now_iso)}{score_msg} "
            f"[dim]({state.run_id})[/dim]"
        )
    except Exception:
        pass

    state.is_finalized = True


def _finalize_run(
    status: str = "completed",
    exit_code: int = 0,
    exc_info: Optional[tuple] = None,
) -> None:
    """Finalize the active in-process run and persist manifest & sqlite index."""
    global _IS_FINALIZED, _HAS_PREVIOUSLY_FINALIZED, _ACTIVE_MANIFEST, _ACTIVE_RUN_STORAGE
    global _ACTIVE_RUN_DIR, _ACTIVE_RUN_ID, _ACTIVE_TELEMETRY, _ACTIVE_INSPECTOR, _MANAGED_BY_CLI, _BUFFERED_PARAMS
    if _MANAGED_BY_CLI:
        # Outer `qr run` CLI wrapper owns log capture, telemetry, and manifest finalization
        if _ACTIVE_RUN_DIR:
            _flush_buffers_to_dir(_ACTIVE_RUN_DIR)
            _close_metric_handle(_ACTIVE_RUN_DIR)
        return
    if not _ACTIVE_MANIFEST or not _ACTIVE_RUN_STORAGE or not _ACTIVE_RUN_DIR:
        return

    # If called from excepthook, write traceback to tee stderr BEFORE restoring/closing streams
    if exc_info is not None and _TEE_STDERR is not None:
        try:
            import traceback
            tb_txt = "".join(traceback.format_exception(*exc_info))
            _TEE_STDERR._file.write(tb_txt)
            _TEE_STDERR._file.flush()
        except Exception:
            pass

    # Restore & close tee streams BEFORE scanning stderr.log/stdout.log so buffers are flushed on disk
    _restore_streams()

    state = _RunState(
        run_id=_ACTIVE_RUN_ID,
        run_dir=_ACTIVE_RUN_DIR,
        storage=_ACTIVE_RUN_STORAGE,
        manifest=_ACTIVE_MANIFEST,
        start_perf=_PROCESS_START_PERF,
        start_iso=_PROCESS_START_ISO,
        telemetry_monitor=_ACTIVE_TELEMETRY,
        live_inspector=_ACTIVE_INSPECTOR,
    )
    _ACTIVE_TELEMETRY = None
    _ACTIVE_INSPECTOR = None
    _finalize_state(state, status=status, exit_code=exit_code, exc_info=exc_info)
    _IS_FINALIZED = True
    _HAS_PREVIOUSLY_FINALIZED = True
    _ACTIVE_RUN_ID = None
    _ACTIVE_RUN_DIR = None
    _ACTIVE_RUN_STORAGE = None
    _ACTIVE_MANIFEST = None
    _BUFFERED_PARAMS.clear()
    os.environ.pop(ENV_RUN_ID, None)
    os.environ.pop(ENV_RUN_DIR, None)


def _atexit_handler():
    """Safety callback to ensure in-process run is cleanly finalized upon exit."""
    if not _IS_FINALIZED and not _MANAGED_BY_CLI and _ACTIVE_MANIFEST and _ACTIVE_RUN_STORAGE:
        _finalize_run(status="completed", exit_code=0)


def _qr_excepthook(exc_type, exc_value, exc_traceback):
    """Safety callback to mark run as failed/interrupted if an unhandled exception occurred."""
    if not _IS_FINALIZED and not _MANAGED_BY_CLI and _ACTIVE_MANIFEST and _ACTIVE_RUN_STORAGE:
        st, rc, info = _classify_exit_exc(exc_type, exc_value, exc_traceback)
        _finalize_run(status=st, exit_code=rc, exc_info=info)
    if _ORIGINAL_EXCEPHOOK:
        _ORIGINAL_EXCEPHOOK(exc_type, exc_value, exc_traceback)


def activate(
    *,
    tag: Optional[Union[str, List[str]]] = None,
    tags: Optional[Union[str, List[str]]] = None,
    parent: Optional[str] = None,
    cwd: Optional[Union[str, Path]] = None,
    run_dir: Optional[Union[str, Path]] = None,
    command: Optional[List[str]] = None,
    finalize: Optional[bool] = None,
    params: Optional[Dict[str, Any]] = None,
    parameters: Optional[Dict[str, Any]] = None,
    force_new: bool = False,
    telemetry: bool = False,
) -> Any:
    """
    Activate QR experiment tracking directly from Python code.

    Place at the start of training (e.g. `qr.activate()` or `qr.init()`):
    - Initializes the run immediately, capturing Git, runtime, and hardware snapshots.
    - Tees stdout & stderr for live streaming to the Web UI over SSE.
    - Flushes & fsyncs metric updates directly to disk on each step/epoch.
    - Registers automatic completion hooks upon script exit (via atexit & sys.excepthook).
    - Seamlessly detects and reuses an active CLI wrapper session if executed via `qr run`.

    Args:
        tag: Optional tag or list of tags to label the experiment.
        tags: Alias for tag; can be a list of strings or comma-separated string.
        parent: Optional parent run ID for lineage tracking.
        cwd: Working directory (defaults to Path.cwd()).
        run_dir: Alias for cwd.
        command: Command list (defaults to `python sys.argv`).
        finalize: Explicitly force finalization immediately (True) or keep open (False).
                  If None, auto-detected.
        params: In-code dictionary of hyperparameters/parameters to record.
        parameters: Alias for params.
        force_new: If True, forces initialization of a new run even if a previous run state was active.

    Returns:
        The active run_id (also usable as a context manager).
    """
    global _ACTIVE_RUN_ID, _ACTIVE_RUN_DIR, _ACTIVE_RUN_STORAGE, _ACTIVE_MANIFEST, _IS_FINALIZED, _BUFFERED_PARAMS
    global _PROCESS_START_PERF, _PROCESS_START_ISO, _HAS_PREVIOUSLY_FINALIZED, _MANAGED_BY_CLI, _ACTIVE_TELEMETRY, _ACTIVE_INSPECTOR
    global _ATEXIT_REGISTERED

    if run_dir and not cwd:
        cwd = run_dir
    if parameters and not params:
        params = parameters

    if not is_main_process():
        ret_id = os.environ.get(ENV_RUN_ID) or _ACTIVE_RUN_ID or ""
        return _InitResult(ret_id) if "_InitResult" in globals() else ret_id

    if params:
        params = _to_serializable(dict(params))
        with _SDK_LOCK:
            _BUFFERED_PARAMS.update(params)

    # 1. If running under `qr run` CLI wrapper (never misclassify our own active in-process run!)
    cli_run_dir = os.environ.get(ENV_RUN_DIR)
    is_own_inprocess = False
    if cli_run_dir and not _MANAGED_BY_CLI and _ACTIVE_RUN_DIR is not None and not _IS_FINALIZED:
        try:
            is_own_inprocess = Path(cli_run_dir).resolve() == _ACTIVE_RUN_DIR.resolve()
        except OSError:
            is_own_inprocess = False

    if cli_run_dir and not is_own_inprocess:
        target = Path(cli_run_dir)
        if target.exists():
            _flush_buffers_to_dir(target)
            manifest_file = target / "manifest.json"
            if manifest_file.exists():
                try:
                    from qr.manifest import RunManifest
                    manifest = RunManifest.from_file(manifest_file)
                    updated = False

                    # Merge tags without duplicates
                    new_tags = _normalize_tags(tag, tags)
                    for t in new_tags:
                        if t not in manifest.tags:
                            manifest.tags.append(t)
                            updated = True

                    # Merge params: CLI args have precedence over in-code params
                    effective_params = dict(_BUFFERED_PARAMS)
                    if params:
                        effective_params.update(params)

                    if effective_params:
                        overrides = dict(manifest.inputs.parameter_overrides or {})
                        sources_map = overrides.get("_sources", {}) if isinstance(overrides, dict) else {}
                        for raw_k, v in effective_params.items():
                            canon_k = canonical_param_key(raw_k)
                            if canon_k in TAG_FLAG_KEYS:
                                continue
                            if sources_map.get(canon_k) == "cli" and canon_k in manifest.inputs.parameters:
                                cli_val = manifest.inputs.parameters[canon_k]
                                if str(cli_val) != str(v):
                                    overrides[canon_k] = {"cli_value": cli_val, "code_value": v}
                                    updated = True
                            else:
                                if canon_k not in manifest.inputs.parameters or manifest.inputs.parameters[canon_k] != v:
                                    manifest.inputs.parameters[canon_k] = v
                                    updated = True
                        manifest.inputs.parameter_overrides = overrides

                    from qr.project import find_project_root, get_qr_dir
                    proj_root = find_project_root(target) or Path.cwd()
                    q_dir = get_qr_dir(proj_root)
                    from qr.storage.local import RunStorage
                    resolved_run_id = os.environ.get(ENV_RUN_ID) or manifest.run_id
                    run_storage = RunStorage(q_dir, resolved_run_id)

                    # Do not pollute module-level _ACTIVE_* globals when called inside `with qr.run(...)`
                    if not _RUN_STACK:
                        _MANAGED_BY_CLI = True
                        _ACTIVE_RUN_ID = resolved_run_id
                        _ACTIVE_RUN_DIR = target
                        _ACTIVE_RUN_STORAGE = run_storage
                        _ACTIVE_MANIFEST = manifest

                    if updated:
                        run_storage.save_manifest(manifest)
                        config_file = target / "config.json"
                        config_file.write_text(json.dumps(manifest.inputs.parameters, indent=2), encoding="utf-8")

                        from qr.storage.index import RunIndex
                        idx = RunIndex(q_dir / "index.sqlite")
                        idx.upsert_run(manifest)
                except Exception:
                    pass
        return os.environ.get(ENV_RUN_ID)

    # 2. If an in-process run is already active and activate() is called again to finish
    if not force_new and _ACTIVE_RUN_DIR and not _IS_FINALIZED:
        if _ACTIVE_MANIFEST and _BUFFERED_PARAMS:
            _ACTIVE_MANIFEST.inputs.parameters.update(_BUFFERED_PARAMS)
        new_tags = _normalize_tags(tag, tags)
        if new_tags and _ACTIVE_MANIFEST:
            for t in new_tags:
                if t not in _ACTIVE_MANIFEST.tags:
                    _ACTIVE_MANIFEST.tags.append(t)
        finished_id = _ACTIVE_RUN_ID
        _finalize_run(status="completed", exit_code=0)
        return finished_id

    # 3. Initialize in-process run
    # Reset run start timestamp ONLY for explicit qr.init() or subsequent runs after finalization,
    # preserving script-start duration for the first "activate-at-end" call (with or without metrics).
    if force_new or _HAS_PREVIOUSLY_FINALIZED:
        _PROCESS_START_PERF = time.perf_counter()
        _PROCESS_START_ISO = datetime.now(timezone.utc).isoformat()
    _IS_FINALIZED = False
    _MANAGED_BY_CLI = False
    from qr.manifest import DatasetInput, RunInputs, RunManifest, Timestamps
    from qr.project import find_project_root, get_qr_dir, init_project, is_project_initialized
    from qr.snapshot.git import capture_git_snapshot, compute_git_patch_hash
    from qr.snapshot.hardware import capture_hardware_snapshot
    from qr.snapshot.runtime import capture_runtime_snapshot
    from qr.storage.index import compute_execution_fingerprint, extract_entrypoint
    from qr.storage.local import RunStorage, generate_run_id
    from rich.console import Console
    from rich.text import Text

    console = Console()

    work_dir = Path(cwd).resolve() if cwd else Path.cwd()
    project_root = find_project_root(work_dir)
    if project_root is None or not is_project_initialized(project_root):
        project_root = work_dir
        init_project(project_root)

    qr_dir = get_qr_dir(project_root)
    run_id = generate_run_id()
    storage = RunStorage(qr_dir, run_id)
    run_dir = storage.init_run_dir()

    # Command detection from sys.argv
    if command:
        cmd_list = list(command)
    else:
        cmd_list = ["python", *[str(a) for a in sys.argv]]

    entrypoint_str = extract_entrypoint(cmd_list)
    script_file = (work_dir / entrypoint_str).resolve() if entrypoint_str else None

    # Pre-run snapshots in parallel BEFORE mutating globals/env/streams so failures never leak state
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_git = pool.submit(capture_git_snapshot, project_root, run_dir)
        f_rt = pool.submit(capture_runtime_snapshot, run_dir, project_root, None, None, None, script_file)
        f_hw = pool.submit(capture_hardware_snapshot)
        git_snap = f_git.result()
        runtime_snap = f_rt.result()
        hardware_snap = f_hw.result()

    _ACTIVE_RUN_ID = run_id
    _ACTIVE_RUN_DIR = run_dir
    _ACTIVE_RUN_STORAGE = storage
    os.environ[ENV_RUN_ID] = run_id
    os.environ[ENV_RUN_DIR] = str(run_dir)

    # Start teeing stdout & stderr into run directory with live cross-stream integrity inspector
    live_inspector = None
    try:
        from qr.error_detector import StreamingLogInspector, load_ignore_patterns
        live_inspector = StreamingLogInspector(ignore_patterns=load_ignore_patterns(qr_dir))
    except Exception:
        live_inspector = None
    _ACTIVE_INSPECTOR = live_inspector
    _setup_streams(
        storage.stdout_path,
        storage.stderr_path,
        on_line=live_inspector.on_line if live_inspector is not None else None,
    )

    if git_snap and git_snap.dirty:
        warning_text = Text("[!] Working tree contains uncommitted changes. Snapshotting diff:\n", style="bold yellow")
        for f in git_snap.modified_files[:10]:
            warning_text.append(f"  - {f}\n", style="yellow")
        if len(git_snap.modified_files) > 10:
            warning_text.append(f"  ... and {len(git_snap.modified_files) - 10} more\n", style="dim yellow")
        console.print(warning_text)

    detected_configs, detected_params, detected_tags = _extract_cli_parameters(cmd_list)

    # Merge parameters: CLI detected params have precedence over in-code params
    merged_params: Dict[str, Any] = {}
    overrides: Dict[str, Any] = {}
    all_in_code = _to_serializable(dict(_BUFFERED_PARAMS))
    if params:
        all_in_code.update(_to_serializable(dict(params)))

    for raw_k, in_code_v in all_in_code.items():
        canon_k = canonical_param_key(raw_k)
        if canon_k not in TAG_FLAG_KEYS:
            merged_params[canon_k] = in_code_v

    for canon_k, cli_v in detected_params.items():
        if canon_k in merged_params and merged_params[canon_k] != cli_v:
            overrides[canon_k] = {"cli_value": cli_v, "code_value": merged_params[canon_k]}
        merged_params[canon_k] = cli_v

    if merged_params:
        try:
            (run_dir / "config.json").write_text(json.dumps(merged_params, indent=2), encoding="utf-8")
        except Exception:
            pass

    tags_list = _normalize_tags(tag, tags)
    for dt in detected_tags:
        if dt not in tags_list:
            tags_list.append(dt)

    git_patch_hash = (
        compute_git_patch_hash(run_dir / git_snap.diff_file)
        if (git_snap and git_snap.dirty and git_snap.diff_file)
        else None
    )
    fingerprint = compute_execution_fingerprint(
        command=cmd_list,
        git_commit=git_snap.commit if git_snap else None,
        git_dirty=git_snap.dirty if git_snap else False,
        git_patch_hash=git_patch_hash,
        parameters=merged_params,
    )

    tag_str = f" [magenta][{', '.join(tags_list)}][/magenta]" if tags_list else ""
    console.print(f"[bold cyan]Run {run_id}[/bold cyan]{tag_str} started [dim]({_format_timestamp(_PROCESS_START_ISO)})[/dim]")

    # Check if metrics were buffered before activate() was called
    has_buffered_metrics = bool(_BUFFERED_METRICS)

    # Flush all buffers to run_dir
    _flush_buffers_to_dir(run_dir)

    # Collect dataset inputs
    datasets_file = run_dir / "inputs_datasets.json"
    dataset_inputs = []
    if datasets_file.exists():
        try:
            ds_data = json.loads(datasets_file.read_text(encoding="utf-8"))
            dataset_inputs = [DatasetInput(**item) for item in ds_data]
        except Exception:
            pass

    curr_pid = os.getpid()
    try:
        (run_dir / "run.pid").write_text(str(curr_pid), encoding="utf-8")
    except Exception:
        pass

    manifest = RunManifest(
        run_id=run_id,
        parent_run_id=parent,
        entrypoint=entrypoint_str,
        execution_fingerprint=fingerprint,
        tags=tags_list,
        command=cmd_list,
        cwd=str(work_dir),
        timestamps=Timestamps(started_at=_PROCESS_START_ISO),
        git=git_snap,
        runtime=runtime_snap,
        hardware=hardware_snap,
        inputs=RunInputs(
            configs=detected_configs,
            parameters=merged_params,
            parameter_overrides=overrides,
            datasets=dataset_inputs,
        ),
        pid=curr_pid,
        status="running",
    )
    storage.save_manifest(manifest)
    _ACTIVE_MANIFEST = manifest

    # Save to SQLite index immediately with status='running' for real-time visibility
    try:
        from qr.storage.index import RunIndex
        db_path = qr_dir / "index.sqlite"
        index = RunIndex(db_path)
        index.upsert_run(manifest)
    except Exception:
        pass

    # Register safety hooks once for process termination / exceptions
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_handler)
        _ATEXIT_REGISTERED = True
    sys.excepthook = _qr_excepthook

    # Determine finalization behavior:
    if finalize is not None:
        should_finalize = bool(finalize)
    elif force_new:
        should_finalize = False
    else:
        # Auto-finalize only if metrics were logged before calling activate() (activate at end pattern)
        should_finalize = has_buffered_metrics

    if should_finalize:
        _finalize_run(status="completed", exit_code=0)
    elif telemetry or os.environ.get("QR_SDK_TELEMETRY", "").strip().lower() in ("1", "true", "on", "yes"):
        try:
            from qr.telemetry import TelemetryMonitor
            mon = TelemetryMonitor(storage.telemetry_path, metrics_path=storage.metrics_path)
            mon.start(os.getpid())
            _ACTIVE_TELEMETRY = mon
        except Exception:
            pass

    return _InitResult(run_id)


def finish(status: str = "completed", exit_code: int = 0) -> None:
    """Manually finalize the active in-process run."""
    _finalize_run(status=status, exit_code=exit_code)


class RunContext:
    """Context object yielded by `with qr.run(...) as run:` or `with qr.init(...) as run:`."""

    def __init__(self, run_id: str, run_dir: Path):
        self.id = run_id
        self.run_id = run_id
        self.run_dir = run_dir

    def log_metric(self, *args: Any, **kwargs: Any) -> None:
        log_metric(*args, **kwargs)

    def log_config(self, *args: Any, **kwargs: Any) -> None:
        log_config(*args, **kwargs)

    def log_dataset(self, *args: Any, **kwargs: Any) -> None:
        log_dataset(*args, **kwargs)

    def log_artifact(self, *args: Any, **kwargs: Any) -> None:
        log_artifact(*args, **kwargs)

    def log_note(self, *args: Any, **kwargs: Any) -> None:
        log_note(*args, **kwargs)

    def log_model_summary(self, *args: Any, **kwargs: Any) -> None:
        log_model_summary(*args, **kwargs)

    def log_confusion_matrix(self, *args: Any, **kwargs: Any) -> None:
        log_confusion_matrix(*args, **kwargs)

    def confusion_matrix(self, *args: Any, **kwargs: Any) -> None:
        log_confusion_matrix(*args, **kwargs)

    def log_classification_report(self, *args: Any, **kwargs: Any) -> None:
        log_classification_report(*args, **kwargs)

    def classification_report(self, *args: Any, **kwargs: Any) -> None:
        log_classification_report(*args, **kwargs)

    def log_table(self, *args: Any, **kwargs: Any) -> None:
        log_table(*args, **kwargs)

    def table(self, *args: Any, **kwargs: Any) -> None:
        log_table(*args, **kwargs)

    def log(self, *args: Any, **kwargs: Any) -> None:
        log(*args, **kwargs)

    # Aliases
    metric = log_metric
    metric_log = log_metric
    config = log_config
    config_log = log_config
    params = log_config
    parameters = log_config
    dataset = log_dataset
    dataset_log = log_dataset
    input_dataset = log_dataset
    data_log = log_dataset
    artifact = log_artifact
    artifact_log = log_artifact
    note = log_note
    note_log = log_note
    model_summary = log_model_summary
    model_stats = log_model_summary
    confusion_matrix_log = log_confusion_matrix
    classification_report_log = log_classification_report
    table_log = log_table

    def seed(self, seed_val: int = 42, deterministic: bool = True) -> int:
        return seed(seed=seed_val, deterministic=deterministic)

    def timer(self, name: str = "training_duration_seconds"):
        return timer(name)


class _InitResult(str):
    """String subclass that behaves as run_id and also supports context manager `with qr.init(...) as r:`."""

    def __enter__(self) -> RunContext:
        run_dir = _ACTIVE_RUN_DIR or Path.cwd()
        return RunContext(run_id=str(self), run_dir=run_dir)

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        st, rc, info = _classify_exit_exc(exc_type, exc_val, exc_tb)
        _finalize_run(status=st, exit_code=rc, exc_info=info)
        return False


def init(
    *,
    tag: Optional[Union[str, List[str]]] = None,
    tags: Optional[Union[str, List[str]]] = None,
    parent: Optional[str] = None,
    cwd: Optional[Union[str, Path]] = None,
    run_dir: Optional[Union[str, Path]] = None,
    command: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    parameters: Optional[Dict[str, Any]] = None,
    telemetry: bool = False,
) -> _InitResult:
    """
    Initialize a new QR experiment run at the start of training.
    If a previous in-process run is still unfinalized, it is safely finalized first.
    Can be used directly: `run_id = qr.init(...)` or as context manager: `with qr.init(...) as r:`.
    """
    if not is_main_process():
        ret_id = os.environ.get(ENV_RUN_ID) or _ACTIVE_RUN_ID or ""
        return _InitResult(ret_id)

    if _ACTIVE_RUN_DIR and not _IS_FINALIZED and not _MANAGED_BY_CLI:
        _finalize_run(status="completed", exit_code=0)
    res = activate(
        tag=tag,
        tags=tags,
        parent=parent,
        cwd=cwd or run_dir,
        command=command,
        finalize=False,
        params=params or parameters,
        force_new=True,
        telemetry=telemetry,
    )
    return _InitResult(res or "")


class _RunContextManager:
    """Context manager for `with qr.run(...)`."""

    def __init__(
        self,
        *,
        tag: Optional[Union[str, List[str]]] = None,
        tags: Optional[Union[str, List[str]]] = None,
        parent: Optional[str] = None,
        cwd: Optional[Union[str, Path]] = None,
        run_dir: Optional[Union[str, Path]] = None,
        command: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        telemetry: bool = False,
    ):
        self.tag = tag
        self.tags = tags
        self.parent = parent
        self.cwd = cwd or run_dir
        self.command = command
        self.params = _to_serializable(dict(params or parameters or {}))
        self.telemetry = bool(telemetry)
        self.state: Optional[_RunState] = None
        self._noop: bool = False
        self._stream_pushed: bool = False
        self._prev_env_run_id: Optional[str] = None
        self._prev_env_run_dir: Optional[str] = None

    def __enter__(self) -> RunContext:
        if not is_main_process():
            self._noop = True
            return RunContext(run_id=os.environ.get(ENV_RUN_ID) or "", run_dir=Path.cwd())

        from qr.manifest import RunInputs, RunManifest, Timestamps
        from qr.project import find_project_root, get_qr_dir, init_project, is_project_initialized
        from qr.snapshot.git import capture_git_snapshot, compute_git_patch_hash
        from qr.snapshot.hardware import capture_hardware_snapshot
        from qr.snapshot.runtime import capture_runtime_snapshot
        from qr.storage.index import RunIndex, compute_execution_fingerprint, extract_entrypoint
        from qr.storage.local import RunStorage, generate_run_id
        from rich.console import Console

        console = Console()

        # Save outer CLI / parent environment so __exit__ restores it intact
        self._prev_env_run_id = os.environ.get(ENV_RUN_ID)
        self._prev_env_run_dir = os.environ.get(ENV_RUN_DIR)

        # Determine parent ID (auto-inherit from parent in run stack or outer CLI run)
        parent_id = self.parent
        if parent_id is None:
            if _RUN_STACK:
                parent_id = _RUN_STACK[-1].run_id
            elif self._prev_env_run_id:
                parent_id = self._prev_env_run_id

        work_dir = Path(self.cwd).resolve() if self.cwd else Path.cwd()
        project_root = find_project_root(work_dir)
        if project_root is None or not is_project_initialized(project_root):
            project_root = work_dir
            init_project(project_root)

        qr_dir = get_qr_dir(project_root)
        run_id = generate_run_id()
        storage = RunStorage(qr_dir, run_id)
        run_dir = storage.init_run_dir()

        if self.command:
            cmd_list = list(self.command)
        else:
            cmd_list = ["python", *[str(a) for a in sys.argv]]

        detected_configs, detected_params, detected_tags = _extract_cli_parameters(cmd_list)

        merged_params: Dict[str, Any] = {}
        overrides: Dict[str, Any] = {}
        for raw_k, in_code_v in self.params.items():
            canon_k = canonical_param_key(raw_k)
            if canon_k not in TAG_FLAG_KEYS:
                merged_params[canon_k] = in_code_v

        for canon_k, cli_v in detected_params.items():
            if canon_k in merged_params and merged_params[canon_k] != cli_v:
                overrides[canon_k] = {"cli_value": cli_v, "code_value": merged_params[canon_k]}
            merged_params[canon_k] = cli_v

        entrypoint_str = extract_entrypoint(cmd_list)
        script_file = (work_dir / entrypoint_str).resolve() if entrypoint_str else None

        # Run snapshots in parallel BEFORE pushing _STREAM_STACK so errors never leak hijacked streams
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_git = pool.submit(capture_git_snapshot, project_root, run_dir)
            f_rt = pool.submit(capture_runtime_snapshot, run_dir, project_root, None, None, None, script_file)
            f_hw = pool.submit(capture_hardware_snapshot)
            git_snap = f_git.result()
            runtime_snap = f_rt.result()
            hardware_snap = f_hw.result()

        git_patch_hash = (
            compute_git_patch_hash(run_dir / git_snap.diff_file)
            if (git_snap and git_snap.dirty and git_snap.diff_file)
            else None
        )

        fingerprint = compute_execution_fingerprint(
            command=cmd_list,
            git_commit=git_snap.commit if git_snap else None,
            git_dirty=git_snap.dirty if git_snap else False,
            git_patch_hash=git_patch_hash,
            parameters=merged_params,
        )

        tags_list = _normalize_tags(self.tag, self.tags)
        for dt in detected_tags:
            if dt not in tags_list:
                tags_list.append(dt)

        start_iso = datetime.now(timezone.utc).isoformat()
        start_perf = time.perf_counter()
        curr_pid = os.getpid()

        if merged_params:
            try:
                (run_dir / "config.json").write_text(json.dumps(merged_params, indent=2), encoding="utf-8")
            except Exception:
                pass
        try:
            (run_dir / "run.pid").write_text(str(curr_pid), encoding="utf-8")
        except Exception:
            pass

        manifest = RunManifest(
            run_id=run_id,
            parent_run_id=parent_id,
            entrypoint=entrypoint_str,
            execution_fingerprint=fingerprint,
            tags=tags_list,
            command=cmd_list,
            cwd=str(work_dir),
            timestamps=Timestamps(started_at=start_iso),
            git=git_snap,
            runtime=runtime_snap,
            hardware=hardware_snap,
            inputs=RunInputs(
                configs=detected_configs,
                parameters=merged_params,
                parameter_overrides=overrides,
            ),
            pid=curr_pid,
            status="running",
        )
        storage.save_manifest(manifest)

        try:
            RunIndex(qr_dir / "index.sqlite").upsert_run(manifest)
        except Exception:
            pass

        # Print start banner BEFORE pushing stream tee so console errors never leak hijacked streams
        tag_str = f" [magenta][{', '.join(tags_list)}][/magenta]" if tags_list else ""
        parent_str = f" (child of {parent_id})" if parent_id else ""
        try:
            console.print(f"[bold cyan]Run {run_id}[/bold cyan]{tag_str}{parent_str} started [dim]({_format_timestamp(start_iso)})[/dim]")
        except Exception:
            pass

        # Push stream tee after initialization succeeds with live cross-stream integrity inspector
        live_inspector = None
        try:
            from qr.error_detector import StreamingLogInspector, load_ignore_patterns
            live_inspector = StreamingLogInspector(ignore_patterns=load_ignore_patterns(qr_dir))
        except Exception:
            live_inspector = None
        self._stream_pushed = _STREAM_STACK.push(
            storage.stdout_path,
            storage.stderr_path,
            on_line=live_inspector.on_line if live_inspector is not None else None,
        )

        tel_mon = None
        if self.telemetry or os.environ.get("QR_SDK_TELEMETRY", "").strip().lower() in ("1", "true", "on", "yes"):
            try:
                from qr.telemetry import TelemetryMonitor
                tel_mon = TelemetryMonitor(storage.telemetry_path, metrics_path=storage.metrics_path)
                tel_mon.start(curr_pid)
            except Exception:
                tel_mon = None

        state = _RunState(
            run_id=run_id,
            run_dir=run_dir,
            storage=storage,
            manifest=manifest,
            start_perf=start_perf,
            start_iso=start_iso,
            telemetry_monitor=tel_mon,
            live_inspector=live_inspector,
        )
        self.state = state
        _RUN_STACK.append(state)

        os.environ[ENV_RUN_ID] = run_id
        os.environ[ENV_RUN_DIR] = str(run_dir)

        return RunContext(run_id=run_id, run_dir=run_dir)

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._noop:
            return False

        try:
            # Flush & close stream tee BEFORE finalize scans stdout.log / stderr.log
            if self._stream_pushed:
                _STREAM_STACK.pop()
                self._stream_pushed = False

            if self.state and not self.state.is_finalized:
                st, rc, info = _classify_exit_exc(exc_type, exc_val, exc_tb)
                _finalize_state(self.state, status=st, exit_code=rc, exc_info=info)
        finally:
            if self.state is not None:
                _close_metric_handle(self.state.run_dir)
                if self.state.telemetry_monitor is not None:
                    try:
                        self.state.telemetry_monitor.stop()
                    except Exception:
                        pass
                    self.state.telemetry_monitor = None
            if self._stream_pushed:
                _STREAM_STACK.pop()
                self._stream_pushed = False

            if _RUN_STACK and _RUN_STACK[-1] is self.state:
                _RUN_STACK.pop()
            elif self.state in _RUN_STACK:
                _RUN_STACK.remove(self.state)

            # Restore environment from parent run on stack, or outer CLI environment
            if _RUN_STACK:
                os.environ[ENV_RUN_ID] = _RUN_STACK[-1].run_id
                os.environ[ENV_RUN_DIR] = str(_RUN_STACK[-1].run_dir)
            else:
                if self._prev_env_run_id is not None:
                    os.environ[ENV_RUN_ID] = self._prev_env_run_id
                else:
                    os.environ.pop(ENV_RUN_ID, None)
                if self._prev_env_run_dir is not None:
                    os.environ[ENV_RUN_DIR] = self._prev_env_run_dir
                else:
                    os.environ.pop(ENV_RUN_DIR, None)

        return False


def run(
    *,
    tag: Optional[Union[str, List[str]]] = None,
    tags: Optional[Union[str, List[str]]] = None,
    parent: Optional[str] = None,
    cwd: Optional[Union[str, Path]] = None,
    run_dir: Optional[Union[str, Path]] = None,
    command: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    parameters: Optional[Dict[str, Any]] = None,
    telemetry: bool = False,
) -> _RunContextManager:
    """
    Context manager to execute and track an experiment run.
    Ideal for GridSearch, K-Fold, and multi-option experiments.

    Example:
        for depth in [3, 5, 10]:
            with qr.run(tags=["gridsearch", "v1"], params={"depth": depth}) as r:
                model = train(depth)
                qr.log({"score": model.score()}, tag="train", main="score")
                qr.artifact("model.pkl")
    """
    return _RunContextManager(
        tag=tag,
        tags=tags,
        parent=parent,
        cwd=cwd or run_dir,
        command=command,
        params=params or parameters,
        telemetry=telemetry,
    )


def _setup_streams(stdout_path: Path, stderr_path: Path, on_line: Optional[Any] = None):
    global _TEE_STDOUT, _TEE_STDERR
    try:
        _TEE_STDOUT = _TeeStream(sys.stdout, stdout_path, stream_name="stdout.log", on_line=on_line)
        _TEE_STDERR = _TeeStream(sys.stderr, stderr_path, stream_name="stderr.log", on_line=on_line)
        sys.stdout = _TEE_STDOUT
        sys.stderr = _TEE_STDERR
    except Exception:
        pass


def _reset_sdk_state():
    """Reset internal state for testing isolation."""
    global _BUFFERED_METRICS, _BUFFERED_ARTIFACTS, _BUFFERED_DATASETS, _BUFFERED_NOTES, _BUFFERED_PARAMS
    global _BUFFERED_CONFUSION_MATRIX, _BUFFERED_CLASSIFICATION_REPORT, _BUFFERED_TABLES
    global _ACTIVE_RUN_ID, _ACTIVE_RUN_STORAGE, _ACTIVE_RUN_DIR, _ACTIVE_MANIFEST, _IS_FINALIZED
    global _HAS_PREVIOUSLY_FINALIZED, _RUN_STACK, _STREAM_STACK, _ARGPARSE_HOOK_ACTIVE
    global _ACTIVE_TELEMETRY, _ACTIVE_INSPECTOR, _MANAGED_BY_CLI
    _ACTIVE_INSPECTOR = None
    if _ACTIVE_TELEMETRY is not None:
        try:
            _ACTIVE_TELEMETRY.stop()
        except Exception:
            pass
        _ACTIVE_TELEMETRY = None
    for st in _RUN_STACK:
        if getattr(st, "telemetry_monitor", None) is not None:
            try:
                st.telemetry_monitor.stop()
            except Exception:
                pass
            st.telemetry_monitor = None
    _close_metric_handle()
    while _STREAM_STACK and len(_STREAM_STACK._stack) > 0:
        _STREAM_STACK.pop()
    _restore_streams()
    _BUFFERED_METRICS = []
    _BUFFERED_ARTIFACTS = []
    _BUFFERED_DATASETS = []
    _BUFFERED_NOTES = []
    _BUFFERED_PARAMS = {}
    _BUFFERED_CONFUSION_MATRIX = None
    _BUFFERED_CLASSIFICATION_REPORT = None
    _BUFFERED_TABLES = []
    _RUN_STACK = []
    _ACTIVE_RUN_ID = None
    _ACTIVE_RUN_STORAGE = None
    _ACTIVE_RUN_DIR = None
    _ACTIVE_MANIFEST = None
    _MANAGED_BY_CLI = False
    _IS_FINALIZED = False
    _HAS_PREVIOUSLY_FINALIZED = False
    _ARGPARSE_HOOK_ACTIVE = True
    os.environ.pop(ENV_RUN_ID, None)
    os.environ.pop(ENV_RUN_DIR, None)


# ==============================================================================
# Automatic ArgumentParser Hooking (Zero-code parameter capture)
# ==============================================================================

_ORIGINAL_ARGPARSE_PARSE_ARGS: Optional[Any] = None
_ARGPARSE_HOOK_ACTIVE: bool = True


def disable_argparse_autolog() -> None:
    """Disable automatic logging of argparse arguments."""
    global _ARGPARSE_HOOK_ACTIVE
    _ARGPARSE_HOOK_ACTIVE = False


def enable_argparse_autolog() -> None:
    """Enable automatic logging of argparse arguments."""
    global _ARGPARSE_HOOK_ACTIVE
    _ARGPARSE_HOOK_ACTIVE = True


def _install_argparse_hook() -> None:
    """
    Transparently wrap argparse.ArgumentParser.parse_args to automatically capture
    parsed arguments and default values into Runprint experiment tracking.
    """
    global _ORIGINAL_ARGPARSE_PARSE_ARGS
    if os.environ.get("QR_DISABLE_ARGPARSE_HOOK") == "1":
        return
    if _ORIGINAL_ARGPARSE_PARSE_ARGS is not None:
        return

    try:
        import argparse

        _ORIGINAL_ARGPARSE_PARSE_ARGS = argparse.ArgumentParser.parse_args

        def _patched_parse_args(self, *args, **kwargs):
            parsed = _ORIGINAL_ARGPARSE_PARSE_ARGS(self, *args, **kwargs)
            if not _ARGPARSE_HOOK_ACTIVE:
                return parsed
            try:
                if parsed is not None and hasattr(parsed, "__dict__"):
                    arg_dict = {
                        k: v for k, v in vars(parsed).items()
                        if not k.startswith("_") and v is not None
                    }
                    if arg_dict:
                        log_config(arg_dict)
            except Exception:
                pass
            return parsed

        argparse.ArgumentParser.parse_args = _patched_parse_args
    except Exception:
        pass


# Auto-install argparse hook on import unless disabled
_install_argparse_hook()

