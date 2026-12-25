"""
Layer 3: Lazy-Start Hardware/Process Telemetry & Opt-In Hang Watchdog
=====================================================================
Zero external pip dependencies (pure Python stdlib + ctypes):
  - Lazy-start gate (default 1.8s): short/smoke runs incur ~0ms overhead and
    create zero subprocesses or telemetry files.
  - GPU sampling: Direct NVML via ctypes (trusted System32/Program Files path
    first on Windows; `libnvidia-ml.so.1` on Linux) with UUID deduplication
    (sub-ms, 0 subprocesses, 0 pipe buffering, 0 orphans), plus a single
    fallback `nvidia-smi --loop-ms` (Win32 Job Object on Windows; fork-safe
    `posix_spawn` on Linux; automatic buffered-driver one-shot fallback).
  - Process-tree RSS & CPU%: Win32 64-bit ctypes (`CreateToolhelp32Snapshot` +
    `OpenProcess(0x1010)` fallback `0x1000` + `K32GetProcessMemoryInfo` +
    `GetProcessTimes`) on Windows, `/proc` tree walk on Linux. Core-percent CPU%
    scale (`100% = 1 saturated core`), O(1) running summary accumulators.
  - Opt-in Hang/Deadlock Watchdog: establishes CPU baseline before timeout,
    keeps lightweight in-memory NVML GPU check even with `--no-telemetry`,
    monitors stdout/stderr + `metrics.jsonl` `(mtime_ns, size)`.
"""

from __future__ import annotations

import atexit
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from qr.manifest import DiagnosticEntry, TelemetrySummary

DEFAULT_LAZY_DELAY_SECONDS = 1.8
DEFAULT_SAMPLE_INTERVAL_SECONDS = 3.0
_DURATION_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([smhd]?)\s*$", re.IGNORECASE)


def parse_duration_seconds(raw: str) -> float:
    """
    Parse a human duration string (`30s`, `15m`, `2h`, `900`) into positive float seconds.
    Raises ValueError on invalid, non-positive, or non-finite values.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid duration: {raw!r}. Expected e.g. '30s', '15m', '2h', or seconds.")
    m = _DURATION_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid duration: {raw!r}. Expected e.g. '30s', '15m', '2h', or seconds.")
    value = float(m.group(1))
    unit = m.group(2).lower()
    multiplier = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    seconds = value * multiplier
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Duration must be a positive finite number, got: {raw!r}")
    return seconds


def _parse_cuda_visible_devices(
    env_val: Optional[str] = None,
) -> Tuple[str, Set[int], Set[str]]:
    """
    Parse CUDA_VISIBLE_DEVICES per CUDA specification into `(mode, indices, uuids)`:
      - `("all", set(), set())`: unset -> all GPUs visible
      - `("none", set(), set())`: empty / -1 / none / NoDevFiles -> 0 GPUs visible
      - `("filter", indices, uuids)`: match specific indices or GPU/MIG UUIDs;
        a negative token terminates parsing while preserving preceding valid entries
        (e.g. `0,-1` keeps GPU 0).
    """
    if env_val is None:
        env_val = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_val is None:
        return "all", set(), set()
    cleaned = env_val.strip()
    if cleaned == "" or cleaned.lower() in {"-1", "none", "nodevfiles"}:
        return "none", set(), set()
    indices: Set[int] = set()
    uuids: Set[str] = set()
    for part in cleaned.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok.isdigit():
            indices.add(int(tok))
        elif tok.startswith("-") or tok.lower() in {"none", "nodevfiles"}:
            # Per CUDA spec, an invalid/negative device stops parsing further entries
            break
        else:
            uuids.add(tok)
    if not indices and not uuids:
        return "none", set(), set()
    return "filter", indices, uuids


def _parse_optional_float(val: str) -> Optional[float]:
    s = val.strip()
    if not s or s.upper().startswith("[N/A") or s.upper().startswith("[NOT"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _aggregate_gpu_rows(rows: List[Dict[str, Optional[float]]]) -> Optional[Dict[str, Optional[float]]]:
    """
    Aggregate per-GPU measurements into 1 unified multi-GPU tick:
      - `gpu_util`: max utilization across visible GPUs
      - `vram_used_mb` & `vram_total_mb`: sum across visible GPUs (consistent ratio)
      - `power_w`: sum across visible GPUs
      - `temp_c`: max temperature across visible GPUs
    """
    if not rows:
        return None
    utils = [r["gpu_util"] for r in rows if r.get("gpu_util") is not None]
    useds = [r["vram_used_mb"] for r in rows if r.get("vram_used_mb") is not None]
    totals = [r["vram_total_mb"] for r in rows if r.get("vram_total_mb") is not None]
    powers = [r["power_w"] for r in rows if r.get("power_w") is not None]
    temps = [r["temp_c"] for r in rows if r.get("temp_c") is not None]
    if not utils and not useds and not totals:
        return None
    return {
        "gpu_util": round(max(utils), 2) if utils else None,
        "vram_used_mb": round(sum(useds), 2) if useds else None,
        "vram_total_mb": round(sum(totals), 2) if totals else None,
        "power_w": round(sum(powers), 2) if powers else None,
        "temp_c": round(max(temps), 2) if temps else None,
    }


# ==============================================================================
# Primary GPU Collector: Direct NVML via ctypes (0 subprocesses, 0 pipe buffer)
# ==============================================================================


class _NvmlSampler:
    """Direct NVML bindings via stdlib ctypes. Sub-ms sampling, zero subprocesses."""

    def __init__(self) -> None:
        self._lib: Any = None
        self._handles: List[Any] = []
        self._initialized = False
        self._init_nvml()

    def _load_library(self) -> Any:
        import ctypes

        candidates: List[str] = []
        if sys.platform == "win32":
            # Load trusted absolute system paths FIRST to prevent CWD DLL hijacking
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
            candidates = [
                str(Path(sys_root) / "System32" / "nvml.dll"),
                str(Path(prog_files) / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"),
            ]
        elif sys.platform.startswith("linux"):
            candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        else:
            return None

        for path in candidates:
            if sys.platform == "win32" and not Path(path).is_file():
                continue
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        return None

    def _init_nvml(self) -> None:
        import ctypes

        mode, indices, uuids = _parse_cuda_visible_devices()
        if mode == "none":
            return

        lib = self._load_library()
        if lib is None:
            return

        class _NvmlUtilization(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        class _NvmlMemory(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_uint64),
                ("free", ctypes.c_uint64),
                ("used", ctypes.c_uint64),
            ]

        self._UtilStruct = _NvmlUtilization
        self._MemStruct = _NvmlMemory

        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit")
            init_fn.argtypes = []
            init_fn.restype = ctypes.c_int

            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int

            count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(lib, "nvmlDeviceGetCount")
            count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            count_fn.restype = ctypes.c_int

            by_idx = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(lib, "nvmlDeviceGetHandleByIndex")
            by_idx.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            by_idx.restype = ctypes.c_int

            by_uuid = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
            if by_uuid is not None:
                by_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
                by_uuid.restype = ctypes.c_int

            get_uuid = getattr(lib, "nvmlDeviceGetUUID", None)
            if get_uuid is not None:
                get_uuid.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
                get_uuid.restype = ctypes.c_int

            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int

            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int

            if hasattr(lib, "nvmlDeviceGetPowerUsage"):
                lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
                lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int

            if hasattr(lib, "nvmlDeviceGetTemperature"):
                lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
                lib.nvmlDeviceGetTemperature.restype = ctypes.c_int

            class _NvmlProcessInfoV2(ctypes.Structure):
                _fields_ = [
                    ("pid", ctypes.c_uint),
                    ("usedGpuMemory", ctypes.c_uint64),
                    ("gpuInstanceId", ctypes.c_uint),
                    ("computeInstanceId", ctypes.c_uint),
                ]

            self._ProcInfoV2 = _NvmlProcessInfoV2
            self._compute_procs_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            if self._compute_procs_fn is not None:
                self._compute_procs_fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint),
                    ctypes.POINTER(_NvmlProcessInfoV2),
                ]
                self._compute_procs_fn.restype = ctypes.c_int

            if init_fn() != 0:
                return
            self._lib = lib
            self._initialized = True

            count = ctypes.c_uint(0)
            if count_fn(ctypes.byref(count)) != 0 or count.value == 0:
                self.close()
                return

            handles: List[Any] = []
            seen_uuids: Set[str] = set()
            seen_ptrs: Set[int] = set()

            def _add_handle(h: ctypes.c_void_p) -> None:
                if not h.value:
                    return
                ptr_val = int(h.value)
                if ptr_val in seen_ptrs:
                    return
                if get_uuid is not None:
                    buf = ctypes.create_string_buffer(96)
                    if get_uuid(h, buf, 96) == 0:
                        u_str = buf.value.decode("utf-8", errors="ignore")
                        if u_str and u_str in seen_uuids:
                            return
                        if u_str:
                            seen_uuids.add(u_str)
                seen_ptrs.add(ptr_val)
                handles.append(h)

            if mode == "all":
                for i in range(count.value):
                    h = ctypes.c_void_p()
                    if by_idx(i, ctypes.byref(h)) == 0:
                        _add_handle(h)
            else:
                for i in sorted(indices):
                    if i < count.value:
                        h = ctypes.c_void_p()
                        if by_idx(i, ctypes.byref(h)) == 0:
                            _add_handle(h)
                if by_uuid is not None:
                    for u in sorted(uuids):
                        h = ctypes.c_void_p()
                        if by_uuid(u.encode("utf-8"), ctypes.byref(h)) == 0:
                            _add_handle(h)

            if not handles:
                self.close()
                return
            self._handles = handles
        except Exception:
            self.close()

    @property
    def available(self) -> bool:
        return self._initialized and bool(self._handles)

    def sample(self) -> Optional[Dict[str, Optional[float]]]:
        if not self.available or self._lib is None:
            return None
        import ctypes

        rows: List[Dict[str, Optional[float]]] = []
        for h in self._handles:
            util = self._UtilStruct()
            mem = self._MemStruct()
            gpu_util: Optional[float] = None
            vram_used: Optional[float] = None
            vram_total: Optional[float] = None
            power_w: Optional[float] = None
            temp_c: Optional[float] = None

            try:
                if self._lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0:
                    gpu_util = float(util.gpu)
            except Exception:
                pass
            try:
                if self._lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
                    vram_used = mem.used / (1024.0 * 1024.0)
                    vram_total = mem.total / (1024.0 * 1024.0)
            except Exception:
                pass
            try:
                if hasattr(self._lib, "nvmlDeviceGetPowerUsage"):
                    mw = ctypes.c_uint(0)
                    if self._lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(mw)) == 0:
                        power_w = mw.value / 1000.0
            except Exception:
                pass
            try:
                if hasattr(self._lib, "nvmlDeviceGetTemperature"):
                    tc = ctypes.c_uint(0)
                    if self._lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(tc)) == 0:
                        temp_c = float(tc.value)
            except Exception:
                pass

            rows.append(
                {
                    "gpu_util": gpu_util,
                    "vram_used_mb": vram_used,
                    "vram_total_mb": vram_total,
                    "power_w": power_w,
                    "temp_c": temp_c,
                }
            )
        return _aggregate_gpu_rows(rows)

    def has_compute_pids(self, pids: Set[int]) -> Optional[bool]:
        """
        Check whether any PID in `pids` currently holds an active CUDA compute context
        on any visible GPU. Returns None if NVML query is unsupported.
        """
        if not self.available or self._lib is None or self._compute_procs_fn is None or not pids:
            return None
        import ctypes

        try:
            for h in self._handles:
                info_count = ctypes.c_uint(64)
                buf = (self._ProcInfoV2 * 64)()
                rc = self._compute_procs_fn(h, ctypes.byref(info_count), buf)
                if rc == 7 and info_count.value > 64:  # NVML_ERROR_INSUFFICIENT_SIZE
                    n = min(int(info_count.value), 512)
                    info_count = ctypes.c_uint(n)
                    buf = (self._ProcInfoV2 * n)()
                    rc = self._compute_procs_fn(h, ctypes.byref(info_count), buf)
                if rc == 0:
                    for idx in range(int(info_count.value)):
                        if int(buf[idx].pid) in pids:
                            return True
            return False
        except Exception:
            return None

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
        self._initialized = False
        self._handles = []
        self._lib = None


# ==============================================================================
# Fallback GPU Collector: Single `nvidia-smi --loop-ms` (Win32 Job / POSIX spawn)
# ==============================================================================


def _attach_win32_kill_on_close_job(proc: subprocess.Popen) -> Optional[Any]:
    """Bind a child process to a Win32 Job Object with KILL_ON_JOB_CLOSE (no orphans)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_set = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        proc_handle = getattr(proc, "_handle", None)
        if not ok_set or not proc_handle or not kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc_handle))):
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


class _NvidiaSmiLoopSampler:
    """
    Fallback GPU sampler using one persistent `nvidia-smi --loop-ms` process
    with raw unbuffered `os.read`, Win32 Job Object binding on Windows, fork-safe
    `posix_spawn` on Linux (no `preexec_fn`!), and bounded buffered-driver fallback.
    """

    _QUERY_FIELDS = "index,uuid,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"

    def __init__(self, interval: float = DEFAULT_SAMPLE_INTERVAL_SECONDS, smi_path: Optional[str] = None) -> None:
        self._interval = max(0.1, float(interval))
        self._mode, self._indices, self._uuids = _parse_cuda_visible_devices()
        self._smi_path = smi_path if smi_path is not None else (None if self._mode == "none" else shutil.which("nvidia-smi"))
        self._proc: Optional[subprocess.Popen] = None
        self._job_handle: Optional[Any] = None
        self._reader: Optional[threading.Thread] = None
        self._proc_lock = threading.Lock()
        self._data_lock = threading.Lock()
        self._closed = False
        self._latest_by_gpu: Dict[str, Dict[str, Optional[float]]] = {}
        self._received_any = False
        self._started_at: float = 0.0
        self._oneshot_fallback = False
        self._oneshot_failures = 0

        if self._smi_path and self._mode != "none":
            self._spawn_loop()
            atexit.register(self.close)

    @property
    def available(self) -> bool:
        return bool(self._smi_path) and self._mode != "none" and not self._closed

    def _spawn_loop(self) -> None:
        loop_ms = max(500, int(round(self._interval * 1000)))
        cmd = [
            str(self._smi_path),
            f"--query-gpu={self._QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
            f"--loop-ms={loop_ms}",
        ]
        # Never use `preexec_fn` on Linux (multithreaded fork deadlock hazard); rely on posix_spawn + close()
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        with self._proc_lock:
            if self._closed:
                return
            try:
                proc = subprocess.Popen(cmd, **kwargs)
            except OSError:
                self._smi_path = None
                return
            self._proc = proc
            self._started_at = time.monotonic()
            if sys.platform == "win32":
                self._job_handle = _attach_win32_kill_on_close_job(proc)
            assert proc.stdout is not None
            self._reader = threading.Thread(
                target=self._read_loop,
                args=(proc.stdout,),
                daemon=True,
            )
            self._reader.start()

    def _ingest_csv_line(self, line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            return
        idx_str, uuid_str = parts[0], parts[1]
        if self._mode == "filter":
            matched = False
            if idx_str.isdigit() and int(idx_str) in self._indices:
                matched = True
            elif uuid_str in self._uuids:
                matched = True
            if not matched:
                return
        key = uuid_str or idx_str
        row = {
            "gpu_util": _parse_optional_float(parts[2]),
            "vram_used_mb": _parse_optional_float(parts[3]),
            "vram_total_mb": _parse_optional_float(parts[4]),
            "power_w": _parse_optional_float(parts[5]),
            "temp_c": _parse_optional_float(parts[6]),
        }
        with self._data_lock:
            self._latest_by_gpu[key] = row
            self._received_any = True

    def _read_loop(self, pipe: Any) -> None:
        fd = pipe.fileno()
        buf = b""
        try:
            while not self._closed:
                try:
                    chunk = os.read(fd, 4096)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if text:
                        self._ingest_csv_line(text)
            if buf:
                text = buf.decode("utf-8", errors="replace").strip()
                if text:
                    self._ingest_csv_line(text)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _sample_oneshot(self) -> Optional[Dict[str, Optional[float]]]:
        if not self._smi_path or self._closed:
            return None
        cmd = [
            str(self._smi_path),
            f"--query-gpu={self._QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "timeout": 2.0,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            res = subprocess.run(cmd, **kwargs)
            if self._closed or res.returncode != 0:
                self._oneshot_failures += 1
                if self._oneshot_failures >= 3:
                    self._smi_path = None
                return None
            self._oneshot_failures = 0
            with self._data_lock:
                self._latest_by_gpu.clear()
            for line in (res.stdout or "").splitlines():
                if line.strip():
                    self._ingest_csv_line(line.strip())
            with self._data_lock:
                return _aggregate_gpu_rows(list(self._latest_by_gpu.values()))
        except Exception:
            self._oneshot_failures += 1
            if self._oneshot_failures >= 3:
                self._smi_path = None
            return None

    def _kill_loop_proc(self) -> None:
        proc: Optional[subprocess.Popen] = None
        reader: Optional[threading.Thread] = None
        job_handle: Optional[Any] = None
        with self._proc_lock:
            proc = self._proc
            reader = self._reader
            job_handle = self._job_handle
            self._proc = None
            self._reader = None
            self._job_handle = None

        if proc is not None:
            # Kill process FIRST so blocked os.read() unblocks cleanly
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.5)
        # Only close pipe if reader thread already exited (avoids FD-reuse race)
        if proc is not None and proc.stdout is not None and (reader is None or not reader.is_alive()):
            try:
                proc.stdout.close()
            except Exception:
                pass
        if job_handle is not None and sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                kernel32.CloseHandle(job_handle)
            except Exception:
                pass

    def sample(self) -> Optional[Dict[str, Optional[float]]]:
        if not self.available:
            return None
        if self._oneshot_fallback:
            return self._sample_oneshot()

        with self._data_lock:
            if self._received_any:
                return _aggregate_gpu_rows(list(self._latest_by_gpu.values()))

        # Detect C-stdio 4KB block-buffered silence and switch seamlessly to one-shot
        if self._started_at > 0 and (time.monotonic() - self._started_at) >= max(3.0, 2.0 * self._interval + 2.0):
            self._kill_loop_proc()
            self._oneshot_fallback = True
            return self._sample_oneshot()

        return None

    def close(self) -> None:
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        self._kill_loop_proc()


def _create_default_gpu_sampler(interval: float, *, nvml_only: bool = False) -> Optional[Any]:
    """Create NVML ctypes sampler first, optionally falling back to nvidia-smi loop sampler."""
    mode, _, _ = _parse_cuda_visible_devices()
    if mode == "none":
        return None
    if os.environ.get("QR_TELEMETRY_FORCE_SMI") != "1":
        nvml = _NvmlSampler()
        if nvml.available:
            return nvml
    if nvml_only:
        return None
    smi = _NvidiaSmiLoopSampler(interval=interval)
    if smi.available:
        return smi
    return None


# ==============================================================================
# Zero-Dependency Process-Tree RSS & CPU% Sampler (Windows 64-bit ctypes & Linux /proc)
# ==============================================================================


class _ProcessTreeSampler:
    """
    Samples resident memory (MB) and CPU core-percent (`100% = 1 saturated core`)
    across `root_pid` and all descendant processes without `psutil`.
    Tracks CPU per `(pid, start_key)` so exiting workers never cause negative deltas.
    """

    def __init__(self, root_pid: int) -> None:
        self._root_pid = int(root_pid)
        self._prev_cpu: Dict[Tuple[int, int], float] = {}
        self._prev_wall: Optional[float] = None
        self._last_pids: Set[int] = {self._root_pid}
        self._win_ready = False
        if sys.platform == "win32":
            self._init_win32()

    def _init_win32(self) -> None:
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            class _FILETIME(ctypes.Structure):
                _fields_ = [
                    ("dwLowDateTime", wintypes.DWORD),
                    ("dwHighDateTime", wintypes.DWORD),
                ]

            class _PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.GetProcessTimes.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME),
            ]
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
            kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
            kernel32.Process32FirstW.restype = wintypes.BOOL
            kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
            kernel32.Process32NextW.restype = wintypes.BOOL

            mem_fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if mem_fn is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                mem_fn = psapi.GetProcessMemoryInfo
            mem_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            mem_fn.restype = wintypes.BOOL

            self._kernel32 = kernel32
            self._mem_fn = mem_fn
            self._PMC = _PROCESS_MEMORY_COUNTERS
            self._FT = _FILETIME
            self._PE32W = _PROCESSENTRY32W
            self._win_ready = True
        except Exception:
            self._win_ready = False

    def _collect_win32_tree(self) -> List[Tuple[int, int, Optional[float], Optional[float]]]:
        """Returns list of `(pid, creation_100ns, rss_bytes_or_None, cpu_seconds_or_None)`."""
        if not self._win_ready:
            return []
        import ctypes

        INVALID_HANDLE = ctypes.c_void_p(-1).value
        pids: Set[int] = {self._root_pid}

        snap = self._kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snap and snap != INVALID_HANDLE:
            try:
                children_map: Dict[int, List[int]] = {}
                pe = self._PE32W()
                pe.dwSize = ctypes.sizeof(pe)
                if self._kernel32.Process32FirstW(snap, ctypes.byref(pe)):
                    while True:
                        children_map.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                        if not self._kernel32.Process32NextW(snap, ctypes.byref(pe)):
                            break
                queue: Deque[int] = deque([self._root_pid])
                while queue:
                    cur = queue.popleft()
                    for child in children_map.get(cur, ()):
                        if child not in pids:
                            pids.add(child)
                            queue.append(child)
            finally:
                self._kernel32.CloseHandle(snap)

        out: List[Tuple[int, int, Optional[float], Optional[float]]] = []
        for pid in pids:
            # Try PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ (0x1010) first, fallback 0x1000
            handle = self._kernel32.OpenProcess(0x1010, False, pid)
            if not handle:
                handle = self._kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                continue
            try:
                pmc = self._PMC()
                pmc.cb = ctypes.sizeof(pmc)
                rss_bytes: Optional[float] = None
                if self._mem_fn(handle, ctypes.byref(pmc), pmc.cb):
                    rss_bytes = float(pmc.WorkingSetSize)

                ft_create, ft_exit, ft_kernel, ft_user = self._FT(), self._FT(), self._FT(), self._FT()
                create_key = 0
                cpu_secs: Optional[float] = None
                if self._kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(ft_create),
                    ctypes.byref(ft_exit),
                    ctypes.byref(ft_kernel),
                    ctypes.byref(ft_user),
                ):
                    create_key = (ft_create.dwHighDateTime << 32) | ft_create.dwLowDateTime
                    kernel_100ns = (ft_kernel.dwHighDateTime << 32) | ft_kernel.dwLowDateTime
                    user_100ns = (ft_user.dwHighDateTime << 32) | ft_user.dwLowDateTime
                    cpu_secs = (kernel_100ns + user_100ns) / 1e7
                # Skip handles where BOTH memory and CPU queries failed (avoids synthetic 0.0)
                if rss_bytes is not None or cpu_secs is not None:
                    out.append((pid, create_key, rss_bytes, cpu_secs))
            finally:
                self._kernel32.CloseHandle(handle)
        return out

    def _collect_linux_tree(self) -> List[Tuple[int, int, Optional[float], Optional[float]]]:
        """Walk /proc/[0-9]*/stat (safe against spaces/parens in comm) for root + descendants."""
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return []
        try:
            clk_tck = float(os.sysconf("SC_CLK_TCK"))
        except (AttributeError, ValueError, OSError):
            clk_tck = 100.0

        stat_info: Dict[int, Tuple[int, int, float]] = {}  # pid -> (ppid, starttime, cpu_secs)
        children_map: Dict[int, List[int]] = {}
        try:
            for entry in proc_root.iterdir():
                name = entry.name
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    raw = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rparen = raw.rfind(")")
                if rparen == -1:
                    continue
                fields = raw[rparen + 2 :].split()
                if len(fields) < 20:
                    continue
                try:
                    ppid = int(fields[1])
                    utime = int(fields[11])
                    stime = int(fields[12])
                    starttime = int(fields[19])
                except ValueError:
                    continue
                stat_info[pid] = (ppid, starttime, (utime + stime) / clk_tck)
                children_map.setdefault(ppid, []).append(pid)
        except OSError:
            return []

        if self._root_pid not in stat_info:
            return []

        tree_pids: Set[int] = {self._root_pid}
        queue: Deque[int] = deque([self._root_pid])
        while queue:
            cur = queue.popleft()
            for ch in children_map.get(cur, ()):
                if ch not in tree_pids:
                    tree_pids.add(ch)
                    queue.append(ch)

        out: List[Tuple[int, int, Optional[float], Optional[float]]] = []
        for pid in tree_pids:
            info = stat_info.get(pid)
            if info is None:
                continue
            _, starttime, cpu_secs = info
            rss_bytes: Optional[float] = None
            try:
                status_txt = (proc_root / str(pid) / "status").read_text(encoding="utf-8", errors="ignore")
                for ln in status_txt.splitlines():
                    if ln.startswith("VmRSS:"):
                        parts = ln.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            rss_bytes = float(int(parts[1]) * 1024)
                        break
            except OSError:
                pass
            out.append((pid, starttime, rss_bytes, cpu_secs))
        return out

    def sample(self) -> Tuple[Optional[float], Optional[float]]:
        """Return `(rss_mb, cpu_core_pct)`. Sample 0 returns `cpu_core_pct=None`."""
        now = time.monotonic()
        if sys.platform == "win32":
            rows = self._collect_win32_tree()
        elif sys.platform.startswith("linux"):
            rows = self._collect_linux_tree()
        else:
            return None, None

        if not rows:
            return None, None

        self._last_pids = {r[0] for r in rows}
        rss_vals = [r[2] for r in rows if r[2] is not None]
        rss_mb = round(sum(rss_vals) / (1024.0 * 1024.0), 2) if rss_vals else None

        curr_cpu: Dict[Tuple[int, int], float] = {
            (r[0], r[1]): r[3] for r in rows if r[3] is not None
        }
        cpu_pct: Optional[float] = None
        if self._prev_wall is not None and curr_cpu:
            wall_delta = now - self._prev_wall
            if wall_delta > 0.05:
                cpu_delta = 0.0
                matched_any = False
                for key, curr_val in curr_cpu.items():
                    prev_val = self._prev_cpu.get(key)
                    if prev_val is not None:
                        matched_any = True
                        if curr_val >= prev_val:
                            cpu_delta += curr_val - prev_val
                if matched_any:
                    cpu_pct = round((cpu_delta / wall_delta) * 100.0, 2)

        if curr_cpu:
            self._prev_cpu = curr_cpu
            self._prev_wall = now
        return rss_mb, cpu_pct


# ==============================================================================
# Layer 3 Monitor: Lazy-Start Telemetry + Decoupled Opt-In Hang Watchdog
# ==============================================================================


def _parse_finite_env_float(var_name: str, default: float, min_val: float = 0.0) -> float:
    raw = os.environ.get(var_name)
    if raw is None:
        return default
    try:
        val = float(raw)
        if not math.isfinite(val) or val < min_val:
            return default
        return val
    except ValueError:
        return default


class TelemetryMonitor:
    """
    Lazy-start background telemetry & hang watchdog.
    - Waits `lazy_delay` (default 1.8s) before initializing GPU/process sampling.
    - Keeps lightweight in-memory NVML GPU check when `hang_timeout` is active with
      `--no-telemetry` (so GPU-bound runs aren't falsely killed on low CPU%).
    - Uses O(1) running accumulators and strictly thread-safe shutdown (zero NVML UAF).
    - Creates `telemetry.jsonl` lazily only when the first actual sample is written.
    """

    def __init__(
        self,
        telemetry_path: Path,
        *,
        lazy_delay: Optional[float] = None,
        interval: Optional[float] = None,
        enable_hardware_sampling: bool = True,
        hang_timeout: Optional[float] = None,
        hang_action: str = "warn",
        hang_kill_event: Optional[threading.Event] = None,
        metrics_path: Optional[Path] = None,
        gpu_sampler_factory: Optional[Callable[[float], Optional[Any]]] = None,
        proc_sampler_factory: Optional[Callable[[int], Optional[Any]]] = None,
    ) -> None:
        if lazy_delay is None:
            lazy_delay = _parse_finite_env_float("QR_TELEMETRY_DELAY", DEFAULT_LAZY_DELAY_SECONDS, min_val=0.0)
        if interval is None:
            interval = _parse_finite_env_float("QR_TELEMETRY_INTERVAL", DEFAULT_SAMPLE_INTERVAL_SECONDS, min_val=0.05)

        self.telemetry_path = telemetry_path
        self.lazy_delay = max(0.0, float(lazy_delay)) if math.isfinite(float(lazy_delay)) else DEFAULT_LAZY_DELAY_SECONDS
        self.interval = max(0.05, float(interval)) if math.isfinite(float(interval)) else DEFAULT_SAMPLE_INTERVAL_SECONDS
        self.enable_hardware_sampling = bool(enable_hardware_sampling)
        self.hang_timeout = float(hang_timeout) if hang_timeout is not None else None
        self.hang_action = hang_action if hang_action in ("warn", "kill") else "warn"
        self.hang_kill_event = hang_kill_event
        self.metrics_path = metrics_path
        self._custom_gpu_factory = gpu_sampler_factory
        self._proc_sampler_factory = proc_sampler_factory or _ProcessTreeSampler

        self._pid: Optional[int] = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._start_mono: float = 0.0
        self._last_activity: float = time.monotonic()
        self._last_metrics_sig: Optional[Tuple[int, int]] = None
        self._tick_sleep: float = self.interval

        self._gpu_sampler: Optional[Any] = None
        self._proc_sampler: Optional[Any] = None
        self._gpu_initialized = False
        self._fh: Optional[Any] = None
        self._wrote_file = False

        # O(1) running summary accumulators (no unbounded lists on multi-day jobs)
        self._samples_count = 0
        self._gpu_util_sum = 0.0
        self._gpu_util_count = 0
        self._gpu_util_max: Optional[float] = None
        self._vram_peak: Optional[float] = None
        self._vram_total: Optional[float] = None
        self._power_sum = 0.0
        self._power_count = 0
        self._temp_max: Optional[float] = None
        self._rss_peak: Optional[float] = None
        self._cpu_pct_sum = 0.0
        self._cpu_pct_count = 0

        self._recent_idle_gpu: Deque[bool] = deque(maxlen=3)
        self._recent_idle_cpu: Deque[bool] = deque(maxlen=3)
        self._last_proc_on_gpu: Optional[bool] = None
        self._hung_triggered = False
        self._diagnostics: List[DiagnosticEntry] = []

    def notify_activity(self) -> None:
        """Lock-free activity timestamp update called on every stdout/stderr chunk."""
        self._last_activity = time.monotonic()

    def start(self, pid: int) -> None:
        """Start lazy-start monitor thread for `pid` (idempotent)."""
        if not self.enable_hardware_sampling and self.hang_timeout is None:
            return
        with self._state_lock:
            if self._thread is not None or self._stop_event.is_set():
                return
            self._pid = int(pid)
            self._start_mono = time.monotonic()
            self._last_activity = self._start_mono
            self._last_metrics_sig = self._stat_metrics()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def _stat_metrics(self) -> Optional[Tuple[int, int]]:
        if not self.metrics_path:
            return None
        try:
            st = self.metrics_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _check_metrics_activity(self) -> None:
        sig = self._stat_metrics()
        if sig is not None and sig != self._last_metrics_sig:
            self._last_metrics_sig = sig
            self._last_activity = time.monotonic()

    def _ensure_proc_sampler(self) -> None:
        if self._proc_sampler is not None or self._stop_event.is_set():
            return
        with self._io_lock:
            if self._proc_sampler is None and not self._stop_event.is_set() and self._pid is not None:
                try:
                    self._proc_sampler = self._proc_sampler_factory(self._pid)
                except Exception:
                    self._proc_sampler = None

    def _ensure_gpu_sampler(self, *, nvml_only: bool = False) -> None:
        if self._gpu_initialized or self._stop_event.is_set():
            return
        with self._io_lock:
            if self._gpu_initialized or self._stop_event.is_set():
                return
            try:
                if self._custom_gpu_factory is not None:
                    self._gpu_sampler = self._custom_gpu_factory(self.interval)
                else:
                    self._gpu_sampler = _create_default_gpu_sampler(self.interval, nvml_only=nvml_only)
            except Exception:
                self._gpu_sampler = None
            self._gpu_initialized = True

    def _cleanup_resources(self) -> None:
        """Close GPU sampler and telemetry file handle strictly under `_io_lock` (prevents NVML UAF & FD leak)."""
        with self._io_lock:
            gpu_sampler = self._gpu_sampler
            self._gpu_sampler = None
            fh = self._fh
            self._fh = None
            if gpu_sampler is not None:
                try:
                    gpu_sampler.close()
                except Exception:
                    pass
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

    def _write_sample(self, record: Dict[str, Any]) -> None:
        with self._io_lock:
            if self._stop_event.is_set():
                return
            try:
                if self._fh is None:
                    self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                    self._fh = open(self.telemetry_path, "a", encoding="utf-8")
                    self._wrote_file = True
                self._fh.write(json.dumps(record, allow_nan=False) + "\n")
                self._fh.flush()
            except Exception:
                pass

    def _record_tick(self) -> Tuple[Optional[Dict[str, Optional[float]]], Optional[float]]:
        gpu_data: Optional[Dict[str, Optional[float]]] = None
        proc_on_gpu: Optional[bool] = None
        with self._io_lock:
            if self._stop_event.is_set():
                return None, None
            if self._gpu_sampler is not None:
                try:
                    gpu_data = self._gpu_sampler.sample()
                except Exception:
                    gpu_data = None
                if gpu_data is not None and hasattr(self._gpu_sampler, "has_compute_pids"):
                    tracked_pids = (
                        getattr(self._proc_sampler, "_last_pids", None)
                        or ({self._pid} if self._pid is not None else set())
                    )
                    try:
                        proc_on_gpu = self._gpu_sampler.has_compute_pids(tracked_pids)
                    except Exception:
                        proc_on_gpu = None
        self._last_proc_on_gpu = proc_on_gpu

        rss_mb: Optional[float] = None
        cpu_pct: Optional[float] = None
        if self._proc_sampler is not None and not self._stop_event.is_set():
            try:
                rss_mb, cpu_pct = self._proc_sampler.sample()
            except Exception:
                rss_mb, cpu_pct = None, None

        if not self.enable_hardware_sampling:
            return gpu_data, cpu_pct

        # Avoid creating empty telemetry.jsonl on platforms with zero readable sensors
        if gpu_data is None and rss_mb is None and cpu_pct is None:
            return None, None

        elapsed = round(time.monotonic() - self._start_mono, 2)
        record: Dict[str, Any] = {
            "t": elapsed,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if gpu_data:
            for k in ("gpu_util", "vram_used_mb", "vram_total_mb", "power_w", "temp_c"):
                if gpu_data.get(k) is not None:
                    record[k] = gpu_data[k]
        if rss_mb is not None:
            record["rss_mb"] = rss_mb
        if cpu_pct is not None:
            record["cpu_pct"] = cpu_pct

        self._write_sample(record)

        with self._state_lock:
            self._samples_count += 1
            if gpu_data:
                if gpu_data.get("gpu_util") is not None:
                    u = float(gpu_data["gpu_util"])
                    self._gpu_util_sum += u
                    self._gpu_util_count += 1
                    self._gpu_util_max = u if self._gpu_util_max is None else max(self._gpu_util_max, u)
                if gpu_data.get("vram_used_mb") is not None:
                    v = float(gpu_data["vram_used_mb"])
                    self._vram_peak = v if self._vram_peak is None else max(self._vram_peak, v)
                if gpu_data.get("vram_total_mb") is not None:
                    self._vram_total = float(gpu_data["vram_total_mb"])
                if gpu_data.get("power_w") is not None:
                    self._power_sum += float(gpu_data["power_w"])
                    self._power_count += 1
                if gpu_data.get("temp_c") is not None:
                    t = float(gpu_data["temp_c"])
                    self._temp_max = t if self._temp_max is None else max(self._temp_max, t)
            if rss_mb is not None:
                self._rss_peak = rss_mb if self._rss_peak is None else max(self._rss_peak, rss_mb)
            if cpu_pct is not None:
                self._cpu_pct_sum += cpu_pct
                self._cpu_pct_count += 1

        return gpu_data, cpu_pct

    def _evaluate_watchdog(
        self,
        gpu_data: Optional[Dict[str, Optional[float]]],
        cpu_pct: Optional[float],
    ) -> None:
        if self.hang_timeout is None or self._hung_triggered or self._stop_event.is_set():
            return

        self._check_metrics_activity()

        # Only treat device-wide GPU util as this process's activity if the process actually
        # uses the GPU (or if per-PID GPU check is unavailable, e.g. mock/nvidia-smi fallback).
        # Prevents desktop/browser GPU usage (~10% on Windows) from masking a hung CPU process.
        if gpu_data and gpu_data.get("gpu_util") is not None and self._last_proc_on_gpu is not False:
            self._recent_idle_gpu.append(float(gpu_data["gpu_util"]) < 2.0)
        if cpu_pct is not None:
            self._recent_idle_cpu.append(float(cpu_pct) < 2.0)

        idle_seconds = time.monotonic() - self._last_activity
        if idle_seconds < self.hang_timeout:
            return

        req_samples = min(3, max(1, int(self.hang_timeout // max(self._tick_sleep, 0.1))))

        has_gpu_signal = len(self._recent_idle_gpu) > 0
        if has_gpu_signal:
            is_idle = len(self._recent_idle_gpu) >= req_samples and all(
                list(self._recent_idle_gpu)[-req_samples:]
            )
        elif len(self._recent_idle_cpu) > 0:
            # On CPU-only hosts, never kill an actively computing silent CPU process
            is_idle = len(self._recent_idle_cpu) >= req_samples and all(
                list(self._recent_idle_cpu)[-req_samples:]
            )
        elif self._proc_sampler is not None and (sys.platform == "win32" or sys.platform.startswith("linux")):
            # Sample 0 hasn't established a CPU delta yet -> wait one tick instead of blind kill
            return
        else:
            # Platforms with no hardware sensors (e.g. macOS CPU-only): rely on silence duration
            is_idle = True

        if not is_idle:
            return

        self._hung_triggered = True
        severity = "fatal" if self.hang_action == "kill" else "warning"
        action_note = "Terminated process tree." if self.hang_action == "kill" else "Warning recorded (process left running)."
        summary = (
            f"Silent Hang / Deadlock Detected: no stdout/stderr/metrics activity for "
            f"{idle_seconds:.1f}s (threshold={self.hang_timeout:.1f}s). {action_note}"
        )
        diag = DiagnosticEntry(
            category="hung_deadlock",
            severity=severity,
            source="telemetry.jsonl",
            summary=summary,
            matched_text=f"idle_seconds={idle_seconds:.1f}s, action={self.hang_action}",
            remediation_hints=[
                "Check for PyTorch DDP barrier mismatch, NCCL collective hang, or stuck DataLoader worker.",
                "Run with `TORCH_DISTRIBUTED_DEBUG=DETAIL` or `python -X faulthandler` to dump blocked stacks.",
            ],
        )
        with self._state_lock:
            self._diagnostics.append(diag)

        if self.hang_action == "warn":
            try:
                print(f"\n[qr watchdog warning] {summary}", file=sys.stderr, flush=True)
            except Exception:
                pass
        elif self.hang_action == "kill" and self.hang_kill_event is not None:
            self.hang_kill_event.set()

    def _run_loop(self) -> None:
        try:
            # When watchdog is active, establish CPU baseline BEFORE hang_timeout expires
            if self.hang_timeout is not None:
                self._tick_sleep = min(self.interval, max(0.1, self.hang_timeout / 3.0))
                initial_wait = min(self.lazy_delay, self._tick_sleep)
            else:
                self._tick_sleep = self.interval
                initial_wait = self.lazy_delay

            if initial_wait > 0 and self._stop_event.wait(timeout=initial_wait):
                return

            while not self._stop_event.is_set():
                elapsed = time.monotonic() - self._start_mono
                gpu_data: Optional[Dict[str, Optional[float]]] = None
                cpu_pct: Optional[float] = None

                if self.hang_timeout is not None or (self.enable_hardware_sampling and elapsed >= self.lazy_delay):
                    self._ensure_proc_sampler()

                if self.enable_hardware_sampling and elapsed >= self.lazy_delay:
                    self._ensure_gpu_sampler(nvml_only=False)
                elif self.hang_timeout is not None and not self._gpu_initialized:
                    # Watchdog-only mode (`--no-telemetry --hang-timeout`): keep lightweight
                    # in-memory NVML GPU check (0 subprocesses, 0 file writes) so GPU-bound
                    # jobs aren't falsely killed on low CPU%.
                    self._ensure_gpu_sampler(nvml_only=True)

                if self._proc_sampler is not None or self._gpu_sampler is not None:
                    gpu_data, cpu_pct = self._record_tick()

                if self.hang_timeout is not None:
                    self._evaluate_watchdog(gpu_data, cpu_pct)
                    if self._hung_triggered and self.hang_action == "kill":
                        return

                if self._stop_event.wait(timeout=self._tick_sleep):
                    return
        finally:
            self._cleanup_resources()

    def stop(self) -> Tuple[Optional[TelemetrySummary], List[DiagnosticEntry], bool]:
        """
        Stop background sampling cleanly (idempotent), wait for worker cleanup
        (preventing NVML shutdown UAF), and return `(summary, diagnostics, wrote_file)`.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

        # Only force cleanup here if worker never started or has definitively exited
        if thread is None or not thread.is_alive():
            self._cleanup_resources()

        return self.build_results()

    def build_results(self) -> Tuple[Optional[TelemetrySummary], List[DiagnosticEntry], bool]:
        """Compute final TelemetrySummary and any derived telemetry diagnostics."""
        with self._state_lock:
            diags = list(self._diagnostics)
            if self._samples_count == 0 and not self._hung_triggered:
                return None, diags, False

            gpu_avg = (self._gpu_util_sum / self._gpu_util_count) if self._gpu_util_count > 0 else None
            gpu_max = self._gpu_util_max
            power_avg = (self._power_sum / self._power_count) if self._power_count > 0 else None
            cpu_avg = (self._cpu_pct_sum / self._cpu_pct_count) if self._cpu_pct_count > 0 else None

            dl_bottleneck = bool(
                self._samples_count >= 5
                and gpu_avg is not None
                and cpu_avg is not None
                and cpu_avg >= 85.0
                and gpu_avg <= 30.0
            )

            summary = TelemetrySummary(
                samples_count=self._samples_count,
                sample_interval_seconds=self.interval if self._samples_count > 0 else None,
                gpu_util_avg=gpu_avg,
                gpu_util_max=gpu_max,
                vram_peak_mb=self._vram_peak,
                vram_total_mb=self._vram_total,
                gpu_power_avg_w=power_avg,
                gpu_temp_max_c=self._temp_max,
                process_rss_peak_mb=self._rss_peak,
                process_cpu_avg_pct=cpu_avg,
                dataloader_bottleneck=dl_bottleneck,
                hung_detected=self._hung_triggered,
            )

            if dl_bottleneck and not any(d.category == "dataloader_bottleneck" for d in diags):
                diags.append(
                    DiagnosticEntry(
                        category="dataloader_bottleneck",
                        severity="warning",
                        source="telemetry.jsonl",
                        summary=(
                            f"DataLoader / CPU Bottleneck Suspected: avg CPU={summary.process_cpu_avg_pct:.1f}% "
                            f"while avg GPU util={summary.gpu_util_avg:.1f}% across {self._samples_count} samples"
                        ),
                        matched_text=f"cpu_avg={summary.process_cpu_avg_pct}%, gpu_avg={summary.gpu_util_avg}%",
                        remediation_hints=[
                            "Increase DataLoader `num_workers`, enable `pin_memory=True` and `persistent_workers=True`.",
                            "Pre-tokenize/cache expensive CPU preprocessing transforms to disk.",
                        ],
                    )
                )

            return summary, diags, self._wrote_file
