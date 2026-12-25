"""
Hardware Snapshot Collector
===========================
Detects system CPU, available RAM, GPU model, GPU driver, and CUDA environment.
Caches static host hardware specs across runs (24h TTL, bypassable via QR_NO_CACHE=1).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qr.cache import get_user_cache_dir, is_cache_disabled, read_json_cache, write_json_cache_atomic
from qr.manifest import HardwareSnapshot

_HW_CACHE_TTL_SECONDS = 86400.0  # 24 hours
_HW_LOCK = threading.Lock()
_HW_MEM_CACHE: Dict[str, Tuple[float, HardwareSnapshot]] = {}


def _clear_caches() -> None:
    """Clear in-memory hardware snapshot cache (intended for unit tests)."""
    with _HW_LOCK:
        _HW_MEM_CACHE.clear()


def _hardware_cache_key() -> str:
    """
    Build O(1) cache key capturing host identity, GPU visibility env vars, and active
    PATH/CUDA/conda environment (avoids 35ms Windows PATH walk via shutil.which on every hit).
    """
    path_digest = hashlib.sha256(
        os.environ.get("PATH", "").encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    return "|".join(
        [
            platform.node(),
            platform.platform(),
            os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            os.environ.get("NVIDIA_VISIBLE_DEVICES", ""),
            os.environ.get("HIP_VISIBLE_DEVICES", ""),
            os.environ.get("ROCR_VISIBLE_DEVICES", ""),
            os.environ.get("CUDA_HOME", ""),
            os.environ.get("CUDA_PATH", ""),
            os.environ.get("CONDA_PREFIX", ""),
            os.environ.get("VIRTUAL_ENV", ""),
            path_digest,
        ]
    )


def _get_ram_gb() -> Optional[float]:
    """Retrieve total system RAM in GB across platforms."""
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 2)
        elif platform.system() == "Linux":
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return None


def _normalize_ps_list(val: Any) -> List[dict]:
    if val is None:
        return []
    if isinstance(val, list):
        return [item for item in val if isinstance(item, dict)]
    if isinstance(val, dict):
        return [val]
    return []


def _query_windows_cim_bundle(include_video: bool) -> Dict[str, Any]:
    """
    Collect CPU, RAM, and optional fallback GPU specs in a single PowerShell CIM call.
    Avoids scanning Win32_PnPSignedDriver (which adds >2s overhead per run).
    """
    parts = [
        "cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L3CacheSize, SocketDesignation)",
        "ram = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed, ConfiguredClockSpeed, FormFactor, PartNumber, Manufacturer)",
    ]
    if include_video:
        parts.append(
            "gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM)"
        )
    ps_script = "@{ " + "; ".join(parts) + " } | ConvertTo-Json -Depth 4 -Compress"
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    return {}


def _parse_windows_cpu(cpu_raw: Any) -> Optional[dict]:
    items = _normalize_ps_list(cpu_raw)
    if not items:
        return None
    data = items[0]
    cores = data.get("NumberOfCores")
    threads = data.get("NumberOfLogicalProcessors")
    return {
        "model": (data.get("Name") or "").strip(),
        "physical_cores": cores,
        "logical_processors": threads,
        "logical_threads": threads,
        "max_clock_mhz": data.get("MaxClockSpeed"),
        "l3_cache_kb": data.get("L3CacheSize"),
        "socket": data.get("SocketDesignation"),
    }


def _parse_windows_ram(ram_raw: Any) -> Optional[dict]:
    modules_raw = _normalize_ps_list(ram_raw)
    if not modules_raw:
        return None
    total_cap_bytes = sum(int(m.get("Capacity") or 0) for m in modules_raw)
    speeds = [
        m.get("ConfiguredClockSpeed") or m.get("Speed")
        for m in modules_raw
        if (m.get("ConfiguredClockSpeed") or m.get("Speed"))
    ]
    bus_mhz = speeds[0] if speeds else None
    parts = [str(m.get("PartNumber")).strip() for m in modules_raw if m.get("PartNumber")]

    module_list = []
    for idx, m in enumerate(modules_raw):
        cap_gb = round(int(m.get("Capacity") or 0) / (1024 ** 3), 1)
        sp = m.get("ConfiguredClockSpeed") or m.get("Speed")
        part = str(m.get("PartNumber") or "").strip()
        mfg = str(m.get("Manufacturer") or "").strip()
        module_list.append(
            {
                "slot": idx + 1,
                "capacity_gb": cap_gb,
                "speed_mhz": sp,
                "part_number": part,
                "manufacturer": mfg,
            }
        )

    return {
        "total_bytes": total_cap_bytes,
        "total_gb": round(total_cap_bytes / (1024 ** 3), 1),
        "module_count": len(modules_raw),
        "bus_speed_mhz": bus_mhz,
        "speed_mhz": bus_mhz,
        "part_numbers": parts,
        "modules": module_list,
    }


def _get_detailed_cpu() -> Optional[dict]:
    """Retrieve detailed CPU specs (model, cores, threads, clock, cache)."""
    try:
        if platform.system() == "Windows":
            bundle = _query_windows_cim_bundle(include_video=False)
            return _parse_windows_cpu(bundle.get("cpu"))
        elif platform.system() == "Linux":
            info: Dict[str, Any] = {}
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        k = k.strip()
                        v = v.strip()
                        if k == "model name" and "model" not in info:
                            info["model"] = v
                        elif k == "cpu MHz" and "max_clock_mhz" not in info:
                            try:
                                info["max_clock_mhz"] = round(float(v))
                            except Exception:
                                pass
            if info:
                cnt = os.cpu_count()
                info["logical_processors"] = cnt
                info["logical_threads"] = cnt
                try:
                    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")
                    if p.exists():
                        info["driver_version"] = p.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
                return info
    except Exception:
        pass
    return None


def _get_detailed_ram() -> Optional[dict]:
    """Retrieve detailed RAM specs (speed/bus MHz, modules)."""
    try:
        if platform.system() == "Windows":
            bundle = _query_windows_cim_bundle(include_video=False)
            return _parse_windows_ram(bundle.get("ram"))
    except Exception:
        pass
    return None


def _detect_gpus(win_video_raw: Any = None) -> Tuple[List[str], Optional[str], Optional[str], List[dict]]:
    """Detect NVIDIA GPUs, driver version, CUDA version, and detailed specs via nvidia-smi."""
    gpu_names: List[str] = []
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    gpu_details: List[dict] = []

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,compute_cap,vbios_version",
                    "--format=csv,noheader,nounits",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if parts and parts[0]:
                        name = parts[0]
                        gpu_names.append(name)
                        driver = parts[1] if len(parts) > 1 else None
                        if not driver_version and driver:
                            driver_version = driver
                        vram_mb = None
                        if len(parts) > 2:
                            try:
                                vram_mb = int(parts[2])
                            except Exception:
                                vram_mb = None
                        compute_cap = parts[3] if len(parts) > 3 else None
                        vbios = parts[4] if len(parts) > 4 else None
                        gpu_details.append(
                            {
                                "name": name,
                                "driver": driver,
                                "driver_version": driver,
                                "vram_mb": vram_mb,
                                "vram_total_mb": vram_mb,
                                "memory_total_mb": vram_mb,
                                "compute_capability": compute_cap,
                                "vbios": vbios,
                            }
                        )
        except Exception:
            pass

    # Windows fallback/complement for display drivers (uses pre-fetched CIM bundle if provided)
    if not gpu_details and platform.system() == "Windows":
        try:
            g_list = _normalize_ps_list(win_video_raw)
            if not g_list and win_video_raw is None:
                cmd = [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM | ConvertTo-Json -Depth 3 -Compress",
                ]
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
                if p.returncode == 0 and p.stdout.strip():
                    g_list = _normalize_ps_list(json.loads(p.stdout))
            for g in g_list:
                g_name = (g.get("Name") or "").strip()
                g_drv = (g.get("DriverVersion") or "").strip()
                g_ram = g.get("AdapterRAM")
                vram_mb = round(int(g_ram) / (1024 ** 2)) if g_ram else None
                if g_name:
                    gpu_names.append(g_name)
                    gpu_details.append(
                        {
                            "name": g_name,
                            "driver": g_drv,
                            "driver_version": g_drv,
                            "vram_mb": vram_mb,
                            "vram_total_mb": vram_mb,
                            "memory_total_mb": vram_mb,
                            "compute_capability": None,
                            "vbios": None,
                        }
                    )
                    if not driver_version:
                        driver_version = g_drv
        except Exception:
            pass

    if shutil.which("nvcc"):
        try:
            proc = subprocess.run(
                ["nvcc", "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "release" in line:
                        cuda_version = line.strip()
                        break
        except Exception:
            pass

    return gpu_names, driver_version, cuda_version, gpu_details


def _collect_hardware_snapshot_uncached() -> HardwareSnapshot:
    cpu_name = platform.processor() or platform.machine()
    cpu_count = os.cpu_count()
    ram_gb = _get_ram_gb()

    if platform.system() == "Windows":
        has_nvidia = bool(shutil.which("nvidia-smi"))
        win_bundle = _query_windows_cim_bundle(include_video=not has_nvidia)
        cpu_details = _parse_windows_cpu(win_bundle.get("cpu"))
        ram_details = _parse_windows_ram(win_bundle.get("ram"))
        gpus, driver, cuda, gpu_details = _detect_gpus(
            win_video_raw=win_bundle.get("gpu") if not has_nvidia else None
        )
    else:
        gpus, driver, cuda, gpu_details = _detect_gpus()
        cpu_details = _get_detailed_cpu()
        ram_details = _get_detailed_ram()

    if cpu_details and cpu_details.get("model"):
        cpu_name = cpu_details["model"]

    cpu_driver = None
    if cpu_details:
        cpu_driver = cpu_details.get("driver_version") or cpu_details.get("driver_name")

    return HardwareSnapshot(
        cpu=cpu_name if cpu_name else None,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        gpu=gpus,
        gpu_driver=driver,
        cpu_driver=cpu_driver,
        cuda=cuda,
        cpu_details=cpu_details,
        ram_details=ram_details,
        gpu_details=gpu_details,
    )


def _is_degraded_snapshot(snap: HardwareSnapshot) -> bool:
    """Return True if a platform probe likely timed out and should not poison the 24h disk cache."""
    if platform.system() == "Windows" and snap.cpu_details is None and snap.ram_details is None:
        return True
    if shutil.which("nvidia-smi") and not snap.gpu:
        cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        # If GPUs weren't explicitly hidden, empty GPU list when nvidia-smi exists suggests a timeout/driver glitch
        if cuda_vis is None or cuda_vis.strip().lower() not in ("", "-1", "none"):
            return True
    return False


def capture_hardware_snapshot() -> HardwareSnapshot:
    """Collect hardware specs of the current host machine (cached with 24h TTL)."""
    cache_disabled = is_cache_disabled()
    cache_key = _hardware_cache_key()
    now = time.time()

    if not cache_disabled:
        with _HW_LOCK:
            mem_entry = _HW_MEM_CACHE.get(cache_key)
            if mem_entry and (now - mem_entry[0]) < _HW_CACHE_TTL_SECONDS:
                return mem_entry[1].model_copy(deep=True)

        cache_file = get_user_cache_dir() / "hardware.json"
        disk_data = read_json_cache(cache_file)
        if disk_data:
            entry = disk_data.get(cache_key)
            if isinstance(entry, dict):
                cached_ts = entry.get("ts", 0)
                snap_data = entry.get("snapshot")
                if isinstance(cached_ts, (int, float)) and (now - cached_ts) < _HW_CACHE_TTL_SECONDS and isinstance(snap_data, dict):
                    try:
                        snap = HardwareSnapshot.model_validate(snap_data)
                        with _HW_LOCK:
                            _HW_MEM_CACHE[cache_key] = (float(cached_ts), snap)
                        return snap.model_copy(deep=True)
                    except Exception:
                        pass

    snap = _collect_hardware_snapshot_uncached()

    if not cache_disabled and not _is_degraded_snapshot(snap):
        with _HW_LOCK:
            _HW_MEM_CACHE[cache_key] = (now, snap)
        cache_file = get_user_cache_dir() / "hardware.json"
        raw_disk = read_json_cache(cache_file) or {}
        # Prune expired entries (>24h) to keep hardware.json bounded
        disk_data = {
            k: v
            for k, v in raw_disk.items()
            if isinstance(v, dict)
            and isinstance(v.get("ts"), (int, float))
            and (now - v["ts"]) < _HW_CACHE_TTL_SECONDS
        }
        disk_data[cache_key] = {"ts": now, "snapshot": snap.model_dump(mode="json")}
        write_json_cache_atomic(cache_file, disk_data)

    return snap.model_copy(deep=True)
