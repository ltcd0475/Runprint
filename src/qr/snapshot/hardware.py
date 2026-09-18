"""
Hardware Snapshot Collector
===========================
Detects system CPU, available RAM, GPU model, GPU driver, and CUDA environment.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import List, Optional, Tuple
from qr.manifest import HardwareSnapshot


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


def _get_detailed_cpu() -> Optional[dict]:
    """Retrieve detailed CPU specs (model, cores, threads, clock, cache, driver)."""
    try:
        if platform.system() == "Windows":
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L3CacheSize, SocketDesignation | ConvertTo-Json"]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
            if proc.returncode == 0 and proc.stdout.strip():
                import json
                data = json.loads(proc.stdout)
                if isinstance(data, list) and data:
                    data = data[0]

                # Fetch processor driver
                driver_ver = None
                driver_name = None
                driver_mfg = None
                try:
                    drv_cmd = ["powershell", "-NoProfile", "-Command",
                               "Get-CimInstance Win32_PnPSignedDriver | Where-Object DeviceClass -eq 'Processor' | Select-Object -First 1 DeviceName, DriverVersion, Manufacturer | ConvertTo-Json"]
                    drv_p = subprocess.run(drv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
                    if drv_p.returncode == 0 and drv_p.stdout.strip():
                        d_json = json.loads(drv_p.stdout)
                        if isinstance(d_json, list) and d_json:
                            d_json = d_json[0]
                        driver_ver = d_json.get("DriverVersion")
                        driver_name = d_json.get("DeviceName")
                        driver_mfg = d_json.get("Manufacturer")
                except Exception:
                    pass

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
                    "driver_version": driver_ver,
                    "driver_name": driver_name,
                    "manufacturer": driver_mfg,
                }
        elif platform.system() == "Linux":
            info = {}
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
    """Retrieve detailed RAM specs (speed/bus MHz, form factor, modules)."""
    try:
        if platform.system() == "Windows":
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed, ConfiguredClockSpeed, FormFactor, PartNumber, Manufacturer | ConvertTo-Json"]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
            if proc.returncode == 0 and proc.stdout.strip():
                import json
                raw = json.loads(proc.stdout)
                modules_raw = raw if isinstance(raw, list) else [raw]
                total_cap_bytes = sum(int(m.get("Capacity") or 0) for m in modules_raw)
                speeds = [m.get("ConfiguredClockSpeed") or m.get("Speed") for m in modules_raw if (m.get("ConfiguredClockSpeed") or m.get("Speed"))]
                bus_mhz = speeds[0] if speeds else None
                parts = [str(m.get("PartNumber")).strip() for m in modules_raw if m.get("PartNumber")]

                module_list = []
                for idx, m in enumerate(modules_raw):
                    cap_gb = round(int(m.get("Capacity") or 0) / (1024 ** 3), 1)
                    sp = m.get("ConfiguredClockSpeed") or m.get("Speed")
                    part = str(m.get("PartNumber") or "").strip()
                    mfg = str(m.get("Manufacturer") or "").strip()
                    module_list.append({
                        "slot": idx + 1,
                        "capacity_gb": cap_gb,
                        "speed_mhz": sp,
                        "part_number": part,
                        "manufacturer": mfg,
                    })

                return {
                    "total_bytes": total_cap_bytes,
                    "total_gb": round(total_cap_bytes / (1024 ** 3), 1),
                    "module_count": len(modules_raw),
                    "bus_speed_mhz": bus_mhz,
                    "speed_mhz": bus_mhz,
                    "part_numbers": parts,
                    "modules": module_list,
                }
    except Exception:
        pass
    return None


def _detect_gpus() -> Tuple[List[str], Optional[str], Optional[str], List[dict]]:
    """Detect NVIDIA GPUs, driver version, CUDA version, and detailed specs via nvidia-smi."""
    gpu_names: List[str] = []
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    gpu_details: List[dict] = []

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap,vbios_version", "--format=csv,noheader,nounits"],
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
                        gpu_details.append({
                            "name": name,
                            "driver": driver,
                            "driver_version": driver,
                            "vram_mb": vram_mb,
                            "vram_total_mb": vram_mb,
                            "memory_total_mb": vram_mb,
                            "compute_capability": compute_cap,
                            "vbios": vbios,
                        })
        except Exception:
            pass

    # Windows fallback/complement for display drivers
    if not gpu_details and platform.system() == "Windows":
        try:
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM | ConvertTo-Json"]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
            if p.returncode == 0 and p.stdout.strip():
                import json
                raw = json.loads(p.stdout)
                g_list = raw if isinstance(raw, list) else [raw]
                for g in g_list:
                    g_name = (g.get("Name") or "").strip()
                    g_drv = (g.get("DriverVersion") or "").strip()
                    g_ram = g.get("AdapterRAM")
                    vram_mb = round(int(g_ram) / (1024 ** 2)) if g_ram else None
                    if g_name:
                        gpu_names.append(g_name)
                        gpu_details.append({
                            "name": g_name,
                            "driver": g_drv,
                            "driver_version": g_drv,
                            "vram_mb": vram_mb,
                            "vram_total_mb": vram_mb,
                            "memory_total_mb": vram_mb,
                            "compute_capability": None,
                            "vbios": None,
                        })
                        if not driver_version:
                            driver_version = g_drv
        except Exception:
            pass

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


def capture_hardware_snapshot() -> HardwareSnapshot:
    """Collect hardware specs of the current host machine."""
    cpu_name = platform.processor() or platform.machine()
    cpu_count = os.cpu_count()
    ram_gb = _get_ram_gb()
    gpus, driver, cuda, gpu_details = _detect_gpus()
    cpu_details = _get_detailed_cpu()
    ram_details = _get_detailed_ram()

    # Prefer detailed CPU model name if available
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
