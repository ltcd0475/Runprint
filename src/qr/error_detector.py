"""
Intelligent Failure & CUDA Anomaly Scanner
==========================================
Scans process stdout/stderr logs for fatal ML/CUDA error signatures, even when
the user script swallowed exceptions via try-except and exited with OS code 0.
Zero-dependency, high performance with tail-reading for multi-gigabyte log safety.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class FatalErrorMatch:
    """Diagnostic details of a detected fatal runtime or GPU error in logs."""
    category: str
    summary: str
    matched_text: str
    source_file: str
    line_number: Optional[int] = None


# High-precision fatal error patterns targeting GPU, distributed, and crash failures.
# Each tuple: (category, pattern, human_readable_description)
FATAL_ERROR_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    # 1. CUDA Out Of Memory
    (
        "cuda_oom",
        re.compile(r"(?:torch\.)?OutOfMemoryError:\s*CUDA out of memory.*", re.IGNORECASE),
        "CUDA Out of Memory (OOM)",
    ),
    (
        "cuda_oom",
        re.compile(r"CUDA error:\s*out of memory.*", re.IGNORECASE),
        "CUDA Out of Memory (OOM)",
    ),
    (
        "cuda_oom",
        re.compile(r"CUDA_ERROR_OUT_OF_MEMORY", re.IGNORECASE),
        "CUDA Driver Out of Memory",
    ),

    # 2. CUDA Hardware, Driver & Launch Failures (e.g. MBVLF launch timeout)
    (
        "cuda_launch_timeout",
        re.compile(r"(?:CUDA error:\s*the launch timed out|cudaErrorLaunchTimeout|CUDA_ERROR_LAUNCH_TIMEOUT)", re.IGNORECASE),
        "CUDA Kernel Launch Timeout",
    ),
    (
        "cuda_launch_failed",
        re.compile(r"(?:cudaErrorLaunchFailure|CUDA_ERROR_LAUNCH_FAILED)", re.IGNORECASE),
        "CUDA Kernel Launch Failed",
    ),
    (
        "cuda_assert",
        re.compile(r"(?:CUDA error:\s*device-side assert triggered|cudaErrorAssert)", re.IGNORECASE),
        "CUDA Device-Side Assert Triggered",
    ),
    (
        "cuda_illegal_address",
        re.compile(r"(?:CUDA error:\s*an illegal memory access|cudaErrorIllegalAddress|CUDA_ERROR_ILLEGAL_ADDRESS)", re.IGNORECASE),
        "CUDA Illegal Memory Access",
    ),
    (
        "cuda_hardware_error",
        re.compile(r"(?:CUDA_ERROR_HARDWARE_STACK_ERROR|cudaErrorHardwareStackError)", re.IGNORECASE),
        "CUDA Hardware Stack Error",
    ),
    (
        "cuda_runtime_error",
        re.compile(r"RuntimeError:\s*CUDA error:\s*(.+)", re.IGNORECASE),
        "CUDA Runtime Error",
    ),

    # 3. CUBLAS / CUDNN Acceleration Library Errors
    (
        "cublas_error",
        re.compile(r"(?:CUBLAS_STATUS_ALLOC_FAILED|CUBLAS_STATUS_EXECUTION_FAILED|CUBLAS_STATUS_INTERNAL_ERROR)", re.IGNORECASE),
        "CUBLAS Library Execution Failure",
    ),
    (
        "cudnn_error",
        re.compile(r"(?:CUDNN_STATUS_ALLOC_FAILED|CUDNN_STATUS_EXECUTION_FAILED|CUDNN_STATUS_INTERNAL_ERROR)", re.IGNORECASE),
        "cuDNN Library Execution Failure",
    ),

    # 4. Distributed Training & NCCL Timeouts
    (
        "nccl_timeout",
        re.compile(r"Watchdog caught collective operation timeout: WorkNCCL.*", re.IGNORECASE),
        "Distributed NCCL Collective Operation Timeout",
    ),
    (
        "nccl_error",
        re.compile(r"(?:RuntimeError:\s*NCCL error in:|DistBackendError:\s*NCCL)", re.IGNORECASE),
        "Distributed NCCL Communication Failure",
    ),

    # 5. OS & Python Fatal Crashes
    (
        "segfault",
        re.compile(r"(?:Fatal Python error:\s*Segmentation fault|Segmentation fault\s*\(core dumped\))", re.IGNORECASE),
        "Process Segmentation Fault",
    ),
    (
        "core_dump",
        re.compile(r"\bAborted\s*\(core dumped\)", re.IGNORECASE),
        "Process Aborted (Core Dumped)",
    ),
]


def _read_tail_lines(file_path: Path, max_bytes: int = 512 * 1024) -> List[Tuple[int, str]]:
    """
    Read the tail of a file up to `max_bytes` without loading huge logs into memory.
    Returns list of (estimated_or_exact_line_number, line_str).
    """
    if not file_path.is_file():
        return []

    try:
        file_size = file_path.stat().st_size
        if file_size == 0:
            return []

        # If file is small, read all lines with exact line numbers
        if file_size <= max_bytes:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            return [(idx, line) for idx, line in enumerate(content.splitlines(), start=1)]

        # If file is large, seek to tail
        with open(file_path, "rb") as f:
            f.seek(file_size - max_bytes)
            raw = f.read(max_bytes)

        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        # Drop the first line as it may be partially cut off by seeking
        if len(lines) > 1:
            lines = lines[1:]

        # Estimate line offset based on average line length
        approx_start_line = max(1, int(file_size / max(1, len(text) / max(1, len(lines)))))
        return [(approx_start_line + i, line) for i, line in enumerate(lines)]
    except Exception:
        return []


def scan_file_for_fatal_errors(file_path: Path, max_bytes: int = 512 * 1024) -> Optional[FatalErrorMatch]:
    """Scan a single log file (stderr or stdout) for known fatal error signatures."""
    lines_with_numbers = _read_tail_lines(file_path, max_bytes=max_bytes)
    if not lines_with_numbers:
        return None

    # 1. Match against known high-priority fatal patterns
    for line_num, line in lines_with_numbers:
        clean_line = line.strip()
        if not clean_line:
            continue

        for category, pattern, description in FATAL_ERROR_PATTERNS:
            m = pattern.search(clean_line)
            if m:
                # Capture matched substring or entire line
                matched_snippet = m.group(0).strip()
                summary = f"{description}: {matched_snippet}" if len(matched_snippet) < 120 else f"{description}: {matched_snippet[:117]}..."
                return FatalErrorMatch(
                    category=category,
                    summary=summary,
                    matched_text=clean_line,
                    source_file=file_path.name,
                    line_number=line_num,
                )

    # 2. Check for uncaught trailing Python Traceback in the last 60 lines
    last_60 = lines_with_numbers[-60:]
    for idx, (line_num, line) in enumerate(last_60):
        if "Traceback (most recent call last):" in line:
            # Check remaining lines after Traceback for an exception class
            for sub_line_num, sub_line in last_60[idx + 1:]:
                clean_sub = sub_line.strip()
                # Matches e.g. "RuntimeError: ...", "ValueError: ...", "Exception: ..."
                if re.match(r"^[A-Z][a-zA-Z0-9_]*(?:Error|Exception|Interrupt):\s*.+", clean_sub):
                    # Ensure there is no later indication of normal completion
                    tail_text = " ".join(l for _, l in last_60[idx:])
                    if "Run completed: exit=0" not in tail_text and "SUCCESS" not in tail_text:
                        return FatalErrorMatch(
                            category="uncaught_traceback",
                            summary=f"Uncaught Traceback: {clean_sub[:100]}",
                            matched_text=clean_sub,
                            source_file=file_path.name,
                            line_number=sub_line_num,
                        )

    return None


def scan_logs_for_fatal_errors(
    stderr_path: Optional[Path],
    stdout_path: Optional[Path],
    max_bytes: int = 512 * 1024,
) -> Optional[FatalErrorMatch]:
    """
    Scan both stderr and stdout logs for fatal errors.
    Checks stderr first (standard exception destination), then falls back to stdout.
    Returns the first fatal error detected, or None if clean.
    """
    if stderr_path and stderr_path.is_file():
        match = scan_file_for_fatal_errors(stderr_path, max_bytes=max_bytes)
        if match:
            return match

    if stdout_path and stdout_path.is_file():
        match = scan_file_for_fatal_errors(stdout_path, max_bytes=max_bytes)
        if match:
            return match

    return None
