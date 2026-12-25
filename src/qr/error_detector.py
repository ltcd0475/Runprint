"""
Execution Integrity Engine v2 (Layer 1 & Layer 2)
=================================================
Detects swallowed GPU/ML/distributed/OS failures, NaN/Inf divergence, OS signals,
corrupt artifacts, and zero-work runs via:
  - Layer 1: Real-time `StreamingLogInspector` (per-stream state, 20-line ring
    context, ANSI stripping, bounded anti-ReDoS regexes, candidate-only allowlist).
  - Layer 2: Post-run `analyze_run_integrity()` (OS signal/Win32 code diagnosis,
    streaming `metrics.jsonl` NaN/Inf check, artifact & zero-work checks, and
    canonical total-order normalization ready for Phase 3 `receipt.json` hashing).

Preserves 100% backward compatibility with `FatalErrorMatch`, `FATAL_ERROR_PATTERNS`,
`scan_file_for_fatal_errors`, and `scan_logs_for_fatal_errors`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

from qr.manifest import DiagnosticEntry

Severity = Literal["fatal", "anomaly", "warning"]

_MAX_INPUT_LINE_LEN = 4096
_MAX_SUMMARY_LEN = 240
_MAX_MATCHED_LEN = 500
_MAX_CONTEXT_LINE_LEN = 500
_MAX_CONTEXT_LINES = 20
_PRE_CONTEXT_LINES = 9
_POST_CONTEXT_LINES = 10
_TRACEBACK_LOOKAHEAD = 200
_MAX_PER_STREAM_DIAGNOSTICS = 16
_MAX_TOTAL_DIAGNOSTICS = 32
_MAX_IGNORE_PATTERNS = 64
_MAX_IGNORE_PATTERN_LEN = 256
_MAX_IGNORE_EVAL_LEN = 1024

SEVERITY_RANK: Dict[str, int] = {
    "fatal": 0,
    "anomaly": 1,
    "warning": 2,
}

# Explicit source priority so root-cause log failures always precede secondary exit codes
SOURCE_PRIORITY: Dict[str, int] = {
    "stderr.log": 0,
    "stdout.log": 1,
    "sdk_exception": 2,
    "metrics.jsonl": 3,
    "telemetry.jsonl": 4,
    "exit_code": 5,
    "artifacts.json": 6,
}

_ANSI_CSI_OSC_RE = re.compile(
    r"(?:\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[\(\)][0-9A-Za-z]|[78DEHM=>])|\x9b[0-9;?]*[ -/]*[@-~])"
)
_BACKREF_RE = re.compile(r"\\(?:[1-9]|g<|k<)|\(\?P=")
_TRAILING_EOF_WINDOW = 25
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_COMPLETION_MARKER_RE = re.compile(r"(?:\bSUCCESS\b|Run completed: exit=0)")
_TRACEBACK_EXC_RE = re.compile(
    r"^(?:[ ]*(?:\|\s*)+(?:\+-\s*)?|\+-\s*)?"
    r"(?:[A-Za-z_][A-Za-z0-9_]*\.)*"
    r"(?:[A-Z][A-Za-z0-9_]*)?(?:Base)?(?:ExceptionGroup|Error|Exception|Interrupt|Exit)"
    r"(?::|\s*$)"
)
_OOM_ALLOC_RE = re.compile(
    r"Tried to allocate\s+([0-9]+(?:\.[0-9]+)?\s*(?:KiB|MiB|GiB|MB|GB))",
    re.IGNORECASE,
)
_OOM_GPU_TOTAL_RE = re.compile(
    r"GPU\s+(\d+)\s+has\s+([0-9]+(?:\.[0-9]+)?\s*(?:MiB|GiB|MB|GB))\s+total",
    re.IGNORECASE,
)
_GRAD_NORM_NAN_RE = re.compile(
    r"(?:\b|_)grad_norm\b\s*[:=]\s*nan(?=$|[\s,;|)\]}])",
    re.IGNORECASE,
)
_GRAD_NORM_INF_RE = re.compile(
    r"(?:\b|_)grad_norm\b\s*[:=]\s*[+-]?inf(?:inity)?(?=$|[\s,;|)\]}])",
    re.IGNORECASE,
)
_GRAD_NORM_FINITE_RE = re.compile(
    r"(?:\b|_)grad_norm\b\s*[:=]\s*[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?=$|[\s,;|)\]}])",
    re.IGNORECASE,
)

_METRIC_METADATA_KEYS = frozenset(
    {"timestamp", "step", "epoch", "tag", "phase", "split", "stage", "main"}
)
_NON_FINITE_STRINGS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


@dataclass(frozen=True)
class FatalErrorMatch:
    """Backward-compatible diagnostic details of a detected fatal runtime or GPU error."""
    category: str
    summary: str
    matched_text: str
    source_file: str
    line_number: Optional[int] = None


HintBuilder = Callable[[str, re.Match[str]], List[str]]


@dataclass(frozen=True)
class DiagnosticRule:
    """Bounded, pre-filtered execution diagnostic rule."""
    category: str
    severity: Severity
    pattern: re.Pattern[str]
    description: str
    keywords: Tuple[str, ...]
    hints: Tuple[str, ...] = ()
    hint_builder: Optional[HintBuilder] = None


def sanitize_log_line(line: str, max_len: int = _MAX_INPUT_LINE_LEN) -> str:
    """Slice bounded length, strip NUL bytes and ANSI escape sequences."""
    if not line:
        return ""
    clipped = line[:max_len]
    if "\x00" in clipped:
        clipped = clipped.replace("\x00", "")
    if "\x1b" in clipped or "\x9b" in clipped:
        clipped = _ANSI_CSI_OSC_RE.sub("", clipped)
    return clipped


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _cuda_oom_hints(clean_line: str, _match: re.Match[str]) -> List[str]:
    hints: List[str] = []
    alloc_m = _OOM_ALLOC_RE.search(clean_line)
    total_m = _OOM_GPU_TOTAL_RE.search(clean_line)
    if alloc_m and total_m:
        hints.append(
            f"OOM requested {alloc_m.group(1)} on GPU {total_m.group(1)} ({total_m.group(2)} total): "
            "lower batch_size or increase gradient_accumulation_steps."
        )
    elif alloc_m:
        hints.append(
            f"OOM requested {alloc_m.group(1)}: lower batch_size or increase gradient_accumulation_steps."
        )
    else:
        hints.append("Lower batch_size, enable gradient checkpointing, or use mixed precision (bf16/fp16).")
    hints.append("Set PYTORCH_ALLOC_CONF=expandable_segments:True to reduce CUDA memory fragmentation.")
    hints.append("Verify no leftover background processes are holding GPU VRAM (`nvidia-smi`).")
    return hints


def _dataloader_hints(_clean_line: str, _match: re.Match[str]) -> List[str]:
    return [
        "Increase container shared memory (e.g., Docker `--shm-size=16g`) or reduce DataLoader `num_workers`.",
        "Check host RAM usage (`telemetry.jsonl` Peak RSS) for worker memory leaks.",
    ]


# High-precision bounded diagnostic rules (zero unbounded `.*`, fast lowercase keyword pre-filter).
DIAGNOSTIC_RULES: List[DiagnosticRule] = [
    # 1. NVIDIA CUDA Out Of Memory
    DiagnosticRule(
        category="cuda_oom",
        severity="fatal",
        pattern=re.compile(r"(?:torch\.(?:cuda\.)?)?OutOfMemoryError:\s*CUDA out of memory[^\n]{0,200}", re.IGNORECASE),
        description="CUDA Out of Memory (OOM)",
        keywords=("out of memory",),
        hint_builder=_cuda_oom_hints,
    ),
    DiagnosticRule(
        category="cuda_oom",
        severity="fatal",
        pattern=re.compile(r"CUDA error:\s*out of memory[^\n]{0,200}", re.IGNORECASE),
        description="CUDA Out of Memory (OOM)",
        keywords=("out of memory",),
        hint_builder=_cuda_oom_hints,
    ),
    DiagnosticRule(
        category="cuda_oom",
        severity="fatal",
        pattern=re.compile(r"CUDA_ERROR_OUT_OF_MEMORY", re.IGNORECASE),
        description="CUDA Driver Out of Memory",
        keywords=("cuda_error_out_of_memory",),
        hint_builder=_cuda_oom_hints,
    ),

    # 2. CUDA Hardware, Driver & Kernel Launch Failures
    DiagnosticRule(
        category="cuda_launch_timeout",
        severity="fatal",
        pattern=re.compile(r"(?:CUDA error:\s*the launch timed out|cudaErrorLaunchTimeout|CUDA_ERROR_LAUNCH_TIMEOUT)", re.IGNORECASE),
        description="CUDA Kernel Launch Timeout",
        keywords=("launch timed out", "launchtimeout", "launch_timeout"),
        hints=(
            "Kernel exceeded GPU watchdog timeout (Windows WDDM TDR or Linux Xorg watchdog).",
            "Reduce work per kernel launch / batch_size, or run on a headless compute GPU.",
        ),
    ),
    DiagnosticRule(
        category="cuda_launch_failed",
        severity="fatal",
        pattern=re.compile(r"(?:cudaErrorLaunchFailure|CUDA_ERROR_LAUNCH_FAILED)", re.IGNORECASE),
        description="CUDA Kernel Launch Failed",
        keywords=("launchfailure", "launch_failed"),
        hints=(
            "Re-run with `CUDA_LAUNCH_BLOCKING=1` to pinpoint the exact synchronous kernel call.",
            "Check tensor indices/shapes and custom CUDA/Triton kernel bounds.",
        ),
    ),
    DiagnosticRule(
        category="cuda_assert",
        severity="fatal",
        pattern=re.compile(r"(?:CUDA error:\s*device-side assert triggered|cudaErrorAssert)", re.IGNORECASE),
        description="CUDA Device-Side Assert Triggered",
        keywords=("device-side assert", "cudaerrorassert"),
        hints=(
            "Re-run with `CUDA_LAUNCH_BLOCKING=1 TORCH_USE_CUDA_DSA=1` to locate the invalid index or label.",
            "Verify class target indices are within `[0, num_classes - 1]` and embedding indices within vocab size.",
        ),
    ),
    DiagnosticRule(
        category="cuda_illegal_address",
        severity="fatal",
        pattern=re.compile(r"(?:CUDA error:\s*an illegal memory access|cudaErrorIllegalAddress|CUDA_ERROR_ILLEGAL_ADDRESS)", re.IGNORECASE),
        description="CUDA Illegal Memory Access",
        keywords=("illegal memory access", "illegaladdress", "illegal_address"),
        hints=(
            "Re-run with `CUDA_LAUNCH_BLOCKING=1` to get an accurate stack trace.",
            "Inspect custom CUDA/Triton extensions, out-of-bounds indexing, or mismatched PyTorch/CUDA driver versions.",
        ),
    ),
    DiagnosticRule(
        category="cuda_hardware_error",
        severity="fatal",
        pattern=re.compile(r"(?:CUDA_ERROR_HARDWARE_STACK_ERROR|cudaErrorHardwareStackError)", re.IGNORECASE),
        description="CUDA Hardware Stack Error",
        keywords=("hardware_stack_error", "hardwarestackerror"),
        hints=("Inspect GPU health/thermals (`nvidia-smi -q`) and re-run with `CUDA_LAUNCH_BLOCKING=1`.",),
    ),
    DiagnosticRule(
        category="cuda_runtime_error",
        severity="fatal",
        pattern=re.compile(r"RuntimeError:\s*CUDA error:\s*([^\n]{1,200})", re.IGNORECASE),
        description="CUDA Runtime Error",
        keywords=("cuda error:",),
        hints=("Re-run with `CUDA_LAUNCH_BLOCKING=1` so the traceback points to the failing CUDA op.",),
    ),

    # 3. CUBLAS / cuDNN Acceleration Libraries
    DiagnosticRule(
        category="cublas_error",
        severity="fatal",
        pattern=re.compile(r"(?:CUBLAS_STATUS_ALLOC_FAILED|CUBLAS_STATUS_EXECUTION_FAILED|CUBLAS_STATUS_INTERNAL_ERROR)", re.IGNORECASE),
        description="CUBLAS Library Execution Failure",
        keywords=("cublas_status_",),
        hints=(
            "Often caused by VRAM exhaustion during cuBLAS workspace allocation or driver/CUDA toolkit mismatch.",
            "Try lowering batch_size or setting `CUDA_LAUNCH_BLOCKING=1`.",
        ),
    ),
    DiagnosticRule(
        category="cudnn_error",
        severity="fatal",
        pattern=re.compile(r"(?:CUDNN_STATUS_ALLOC_FAILED|CUDNN_STATUS_EXECUTION_FAILED|CUDNN_STATUS_INTERNAL_ERROR)", re.IGNORECASE),
        description="cuDNN Library Execution Failure",
        keywords=("cudnn_status_",),
        hints=(
            "Check VRAM headroom and tensor contiguity/dtype compatibility.",
            "Test with `torch.backends.cudnn.benchmark = False` or `CUDA_LAUNCH_BLOCKING=1`.",
        ),
    ),

    # 4. Non-NVIDIA Accelerators (Apple MPS, AMD ROCm/HIP, TPU/XLA)
    DiagnosticRule(
        category="mps_oom",
        severity="fatal",
        pattern=re.compile(r"MPS backend out of memory[^\n]{0,160}", re.IGNORECASE),
        description="Apple MPS Out of Memory",
        keywords=("mps backend out of memory",),
        hints=(
            "Lower batch_size or sequence length to fit Apple unified memory.",
            "Avoid setting `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` without monitoring system swap pressure.",
        ),
    ),
    DiagnosticRule(
        category="rocm_error",
        severity="fatal",
        pattern=re.compile(
            r"(?:hipErrorOutOfMemory|HSA_STATUS_ERROR[^\n]{0,120}|RCCL\s+(?:error|failure|timeout|Error)[^\n]{0,120})",
            re.IGNORECASE,
        ),
        description="AMD ROCm / HIP / RCCL Failure",
        keywords=("hiperroroutofmemory", "hsa_status_error", "rccl"),
        hints=(
            "Check `rocm-smi` VRAM/thermals and `HIP_VISIBLE_DEVICES` configuration.",
            "Set `AMD_SERIALIZE_KERNEL=3` to pinpoint async HIP kernel faults.",
        ),
    ),
    DiagnosticRule(
        category="xla_error",
        severity="fatal",
        pattern=re.compile(r"\bXlaRuntimeError[^\n]{0,160}", re.IGNORECASE),
        description="XLA / TPU Runtime Error",
        keywords=("xlaruntimeerror",),
        hints=("Check TPU/XLA HBM allocation, static shape recompilation, or host-device synchronization.",),
    ),

    # 5. Compiler / Kernel Stack (torch.compile, Triton, TorchInductor)
    DiagnosticRule(
        category="triton_inductor_error",
        severity="fatal",
        pattern=re.compile(
            r"(?:BackendCompilerFailed|InductorError|triton\.runtime\.errors\.OutOfResources|PTXAS[^\n]{0,160}error)",
            re.IGNORECASE,
        ),
        description="torch.compile / Triton / TorchInductor Compiler Failure",
        keywords=("backendcompilerfailed", "inductorerror", "outofresources", "ptxas"),
        hints=(
            "Clear corrupted compiler cache (`rm -rf ~/.triton/cache /tmp/torchinductor_*`).",
            "Re-run with `TORCH_COMPILE_DISABLE=1` to confirm whether `torch.compile` triggered the failure.",
        ),
    ),

    # 6. DataLoader, Host RAM OOM & Disk Full
    DiagnosticRule(
        category="dataloader_worker_killed",
        severity="fatal",
        pattern=re.compile(r"DataLoader worker\s*\(pid\s+\d+\)\s*is killed by signal[^\n]{0,120}", re.IGNORECASE),
        description="PyTorch DataLoader Worker Killed",
        keywords=("dataloader worker",),
        hint_builder=_dataloader_hints,
    ),
    DiagnosticRule(
        category="host_oom",
        severity="fatal",
        pattern=re.compile(
            r"(?:(?:^|[\s:])(?:builtins\.)?MemoryError(?::|\s*$)|Errno 12[^\n]{0,80}Cannot allocate memory)",
            re.IGNORECASE,
        ),
        description="Host RAM Out of Memory",
        keywords=("memoryerror", "errno 12"),
        hints=(
            "Stream/shard datasets instead of loading full tensors into host RAM.",
            "Reduce DataLoader `num_workers` and `prefetch_factor`.",
        ),
    ),
    DiagnosticRule(
        category="disk_full",
        severity="fatal",
        pattern=re.compile(
            r"(?:Errno 28[^\n]{0,80}No space left on device|OSError:\s*\[?Errno 28\]?[^\n]{0,80})",
            re.IGNORECASE,
        ),
        description="Disk Full (No Space Left on Device)",
        keywords=("errno 28", "no space left on device"),
        hints=(
            "Free disk space or clean stale checkpoints/cache (`~/.cache/huggingface`, old `.qr/runs`).",
            "Verify checkpoint save directory has enough headroom before restarting.",
        ),
    ),

    # 7. Distributed & Modern ML / LLM Frameworks
    DiagnosticRule(
        category="nccl_timeout",
        severity="fatal",
        pattern=re.compile(r"Watchdog caught collective operation timeout:\s*WorkNCCL[^\n]{0,160}", re.IGNORECASE),
        description="Distributed NCCL Collective Operation Timeout",
        keywords=("worknccl", "collective operation timeout"),
        hints=(
            "Check if one rank crashed, deadlocked on data loading, or skipped a collective call.",
            "Run with `NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL` to isolate the lagging rank.",
        ),
    ),
    DiagnosticRule(
        category="nccl_error",
        severity="fatal",
        pattern=re.compile(r"(?:RuntimeError:\s*NCCL error in:|DistBackendError:\s*NCCL[^\n]{0,160})", re.IGNORECASE),
        description="Distributed NCCL Communication Failure",
        keywords=("nccl",),
        hints=(
            "Inspect InfiniBand/network interface (`NCCL_SOCKET_IFNAME`) and P2P settings (`NCCL_P2P_DISABLE=1` for debugging).",
            "Enable `NCCL_DEBUG=INFO` to view the underlying transport error.",
        ),
    ),
    DiagnosticRule(
        category="torchrun_child_failed",
        severity="fatal",
        pattern=re.compile(r"\bChildFailedError[^\n]{0,160}", re.IGNORECASE),
        description="torchrun Distributed Worker Failure",
        keywords=("childfailederror",),
        hints=("Inspect the earliest failing rank's traceback above `ChildFailedError` in stderr.log.",),
    ),
    DiagnosticRule(
        category="dist_store_error",
        severity="fatal",
        pattern=re.compile(
            r"(?:DistStoreError[^\n]{0,160}|TCPStore(?:Error|\s+(?:timeout|failed))[^\n]{0,120}|Timed out initializing process group in store[^\n]{0,120})",
            re.IGNORECASE,
        ),
        description="Distributed ProcessGroup Store Error",
        keywords=("diststoreerror", "tcpstore", "process group in store"),
        hints=("Check `MASTER_ADDR`, `MASTER_PORT` conflicts, firewall rules, and rank startup skew.",),
    ),
    DiagnosticRule(
        category="vllm_engine_dead",
        severity="fatal",
        pattern=re.compile(r"\bEngineDeadError[^\n]{0,160}", re.IGNORECASE),
        description="vLLM Engine Dead Error",
        keywords=("enginedeaderror",),
        hints=("Check worker GPU OOM (`--gpu-memory-utilization`), `--max-model-len`, and worker tracebacks.",),
    ),
    DiagnosticRule(
        category="ray_task_error",
        severity="fatal",
        pattern=re.compile(r"\bRayTaskError[^\n]{0,160}", re.IGNORECASE),
        description="Ray Distributed Task Error",
        keywords=("raytaskerror",),
        hints=("Inspect the inner exception inside the Ray worker traceback and Ray object store memory.",),
    ),
    DiagnosticRule(
        category="hf_safetensor_error",
        severity="fatal",
        pattern=re.compile(r"\bSafetensorError[^\n]{0,160}", re.IGNORECASE),
        description="Corrupted or Incomplete Safetensors Checkpoint",
        keywords=("safetensorerror",),
        hints=("Delete and re-download the corrupted `.safetensors` shard or verify disk space/checksum.",),
    ),
    DiagnosticRule(
        category="hf_hub_error",
        severity="fatal",
        pattern=re.compile(r"\bHfHubHTTPError[^\n]{0,160}", re.IGNORECASE),
        description="Hugging Face Hub HTTP Error",
        keywords=("hfhubhttperror",),
        hints=("Check `HF_TOKEN`, gated repo access permissions, network/proxy settings, or rate limits.",),
    ),

    # 8. OS & Native Fatal Crashes
    DiagnosticRule(
        category="segfault",
        severity="fatal",
        pattern=re.compile(r"(?:Fatal Python error:\s*Segmentation fault|Segmentation fault\s*\(core dumped\))", re.IGNORECASE),
        description="Process Segmentation Fault",
        keywords=("segmentation fault",),
        hints=("Run with `python -X faulthandler` to print the native C/C++ extension stack trace.",),
    ),
    DiagnosticRule(
        category="core_dump",
        severity="fatal",
        pattern=re.compile(r"\bAborted\s*\(core dumped\)", re.IGNORECASE),
        description="Process Aborted (Core Dumped)",
        keywords=("aborted",),
        hints=("Check preceding assertion/C++ abort messages in stderr and run with `python -X faulthandler`.",),
    ),
    DiagnosticRule(
        category="bus_error",
        severity="fatal",
        pattern=re.compile(r"(?:Fatal Python error:\s*Bus error|\bBus error\s*\(core dumped\))", re.IGNORECASE),
        description="Process Bus Error (SIGBUS)",
        keywords=("bus error",),
        hints=("Often caused by exhausted `/dev/shm` in PyTorch DataLoader workers or truncated mmap files.",),
    ),

    # 9. Numerical Divergence Anomalies (severity="anomaly")
    DiagnosticRule(
        category="nan_divergence",
        severity="anomaly",
        pattern=re.compile(
            r"(?:(?:\b|_)(?:train_|val_|eval_|test_)?loss\b\s*[:=]\s*(?:nan|[+-]?inf(?:inity)?)(?=$|[\s,;|)\]}])"
            r"|Function [^\n]{1,160} backward returned nan values)",
            re.IGNORECASE,
        ),
        description="NaN / Inf Loss Divergence Detected",
        keywords=("nan", "inf"),
        hints=(
            "Lower learning rate, add warmup steps, or enable gradient clipping (`clip_grad_norm_`).",
            "Prefer `bf16` over `fp16` where supported, and inspect input normalization for NaN/Inf samples.",
        ),
    ),
]

# Backward-compatible export preserving the v0.1.14 signature
FATAL_ERROR_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    (r.category, r.pattern, r.description)
    for r in DIAGNOSTIC_RULES
    if r.severity == "fatal"
]


def _parse_regex_quantifier(pattern: str, pos: int) -> Tuple[int, bool, bool, bool]:
    """
    Parse a regex quantifier starting at `pos`.
    Returns `(next_pos, is_any_quantifier, repeats_gt1, is_unbounded_or_wide)`.
    """
    n = len(pattern)
    if pos >= n:
        return pos, False, False, False
    ch = pattern[pos]
    if ch in "*+":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return nxt, True, True, True
    if ch == "?":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return nxt, True, False, False
    if ch == "{":
        end_brace = pattern.find("}", pos + 1)
        if end_brace != -1:
            body = pattern[pos + 1 : end_brace].strip()
            parts = [p.strip() for p in body.split(",")]
            if len(parts) == 1 and parts[0].isdigit():
                count = int(parts[0])
                nxt = end_brace + 1
                if nxt < n and pattern[nxt] in "?+":
                    nxt += 1
                return nxt, True, count >= 2, count >= 10
            if len(parts) == 2 and (parts[0] == "" or parts[0].isdigit()) and (parts[1] == "" or parts[1].isdigit()):
                lower = int(parts[0]) if parts[0] else 0
                upper = int(parts[1]) if parts[1] else None
                nxt = end_brace + 1
                if nxt < n and pattern[nxt] in "?+":
                    nxt += 1
                rep_gt1 = upper is None or upper >= 2
                wide = upper is None or (upper - lower) >= 3
                return nxt, True, rep_gt1, wide
    return pos, False, False, False


def _is_safe_ignore_regex(pattern: str) -> bool:
    """
    Static anti-ReDoS screen for untrusted `.qr/ignore-errors` regex patterns.
    Rejects:
      - Backreferences (`\\1`..`\\9`),
      - Any repeating quantified group (`*`, `+`, `{m,}`, `{n}` with n>=2) that contains
        any nested quantifier (`*`, `+`, `?`, `{m,n}`) or alternation (`|`), including
        deeply nested groups like `((a+))+`, `((a|aa))+`, `(a?){30}`, `((a{2}){2}){2}`,
      - Excessive unbounded/wide quantifiers (>=4 total, blocking `a*a*a*a*b` and
        `\\s* \\s* \\s* \\s*b` while allowing benign `(foo)+(bar)+`).
    """
    if _BACKREF_RE.search(pattern):
        return False

    # Group stack: each entry is [has_quantifier, has_alternation]
    group_stack: List[List[bool]] = []
    in_char_class = False
    escaped = False
    total_unbounded = 0
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\":
            escaped = True
            i += 1
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            i += 1
            continue
        if ch == "[":
            in_char_class = True
            i += 1
            continue

        if ch == "(":
            group_stack.append([False, False])
            # Skip group modifier header like (?:, (?=, (?!, (?<=, (?<!, (?i:, (?P<name>
            if i + 1 < n and pattern[i + 1] == "?":
                i += 2
                if i < n and pattern[i] == "P" and i + 1 < n and pattern[i + 1] == "<":
                    gt = pattern.find(">", i + 2)
                    if gt != -1:
                        i = gt + 1
                        continue
                while i < n and pattern[i] in ":!=<imsxauL-":
                    if pattern[i] in ":=!":
                        i += 1
                        break
                    i += 1
                continue
            i += 1
            continue

        if ch == "|":
            if group_stack:
                group_stack[-1][1] = True
            i += 1
            continue

        if ch == ")":
            has_q, has_alt = group_stack.pop() if group_stack else (False, False)
            next_i, is_any, rep_gt1, is_wide = _parse_regex_quantifier(pattern, i + 1)
            if rep_gt1 and (has_q or has_alt):
                return False
            if group_stack:
                if has_q or is_any:
                    group_stack[-1][0] = True
                if has_alt:
                    group_stack[-1][1] = True
            if is_wide:
                total_unbounded += 1
                if total_unbounded >= 4:
                    return False
            i = next_i if is_any else (i + 1)
            continue

        if ch in "*+?{":
            next_i, is_any, _rep_gt1, is_wide = _parse_regex_quantifier(pattern, i)
            if is_any:
                if group_stack:
                    group_stack[-1][0] = True
                if is_wide:
                    total_unbounded += 1
                    if total_unbounded >= 4:
                        return False
                i = next_i
                continue
            i += 1
            continue

        i += 1

    return True


def load_ignore_patterns(
    qr_dir: Optional[Path] = None,
    extra_patterns: Optional[Sequence[str]] = None,
) -> List[re.Pattern[str]]:
    """
    Load and safely compile error allowlist regexes from `.qr/ignore-errors`
    and CLI `--ignore-error-pattern`. Rejects overly long or ReDoS-prone patterns
    and emits warnings strictly to `sys.stderr` (never `stdout`).
    """
    raw_patterns: List[str] = []
    if qr_dir is not None:
        ignore_file = qr_dir / "ignore-errors"
        if ignore_file.is_file():
            try:
                for line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        raw_patterns.append(stripped)
            except OSError:
                pass
    if extra_patterns:
        for pat in extra_patterns:
            if pat and isinstance(pat, str) and pat.strip():
                raw_patterns.append(pat.strip())

    compiled: List[re.Pattern[str]] = []
    for raw in raw_patterns:
        if len(compiled) >= _MAX_IGNORE_PATTERNS:
            print(
                f"[qr warning] Ignoring allowlist patterns beyond limit ({_MAX_IGNORE_PATTERNS}).",
                file=sys.stderr,
            )
            break
        if len(raw) > _MAX_IGNORE_PATTERN_LEN:
            print(
                f"[qr warning] Skipping overly long ignore-error pattern (> {_MAX_IGNORE_PATTERN_LEN} chars).",
                file=sys.stderr,
            )
            continue
        if not _is_safe_ignore_regex(raw):
            print(
                f"[qr warning] Skipping potentially unsafe ReDoS ignore-error pattern: {raw!r}",
                file=sys.stderr,
            )
            continue
        try:
            compiled.append(re.compile(raw, re.IGNORECASE))
        except re.error as exc:
            print(
                f"[qr warning] Skipping invalid ignore-error regex {raw!r}: {exc}",
                file=sys.stderr,
            )
    return compiled


def _is_ignored(
    clean_line: str,
    category: str,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]],
) -> bool:
    """Evaluate allowlist patterns ONLY on candidate lines that already matched a rule."""
    if not ignore_patterns:
        return False
    target = clean_line[:_MAX_IGNORE_EVAL_LEN]
    for pat in ignore_patterns:
        try:
            if pat.search(target) or pat.search(category):
                return True
        except Exception:
            continue
    return False


def _match_diagnostic_rule(
    clean_line: str,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> Tuple[Optional[DiagnosticRule], Optional[re.Match[str]], bool]:
    """
    Run keyword-gated bounded rule matching on a single sanitized line.
    Returns `(rule, match, suppressed)` so callers distinguish intentional allowlist
    suppression from no-match (preventing ignored fatal rules from falling through
    to generic `uncaught_traceback`).
    """
    if not clean_line:
        return None, None, False
    lower_line = clean_line.lower()
    for rule in DIAGNOSTIC_RULES:
        if rule.keywords and not any(kw in lower_line for kw in rule.keywords):
            continue
        m = rule.pattern.search(clean_line)
        if m:
            if _is_ignored(clean_line, rule.category, ignore_patterns):
                return None, None, True
            return rule, m, False
    return None, None, False


def _build_entry_from_rule(
    rule: DiagnosticRule,
    match: re.Match[str],
    clean_line: str,
    source: str,
    line_number: Optional[int],
    context_lines: List[str],
) -> DiagnosticEntry:
    snippet = match.group(0).strip()
    raw_summary = f"{rule.description}: {snippet}"
    hints = rule.hint_builder(clean_line, match) if rule.hint_builder else list(rule.hints)
    return DiagnosticEntry(
        category=rule.category,
        severity=rule.severity,
        source=source,
        line_number=line_number,
        summary=_truncate(raw_summary, _MAX_SUMMARY_LEN),
        matched_text=_truncate(clean_line, _MAX_MATCHED_LEN),
        context_lines=[_truncate(c, _MAX_CONTEXT_LINE_LEN) for c in context_lines[:_MAX_CONTEXT_LINES]],
        remediation_hints=hints,
    )


@dataclass
class _PendingCapture:
    entry: DiagnosticEntry
    context: List[str]
    remaining_post: int = _POST_CONTEXT_LINES
    is_traceback: bool = False
    exc_line_num: int = 0
    global_exc_line: int = 0


@dataclass
class _StreamState:
    source: str
    line_number: int = 0
    pre_context: Deque[str] = field(default_factory=lambda: deque(maxlen=_PRE_CONTEXT_LINES))
    pending_post: List[_PendingCapture] = field(default_factory=list)
    completed: List[DiagnosticEntry] = field(default_factory=list)
    traceback_captures: Deque[_PendingCapture] = field(
        default_factory=lambda: deque(maxlen=_MAX_PER_STREAM_DIAGNOSTICS)
    )
    in_traceback_start: Optional[int] = None
    last_completion_line: int = 0
    consecutive_grad_inf: int = 0
    seen_keys: set = field(default_factory=set)
    category_counts: Dict[Tuple[str, str], int] = field(default_factory=dict)

    def _add_completed(self, entry: DiagnosticEntry) -> None:
        if len(self.completed) < _MAX_PER_STREAM_DIAGNOSTICS:
            self.completed.append(entry)
            return
        # Prioritize higher-severity diagnostics (fatal > anomaly > warning)
        new_rank = SEVERITY_RANK.get(entry.severity, 99)
        worst_idx = -1
        worst_rank = -1
        for idx, existing in enumerate(self.completed):
            r = SEVERITY_RANK.get(existing.severity, 99)
            if r > worst_rank:
                worst_rank = r
                worst_idx = idx
        if worst_idx != -1 and new_rank < worst_rank:
            self.completed[worst_idx] = entry


class StreamingLogInspector:
    """
    Layer 1 real-time log inspector attached directly to `subprocess_runner`.
    Maintains isolated per-stream state (`stdout.log` and `stderr.log`) with
    exact 1-based line numbers, 20-line ring context, cross-stream trailing
    activity tracking, bounded memory, and deterministic finalization.
    """

    def __init__(self, ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None) -> None:
        self._ignore_patterns: List[re.Pattern[str]] = list(ignore_patterns or [])
        self._lock = threading.Lock()
        self._streams: Dict[str, _StreamState] = {}
        self._global_line_no: int = 0
        self._global_last_completion_line: int = 0
        self._finalized_entries: Optional[List[DiagnosticEntry]] = None

    def _get_stream(self, source: str) -> _StreamState:
        st = self._streams.get(source)
        if st is None:
            st = _StreamState(source=source)
            self._streams[source] = st
        return st

    def on_line(self, source: str, raw_line: str) -> None:
        """Process one committed line from `source` (`stdout.log` or `stderr.log`)."""
        clean_raw = sanitize_log_line(raw_line)
        stripped = clean_raw.strip()

        with self._lock:
            st = self._get_stream(source)
            st.line_number += 1
            self._global_line_no += 1
            cur_line_no = st.line_number
            cur_global_line = self._global_line_no
            clipped_ctx_line = _truncate(clean_raw.rstrip("\r\n"), _MAX_CONTEXT_LINE_LEN)

            # 1. Feed post-context lines to any active captures on THIS stream only
            still_pending: List[_PendingCapture] = []
            for cap in st.pending_post:
                if len(cap.context) < _MAX_CONTEXT_LINES and cap.remaining_post > 0:
                    cap.context.append(clipped_ctx_line)
                    cap.remaining_post -= 1
                if cap.remaining_post > 0 and len(cap.context) < _MAX_CONTEXT_LINES:
                    still_pending.append(cap)
                else:
                    self._commit_capture(st, cap)
            st.pending_post = still_pending

            # Track explicit completion markers across both streams
            if stripped and _COMPLETION_MARKER_RE.search(stripped):
                st.last_completion_line = cur_line_no
                self._global_last_completion_line = cur_global_line

            matched_specific_fatal = False

            # 2. Match high-precision bounded catalog rules
            if stripped:
                rule, match, suppressed = _match_diagnostic_rule(stripped, self._ignore_patterns)
                if suppressed:
                    # Intentionally suppressed specific rule: do not fall through to uncaught_traceback
                    matched_specific_fatal = True
                    st.in_traceback_start = None
                elif rule is not None and match is not None:
                    if rule.severity == "fatal":
                        matched_specific_fatal = True
                        st.in_traceback_start = None
                    cat_sev = (rule.category, rule.severity)
                    dedup_key = (rule.category, rule.severity, stripped[:120])
                    if (
                        st.category_counts.get(cat_sev, 0) < 4
                        and len(st.seen_keys) < 256
                        and dedup_key not in st.seen_keys
                    ):
                        st.seen_keys.add(dedup_key)
                        st.category_counts[cat_sev] = st.category_counts.get(cat_sev, 0) + 1
                        ctx = list(st.pre_context) + [clipped_ctx_line]
                        entry = _build_entry_from_rule(rule, match, stripped, source, cur_line_no, ctx)
                        st.pending_post.append(_PendingCapture(entry=entry, context=ctx))

                # 3. Stateful grad_norm NaN / persistent Inf detection (avoids FP16 GradScaler spam)
                lower_s = stripped.lower()
                if "grad_norm" in lower_s:
                    if _GRAD_NORM_NAN_RE.search(stripped):
                        st.consecutive_grad_inf = 0
                        if not _is_ignored(stripped, "nan_divergence", self._ignore_patterns):
                            dedup_key = ("nan_divergence", "anomaly", "grad_norm_nan")
                            if dedup_key not in st.seen_keys and len(st.seen_keys) < 256:
                                st.seen_keys.add(dedup_key)
                                ctx = list(st.pre_context) + [clipped_ctx_line]
                                entry = DiagnosticEntry(
                                    category="nan_divergence",
                                    severity="anomaly",
                                    source=source,
                                    line_number=cur_line_no,
                                    summary=_truncate(f"NaN Gradient Norm Detected: {stripped}", _MAX_SUMMARY_LEN),
                                    matched_text=_truncate(stripped, _MAX_MATCHED_LEN),
                                    context_lines=ctx[:_MAX_CONTEXT_LINES],
                                    remediation_hints=[
                                        "Lower learning rate, enable gradient clipping (`clip_grad_norm_`), or inspect loss scaling.",
                                    ],
                                )
                                st.pending_post.append(_PendingCapture(entry=entry, context=ctx))
                    elif _GRAD_NORM_INF_RE.search(stripped):
                        st.consecutive_grad_inf += 1
                        if st.consecutive_grad_inf >= 3 and not _is_ignored(stripped, "nan_divergence", self._ignore_patterns):
                            dedup_key = ("nan_divergence", "anomaly", "grad_norm_inf_persistent")
                            if dedup_key not in st.seen_keys and len(st.seen_keys) < 256:
                                st.seen_keys.add(dedup_key)
                                ctx = list(st.pre_context) + [clipped_ctx_line]
                                entry = DiagnosticEntry(
                                    category="nan_divergence",
                                    severity="anomaly",
                                    source=source,
                                    line_number=cur_line_no,
                                    summary=_truncate(
                                        f"Persistent Inf Gradient Norm (>= 3 consecutive steps): {stripped}",
                                        _MAX_SUMMARY_LEN,
                                    ),
                                    matched_text=_truncate(stripped, _MAX_MATCHED_LEN),
                                    context_lines=ctx[:_MAX_CONTEXT_LINES],
                                    remediation_hints=[
                                        "Persistent `grad_norm=inf` indicates gradient overflow beyond normal FP16 GradScaler backoff.",
                                        "Reduce learning rate, tighten gradient clipping, or switch from fp16 to bf16.",
                                    ],
                                )
                                st.pending_post.append(_PendingCapture(entry=entry, context=ctx))
                    elif _GRAD_NORM_FINITE_RE.search(stripped):
                        st.consecutive_grad_inf = 0

                # 4. Traceback tracking (200-line lookahead, unindented / Python 3.11+ ExceptionGroup safe)
                if "Traceback (most recent call last):" in clean_raw:
                    st.in_traceback_start = cur_line_no
                elif st.in_traceback_start is not None:
                    if (cur_line_no - st.in_traceback_start) > _TRACEBACK_LOOKAHEAD:
                        st.in_traceback_start = None
                    elif not matched_specific_fatal and _TRACEBACK_EXC_RE.match(clean_raw.rstrip("\r\n")):
                        if not _is_ignored(stripped, "uncaught_traceback", self._ignore_patterns):
                            ctx = list(st.pre_context) + [clipped_ctx_line]
                            entry = DiagnosticEntry(
                                category="uncaught_traceback",
                                severity="fatal",
                                source=source,
                                line_number=cur_line_no,
                                summary=_truncate(f"Uncaught Traceback: {stripped}", _MAX_SUMMARY_LEN),
                                matched_text=_truncate(stripped, _MAX_MATCHED_LEN),
                                context_lines=ctx[:_MAX_CONTEXT_LINES],
                                remediation_hints=[
                                    "Inspect the traceback context lines and stack frame in the log file.",
                                ],
                            )
                            cap = _PendingCapture(
                                entry=entry,
                                context=ctx,
                                is_traceback=True,
                                exc_line_num=cur_line_no,
                                global_exc_line=cur_global_line,
                            )
                            st.pending_post.append(cap)
                        st.in_traceback_start = None

            # Update per-stream pre-context ring buffer
            st.pre_context.append(clipped_ctx_line)

    def _commit_capture(self, st: _StreamState, cap: _PendingCapture) -> None:
        updated = cap.entry.model_copy(
            update={"context_lines": cap.context[:_MAX_CONTEXT_LINES]}
        )
        if cap.is_traceback:
            st.traceback_captures.append(
                _PendingCapture(
                    entry=updated,
                    context=cap.context,
                    remaining_post=0,
                    is_traceback=True,
                    exc_line_num=cap.exc_line_num,
                    global_exc_line=cap.global_exc_line,
                )
            )
        else:
            st._add_completed(updated)

    def finalize(self, exit_code: Optional[int] = 0) -> List[DiagnosticEntry]:
        """
        Flush all pending post-context captures (including crashes on the final line)
        and classify mid-run caught tracebacks vs trailing uncaught tracebacks using
        cross-stream global line counts.
        """
        with self._lock:
            if self._finalized_entries is not None:
                return list(self._finalized_entries)

            results: List[DiagnosticEntry] = []
            for st in self._streams.values():
                # Flush remaining pending captures at EOF
                for cap in st.pending_post:
                    self._commit_capture(st, cap)
                st.pending_post = []

                results.extend(st.completed)

                # Classify captured tracebacks using global cross-stream progress:
                # trailing (<= 25 global lines after exception & no later completion) OR exit_code != 0 -> fatal;
                # startup/mid-run traceback followed by continued execution + exit=0 -> warning (caught_traceback)
                seen_tb: set = set()
                for tb_cap in st.traceback_captures:
                    tb_key = (tb_cap.entry.summary[:100], tb_cap.exc_line_num)
                    if tb_key in seen_tb:
                        continue
                    seen_tb.add(tb_key)
                    global_lines_after = self._global_line_no - tb_cap.global_exc_line
                    has_later_completion = self._global_last_completion_line > tb_cap.global_exc_line
                    is_trailing = (global_lines_after <= _TRAILING_EOF_WINDOW) and not has_later_completion
                    if is_trailing or (exit_code is not None and exit_code != 0):
                        results.append(tb_cap.entry)
                    else:
                        if not _is_ignored(tb_cap.entry.matched_text, "caught_traceback", self._ignore_patterns):
                            downgraded = tb_cap.entry.model_copy(
                                update={
                                    "category": "caught_traceback",
                                    "severity": "warning",
                                    "summary": _truncate(
                                        tb_cap.entry.summary.replace("Uncaught Traceback:", "Caught Traceback:", 1),
                                        _MAX_SUMMARY_LEN,
                                    ),
                                    "remediation_hints": [
                                        "Exception traceback appeared before normal exit=0; verify it was an expected handled retry.",
                                    ],
                                }
                            )
                            results.append(downgraded)

            self._finalized_entries = normalize_diagnostics(results)
            return list(self._finalized_entries)


def _read_tail_lines(file_path: Path, max_bytes: int = 512 * 1024) -> List[Tuple[int, str]]:
    """
    Read the tail of a file up to `max_bytes` without loading huge logs into memory.
    Returns list of `(exact_or_estimated_1based_line_number, line_str)`.
    """
    if not file_path.is_file():
        return []

    try:
        file_size = file_path.stat().st_size
        if file_size == 0:
            return []

        if file_size <= max_bytes:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            return [(idx, line) for idx, line in enumerate(content.splitlines(), start=1)]

        bytes_before_tail = file_size - max_bytes
        with open(file_path, "rb") as f:
            f.seek(bytes_before_tail)
            raw = f.read(max_bytes)

        text = raw.decode("utf-8", errors="replace")
        raw_lines = text.splitlines()
        if not raw_lines:
            return []

        avg_line_bytes = max(1.0, len(raw) / len(raw_lines))
        dropped_first = False
        lines = raw_lines
        if len(raw_lines) > 1:
            lines = raw_lines[1:]
            dropped_first = True

        approx_start_line = 1 + int(bytes_before_tail / avg_line_bytes) + (1 if dropped_first else 0)
        return [(approx_start_line + i, line) for i, line in enumerate(lines)]
    except Exception:
        return []


def scan_file_for_diagnostics(
    file_path: Path,
    *,
    max_bytes: int = 512 * 1024,
    exit_code: Optional[int] = 0,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> List[DiagnosticEntry]:
    """Scan a saved log file using the exact same v2 ruleset and context capture."""
    lines_with_numbers = _read_tail_lines(file_path, max_bytes=max_bytes)
    if not lines_with_numbers:
        return []

    inspector = StreamingLogInspector(ignore_patterns=ignore_patterns)
    base_line = lines_with_numbers[0][0]
    source_name = file_path.name
    for _, line in lines_with_numbers:
        inspector.on_line(source_name, line)
    entries = inspector.finalize(exit_code=exit_code)
    if base_line > 1:
        offset = base_line - 1
        entries = [
            e.model_copy(update={"line_number": (e.line_number + offset) if e.line_number is not None else None})
            for e in entries
        ]
    return normalize_diagnostics(entries)


def scan_file_for_fatal_errors(
    file_path: Path,
    max_bytes: int = 512 * 1024,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> Optional[FatalErrorMatch]:
    """Backward-compatible single-file fatal error scanner."""
    entries = scan_file_for_diagnostics(
        file_path,
        max_bytes=max_bytes,
        exit_code=0,
        ignore_patterns=ignore_patterns,
    )
    for entry in entries:
        if entry.severity == "fatal":
            return FatalErrorMatch(
                category=entry.category,
                summary=entry.summary,
                matched_text=entry.matched_text,
                source_file=entry.source,
                line_number=entry.line_number,
            )
    return None


def scan_logs_for_fatal_errors(
    stderr_path: Optional[Path],
    stdout_path: Optional[Path],
    max_bytes: int = 512 * 1024,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> Optional[FatalErrorMatch]:
    """Backward-compatible dual-log fatal error scanner (stderr first, then stdout)."""
    if stderr_path and stderr_path.is_file():
        match = scan_file_for_fatal_errors(stderr_path, max_bytes=max_bytes, ignore_patterns=ignore_patterns)
        if match:
            return match

    if stdout_path and stdout_path.is_file():
        match = scan_file_for_fatal_errors(stdout_path, max_bytes=max_bytes, ignore_patterns=ignore_patterns)
        if match:
            return match

    return None


def diagnose_exit_code(exit_code: Optional[int]) -> Optional[DiagnosticEntry]:
    """
    Diagnose OS-level fatal exit codes and signals even when stdout/stderr are 0 bytes.
    Handles both POSIX signals (128+sig / -sig) and Windows NTSTATUS codes (signed & unsigned).
    """
    if exit_code is None or exit_code == 0:
        return None

    # POSIX signal / standard timeout codes
    if exit_code in (137, -9):
        return DiagnosticEntry(
            category="os_sigkill_oom",
            severity="fatal",
            source="exit_code",
            summary=f"Process Killed by SIGKILL (exit={exit_code}) — Likely Host RAM OOM-Killer",
            matched_text=f"exit_code={exit_code}",
            remediation_hints=[
                "Check `dmesg -T | grep -i oom` or container memory limit; Linux OOM-killer sends SIGKILL without Python traceback.",
                "Reduce DataLoader `num_workers`, dataset in-memory caching, or batch_size.",
            ],
        )
    sigbus_codes = (138, -10) if sys.platform == "darwin" else (135, -7)
    if exit_code in sigbus_codes:
        return DiagnosticEntry(
            category="os_sigbus_shm",
            severity="fatal",
            source="exit_code",
            summary=f"Process Killed by SIGBUS (exit={exit_code}) — Likely Exhausted /dev/shm",
            matched_text=f"exit_code={exit_code}",
            remediation_hints=[
                "Increase shared memory (`docker run --shm-size=16g`) or reduce PyTorch DataLoader `num_workers`.",
                "Check if an mmap'd dataset file was truncated on disk.",
            ],
        )
    if exit_code in (139, -11):
        return DiagnosticEntry(
            category="os_sigsegv",
            severity="fatal",
            source="exit_code",
            summary=f"Process Crashed with SIGSEGV Segmentation Fault (exit={exit_code})",
            matched_text=f"exit_code={exit_code}",
            remediation_hints=[
                "Re-run with `python -X faulthandler` to capture the native extension stack trace.",
                "Check compiled C++/CUDA extensions, PyTorch/NumPy binary compatibility, or corrupted binaries.",
            ],
        )
    if exit_code in (134, -6):
        return DiagnosticEntry(
            category="os_sigabrt",
            severity="fatal",
            source="exit_code",
            summary=f"Process Aborted with SIGABRT (exit={exit_code})",
            matched_text=f"exit_code={exit_code}",
            remediation_hints=[
                "Usually caused by C++ assertion failure, double-free, or fatal CUDA/NCCL abort.",
                "Check preceding lines in stderr.log or run with `CUDA_LAUNCH_BLOCKING=1`.",
            ],
        )
    if exit_code == 124:
        return DiagnosticEntry(
            category="os_timeout",
            severity="fatal",
            source="exit_code",
            summary="Process Terminated by Timeout (exit=124)",
            matched_text="exit_code=124",
            remediation_hints=[
                "Execution exceeded its configured timeout; check for slow I/O, deadlocks, or increase timeout.",
            ],
        )

    # Windows NTSTATUS codes (normalize negative signed 32-bit ints to unsigned hex)
    unsigned_code = exit_code & 0xFFFFFFFF
    win_codes: Dict[int, Tuple[str, str, List[str]]] = {
        0xC0000005: (
            "win_access_violation",
            f"Windows Access Violation 0xC0000005 (exit={exit_code})",
            [
                "Native crash inside a C/C++/CUDA extension (equivalent to SIGSEGV).",
                "Re-run with `python -X faulthandler` and verify GPU driver / PyTorch wheel compatibility.",
            ],
        ),
        0xC00000FD: (
            "win_stack_overflow",
            f"Windows Stack Overflow 0xC00000FD (exit={exit_code})",
            [
                "Native recursion overflow or oversized stack allocation in C/C++ extension.",
            ],
        ),
        0xC0000409: (
            "win_fast_fail",
            f"Windows Status Stack Buffer Overrun / Fast Fail 0xC0000409 (exit={exit_code})",
            [
                "Often triggered by `std::terminate()`, Qt/GUI crash, or native CRT abort in C++/CUDA libs.",
                "Inspect stderr.log and run with `python -X faulthandler`.",
            ],
        ),
        0xC0000135: (
            "win_dll_missing",
            f"Windows DLL Not Found 0xC0000135 (exit={exit_code})",
            [
                "A required shared library (e.g., CUDA Toolkit DLL or MSVC Redistributable) is missing from PATH.",
                "Check CUDA/cuDNN DLL paths and Visual C++ Redistributable installation.",
            ],
        ),
    }
    if unsigned_code in win_codes:
        cat, desc, hints = win_codes[unsigned_code]
        return DiagnosticEntry(
            category=cat,
            severity="fatal",
            source="exit_code",
            summary=desc,
            matched_text=f"exit_code={exit_code} (0x{unsigned_code:08X})",
            remediation_hints=hints,
        )

    return None


def scan_metrics_for_anomalies(
    metrics_path: Optional[Path],
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> Optional[DiagnosticEntry]:
    """
    Stream-scan `metrics.jsonl` for NaN/Inf numeric values.
    Safely skips malformed/truncated JSONL lines, ignores metadata keys & booleans,
    avoids OverflowError on arbitrarily large JSON integers, and honors allowlist patterns.
    """
    if not metrics_path or not metrics_path.is_file():
        return None

    first_line_no: Optional[int] = None
    first_step: Optional[Any] = None
    bad_keys: List[str] = []
    bad_count = 0
    first_excerpt = ""

    try:
        with open(metrics_path, "r", encoding="utf-8", errors="replace") as fh:
            for line_no, raw in enumerate(fh, start=1):
                s = raw.strip()
                if not s:
                    continue
                try:
                    record = json.loads(s)
                except ValueError:
                    # Truncated/corrupt line (common after SIGKILL mid-write) -> skip safely
                    continue
                if not isinstance(record, dict):
                    continue

                line_bad_keys: List[str] = []
                for k, v in record.items():
                    if k in _METRIC_METADATA_KEYS or isinstance(v, bool):
                        continue
                    if isinstance(v, float):
                        if not math.isfinite(v):
                            line_bad_keys.append(str(k))
                    elif isinstance(v, str):
                        if v.strip().lower() in _NON_FINITE_STRINGS:
                            line_bad_keys.append(str(k))

                if line_bad_keys:
                    bad_count += 1
                    if first_line_no is None:
                        first_line_no = line_no
                        first_step = record.get("step")
                        first_excerpt = _truncate(s, _MAX_MATCHED_LEN)
                    for bk in line_bad_keys:
                        if bk not in bad_keys and len(bad_keys) < 8:
                            bad_keys.append(bk)
    except OSError:
        return None

    if bad_count == 0:
        return None
    if _is_ignored(first_excerpt, "nan_divergence", ignore_patterns):
        return None

    keys_str = ", ".join(bad_keys)
    step_str = f" (first at step={first_step}, line={first_line_no})" if first_step is not None else f" (first at line={first_line_no})"
    return DiagnosticEntry(
        category="nan_divergence",
        severity="anomaly",
        source="metrics.jsonl",
        line_number=first_line_no,
        summary=_truncate(
            f"Non-finite (NaN/Inf) metric values in [{keys_str}] across {bad_count} record(s){step_str}",
            _MAX_SUMMARY_LEN,
        ),
        matched_text=first_excerpt,
        remediation_hints=[
            "Lower learning rate, enable gradient clipping (`clip_grad_norm_`), or inspect loss scaling.",
            "Pass `--fail-on-anomaly` to `qr run` if NaN/Inf divergence should fail the run automatically.",
        ],
    )


def check_artifacts_integrity(
    artifacts_path: Optional[Path],
    manifest_cwd: Optional[Path] = None,
) -> List[DiagnosticEntry]:
    """
    Verify registered local artifacts in `artifacts.json` exist and non-directory files are non-empty.
    Skips remote URIs (`s3://`, `hf://`, `https://`, etc.) and resolves relative paths against `manifest_cwd`.
    """
    if not artifacts_path or not artifacts_path.is_file():
        return []
    try:
        items = json.loads(artifacts_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    if not isinstance(items, list):
        return []

    base_dir = Path(manifest_cwd) if manifest_cwd else None
    findings: List[DiagnosticEntry] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("path")
        if not raw_path or not isinstance(raw_path, str):
            continue
        if _URI_SCHEME_RE.match(raw_path.strip()):
            continue

        p = Path(raw_path)
        if not p.is_absolute():
            if base_dir is None:
                continue
            p = (base_dir / p).resolve()

        try:
            if not p.exists():
                findings.append(
                    DiagnosticEntry(
                        category="corrupt_artifact",
                        severity="warning",
                        source="artifacts.json",
                        summary=_truncate(f"Registered artifact missing on disk: {raw_path}", _MAX_SUMMARY_LEN),
                        matched_text=_truncate(raw_path, _MAX_MATCHED_LEN),
                        remediation_hints=[
                            "Verify the script saved the artifact before exiting and did not delete/overwrite it.",
                        ],
                    )
                )
            elif p.is_file() and p.stat().st_size == 0:
                findings.append(
                    DiagnosticEntry(
                        category="corrupt_artifact",
                        severity="warning",
                        source="artifacts.json",
                        summary=_truncate(f"Registered artifact is 0 bytes: {raw_path}", _MAX_SUMMARY_LEN),
                        matched_text=_truncate(raw_path, _MAX_MATCHED_LEN),
                        remediation_hints=[
                            "Check for truncated checkpoint writes, disk-full conditions, or early crashes before flush.",
                        ],
                    )
                )
        except OSError:
            continue

        if len(findings) >= 5:
            break

    return findings


def classify_sdk_exception(
    exc_info: Tuple[type, BaseException, object],
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
) -> DiagnosticEntry:
    """
    Classify an unhandled SDK exception against `DIAGNOSTIC_RULES` first (e.g.
    `torch.cuda.OutOfMemoryError` -> `cuda_oom` with dynamic hints), falling back
    to `uncaught_exception` with formatted traceback context.
    """
    import traceback

    exc_type, exc_val, exc_tb = exc_info
    qual_name = f"{exc_type.__module__}.{exc_type.__qualname__}" if exc_type.__module__ != "builtins" else exc_type.__qualname__
    exc_line = sanitize_log_line(f"{qual_name}: {exc_val}")
    short_line = sanitize_log_line(f"{exc_type.__name__}: {exc_val}")

    try:
        tb_lines = [
            _truncate(sanitize_log_line(ln.rstrip("\r\n")), _MAX_CONTEXT_LINE_LEN)
            for chunk in traceback.format_exception(exc_type, exc_val, exc_tb)
            for ln in chunk.splitlines()
            if ln.strip()
        ]
    except Exception:
        tb_lines = [exc_line]
    context = tb_lines[-_MAX_CONTEXT_LINES:]

    for candidate in (exc_line, short_line):
        rule, match, suppressed = _match_diagnostic_rule(candidate, ignore_patterns)
        if suppressed:
            break
        if rule is not None and match is not None:
            return _build_entry_from_rule(rule, match, candidate, "sdk_exception", None, context)

    return DiagnosticEntry(
        category="uncaught_exception",
        severity="fatal",
        source="sdk_exception",
        line_number=None,
        summary=_truncate(f"Uncaught Exception: {short_line}", _MAX_SUMMARY_LEN),
        matched_text=_truncate(exc_line, _MAX_MATCHED_LEN),
        context_lines=context,
        remediation_hints=[
            "Inspect the exception traceback frames in context_lines or stderr.log.",
        ],
    )


def normalize_diagnostics(
    entries: Sequence[DiagnosticEntry],
    max_entries: int = _MAX_TOTAL_DIAGNOSTICS,
) -> List[DiagnosticEntry]:
    """
    Deduplicate, enforce field truncation caps, and sort into a strict canonical
    total order ready for deterministic Phase 3 `receipt.json` SHA-256 hashing.
    """
    deduped: Dict[Tuple[str, str, str, Optional[int], str], DiagnosticEntry] = {}
    for raw in entries:
        cleaned = raw.model_copy(
            update={
                "summary": _truncate(sanitize_log_line(raw.summary), _MAX_SUMMARY_LEN),
                "matched_text": _truncate(sanitize_log_line(raw.matched_text), _MAX_MATCHED_LEN),
                "context_lines": [
                    _truncate(sanitize_log_line(c), _MAX_CONTEXT_LINE_LEN)
                    for c in raw.context_lines[:_MAX_CONTEXT_LINES]
                ],
                "remediation_hints": [
                    _truncate(sanitize_log_line(h), _MAX_SUMMARY_LEN)
                    for h in raw.remediation_hints[:8]
                ],
            }
        )
        key = (
            cleaned.category,
            cleaned.severity,
            cleaned.source,
            cleaned.line_number,
            cleaned.summary,
        )
        if key not in deduped:
            deduped[key] = cleaned

    ordered = sorted(
        deduped.values(),
        key=lambda d: (
            SEVERITY_RANK.get(d.severity, 99),
            SOURCE_PRIORITY.get(d.source, 99),
            d.source,
            d.line_number if d.line_number is not None else 0,
            d.category,
            d.summary,
            d.matched_text,
        ),
    )
    return ordered[:max_entries]


def analyze_run_integrity(
    *,
    exit_code: Optional[int],
    stderr_path: Optional[Path] = None,
    stdout_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
    artifacts_path: Optional[Path] = None,
    manifest_cwd: Optional[Path] = None,
    live_diagnostics: Optional[Sequence[DiagnosticEntry]] = None,
    telemetry_diagnostics: Optional[Sequence[DiagnosticEntry]] = None,
    exc_info: Optional[Tuple[type, BaseException, object]] = None,
    ignore_patterns: Optional[Sequence[re.Pattern[str]]] = None,
    ignore_log_errors: bool = False,
    interrupted: bool = False,
    hung_killed: bool = False,
    sister_has_metrics: bool = False,
) -> List[DiagnosticEntry]:
    """
    Unified Layer 1 + Layer 2 + Layer 3 integrity aggregator.
    - When `live_diagnostics is not None` (CLI `qr run`), skips redundant disk tail-scans.
    - Suppresses `diagnose_exit_code()` on `interrupted=True` or `hung_killed=True`
      so intentional SIGINT/SIGKILL teardown never emits false `os_sigkill_oom`.
    - Returns canonically sorted, deduplicated `DiagnosticEntry` list.
    """
    collected: List[DiagnosticEntry] = []

    # 1. Log diagnostics (Layer 1 live OR Layer 2 disk fallback)
    # Keep log scanning enabled on non-zero exits even if --ignore-log-errors is set
    # (--ignore-log-errors suppresses exit-0 failure overrides, not crash forensics)
    suppress_logs = bool(ignore_log_errors and (exit_code is None or exit_code == 0))
    if not suppress_logs:
        if live_diagnostics is not None:
            collected.extend(live_diagnostics)
        else:
            stderr_diags: List[DiagnosticEntry] = []
            stdout_diags: List[DiagnosticEntry] = []
            if stderr_path and stderr_path.is_file():
                stderr_diags = scan_file_for_diagnostics(
                    stderr_path,
                    exit_code=exit_code,
                    ignore_patterns=ignore_patterns,
                )
            if stdout_path and stdout_path.is_file():
                stdout_diags = scan_file_for_diagnostics(
                    stdout_path,
                    exit_code=exit_code,
                    ignore_patterns=ignore_patterns,
                )

            # Cross-stream disk-fallback parity (B6): on exit_code==0, if stderr.log only has a
            # generic uncaught_traceback while stdout.log proves healthy completion afterward
            # (trailing completion marker OR stdout modified >0.5s after stderr with >25 lines),
            # downgrade the generic traceback to caught_traceback (warning) so doctor/SDK never
            # misclassify a healthy run that caught a startup traceback on stderr.
            if (
                exit_code == 0
                and stderr_path
                and stdout_path
                and stderr_path.is_file()
                and stdout_path.is_file()
                and any(d.category == "uncaught_traceback" and d.severity == "fatal" for d in stderr_diags)
            ):
                stdout_proved_healthy = False
                try:
                    stdout_tail = _read_tail_lines(stdout_path)
                    if stdout_tail:
                        tail_check = stdout_tail[-_TRAILING_EOF_WINDOW:]
                        if any(_COMPLETION_MARKER_RE.search(sanitize_log_line(t)) for _, t in tail_check):
                            stdout_proved_healthy = True
                        elif len(stdout_tail) > _TRAILING_EOF_WINDOW:
                            st_err = stderr_path.stat()
                            st_out = stdout_path.stat()
                            if (st_out.st_mtime - st_err.st_mtime) >= 0.5:
                                stdout_proved_healthy = True
                except OSError:
                    pass
                if stdout_proved_healthy:
                    stderr_diags = [
                        d.model_copy(
                            update={
                                "category": "caught_traceback",
                                "severity": "warning",
                                "summary": d.summary.replace("Uncaught Traceback", "Handled Traceback (recovered)"),
                                "remediation_hints": [
                                    "Traceback occurred before subsequent stdout output/completion; inspect if unexpected."
                                ],
                            }
                        )
                        if (d.category == "uncaught_traceback" and d.severity == "fatal")
                        else d
                        for d in stderr_diags
                    ]

            collected.extend(stderr_diags)
            collected.extend(stdout_diags)

    # 2. SDK unhandled exception classification (deduplicate redundant stderr.log traceback)
    if exc_info is not None:
        sdk_diag = classify_sdk_exception(exc_info, ignore_patterns=ignore_patterns)
        collected = [
            d for d in collected
            if not (
                d.source == "stderr.log"
                and (
                    d.category == "uncaught_traceback"
                    or (d.severity == "fatal" and d.category == sdk_diag.category)
                )
            )
        ]
        collected.append(sdk_diag)

    # 3. Telemetry / Watchdog diagnostics (Layer 3)
    if telemetry_diagnostics:
        collected.extend(telemetry_diagnostics)

    # 4. OS Exit Code / Signal diagnosis (skip on user interrupt or QR watchdog kill)
    if not interrupted and not hung_killed:
        exit_diag = diagnose_exit_code(exit_code)
        if exit_diag is not None:
            collected.append(exit_diag)

    # 5. metrics.jsonl NaN/Inf scan
    metric_diag = scan_metrics_for_anomalies(metrics_path, ignore_patterns=ignore_patterns)
    if metric_diag is not None:
        collected.append(metric_diag)

    # 6. Registered artifacts integrity check
    collected.extend(check_artifacts_integrity(artifacts_path, manifest_cwd=manifest_cwd))

    # 7. Silent zero-work warning (only when exit=0, no fatal diagnostic, empty metrics, and sister runs logged metrics)
    has_fatal = any(d.severity == "fatal" for d in collected)
    if exit_code == 0 and not interrupted and not hung_killed and not has_fatal and sister_has_metrics:
        metrics_empty = True
        if metrics_path and metrics_path.is_file():
            try:
                metrics_empty = metrics_path.stat().st_size == 0
            except OSError:
                metrics_empty = True
        if metrics_empty:
            collected.append(
                DiagnosticEntry(
                    category="zero_work_warning",
                    severity="warning",
                    source="metrics.jsonl",
                    summary="Silent Zero-Work Warning: run exited 0 with no metrics logged (prior sister runs logged metrics)",
                    matched_text="metrics.jsonl missing or empty",
                    remediation_hints=[
                        "Verify the training loop actually executed and was not bypassed by an early return or empty dataset split.",
                    ],
                )
            )

    return normalize_diagnostics(collected)
