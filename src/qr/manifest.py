"""
Run Manifest Data Models (Schema v0.1)
======================================
Defines the schema for captured experiment provenance, execution metadata,
inputs, outputs, and system state according to the QR v0.1 specification.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class GitSnapshot(BaseModel):
    """Git version control state at the time of snapshotting."""
    commit: Optional[str] = Field(default=None, description="HEAD commit hash")
    branch: Optional[str] = Field(default=None, description="Active branch name")
    dirty: bool = Field(default=False, description="Whether working tree had uncommitted changes")
    diff_file: Optional[str] = Field(default=None, description="Relative path to git.diff if dirty")
    remote_url: Optional[str] = Field(default=None, description="Origin remote repository URL")
    modified_files: List[str] = Field(default_factory=list, description="List of uncommitted modified files")
    untracked_ignored: List[str] = Field(default_factory=list, description="List of untracked files ignored due to .qrignore or size limits")



class RuntimeSnapshot(BaseModel):
    """Runtime execution environment snapshot."""
    os: str = Field(description="Operating system name and version")
    python_version: str = Field(description="Python version string")
    python_executable: str = Field(description="Path to python binary")
    packages_lock: Optional[str] = Field(default=None, description="Relative path to pip/uv lock file")
    env_vars: Dict[str, str] = Field(default_factory=dict, description="Captured non-secret environment variables")
    pid: Optional[int] = Field(default=None, description="Process ID of the executing process")
    os_details: Optional[Dict[str, Any]] = Field(default=None, description="Detailed OS platform, build number, and kernel specs")
    packages_direct: List[Dict[str, Any]] = Field(default_factory=list, description="Direct core dependencies imported by script")
    packages_direct_file: Optional[str] = Field(default=None, description="Relative path to direct packages list")


class HardwareSnapshot(BaseModel):
    """Hardware resources available at run time."""
    cpu: Optional[str] = Field(default=None, description="CPU model name")
    cpu_count: Optional[int] = Field(default=None, description="Number of logical CPU cores")
    ram_gb: Optional[float] = Field(default=None, description="Total system RAM in gigabytes")
    gpu: List[str] = Field(default_factory=list, description="List of GPU device names")
    gpu_driver: Optional[str] = Field(default=None, description="NVIDIA/accelerator driver version")
    cpu_driver: Optional[str] = Field(default=None, description="Processor driver version / device name")
    cuda: Optional[str] = Field(default=None, description="CUDA runtime version")
    cpu_details: Optional[Dict[str, Any]] = Field(default=None, description="Detailed CPU architecture, cores, threads, clock, cache")
    ram_details: Optional[Dict[str, Any]] = Field(default=None, description="Detailed RAM bus speed, DDR type, modules")
    gpu_details: List[Dict[str, Any]] = Field(default_factory=list, description="Detailed GPU VRAM, compute capability, driver model")


class DatasetInput(BaseModel):
    """Declared dataset reference and fingerprint."""
    name: str = Field(description="Dataset identifier or name")
    uri: str = Field(description="Path or URI to the dataset")
    version: Optional[str] = Field(default=None, description="Dataset version tag")
    fingerprint: Optional[str] = Field(default=None, description="Cryptographic hash or checksum")
    sha256: Optional[str] = Field(default=None, description="SHA-256 hash or checksum")
    tag: Optional[str] = Field(default=None, description="Dataset split or stage tag, e.g. train, test, val")
    samples: Optional[int] = Field(default=None, description="Total sample count or number of items/rows in the dataset")
    preview: Optional[Any] = Field(default=None, description="Sample preview rows, schema snippet, or summary dictionary")

    @property
    def path(self) -> str:
        return self.uri


class RunInputs(BaseModel):
    """Declared or detected inputs to the experiment."""
    configs: List[str] = Field(default_factory=list, description="Config file paths detected or declared")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="CLI parameters extracted from command argv")
    parameter_overrides: Dict[str, Any] = Field(default_factory=dict, description="Metadata on parameter sources and overrides")
    datasets: List[DatasetInput] = Field(default_factory=list, description="Input dataset references")


class ArtifactItem(BaseModel):
    """Declared or detected artifact output."""
    path: str = Field(description="File or directory path")
    kind: Optional[str] = Field(default="generic", description="Kind of artifact (model, log, eval, etc.)")
    size_bytes: Optional[int] = Field(default=None, description="File size in bytes")
    checksum: Optional[str] = Field(default=None, description="SHA256 checksum if calculated")


class Timestamps(BaseModel):
    """Run lifecycle timestamps in ISO 8601 format."""
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: Optional[str] = Field(default=None)


class DiagnosticEntry(BaseModel):
    """Structured, canonically-sortable execution diagnostic ready for Phase 3 receipt hashing."""
    category: str = Field(description="Machine-readable category (e.g. cuda_oom, nan_divergence, os_sigkill_oom)")
    severity: Literal["fatal", "anomaly", "warning"] = Field(description="fatal | anomaly | warning")
    source: str = Field(description="stderr.log | stdout.log | sdk_exception | metrics.jsonl | telemetry.jsonl | exit_code | artifacts.json")
    line_number: Optional[int] = Field(default=None, description="Exact or estimated 1-based line number")
    summary: str = Field(description="Concise human-readable diagnostic summary (<= 240 chars)")
    matched_text: str = Field(default="", description="ANSI-stripped offending excerpt (<= 500 chars)")
    context_lines: List[str] = Field(default_factory=list, description="Up to 20 ANSI-stripped surrounding lines (each <= 500 chars)")
    remediation_hints: List[str] = Field(default_factory=list, description="Actionable remediation steps for human & AI agent")


class TelemetrySummary(BaseModel):
    """Aggregated physical hardware & process telemetry recorded during execution."""
    samples_count: int = 0
    sample_interval_seconds: Optional[float] = None
    gpu_util_avg: Optional[float] = None
    gpu_util_max: Optional[float] = None
    vram_peak_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    gpu_power_avg_w: Optional[float] = None
    gpu_temp_max_c: Optional[float] = None
    process_rss_peak_mb: Optional[float] = None
    process_cpu_avg_pct: Optional[float] = None
    dataloader_bottleneck: bool = False
    hung_detected: bool = False

    @field_validator(
        "sample_interval_seconds",
        "gpu_util_avg",
        "gpu_util_max",
        "vram_peak_mb",
        "vram_total_mb",
        "gpu_power_avg_w",
        "gpu_temp_max_c",
        "process_rss_peak_mb",
        "process_cpu_avg_pct",
        mode="before",
    )
    @classmethod
    def _sanitize_finite_float(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        return round(f, 2)


class RunManifest(BaseModel):
    """The central Run Manifest (v0.1) recording complete execution provenance."""
    schema_version: str = Field(default="0.1", description="QR manifest schema version")
    run_id: str = Field(description="Unique Run identifier (e.g. QR-20260914-A7F2)")
    parent_run_id: Optional[str] = Field(default=None, description="Parent run ID if this is a rerun")
    entrypoint: Optional[str] = Field(default=None, description="Normalized script path or entrypoint executed")
    execution_fingerprint: Optional[str] = Field(default=None, description="Deterministic fingerprint of code, params, and datasets")
    tags: List[str] = Field(default_factory=list, description="Tags associated with this run")
    command: List[str] = Field(description="Executed command and arguments")
    cwd: str = Field(description="Working directory where run was initiated")
    timestamps: Timestamps = Field(default_factory=Timestamps)
    git: Optional[GitSnapshot] = Field(default=None)
    runtime: RuntimeSnapshot
    hardware: HardwareSnapshot
    inputs: RunInputs = Field(default_factory=RunInputs)
    notes: Optional[str] = Field(default=None, description="User research notes or annotations")
    pid: Optional[int] = Field(default=None, description="Process ID of the run")
    status: Literal["created", "running", "completed", "failed", "interrupted"] = Field(
        default="created",
        description="created | running | completed | failed | interrupted",
    )
    exit_code: Optional[int] = Field(default=None)
    duration_seconds: Optional[float] = Field(default=None)
    restorability_score: Optional[int] = Field(default=None, description="Calculated restorability score (0-100)")
    restorability_status: Optional[str] = Field(default=None, description="HIGHLY_RESTORABLE | PARTIALLY_RESTORABLE | LOW_RESTORABILITY")
    error_reason: Optional[str] = Field(default=None, description="Detailed diagnostic error message if execution failed or fatal logs were detected")
    diagnostics: List[DiagnosticEntry] = Field(default_factory=list, description="Canonically ordered structured execution diagnostics")
    telemetry_file: Optional[str] = Field(default=None, description="Relative path to telemetry.jsonl if hardware/process sampling occurred")
    telemetry_summary: Optional[TelemetrySummary] = Field(default=None, description="Aggregated GPU/VRAM/RAM/CPU telemetry summary")
    metrics_file: Optional[str] = Field(default="metrics.jsonl")
    artifacts_file: Optional[str] = Field(default="artifacts.json")
    stdout_file: Optional[str] = Field(default="stdout.log")
    stderr_file: Optional[str] = Field(default="stderr.log")

    def to_json(self, indent: int = 2) -> str:
        """Serialize manifest to JSON string."""
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> RunManifest:
        """Deserialize manifest from JSON string."""
        return cls.model_validate_json(json_str)

    @classmethod
    def from_file(cls, path: Path) -> RunManifest:
        """Load manifest from file."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
