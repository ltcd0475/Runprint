"""
Phase 2 Execution Integrity Engine v2 & Lazy-Start Telemetry Tests
==================================================================
Covers all 3 integrity layers, 4 legacy bug fixes, false-positive immunity,
allowlist filtering, OS signals/Win32 exit codes, metrics NaN/Inf, zero-work
and corrupt artifact checks, SDK-only & nested-under-CLI runs, lazy-start
telemetry zero-overhead, Hang Watchdog warn/kill, canonical determinism,
`qr show --json`, bundle telemetry pack/unpack, and `/api/runs/<id>/telemetry`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

from click.testing import CliRunner
from pydantic import ValidationError
import pytest

from qr.bundle import create_reproducibility_bundle, unpack_reproducibility_bundle
from qr.cli import main
from qr.error_detector import (
    StreamingLogInspector,
    _read_tail_lines,
    analyze_run_integrity,
    check_artifacts_integrity,
    diagnose_exit_code,
    load_ignore_patterns,
    normalize_diagnostics,
    scan_file_for_diagnostics,
    scan_file_for_fatal_errors,
    scan_metrics_for_anomalies,
)
from qr.manifest import (
    DiagnosticEntry,
    GitSnapshot,
    HardwareSnapshot,
    RunInputs,
    RunManifest,
    RuntimeSnapshot,
    TelemetrySummary,
    Timestamps,
)
from qr.project import init_project
from qr.scoring import calculate_restorability_score
import qr.sdk as qr_sdk
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage, safe_relative_path
from qr.telemetry import (
    TelemetryMonitor,
    _NvidiaSmiLoopSampler,
    _ProcessTreeSampler,
    _parse_cuda_visible_devices,
    parse_duration_seconds,
)
from qr.ui.server import create_server, get_run_latest_metrics


# ==============================================================================
# 1. Legacy Bug Fixes & False-Positive Immunity
# ==============================================================================


def test_read_tail_lines_accurate_line_estimate_on_large_file(tmp_path: Path):
    """_read_tail_lines must estimate line offset from `file_size - max_bytes`, not `file_size`."""
    big_log = tmp_path / "big.log"
    total_lines = 12000
    line_template = "Epoch step normal training log output padding 0123456789\n"  # 57 bytes
    big_log.write_text(line_template * total_lines, encoding="utf-8")

    tail = _read_tail_lines(big_log, max_bytes=128 * 1024)
    assert len(tail) > 1000
    first_est = tail[0][0]
    last_est = tail[-1][0]
    # Exact tail starts around line 9700 and ends near 12000 (old bug gave ~12000 as start!)
    assert 9000 <= first_est <= 10500
    assert abs(last_est - total_lines) <= 200


def test_unsuccessful_word_does_not_suppress_traceback(tmp_path: Path):
    """Word 'UNSUCCESSFUL' must NOT falsely match completion check and hide real tracebacks."""
    log_file = tmp_path / "stderr.log"
    log_file.write_text(
        "Traceback (most recent call last):\n"
        '  File "train.py", line 42, in main\n'
        "    run_step()\n"
        "pydantic.ValidationError: invalid config field\n"
        "Job status: UNSUCCESSFUL\n",
        encoding="utf-8",
    )
    match = scan_file_for_fatal_errors(log_file)
    assert match is not None
    assert match.category == "uncaught_traceback"
    assert "pydantic.ValidationError" in match.matched_text


def test_dotted_exceptions_exception_group_and_long_traceback(tmp_path: Path):
    """Detect dotted exceptions, ExceptionGroup, >60-line tracebacks, and ignore ProcessGroup."""
    # 1. 120-line traceback with dotted exception
    frames = ["Traceback (most recent call last):"]
    for i in range(60):
        frames.append(f'  File "mod_{i}.py", line {i + 1}, in fn_{i}')
        frames.append("    torch.distributed.ProcessGroup")  # indented class name must NOT trigger!
    frames.append("requests.exceptions.ConnectionError: upstream reset")
    f1 = tmp_path / "long_tb.log"
    f1.write_text("\n".join(frames) + "\n", encoding="utf-8")

    diags1 = scan_file_for_diagnostics(f1, exit_code=0)
    fatal1 = [d for d in diags1 if d.severity == "fatal"]
    assert len(fatal1) == 1
    assert fatal1[0].category == "uncaught_traceback"
    assert "requests.exceptions.ConnectionError" in fatal1[0].matched_text
    assert "ProcessGroup" not in fatal1[0].matched_text

    # 2. ExceptionGroup
    f2 = tmp_path / "exc_group.log"
    f2.write_text(
        "Traceback (most recent call last):\n"
        '  File "runner.py", line 10, in <module>\n'
        "    raise ExceptionGroup('tasks failed', [ValueError('bad')])\n"
        "ExceptionGroup: tasks failed (1 sub-exception)\n",
        encoding="utf-8",
    )
    m2 = scan_file_for_fatal_errors(f2)
    assert m2 is not None
    assert "ExceptionGroup" in m2.matched_text


def test_ansi_color_codes_stripped_and_no_redos_on_huge_line():
    """ANSI-colored CUDA/tracebacks are detected, and 100KB lines finish in milliseconds."""
    inspector = StreamingLogInspector()
    inspector.on_line("stderr.log", "\x1b[1;31mtorch.cuda.OutOfMemoryError:\x1b[0m CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has 24.00 GiB total.")

    t0 = time.perf_counter()
    inspector.on_line("stdout.log", "PTXAS " + ("x" * 100_000) + " normal")
    inspector.on_line("stdout.log", "Function " + ("a" * 100_000) + " ok")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5

    diags = inspector.finalize(exit_code=0)
    assert len(diags) == 1
    assert diags[0].category == "cuda_oom"
    assert "\x1b" not in diags[0].matched_text
    assert any("512.00 MiB" in h and "24.00 GiB" in h for h in diags[0].remediation_hints)


def test_healthy_distributed_amp_and_caught_retry_logs_do_not_false_fail():
    """Healthy TCPStore/RCCL startup, single FP16 grad_norm=inf, and mid-run caught retry must NOT fail."""
    inspector = StreamingLogInspector()
    lines = [
        "[INFO] Initializing TCPStore on 127.0.0.1:29500",
        "[INFO] Using RCCL 2.18.3 backend",
        "[INFO] Added MemoryError guard to dataloader",
        "[INFO] step=1 loss: 0.912, grad_norm: inf",  # single FP16 GradScaler backoff
        "[INFO] step=2 loss: 0.850, grad_norm: 1.42",
        "Traceback (most recent call last):",
        '  File "retry.py", line 14, in fetch',
        "    raise ValueError('transient network blip')",
        "ValueError: transient network blip",
        "[INFO] Retried successfully, continuing training...",
    ] + [f"[INFO] step={i} loss: {max(0.1, 0.8 - i * 0.001):.4f}" for i in range(3, 230)]
    for ln in lines:
        inspector.on_line("stderr.log", ln)

    diags = inspector.finalize(exit_code=0)
    assert not any(d.severity == "fatal" for d in diags)
    assert not any(d.severity == "anomaly" for d in diags)
    # Mid-run handled traceback downgraded to warning
    assert any(d.category == "caught_traceback" and d.severity == "warning" for d in diags)


def test_persistent_grad_norm_inf_triggers_anomaly():
    """3+ consecutive grad_norm=inf lines trigger nan_divergence anomaly."""
    inspector = StreamingLogInspector()
    inspector.on_line("stdout.log", "step=1 loss=0.5 grad_norm=inf")
    inspector.on_line("stdout.log", "step=2 loss=0.5 grad_norm=inf")
    inspector.on_line("stdout.log", "step=3 loss=0.5 grad_norm=inf")
    diags = inspector.finalize(exit_code=0)
    assert any(d.category == "nan_divergence" and d.severity == "anomaly" for d in diags)


# ==============================================================================
# 2. Layer 1 Streaming, Catalog, Allowlist, Per-Stream Isolation & Determinism
# ==============================================================================


def test_live_stream_catches_early_error_buried_under_2mb_logs(tmp_path: Path, monkeypatch):
    """Error at line 5 buried under >2MB of subsequent logs is still caught live with exact line."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])

    script = tmp_path / "buried_oom.py"
    script.write_text(
        "import sys\n"
        "for i in range(4):\n"
        "    print(f'setup line {i}')\n"
        "print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB.', file=sys.stderr)\n"
        "chunk = 'NORMAL_LOG_PADDING_' * 50\n"
        "for i in range(2500):\n"
        "    print(f'{i}: {chunk}')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )

    res = runner.invoke(main, ["run", "--no-telemetry", "--", "python", str(script)])
    assert res.exit_code == 42
    qr_dir = tmp_path / ".qr"
    runs = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)
    storage = RunStorage(qr_dir, runs[0]["run_id"])
    mf = storage.load_manifest()
    assert mf.status == "failed"
    assert mf.exit_code == 0
    assert any(d.category == "cuda_oom" and d.source == "stderr.log" and d.line_number == 1 for d in mf.diagnostics)


@pytest.mark.parametrize(
    "sample_line,expected_cat,expected_sev",
    [
        ("RuntimeError: MPS backend out of memory (MPS allocated: 12.0 GB)", "mps_oom", "fatal"),
        ("RuntimeError: HIP error: hipErrorOutOfMemory", "rocm_error", "fatal"),
        ("XlaRuntimeError: RESOURCE_EXHAUSTED on TPU core 0", "xla_error", "fatal"),
        ("torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:", "triton_inductor_error", "fatal"),
        ("triton.runtime.errors.OutOfResources: out of resource: shared memory", "triton_inductor_error", "fatal"),
        ("RuntimeError: DataLoader worker (pid 4231) is killed by signal: Bus error.", "dataloader_worker_killed", "fatal"),
        ("MemoryError: Unable to allocate 32.0 GiB for an array", "host_oom", "fatal"),
        ("OSError: [Errno 28] No space left on device", "disk_full", "fatal"),
        ("torch.distributed.elastic.multiprocessing.errors.ChildFailedError: train.py FAILED", "torchrun_child_failed", "fatal"),
        ("DistStoreError: Timed out after 300 seconds", "dist_store_error", "fatal"),
        ("vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue", "vllm_engine_dead", "fatal"),
        ("ray.exceptions.RayTaskError(RuntimeError): worker died", "ray_task_error", "fatal"),
        ("safetensors_rust.SafetensorError: Error while deserializing header", "hf_safetensor_error", "fatal"),
        ("huggingface_hub.errors.HfHubHTTPError: 401 Client Error", "hf_hub_error", "fatal"),
        ("Epoch 2 | train_loss: nan | lr: 1e-4", "nan_divergence", "anomaly"),
    ],
)
def test_expanded_ml_dl_catalog(sample_line: str, expected_cat: str, expected_sev: str):
    inspector = StreamingLogInspector()
    inspector.on_line("stderr.log", sample_line)
    diags = inspector.finalize(exit_code=0)
    assert any(d.category == expected_cat and d.severity == expected_sev for d in diags)
    matched = [d for d in diags if d.category == expected_cat][0]
    assert len(matched.remediation_hints) >= 1


def test_allowlist_cli_and_project_file_suppresses_and_doctor_respects(tmp_path: Path, monkeypatch):
    """--ignore-error-pattern and .qr/ignore-errors suppress intentional matches on both run and doctor."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    qr_dir = tmp_path / ".qr"

    # Invalid regex in .qr/ignore-errors writes warning to stderr, never crashes
    (qr_dir / "ignore-errors").write_text(
        "# comment line\n"
        "[unclosed_bad_regex\n"
        "(a+)+$\n"
        "MOCK_EXPECTED_OOM\n",
        encoding="utf-8",
    )
    pats = load_ignore_patterns(qr_dir)
    assert len(pats) == 1

    script = tmp_path / "mock_test.py"
    script.write_text(
        "import sys\n"
        "print('MOCK_EXPECTED_OOM: CUDA error: out of memory', file=sys.stderr)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    res = runner.invoke(main, ["run", "--no-telemetry", "--", "python", str(script)])
    assert res.exit_code == 0
    assert "Run completed" in res.output

    # doctor must also respect .qr/ignore-errors and report clean
    doc = runner.invoke(main, ["doctor"])
    assert "Zero swallowed CUDA/OOM errors" in doc.output

    # CLI --ignore-error-pattern also suppresses on demand
    script2 = tmp_path / "mock_test2.py"
    script2.write_text(
        "import sys\n"
        "print('CUSTOM_OK_MARKER: CUDA error: out of memory', file=sys.stderr)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    res2 = runner.invoke(
        main,
        ["run", "--no-telemetry", "--ignore-error-pattern", "CUSTOM_OK_MARKER", "--", "python", str(script2)],
    )
    assert res2.exit_code == 0
    assert "Run completed" in res2.output


def test_canonical_determinism_and_source_priority():
    """stderr.log CUDA OOM always sorts before exit_code=134 SIGABRT regardless of arrival order."""
    d_exit = DiagnosticEntry(category="os_sigabrt", severity="fatal", source="exit_code", summary="SIGABRT")
    d_oom = DiagnosticEntry(category="cuda_oom", severity="fatal", source="stderr.log", line_number=12, summary="CUDA OOM")
    d_warn = DiagnosticEntry(category="zero_work_warning", severity="warning", source="metrics.jsonl", summary="Zero work")

    out_a = normalize_diagnostics([d_exit, d_warn, d_oom])
    out_b = normalize_diagnostics([d_warn, d_oom, d_exit])
    assert [d.model_dump() for d in out_a] == [d.model_dump() for d in out_b]
    assert out_a[0].category == "cuda_oom"
    assert out_a[1].category == "os_sigabrt"
    assert out_a[2].category == "zero_work_warning"


# ==============================================================================
# 3. Layer 2 OS Signals, Metrics NaN, Artifacts, Zero-Work, SDK & Rerun
# ==============================================================================


@pytest.mark.parametrize(
    "code,expected_cat",
    [
        (137, "os_sigkill_oom"),
        (-9, "os_sigkill_oom"),
        (139, "os_sigsegv"),
        (134, "os_sigabrt"),
        (124, "os_timeout"),
        (0xC0000005, "win_access_violation"),
        (-1073741819, "win_access_violation"),
        (0xC00000FD, "win_stack_overflow"),
        (0xC0000409, "win_fast_fail"),
        (0xC0000135, "win_dll_missing"),
    ],
)
def test_os_exit_code_diagnosis_and_suppression_on_kill(code: int, expected_cat: str, monkeypatch):
    diag = diagnose_exit_code(code)
    assert diag is not None
    assert diag.category == expected_cat
    assert diag.severity == "fatal"

    # Cross-platform SIGBUS codes (Linux 135/-7 vs macOS 138/-10)
    monkeypatch.setattr(sys, "platform", "linux")
    for c in (135, -7):
        d = diagnose_exit_code(c)
        assert d is not None and d.category == "os_sigbus_shm"
    monkeypatch.setattr(sys, "platform", "darwin")
    for c in (138, -10):
        d = diagnose_exit_code(c)
        assert d is not None and d.category == "os_sigbus_shm"

    # Must NOT emit false os_sigkill_oom when QR itself killed/interrupted the run
    diags_int = analyze_run_integrity(exit_code=-9, interrupted=True)
    assert not any(d.category == "os_sigkill_oom" for d in diags_int)
    diags_hung = analyze_run_integrity(exit_code=-9, hung_killed=True)
    assert not any(d.category == "os_sigkill_oom" for d in diags_hung)


def test_metrics_nan_anomaly_default_vs_fail_on_anomaly_and_tag_inf(tmp_path: Path, monkeypatch):
    """NaN in metrics.jsonl keeps completed + HIGHLY_RESTORABLE by default; --fail-on-anomaly returns 42."""
    # Metadata key tag="inf" and truncated JSON line must NOT false-trigger
    clean_metrics = tmp_path / "clean_metrics.jsonl"
    clean_metrics.write_text(
        '{"step": 1, "acc": 0.91, "tag": "inf", "flag": true}\n'
        '{"step": 2, "truncated_line\n',
        encoding="utf-8",
    )
    assert scan_metrics_for_anomalies(clean_metrics) is None

    # Now test real CLI run logging NaN metric
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])

    nan_script = tmp_path / "nan_run.py"
    nan_script.write_text(
        "import qr\n"
        "qr.log_metric({'loss': float('nan')}, step=1)\n",
        encoding="utf-8",
    )

    # Default: status=completed, exit=0, error_reason=None (restorability NOT downgraded!), anomaly recorded
    r_default = runner.invoke(main, ["run", "--no-telemetry", "--", "python", str(nan_script)])
    assert r_default.exit_code == 0
    qr_dir = tmp_path / ".qr"
    runs = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)
    mf_default = RunStorage(qr_dir, runs[0]["run_id"]).load_manifest()
    assert mf_default.status == "completed"
    assert mf_default.error_reason is None
    assert any(d.category == "nan_divergence" and d.severity == "anomaly" for d in mf_default.diagnostics)

    # Verify a fully tracked manifest with NaN anomaly (default non-fatal) keeps HIGHLY_RESTORABLE
    full_run_dir = tmp_path / "full_score_run"
    full_run_dir.mkdir()
    (full_run_dir / "packages.lock").write_text("click==8.1.7\n", encoding="utf-8")
    full_mf = mf_default.model_copy(
        update={
            "git": GitSnapshot(commit="a" * 40, branch="main", dirty=False),
            "runtime": RuntimeSnapshot(
                os="test",
                python_version="3.13.0",
                python_executable="python",
                packages_lock="packages.lock",
            ),
        }
    )
    score_report = calculate_restorability_score(full_mf, full_run_dir)
    assert score_report.status == "HIGHLY_RESTORABLE"

    # With --fail-on-anomaly: status=failed, OS exit=42, manifest.exit_code=0
    r_strict = runner.invoke(main, ["run", "--no-telemetry", "--fail-on-anomaly", "--", "python", str(nan_script)])
    assert r_strict.exit_code == 42
    runs2 = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)
    mf_strict = RunStorage(qr_dir, runs2[0]["run_id"]).load_manifest()
    assert mf_strict.status == "failed"
    assert mf_strict.exit_code == 0
    assert mf_strict.error_reason is not None


def test_artifacts_integrity_handles_dirs_uris_missing_and_empty(tmp_path: Path):
    """Valid dirs and remote URIs are ignored; missing or 0-byte local files trigger warnings."""
    ok_dir = tmp_path / "ckpt_dir"
    ok_dir.mkdir()
    ok_file = tmp_path / "good.pt"
    ok_file.write_bytes(b"weights")
    empty_file = tmp_path / "empty.pt"
    empty_file.write_bytes(b"")

    arts_path = tmp_path / "artifacts.json"
    arts_path.write_text(
        json.dumps(
            [
                {"path": "ckpt_dir", "kind": "model"},
                {"path": "good.pt", "kind": "model"},
                {"path": "empty.pt", "kind": "model"},
                {"path": "missing.pt", "kind": "model"},
                {"path": "s3://bucket/model.safetensors", "kind": "model"},
            ]
        ),
        encoding="utf-8",
    )
    findings = check_artifacts_integrity(arts_path, manifest_cwd=tmp_path)
    assert len(findings) == 2
    summaries = " ".join(f.summary for f in findings)
    assert "empty.pt" in summaries
    assert "missing.pt" in summaries
    assert "ckpt_dir" not in summaries
    assert "s3://" not in summaries


def test_zero_work_warning_exact_entrypoint_only(tmp_path: Path, monkeypatch):
    """zero_work_warning checks exact entrypoint (not pretrain.py vs train.py, not -c, not self)."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    qr_dir = tmp_path / ".qr"

    # Script 1 logs metrics
    train_py = tmp_path / "train.py"
    train_py.write_text(
        "import sys, qr\n"
        "if '--empty' not in sys.argv:\n"
        "    qr.log_metric({'loss': 0.25}, step=1)\n",
        encoding="utf-8",
    )
    pretrain_py = tmp_path / "pretrain.py"
    pretrain_py.write_text("print('pretrain ok')\n", encoding="utf-8")

    assert runner.invoke(main, ["run", "--no-telemetry", "--", "python", "train.py"]).exit_code == 0

    # Running pretrain.py with no metrics must NOT trigger zero_work_warning from train.py
    assert runner.invoke(main, ["run", "--no-telemetry", "--", "python", "pretrain.py"]).exit_code == 0
    idx = RunIndex(qr_dir / "index.sqlite")
    pre_run = idx.list_runs(limit=1)[0]
    pre_mf = RunStorage(qr_dir, pre_run["run_id"]).load_manifest()
    assert not any(d.category == "zero_work_warning" for d in pre_mf.diagnostics)

    # Running train.py --empty with 0 metrics MUST trigger zero_work_warning
    assert runner.invoke(main, ["run", "--no-telemetry", "--", "python", "train.py", "--empty"]).exit_code == 0
    empty_run = idx.list_runs(limit=1)[0]
    empty_mf = RunStorage(qr_dir, empty_run["run_id"]).load_manifest()
    assert empty_mf.status == "completed"
    assert empty_mf.error_reason is None
    assert any(d.category == "zero_work_warning" and d.severity == "warning" for d in empty_mf.diagnostics)

    # Inline `python -c` runs must NEVER trigger zero_work_warning even if prior `-c` logged metrics
    assert runner.invoke(main, ["run", "--no-telemetry", "--", "python", "-c", "import qr; qr.log_metric({'loss': 0.1}, step=1)"]).exit_code == 0
    assert runner.invoke(main, ["run", "--no-telemetry", "--", "python", "-c", "print('inline ok')"]).exit_code == 0
    c_run = idx.list_runs(limit=1)[0]
    c_mf = RunStorage(qr_dir, c_run["run_id"]).load_manifest()
    assert not any(d.category == "zero_work_warning" for d in c_mf.diagnostics)


def test_sdk_only_captures_exception_swallowed_cuda_and_system_exit(tmp_path: Path, monkeypatch):
    """SDK-only runs capture classified exceptions, swallowed CUDA errors, and SystemExit(0)."""
    monkeypatch.chdir(tmp_path)
    qr_sdk._reset_sdk_state()
    init_project(tmp_path)
    qr_dir = tmp_path / ".qr"

    # 1. Uncaught CUDA OOM-like RuntimeError inside `with qr.run()`
    with pytest.raises(RuntimeError):
        with qr_sdk.run(tag="sdk_oom") as r:
            oom_run_id = r.run_id
            raise RuntimeError("CUDA error: out of memory")

    mf_oom = RunStorage(qr_dir, oom_run_id).load_manifest()
    assert mf_oom.status == "failed"
    assert any(d.category == "cuda_oom" and d.source == "sdk_exception" for d in mf_oom.diagnostics)
    assert mf_oom.error_reason is not None

    # 2. Swallowed CUDA error printed to stderr inside `with qr.run()`
    with qr_sdk.run(tag="sdk_swallowed") as r2:
        swallowed_id = r2.run_id
        print("CUDA error: device-side assert triggered", file=os.sys.stderr)

    mf_sw = RunStorage(qr_dir, swallowed_id).load_manifest()
    assert mf_sw.status == "failed"
    assert any(d.category == "cuda_assert" for d in mf_sw.diagnostics)

    # 3. SystemExit(0) inside `with qr.run()` stays completed with exit_code=0
    with pytest.raises(SystemExit):
        with qr_sdk.run(tag="sdk_exit0") as r3:
            exit0_id = r3.run_id
            raise SystemExit(0)

    mf_e0 = RunStorage(qr_dir, exit0_id).load_manifest()
    assert mf_e0.status == "completed"
    assert mf_e0.exit_code == 0
    assert mf_e0.error_reason is None
    qr_sdk._reset_sdk_state()


def test_rerun_compatible_with_new_run_options(tmp_path: Path, monkeypatch):
    """`qr rerun` invokes `run()` via ctx.invoke and must succeed with all new Phase 2 defaults."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    script = tmp_path / "hello.py"
    script.write_text("print('rerun ok')\n", encoding="utf-8")

    r1 = runner.invoke(main, ["run", "--no-telemetry", "--", "python", "hello.py"])
    assert r1.exit_code == 0
    first_id = RunIndex(tmp_path / ".qr" / "index.sqlite").list_runs(limit=1)[0]["run_id"]

    r2 = runner.invoke(main, ["rerun", first_id])
    assert r2.exit_code == 0, r2.output
    assert "rerun ok" in r2.output


# ==============================================================================
# 4. Layer 3 Lazy-Start Telemetry & Hang Watchdog
# ==============================================================================


def test_parse_duration_and_cuda_visible_devices():
    assert parse_duration_seconds("30s") == 30.0
    assert parse_duration_seconds("15m") == 900.0
    assert parse_duration_seconds("2h") == 7200.0
    assert parse_duration_seconds("120") == 120.0
    with pytest.raises(ValueError):
        parse_duration_seconds("0s")
    with pytest.raises(ValueError):
        parse_duration_seconds("not_a_duration")

    assert _parse_cuda_visible_devices("")[0] == "none"
    assert _parse_cuda_visible_devices("-1")[0] == "none"
    assert _parse_cuda_visible_devices("NoDevFiles")[0] == "none"
    # M4: negative token terminates list while preserving earlier valid GPUs
    mode_neg, idxs_neg, _ = _parse_cuda_visible_devices("0,-1,2")
    assert mode_neg == "filter"
    assert idxs_neg == {0}
    mode, idxs, uuids = _parse_cuda_visible_devices("0,GPU-abc123")
    assert mode == "filter"
    assert idxs == {0}
    assert uuids == {"GPU-abc123"}


def test_telemetry_lazy_start_zero_overhead_for_short_runs(tmp_path: Path):
    """Short runs (< lazy_delay) must NEVER initialize GPU sampler or create telemetry.jsonl."""
    factory_called = False

    def _boom_factory(_interval: float):
        nonlocal factory_called
        factory_called = True
        return None

    tel_path = tmp_path / "telemetry.jsonl"
    mon = TelemetryMonitor(
        tel_path,
        lazy_delay=1.8,
        interval=0.2,
        gpu_sampler_factory=_boom_factory,
    )
    mon.start(os.getpid())
    time.sleep(0.08)
    summary, diags, wrote = mon.stop()

    assert not factory_called
    assert summary is None
    assert diags == []
    assert not wrote
    assert not tel_path.exists()


def test_telemetry_long_run_records_summary_and_detects_dataloader_bottleneck(tmp_path: Path):
    """Real injected GPU & Process sampler ticks (zero private field mutation) produce accurate summary & bottleneck warning."""

    class _FakeGpuSampler:
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        def sample(self):
            self.calls += 1
            return {
                "gpu_util": 12.0,
                "vram_used_mb": 7168.0 + min(self.calls, 10) * 102.4,
                "vram_total_mb": 24576.0,
                "power_w": 110.5,
                "temp_c": 52.0,
            }

        def close(self) -> None:
            self.closed = True

    class _FakeProcSampler:
        def __init__(self, _pid: int) -> None:
            self.calls = 0

        def sample(self):
            self.calls += 1
            return 512.0, 95.0

    fake_gpu = _FakeGpuSampler()
    tel_path = tmp_path / "telemetry.jsonl"
    mon = TelemetryMonitor(
        tel_path,
        lazy_delay=0.02,
        interval=0.05,
        gpu_sampler_factory=lambda _iv: fake_gpu,
        proc_sampler_factory=_FakeProcSampler,
    )
    mon.start(os.getpid())
    time.sleep(0.45)
    summary, diags, wrote = mon.stop()

    assert fake_gpu.closed
    assert wrote and tel_path.is_file()
    assert summary is not None
    assert summary.samples_count >= 5
    assert summary.vram_peak_mb is not None and summary.vram_peak_mb > 7168.0
    assert summary.vram_total_mb == 24576.0
    assert summary.process_rss_peak_mb == 512.0
    assert summary.dataloader_bottleneck is True
    assert any(d.category == "dataloader_bottleneck" and d.severity == "warning" for d in diags)

    # Verify real _ProcessTreeSampler on current PID reports positive RSS
    real_rss, _ = _ProcessTreeSampler(os.getpid()).sample()
    assert real_rss is not None and real_rss > 0

    # Verify _NvidiaSmiLoopSampler multi-GPU CSV aggregation (no subprocess spawned)
    smi = _NvidiaSmiLoopSampler(interval=1.0, smi_path="")
    smi._smi_path = "mock-nvidia-smi"
    smi._mode = "all"
    smi._ingest_csv_line("0, GPU-aaaa, 20, 1000, 12000, 100, 50")
    smi._ingest_csv_line("1, GPU-bbbb, 80, 4000, 12000, 200, 65")
    agg = smi.sample()
    assert agg is not None
    assert agg["gpu_util"] == 80.0
    assert agg["vram_used_mb"] == 5000.0
    assert agg["vram_total_mb"] == 24000.0
    assert agg["power_w"] == 300.0
    assert agg["temp_c"] == 65.0

    # Verify TelemetrySummary sanitizes NaN/Inf floats to None
    ts_san = TelemetrySummary(
        samples_count=1,
        gpu_util_avg=float("nan"),
        vram_peak_mb=float("inf"),
        process_rss_peak_mb=256.0,
    )
    assert ts_san.gpu_util_avg is None
    assert ts_san.vram_peak_mb is None
    assert ts_san.process_rss_peak_mb == 256.0


def test_hang_watchdog_warn_and_kill_modes(tmp_path: Path, monkeypatch):
    """Watchdog warn records hung_deadlock without killing; kill terminates tree with exit 124 (no false OOM)."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    qr_dir = tmp_path / ".qr"

    # 1. Warn mode: sleeps 1.2s silently with --hang-timeout 0.5s --hang-action warn -> exits 0 with warning
    warn_script = tmp_path / "slow_warn.py"
    warn_script.write_text("import time; time.sleep(1.2)\n", encoding="utf-8")
    r_warn = runner.invoke(
        main,
        [
            "run",
            "--no-telemetry",
            "--hang-timeout",
            "0.5s",
            "--hang-action",
            "warn",
            "--",
            "python",
            str(warn_script),
        ],
    )
    assert r_warn.exit_code == 0, r_warn.output
    run_w = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)[0]
    mf_w = RunStorage(qr_dir, run_w["run_id"]).load_manifest()
    assert mf_w.status == "completed"
    assert mf_w.error_reason is None
    assert any(d.category == "hung_deadlock" and d.severity == "warning" for d in mf_w.diagnostics)

    # 2. Kill mode: sleeps 30s silently with --no-telemetry --hang-timeout 0.6s --hang-action kill -> killed in <4s, exit 124
    kill_script = tmp_path / "stuck_kill.py"
    kill_script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
    t0 = time.perf_counter()
    r_kill = runner.invoke(
        main,
        [
            "run",
            "--no-telemetry",
            "--hang-timeout",
            "0.6s",
            "--hang-action",
            "kill",
            "--",
            "python",
            str(kill_script),
        ],
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 8.0
    assert r_kill.exit_code == 124, r_kill.output
    run_k = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)[0]
    mf_k = RunStorage(qr_dir, run_k["run_id"]).load_manifest()
    assert mf_k.status == "failed"
    assert any(d.category == "hung_deadlock" and d.severity == "fatal" for d in mf_k.diagnostics)
    assert not any(d.category == "os_sigkill_oom" for d in mf_k.diagnostics)

    # 3. Active stdout prevents false hang kill
    active_script = tmp_path / "active_ok.py"
    active_script.write_text(
        "import time\n"
        "for i in range(6):\n"
        "    print(f'tick {i}', flush=True)\n"
        "    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    r_act = runner.invoke(
        main,
        [
            "run",
            "--no-telemetry",
            "--hang-timeout",
            "0.7s",
            "--hang-action",
            "kill",
            "--",
            "python",
            str(active_script),
        ],
    )
    assert r_act.exit_code == 0, r_act.output


def test_invalid_hang_timeout_fails_before_creating_run(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])
    res = runner.invoke(main, ["run", "--hang-timeout", "badval", "--", "python", "-c", "print(1)"])
    assert res.exit_code != 0
    runs_dir = tmp_path / ".qr" / "runs"
    assert not any(runs_dir.iterdir())


# ==============================================================================
# 5. Reports (`show --json`), Bundle Pack/Unpack, & Web UI `/telemetry` API
# ==============================================================================


def test_show_json_and_bundle_and_telemetry_api(tmp_path: Path, monkeypatch):
    """Verify show --json backward compat + diagnostics, bundle telemetry pack/unpack, and HTTP API."""
    monkeypatch.chdir(tmp_path)
    init_project(tmp_path)
    qr_dir = tmp_path / ".qr"

    run_id = "QR-261225-1500-TelApi01-v1"
    storage = RunStorage(qr_dir, run_id)
    storage.init_run_dir()
    storage.stderr_path.write_text("torch.OutOfMemoryError: CUDA out of memory\n", encoding="utf-8")
    storage.telemetry_path.write_text(
        '{"t": 2.0, "gpu_util": 88.0, "vram_used_mb": 10240.0, "rss_mb": 2048.0}\n'
        '{"t": 5.0, "gpu_util": 92.0, "vram_used_mb": 12288.0, "rss_mb": 2200.0}\n',
        encoding="utf-8",
    )
    storage.metrics_path.write_text('{"step": 1, "loss": NaN}\n', encoding="utf-8")

    diag = DiagnosticEntry(
        category="cuda_oom",
        severity="fatal",
        source="stderr.log",
        line_number=1,
        summary="CUDA Out of Memory (OOM): torch.OutOfMemoryError: CUDA out of memory",
        matched_text="torch.OutOfMemoryError: CUDA out of memory",
        remediation_hints=["Lower batch_size."],
    )
    tsum = TelemetrySummary(
        samples_count=2,
        sample_interval_seconds=3.0,
        gpu_util_avg=90.0,
        gpu_util_max=92.0,
        vram_peak_mb=12288.0,
        vram_total_mb=24576.0,
        process_rss_peak_mb=2200.0,
    )
    mf = RunManifest(
        run_id=run_id,
        command=["python", "train.py"],
        cwd=str(tmp_path),
        timestamps=Timestamps(started_at="2026-12-25T15:00:00+00:00", finished_at="2026-12-25T15:00:10+00:00"),
        runtime=RuntimeSnapshot(os="test", python_version="3.13", python_executable="python"),
        hardware=HardwareSnapshot(cpu="Test CPU", gpu=["NVIDIA RTX 4090"]),
        inputs=RunInputs(),
        status="failed",
        exit_code=0,
        error_reason=diag.summary,
        diagnostics=[diag],
        telemetry_file="telemetry.jsonl",
        telemetry_summary=tsum,
    )
    storage.save_manifest(mf)
    RunIndex(qr_dir / "index.sqlite").upsert_run(mf)

    # 1. `qr show --json`
    runner = CliRunner()
    res = runner.invoke(main, ["show", run_id, "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["error_evidence"]["category"] == "cuda_oom"
    assert payload["error_evidence"]["path"] == str(storage.stderr_path)
    assert len(payload["diagnostics"]) == 1
    assert payload["telemetry_summary"]["vram_peak_mb"] == 12288.0

    # 2. Bundle pack & unpack preserves telemetry.jsonl and blocks malicious telemetry_file
    bundle_zip = create_reproducibility_bundle(mf, tmp_path, storage.run_dir, tmp_path / "out.zip")
    dest_proj = tmp_path / "dest_proj"
    dest_proj.mkdir()
    init_project(dest_proj)
    unpacked_id = unpack_reproducibility_bundle(bundle_zip, dest_proj / ".qr")
    assert unpacked_id == run_id
    unpacked_storage = RunStorage(dest_proj / ".qr", run_id)
    assert unpacked_storage.telemetry_path.is_file()
    assert unpacked_storage.load_manifest().telemetry_file == "telemetry.jsonl"

    evil_zip = tmp_path / "evil_tel.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        bad_mf = mf.model_copy(update={"telemetry_file": "../../escape.jsonl"})
        zf.writestr("bundle/metadata/manifest.json", bad_mf.to_json())
    with pytest.raises(ValueError):
        unpack_reproducibility_bundle(evil_zip, dest_proj / ".qr")

    # 3. Live HTTP server `/api/runs/<id>/telemetry` + NaN-safe `/metrics`
    server = create_server(host="127.0.0.1", port=0, project_root=tmp_path, qr_dir=qr_dir)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/runs/{run_id}/telemetry", timeout=5) as resp:
            assert resp.status == 200
            tel_json = json.loads(resp.read().decode("utf-8"))
            assert tel_json["summary"]["vram_peak_mb"] == 12288.0
            assert len(tel_json["samples"]) == 2

        # Metrics endpoint must sanitize NaN -> null (strict valid JSON, no browser crash)
        with opener.open(f"http://127.0.0.1:{port}/api/runs/{run_id}/metrics", timeout=5) as resp:
            raw_body = resp.read().decode("utf-8")
            assert "NaN" not in raw_body
            m_json = json.loads(raw_body)
            assert m_json["metrics"][0]["loss"] is None

        # Large >4MB telemetry.jsonl uses O(limit) byte-offset seek cleanly in milliseconds
        big_line = '{"t": 1.0, "gpu_util": 50.0, "vram_used_mb": 1000.0, "rss_mb": 500.0, "pad": "' + ("x" * 200) + '"}\n'
        storage.telemetry_path.write_text(big_line * 18000, encoding="utf-8")  # ~4.9 MB
        t_seek = time.perf_counter()
        with opener.open(f"http://127.0.0.1:{port}/api/runs/{run_id}/telemetry?limit=200", timeout=5) as resp:
            assert resp.status == 200
            big_json = json.loads(resp.read().decode("utf-8"))
            assert 50 <= len(big_json["samples"]) <= 200
        assert (time.perf_counter() - t_seek) < 1.0

        # Missing run returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"http://127.0.0.1:{port}/api/runs/QR-nonexistent-v1/telemetry", timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


# ==============================================================================
# 6. EGM Audit Hardening Regression Suite (B1-B8, M1-M12, N1-N8)
# ==============================================================================


def test_sdk_activate_twice_init_excepthook_interrupt_telemetry_and_nested_cli(tmp_path: Path, monkeypatch):
    """B1, M9, N6: Double standalone activate(), init(), _qr_excepthook dedup, KeyboardInterrupt, nested CLI, cycle guard."""
    monkeypatch.chdir(tmp_path)
    qr_sdk._reset_sdk_state()
    init_project(tmp_path)
    qr_dir = tmp_path / ".qr"

    # B1: Calling qr.activate() twice in standalone mode finishes run 1 cleanly (never poisons _MANAGED_BY_CLI=True)
    r1 = qr_sdk.activate(tag="act1")
    r1_id = str(r1)
    assert qr_sdk._MANAGED_BY_CLI is False
    finished_id = str(qr_sdk.activate(tag="act2"))
    assert finished_id == r1_id
    assert qr_sdk._MANAGED_BY_CLI is False
    mf_r1 = RunStorage(qr_dir, r1_id).load_manifest()
    assert mf_r1.status == "completed"
    assert "act2" in mf_r1.tags

    # A 3rd activate() starts a fresh second run cleanly and finish() completes it
    r2 = qr_sdk.activate(tag="act3")
    r2_id = str(r2)
    assert r2_id != r1_id
    assert qr_sdk._MANAGED_BY_CLI is False
    qr_sdk.finish()
    assert RunStorage(qr_dir, r2_id).load_manifest().status == "completed"

    # qr.init() context manager
    with qr_sdk.init(tag="init_ctx") as ri:
        ri_id = ri.run_id
        qr_sdk.log_metric({"acc": 0.99}, step=1)
    assert RunStorage(qr_dir, ri_id).load_manifest().status == "completed"

    # KeyboardInterrupt inside with qr.run() -> status="interrupted", not "failed"
    with pytest.raises(KeyboardInterrupt):
        with qr_sdk.run(tag="kb_int") as rk:
            rk_id = rk.run_id
            raise KeyboardInterrupt()
    assert RunStorage(qr_dir, rk_id).load_manifest().status == "interrupted"

    # M9: exc_info + identical stderr OOM must NOT produce duplicate fatal diagnostics
    with pytest.raises(RuntimeError):
        with qr_sdk.run(tag="dedup_oom") as rd:
            rd_id = rd.run_id
            print("torch.OutOfMemoryError: CUDA out of memory", file=os.sys.stderr)
            raise RuntimeError("CUDA error: out of memory")
    mf_rd = RunStorage(qr_dir, rd_id).load_manifest()
    oom_fatals = [d for d in mf_rd.diagnostics if d.severity == "fatal"]
    assert len(oom_fatals) == 1
    assert oom_fatals[0].category == "cuda_oom"
    assert oom_fatals[0].source == "sdk_exception"

    # M9b: _qr_excepthook writes traceback to stderr.log AND passes exc_info -> still ONLY 1 fatal (no duplicate uncaught_traceback)
    r_eh = qr_sdk.activate(tag="excepthook_dedup")
    r_eh_id = str(r_eh)
    orig_hook = qr_sdk._ORIGINAL_EXCEPHOOK
    qr_sdk._ORIGINAL_EXCEPHOOK = None
    try:
        try:
            raise ValueError("synthetic unhandled boom")
        except ValueError as exc:
            qr_sdk._qr_excepthook(type(exc), exc, exc.__traceback__)
    finally:
        qr_sdk._ORIGINAL_EXCEPHOOK = orig_hook
    mf_eh = RunStorage(qr_dir, r_eh_id).load_manifest()
    assert mf_eh.status == "failed"
    eh_fatals = [d for d in mf_eh.diagnostics if d.severity == "fatal"]
    assert len(eh_fatals) == 1
    assert eh_fatals[0].source == "sdk_exception"

    # N6: _to_serializable() cycle guard prevents RecursionError
    cyclic: dict = {"a": 1}
    cyclic["self"] = cyclic
    ser = qr_sdk._to_serializable(cyclic)
    assert ser["a"] == 1
    assert ser["self"] == "<circular>"

    # SDK telemetry=True initializes and closes cleanly
    monkeypatch.setenv("QR_TELEMETRY_DELAY", "0.02")
    monkeypatch.setenv("QR_TELEMETRY_INTERVAL", "0.05")
    with qr_sdk.run(tag="sdk_tel", telemetry=True) as rt:
        rt_id = rt.run_id
        time.sleep(0.15)
    assert RunStorage(qr_dir, rt_id).load_manifest().status == "completed"
    qr_sdk._reset_sdk_state()

    # B6 SDK + Doctor parity: caught startup traceback on stderr + 40 stdout lines stays completed & survives `qr doctor --fix`
    with qr_sdk.run(tag="sdk_caught_tb") as r_ctb:
        ctb_id = r_ctb.run_id
        print(
            "Traceback (most recent call last):\n"
            '  File "opt.py", line 3, in probe\n'
            "ImportError: optional backend missing",
            file=os.sys.stderr,
        )
        for i in range(40):
            print(f"healthy step {i} loss=0.25")
    mf_ctb = RunStorage(qr_dir, ctb_id).load_manifest()
    assert mf_ctb.status == "completed"
    assert any(d.category == "caught_traceback" and d.severity == "warning" for d in mf_ctb.diagnostics)
    doc_ctb = CliRunner().invoke(main, ["doctor", "--fix"])
    assert doc_ctb.exit_code == 0, doc_ctb.output
    assert RunStorage(qr_dir, ctb_id).load_manifest().status == "completed"

    # Nested qr.activate() inside `qr run` must reuse CLI run (no duplicate run dir)
    nested_script = tmp_path / "nested_sdk.py"
    nested_script.write_text(
        "import qr\n"
        "qr.activate()\n"
        "qr.log_metric({'val_loss': 0.42}, step=1)\n",
        encoding="utf-8",
    )
    runs_before = {p.name for p in (qr_dir / "runs").iterdir()}
    runner = CliRunner()
    res = runner.invoke(main, ["run", "--no-telemetry", "--", "python", str(nested_script)])
    assert res.exit_code == 0, res.output
    runs_after = {p.name for p in (qr_dir / "runs").iterdir()}
    created = runs_after - runs_before
    assert len(created) == 1
    only_id = next(iter(created))
    assert "0.42" in RunStorage(qr_dir, only_id).metrics_path.read_text(encoding="utf-8")


def test_hang_watchdog_does_not_kill_active_cpu_or_metrics_or_gpu(tmp_path: Path, monkeypatch):
    """B2 & M2: Silent 100%-CPU compute, continuous metrics.jsonl, and GPU-bound --no-telemetry are NOT falsely killed."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["init"])

    # B2a: Pure silent 100%-CPU loop for 1.3s with --hang-timeout 0.6s --hang-action kill -> MUST NOT be killed
    cpu_script = tmp_path / "silent_cpu_busy.py"
    cpu_script.write_text(
        "import time\n"
        "end = time.perf_counter() + 1.3\n"
        "x = 0\n"
        "while time.perf_counter() < end:\n"
        "    x = (x + 1) % 1000003\n",
        encoding="utf-8",
    )
    r_cpu = runner.invoke(
        main,
        ["run", "--no-telemetry", "--hang-timeout", "0.6s", "--hang-action", "kill", "--", "python", str(cpu_script)],
    )
    assert r_cpu.exit_code == 0, r_cpu.output

    # B2b: Silent script writing metrics.jsonl continuously -> MUST NOT be killed
    met_script = tmp_path / "silent_metrics_busy.py"
    met_script.write_text(
        "import time, qr\n"
        "for i in range(6):\n"
        "    qr.log_metric({'loss': 1.0 / (i + 1)}, step=i)\n"
        "    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    r_met = runner.invoke(
        main,
        ["run", "--no-telemetry", "--hang-timeout", "0.6s", "--hang-action", "kill", "--", "python", str(met_script)],
    )
    assert r_met.exit_code == 0, r_met.output

    # M2: GPU-bound job under --no-telemetry --hang-timeout stays alive (no telemetry.jsonl created)
    class _ActiveGpuSampler:
        def sample(self):
            return {"gpu_util": 94.0, "vram_used_mb": 8000.0, "vram_total_mb": 12000.0}

        def has_compute_pids(self, pids):
            return True

        def close(self):
            pass

    class _LowCpuProc:
        def __init__(self, _pid: int):
            self._last_pids = {_pid}

        def sample(self):
            return 250.0, 0.2  # <2% CPU while GPU is 94% busy

    kill_ev = threading.Event()
    tel_path = tmp_path / "no_tel_gpu.jsonl"
    mon = TelemetryMonitor(
        tel_path,
        lazy_delay=0.05,
        interval=0.05,
        enable_hardware_sampling=False,
        hang_timeout=0.35,
        hang_action="kill",
        hang_kill_event=kill_ev,
        gpu_sampler_factory=lambda _iv: _ActiveGpuSampler(),
        proc_sampler_factory=_LowCpuProc,
    )
    mon.start(os.getpid())
    time.sleep(0.55)
    summary, diags, wrote = mon.stop()
    assert not kill_ev.is_set()
    assert not wrote and not tel_path.exists()
    assert summary is None
    assert not any(d.category == "hung_deadlock" for d in diags)


def test_error_detector_hardening_b5_b6_b7_m6_m7_m8(tmp_path: Path, capsys):
    """B5, B6, B7, M6, M7, M8: ExceptionGroup/long msg, cross-stream caught TB, ReDoS guard, big int, RCCL WARN, category allowlist."""
    # B5a: Python 3.11+ indented `  | ExceptionGroup` & `    | ValueError`
    insp_eg = StreamingLogInspector()
    for ln in [
        "  + Exception Group Traceback (most recent call last):",
        '  |   File "app.py", line 12, in main',
        "  |     raise ExceptionGroup('batch failed', [ValueError('bad')])",
        "  | ExceptionGroup: batch failed (1 sub-exception)",
        "  +-+---------------- 1 ----------------",
        "    | ValueError: " + ("z" * 600),
    ]:
        insp_eg.on_line("stderr.log", ln)
    eg_diags = insp_eg.finalize(exit_code=0)
    assert any(d.category == "uncaught_traceback" and d.severity == "fatal" for d in eg_diags)

    # B5b: Long >500-char single exception message matches cleanly
    insp_long = StreamingLogInspector()
    insp_long.on_line("stderr.log", "Traceback (most recent call last):")
    insp_long.on_line("stderr.log", '  File "x.py", line 1, in <module>')
    insp_long.on_line("stderr.log", "RuntimeError: " + ("detail " * 100))
    long_diags = insp_long.finalize(exit_code=0)
    assert any(d.category == "uncaught_traceback" and d.severity == "fatal" for d in long_diags)

    # B6: Caught startup traceback on stderr.log + 40 healthy lines on stdout.log -> downgraded to warning!
    insp_b6 = StreamingLogInspector()
    insp_b6.on_line("stderr.log", "Traceback (most recent call last):")
    insp_b6.on_line("stderr.log", '  File "probe.py", line 5, in init')
    insp_b6.on_line("stderr.log", "ImportError: optional apex not installed")
    for i in range(40):
        insp_b6.on_line("stdout.log", f"epoch {i} loss=0.1234")
    b6_diags = insp_b6.finalize(exit_code=0)
    assert not any(d.severity == "fatal" for d in b6_diags)
    assert any(d.category == "caught_traceback" and d.severity == "warning" for d in b6_diags)

    # B7: ReDoS patterns (incl. nested alternation, optional-count, spaced chains) rejected on stderr; benign (foo)+(bar)+ allowed
    qr_dir = tmp_path / ".qr_redos"
    qr_dir.mkdir()
    (qr_dir / "ignore-errors").write_text(
        "((a+))+\n"
        "((a|aa))+\n"
        "(a?){30}a{30}b\n"
        "((a{2}){2}){2}\n"
        "(a{1,})+\n"
        "(a|aa)+\n"
        "(.+)\\1+\n"
        "a*a*a*a*b\n"
        "\\s* \\s* \\s* \\s*b\n"
        "(foo)+(bar)+\n"
        "SAFE_MARKER_OK\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    pats = load_ignore_patterns(qr_dir)
    captured = capsys.readouterr()
    assert len(pats) == 2
    assert captured.out == ""
    assert captured.err.count("Skipping potentially unsafe ReDoS") == 9

    # B6 disk fallback: caught startup traceback on stderr.log + completion marker in stdout.log -> warning, not fatal
    err_disk = tmp_path / "disk_stderr.log"
    out_disk = tmp_path / "disk_stdout.log"
    err_disk.write_text(
        "Traceback (most recent call last):\n"
        '  File "boot.py", line 2, in <module>\n'
        "    import optional_lib\n"
        "ModuleNotFoundError: No module named 'optional_lib'\n",
        encoding="utf-8",
    )
    out_disk.write_text(
        "\n".join(f"Epoch {i} loss=0.12" for i in range(40)) + "\nTraining SUCCESS\n",
        encoding="utf-8",
    )
    disk_diags = analyze_run_integrity(exit_code=0, stderr_path=err_disk, stdout_path=out_disk, live_diagnostics=None)
    assert not any(d.severity == "fatal" for d in disk_diags)
    assert any(d.category == "caught_traceback" and d.severity == "warning" for d in disk_diags)

    # M6: >308-digit JSON int in metrics.jsonl must NOT raise OverflowError; allowlist suppresses NaN
    big_int_metrics = tmp_path / "bigint.jsonl"
    big_int_metrics.write_text(
        '{"step": 1, "huge_id": ' + ("9" * 400) + ', "loss": 0.5}\n',
        encoding="utf-8",
    )
    assert scan_metrics_for_anomalies(big_int_metrics) is None

    nan_metrics = tmp_path / "nan_ign.jsonl"
    nan_metrics.write_text('{"step": 1, "loss": NaN}\n', encoding="utf-8")
    assert scan_metrics_for_anomalies(nan_metrics, ignore_patterns=load_ignore_patterns(None, ["nan_divergence"])) is None

    # M7: RCCL WARN is NOT fatal; category allowlist on CUDA OOM inside TB does NOT fall through to uncaught_traceback
    insp_m7 = StreamingLogInspector(ignore_patterns=load_ignore_patterns(None, ["cuda_oom"]))
    insp_m7.on_line("stderr.log", "node0:1234:1234 [0] RCCL WARN Call to connect returned Connection refused, retrying")
    insp_m7.on_line("stderr.log", "Traceback (most recent call last):")
    insp_m7.on_line("stderr.log", '  File "train.py", line 9, in step')
    insp_m7.on_line("stderr.log", "torch.OutOfMemoryError: CUDA out of memory")
    m7_diags = insp_m7.finalize(exit_code=0)
    assert not any(d.severity == "fatal" for d in m7_diags)

    # Per-stream context_lines isolation & final-line EOF flush
    insp_iso = StreamingLogInspector()
    insp_iso.on_line("stdout.log", "STDOUT_ONLY_LINE_1")
    insp_iso.on_line("stderr.log", "stderr context before")
    insp_iso.on_line("stdout.log", "STDOUT_ONLY_LINE_2")
    insp_iso.on_line("stderr.log", "CUDA error: device-side assert triggered")
    iso_diags = insp_iso.finalize(exit_code=0)
    assert len(iso_diags) == 1
    ctx_joined = "\n".join(iso_diags[0].context_lines)
    assert "stderr context before" in ctx_joined
    assert "STDOUT_ONLY_LINE" not in ctx_joined

    # M8: Bounding traceback_captures under flood
    insp_flood = StreamingLogInspector()
    for i in range(100):
        insp_flood.on_line("stderr.log", "Traceback (most recent call last):")
        insp_flood.on_line("stderr.log", f"CustomError{i}: boom {i}")
    assert len(insp_flood._streams["stderr.log"].traceback_captures) <= 16


def test_security_schema_bundle_doctor_and_server_hardening(tmp_path: Path, monkeypatch):
    """B8, M10, M11, M12, N2, N7: Manifest status Literal, unpack guards, doctor telemetry preservation, --ignore-log-errors on exit!=0, API checks."""
    monkeypatch.chdir(tmp_path)
    init_project(tmp_path)
    qr_dir = tmp_path / ".qr"

    # B8: RunManifest rejects arbitrary status string (XSS prevention)
    with pytest.raises(ValidationError):
        RunManifest(
            run_id="QR-261225-1500-SecTest1-v1",
            command=["python", "x.py"],
            cwd=str(tmp_path),
            timestamps=Timestamps(started_at="2025-01-01T00:00:00+00:00"),
            runtime=RuntimeSnapshot(os="test", python_version="3.13", python_executable="python"),
            hardware=HardwareSnapshot(cpu="CPU"),
            inputs=RunInputs(),
            status="completed<img src=x onerror=alert(1)>",  # type: ignore[arg-type]
        )

    # N7: safe_relative_path blocks Windows reserved device names with trailing space before dot
    with pytest.raises(ValueError):
        safe_relative_path(tmp_path, "CON .txt")
    with pytest.raises(ValueError):
        safe_relative_path(tmp_path, "sub/NUL .log")

    # B8 + M11: unpack rejects malicious parent_run_id and symlink ZipInfo entries
    base_mf = RunManifest(
        run_id="QR-261225-1500-SecTest2-v1",
        parent_run_id="../evil",
        command=["python", "x.py"],
        cwd=str(tmp_path),
        timestamps=Timestamps(started_at="2025-01-01T00:00:00+00:00"),
        runtime=RuntimeSnapshot(os="test", python_version="3.13", python_executable="python"),
        hardware=HardwareSnapshot(cpu="CPU"),
        inputs=RunInputs(),
        status="completed",
        exit_code=0,
    )
    bad_parent_zip = tmp_path / "bad_parent.zip"
    with zipfile.ZipFile(bad_parent_zip, "w") as zf:
        zf.writestr("bundle/metadata/manifest.json", base_mf.to_json())
    with pytest.raises(ValueError, match="Unsafe or invalid run_id"):
        unpack_reproducibility_bundle(bad_parent_zip, qr_dir)

    symlink_zip = tmp_path / "symlink.zip"
    good_mf = base_mf.model_copy(update={"parent_run_id": None})
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("bundle/metadata/manifest.json", good_mf.to_json())
        zi = zipfile.ZipInfo("bundle/metadata/link.txt")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="(?i)symlink"):
        unpack_reproducibility_bundle(symlink_zip, qr_dir)

    # N7: Bundle run_reproduce.bat preserves %errorlevel% and escapes `!`
    st_bat = RunStorage(qr_dir, "QR-261225-1500-BatTest1-v1")
    st_bat.init_run_dir()
    mf_bat = good_mf.model_copy(update={"run_id": "QR-261225-1500-BatTest1-v1", "command": ["python", "train.py", "--msg", "hi!"]})
    st_bat.save_manifest(mf_bat)
    bat_zip = create_reproducibility_bundle(mf_bat, tmp_path, st_bat.run_dir, tmp_path / "bat.zip")
    with zipfile.ZipFile(bat_zip, "r") as zf:
        bat_member = next(n for n in zf.namelist() if n.endswith("run_reproduce.bat"))
        bat_txt = zf.read(bat_member).decode("utf-8")
        assert 'set "QR_EXIT=%errorlevel%"' in bat_txt
        assert "exit /b %QR_EXIT%" in bat_txt

    # M10: `qr doctor --fix` preserves existing telemetry.jsonl diagnostics
    st_doc = RunStorage(qr_dir, "QR-261225-1500-DocTel01-v1")
    st_doc.init_run_dir()
    st_doc.stderr_path.write_text("torch.OutOfMemoryError: CUDA out of memory\n", encoding="utf-8")
    tel_diag = DiagnosticEntry(
        category="dataloader_bottleneck",
        severity="warning",
        source="telemetry.jsonl",
        summary="DataLoader / CPU bottleneck detected",
    )
    mf_doc = good_mf.model_copy(
        update={
            "run_id": "QR-261225-1500-DocTel01-v1",
            "status": "completed",
            "exit_code": 0,
            "diagnostics": [tel_diag],
        }
    )
    st_doc.save_manifest(mf_doc)
    RunIndex(qr_dir / "index.sqlite").upsert_run(mf_doc)

    runner = CliRunner()
    doc_res = runner.invoke(main, ["doctor", "--fix"])
    assert doc_res.exit_code == 0, doc_res.output
    mf_doc_after = st_doc.load_manifest()
    assert mf_doc_after.status == "failed"
    cats_after = {d.category for d in mf_doc_after.diagnostics}
    assert "cuda_oom" in cats_after
    assert "dataloader_bottleneck" in cats_after

    # N2: --ignore-log-errors still retains crash forensics when child exits non-zero
    crash_script = tmp_path / "crash_oom.py"
    crash_script.write_text(
        "import sys\n"
        "print('torch.OutOfMemoryError: CUDA out of memory', file=sys.stderr)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    r_n2 = runner.invoke(main, ["run", "--no-telemetry", "--ignore-log-errors", "--", "python", str(crash_script)])
    assert r_n2.exit_code == 1
    n2_run = RunIndex(qr_dir / "index.sqlite").list_runs(limit=1)[0]
    mf_n2 = RunStorage(qr_dir, n2_run["run_id"]).load_manifest()
    assert any(d.category == "cuda_oom" for d in mf_n2.diagnostics)

    # M12: Server GET /telemetry on run without telemetry returns 200 empty; POST /launch validates JSON types
    server = create_server(host="127.0.0.1", port=0, project_root=tmp_path, qr_dir=qr_dir)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/runs/{n2_run['run_id']}/telemetry", timeout=5) as resp:
            assert resp.status == 200
            empty_tel = json.loads(resp.read().decode("utf-8"))
            assert empty_tel == {"summary": None, "samples": []}

        # M12 residual: SSE stream + final metrics flush sanitizes NaN -> null (strict JSON, no bare NaN)
        st_sse = RunStorage(qr_dir, "QR-261225-1500-SseNan01-v1")
        st_sse.init_run_dir()
        st_sse.stdout_path.write_text("ok\n", encoding="utf-8")
        st_sse.metrics_path.write_text(
            '{"step": 1, "loss": 0.42, "flag": true}\n'
            '{"step": 2, "loss": NaN, "flag": false}\n',
            encoding="utf-8",
        )
        mf_sse = good_mf.model_copy(
            update={"run_id": "QR-261225-1500-SseNan01-v1", "status": "completed", "exit_code": 0}
        )
        st_sse.save_manifest(mf_sse)
        RunIndex(qr_dir / "index.sqlite").upsert_run(mf_sse)

        # Nit 5: get_run_latest_metrics skips bools and non-finite trailing NaN, keeping finite 0.42
        latest_m = get_run_latest_metrics(st_sse.run_dir)
        assert latest_m.get("loss") == 0.42
        assert "flag" not in latest_m

        with opener.open(f"http://127.0.0.1:{port}/api/stream/{mf_sse.run_id}", timeout=5) as sse_resp:
            sse_lines: list[str] = []
            for raw_ln in sse_resp:
                dec = raw_ln.decode("utf-8", errors="replace").strip()
                if dec.startswith("data: "):
                    sse_lines.append(dec)
                    ev = json.loads(dec[len("data: "):])
                    if ev.get("type") == "done":
                        break
            sse_body = "\n".join(sse_lines)
            assert "NaN" not in sse_body
            metric_events = [json.loads(ln[len("data: "):]) for ln in sse_lines]
            metric_payloads = [e["data"] for e in metric_events if e.get("type") == "metric"]
            assert any(p.get("step") == 2 and p.get("loss") is None for p in metric_payloads)

        # Malformed types on POST /api/runs/launch -> 400
        for bad_payload in [{"command": 123}, {"command": "python -V", "tags": "not-a-list"}]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/runs/launch",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                opener.open(req, timeout=5)
            assert exc_bad.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
