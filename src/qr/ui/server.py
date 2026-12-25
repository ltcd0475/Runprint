"""
Runprint HTTP Server & Process Supervisor
==========================================
Zero-dependency, production-grade local web server for the Runprint Hub.
Built with Python's standard library `http.server.ThreadingHTTPServer`.
Provides REST APIs, Server-Sent Events (SSE) live log streaming, and process supervision.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qr.cli import extract_cli_parameters
from qr.manifest import RunManifest
from qr.project import (
    WorkspaceManager,
    find_project_root,
    find_workspace_projects,
    get_qr_dir,
    is_project_initialized,
)
from qr.rerun import run_rerun_preflight
from qr.scoring import calculate_restorability_score
from qr.storage.index import (
    RunIndex,
    compute_execution_fingerprint,
    extract_entrypoint,
)
from qr.storage.local import (
    RunStorage,
    generate_next_version_run_id,
    generate_run_id,
    is_safe_run_id,
    safe_relative_path,
)
from qr.subprocess_runner import is_pid_alive
from qr.ui.inspector import (
    discover_runnable_scripts,
    inspect_script_ast,
    merge_script_parameters,
)


def _split_command_string(command_str: str) -> List[str]:
    """Split a command string safely across POSIX and Windows (stripping balanced outer quotes on Windows)."""
    if sys.platform != "win32":
        try:
            return shlex.split(command_str, posix=True)
        except Exception:
            return command_str.split()
    try:
        raw_parts = shlex.split(command_str, posix=False)
    except Exception:
        raw_parts = command_str.split()
    cleaned: List[str] = []
    for tok in raw_parts:
        if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    return cleaned


class _BadJSONError(ValueError):
    """Raised when an HTTP request body is malformed or exceeds size limits."""


class ProcessSupervisor:
    """Manages long-running experiment subprocesses spawned from the Web UI."""

    def __init__(self, project_root: Path, qr_dir: Path, workspace_manager: Optional[WorkspaceManager] = None):
        self.project_root = project_root
        self.qr_dir = qr_dir
        self.workspace_manager = workspace_manager
        self.active_processes: Dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def _prune_finished_processes_locked(self) -> None:
        """Remove completed subprocess handles to avoid unbounded memory growth."""
        done = [rid for rid, p in self.active_processes.items() if p.poll() is not None]
        for rid in done:
            self.active_processes.pop(rid, None)

    def launch_run(
        self,
        command_str: str = "",
        cwd: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        parent: Optional[str] = None,
        project_root: Optional[Path] = None,
        qr_dir: Optional[Path] = None,
        venv_python: Optional[str] = None,
        command_args: Optional[List[str]] = None,
    ) -> str:
        """Launch a run in the background using `python -m qr.cli run`."""
        with self._lock:
            self._prune_finished_processes_locked()
            target_qr_dir = qr_dir or self.qr_dir
            target_proj_root = project_root or self.project_root

            if parent:
                run_id = generate_next_version_run_id(parent, target_qr_dir)
            else:
                run_id = generate_run_id()

            work_dir = Path(cwd).resolve() if cwd else target_proj_root

            # Build CLI command
            cli_args = [
                sys.executable,
                "-m",
                "qr.cli",
                "run",
                "--run-id",
                run_id,
                "--cwd",
                str(work_dir),
            ]
            if parent:
                cli_args.extend(["--parent", parent])
            if venv_python:
                cli_args.extend(["--venv-python", str(venv_python)])
            if tags:
                for t in tags:
                    cli_args.extend(["--tag", t])
            if notes:
                cli_args.extend(["--notes", notes])

            cli_args.append("--")
            if command_args is not None:
                cmd_parts = [str(a) for a in command_args]
            else:
                cmd_parts = _split_command_string(command_str)
            cli_args.extend(cmd_parts)

            popen_kwargs: Dict[str, Any] = {
                "cwd": str(work_dir),
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "env": os.environ.copy(),
            }
            if sys.platform != "win32":
                popen_kwargs["start_new_session"] = True

            # Spawn subprocess
            proc = subprocess.Popen(cli_args, **popen_kwargs)
            self.active_processes[run_id] = proc
            return run_id

    def abort_run(self, run_id: str, qr_dir: Optional[Path] = None) -> bool:
        """
        Terminate or kill a genuinely RUNNING experiment process tree (wrapper + child).
        Guards strictly against OS PID reuse by refusing to read/kill historical PIDs
        for completed/failed/interrupted runs.
        """
        with self._lock:
            self._prune_finished_processes_locked()
            proc = self.active_processes.get(run_id)

        target_qr = qr_dir
        if not target_qr and self.workspace_manager:
            p = self.workspace_manager.find_project_for_run(run_id)
            if p:
                target_qr = Path(p["qr_dir"])
        if not target_qr:
            target_qr = self.qr_dir

        storage = RunStorage(target_qr, run_id)
        manifest: Optional[RunManifest] = None
        if storage.manifest_path.is_file():
            try:
                manifest = storage.load_manifest()
            except Exception:
                manifest = None

        proc_is_live = proc is not None and proc.poll() is None
        manifest_is_running = manifest is not None and manifest.status == "running"

        # CRITICAL PID-reuse guard: never kill PIDs or overwrite status for already-finished runs
        if not proc_is_live and manifest is not None and not manifest_is_running:
            with self._lock:
                self.active_processes.pop(run_id, None)
            return True

        # Collect candidate PIDs ONLY from live supervisor proc or running manifest/run.pid
        candidate_pids: List[Tuple[int, bool]] = []  # (pid, owned_by_supervisor)
        seen_pids: set = set()
        if proc_is_live and proc is not None and proc.pid:
            candidate_pids.append((int(proc.pid), True))
            seen_pids.add(int(proc.pid))

        if proc_is_live or manifest_is_running:
            pid_file = target_qr / "runs" / run_id / "run.pid"
            if pid_file.is_file():
                try:
                    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    if child_pid not in seen_pids:
                        candidate_pids.append((child_pid, False))
                        seen_pids.add(child_pid)
                except Exception:
                    pass
            if manifest is not None:
                for m_pid in (manifest.pid, manifest.runtime.pid if manifest.runtime else None):
                    if m_pid and int(m_pid) not in seen_pids:
                        candidate_pids.append((int(m_pid), False))
                        seen_pids.add(int(m_pid))

        my_pid = os.getpid()
        live_targets = [(p, owned) for p, owned in candidate_pids if p != my_pid and is_pid_alive(p)]

        if not live_targets:
            with self._lock:
                self.active_processes.pop(run_id, None)
            if proc_is_live or manifest_is_running:
                self._reconcile_interrupted(run_id, qr_dir=target_qr)
            return True

        # Kill process tree for every live PID
        for p, owned_by_supervisor in live_targets:
            if not is_pid_alive(p):
                continue
            if sys.platform == "win32":
                killed = False
                try:
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    res = subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(p)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        creationflags=creationflags,
                    )
                    if res.returncode == 0:
                        killed = True
                except Exception:
                    killed = False
                if not killed and is_pid_alive(p):
                    try:
                        import ctypes
                        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
                        kernel32.OpenProcess.restype = ctypes.c_void_p
                        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
                        kernel32.TerminateProcess.restype = ctypes.c_int
                        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                        kernel32.CloseHandle.restype = ctypes.c_int
                        handle = kernel32.OpenProcess(1, False, int(p))
                        if handle:
                            try:
                                kernel32.TerminateProcess(handle, 1)
                            finally:
                                kernel32.CloseHandle(handle)
                    except Exception:
                        pass
            else:
                try:
                    use_pg = False
                    if owned_by_supervisor:
                        try:
                            pgid = os.getpgid(int(p))
                            use_pg = pgid != os.getpgrp()
                        except Exception:
                            use_pg = False
                    if use_pg:
                        os.killpg(os.getpgid(int(p)), signal.SIGTERM)
                    else:
                        os.kill(int(p), signal.SIGTERM)

                    # Reap supervisor child if applicable so zombies don't trigger false SIGKILL
                    if owned_by_supervisor and proc is not None:
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            pass
                    else:
                        time.sleep(0.2)

                    if is_pid_alive(p):
                        if use_pg:
                            os.killpg(os.getpgid(int(p)), signal.SIGKILL)
                        else:
                            os.kill(int(p), signal.SIGKILL)
                        if owned_by_supervisor and proc is not None:
                            try:
                                proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                pass
                except Exception:
                    try:
                        os.kill(int(p), signal.SIGKILL)
                    except Exception:
                        pass

        if proc is not None:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.poll()
                except Exception:
                    pass

        try:
            pid_file = target_qr / "runs" / run_id / "run.pid"
            if pid_file.exists():
                pid_file.unlink()
        except OSError:
            pass

        with self._lock:
            self.active_processes.pop(run_id, None)

        self._reconcile_interrupted(run_id, qr_dir=target_qr)
        return True

    def _reconcile_interrupted(self, run_id: str, qr_dir: Optional[Path] = None) -> None:
        """Set run status to interrupted in manifest and database."""
        target_qr = qr_dir
        if not target_qr and self.workspace_manager:
            p = self.workspace_manager.find_project_for_run(run_id)
            if p:
                target_qr = Path(p["qr_dir"])
        if not target_qr:
            target_qr = self.qr_dir

        storage = RunStorage(target_qr, run_id)
        if storage.manifest_path.exists():
            try:
                manifest = storage.load_manifest()
                manifest.status = "interrupted"
                if not manifest.timestamps.finished_at:
                    manifest.timestamps.finished_at = datetime.now(timezone.utc).isoformat()
                score_rep = calculate_restorability_score(manifest, storage.run_dir)
                manifest.restorability_score = score_rep.score
                manifest.restorability_status = score_rep.status
                storage.save_manifest(manifest)
                db_path = target_qr / "index.sqlite"
                RunIndex(db_path).upsert_run(manifest)
            except Exception:
                pass


def generate_reproducibility_report_markdown(manifest: RunManifest, run_dir: Path) -> str:
    """Format a scientific Markdown reproducibility report."""
    score_rep = calculate_restorability_score(manifest, run_dir)
    md = []
    md.append(f"# Runprint Reproducibility Report: `{manifest.run_id}`\n")
    md.append(f"- **Generated At**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    md.append(f"- **Status**: {manifest.status.upper()}")
    md.append(f"- **Command**: `{' '.join(manifest.command)}`")
    md.append(f"- **Started**: {manifest.timestamps.started_at}")
    md.append(f"- **Finished**: {manifest.timestamps.finished_at or 'N/A'}")
    md.append(f"- **Duration**: {manifest.duration_seconds or 0.0:.2f}s")
    if manifest.parent_run_id:
        md.append(f"- **Lineage Parent**: `{manifest.parent_run_id}`")
    md.append("\n---\n")

    md.append("## 1. Restorability Audit Score\n")
    md.append(f"**Overall Restorability Score**: **{score_rep.score} / 100** ({score_rep.status.upper()})\n")
    md.append("| Pillar | Points Earned | Maximum | Status |")
    md.append("| :--- | :--- | :--- | :--- |")
    for c in score_rep.criteria:
        status_badge = "PASSED" if c.passed else "FAILED"
        md.append(f"| {c.category} - {c.name} | {c.score} | {c.max_score} | {status_badge} |")
    md.append("")

    md.append("## 2. Source Code & Git Provenance\n")
    if manifest.git:
        md.append(f"- **Commit Hash**: `{manifest.git.commit or 'N/A'}`")
        md.append(f"- **Branch**: `{manifest.git.branch or 'N/A'}`")
        md.append(f"- **Working Tree Dirty**: `{'Yes' if manifest.git.dirty else 'No (Clean)'}`")
        if manifest.git.diff_file:
            md.append(f"- **Git Diff Patch File**: `{manifest.git.diff_file}`")
    else:
        md.append("- *No Git repository detected.*")
    md.append("")

    md.append("## 3. Runtime & Hardware Environment\n")
    if manifest.runtime:
        md.append(f"- **Python Version**: `{manifest.runtime.python_version}`")
        md.append(f"- **OS**: `{manifest.runtime.os}`")
        if manifest.runtime.packages_lock:
            md.append(f"- **Package Lockfile**: `{manifest.runtime.packages_lock}`")
    if manifest.hardware:
        if manifest.hardware.cpu:
            md.append(f"- **CPU**: {manifest.hardware.cpu} ({manifest.hardware.cpu_count or '?'} cores)")
        if manifest.hardware.ram_gb:
            md.append(f"- **RAM**: {manifest.hardware.ram_gb:.1f} GB")
        if manifest.hardware.gpu:
            for i, gpu_name in enumerate(manifest.hardware.gpu):
                md.append(f"- **GPU {i}**: {gpu_name}")
    md.append("")

    md.append("## 4. Input Datasets & Artifacts Provenance\n")
    if manifest.inputs and manifest.inputs.datasets:
        md.append("### Input Datasets\n")
        md.append("| Name | Path / URI | SHA-256 Fingerprint | Version |")
        md.append("| :--- | :--- | :--- | :--- |")
        for ds in manifest.inputs.datasets:
            sha = ds.sha256 or ds.fingerprint or "N/A"
            ver = ds.version or "-"
            md.append(f"| {ds.name} | `{ds.uri}` | `{sha}` | {ver} |")
        md.append("")
    else:
        md.append("- *No datasets logged.*")

    artifacts_file = run_dir / "artifacts.json"
    if artifacts_file.exists():
        try:
            art_list = json.loads(artifacts_file.read_text(encoding="utf-8"))
            if art_list:
                md.append("### Output Artifacts\n")
                md.append("| Name | Path | Checksum |")
                md.append("| :--- | :--- | :--- |")
                for art in art_list:
                    name = art.get("name", "-")
                    path_str = art.get("path", "-")
                    chk = art.get("checksum") or art.get("sha256") or "N/A"
                    md.append(f"| {name} | `{path_str}` | `{chk}` |")
                md.append("")
        except Exception:
            pass

    md.append("## 5. Hyperparameters & Configuration\n")
    if manifest.inputs and manifest.inputs.parameters:
        md.append("| Parameter | Value |")
        md.append("| :--- | :--- |")
        for k, v in manifest.inputs.parameters.items():
            md.append(f"| `{k}` | `{v}` |")
        md.append("")
    else:
        md.append("- *No parameters recorded.*")

    if manifest.notes:
        md.append("## 6. Research Notes\n")
        md.append(manifest.notes)
        md.append("")

    return "\n".join(md)


def generate_reproducibility_report_html(manifest: RunManifest, run_dir: Path) -> str:
    """Format a scientific HTML reproducibility report with clean printing styles."""
    md_content = generate_reproducibility_report_markdown(manifest, run_dir)
    # Simple HTML conversion
    escaped = html.escape(md_content)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Reproducibility Report - {html.escape(manifest.run_id)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.6; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #1f2937; }}
    h1 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }}
    h2 {{ color: #1e293b; margin-top: 32px; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 10px 14px; text-align: left; }}
    th {{ background: #f8fafc; font-weight: 600; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-family: "JetBrains Mono", monospace; font-size: 0.9em; }}
    pre {{ background: #0f172a; color: #f8fafc; padding: 16px; border-radius: 8px; overflow-x: auto; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 9999px; font-weight: 600; font-size: 0.85em; background: #10b981; color: white; }}
    @media print {{ body {{ margin: 0; max-width: 100%; }} }}
  </style>
</head>
<body>
  <div style="float: right;">
    <button onclick="window.print()" style="padding: 8px 16px; background: #0284c7; color: white; border: none; border-radius: 6px; cursor: pointer;">Print / Save as PDF</button>
  </div>
  <pre style="background: transparent; color: inherit; padding: 0; font-family: inherit; white-space: pre-wrap;">{escaped}</pre>
</body>
</html>"""



_run_latest_metrics_cache: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}
_metrics_cache_lock = threading.Lock()
_MAX_METRICS_CACHE_ENTRIES = 512
_static_index_cache: Dict[str, Tuple[int, bytes]] = {}
_static_cache_lock = threading.Lock()
_MAX_JSON_BODY_BYTES = 10 * 1024 * 1024  # 10 MB
_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")


def _decode_safe_run_id(raw_run_id: Optional[str]) -> Optional[str]:
    """URL-decode and validate run_id against strict allowlist (blocks traversal, CRLF, NTFS trailing dots)."""
    if not raw_run_id:
        return None
    decoded = urllib.parse.unquote(str(raw_run_id))
    if not is_safe_run_id(decoded):
        return None
    return decoded


def _validate_safe_run_id(qr_dir: Path, raw_run_id: Optional[str]) -> Optional[Tuple[str, RunStorage]]:
    """
    Validate run_id syntax and verify resolved run_dir is an immediate child of qr_dir/runs.
    """
    decoded = _decode_safe_run_id(raw_run_id)
    if not decoded:
        return None
    runs_root = (qr_dir / "runs").resolve()
    storage = RunStorage(qr_dir, decoded)
    try:
        if storage.run_dir.resolve().parent != runs_root:
            return None
    except OSError:
        return None
    return decoded, storage


def _validate_safe_script_path(project_root: Path, script_rel: str) -> Optional[Path]:
    """Validate that a script path stays within project_root (no traversal or external escape)."""
    if not script_rel or "\x00" in script_rel:
        return None
    root_resolved = project_root.resolve()
    candidate = Path(script_rel)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    return resolved


def _validate_safe_cwd(project_root: Path, cwd_str: Optional[str]) -> Optional[Path]:
    """Validate optional cwd stays strictly inside project_root."""
    root_resolved = project_root.resolve()
    if not cwd_str:
        return root_resolved
    if "\x00" in str(cwd_str):
        return None
    candidate = Path(cwd_str)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    return resolved


def get_run_latest_metrics(run_dir: Path) -> Dict[str, Any]:
    """Extract latest numeric metrics from metrics.jsonl using thread-safe, collision-proof cache."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return {}
    try:
        st = metrics_path.stat()
        cache_key = str(run_dir.resolve())
        with _metrics_cache_lock:
            cached = _run_latest_metrics_cache.get(cache_key)
            if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return dict(cached[2])

        metrics: Dict[str, Any] = {}
        file_size = st.st_size
        lines: List[str] = []
        if file_size <= 65536:
            lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            with open(metrics_path, "rb") as f:
                f.seek(file_size - 65536)
                chunk = f.read().decode("utf-8", errors="ignore")
                lines = chunk.splitlines()[1:]

        for line in reversed(lines):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                obj = json.loads(line_str)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k in ("timestamp", "step", "phase", "split", "tag", "main"):
                            continue
                        if k.startswith("model_params_") or k in ("total_parameters", "trainable_parameters"):
                            continue
                        if (
                            isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            and (not isinstance(v, float) or math.isfinite(v))
                            and k not in metrics
                        ):
                            metrics[k] = v
            except Exception:
                continue

        with _metrics_cache_lock:
            if len(_run_latest_metrics_cache) >= _MAX_METRICS_CACHE_ENTRIES and cache_key not in _run_latest_metrics_cache:
                _run_latest_metrics_cache.pop(next(iter(_run_latest_metrics_cache)), None)
            _run_latest_metrics_cache[cache_key] = (st.st_mtime_ns, st.st_size, metrics)
        return dict(metrics)
    except Exception:
        return {}


class RunprintHTTPRequestHandler(BaseHTTPRequestHandler):
    """Handles REST API requests, Server-Sent Events, and static UI serving."""

    supervisor: ProcessSupervisor
    project_root: Path
    qr_dir: Path
    static_file_path: Path
    workspace_manager: Optional[WorkspaceManager] = None
    is_workspace: bool = False

    def _resolve_target_project(
        self,
        project_query: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Tuple[Path, Path, Optional[Dict[str, Any]]]:
        """Resolve (project_root, qr_dir, project_info) for the current request."""
        if self.workspace_manager:
            if project_query and project_query != "__all__":
                p = self.workspace_manager.get_project(project_query)
                if p:
                    return Path(p["root_path"]), Path(p["qr_dir"]), p
            if run_id:
                p = self.workspace_manager.find_project_for_run(run_id)
                if p:
                    return Path(p["root_path"]), Path(p["qr_dir"]), p
            if self.workspace_manager.projects:
                p = self.workspace_manager.projects[0]
                return Path(p["root_path"]), Path(p["qr_dir"]), p
        return self.project_root, self.qr_dir, None

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default HTTP access logging to keep terminal output clean."""
        pass

    def _allowed_hosts(self) -> set:
        bound_host = str(getattr(self.server, "server_address", ("127.0.0.1", 0))[0]).lower()
        hosts = {"127.0.0.1", "localhost", "::1"}
        if bound_host and bound_host != "0.0.0.0":
            hosts.add(bound_host)
        return hosts

    def _is_allowed_host_header(self) -> bool:
        """Guard against DNS rebinding attacks by allowing only loopback/bound Host headers."""
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return True
        try:
            parsed = urllib.parse.urlsplit(f"http://{host_hdr}")
            hostname = (parsed.hostname or "").lower()
        except ValueError:
            return False
        return hostname in self._allowed_hosts()

    def _allowed_cors_origin(self) -> Optional[str]:
        """Return Origin only if it matches this loopback server's exact host AND port (never wildcard '*')."""
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return None
        try:
            parsed = urllib.parse.urlsplit(origin)
            hostname = (parsed.hostname or "").lower()
            raw_port = parsed.port
        except ValueError:
            return None
        if parsed.scheme not in ("http", "https"):
            return None
        if hostname not in self._allowed_hosts():
            return None
        server_port = getattr(self.server, "server_port", None)
        if server_port:
            eff_port = raw_port if raw_port is not None else (443 if parsed.scheme == "https" else 80)
            if eff_port != server_port:
                return None
        return origin

    def _send_cors_headers(self) -> None:
        allowed_origin = self._allowed_cors_origin()
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")

    def _check_request_security(self, mutating: bool = False) -> bool:
        """Block DNS rebinding and cross-site browser mutations while preserving local API/CLI access."""
        if not self._is_allowed_host_header():
            self._send_json({"error": "Forbidden Host header"}, status=403)
            return False
        if mutating:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and self._allowed_cors_origin() is None:
                self._send_json({"error": "Cross-origin request blocked"}, status=403)
                return False
            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
                self._send_json({"error": "Cross-site mutation blocked"}, status=403)
                return False
        return True

    @classmethod
    def _sanitize_json_payload(cls, value: Any, _depth: int = 0) -> Any:
        if _depth > 64:
            return str(value)
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            out: Dict[str, Any] = {}
            for k, v in value.items():
                if isinstance(k, float) and not math.isfinite(k):
                    sk = str(k)
                else:
                    sk = str(k) if not isinstance(k, str) else k
                out[sk] = cls._sanitize_json_payload(v, _depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_json_payload(item, _depth + 1) for item in value]
        return value

    def _send_json(self, data: Any, status: int = 200) -> None:
        try:
            clean_data = self._sanitize_json_payload(data)
            payload = json.dumps(clean_data, default=str, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _send_text(self, text: str, content_type: str = "text/plain; charset=utf-8", status: int = 200) -> None:
        try:
            payload = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _read_json(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_len)
        except ValueError as exc:
            raise _BadJSONError("Invalid Content-Length header") from exc
        if content_length < 0 or content_length > _MAX_JSON_BODY_BYTES:
            raise _BadJSONError(f"Request body exceeds limit ({_MAX_JSON_BODY_BYTES} bytes)")
        if content_length == 0:
            return {}
        body = self.rfile.read(content_length)
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _BadJSONError("Malformed JSON request body") from exc
        if not isinstance(parsed, dict):
            raise _BadJSONError("JSON request body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests strictly for same-host loopback origins."""
        if not self._is_allowed_host_header():
            self.send_response(HTTPStatus.FORBIDDEN)
            self.end_headers()
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if not self._check_request_security(mutating=False):
            return
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # 1. Root / UI Static Page (mtime-cached UTF-8 bytes)
        if path == "/" or path == "/index.html":
            if self.static_file_path.is_file():
                try:
                    stat_mtime_ns = self.static_file_path.stat().st_mtime_ns
                    cache_key = str(self.static_file_path)
                    with _static_cache_lock:
                        cached = _static_index_cache.get(cache_key)
                        if cached and cached[0] == stat_mtime_ns:
                            payload = cached[1]
                        else:
                            payload = self.static_file_path.read_bytes()
                            _static_index_cache[cache_key] = (stat_mtime_ns, payload)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self._send_cors_headers()
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True
            else:
                self._send_text("<h1>Runprint Dashboard Not Found</h1>", content_type="text/html", status=404)
            return

        if path in ("/static/runprint-icon.png", "/favicon.ico", "/favicon.png"):
            icon_path = self.static_file_path.parent / "runprint-icon.png"
            if icon_path.is_file():
                try:
                    payload = icon_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self._send_cors_headers()
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True
            else:
                self._send_text("Not Found", status=404)
            return

        # 1.5. API: Workspace state and project list
        if path == "/api/workspace":
            if self.workspace_manager:
                self.workspace_manager.refresh_projects()
                self._send_json({
                    "is_workspace": True,
                    "workspace_root": str(self.workspace_manager.workspace_root),
                    "projects": self.workspace_manager.projects,
                })
            else:
                runs_count = 0
                runs_dir = self.qr_dir / "runs"
                if runs_dir.is_dir():
                    try:
                        runs_count = len([d for d in runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()])
                    except Exception:
                        pass
                p_info = {
                    "id": f"proj_{self.project_root.name}",
                    "name": self.project_root.name,
                    "root_path": str(self.project_root),
                    "qr_dir": str(self.qr_dir),
                    "runs_count": runs_count,
                }
                self._send_json({
                    "is_workspace": False,
                    "workspace_root": str(self.project_root),
                    "projects": [p_info],
                })
            return

        # 2. API: List all runs
        if path == "/api/runs":
            proj_param = query.get("project", [None])[0]
            tag_filter = query.get("tag", [None])[0]

            if self.workspace_manager and (not proj_param or proj_param == "__all__"):
                # Aggregation mode across all workspace projects
                all_runs = []
                for p in self.workspace_manager.projects:
                    p_qr = Path(p["qr_dir"])
                    p_index = RunIndex(p_qr / "index.sqlite")
                    p_runs_dir = p_qr / "runs"
                    try:
                        p_index.reconcile_active_runs()
                        if p_runs_dir.is_dir():
                            disk_dirs = [d for d in p_runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
                            db_count = p_index.count_runs()
                            if len(disk_dirs) != db_count:
                                p_index.sync_with_filesystem(p_qr, prune=True)
                    except Exception:
                        pass

                    raw_runs = p_index.list_runs(limit=1000, tag=tag_filter, auto_reconcile=False)
                    for r in raw_runs:
                        run_dict = dict(r)
                        run_dict["project_id"] = p["id"]
                        run_dict["project_name"] = p["name"]
                        run_dict["project_root"] = p["root_path"]
                        run_dict["latest_metrics"] = get_run_latest_metrics(p_runs_dir / r["run_id"])
                        all_runs.append(run_dict)

                all_runs.sort(key=lambda x: str(x.get("started_at") or ""), reverse=True)
                self._send_json({"runs": all_runs})
                return
            else:
                target_root, target_qr, p_info = self._resolve_target_project(proj_param)
                index = RunIndex(target_qr / "index.sqlite")
                index.reconcile_active_runs()

                runs_dir = target_qr / "runs"
                if runs_dir.is_dir():
                    try:
                        disk_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
                        db_count = index.count_runs()
                        if len(disk_dirs) != db_count:
                            index.sync_with_filesystem(target_qr, prune=True)
                    except Exception:
                        pass

                raw_runs = index.list_runs(limit=1000, tag=tag_filter, auto_reconcile=False)
                runs = []
                for r in raw_runs:
                    run_dict = dict(r)
                    if p_info:
                        run_dict["project_id"] = p_info["id"]
                        run_dict["project_name"] = p_info["name"]
                        run_dict["project_root"] = p_info["root_path"]
                    run_dict["latest_metrics"] = get_run_latest_metrics(runs_dir / r["run_id"])
                    runs.append(run_dict)
                self._send_json({"runs": runs})
                return

        # 2.5. API: Check duplicate run & multi-dimensional provenance audit
        if path == "/api/runs/check-duplicate":
            cmd_str = query.get("cmd", [""])[0]
            if not cmd_str:
                self._send_json({"is_duplicate": False, "match_type": "none"})
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0])
            cmd_parts = _split_command_string(cmd_str)
            detected_cfgs, cli_pms, _ = extract_cli_parameters(cmd_parts)
            entrypoint_str = extract_entrypoint(cmd_parts)

            # Merge AST default arguments identically to `qr run` so fingerprints match 100%
            ast_defaults: Dict[str, Any] = {}
            if entrypoint_str:
                script_candidate = _validate_safe_script_path(target_root, entrypoint_str)
                if script_candidate and script_candidate.is_file() and script_candidate.suffix == ".py":
                    try:
                        from qr.sdk import canonical_param_key
                        for p in inspect_script_ast(script_candidate):
                            p_name = canonical_param_key(p.get("name", ""))
                            p_default = p.get("default")
                            if p_name and p_default is not None:
                                ast_defaults[p_name] = p_default
                    except Exception:
                        pass
            detected_pms: Dict[str, Any] = {**ast_defaults, **cli_pms}

            from qr.snapshot.git import (
                _run_git,
                compute_git_patch_hash,
                compute_working_tree_patch_hash,
                is_git_repository,
            )
            import platform

            commit_sha = None
            is_dirty = False
            git_patch_hash = None
            if is_git_repository(target_root):
                code, c_out = _run_git(["rev-parse", "HEAD"], target_root)
                if code == 0:
                    commit_sha = c_out.strip()
                scode, s_out = _run_git(
                    ["status", "--porcelain", "--", ":(top)", ":(top,exclude).qr", ":(top,exclude).qr/**", ":(glob,exclude)**/.qr", ":(glob,exclude)**/.qr/**"],
                    target_root,
                )
                if scode == 0 and bool(s_out.strip()):
                    is_dirty = True
                    git_patch_hash = compute_working_tree_patch_hash(target_root)

            fp = compute_execution_fingerprint(
                cmd_parts,
                git_commit=commit_sha,
                git_dirty=is_dirty,
                git_patch_hash=git_patch_hash,
                parameters=detected_pms,
            )
            index = RunIndex(target_qr / "index.sqlite")
            dup = index.find_duplicate_run(fp)

            if dup:
                dup_storage = RunStorage(target_qr, dup["run_id"])
                dup_manifest = dup_storage.load_manifest() if dup_storage.manifest_path.exists() else None
                self._send_json({
                    "is_duplicate": True,
                    "match_type": "identical",
                    "duplicate": dup,
                    "run_id": dup["run_id"],
                    "status": dup.get("status", "unknown"),
                    "entrypoint": entrypoint_str,
                    "audit": {
                        "code": {
                            "match": True,
                            "label": "Identical Code",
                            "detail": f"Commit {commit_sha[:7] if commit_sha else 'local'}" + (" (dirty)" if is_dirty else " (clean)"),
                        },
                        "parameters": {
                            "match": True,
                            "label": "Identical Parameters",
                            "detail": "All command arguments match exactly",
                            "deltas": {},
                        },
                        "environment": {
                            "match": True,
                            "label": "Identical Environment",
                            "detail": f"{platform.system()} Python {platform.python_version()}",
                        },
                    },
                    "message": f"Exact duplicate run found ({dup['run_id']}) with 100% identical code, hyperparameters, and environment.",
                })
                return

            # Check if same entrypoint was run previously (Sister Run / Parameter Sweep / Code Drift)
            if entrypoint_str:
                recent_candidates = index.find_runs_by_entrypoint(entrypoint_str, limit=5)
                if recent_candidates:
                    cand = recent_candidates[0]
                    cand_storage = RunStorage(target_qr, cand["run_id"])
                    cand_manifest = cand_storage.load_manifest() if cand_storage.manifest_path.exists() else None
                    if cand_manifest:
                        cand_commit = cand_manifest.git.commit if cand_manifest.git else None
                        cand_dirty = cand_manifest.git.dirty if cand_manifest.git else False
                        cand_patch_hash = (
                            compute_git_patch_hash(cand_storage.run_dir / cand_manifest.git.diff_file)
                            if (cand_manifest.git and cand_manifest.git.dirty and cand_manifest.git.diff_file)
                            else None
                        )
                        code_identical = (
                            commit_sha == cand_commit
                            and is_dirty == cand_dirty
                            and git_patch_hash == cand_patch_hash
                        )

                        cand_params = cand_manifest.inputs.parameters or {}
                        changed_params = {}
                        added_params = {}
                        removed_params = {}

                        for k, v in detected_pms.items():
                            if k not in cand_params:
                                added_params[k] = v
                            elif str(cand_params[k]) != str(v):
                                changed_params[k] = {"old": cand_params[k], "new": v}

                        for k, v in cand_params.items():
                            if k not in detected_pms:
                                removed_params[k] = v

                        params_identical = not changed_params and not added_params and not removed_params

                        if code_identical and not params_identical:
                            # Sister Run (Hyperparameter Sweep)
                            self._send_json({
                                "is_duplicate": False,
                                "match_type": "sister_run",
                                "duplicate": cand,
                                "run_id": cand["run_id"],
                                "status": cand.get("status", "unknown"),
                                "entrypoint": entrypoint_str,
                                "audit": {
                                    "code": {
                                        "match": True,
                                        "label": "Identical Code",
                                        "detail": f"Same script & commit ({commit_sha[:7] if commit_sha else 'local'})",
                                    },
                                    "parameters": {
                                        "match": False,
                                        "label": "Parameter Sweep / Variant",
                                        "detail": f"{len(changed_params)} changed, {len(added_params)} added",
                                        "deltas": {
                                             "changed": changed_params,
                                             "added": added_params,
                                             "removed": removed_params,
                                        },
                                    },
                                    "environment": {
                                        "match": True,
                                        "label": "Host Environment",
                                        "detail": f"{platform.system()} Python {platform.python_version()}",
                                    },
                                },
                                "message": f"Sister Run detected: Shares identical code with {cand['run_id']} but has modified hyperparameters.",
                            })
                            return
                        elif not code_identical:
                            # Code modified since candidate run
                            self._send_json({
                                "is_duplicate": False,
                                "match_type": "code_modified",
                                "duplicate": cand,
                                "run_id": cand["run_id"],
                                "status": cand.get("status", "unknown"),
                                "entrypoint": entrypoint_str,
                                "audit": {
                                    "code": {
                                        "match": False,
                                        "label": "Code Modified",
                                        "detail": f"Script has changed since {cand['run_id']} ({cand_commit[:7] if cand_commit else 'prior'} -> {commit_sha[:7] if commit_sha else 'working tree'})",
                                    },
                                    "parameters": {
                                        "match": params_identical,
                                        "label": "Parameters" + (" (Identical)" if params_identical else " (Modified)"),
                                        "detail": "Same parameters" if params_identical else f"{len(changed_params)} changed, {len(added_params)} added",
                                        "deltas": {
                                            "changed": changed_params,
                                            "added": added_params,
                                            "removed": removed_params,
                                        },
                                    },
                                    "environment": {
                                        "match": True,
                                        "label": "Host Environment",
                                        "detail": f"{platform.system()} Python {platform.python_version()}",
                                    },
                                },
                                "message": f"Code modification detected: Script {entrypoint_str} has changed since previous run {cand['run_id']}.",
                            })
                            return

            self._send_json({"is_duplicate": False, "match_type": "unique"})
            return

        # 3. API: Single run details
        m_run = re.match(r"^/api/runs/([^/]+)$", path)
        if m_run:
            safe_id = _decode_safe_run_id(m_run.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, p_info = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            run_id, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return

            try:
                manifest = storage.load_manifest()
                score_rep = calculate_restorability_score(manifest, storage.run_dir)
                is_alive = is_pid_alive(manifest.pid) if manifest.status == "running" else False

                pillars_map: Dict[str, Dict[str, Any]] = {}
                for c in score_rep.criteria:
                    cat = c.category
                    if cat not in pillars_map:
                        pillars_map[cat] = {"name": cat, "score": 0, "max_score": 0, "items": []}
                    pillars_map[cat]["score"] += c.score
                    pillars_map[cat]["max_score"] += c.max_score
                    pillars_map[cat]["items"].append({
                        "name": c.name,
                        "passed": c.passed,
                        "points": c.score,
                        "notes": c.message,
                    })
                pillars_list = list(pillars_map.values())

                artifacts_list = []
                if storage.artifacts_path.exists():
                    try:
                        artifacts_list = json.loads(storage.artifacts_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                packages_lock_content = ""
                if manifest.runtime and manifest.runtime.packages_lock:
                    try:
                        lock_file = safe_relative_path(storage.run_dir, manifest.runtime.packages_lock)
                        if lock_file.is_file():
                            packages_lock_content = lock_file.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        packages_lock_content = ""

                packages_direct_content = ""
                if manifest.runtime and manifest.runtime.packages_direct_file:
                    try:
                        dir_file = safe_relative_path(storage.run_dir, manifest.runtime.packages_direct_file)
                        if dir_file.is_file():
                            packages_direct_content = dir_file.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        packages_direct_content = ""
                elif manifest.runtime and manifest.runtime.packages_direct:
                    packages_direct_content = "\n".join(
                        f"{p.get('package', p.get('module'))}=={p.get('version', 'unknown')}"
                        for p in manifest.runtime.packages_direct
                    )

                # Sister runs sharing the same entrypoint / script
                entrypoint_val = manifest.entrypoint or extract_entrypoint(manifest.command)
                sister_runs = []
                if entrypoint_val:
                    index = RunIndex(target_qr / "index.sqlite")
                    for r in index.list_runs(limit=500, auto_reconcile=False):
                        r_ep = r.get("entrypoint") or extract_entrypoint(r["command"].split())
                        if r_ep == entrypoint_val and r["run_id"] != manifest.run_id:
                            sister_runs.append({
                                "run_id": r["run_id"],
                                "parent_run_id": r.get("parent_run_id"),
                                "status": r["status"],
                                "command": r.get("command"),
                                "git_commit": r.get("git_commit"),
                                "git_dirty": r.get("git_dirty"),
                                "started_at": r["started_at"],
                                "duration_seconds": r.get("duration_seconds"),
                                "restorability_score": r.get("restorability_score"),
                            })

                model_stats = {}
                ms_file = storage.run_dir / "model_summary.json"
                if not ms_file.exists():
                    ms_file = storage.run_dir / "model_stats.json"
                if ms_file.exists():
                    try:
                        model_stats = json.loads(ms_file.read_text(encoding="utf-8"))
                    except Exception:
                        model_stats = {}

                notes_log = []
                if storage.notes_path.is_file():
                    try:
                        for line in storage.notes_path.read_text(encoding="utf-8", errors="replace").splitlines():
                            line_str = line.strip()
                            if line_str:
                                n_item = json.loads(line_str)
                                if "iso_time" not in n_item and "timestamp" in n_item:
                                    try:
                                        n_item["iso_time"] = datetime.fromtimestamp(n_item["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                                    except Exception:
                                        pass
                                notes_log.append(n_item)
                    except Exception:
                        pass

                has_eval = (
                    storage.confusion_matrix_path.exists()
                    or storage.classification_report_path.exists()
                    or storage.tables_path.exists()
                )
                has_code = (
                    storage.code_manifest_path.exists()
                    or (storage.code_dir.is_dir() and any(storage.code_dir.iterdir()))
                )

                resp_payload = {
                    "manifest": json.loads(manifest.to_json()),
                    "model_stats": model_stats,
                    "artifacts": artifacts_list,
                    "packages_lock_content": packages_lock_content,
                    "packages_direct_content": packages_direct_content,
                    "sister_runs": sister_runs,
                    "notes_log": notes_log,
                    "restorability": {
                        "score": score_rep.score,
                        "status": score_rep.status,
                        "pillars": pillars_list,
                        "warnings": [],
                        "actions": score_rep.recommendations,
                    },
                    "is_running": is_alive,
                    "has_eval": has_eval,
                    "has_code": has_code,
                }
                if p_info:
                    resp_payload["project"] = {
                        "id": p_info["id"],
                        "name": p_info["name"],
                        "root_path": p_info["root_path"],
                    }
                self._send_json(resp_payload)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        # 4. API: Run logs
        m_logs = re.match(r"^/api/runs/([^/]+)/logs$", path)
        if m_logs:
            safe_id = _decode_safe_run_id(m_logs.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            stdout_txt = storage.stdout_path.read_text(encoding="utf-8", errors="replace") if storage.stdout_path.exists() else ""
            stderr_txt = storage.stderr_path.read_text(encoding="utf-8", errors="replace") if storage.stderr_path.exists() else ""
            self._send_json({"stdout": stdout_txt, "stderr": stderr_txt})
            return

        # 5. API: Run metrics
        m_metrics = re.match(r"^/api/runs/([^/]+)/metrics$", path)
        if m_metrics:
            safe_id = _decode_safe_run_id(m_metrics.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            metrics_list = []
            main_keys: List[str] = []
            if storage.metrics_path.exists():
                try:
                    with open(storage.metrics_path, "r", encoding="utf-8", errors="replace") as mf_h:
                        for line in mf_h:
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                m_obj = json.loads(s)
                            except ValueError:
                                continue
                            if not isinstance(m_obj, dict):
                                continue
                            metrics_list.append(m_obj)
                            if "main" in m_obj:
                                m_val = m_obj["main"]
                                if isinstance(m_val, list):
                                    for k in m_val:
                                        if k and k not in main_keys:
                                            main_keys.append(str(k))
                                elif isinstance(m_val, str) and m_val not in main_keys:
                                    main_keys.append(str(m_val))
                except OSError:
                    pass
            self._send_json({"metrics": metrics_list, "main_keys": main_keys})
            return

        # 5.2. API: Run hardware/process telemetry (O(2000) seek-safe for large JSONL)
        m_tel = re.match(r"^/api/runs/([^/]+)/telemetry$", path)
        if m_tel:
            safe_id = _decode_safe_run_id(m_tel.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return

            try:
                manifest = storage.load_manifest()
            except Exception as exc:
                self._send_json({"error": f"Failed to load manifest: {exc}"}, status=500)
                return

            raw_limit = query.get("limit", ["2000"])[0]
            try:
                max_points = max(10, min(2000, int(raw_limit)))
            except ValueError:
                max_points = 2000

            tel_path: Optional[Path] = None
            if manifest.telemetry_file:
                try:
                    cand = safe_relative_path(storage.run_dir, manifest.telemetry_file)
                    if cand.is_file():
                        tel_path = cand
                except ValueError:
                    tel_path = None
            elif storage.telemetry_path.is_file():
                tel_path = storage.telemetry_path

            samples: List[Dict[str, Any]] = []
            if tel_path is not None:
                try:
                    file_size = tel_path.stat().st_size
                    if file_size > 0:
                        if file_size <= 4 * 1024 * 1024:
                            parsed_all: List[Dict[str, Any]] = []
                            with open(tel_path, "r", encoding="utf-8", errors="replace") as tf:
                                for raw_ln in tf:
                                    s = raw_ln.strip()
                                    if not s:
                                        continue
                                    try:
                                        obj = json.loads(s)
                                        if isinstance(obj, dict):
                                            parsed_all.append(obj)
                                    except ValueError:
                                        continue
                            if len(parsed_all) <= max_points:
                                samples = parsed_all
                            else:
                                last_idx = len(parsed_all) - 1
                                step = last_idx / float(max_points - 1)
                                samples = [parsed_all[min(last_idx, int(round(i * step)))] for i in range(max_points)]
                        else:
                            # O(max_points) byte-offset seek: <10ms & <2MB RAM even on 500MB JSONL
                            seen_offsets: set = set()
                            with open(tel_path, "rb") as tf:
                                first_raw = tf.readline(65536).decode("utf-8", errors="replace").strip()
                                if first_raw:
                                    try:
                                        obj = json.loads(first_raw)
                                        if isinstance(obj, dict):
                                            samples.append(obj)
                                    except ValueError:
                                        pass
                                for i in range(1, max_points - 1):
                                    off = int(i * file_size / max_points)
                                    tf.seek(off)
                                    tf.readline(65536)  # discard partial line
                                    pos = tf.tell()
                                    if pos in seen_offsets or pos >= file_size:
                                        continue
                                    seen_offsets.add(pos)
                                    line_str = tf.readline(65536).decode("utf-8", errors="replace").strip()
                                    if line_str:
                                        try:
                                            obj = json.loads(line_str)
                                            if isinstance(obj, dict):
                                                samples.append(obj)
                                        except ValueError:
                                            pass
                                tail_start = max(0, file_size - 65536)
                                tf.seek(tail_start)
                                raw_tail_lines = tf.read(65536).decode("utf-8", errors="replace").splitlines()
                                if tail_start > 0 and len(raw_tail_lines) > 1:
                                    raw_tail_lines = raw_tail_lines[1:]
                                for tail_s in reversed(raw_tail_lines):
                                    s = tail_s.strip()
                                    if not s:
                                        continue
                                    try:
                                        obj = json.loads(s)
                                        if isinstance(obj, dict):
                                            if not samples or samples[-1] != obj:
                                                samples.append(obj)
                                            break
                                    except ValueError:
                                        continue
                except OSError:
                    samples = []

            summary_dict = (
                manifest.telemetry_summary.model_dump(mode="json")
                if manifest.telemetry_summary is not None
                else None
            )
            self._send_json({"summary": summary_dict, "samples": samples})
            return

        # 5.5. API: Run evaluation artifacts (Phase 2)
        m_eval = re.match(r"^/api/runs/([^/]+)/eval$", path)
        if m_eval:
            safe_id = _decode_safe_run_id(m_eval.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            eval_data: Dict[str, Any] = {
                "has_eval": False,
                "confusion_matrix": None,
                "classification_report": None,
                "tables": [],
            }
            if storage.confusion_matrix_path.exists():
                try:
                    eval_data["confusion_matrix"] = json.loads(storage.confusion_matrix_path.read_text(encoding="utf-8"))
                    eval_data["has_eval"] = True
                except Exception:
                    pass
            if storage.classification_report_path.exists():
                try:
                    eval_data["classification_report"] = json.loads(storage.classification_report_path.read_text(encoding="utf-8"))
                    eval_data["has_eval"] = True
                except Exception:
                    pass
            if storage.tables_path.exists():
                try:
                    eval_data["tables"] = json.loads(storage.tables_path.read_text(encoding="utf-8"))
                    if eval_data["tables"]:
                        eval_data["has_eval"] = True
                except Exception:
                    pass
            self._send_json(eval_data)
            return

        # 5.6. API: Run minimal code footprint
        m_code = re.match(r"^/api/runs/([^/]+)/code$", path)
        if m_code:
            safe_id = _decode_safe_run_id(m_code.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            code_data: Dict[str, Any] = {
                "has_code": False,
                "entrypoint": None,
                "total_files": 0,
                "total_bytes": 0,
                "files": [],
                "external_imports": [],
            }
            if storage.code_manifest_path.exists():
                try:
                    data = json.loads(storage.code_manifest_path.read_text(encoding="utf-8"))
                    code_data.update(data)
                    code_data["has_code"] = True
                except Exception:
                    pass
            elif storage.code_dir.is_dir():
                flist = []
                tb = 0
                for f in sorted(storage.code_dir.rglob("*")):
                    if f.is_file():
                        rel = str(f.relative_to(storage.code_dir)).replace("\\", "/")
                        sz = f.stat().st_size
                        tb += sz
                        flist.append({"path": rel, "size": sz, "sha256": ""})
                if flist:
                    code_data["has_code"] = True
                    code_data["total_files"] = len(flist)
                    code_data["total_bytes"] = tb
                    code_data["files"] = flist

            self._send_json(code_data)
            return

        # 5.7. API: Download Standalone Reproducibility Bundle ZIP
        m_bundle = re.match(r"^/api/runs/([^/]+)/bundle$", path)
        if m_bundle:
            safe_id = _decode_safe_run_id(m_bundle.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            run_id, storage = validated
            if not storage.manifest_path.exists():
                self._send_text("Run not found", status=404)
                return
            try:
                manifest = storage.load_manifest()
                from qr.bundle import create_reproducibility_bundle
                with tempfile.TemporaryDirectory(prefix="qr_dl_") as tmp_dl:
                    bundle_zip = Path(tmp_dl) / f"bundle_{run_id}.zip"
                    create_reproducibility_bundle(manifest, target_root, storage.run_dir, output_zip_path=bundle_zip)
                    zip_bytes = bundle_zip.read_bytes()

                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="bundle_{run_id}.zip"')
                self.send_header("Content-Length", str(len(zip_bytes)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(zip_bytes)
            except Exception as e:
                self._send_text(f"Failed to generate bundle: {e}", status=500)
            return

        # 6. API: Run git diff
        m_diff = re.match(r"^/api/runs/([^/]+)/diff$", path)
        if m_diff:
            safe_id = _decode_safe_run_id(m_diff.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            diff_text = ""
            if storage.git_diff_path.exists():
                diff_text = storage.git_diff_path.read_text(encoding="utf-8", errors="replace")
            self._send_json({"diff": diff_text})
            return

        # 6.5. API: Run packages lock
        m_pkgs = re.match(r"^/api/runs/([^/]+)/packages$", path)
        if m_pkgs:
            safe_id = _decode_safe_run_id(m_pkgs.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            packages_lock_content = ""
            if storage.manifest_path.exists():
                try:
                    manifest = storage.load_manifest()
                    if manifest.runtime and manifest.runtime.packages_lock:
                        lock_file = safe_relative_path(storage.run_dir, manifest.runtime.packages_lock)
                        if lock_file.is_file():
                            packages_lock_content = lock_file.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
            self._send_json({"packages": packages_lock_content})
            return

        # 7. API: Reproducibility Report
        m_rep = re.match(r"^/api/runs/([^/]+)/report$", path)
        if m_rep:
            safe_id = _decode_safe_run_id(m_rep.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            fmt = query.get("format", ["markdown"])[0]
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            if not storage.manifest_path.exists():
                self._send_text("Run not found", status=404)
                return
            manifest = storage.load_manifest()
            if fmt == "html":
                html_out = generate_reproducibility_report_html(manifest, storage.run_dir)
                self._send_text(html_out, content_type="text/html; charset=utf-8")
            else:
                md_out = generate_reproducibility_report_markdown(manifest, storage.run_dir)
                self._send_text(md_out, content_type="text/markdown; charset=utf-8")
            return

        # 8. API: Discover runnable scripts
        if path == "/api/scripts":
            proj_param = query.get("project", [None])[0]
            if self.workspace_manager and (not proj_param or proj_param == "__all__"):
                all_recent = []
                all_project = []
                projects_data = {}
                for p in self.workspace_manager.projects:
                    p_root = Path(p["root_path"])
                    p_qr = Path(p["qr_dir"])
                    res = discover_runnable_scripts(p_root, p_qr)
                    for s in res.get("recent", []):
                        s_copy = dict(s)
                        s_copy["project_name"] = p["name"]
                        s_copy["project_id"] = p["id"]
                        all_recent.append(s_copy)
                    for s in res.get("project", []):
                        s_copy = dict(s)
                        s_copy["project_name"] = p["name"]
                        s_copy["project_id"] = p["id"]
                        all_project.append(s_copy)
                    projects_data[p["name"]] = res
                self._send_json({
                    "recent": all_recent,
                    "project": all_project,
                    "projects": projects_data,
                })
                return
            else:
                target_root, target_qr, p_info = self._resolve_target_project(proj_param)
                res = discover_runnable_scripts(target_root, target_qr)
                if p_info:
                    for s in res.get("recent", []):
                        s["project_name"] = p_info["name"]
                        s["project_id"] = p_info["id"]
                    for s in res.get("project", []):
                        s["project_name"] = p_info["name"]
                        s["project_id"] = p_info["id"]
                self._send_json(res)
                return

        # 9. API: Inspect script & merge parameters
        if path == "/api/scripts/inspect":
            script_rel = query.get("path", [""])[0]
            base_run_id_raw = query.get("base_run_id", [None])[0]
            base_run_id: Optional[str] = None
            if base_run_id_raw:
                base_run_id = _decode_safe_run_id(base_run_id_raw)
                if not base_run_id:
                    self._send_json({"error": "Invalid base_run_id"}, status=400)
                    return

            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=base_run_id)

            script_path = _validate_safe_script_path(target_root, script_rel)
            if script_path is None:
                self._send_json({"error": "Invalid or unauthorized script path"}, status=400)
                return

            base_params = {}
            if base_run_id:
                validated_base = _validate_safe_run_id(target_qr, base_run_id)
                if not validated_base:
                    self._send_json({"error": "Invalid base_run_id"}, status=400)
                    return
                _, storage = validated_base
                if storage.manifest_path.exists():
                    try:
                        mf = storage.load_manifest()
                        if mf.inputs and mf.inputs.parameters:
                            base_params = mf.inputs.parameters
                    except Exception:
                        pass

            params = merge_script_parameters(script_path, base_params)
            self._send_json({
                "script_path": str(script_rel),
                "parameters": params,
                "base_run_id": base_run_id,
            })
            return

        # 10. API: Compare two runs
        if path == "/api/compare":
            run_a_raw = query.get("run_a", [""])[0]
            run_b_raw = query.get("run_b", [""])[0]
            if not run_a_raw or not run_b_raw:
                self._send_json({"error": "Missing run_a or run_b parameter"}, status=400)
                return

            safe_a = _decode_safe_run_id(run_a_raw)
            safe_b = _decode_safe_run_id(run_b_raw)
            if not safe_a or not safe_b:
                self._send_json({"error": "Invalid run_a or run_b parameter"}, status=400)
                return

            _, qr_a, _ = self._resolve_target_project(query.get("project_a", [None])[0], run_id=safe_a)
            _, qr_b, _ = self._resolve_target_project(query.get("project_b", [None])[0], run_id=safe_b)
            val_a = _validate_safe_run_id(qr_a, safe_a)
            val_b = _validate_safe_run_id(qr_b, safe_b)
            if not val_a or not val_b:
                self._send_json({"error": "Invalid run_a or run_b parameter"}, status=400)
                return
            _, storage_a = val_a
            _, storage_b = val_b
            if not storage_a.manifest_path.exists() or not storage_b.manifest_path.exists():
                self._send_json({"error": "One or both runs not found"}, status=404)
                return

            mf_a = storage_a.load_manifest()
            mf_b = storage_b.load_manifest()
            rep_a = calculate_restorability_score(mf_a, storage_a.run_dir)
            rep_b = calculate_restorability_score(mf_b, storage_b.run_dir)

            # Compare parameters
            params_a = mf_a.inputs.parameters if mf_a.inputs else {}
            params_b = mf_b.inputs.parameters if mf_b.inputs else {}
            all_param_keys = sorted(set(params_a.keys()) | set(params_b.keys()))
            param_diff = []
            for k in all_param_keys:
                va = params_a.get(k)
                vb = params_b.get(k)
                param_diff.append({
                    "key": k,
                    "val_a": va,
                    "val_b": vb,
                    "changed": va != vb,
                })

            # Compare metrics extrema
            def extract_extrema(storage: RunStorage) -> Dict[str, Dict[str, Any]]:
                extrema: Dict[str, Dict[str, Any]] = {}
                if storage.metrics_path.exists():
                    try:
                        with open(storage.metrics_path, "r", encoding="utf-8", errors="replace") as fh:
                            for line in fh:
                                s = line.strip()
                                if not s:
                                    continue
                                try:
                                    item = json.loads(s)
                                except ValueError:
                                    continue
                                if not isinstance(item, dict):
                                    continue
                                for k, v in item.items():
                                    if k in ("step", "epoch", "timestamp") or isinstance(v, bool):
                                        continue
                                    if isinstance(v, (int, float)) and (not isinstance(v, float) or math.isfinite(v)):
                                        if k not in extrema:
                                            extrema[k] = {"latest": v, "min": v, "max": v}
                                        else:
                                            extrema[k]["latest"] = v
                                            extrema[k]["min"] = min(extrema[k]["min"], v)
                                            extrema[k]["max"] = max(extrema[k]["max"], v)
                    except OSError:
                        pass
                return extrema

            ext_a = extract_extrema(storage_a)
            ext_b = extract_extrema(storage_b)
            all_metric_keys = sorted(set(ext_a.keys()) | set(ext_b.keys()))
            metrics_diff = []
            for k in all_metric_keys:
                ma = ext_a.get(k, {})
                mb = ext_b.get(k, {})
                metrics_diff.append({
                    "metric": k,
                    "a_latest": ma.get("latest"),
                    "b_latest": mb.get("latest"),
                    "a_min": ma.get("min"),
                    "b_min": mb.get("min"),
                    "a_max": ma.get("max"),
                    "b_max": mb.get("max"),
                })

            self._send_json({
                "run_a": {
                    "id": mf_a.run_id,
                    "command": " ".join(mf_a.command),
                    "status": mf_a.status,
                    "score": rep_a.score,
                    "duration": mf_a.duration_seconds,
                    "git_commit": mf_a.git.commit if mf_a.git else None,
                },
                "run_b": {
                    "id": mf_b.run_id,
                    "command": " ".join(mf_b.command),
                    "status": mf_b.status,
                    "score": rep_b.score,
                    "duration": mf_b.duration_seconds,
                    "git_commit": mf_b.git.commit if mf_b.git else None,
                },
                "parameters_diff": param_diff,
                "metrics_diff": metrics_diff,
            })
            return

        # 11. SSE Endpoint: Stream log stdout.log live
        m_stream = re.match(r"^/api/stream/([^/]+)$", path)
        if m_stream:
            safe_id = _decode_safe_run_id(m_stream.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._send_cors_headers()
            self.end_headers()

            # Tail stdout file and metrics file
            cursor = 0
            metrics_cursor = 0
            # Wait up to 3 seconds for log file to appear
            for _ in range(30):
                if storage.stdout_path.exists():
                    break
                time.sleep(0.1)

            try:
                idle_counter = 0
                while True:
                    has_activity = False
                    if storage.stdout_path.exists():
                        try:
                            with open(storage.stdout_path, "r", encoding="utf-8", errors="replace") as f:
                                f.seek(cursor)
                                chunk = f.read()
                                if chunk:
                                    cursor = f.tell()
                                    lines = chunk.splitlines(True)
                                    for line in lines:
                                        msg = json.dumps({"type": "line", "line": line})
                                        self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                    has_activity = True
                        except Exception:
                            pass

                    if storage.metrics_path.exists():
                        try:
                            with open(storage.metrics_path, "r", encoding="utf-8", errors="replace") as fm:
                                fm.seek(metrics_cursor)
                                m_chunk = fm.read()
                                if m_chunk:
                                    metrics_cursor = fm.tell()
                                    for m_line in m_chunk.splitlines():
                                        if m_line.strip():
                                            try:
                                                m_obj = json.loads(m_line)
                                                clean_obj = self._sanitize_json_payload(m_obj)
                                                msg = json.dumps({"type": "metric", "data": clean_obj}, default=str, allow_nan=False)
                                                self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                                            except Exception:
                                                pass
                                    self.wfile.flush()
                                    has_activity = True
                        except Exception:
                            pass

                    if has_activity:
                        idle_counter = 0

                    # Check if run has ended
                    if storage.manifest_path.exists():
                        try:
                            mf = storage.load_manifest()
                            if mf.status != "running":
                                # Final flush of stdout
                                if storage.stdout_path.exists():
                                    try:
                                        with open(storage.stdout_path, "r", encoding="utf-8", errors="replace") as f:
                                            f.seek(cursor)
                                            chunk = f.read()
                                            if chunk:
                                                for line in chunk.splitlines(True):
                                                    msg = json.dumps({"type": "line", "line": line})
                                                    self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                                                self.wfile.flush()
                                    except Exception:
                                        pass
                                # Final flush of metrics
                                if storage.metrics_path.exists():
                                    try:
                                        with open(storage.metrics_path, "r", encoding="utf-8", errors="replace") as fm:
                                            fm.seek(metrics_cursor)
                                            m_chunk = fm.read()
                                            if m_chunk:
                                                for m_line in m_chunk.splitlines():
                                                    if m_line.strip():
                                                        try:
                                                            m_obj = json.loads(m_line)
                                                            clean_obj = self._sanitize_json_payload(m_obj)
                                                            msg = json.dumps({"type": "metric", "data": clean_obj}, default=str, allow_nan=False)
                                                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                                                        except Exception:
                                                            pass
                                                self.wfile.flush()
                                    except Exception:
                                        pass

                                done_msg = json.dumps({"type": "done", "status": mf.status, "exit_code": mf.exit_code})
                                self.wfile.write(f"data: {done_msg}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                break
                        except Exception:
                            pass

                    idle_counter += 1
                    if idle_counter % 50 == 0:
                        # Send heartbeat ping
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()

                    time.sleep(0.2)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        self._send_text("Not Found", status=404)

    def do_POST(self) -> None:
        if not self._check_request_security(mutating=True):
            return
        try:
            self._handle_POST()
        except _BadJSONError as exc:
            self._send_json({"error": str(exc)}, status=400)

    def _handle_POST(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # 0. API: Sync SQLite cache with filesystem
        if path == "/api/sync":
            proj_param = query.get("project", [None])[0]
            if self.workspace_manager and (not proj_param or proj_param == "__all__"):
                total_rep: Dict[str, Any] = {
                    "scanned_disk": 0,
                    "already_indexed": 0,
                    "added": [],
                    "updated": [],
                    "pruned": [],
                    "scored": 0,
                    "total_changes": 0,
                }
                for p in self.workspace_manager.projects:
                    p_qr = Path(p["qr_dir"])
                    index = RunIndex(p_qr / "index.sqlite")
                    rep = index.sync_with_filesystem(p_qr, prune=True)
                    total_rep["scanned_disk"] += rep.scanned_disk
                    total_rep["already_indexed"] += rep.already_indexed
                    total_rep["added"].extend(rep.added)
                    total_rep["updated"].extend(rep.updated)
                    total_rep["pruned"].extend(rep.pruned)
                    total_rep["scored"] += rep.scored
                    total_rep["total_changes"] += rep.total_changes
                self._send_json({"status": "success", **total_rep})
                return
            else:
                target_root, target_qr, _ = self._resolve_target_project(proj_param)
                index = RunIndex(target_qr / "index.sqlite")
                report = index.sync_with_filesystem(target_qr, prune=True)
                self._send_json({
                    "status": "success",
                    "scanned_disk": report.scanned_disk,
                    "already_indexed": report.already_indexed,
                    "added": report.added,
                    "updated": report.updated,
                    "pruned": report.pruned,
                    "scored": report.scored,
                    "total_changes": report.total_changes,
                })
                return

        # 0.5. API: Append dynamic research note to run
        m_add_note = re.match(r"^/api/runs/([^/]+)/notes$", path)
        if m_add_note:
            safe_id = _decode_safe_run_id(m_add_note.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return
            body = self._read_json()
            note_text = body.get("text", "").strip()
            note_tag = body.get("tag", "").strip()
            if not note_text:
                self._send_json({"error": "Note text is required"}, status=400)
                return

            item = {
                "timestamp": time.time(),
                "text": note_text,
                "tag": note_tag or "user",
                "iso_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            }
            try:
                storage.init_run_dir()
                with open(storage.notes_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(item) + "\n")
                self._send_json({"success": True, "note": item})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        # 1. API: Launch new run
        if path == "/api/runs/launch":
            body = self._read_json()
            raw_command = body.get("command")
            if not isinstance(raw_command, str) or not raw_command.strip():
                self._send_json({"error": "No valid command string provided"}, status=400)
                return
            command = raw_command.strip()

            cwd = body.get("cwd")
            if cwd is not None and not isinstance(cwd, str):
                self._send_json({"error": "cwd must be a string"}, status=400)
                return

            raw_tags = body.get("tags", [])
            if raw_tags is None:
                tags: List[str] = []
            elif isinstance(raw_tags, list) and all(isinstance(t, str) for t in raw_tags):
                tags = raw_tags
            else:
                self._send_json({"error": "tags must be a list of strings"}, status=400)
                return

            notes = body.get("notes")
            if notes is not None and not isinstance(notes, str):
                self._send_json({"error": "notes must be a string"}, status=400)
                return

            parent_raw = body.get("parent")
            parent = None
            if parent_raw is not None:
                if not isinstance(parent_raw, str):
                    self._send_json({"error": "parent must be a string"}, status=400)
                    return
                if parent_raw:
                    parent = _decode_safe_run_id(parent_raw)
                    if not parent:
                        self._send_json({"error": "Invalid parent run_id"}, status=400)
                        return

            proj_param = body.get("project")
            if proj_param is not None and not isinstance(proj_param, str):
                self._send_json({"error": "project must be a string"}, status=400)
                return

            target_root, target_qr, _ = self._resolve_target_project(proj_param, run_id=parent)

            safe_cwd = _validate_safe_cwd(target_root, cwd)
            if safe_cwd is None:
                self._send_json({"error": "Invalid cwd outside project root"}, status=400)
                return

            run_id = self.supervisor.launch_run(
                command_str=command,
                cwd=str(safe_cwd),
                tags=tags,
                notes=notes,
                parent=parent,
                project_root=target_root,
                qr_dir=target_qr,
            )
            self._send_json({"run_id": run_id, "status": "running"})
            return

        # 1.5. API: Fork run (Code Time-Machine)
        m_fork = re.match(r"^/api/runs/([^/]+)/fork$", path)
        if m_fork:
            safe_id = _decode_safe_run_id(m_fork.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return
            body = self._read_json()
            branch_name = body.get("branch_name") or None
            if branch_name is not None:
                branch_name = str(branch_name).strip()
                if (
                    not _SAFE_BRANCH_RE.fullmatch(branch_name)
                    or ".." in branch_name
                    or branch_name.endswith(("/", "."))
                ):
                    self._send_json({"error": "Invalid Git branch name"}, status=400)
                    return
            force = bool(body.get("force", False))

            try:
                manifest = storage.load_manifest()
                from qr.time_machine import fork_run_to_workspace
                res = fork_run_to_workspace(
                    manifest,
                    target_root,
                    storage.run_dir,
                    branch_name=branch_name,
                    force=force,
                )
                self._send_json(res, status=200 if res["success"] else 400)
            except Exception as e:
                self._send_json({"error": str(e), "success": False}, status=500)
            return

        # 1.6. API: Check workspace safety for fork
        m_safety = re.match(r"^/api/runs/([^/]+)/fork-safety$", path)
        if m_safety:
            safe_id = _decode_safe_run_id(m_safety.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            if not _validate_safe_run_id(target_qr, safe_id):
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            try:
                from qr.time_machine import check_workspace_safety
                is_safe, msg, dirty_files = check_workspace_safety(target_root)
                self._send_json({
                    "is_safe": is_safe,
                    "message": msg,
                    "dirty_files": dirty_files,
                })
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        # 2. API: Rerun experiment
        m_rerun = re.match(r"^/api/runs/([^/]+)/rerun$", path)
        if m_rerun:
            safe_id = _decode_safe_run_id(m_rerun.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            parent_run_id, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Parent run not found"}, status=404)
                return

            manifest = storage.load_manifest()
            body = self._read_json()
            restore_env = bool(body.get("restore_env", False))
            recreate_env = bool(body.get("recreate_env", False))
            allow_env_mismatch = bool(body.get("allow_env_mismatch", False))
            allow_dataset_mismatch = bool(body.get("allow_dataset_mismatch", False))
            custom_cmd = body.get("command")

            # Run preflight
            preflight = run_rerun_preflight(
                manifest=manifest,
                repo_root=target_root,
                run_dir=storage.run_dir,
                allow_dataset_mismatch=allow_dataset_mismatch,
                allow_env_mismatch=allow_env_mismatch,
                restore_env=restore_env,
            )

            preflight_dict = {
                "run_id": preflight.run_id,
                "can_proceed": preflight.can_proceed,
                "checks": [
                    {
                        "name": c.name,
                        "passed": c.passed,
                        "message": c.message,
                        "is_warning": c.is_warning,
                    }
                    for c in preflight.checks
                ],
            }

            if not preflight.can_proceed:
                self._send_json({"error": "Preflight check failed", "preflight": preflight_dict}, status=400)
                return

            # Reconstruct isolated virtual environment when restore_env=True
            venv_py_path: Optional[Path] = None
            if restore_env:
                lock_rel = manifest.runtime.packages_lock if manifest.runtime else None
                lock_path: Optional[Path] = None
                if lock_rel:
                    try:
                        lock_path = safe_relative_path(storage.run_dir, lock_rel)
                    except ValueError:
                        lock_path = None
                if not lock_path or not lock_path.is_file():
                    self._send_json(
                        {
                            "error": "Cannot restore environment: package lockfile not found for parent run",
                            "preflight": preflight_dict,
                        },
                        status=400,
                    )
                    return
                try:
                    from qr.env import create_isolated_environment
                    envs_dir = target_qr / "envs" / f"env_{parent_run_id}"
                    venv_py_path = create_isolated_environment(
                        venv_dir=envs_dir,
                        lock_path=lock_path,
                        python_version=manifest.runtime.python_version,
                        recreate=recreate_env,
                    )
                except Exception as e:
                    self._send_json(
                        {
                            "error": f"Environment restoration failed: {e}",
                            "preflight": preflight_dict,
                        },
                        status=500,
                    )
                    return

            # Proceed with launch (pass exact argv list when custom_cmd is absent to preserve spaces)
            safe_rerun_cwd = _validate_safe_cwd(target_root, manifest.cwd) or target_root
            if custom_cmd:
                next_run_id = self.supervisor.launch_run(
                    command_str=str(custom_cmd),
                    cwd=str(safe_rerun_cwd),
                    tags=manifest.tags,
                    parent=parent_run_id,
                    project_root=target_root,
                    qr_dir=target_qr,
                    venv_python=str(venv_py_path) if venv_py_path else None,
                )
            else:
                next_run_id = self.supervisor.launch_run(
                    command_str=" ".join(manifest.command),
                    command_args=list(manifest.command),
                    cwd=str(safe_rerun_cwd),
                    tags=manifest.tags,
                    parent=parent_run_id,
                    project_root=target_root,
                    qr_dir=target_qr,
                    venv_python=str(venv_py_path) if venv_py_path else None,
                )
            self._send_json({"run_id": next_run_id, "preflight": preflight_dict})
            return

        # 3. API: Abort run
        m_abort = re.match(r"^/api/runs/([^/]+)/abort$", path)
        if m_abort:
            safe_id = _decode_safe_run_id(m_abort.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            run_id, _ = validated
            ok = self.supervisor.abort_run(run_id, qr_dir=target_qr)
            self._send_json({"success": ok})
            return

        self._send_text("Not Found", status=404)

    def do_PATCH(self) -> None:
        if not self._check_request_security(mutating=True):
            return
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # Update metadata (notes, tags)
        m_meta = re.match(r"^/api/runs/([^/]+)/metadata$", path)
        if m_meta:
            safe_id = _decode_safe_run_id(m_meta.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            _, storage = validated
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return

            manifest = storage.load_manifest()
            try:
                body = self._read_json()
            except _BadJSONError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            if "notes" in body:
                manifest.notes = str(body["notes"])
            if "tags" in body and isinstance(body["tags"], list):
                manifest.tags = [str(t) for t in body["tags"]]

            storage.save_manifest(manifest)
            db_path = target_qr / "index.sqlite"
            RunIndex(db_path).upsert_run(manifest)

            self._send_json({"success": True, "notes": manifest.notes, "tags": manifest.tags})
            return

        self._send_text("Not Found", status=404)

    def do_DELETE(self) -> None:
        if not self._check_request_security(mutating=True):
            return
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        m_del = re.match(r"^/api/runs/([^/]+)$", path)
        if m_del:
            safe_id = _decode_safe_run_id(m_del.group(1))
            if not safe_id:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            target_root, target_qr, _ = self._resolve_target_project(query.get("project", [None])[0], run_id=safe_id)
            validated = _validate_safe_run_id(target_qr, safe_id)
            if not validated:
                self._send_json({"error": "Invalid run_id"}, status=400)
                return
            run_id, storage = validated

            # Only invoke abort_run if actively tracked or marked running (prevents OS PID-reuse kill!)
            should_abort = run_id in self.supervisor.active_processes
            if not should_abort and storage.manifest_path.exists():
                try:
                    should_abort = storage.load_manifest().status == "running"
                except Exception:
                    should_abort = False
            if should_abort:
                self.supervisor.abort_run(run_id, qr_dir=target_qr)

            if storage.run_dir.exists():
                try:
                    shutil.rmtree(storage.run_dir)
                except Exception as e:
                    self._send_json({"error": f"Failed to delete files: {e}"}, status=500)
                    return

            db_path = target_qr / "index.sqlite"
            RunIndex(db_path).delete_run(run_id)
            self._send_json({"success": True, "deleted_run_id": run_id})
            return

        self._send_text("Not Found", status=404)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: Optional[Path] = None,
    qr_dir: Optional[Path] = None,
    max_port_attempts: int = 20,
    workspace_manager: Optional[Any] = None,
    is_workspace: bool = False,
) -> ThreadingHTTPServer:
    """Instantiate and configure the ThreadingHTTPServer for Runprint UI with auto-port fallback."""
    root = project_root or find_project_root() or Path.cwd()
    q_dir = qr_dir or get_qr_dir(root)

    supervisor = ProcessSupervisor(root, q_dir, workspace_manager=workspace_manager)
    static_file = Path(__file__).parent / "static" / "index.html"

    # Inject dependencies into handler class
    class BoundHandler(RunprintHTTPRequestHandler):
        pass

    BoundHandler.supervisor = supervisor
    BoundHandler.project_root = root
    BoundHandler.qr_dir = q_dir
    BoundHandler.static_file_path = static_file
    BoundHandler.workspace_manager = workspace_manager
    BoundHandler.is_workspace = is_workspace

    class RunprintServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def handle_error(self, request, client_address):
            exc_type, exc_val, _ = sys.exc_info()
            if exc_type in (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                # Suppress harmless client disconnects / tab closes
                return
            super().handle_error(request, client_address)

    server = None
    if port == 0:
        server = RunprintServer((host, 0), BoundHandler)
    else:
        last_err = None
        for p in range(port, port + max_port_attempts):
            try:
                server = RunprintServer((host, p), BoundHandler)
                break
            except OSError as e:
                last_err = e
                continue
        if server is None:
            raise last_err or OSError(f"Could not bind to any port in range {port}-{port + max_port_attempts}")

    server.daemon_threads = True
    return server

