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
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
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
from qr.project import find_project_root, get_qr_dir, is_project_initialized
from qr.rerun import run_rerun_preflight
from qr.scoring import calculate_restorability_score
from qr.storage.index import (
    RunIndex,
    compute_execution_fingerprint,
    extract_entrypoint,
)
from qr.storage.local import RunStorage, generate_next_version_run_id, generate_run_id
from qr.subprocess_runner import is_pid_alive
from qr.ui.inspector import (
    discover_runnable_scripts,
    inspect_script_ast,
    merge_script_parameters,
)


class ProcessSupervisor:
    """Manages long-running experiment subprocesses spawned from the Web UI."""

    def __init__(self, project_root: Path, qr_dir: Path):
        self.project_root = project_root
        self.qr_dir = qr_dir
        self.active_processes: Dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def launch_run(
        self,
        command_str: str,
        cwd: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        parent: Optional[str] = None,
    ) -> str:
        """Launch a run in the background using `python -m qr.cli run`."""
        with self._lock:
            if parent:
                run_id = generate_next_version_run_id(parent, self.qr_dir)
            else:
                run_id = generate_run_id()

            work_dir = Path(cwd).resolve() if cwd else self.project_root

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
            if tags:
                for t in tags:
                    cli_args.extend(["--tag", t])
            if notes:
                cli_args.extend(["--notes", notes])

            cli_args.append("--")
            # Parse user command
            try:
                cmd_parts = shlex.split(command_str, posix=(sys.platform != "win32"))
            except Exception:
                cmd_parts = command_str.split()
            cli_args.extend(cmd_parts)

            # Spawn subprocess
            proc = subprocess.Popen(
                cli_args,
                cwd=str(work_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=os.environ.copy(),
            )
            self.active_processes[run_id] = proc
            return run_id

    def abort_run(self, run_id: str) -> bool:
        """Terminate or kill a running experiment process."""
        with self._lock:
            proc = self.active_processes.get(run_id)

        pid: Optional[int] = None
        if proc:
            pid = proc.pid

        if pid is None:
            # Check run.pid file
            pid_file = self.qr_dir / "runs" / run_id / "run.pid"
            if pid_file.is_file():
                try:
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                except Exception:
                    pid = None

        if pid is None or not is_pid_alive(pid):
            # Process already dead, reconcile status
            self._reconcile_interrupted(run_id)
            return True

        # Attempt graceful termination then kill
        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                # PROCESS_TERMINATE = 0x0001
                handle = kernel32.OpenProcess(1, False, int(pid))
                if handle:
                    kernel32.TerminateProcess(handle, 1)
                    kernel32.CloseHandle(handle)
            except Exception:
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
        else:
            try:
                os.kill(int(pid), signal.SIGTERM)
                time.sleep(0.2)
                if is_pid_alive(pid):
                    os.kill(int(pid), signal.SIGKILL)
            except Exception:
                pass

        if proc:
            try:
                proc.poll()
            except Exception:
                pass

        self._reconcile_interrupted(run_id)
        return True

    def _reconcile_interrupted(self, run_id: str) -> None:
        """Set run status to interrupted in manifest and database."""
        storage = RunStorage(self.qr_dir, run_id)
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
                db_path = self.qr_dir / "index.sqlite"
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


class RunprintHTTPRequestHandler(BaseHTTPRequestHandler):
    """Handles REST API requests, Server-Sent Events, and static UI serving."""

    supervisor: ProcessSupervisor
    project_root: Path
    qr_dir: Path
    static_file_path: Path

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default HTTP access logging to keep terminal output clean."""
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        payload = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def _send_text(self, text: str, content_type: str = "text/plain; charset=utf-8", status: int = 200) -> None:
        payload = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def _read_json(self) -> Dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            return {}
        body = self.rfile.read(content_length)
        return json.loads(body.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # 1. Root / UI Static Page
        if path == "/" or path == "/index.html":
            if self.static_file_path.is_file():
                content = self.static_file_path.read_text(encoding="utf-8")
                self._send_text(content, content_type="text/html; charset=utf-8")
            else:
                self._send_text("<h1>Runprint Dashboard Not Found</h1>", content_type="text/html", status=404)
            return

        # 2. API: List all runs
        if path == "/api/runs":
            index = RunIndex(self.qr_dir / "index.sqlite")
            index.reconcile_active_runs()

            # Fast auto-sync: detect if runs on disk differ from SQLite count
            runs_dir = self.qr_dir / "runs"
            if runs_dir.is_dir():
                try:
                    disk_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
                    with index._get_connection() as conn:
                        cur = conn.execute("SELECT COUNT(*) FROM runs")
                        db_count = cur.fetchone()[0]
                    if len(disk_dirs) != db_count:
                        index.sync_with_filesystem(self.qr_dir, prune=True)
                except Exception:
                    pass

            tag_filter = query.get("tag", [None])[0]
            raw_runs = index.list_runs(limit=1000, tag=tag_filter, auto_reconcile=False)

            # Enhance each run with manifest quick data if needed
            runs = []
            for r in raw_runs:
                # Check active supervisor status
                run_id = r["run_id"]
                if r["status"] == "running":
                    proc = self.supervisor.active_processes.get(run_id)
                    if proc and proc.poll() is not None:
                        # Process finished
                        pass
                runs.append(r)
            self._send_json({"runs": runs})
            return

        # 2.5. API: Check duplicate run & multi-dimensional provenance audit
        if path == "/api/runs/check-duplicate":
            cmd_str = query.get("cmd", [""])[0]
            if not cmd_str:
                self._send_json({"is_duplicate": False, "match_type": "none"})
                return
            try:
                cmd_parts = shlex.split(cmd_str, posix=(sys.platform != "win32"))
            except Exception:
                cmd_parts = cmd_str.split()
            detected_cfgs, detected_pms, _ = extract_cli_parameters(cmd_parts)
            entrypoint_str = extract_entrypoint(cmd_parts)

            from qr.snapshot.git import _run_git, is_git_repository
            import platform

            commit_sha = None
            is_dirty = False
            if is_git_repository(self.project_root):
                code, c_out = _run_git(["rev-parse", "HEAD"], self.project_root)
                if code == 0:
                    commit_sha = c_out.strip()
                scode, s_out = _run_git(["status", "--porcelain"], self.project_root)
                if scode == 0 and bool(s_out.strip()):
                    is_dirty = True

            fp = compute_execution_fingerprint(
                cmd_parts,
                git_commit=commit_sha,
                git_dirty=is_dirty,
                parameters=detected_pms,
            )
            index = RunIndex(self.qr_dir / "index.sqlite")
            dup = index.find_duplicate_run(fp)

            if dup:
                dup_storage = RunStorage(self.qr_dir, dup["run_id"])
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
                    cand_storage = RunStorage(self.qr_dir, cand["run_id"])
                    cand_manifest = cand_storage.load_manifest() if cand_storage.manifest_path.exists() else None
                    if cand_manifest:
                        cand_commit = cand_manifest.git.commit if cand_manifest.git else None
                        cand_dirty = cand_manifest.git.dirty if cand_manifest.git else False
                        code_identical = (commit_sha == cand_commit and is_dirty == cand_dirty)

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
            run_id = m_run.group(1)
            storage = RunStorage(self.qr_dir, run_id)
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
                    lock_file = storage.run_dir / manifest.runtime.packages_lock
                    if lock_file.is_file():
                        try:
                            packages_lock_content = lock_file.read_text(encoding="utf-8", errors="replace")
                        except Exception:
                            packages_lock_content = ""

                packages_direct_content = ""
                if manifest.runtime and manifest.runtime.packages_direct_file:
                    dir_file = storage.run_dir / manifest.runtime.packages_direct_file
                    if dir_file.is_file():
                        try:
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
                    index = RunIndex(self.qr_dir / "index.sqlite")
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

                self._send_json({
                    "manifest": json.loads(manifest.to_json()),
                    "model_stats": model_stats,
                    "artifacts": artifacts_list,
                    "packages_lock_content": packages_lock_content,
                    "packages_direct_content": packages_direct_content,
                    "sister_runs": sister_runs,
                    "restorability": {
                        "score": score_rep.score,
                        "status": score_rep.status,
                        "pillars": pillars_list,
                        "warnings": [],
                        "actions": score_rep.recommendations,
                    },
                    "is_running": is_alive,
                })
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        # 4. API: Run logs
        m_logs = re.match(r"^/api/runs/([^/]+)/logs$", path)
        if m_logs:
            run_id = m_logs.group(1)
            storage = RunStorage(self.qr_dir, run_id)
            stdout_txt = storage.stdout_path.read_text(encoding="utf-8", errors="replace") if storage.stdout_path.exists() else ""
            stderr_txt = storage.stderr_path.read_text(encoding="utf-8", errors="replace") if storage.stderr_path.exists() else ""
            self._send_json({"stdout": stdout_txt, "stderr": stderr_txt})
            return

        # 5. API: Run metrics
        m_metrics = re.match(r"^/api/runs/([^/]+)/metrics$", path)
        if m_metrics:
            run_id = m_metrics.group(1)
            storage = RunStorage(self.qr_dir, run_id)
            metrics_list = []
            main_keys: List[str] = []
            if storage.metrics_path.exists():
                try:
                    for line in storage.metrics_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            m_obj = json.loads(line)
                            metrics_list.append(m_obj)
                            if "main" in m_obj:
                                m_val = m_obj["main"]
                                if isinstance(m_val, list):
                                    for k in m_val:
                                        if k and k not in main_keys:
                                            main_keys.append(str(k))
                                elif isinstance(m_val, str) and m_val not in main_keys:
                                    main_keys.append(str(m_val))
                except Exception:
                    pass
            self._send_json({"metrics": metrics_list, "main_keys": main_keys})
            return

        # 6. API: Run git diff
        m_diff = re.match(r"^/api/runs/([^/]+)/diff$", path)
        if m_diff:
            run_id = m_diff.group(1)
            storage = RunStorage(self.qr_dir, run_id)
            diff_text = ""
            if storage.git_diff_path.exists():
                diff_text = storage.git_diff_path.read_text(encoding="utf-8", errors="replace")
            self._send_json({"diff": diff_text})
            return

        # 6.5. API: Run packages lock
        m_pkgs = re.match(r"^/api/runs/([^/]+)/packages$", path)
        if m_pkgs:
            run_id = m_pkgs.group(1)
            storage = RunStorage(self.qr_dir, run_id)
            packages_lock_content = ""
            if storage.manifest_path.exists():
                try:
                    manifest = storage.load_manifest()
                    if manifest.runtime and manifest.runtime.packages_lock:
                        lock_file = storage.run_dir / manifest.runtime.packages_lock
                        if lock_file.is_file():
                            packages_lock_content = lock_file.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
            self._send_json({"packages": packages_lock_content})
            return

        # 7. API: Reproducibility Report
        m_rep = re.match(r"^/api/runs/([^/]+)/report$", path)
        if m_rep:
            run_id = m_rep.group(1)
            fmt = query.get("format", ["markdown"])[0]
            storage = RunStorage(self.qr_dir, run_id)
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
            res = discover_runnable_scripts(self.project_root, self.qr_dir)
            self._send_json(res)
            return

        # 9. API: Inspect script & merge parameters
        if path == "/api/scripts/inspect":
            script_rel = query.get("path", [""])[0]
            base_run_id = query.get("base_run_id", [None])[0]

            script_path = Path(script_rel)
            if not script_path.is_absolute():
                script_path = self.project_root / script_path

            base_params = {}
            if base_run_id:
                storage = RunStorage(self.qr_dir, base_run_id)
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
            run_a = query.get("run_a", [""])[0]
            run_b = query.get("run_b", [""])[0]
            if not run_a or not run_b:
                self._send_json({"error": "Missing run_a or run_b parameter"}, status=400)
                return

            storage_a = RunStorage(self.qr_dir, run_a)
            storage_b = RunStorage(self.qr_dir, run_b)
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
                        for line in storage.metrics_path.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            item = json.loads(line)
                            for k, v in item.items():
                                if k in ("step", "epoch", "timestamp"):
                                    continue
                                if isinstance(v, (int, float)):
                                    if k not in extrema:
                                        extrema[k] = {"latest": v, "min": v, "max": v}
                                    else:
                                        extrema[k]["latest"] = v
                                        extrema[k]["min"] = min(extrema[k]["min"], v)
                                        extrema[k]["max"] = max(extrema[k]["max"], v)
                    except Exception:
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
            run_id = m_stream.group(1)
            storage = RunStorage(self.qr_dir, run_id)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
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
                                                msg = json.dumps({"type": "metric", "data": m_obj})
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
                                                            msg = json.dumps({"type": "metric", "data": m_obj})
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
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        # 0. API: Sync SQLite cache with filesystem
        if path == "/api/sync":
            index = RunIndex(self.qr_dir / "index.sqlite")
            report = index.sync_with_filesystem(self.qr_dir, prune=True)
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

        # 1. API: Launch new run
        if path == "/api/runs/launch":
            body = self._read_json()
            command = body.get("command", "").strip()
            if not command:
                self._send_json({"error": "No command provided"}, status=400)
                return

            cwd = body.get("cwd")
            tags = body.get("tags", [])
            notes = body.get("notes")
            parent = body.get("parent")

            run_id = self.supervisor.launch_run(
                command_str=command,
                cwd=cwd,
                tags=tags,
                notes=notes,
                parent=parent,
            )
            self._send_json({"run_id": run_id, "status": "running"})
            return

        # 2. API: Rerun experiment
        m_rerun = re.match(r"^/api/runs/([^/]+)/rerun$", path)
        if m_rerun:
            parent_run_id = m_rerun.group(1)
            storage = RunStorage(self.qr_dir, parent_run_id)
            if not storage.manifest_path.exists():
                self._send_json({"error": "Parent run not found"}, status=404)
                return

            manifest = storage.load_manifest()
            body = self._read_json()
            restore_env = bool(body.get("restore_env", False))
            allow_env_mismatch = bool(body.get("allow_env_mismatch", False))
            allow_dataset_mismatch = bool(body.get("allow_dataset_mismatch", False))
            custom_cmd = body.get("command")

            # Run preflight
            preflight = run_rerun_preflight(
                manifest=manifest,
                repo_root=self.project_root,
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

            # Proceed with launch
            cmd_to_run = custom_cmd if custom_cmd else " ".join(manifest.command)
            next_run_id = self.supervisor.launch_run(
                command_str=cmd_to_run,
                cwd=manifest.cwd,
                tags=manifest.tags,
                parent=parent_run_id,
            )
            self._send_json({"run_id": next_run_id, "preflight": preflight_dict})
            return

        # 3. API: Abort run
        m_abort = re.match(r"^/api/runs/([^/]+)/abort$", path)
        if m_abort:
            run_id = m_abort.group(1)
            ok = self.supervisor.abort_run(run_id)
            self._send_json({"success": ok})
            return

        self._send_text("Not Found", status=404)

    def do_PATCH(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        # Update metadata (notes, tags)
        m_meta = re.match(r"^/api/runs/([^/]+)/metadata$", path)
        if m_meta:
            run_id = m_meta.group(1)
            storage = RunStorage(self.qr_dir, run_id)
            if not storage.manifest_path.exists():
                self._send_json({"error": "Run not found"}, status=404)
                return

            manifest = storage.load_manifest()
            body = self._read_json()
            if "notes" in body:
                manifest.notes = str(body["notes"])
            if "tags" in body and isinstance(body["tags"], list):
                manifest.tags = [str(t) for t in body["tags"]]

            storage.save_manifest(manifest)
            db_path = self.qr_dir / "index.sqlite"
            RunIndex(db_path).upsert_run(manifest)

            self._send_json({"success": True, "notes": manifest.notes, "tags": manifest.tags})
            return

        self._send_text("Not Found", status=404)

    def do_DELETE(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        m_del = re.match(r"^/api/runs/([^/]+)$", path)
        if m_del:
            run_id = m_del.group(1)
            # Abort if running
            self.supervisor.abort_run(run_id)

            storage = RunStorage(self.qr_dir, run_id)
            if storage.run_dir.exists():
                try:
                    shutil.rmtree(storage.run_dir)
                except Exception as e:
                    self._send_json({"error": f"Failed to delete files: {e}"}, status=500)
                    return

            db_path = self.qr_dir / "index.sqlite"
            RunIndex(db_path).delete_run(run_id)
            self._send_json({"success": True, "deleted_run_id": run_id})
            return

        self._send_text("Not Found", status=404)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: Optional[Path] = None,
    qr_dir: Optional[Path] = None,
) -> ThreadingHTTPServer:
    """Instantiate and configure the ThreadingHTTPServer for Runprint UI."""
    root = project_root or find_project_root() or Path.cwd()
    q_dir = qr_dir or get_qr_dir(root)

    supervisor = ProcessSupervisor(root, q_dir)
    static_file = Path(__file__).parent / "static" / "index.html"

    # Inject dependencies into handler class
    class BoundHandler(RunprintHTTPRequestHandler):
        pass

    BoundHandler.supervisor = supervisor
    BoundHandler.project_root = root
    BoundHandler.qr_dir = q_dir
    BoundHandler.static_file_path = static_file

    server = ThreadingHTTPServer((host, port), BoundHandler)
    server.daemon_threads = True
    return server
