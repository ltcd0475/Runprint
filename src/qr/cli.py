"""
QR CLI Interface
================
Command-line interface for the QR reproducible research execution wrapper.
Commands: init, run, list, show, rerun, doctor, diff.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Dict, List, Optional

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import click

from qr import __version__
from qr.project import (
    find_project_root,
    get_qr_dir,
    init_project,
    is_project_initialized,
)

_CONSOLE = None


def _get_console():
    """Lazily instantiate Rich Console so lightweight CLI commands skip Rich import overhead."""
    global _CONSOLE
    if _CONSOLE is None:
        from rich.console import Console
        _CONSOLE = Console()
    return _CONSOLE


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="qr")
def main():
    """QR -- Reproducible Research Execution Wrapper.
    Run anything. Capture everything needed to reproduce it.
    """
    pass


@main.command()
@click.option("--name", default=None, help="Custom project name")
def init(name: Optional[str]):
    """Initialize a QR project in the current directory."""
    from rich.panel import Panel

    console = _get_console()
    cwd = Path.cwd()
    qr_dir = init_project(cwd, project_name=name)
    console.print(
        Panel(
            f"[bold green]Initialized QR project in[/bold green] [cyan]{qr_dir}[/cyan]\n"
            f"[dim]Run your first experiment with:[/dim]\n"
            f"  [bold white]qr run -- python train.py[/bold white]",
            title="[bold cyan]Runprint (QR)[/bold cyan]",
            border_style="green",
        )
    )


def format_timestamp(iso_str: Optional[str]) -> str:
    """Format ISO timestamp to readable string YYYY-MM-DD HH:MM:SS."""
    if not iso_str:
        return "-"
    clean = iso_str.replace("T", " ")
    if "." in clean:
        clean = clean.split(".")[0]
    elif "+" in clean:
        clean = clean.split("+")[0]
    return clean


def format_duration(seconds: Optional[float]) -> str:
    """Format seconds into readable duration string (e.g. 1.25s or 2m 05s)."""
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.2f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}m {s:.1f}s ({seconds:.1f}s)"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m {s:.0f}s ({seconds:.1f}s)"


def _coerce_param_value(val: str):
    """Convert numeric string to float/int if possible."""
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def extract_cli_parameters(cmd_list: List[str]):
    """Extract config files and CLI flags/parameters from command."""
    from qr.sdk import TAG_FLAG_KEYS, canonical_param_key

    configs: List[str] = []
    params: Dict[str, Any] = {}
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
                    params[canon_k] = _coerce_param_value(raw_v)
            elif i + 1 < len(cmd_list) and not cmd_list[i + 1].startswith("-"):
                canon_k = canonical_param_key(key_part)
                raw_v = cmd_list[i + 1]
                if canon_k in TAG_FLAG_KEYS:
                    for t in raw_v.split(","):
                        ct = t.strip()
                        if ct and ct not in detected_tags:
                            detected_tags.append(ct)
                else:
                    params[canon_k] = _coerce_param_value(raw_v)
                skip_next = True
            else:
                canon_k = canonical_param_key(key_part)
                if canon_k not in TAG_FLAG_KEYS:
                    params[canon_k] = True
        elif arg.startswith("-") and len(arg) == 2:
            short_k = arg[1]
            if short_k in ("t",):
                if i + 1 < len(cmd_list) and not cmd_list[i + 1].startswith("-"):
                    for t in cmd_list[i + 1].split(","):
                        ct = t.strip()
                        if ct and ct not in detected_tags:
                            detected_tags.append(ct)
                    skip_next = True
    return configs, params, detected_tags


@main.command(context_settings={"ignore_unknown_options": True})
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@click.option("--tag", "-t", multiple=True, help="Tag for labeling the run (can specify multiple)")
@click.option("--parent", default=None, help="Parent run ID (used for lineage tracking)")
@click.option("--cwd", "custom_cwd", default=None, help="Custom working directory")
@click.option("--venv-python", default=None, hidden=True, help="Internal path to restored venv python")
@click.option("--run-id", "run_id_override", default=None, hidden=True, help="Specific run ID to use")
@click.option("--notes", default=None, help="Initial notes for the run")
@click.option("--force", is_flag=True, default=False, help="Bypass duplicate execution warnings and force new run")
@click.option("--ignore-log-errors", is_flag=True, default=False, help="Do not override exit code 0 even if fatal CUDA/OOM errors are found in logs")
@click.option("--fail-on-anomaly", is_flag=True, default=False, help="Mark run as failed (exit 42) on anomaly diagnostics such as NaN/Inf divergence")
@click.option("--ignore-error-pattern", multiple=True, help="Regex pattern to suppress false-positive log error detection (repeatable)")
@click.option("--no-telemetry", is_flag=True, default=False, help="Disable background GPU/RAM/CPU telemetry sampling")
@click.option("--hang-timeout", default=None, help="Detect silent GPU/log hangs (e.g. 15m, 900s). Off by default.")
@click.option("--hang-action", type=click.Choice(["warn", "kill"]), default="warn", help="Action when hang watchdog triggers: warn (default) or kill")
def run(
    command: tuple,
    tag: tuple,
    parent: Optional[str],
    custom_cwd: Optional[str],
    venv_python: Optional[str] = None,
    run_id_override: Optional[str] = None,
    notes: Optional[str] = None,
    force: bool = False,
    ignore_log_errors: bool = False,
    fail_on_anomaly: bool = False,
    ignore_error_pattern: tuple = (),
    no_telemetry: bool = False,
    hang_timeout: Optional[str] = None,
    hang_action: str = "warn",
):
    """Execute a command, stream logs, and capture reproducible provenance.
    
    Example:
      qr run --tag baseline -- python train.py --config configs/baseline.yaml
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from rich import box
    from rich.markup import escape as rich_escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from qr.error_detector import (
        StreamingLogInspector,
        analyze_run_integrity,
        load_ignore_patterns,
    )
    from qr.manifest import DatasetInput, RunInputs, RunManifest, Timestamps
    from qr.sdk import _normalize_tags, canonical_param_key
    from qr.snapshot.code_sniffer import CodeTreeSniffer
    from qr.snapshot.git import capture_git_snapshot, compute_git_patch_hash
    from qr.snapshot.hardware import capture_hardware_snapshot
    from qr.snapshot.runtime import capture_runtime_snapshot
    from qr.storage.index import (
        RunIndex,
        compute_execution_fingerprint,
        extract_entrypoint,
    )
    from qr.storage.local import (
        RunStorage,
        generate_next_version_run_id,
        generate_run_id,
        validate_safe_run_id,
    )
    from qr.subprocess_runner import run_command_with_tee
    from qr.telemetry import TelemetryMonitor, parse_duration_seconds

    console = _get_console()

    cmd_list: List[str] = list(command)
    # Strip leading '--' if present
    if cmd_list and cmd_list[0] == "--":
        cmd_list = cmd_list[1:]

    if not cmd_list:
        console.print("[bold red]Error:[/bold red] No command specified to run.")
        sys.exit(1)

    # Validate --hang-timeout / QR_HANG_TIMEOUT before creating any run directory or DB row
    effective_hang_raw = hang_timeout or os.environ.get("QR_HANG_TIMEOUT")
    hang_timeout_sec: Optional[float] = None
    if effective_hang_raw:
        try:
            hang_timeout_sec = parse_duration_seconds(effective_hang_raw)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="'--hang-timeout'") from exc

    work_dir = Path(custom_cwd).resolve() if custom_cwd else Path.cwd()
    project_root = find_project_root(work_dir)
    if project_root is None or not is_project_initialized(project_root):
        # Auto-init if not already initialized
        project_root = work_dir
        init_project(project_root)

    qr_dir = get_qr_dir(project_root)
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    # Detect explicit config file flags and CLI parameters in argv
    detected_configs, detected_params, detected_tags = extract_cli_parameters(cmd_list)
    merged_tags = _normalize_tags(list(tag), detected_tags)
    entrypoint_str = extract_entrypoint(cmd_list)
    script_file = (work_dir / entrypoint_str).resolve() if entrypoint_str else None

    # Auto-sniff default arguments from Python script AST (argparse & click)
    ast_defaults: Dict[str, Any] = {}
    if script_file and script_file.is_file() and script_file.suffix == ".py":
        try:
            from qr.ui.inspector import inspect_script_ast
            ast_params = inspect_script_ast(script_file)
            for p in ast_params:
                p_name = canonical_param_key(p.get("name", ""))
                p_default = p.get("default")
                if p_name and p_default is not None:
                    ast_defaults[p_name] = p_default
        except Exception:
            pass

    # Merge: CLI flags explicitly passed override code AST defaults
    merged_params: Dict[str, Any] = {**ast_defaults, **detected_params}
    param_sources: Dict[str, str] = {k: "ast" for k in ast_defaults}
    for k in detected_params:
        param_sources[k] = "cli"

    param_overrides: Dict[str, Any] = {"_sources": param_sources}
    for k, v in detected_params.items():
        if k in ast_defaults and str(ast_defaults[k]) != str(v):
            param_overrides[k] = {"cli_value": v, "code_value": ast_defaults[k]}

    if run_id_override:
        try:
            run_id = validate_safe_run_id(run_id_override)
        except ValueError as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            sys.exit(1)
    elif parent:
        run_id = generate_next_version_run_id(parent, qr_dir)
    else:
        pre_fp = hashlib.sha256((":".join(cmd_list) + json.dumps(merged_params, sort_keys=True)).encode("utf-8")).hexdigest()
        run_id = generate_run_id(fingerprint=pre_fp)
    storage = RunStorage(qr_dir, run_id)
    run_dir = storage.init_run_dir()

    # Pre-run Snapshots executed concurrently (git, runtime, hardware, AST code sniffer)
    code_footprint_meta = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_git = pool.submit(capture_git_snapshot, project_root, run_dir)
        f_rt = pool.submit(
            capture_runtime_snapshot,
            run_dir,
            repo_root=project_root,
            python_executable=venv_python,
            script_path=script_file,
        )
        f_hw = pool.submit(capture_hardware_snapshot)
        f_code = (
            pool.submit(
                lambda: CodeTreeSniffer(project_root, run_dir).sniff_and_package(
                    entrypoint_str, cmd_list
                )
            )
            if entrypoint_str
            else None
        )
        git_snap = f_git.result()
        runtime_snap = f_rt.result()
        hardware_snap = f_hw.result()
        if f_code is not None:
            try:
                code_footprint_meta = f_code.result()
            except Exception:
                code_footprint_meta = None

    if git_snap and git_snap.dirty:
        warning_text = Text("[!] Working tree contains uncommitted changes. Snapshotting diff:\n", style="bold yellow")
        for f in git_snap.modified_files[:10]:
            warning_text.append(f"  - {f}\n", style="yellow")
        if len(git_snap.modified_files) > 10:
            warning_text.append(f"  ... and {len(git_snap.modified_files) - 10} more\n", style="dim yellow")
        console.print(warning_text)

    git_patch_hash = (
        compute_git_patch_hash(run_dir / git_snap.diff_file)
        if (git_snap and git_snap.dirty and git_snap.diff_file)
        else None
    )

    # Compute execution fingerprint (includes dirty patch hash to distinguish distinct dirty states)
    fingerprint = compute_execution_fingerprint(
        command=cmd_list,
        git_commit=git_snap.commit if git_snap else None,
        git_dirty=git_snap.dirty if git_snap else False,
        git_patch_hash=git_patch_hash,
        parameters=merged_params,
    )

    # Multi-dimensional provenance & duplicate preflight check
    if not force and not parent and not run_id_override:
        dup = index.find_duplicate_run(fingerprint)
        if dup:
            dup_id = dup["run_id"]
            dup_status = dup.get("status")
            table = Table(title="[bold yellow]⚡ Provenance Audit: Identical Run Match (100% Fingerprint)[/bold yellow]", box=box.ROUNDED)
            table.add_column("Dimension", style="bold cyan")
            table.add_column("Audit Status", style="bold")
            table.add_column("Details", style="dim")
            table.add_row("Code", "[green]Identical[/green]", f"Commit {git_snap.commit[:7] if git_snap and git_snap.commit else 'Local'} ({'dirty' if git_snap and git_snap.dirty else 'clean'})")
            table.add_row("Parameters", "[green]Identical[/green]", "All CLI arguments and hyperparameters match")
            table.add_row("Environment", "[green]Identical[/green]", f"{platform.system()} Python {platform.python_version()}")
            table.add_row("Prior Execution", f"[{'green' if dup_status=='completed' else 'yellow'}]{dup_id} ({dup_status})[/]", f"Started: {format_timestamp(dup.get('started_at'))}")
            console.print(table)

            if dup_status == "interrupted":
                console.print(
                    f"[bold yellow][!] Resume Suggestion:[/bold yellow] Previous run [bold cyan]{dup_id}[/bold cyan] was interrupted."
                )
                console.print(f"[dim]Linking and executing as child version of {dup_id}...[/dim]\n")
                parent = dup_id
            elif dup_status == "completed":
                console.print(
                    f"[yellow][!] Duplicate Detected:[/yellow] An identical completed run already exists: [bold cyan]{dup_id}[/bold cyan]"
                )
                console.print(
                    f"[dim]Run 'qr show {dup_id}' to inspect results, or pass '--force' to run independently without version linking.[/dim]\n"
                )
                parent = dup_id
        elif entrypoint_str:
            recent_cand = index.find_runs_by_entrypoint(entrypoint_str, limit=1)
            if recent_cand:
                cand = recent_cand[0]
                cand_storage = RunStorage(qr_dir, cand["run_id"])
                cand_manifest = cand_storage.load_manifest() if cand_storage.manifest_path.exists() else None
                if cand_manifest:
                    cand_commit = cand_manifest.git.commit if cand_manifest.git else None
                    cand_dirty = cand_manifest.git.dirty if cand_manifest.git else False
                    cand_patch_hash = (
                        compute_git_patch_hash(cand_storage.run_dir / cand_manifest.git.diff_file)
                        if (cand_manifest.git and cand_manifest.git.dirty and cand_manifest.git.diff_file)
                        else None
                    )
                    code_id = (
                        (git_snap.commit if git_snap else None) == cand_commit
                        and (git_snap.dirty if git_snap else False) == cand_dirty
                        and git_patch_hash == cand_patch_hash
                    )

                    cand_params = cand_manifest.inputs.parameters or {}
                    changed_p = {k: f"{cand_params[k]} -> {v}" for k, v in merged_params.items() if k in cand_params and str(cand_params[k]) != str(v)}
                    added_p = {k: v for k, v in merged_params.items() if k not in cand_params}

                    if code_id and (changed_p or added_p):
                        delta_strs = [f"{k}: {v}" for k, v in changed_p.items()] + [f"+{k}: {v}" for k, v in added_p.items()]
                        console.print(
                            f"[cyan][🧬 Sister Run Detected][/cyan] Shares identical script code with [bold]{cand['run_id']}[/bold] | Parameter sweep: [bold yellow]{', '.join(delta_strs)}[/bold yellow]"
                        )
                    elif not code_id:
                        console.print(
                            f"[dim yellow][📝 Script Code Modified][/dim yellow] Script [bold]{entrypoint_str}[/bold] has changed since prior run [bold]{cand['run_id']}[/bold]. Archiving fresh code snapshot."
                        )

    manifest = RunManifest(
        run_id=run_id,
        parent_run_id=parent,
        entrypoint=entrypoint_str,
        execution_fingerprint=fingerprint,
        tags=merged_tags,
        notes=notes,
        command=cmd_list,
        cwd=str(work_dir),
        timestamps=Timestamps(),
        git=git_snap,
        runtime=runtime_snap,
        hardware=hardware_snap,
        inputs=RunInputs(
            configs=detected_configs,
            parameters=merged_params,
            parameter_overrides=param_overrides,
        ),
        pid=runtime_snap.pid,
        status="running",
    )
    storage.save_manifest(manifest)
    index.upsert_run(manifest)

    if merged_params:
        try:
            (run_dir / "config.json").write_text(json.dumps(merged_params, indent=2), encoding="utf-8")
        except Exception:
            pass

    tag_str = f" [magenta][{', '.join(merged_tags)}][/magenta]" if merged_tags else ""
    console.print(f"[bold cyan]Run {run_id}[/bold cyan]{tag_str} started [dim]({datetime.now().strftime('%H:%M:%S')})[/dim]")
    if ast_defaults:
        n_defaults = len(ast_defaults)
        console.print(f"[dim cyan]  └─ [Code Defaults][/dim cyan] [dim]Auto-detected {n_defaults} default parameter(s) from {entrypoint_str}[/dim]")
    if code_footprint_meta and code_footprint_meta.get("total_files", 0) > 0:
        n_files = code_footprint_meta["total_files"]
        kb_size = code_footprint_meta["total_bytes"] / 1024
        console.print(f"[dim cyan]  └─ [Minimal Code Footprint][/dim cyan] [dim]Sniffed {n_files} file(s) ({kb_size:.1f} KB) via AST dependency graph[/dim]")

    # Execute command with live tee logging
    env_overrides = {
        "QR_RUN_ID": run_id,
        "QR_RUN_DIR": str(run_dir),
    }

    # If executing with a restored virtual environment, isolate PATH and VIRTUAL_ENV
    # IMPORTANT: never .resolve() symlinks on POSIX venv python, or CPython loses pyvenv.cfg!
    if venv_python:
        py_path = Path(os.path.abspath(venv_python))
        bin_dir = py_path.parent
        venv_root = bin_dir.parent

        if cmd_list and cmd_list[0] in ("python", "python3", "python.exe", sys.executable):
            cmd_list[0] = str(py_path)

        curr_path = os.environ.get("PATH", "")
        env_overrides["PATH"] = f"{bin_dir}{os.pathsep}{curr_path}"
        env_overrides["VIRTUAL_ENV"] = str(venv_root)
        env_overrides["QR_RESTORED_ENV"] = str(venv_root)
        if "PYTHONHOME" in os.environ:
            env_overrides["PYTHONHOME"] = ""
    else:
        # Standard execution: resolve python to active virtualenv or current sys.executable
        if cmd_list and cmd_list[0] in ("python", "python3", "python.exe"):
            resolved_py = None
            active_venv = os.environ.get("VIRTUAL_ENV")
            if active_venv:
                venv_bin = Path(active_venv) / ("Scripts" if sys.platform == "win32" else "bin")
                cand = venv_bin / ("python.exe" if sys.platform == "win32" else "python")
                if cand.is_file():
                    resolved_py = cand

            if not resolved_py and sys.executable and Path(sys.executable).is_file():
                resolved_py = Path(sys.executable)

            if resolved_py:
                cmd_list[0] = str(resolved_py)
                curr_path = os.environ.get("PATH", "")
                bin_dir = resolved_py.parent
                env_overrides["PATH"] = f"{bin_dir}{os.pathsep}{curr_path}"
                if active_venv:
                    env_overrides["VIRTUAL_ENV"] = active_venv
                elif (bin_dir.parent / "pyvenv.cfg").exists():
                    env_overrides["VIRTUAL_ENV"] = str(bin_dir.parent)

    # Always ensure the QR SDK package directory is accessible in child python processes
    qr_pkg_dir = str(Path(__file__).resolve().parent.parent)
    curr_pypath = os.environ.get("PYTHONPATH", "")
    pypath_parts = curr_pypath.split(os.pathsep) if curr_pypath else []
    if qr_pkg_dir not in pypath_parts:
        env_overrides["PYTHONPATH"] = f"{qr_pkg_dir}{os.pathsep}{curr_pypath}" if curr_pypath else qr_pkg_dir


    ignore_patterns = load_ignore_patterns(qr_dir, extra_patterns=ignore_error_pattern)
    # Always inspect stream lines so non-zero crashes retain full diagnostics even with --ignore-log-errors
    live_inspector = StreamingLogInspector(ignore_patterns=ignore_patterns)

    enable_hw_telemetry = (
        (not no_telemetry)
        and (os.environ.get("QR_TELEMETRY", "1").strip().lower() not in ("0", "false", "off", "no"))
    )
    hang_kill_event = threading.Event() if (hang_timeout_sec is not None and hang_action == "kill") else None
    telemetry_monitor: Optional[TelemetryMonitor] = None
    if enable_hw_telemetry or hang_timeout_sec is not None:
        telemetry_monitor = TelemetryMonitor(
            storage.telemetry_path,
            enable_hardware_sampling=enable_hw_telemetry,
            hang_timeout=hang_timeout_sec,
            hang_action=hang_action,
            hang_kill_event=hang_kill_event,
            metrics_path=storage.metrics_path,
        )

    def _on_child_start(child_pid: int) -> None:
        try:
            manifest.pid = child_pid
            (run_dir / "run.pid").write_text(str(child_pid), encoding="utf-8")
            # Update SQLite pid column directly without clobbering early child SDK writes to manifest.json
            index.update_run_pid(run_id, child_pid)
        except Exception:
            pass
        if telemetry_monitor is not None:
            try:
                telemetry_monitor.start(child_pid)
            except Exception:
                pass

    def _on_child_exit() -> None:
        if telemetry_monitor is not None:
            try:
                telemetry_monitor.stop()
            except Exception:
                pass

    try:
        exec_result = run_command_with_tee(
            command=cmd_list,
            cwd=work_dir,
            stdout_log_path=storage.stdout_path,
            stderr_log_path=storage.stderr_path,
            env_overrides=env_overrides,
            on_start=_on_child_start,
            on_exit=_on_child_exit,
            on_line=live_inspector.on_line if live_inspector is not None else None,
            on_activity=telemetry_monitor.notify_activity if telemetry_monitor is not None else None,
            hang_kill_event=hang_kill_event,
        )
    finally:
        if telemetry_monitor is not None:
            tel_summary, tel_diags, wrote_telemetry = telemetry_monitor.stop()
        else:
            tel_summary, tel_diags, wrote_telemetry = None, [], False

    # Preserve in-code updates (tags, parameters, parameter_overrides, notes) written by child process
    if storage.manifest_path.exists():
        try:
            on_disk = storage.load_manifest()
            for t in on_disk.tags:
                if t not in manifest.tags:
                    manifest.tags.append(t)
            # Retain in-code parameters while preserving explicit CLI precedence
            cli_keys = set(detected_params.keys())
            for pk, pv in on_disk.inputs.parameters.items():
                if pk not in cli_keys:
                    manifest.inputs.parameters[pk] = pv
                elif str(manifest.inputs.parameters[pk]) != str(pv):
                    manifest.inputs.parameter_overrides[pk] = {
                        "cli_value": manifest.inputs.parameters[pk],
                        "code_value": pv,
                    }
            if on_disk.inputs.parameter_overrides:
                manifest.inputs.parameter_overrides.update(on_disk.inputs.parameter_overrides)
            if manifest.inputs.parameters:
                try:
                    (run_dir / "config.json").write_text(json.dumps(manifest.inputs.parameters, indent=2), encoding="utf-8")
                except Exception:
                    pass
            if on_disk.inputs.datasets and not manifest.inputs.datasets:
                manifest.inputs.datasets = on_disk.inputs.datasets
            if on_disk.notes and not manifest.notes:
                manifest.notes = on_disk.notes
        except Exception:
            pass

    # Collect SDK outputs (artifacts & datasets if registered)
    datasets_file = run_dir / "inputs_datasets.json"
    if datasets_file.exists():
        try:
            ds_data = json.loads(datasets_file.read_text(encoding="utf-8"))
            manifest.inputs.datasets = [DatasetInput(**item) for item in ds_data]
        except Exception:
            pass

    # Finalize manifest timings & physical telemetry
    manifest.timestamps.finished_at = datetime.now(timezone.utc).isoformat()
    manifest.duration_seconds = exec_result.duration_seconds
    manifest.exit_code = exec_result.exit_code
    manifest.telemetry_summary = tel_summary
    manifest.telemetry_file = "telemetry.jsonl" if wrote_telemetry else None

    # Guard against boundary race: if child exited cleanly before hang_kill_event took effect,
    # never let a late fatal hung_deadlock diagnostic override a clean run to exit=42.
    if not exec_result.hung_killed and tel_diags:
        before_count = len(tel_diags)
        tel_diags = [
            d for d in tel_diags
            if not (d.category == "hung_deadlock" and d.severity == "fatal")
        ]
        if len(tel_diags) < before_count and not any(d.category == "hung_deadlock" for d in tel_diags):
            if manifest.telemetry_summary is not None:
                manifest.telemetry_summary.hung_detected = False
                if manifest.telemetry_summary.samples_count == 0:
                    manifest.telemetry_summary = None

    # Execution Integrity Engine v2: Layer 1 live + Layer 2 post-run + Layer 3 telemetry
    live_diags = live_inspector.finalize(exit_code=exec_result.exit_code)
    sister_has_metrics = False
    if exec_result.exit_code == 0 and not exec_result.interrupted and not exec_result.hung_killed:
        try:
            sister_has_metrics = index.has_prior_sister_with_metrics(qr_dir, manifest.entrypoint, run_id)
        except Exception:
            sister_has_metrics = False

    diagnostics = analyze_run_integrity(
        exit_code=exec_result.exit_code,
        stderr_path=storage.stderr_path,
        stdout_path=storage.stdout_path,
        metrics_path=storage.metrics_path,
        artifacts_path=storage.artifacts_path,
        manifest_cwd=work_dir,
        live_diagnostics=live_diags,
        telemetry_diagnostics=tel_diags,
        ignore_patterns=ignore_patterns,
        ignore_log_errors=ignore_log_errors,
        interrupted=exec_result.interrupted,
        hung_killed=exec_result.hung_killed,
        sister_has_metrics=sister_has_metrics,
    )
    manifest.diagnostics = diagnostics

    fatal_diags = [d for d in diagnostics if d.severity == "fatal"]
    anomaly_diags = [d for d in diagnostics if d.severity == "anomaly"]

    def _norm_os_rc(rc: int, *, is_interrupted: bool = False) -> int:
        if is_interrupted:
            if rc in (0, -2):
                return 130
            return (128 + abs(rc)) if (rc < 0 and sys.platform != "win32") else rc
        if rc < 0 and sys.platform != "win32":
            return 128 + abs(rc)
        return rc

    exit_zero_overridden = False
    if exec_result.interrupted:
        manifest.status = "interrupted"
        manifest.error_reason = None
        os_exit_code = _norm_os_rc(exec_result.exit_code, is_interrupted=True)
    elif exec_result.hung_killed:
        manifest.status = "failed"
        manifest.error_reason = fatal_diags[0].summary if fatal_diags else "Process terminated by Hang Watchdog"
        os_exit_code = 124
    elif fatal_diags or (fail_on_anomaly and anomaly_diags):
        manifest.status = "failed"
        primary = fatal_diags[0] if fatal_diags else anomaly_diags[0]
        manifest.error_reason = primary.summary
        if exec_result.exit_code == 0:
            exit_zero_overridden = True
            os_exit_code = 42
        else:
            os_exit_code = _norm_os_rc(exec_result.exit_code)
    elif exec_result.exit_code == 0:
        manifest.status = "completed"
        manifest.error_reason = None
        os_exit_code = 0
    else:
        manifest.status = "failed"
        manifest.error_reason = diagnostics[0].summary if diagnostics else None
        os_exit_code = _norm_os_rc(exec_result.exit_code)

    # Calculate Restorability Score
    report = None
    try:
        from qr.scoring import calculate_restorability_score
        report = calculate_restorability_score(manifest, run_dir)
        manifest.restorability_score = report.score
        manifest.restorability_status = report.status
    except Exception:
        pass

    storage.save_manifest(manifest)

    # Update SQLite index
    index.upsert_run(manifest)

    if exit_zero_overridden:
        primary = fatal_diags[0] if fatal_diags else anomaly_diags[0]
        is_anomaly_only = not fatal_diags
        override_heading = (
            "[bold dark_orange]ANOMALY DETECTED (Exit Code 0 Overridden via --fail-on-anomaly)[/bold dark_orange]\n"
            if is_anomaly_only
            else "[bold red]FATAL LOG ERROR DETECTED (Exit Code 0 Overridden)[/bold red]\n"
        )
        panel_lines = [
            override_heading,
            f"[bold white]Category:[/bold white] [yellow]{rich_escape(primary.category)}[/yellow]",
            f"[bold white]Details:[/bold white]  [red]{rich_escape(primary.matched_text or primary.summary)}[/red]",
            f"[bold white]Source:[/bold white]   [cyan]{rich_escape(primary.source)}[/cyan]"
            + (f" (line {primary.line_number})" if primary.line_number else ""),
        ]
        if primary.context_lines:
            ctx_preview = "\n".join(f"  {rich_escape(cl)}" for cl in primary.context_lines[:5])
            panel_lines.append(f"\n[bold white]Context:[/bold white]\n[dim]{ctx_preview}[/dim]")
        if primary.remediation_hints:
            hints_str = "\n".join(f"  • {rich_escape(h)}" for h in primary.remediation_hints[:3])
            panel_lines.append(f"\n[bold cyan]Remediation Hints:[/bold cyan]\n{hints_str}")
        footer_note = (
            "\n[dim]The script exited with OS code 0, but a numerical anomaly was detected under --fail-on-anomaly.[/dim]\n"
            if is_anomaly_only
            else "\n[dim]The script exited with OS code 0 (likely caught by try-except), but a fatal failure occurred.[/dim]\n"
        )
        panel_lines.append(
            footer_note
            + f"[bold yellow]Run status automatically marked as FAILED (returning exit code {os_exit_code}).[/bold yellow]"
        )
        console.print(
            Panel(
                "\n".join(panel_lines),
                title="[bold red]⚠️ Execution Failure Override[/bold red]",
                border_style="red",
            )
        )
    elif diagnostics and manifest.status == "failed":
        primary = diagnostics[0]
        panel_lines = [
            f"[bold white]Category:[/bold white] [yellow]{rich_escape(primary.category)}[/yellow] ({rich_escape(primary.severity)})",
            f"[bold white]Summary:[/bold white]  [red]{rich_escape(primary.summary)}[/red]",
        ]
        if primary.remediation_hints:
            hints_str = "\n".join(f"  • {rich_escape(h)}" for h in primary.remediation_hints[:3])
            panel_lines.append(f"\n[bold cyan]Remediation Hints:[/bold cyan]\n{hints_str}")
        console.print(
            Panel(
                "\n".join(panel_lines),
                title="[bold red]Execution Diagnostics[/bold red]",
                border_style="red",
            )
        )
    elif diagnostics:
        # Non-fatal anomalies or warnings on completed run
        top_warns = diagnostics[:3]
        warn_lines = []
        for d in top_warns:
            sev_color = "dark_orange" if d.severity == "anomaly" else "yellow"
            warn_lines.append(
                f"[{sev_color}][{d.severity.upper()}][/{sev_color}] "
                f"[bold]{rich_escape(d.category)}[/bold]: {rich_escape(d.summary)}"
            )
            if d.remediation_hints:
                warn_lines.append(f"  [dim]Hint: {rich_escape(d.remediation_hints[0])}[/dim]")
        console.print(
            Panel(
                "\n".join(warn_lines),
                title="[bold yellow]Execution Integrity Notices[/bold yellow]",
                border_style="yellow",
            )
        )

    status_color = "green" if manifest.status == "completed" else "red"
    score_msg = ""
    if report:
        score_msg = f", restorability={report.score}/100 [{report.status_color}]({report.status})[/{report.status_color}]"
    console.print(
        f"\n[bold {status_color}]Run {manifest.status}: exit={exec_result.exit_code}[/bold {status_color}], "
        f"duration={format_duration(exec_result.duration_seconds)}, "
        f"ended={format_timestamp(manifest.timestamps.finished_at)}{score_msg} "
        f"[dim]({run_id})[/dim]"
    )

    sys.exit(os_exit_code)


@main.command(name="list")
@click.option("--limit", default=20, help="Number of runs to display")
@click.option("--tag", "-t", default=None, help="Filter runs by tag")
def list_runs(limit: int, tag: Optional[str]):
    """List recorded experiments, optionally filtered by tag."""
    from rich.table import Table
    from qr.storage.index import RunIndex

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found. Run 'qr init' first.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    # Auto-sync check: if disk manifests differ from DB count, trigger incremental sync
    runs_dir = qr_dir / "runs"
    if runs_dir.is_dir():
        try:
            disk_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
            db_count = index.count_runs()
            if len(disk_dirs) != db_count:
                index.sync_with_filesystem(qr_dir, prune=True)
        except Exception:
            pass

    rows = index.list_runs(limit=limit, tag=tag)

    if not rows:
        msg = f"[dim]No runs found{' matching tag: ' + tag if tag else ''}. Start with: qr run -- <command>[/dim]"
        console.print(msg)
        return

    table = Table(title="[bold cyan]QR Experiment Runs[/bold cyan]", border_style="dim")
    table.add_column("Run ID", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Tags", style="magenta")
    table.add_column("Command", style="white")
    table.add_column("Duration", justify="right")
    table.add_column("Commit", style="dim")
    table.add_column("Dirty", justify="center")
    table.add_column("Started", style="dim")
    table.add_column("Ended", style="dim")

    for row in rows:
        st = row["status"]
        st_color = "green" if st == "completed" else ("red" if st == "failed" else "yellow")
        dur_str = format_duration(row.get("duration_seconds"))
        commit_str = (row["git_commit"][:7]) if row.get("git_commit") else "-"
        dirty_str = "[yellow]yes[/yellow]" if row.get("git_dirty") else "[green]no[/green]"
        started_str = format_timestamp(row.get("started_at"))
        ended_str = format_timestamp(row.get("finished_at"))
        tags_str = row.get("tags") or "-"

        score_val = row.get("restorability_score")
        if score_val is not None:
            color = "green" if score_val >= 90 else ("yellow" if score_val >= 70 else "red")
            score_str = f"[{color}]{score_val}[/{color}]"
        else:
            score_str = "-"

        table.add_row(
            row["run_id"],
            f"[{st_color}]{st}[/{st_color}]",
            score_str,
            tags_str,
            row["command"],
            dur_str,
            commit_str,
            dirty_str,
            started_str,
            ended_str,
        )

    console.print(table)


@main.command()
@click.argument("run_id")
@click.option("--json", "json_output", is_flag=True, help="Output a machine-readable run report.")
def show(run_id: str, json_output: bool = False):
    """Inspect full provenance and artifacts for a specific run."""
    if json_output:
        from qr.cli_reports import inspect_run, load_report_run, write_report

        storage, manifest = load_report_run(run_id)
        write_report(inspect_run(storage, manifest))
        return

    from rich import box
    from rich.panel import Panel
    from rich.table import Table
    from qr.storage.index import RunIndex
    from qr.storage.local import RunStorage, resolve_run_id

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    run_id = resolve_run_id(qr_dir, run_id)
    storage = RunStorage(qr_dir, run_id)
    try:
        manifest = storage.load_manifest()
    except FileNotFoundError:
        console.print(f"[bold red]Error:[/bold red] Run '{run_id}' not found.")
        return

    # Auto-reconcile if run is marked running but process is dead
    if manifest.status == "running":
        try:
            db_path = qr_dir / "index.sqlite"
            index = RunIndex(db_path)
            index.reconcile_active_runs(qr_dir)
            manifest = storage.load_manifest()
        except Exception:
            pass

    # Build Rich Display matching Phụ lục A
    st = manifest.status.upper()
    if st == "COMPLETED":
        st_color = "green"
    elif st in ("RUNNING", "IN_PROGRESS"):
        st_color = "yellow"
    else:
        st_color = "red"

    started_str = format_timestamp(manifest.timestamps.started_at)
    ended_str = format_timestamp(manifest.timestamps.finished_at) if manifest.timestamps.finished_at else "running / in progress"
    dur_str = format_duration(manifest.duration_seconds) if manifest.duration_seconds is not None else "in progress"
    exit_desc = f"exit={manifest.exit_code}" if manifest.exit_code is not None else "exit=running"

    from rich.markup import escape as rich_escape

    content = []
    content.append(f"[bold]Status:[/bold]       [{st_color}]{st}[/{st_color}] ({exit_desc})")
    if getattr(manifest, "error_reason", None):
        content.append(f"[bold red]Failure Cause:[/bold red] [yellow]{rich_escape(str(manifest.error_reason))}[/yellow]")
    content.append(f"[bold]Started:[/bold]      {started_str}")
    content.append(f"[bold]Ended:[/bold]        {ended_str}")
    content.append(f"[bold]Duration:[/bold]     {dur_str}")
    if manifest.tags:
        content.append(f"[bold]Tags:[/bold]         [magenta]{', '.join(manifest.tags)}[/magenta]")
    content.append(f"[bold]Command:[/bold]      [white]{' '.join(manifest.command)}[/white]")
    content.append(f"[bold]Directory:[/bold]    [dim]{manifest.cwd}[/dim]")
    if manifest.parent_run_id:
        content.append(f"[bold]Lineage:[/bold]      [cyan]Parent = {manifest.parent_run_id}[/cyan]")

    content.append("\n[bold cyan]SOURCE[/bold cyan]")
    if manifest.git:
        content.append(f"  Commit:     {manifest.git.commit or 'N/A'}")
        content.append(f"  Branch:     {manifest.git.branch or 'N/A'}")
        content.append(f"  Dirty diff: {'yes (patch saved to git.diff)' if manifest.git.dirty else 'clean'}")
    else:
        content.append("  Git:        Not a git repository")

    content.append("\n[bold cyan]RUNTIME[/bold cyan]")
    content.append(f"  OS:         {manifest.runtime.os}")
    content.append(f"  Python:     {manifest.runtime.python_version}")
    content.append(f"  Lockfile:   {manifest.runtime.packages_lock or 'N/A'}")

    content.append("\n[bold cyan]HARDWARE[/bold cyan]")
    content.append(f"  CPU:        {manifest.hardware.cpu or 'N/A'} ({manifest.hardware.cpu_count or '?'} cores)")
    content.append(f"  RAM:        {manifest.hardware.ram_gb or '?'} GB")
    gpu_desc = ", ".join(manifest.hardware.gpu) if manifest.hardware.gpu else "No GPU detected"
    content.append(f"  GPU:        {gpu_desc}")
    if manifest.telemetry_summary and manifest.telemetry_summary.samples_count > 0:
        ts = manifest.telemetry_summary
        tel_parts = []
        if ts.vram_peak_mb is not None:
            vram_str = f"{ts.vram_peak_mb:.0f} MB" + (f" / {ts.vram_total_mb:.0f} MB" if ts.vram_total_mb else "")
            tel_parts.append(f"Peak VRAM={vram_str}")
        if ts.gpu_util_avg is not None:
            tel_parts.append(f"GPU Util={ts.gpu_util_avg:.1f}% avg / {(ts.gpu_util_max or ts.gpu_util_avg):.1f}% max")
        if ts.process_rss_peak_mb is not None:
            tel_parts.append(f"Peak RSS={ts.process_rss_peak_mb:.1f} MB")
        if ts.gpu_power_avg_w is not None:
            tel_parts.append(f"Power={ts.gpu_power_avg_w:.1f}W avg")
        if ts.gpu_temp_max_c is not None:
            tel_parts.append(f"Temp={ts.gpu_temp_max_c:.0f}C max")
        if tel_parts:
            content.append(f"  Telemetry:  {' | '.join(tel_parts)} ({ts.samples_count} samples)")

    from qr.scoring import calculate_restorability_score

    scoring_report = calculate_restorability_score(manifest, storage.run_dir)

    content.append("\n[bold cyan]REPRODUCIBILITY CONTRACT[/bold cyan]")
    content.append("  Traceable:    [bold green]YES[/bold green] (Full snapshot & log preserved)")
    content.append(
        f"  Restorable:   [bold {scoring_report.status_color}]{scoring_report.status}[/bold {scoring_report.status_color}] "
        f"({scoring_report.score}/100)"
    )
    content.append("  Lineage:      Parent=" + (manifest.parent_run_id or "Root run"))

    console.print(
        Panel(
            "\n".join(content),
            title=f"[bold cyan]Experiment Run Details -- {run_id}[/bold cyan]",
            border_style="cyan",
        )
    )

    # 0. Structured Diagnostics & Remediation Panel
    if manifest.diagnostics:
        diag_lines = []
        for d in manifest.diagnostics[:5]:
            sev_color = "red" if d.severity == "fatal" else ("dark_orange" if d.severity == "anomaly" else "yellow")
            loc = f"{d.source}:{d.line_number}" if d.line_number else d.source
            diag_lines.append(
                f"[bold {sev_color}][{d.severity.upper()}][/bold {sev_color}] "
                f"[bold white]{rich_escape(d.category)}[/bold white] [dim]({rich_escape(loc)})[/dim]\n"
                f"  {rich_escape(d.summary)}"
            )
            for h in d.remediation_hints[:2]:
                diag_lines.append(f"  [cyan]→ {rich_escape(h)}[/cyan]")
        border = "red" if any(d.severity == "fatal" for d in manifest.diagnostics) else "yellow"
        console.print(
            Panel(
                "\n".join(diag_lines),
                title="[bold]Diagnostics & Remediation[/bold]",
                border_style=border,
            )
        )

    # 1. Config & Parameters Table
    if manifest.inputs.parameters or manifest.inputs.configs:
        config_table = Table(
            title="[bold cyan]Config & Parameters[/bold cyan]",
            box=box.ROUNDED,
            border_style="cyan",
            header_style="bold cyan",
        )
        config_table.add_column("Parameter", style="white")
        config_table.add_column("Value", style="green")
        for cfg in manifest.inputs.configs:
            config_table.add_row("config_file", str(cfg))
        for k, v in manifest.inputs.parameters.items():
            config_table.add_row(str(k), str(v))
        console.print(config_table)

    # 2. Input Datasets Table
    if manifest.inputs.datasets:
        ds_table = Table(
            title="[bold cyan]Input Datasets[/bold cyan]",
            box=box.ROUNDED,
            border_style="cyan",
            header_style="bold cyan",
        )
        ds_table.add_column("Dataset Name", style="white")
        ds_table.add_column("URI / Path", style="dim")
        ds_table.add_column("Version / Split", style="magenta")
        ds_table.add_column("Fingerprint", style="cyan")
        for ds in manifest.inputs.datasets:
            fp_str = f"{ds.fingerprint[:16]}..." if ds.fingerprint else "N/A"
            ds_table.add_row(ds.name, ds.uri, ds.version or "-", fp_str)
        console.print(ds_table)

    # 3. Metrics Summary Table
    if storage.metrics_path.exists():
        raw_lines = [l.strip() for l in storage.metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        metrics_entries = []
        for line in raw_lines:
            try:
                metrics_entries.append(json.loads(line))
            except Exception:
                pass
        if metrics_entries:
            last_metric = metrics_entries[-1]
            total_steps = len(metrics_entries)
            step_num = last_metric.get("step")
            epoch_num = last_metric.get("epoch")

            title_parts = [f"Total steps: {total_steps}"]
            if epoch_num is not None:
                title_parts.append(f"Epoch: {epoch_num}")
            if step_num is not None:
                title_parts.append(f"Step: {step_num}")
            step_info = f" [dim]({', '.join(title_parts)})[/dim]"

            metrics_table = Table(
                title=f"[bold cyan]Metrics Summary{step_info}[/bold cyan]",
                box=box.ROUNDED,
                border_style="cyan",
                header_style="bold cyan",
            )
            metrics_table.add_column("Metric", style="white")
            metrics_table.add_column("Latest Value", justify="right", style="bold green")
            metrics_table.add_column("Extrema / Best", justify="right", style="cyan")
            metrics_table.add_column("Category", style="dim")

            keys = [k for k in last_metric if k not in ("timestamp", "step", "epoch")]
            for entry in metrics_entries:
                for k in entry:
                    if k not in keys and k not in ("timestamp", "step", "epoch"):
                        keys.append(k)

            for k in keys:
                all_vals = [e[k] for e in metrics_entries if k in e and isinstance(e[k], (int, float))]
                latest_val = last_metric.get(k, "N/A")
                if isinstance(latest_val, float):
                    latest_str = f"{latest_val:.4f}"
                else:
                    latest_str = str(latest_val)

                k_lower = k.lower()
                if "loss" in k_lower or "error" in k_lower or "mse" in k_lower:
                    cat = "Loss"
                    best_str = f"{min(all_vals):.4f} (min)" if all_vals else "-"
                elif "acc" in k_lower or "accuracy" in k_lower:
                    cat = "Accuracy"
                    best_str = f"{max(all_vals):.4f} (max)" if all_vals else "-"
                elif "f1" in k_lower:
                    cat = "F1-Score"
                    best_str = f"{max(all_vals):.4f} (max)" if all_vals else "-"
                elif "r2" in k_lower:
                    cat = "R2-Score"
                    best_str = f"{max(all_vals):.4f} (max)" if all_vals else "-"
                else:
                    cat = "Metric"
                    if all_vals and len(all_vals) > 1:
                        best_str = f"[{min(all_vals):.4f}, {max(all_vals):.4f}]"
                    elif all_vals:
                        best_str = f"{all_vals[0]:.4f}" if isinstance(all_vals[0], float) else str(all_vals[0])
                    else:
                        best_str = "-"

                metrics_table.add_row(k, latest_str, best_str, cat)

            console.print(metrics_table)

    # 4. Output Artifacts Table
    if storage.artifacts_path.exists():
        try:
            art_list = json.loads(storage.artifacts_path.read_text(encoding="utf-8"))
            if art_list:
                art_table = Table(
                    title="[bold cyan]Output Artifacts[/bold cyan]",
                    box=box.ROUNDED,
                    border_style="cyan",
                    header_style="bold cyan",
                )
                art_table.add_column("Artifact Path", style="white")
                art_table.add_column("Kind", style="magenta")
                art_table.add_column("Size", justify="right", style="green")
                art_table.add_column("Checksum (SHA-256)", style="dim")
                for art in art_list:
                    size_str = f"{round(art['size_bytes']/1024, 1)} KB" if art.get("size_bytes") else "unknown"
                    ck_str = f"{art.get('checksum')[:16]}..." if art.get("checksum") else "N/A"
                    art_table.add_row(art["path"], art.get("kind", "generic"), size_str, ck_str)
                console.print(art_table)
        except Exception:
            pass

    # Restorability Audit Checklist Table
    audit_table = Table(
        title=f"[bold]Restorability Audit Checklist -- Score: [{scoring_report.status_color}]{scoring_report.score}/100 ({scoring_report.status})[/{scoring_report.status_color}][/bold]",
        border_style="dim",
    )
    audit_table.add_column("Pillar", style="bold cyan")
    audit_table.add_column("Criterion", style="white")
    audit_table.add_column("Status", justify="center")
    audit_table.add_column("Score", justify="right")
    audit_table.add_column("Details", style="dim")

    for c in scoring_report.criteria:
        c_status = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        score_display = f"{c.score}/{c.max_score}"
        score_colored = f"[green]+{score_display}[/green]" if c.passed else f"[red]{score_display}[/red]"
        audit_table.add_row(c.category, c.name, c_status, score_colored, c.message)

    console.print(audit_table)

    if scoring_report.recommendations:
        rec_panel = Panel(
            "\n".join(f"  [yellow]*[/yellow] {r}" for r in scoring_report.recommendations),
            title="[bold yellow]Reproducibility Recommendations[/bold yellow]",
            border_style="yellow",
        )
        console.print(rec_panel)


@main.command()
@click.argument("run_id")
@click.option("--allow-hardware-change", is_flag=True, default=False, help="Bypass hardware warnings")
@click.option("--allow-dataset-mismatch", is_flag=True, default=False, help="Bypass dataset fingerprint mismatch")
@click.option("--allow-env-mismatch", is_flag=True, default=False, help="Bypass environment package version drift")
@click.option("--isolated", is_flag=True, default=False, help="Run in an isolated git worktree")
@click.option("--restore-env", is_flag=True, default=False, help="Reconstruct dedicated virtual environment from recorded lockfile")
@click.option("--reproduce", is_flag=True, default=False, help="1-click reproduction: implies --isolated and --restore-env")
@click.option("--recreate-env", is_flag=True, default=False, help="Force rebuilding virtual environment even if cached")
def rerun(
    run_id: str,
    allow_hardware_change: bool,
    allow_dataset_mismatch: bool,
    allow_env_mismatch: bool,
    isolated: bool,
    restore_env: bool,
    reproduce: bool,
    recreate_env: bool,
):
    """Re-execute a previous run with reproducibility preflight and lineage tracking."""
    from qr.rerun import (
        cleanup_isolated_worktree,
        create_isolated_worktree,
        run_rerun_preflight,
    )
    from qr.storage.local import RunStorage, resolve_run_id

    console = _get_console()
    if reproduce:
        isolated = True
        restore_env = True

    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    run_id = resolve_run_id(qr_dir, run_id)
    storage = RunStorage(qr_dir, run_id)
    try:
        manifest = storage.load_manifest()
    except FileNotFoundError:
        console.print(f"[bold red]Error:[/bold red] Run '{run_id}' not found.")
        return

    console.print(f"[bold cyan]RERUN PREFLIGHT -- {run_id}[/bold cyan]")
    report = run_rerun_preflight(
        manifest,
        project_root,
        storage.run_dir,
        allow_dataset_mismatch=allow_dataset_mismatch,
        allow_env_mismatch=allow_env_mismatch,
        restore_env=restore_env,
    )

    for item in report.checks:
        if item.passed:
            console.print(f"  [bold green][OK][/bold green] {item.name}: {item.message}")
        elif item.is_warning:
            console.print(f"  [bold yellow][!][/bold yellow] {item.name}: {item.message}")
        else:
            console.print(f"  [bold red][FAIL][/bold red] {item.name}: {item.message}")

    if not report.can_proceed:
        console.print("\n[bold red]Preflight failed:[/bold red] Cannot guarantee faithful rerun.")
        sys.exit(1)

    work_dir = project_root
    isolated_wt_path: Optional[Path] = None

    if isolated:
        if not manifest.git or not manifest.git.commit:
            console.print("[bold red]Error:[/bold red] Cannot create isolated worktree: no git commit recorded.")
            sys.exit(1)
        
        wt_dir = qr_dir / "worktrees" / f"wt_{run_id}"
        console.print(f"\n[cyan]Setting up isolated git worktree at:[/cyan] {wt_dir}")
        try:
            diff_file = storage.git_diff_path if storage.git_diff_path.exists() else None
            work_dir = create_isolated_worktree(project_root, manifest.git.commit, diff_file, wt_dir)
            isolated_wt_path = work_dir
            console.print("[bold green][OK][/bold green] Isolated worktree ready.")
        except Exception as e:
            console.print(f"[bold red]Worktree creation failed:[/bold red] {e}")
            sys.exit(1)

    venv_py_path: Optional[Path] = None
    if restore_env:
        lock_path = storage.run_dir / manifest.runtime.packages_lock
        envs_dir = qr_dir / "envs" / f"env_{run_id}"
        console.print(f"\n[cyan]Setting up restored virtual environment at:[/cyan] {envs_dir}")
        try:
            from qr.env import create_isolated_environment

            venv_py_path = create_isolated_environment(
                venv_dir=envs_dir,
                lock_path=lock_path,
                python_version=manifest.runtime.python_version,
                recreate=recreate_env,
            )
            console.print("[bold green][OK][/bold green] Restored virtual environment ready.")
        except Exception as e:
            console.print(f"[bold red]Environment restoration failed:[/bold red] {e}")
            sys.exit(1)

    console.print("\n[bold green]Preflight passed.[/bold green] Spawning rerun process...")

    # Invoke run with --parent run_id and restored venv python
    ctx = click.get_current_context()
    try:
        ctx.invoke(
            run,
            command=tuple(manifest.command),
            tag=tuple(manifest.tags),
            parent=run_id,
            custom_cwd=str(work_dir),
            venv_python=str(venv_py_path) if venv_py_path else None,
        )
    finally:
        if isolated_wt_path and isolated_wt_path.exists():
            console.print(f"[dim]Cleaning up isolated worktree at {isolated_wt_path}...[/dim]")
            cleanup_isolated_worktree(project_root, isolated_wt_path)


@main.command()
@click.option("--fix", is_flag=True, default=False, help="Auto-repair orphaned or unindexed runs")
def doctor(fix: bool):
    """Diagnose repository health, detect orphaned/interrupted runs, and sync SQLite cache."""
    from rich.table import Table
    from qr.storage.index import RunIndex
    from qr.storage.local import RunStorage
    from qr.subprocess_runner import is_pid_alive

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found. Run 'qr init' first.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    runs = RunStorage.list_all_runs(qr_dir)
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    table = Table(title="[bold cyan]QR Health & Integrity Report[/bold cyan]", border_style="dim")
    table.add_column("Category", style="bold white")
    table.add_column("Status")
    table.add_column("Details")

    # 1. Check Project Config
    proj_file = qr_dir / "project.json"
    if proj_file.is_file():
        table.add_row("Project Config", "[green][OK][/green]", str(proj_file))
    else:
        table.add_row("Project Config", "[red][MISSING][/red]", "project.json missing")

    # 2. Check for orphaned runs (check ALL candidate PIDs so live runs are never corrupted)
    orphaned_runs = []
    live_running_count = 0
    for r in runs:
        if r.status == "running":
            candidate_pids: List[int] = []
            for cand in (r.pid, r.runtime.pid if r.runtime else None):
                if cand and int(cand) not in candidate_pids:
                    candidate_pids.append(int(cand))
            pid_file = qr_dir / "runs" / r.run_id / "run.pid"
            if pid_file.is_file():
                try:
                    pf_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    if pf_pid not in candidate_pids:
                        candidate_pids.append(pf_pid)
                except Exception:
                    pass
            if any(is_pid_alive(p) for p in candidate_pids):
                live_running_count += 1
            else:
                orphaned_runs.append(r)

    if orphaned_runs:
        st_color = "[yellow]REPAIRED[/yellow]" if fix else "[red][ORPHANED][/red]"
        table.add_row(
            "Active Runs",
            st_color,
            f"Found {len(orphaned_runs)} run(s) stuck in 'running' status",
        )
        if fix:
            for r in orphaned_runs:
                r.status = "interrupted"
                finished_dt = datetime.now(timezone.utc)
                r.timestamps.finished_at = finished_dt.isoformat()
                if r.duration_seconds is None and r.timestamps and r.timestamps.started_at:
                    try:
                        started_dt = datetime.fromisoformat(r.timestamps.started_at.replace("Z", "+00:00"))
                        if started_dt.tzinfo is None:
                            started_dt = started_dt.replace(tzinfo=timezone.utc)
                        r.duration_seconds = max(0.0, round((finished_dt - started_dt).total_seconds(), 4))
                    except Exception:
                        pass
                storage = RunStorage(qr_dir, r.run_id)
                storage.save_manifest(r)
                index.upsert_run(r)
    else:
        ok_msg = (
            f"All recorded runs properly finalized ({live_running_count} active)"
            if live_running_count
            else "All recorded runs properly finalized"
        )
        table.add_row("Active Runs", "[green][OK][/green]", ok_msg)

    # 3. Check SQLite Index consistency (strictly read-only count without auto_reconcile or 1000 cap)
    indexed_count = index.count_runs()
    if indexed_count != len(runs):
        table.add_row(
            "SQLite Index",
            "[yellow]REBUILT[/yellow]" if fix else "[yellow]OUT OF SYNC[/yellow]",
            f"Index has {indexed_count} rows, but filesystem has {len(runs)} manifests",
        )
        if fix:
            index.rebuild_from_manifests(runs)
    else:
        table.add_row("SQLite Index", "[green][OK][/green]", f"{len(runs)} runs indexed accurately")

    # 4. Check Restorability Scores
    missing_scores = [r for r in runs if r.restorability_score is None]
    if missing_scores:
        st_color = "[yellow]BACKFILLED[/yellow]" if fix else "[yellow]UNSCORED[/yellow]"
        table.add_row(
            "Restorability Scores",
            st_color,
            f"{len(missing_scores)} run(s) missing restorability scores",
        )
        if fix:
            from qr.scoring import calculate_restorability_score
            for r in missing_scores:
                storage = RunStorage(qr_dir, r.run_id)
                report = calculate_restorability_score(r, storage.run_dir)
                r.restorability_score = report.score
                r.restorability_status = report.status
                storage.save_manifest(r)
                index.upsert_run(r)
    else:
        table.add_row("Restorability Scores", "[green][OK][/green]", "All runs scored")

    # 5. Check for Swallowed Fatal Errors (Completed runs with fatal CUDA/OOM logs)
    from qr.error_detector import analyze_run_integrity, load_ignore_patterns

    ignore_patterns = load_ignore_patterns(qr_dir)
    swallowed_error_runs = []
    for r in runs:
        if r.status == "completed" and r.exit_code == 0:
            storage = RunStorage(qr_dir, r.run_id)
            preserved_tel_diags = [d for d in (r.diagnostics or []) if d.source == "telemetry.jsonl"]
            diags = analyze_run_integrity(
                exit_code=r.exit_code,
                stderr_path=storage.stderr_path,
                stdout_path=storage.stdout_path,
                metrics_path=storage.metrics_path,
                artifacts_path=storage.artifacts_path,
                manifest_cwd=Path(r.cwd) if r.cwd else None,
                live_diagnostics=None,
                telemetry_diagnostics=preserved_tel_diags,
                ignore_patterns=ignore_patterns,
            )
            fatal_list = [d for d in diags if d.severity == "fatal"]
            # Respect prior live cross-stream classification of a handled traceback (B6):
            # if live inspection already downgraded it to `caught_traceback` and disk fallback only
            # sees generic `uncaught_traceback` (no concrete CUDA/OOM/NCCL/fatal rule), keep completed.
            had_live_caught_tb = any(d.category == "caught_traceback" for d in (r.diagnostics or []))
            if had_live_caught_tb and fatal_list and all(d.category == "uncaught_traceback" for d in fatal_list):
                fatal_list = []
            if fatal_list:
                swallowed_error_runs.append((r, diags, fatal_list[0]))

    if swallowed_error_runs:
        st_color = "[yellow]REPAIRED[/yellow]" if fix else "[red][FATAL LOGS][/red]"
        table.add_row(
            "Execution Integrity",
            st_color,
            f"Found {len(swallowed_error_runs)} run(s) marked completed with fatal CUDA/OOM errors",
        )
        if fix:
            from qr.scoring import calculate_restorability_score
            for r, diags, primary_fatal in swallowed_error_runs:
                r.status = "failed"
                r.diagnostics = diags
                r.error_reason = primary_fatal.summary
                storage = RunStorage(qr_dir, r.run_id)
                try:
                    report = calculate_restorability_score(r, storage.run_dir)
                    r.restorability_score = report.score
                    r.restorability_status = report.status
                except Exception:
                    pass
                storage.save_manifest(r)
                index.upsert_run(r)
    else:
        table.add_row("Execution Integrity", "[green][OK][/green]", "Zero swallowed CUDA/OOM errors in completed runs")

    console.print(table)
    if not fix and (orphaned_runs or indexed_count != len(runs) or missing_scores or swallowed_error_runs):
        console.print("\n[yellow]Run [bold]qr doctor --fix[/bold] to auto-repair these issues.[/yellow]")


@main.command(name="sync")
@click.option(
    "--from",
    "--source",
    "source_path",
    default=None,
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    help="Copy and merge runs from an external .qr/runs directory.",
)
@click.option(
    "--prune/--no-prune",
    default=True,
    help="Remove database records for runs deleted from disk (default: True).",
)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress detailed summary output.",
)
def sync_cmd(source_path: Optional[Path], prune: bool, quiet: bool):
    """Synchronize SQLite index cache with experiment runs on disk (.qr/runs)."""
    from rich.table import Table
    from qr.storage.index import RunIndex, copy_runs_from_source

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found. Run 'qr init' first.[/yellow]")
        sys.exit(1)

    qr_dir = get_qr_dir(project_root)
    db_path = qr_dir / "index.sqlite"
    index = RunIndex(db_path)

    copied_ids: List[str] = []
    if source_path:
        copied_ids = copy_runs_from_source(source_path, qr_dir)
        if not quiet and copied_ids:
            console.print(f"[bold cyan]Imported {len(copied_ids)} run(s) from external source:[/bold cyan] {source_path}")

    report = index.sync_with_filesystem(qr_dir, prune=prune)

    if not quiet:
        table = Table(title="[bold cyan]Runprint Cache Synchronization[/bold cyan]", border_style="dim")
        table.add_column("Category", style="bold white")
        table.add_column("Count", justify="right")
        table.add_column("Details", style="dim")

        table.add_row("Scanned on Disk", str(report.scanned_disk), f"Manifests in {qr_dir / 'runs'}")
        table.add_row("Already Indexed", str(report.already_indexed), "Up to date in index.sqlite")

        if copied_ids:
            table.add_row("Imported (--from)", f"[cyan]{len(copied_ids)}[/cyan]", ", ".join(copied_ids[:5]) + ("..." if len(copied_ids) > 5 else ""))

        if report.added:
            table.add_row("Newly Indexed", f"[green]+{len(report.added)}[/green]", ", ".join(report.added[:5]) + ("..." if len(report.added) > 5 else ""))
        else:
            table.add_row("Newly Indexed", "[dim]0[/dim]", "No new runs discovered")

        if report.updated:
            table.add_row("Updated Metadata", f"[yellow]{len(report.updated)}[/yellow]", ", ".join(report.updated[:5]) + ("..." if len(report.updated) > 5 else ""))

        if report.scored:
            table.add_row("Scores Backfilled", f"[cyan]{report.scored}[/cyan]", "Restorability scores computed")

        if report.pruned:
            table.add_row("Pruned (Deleted)", f"[red]-{len(report.pruned)}[/red]", ", ".join(report.pruned[:5]) + ("..." if len(report.pruned) > 5 else ""))

        console.print(table)

        if report.total_changes == 0 and not copied_ids:
            console.print("[dim green]All runs are already synchronized. Database is up to date.[/dim green]")
        else:
            console.print(f"[bold green]Sync complete: {report.scanned_disk} run(s) now indexed accurately.[/bold green]")


@main.command()
@click.argument("run_id_1")
@click.argument("run_id_2")
@click.option("--json", "json_output", is_flag=True, help="Output a machine-readable run comparison.")
def diff(run_id_1: str, run_id_2: str, json_output: bool = False):
    """Compare configuration, source, metrics, and outcomes between two runs."""
    if json_output:
        from qr.cli_reports import compare_runs, load_report_run, write_report

        baseline = load_report_run(run_id_1)
        current = load_report_run(run_id_2)
        write_report(compare_runs(baseline, current))
        return

    from rich.table import Table
    from qr.storage.local import RunStorage, resolve_run_id

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    run_id_1 = resolve_run_id(qr_dir, run_id_1)
    run_id_2 = resolve_run_id(qr_dir, run_id_2)
    storage1 = RunStorage(qr_dir, run_id_1)
    storage2 = RunStorage(qr_dir, run_id_2)

    try:
        m1 = storage1.load_manifest()
    except FileNotFoundError:
        console.print(f"[bold red]Error:[/bold red] Run '{run_id_1}' not found.")
        return

    try:
        m2 = storage2.load_manifest()
    except FileNotFoundError:
        console.print(f"[bold red]Error:[/bold red] Run '{run_id_2}' not found.")
        return

    table = Table(title=f"[bold cyan]Run Comparison: {run_id_1} vs {run_id_2}[/bold cyan]", border_style="dim")
    table.add_column("Property", style="bold white")
    table.add_column(run_id_1, style="cyan")
    table.add_column(run_id_2, style="cyan")

    # Status & Timing
    table.add_row(
        "Status",
        f"[{'green' if m1.status == 'completed' else 'red'}]{m1.status}[/] (exit={m1.exit_code})",
        f"[{'green' if m2.status == 'completed' else 'red'}]{m2.status}[/] (exit={m2.exit_code})",
    )
    table.add_row("Started", format_timestamp(m1.timestamps.started_at), format_timestamp(m2.timestamps.started_at))
    table.add_row("Ended", format_timestamp(m1.timestamps.finished_at), format_timestamp(m2.timestamps.finished_at))
    table.add_row("Duration", format_duration(m1.duration_seconds), format_duration(m2.duration_seconds))
    table.add_row("Tags", ", ".join(m1.tags) or "-", ", ".join(m2.tags) or "-")
    table.add_row("Command", " ".join(m1.command), " ".join(m2.command))

    # Git
    c1 = (m1.git.commit[:7] if m1.git and m1.git.commit else "-") + (" (dirty)" if m1.git and m1.git.dirty else "")
    c2 = (m2.git.commit[:7] if m2.git and m2.git.commit else "-") + (" (dirty)" if m2.git and m2.git.dirty else "")
    table.add_row("Git Commit", c1, c2)

    # Runtime & Hardware
    table.add_row("Python", m1.runtime.python_version, m2.runtime.python_version)
    table.add_row("OS", m1.runtime.os, m2.runtime.os)
    g1 = ", ".join(m1.hardware.gpu) if m1.hardware.gpu else "None"
    g2 = ", ".join(m2.hardware.gpu) if m2.hardware.gpu else "None"
    table.add_row("GPU", g1, g2)

    # Compare CLI parameters if present
    all_params = sorted(set(list(m1.inputs.parameters.keys()) + list(m2.inputs.parameters.keys())))
    for p in all_params:
        v1 = m1.inputs.parameters.get(p, "-")
        v2 = m2.inputs.parameters.get(p, "-")
        diff_str = ""
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            delta = v2 - v1
            sign = "+" if delta > 0 else ""
            diff_str = f" [dim]({sign}{delta})[/dim]"
        table.add_row(f"Param: --{p}", str(v1), f"{v2}{diff_str}")

    # Compare latest metrics
    from qr.cli_reports import latest_metrics

    met1 = latest_metrics(storage1.metrics_path)
    met2 = latest_metrics(storage2.metrics_path)
    all_keys = sorted(set(list(met1.keys()) + list(met2.keys())))

    for k in all_keys:
        if k == "timestamp":
            continue
        v1 = met1.get(k, "-")
        v2 = met2.get(k, "-")
        diff_str = ""
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            delta = v2 - v1
            sign = "+" if delta > 0 else ""
            diff_str = f" [dim]({sign}{delta:.4f})[/dim]"
        table.add_row(f"Metric: {k}", str(v1), f"{v2}{diff_str}")

    console.print(table)


@main.group(name="env")
def env_group():
    """Manage and inspect experiment execution environments."""
    pass


@env_group.command(name="diff")
@click.argument("run_id")
def env_diff_cmd(run_id: str):
    """Compare recorded packages of a run against the current Python environment."""
    from rich.table import Table
    from qr.storage.local import RunStorage, resolve_run_id

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    run_id = resolve_run_id(qr_dir, run_id)
    storage = RunStorage(qr_dir, run_id)
    try:
        manifest = storage.load_manifest()
    except FileNotFoundError:
        console.print(f"[bold red]Error:[/bold red] Run '{run_id}' not found.")
        return

    if not manifest.runtime.packages_lock:
        console.print(f"[bold yellow]Warning:[/bold yellow] Run '{run_id}' has no recorded package lockfile.")
        return

    lock_path = storage.run_dir / manifest.runtime.packages_lock
    if not lock_path.exists():
        console.print(f"[bold red]Error:[/bold red] Lockfile '{lock_path}' not found on disk.")
        return

    from qr.env import diff_environments

    content = lock_path.read_text(encoding="utf-8", errors="replace")
    report = diff_environments(content, recorded_python=manifest.runtime.python_version)

    console.print(f"\n[bold cyan]Environment Drift Analysis -- {run_id}[/bold cyan]")
    py_st = (
        "[green]MATCH[/green]"
        if report.python_match
        else f"[bold red]MISMATCH[/bold red] (Run: {report.recorded_python} vs Current: {report.current_python})"
    )
    console.print(f"  Python Version: {py_st}")

    table = Table(title=f"Package Comparison ({run_id} vs Current Env)", border_style="dim")
    table.add_column("Package", style="bold white")
    table.add_column("Recorded Version", style="cyan")
    table.add_column("Current Version", style="magenta")
    table.add_column("Status", justify="center")

    # Mismatched packages
    for pkg, (rec_ver, cur_ver) in sorted(report.version_mismatches.items()):
        table.add_row(pkg, rec_ver, cur_ver, "[bold yellow]VERSION DRIFT[/bold yellow]")

    # Missing packages
    for pkg, rec_ver in sorted(report.missing_packages.items()):
        table.add_row(pkg, rec_ver, "[dim]<not installed>[/dim]", "[bold red]MISSING[/bold red]")

    # Extra packages (show up to 15)
    extra_items = list(report.extra_packages.items())
    for pkg, cur_ver in sorted(extra_items[:15]):
        table.add_row(pkg, "[dim]<not in run>[/dim]", cur_ver, "[dim cyan]EXTRA[/dim cyan]")
    if len(extra_items) > 15:
        table.add_row("...", "...", "...", f"[dim]... and {len(extra_items) - 15} more extras[/dim]")

    console.print(table)
    summary_parts = []
    summary_parts.append(f"[green]{len(report.matching_packages)} matching[/green]")
    if report.version_mismatches:
        summary_parts.append(f"[bold yellow]{len(report.version_mismatches)} drifted[/bold yellow]")
    if report.missing_packages:
        summary_parts.append(f"[bold red]{len(report.missing_packages)} missing[/bold red]")
    if report.extra_packages:
        summary_parts.append(f"[dim]{len(report.extra_packages)} extra in current[/dim]")

    console.print(f"\nSummary: {', '.join(summary_parts)}")
    if report.has_drift:
        console.print("[yellow][!] Environment drift detected. To rerun anyway, use: qr rerun <run_id> --allow-env-mismatch[/yellow]")
    else:
        console.print("[green][OK] Environment matches recorded run perfectly.[/green]")


@env_group.command(name="list")
def env_list_cmd():
    """List all cached virtual environments managed by qr."""
    from rich.table import Table

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    from qr.env import list_cached_envs

    cached = list_cached_envs(qr_dir)
    if not cached:
        console.print("[dim]No cached virtual environments found in .qr/envs/.[/dim]")
        return

    table = Table(title="Cached Virtual Environments", border_style="dim")
    table.add_column("Run ID", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Created", style="dim")
    table.add_column("Path", style="dim")

    total_mb = 0.0
    for env in cached:
        status = "[green]VALID[/green]" if env["valid"] else "[bold red]INVALID[/bold red]"
        table.add_row(
            env["run_id"],
            status,
            f"{env['size_mb']:.1f}",
            env["created_at"],
            env["path"],
        )
        total_mb += env["size_mb"]

    console.print(table)
    console.print(f"\n[dim]Total cached environments: {len(cached)} ({total_mb:.1f} MB)[/dim]")
    console.print("[dim]Use 'qr env clean --all' to reclaim disk space.[/dim]")


@env_group.command(name="clean")
@click.option("--run-id", default=None, help="Specific run ID environment to remove.")
@click.option("--all", "clean_all", is_flag=True, help="Remove all cached virtual environments.")
def env_clean_cmd(run_id: Optional[str], clean_all: bool):
    """Clean cached virtual environments created for reruns."""
    from qr.storage.local import resolve_run_id

    console = _get_console()
    if not run_id and not clean_all:
        console.print("[yellow]Specify either --run-id <run_id> or --all to clean environments.[/yellow]")
        return

    project_root = find_project_root()
    if not project_root:
        console.print("[yellow]No QR project found.[/yellow]")
        return

    qr_dir = get_qr_dir(project_root)
    from qr.env import clean_cached_envs

    if run_id:
        run_id = resolve_run_id(qr_dir, run_id)
    count = clean_cached_envs(qr_dir, run_id=run_id if not clean_all else None)
    if count == 0:
        console.print("[dim]No matching cached environments found to remove.[/dim]")
    else:
        console.print(f"[green][OK][/green] Removed {count} cached virtual environment(s).")


@main.command(name="ui")
@click.option("--port", default=8765, type=int, help="Port to bind the web server to (default: 8765).")
@click.option("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
@click.option("--no-browser", is_flag=True, default=False, help="Do not open browser automatically.")
@click.option("--workspace", "-w", is_flag=True, default=False, help="Force multi-project workspace hub mode.")
@click.option("--single", "-s", is_flag=True, default=False, help="Force single-project mode.")
def ui_cmd(port: int, host: str, no_browser: bool, workspace: bool, single: bool):
    """Launch the Runprint Interactive Web Dashboard (Reproducibility & Experiment Hub)."""
    import webbrowser
    from rich.panel import Panel
    from qr.project import (
        WorkspaceManager,
        find_workspace_child_projects,
        find_workspace_projects,
    )
    from qr.ui.server import create_server

    console = _get_console()

    is_workspace = False
    wm = None
    discovered_projects = []

    # 1. Scan for child projects inside subdirectories (e.g. C:\Users\nguye\Project contains MBVLF, medico, Runprint)
    child_projects = find_workspace_child_projects(Path.cwd(), max_depth=2)

    if single:
        is_workspace = False
    elif workspace or len(child_projects) >= 1:
        discovered_projects = find_workspace_projects(Path.cwd(), max_depth=2)
        if discovered_projects:
            is_workspace = True
            project_root = Path.cwd()
            wm = WorkspaceManager(project_root, projects=discovered_projects)
            qr_dir = None

    if not is_workspace:
        project_root = find_project_root()
        if not project_root:
            # Fallback: Initialize single project at current working directory
            project_root = Path.cwd()
            init_project(project_root)
        qr_dir = get_qr_dir(project_root)

    server = create_server(
        host=host,
        port=port,
        project_root=project_root,
        qr_dir=qr_dir,
        workspace_manager=wm,
        is_workspace=is_workspace,
    )
    actual_port = getattr(server, "server_port", port)
    url = f"http://{host}:{actual_port}"

    if actual_port != port:
        console.print(f"[bold yellow][!] Port {port} was in use. Runprint Hub automatically bound to: {url}[/bold yellow]")

    console.print()
    if is_workspace:
        proj_lines = "\n".join(f"  • [bold cyan]{p['name']}[/bold cyan] ([dim]{p['root_path']}[/dim])" for p in discovered_projects[:8])
        if len(discovered_projects) > 8:
            proj_lines += f"\n  • [dim]... and {len(discovered_projects) - 8} more projects[/dim]"

        panel_content = (
            f"[bold cyan]Runprint Workspace Hub[/bold cyan] is live at: [bold underline green]{url}[/bold underline green]\n\n"
            f"[bold white]Mode:[/bold white] [green]Multi-Project Workspace[/green]\n"
            f"[dim]Workspace Root: {project_root}[/dim]\n\n"
            f"[bold]Discovered Projects ({len(discovered_projects)}):[/bold]\n"
            f"{proj_lines}\n\n"
            f"[yellow]Press Ctrl+C to stop the server.[/yellow]"
        )
        title_str = "[bold green]🌐 Multi-Project Research Workspace Hub[/bold green]"
    else:
        panel_content = (
            f"[bold cyan]Runprint Hub[/bold cyan] is live at: [bold underline green]{url}[/bold underline green]\n"
            f"[dim]Project Root: {project_root}[/dim]\n"
            f"[dim]QR Directory: {qr_dir}[/dim]\n"
            f"[yellow]Press Ctrl+C to stop the server.[/yellow]"
        )
        title_str = "[bold green]Experiment & Reproducibility Hub[/bold green]"

    console.print(
        Panel.fit(
            panel_content,
            title=title_str,
            border_style="cyan",
        )
    )
    console.print()

    if not no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping Runprint Hub web server...[/dim]")
        server.shutdown()
        server.server_close()
        console.print("[green][OK] Runprint Hub stopped.[/green]")


@main.command()
@click.argument("run_id")
@click.option("--branch", default=None, help="Target Git branch name (default: reproduce/<run_id>)")
@click.option("--force", is_flag=True, default=False, help="Bypass dirty workspace safety check")
def fork(run_id: str, branch: Optional[str], force: bool):
    """Fork a historical run into the workspace (Code Time-Machine)."""
    from rich import box
    from rich.table import Table
    from qr.storage.local import RunStorage, resolve_run_id
    from qr.time_machine import fork_run_to_workspace

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[bold red]Error:[/bold red] Not inside a QR project directory.")
        sys.exit(1)

    qr_dir = get_qr_dir(project_root)
    resolved_id = resolve_run_id(qr_dir, run_id)
    storage = RunStorage(qr_dir, resolved_id)

    if not storage.manifest_path.exists():
        console.print(f"[bold red]Error:[/bold red] Run [bold]{resolved_id}[/bold] not found in {qr_dir}.")
        sys.exit(1)

    manifest = storage.load_manifest()
    result = fork_run_to_workspace(manifest, project_root, storage.run_dir, branch_name=branch, force=force)

    if not result["success"]:
        console.print(f"[bold red][!] Fork Blocked:[/bold red] {result['message']}")
        if result.get("dirty_files"):
            for df in result["dirty_files"][:5]:
                console.print(f"  - {df}", style="yellow")
            if len(result["dirty_files"]) > 5:
                console.print(f"  ... and {len(result['dirty_files']) - 5} more", style="dim")
            console.print("[dim]Use '--force' if you wish to proceed and discard or merge changes.[/dim]")
        sys.exit(1)

    # Success Table
    table = Table(title=f"[bold green]⏱️ Code Time-Machine: Forked {resolved_id}[/bold green]", box=box.ROUNDED)
    table.add_column("Property", style="bold cyan")
    table.add_column("Details", style="bold white")

    table.add_row("Run ID", resolved_id)
    if result.get("branch"):
        table.add_row("Git Branch", f"[green]{result['branch']}[/green]")
    if result.get("commit"):
        table.add_row("Base Commit", f"[dim]{result['commit']}[/dim]")
    if result.get("fallback_restored"):
        table.add_row("Restoration Mode", "[yellow]Minimal Code Snapshot (Non-Git Fallback)[/yellow]")

    patched = result.get("patched_files", [])
    if patched:
        table.add_row("Patched / Restored Files", f"[green]{len(patched)} file(s)[/green] ({', '.join(patched[:3])}{'...' if len(patched) > 3 else ''})")

    if result.get("suggested_command"):
        table.add_row("Original Command", f"[bold yellow]qr run -- {result['suggested_command']}[/bold yellow]")

    console.print()
    console.print(table)
    console.print(f"\n[green]✓[/green] [bold]{result['message']}[/bold]")
    if result.get("suggested_command"):
        console.print(f"[dim]To reproduce this run directly, execute:[/dim]")
        console.print(f"  [bold yellow]qr run -- {result['suggested_command']}[/bold yellow]\n")


@main.command(name="pack")
@click.argument("run_id")
@click.option("-o", "--output", default=None, help="Output ZIP file path (default: bundle_<run_id>.zip)")
def pack_cmd(run_id: str, output: Optional[str]):
    """Package a run into a standalone reproducibility bundle (.zip)."""
    from rich.panel import Panel
    from qr.bundle import create_reproducibility_bundle
    from qr.storage.local import RunStorage, resolve_run_id

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        console.print("[bold red]Error:[/bold red] Not inside a QR project directory.")
        sys.exit(1)

    qr_dir = get_qr_dir(project_root)
    resolved_id = resolve_run_id(qr_dir, run_id)
    storage = RunStorage(qr_dir, resolved_id)

    if not storage.manifest_path.exists():
        console.print(f"[bold red]Error:[/bold red] Run [bold]{resolved_id}[/bold] not found in {qr_dir}.")
        sys.exit(1)

    manifest = storage.load_manifest()
    out_zip = Path(output) if output else None

    console.print(f"[dim][*] Packaging standalone reproducibility bundle for {resolved_id}...[/dim]")
    bundle_path = create_reproducibility_bundle(manifest, project_root, storage.run_dir, output_zip_path=out_zip)
    file_size_kb = bundle_path.stat().st_size / 1024

    console.print()
    console.print(
        Panel.fit(
            f"[bold green]Reproducibility Bundle Created Successfully![/bold green]\n\n"
            f"[bold white]File:[/bold white] [cyan]{bundle_path}[/cyan] ({file_size_kb:.1f} KB)\n"
            f"[bold white]Target Run:[/bold white] [cyan]{resolved_id}[/cyan]\n\n"
            f"[dim]The recipient does NOT need Runprint installed. They can simply unzip and run:[/dim]\n"
            f"  • Windows: [bold yellow]run_reproduce.bat[/bold yellow]\n"
            f"  • Linux/macOS: [bold yellow]./run_reproduce.sh[/bold yellow]\n\n"
            f"[dim]Or import into another Runprint Hub with:[/dim]\n"
            f"  [bold white]qr unpack {bundle_path.name}[/bold white]",
            title="[bold green]📦 Standalone Capsule[/bold green]",
            border_style="green",
        )
    )


@main.command(name="bundle", hidden=True)
@click.argument("run_id")
@click.option("-o", "--output", default=None, help="Output ZIP file path")
def bundle_cmd(run_id: str, output: Optional[str]):
    """Alias for 'qr pack'."""
    click.get_current_context().invoke(pack_cmd, run_id=run_id, output=output)


@main.command(name="unpack")
@click.argument("zip_path", type=click.Path(exists=True))
def unpack_cmd(zip_path: str):
    """Import a standalone reproducibility bundle (.zip) into the local Runprint Hub."""
    from rich.panel import Panel
    from qr.bundle import unpack_reproducibility_bundle

    console = _get_console()
    project_root = find_project_root()
    if not project_root:
        project_root = Path.cwd()
        init_project(project_root)
    qr_dir = get_qr_dir(project_root)

    zip_file = Path(zip_path).resolve()
    console.print(f"[dim][*] Importing reproducibility bundle from {zip_file.name}...[/dim]")

    try:
        imported_run_id = unpack_reproducibility_bundle(zip_file, qr_dir)
        console.print(
            Panel.fit(
                f"[bold green]Imported Run Successfully![/bold green]\n\n"
                f"[bold white]Run ID:[/bold white] [bold cyan]{imported_run_id}[/bold cyan]\n"
                f"[bold white]Destination:[/bold white] [dim]{qr_dir / 'runs' / imported_run_id}[/dim]\n\n"
                f"[dim]Inspect this run with:[/dim]\n"
                f"  [bold white]qr show {imported_run_id}[/bold white]\n"
                f"  [bold white]qr ui[/bold white]",
                title="[bold green]📥 Bundle Imported[/bold green]",
                border_style="green",
            )
        )
    except Exception as e:
        console.print(f"[bold red]Import failed:[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


