"""Machine-readable reports for the CLI. These reports only read saved runs."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import click

from qr.env import parse_freeze_text
from qr.error_detector import scan_file_for_fatal_errors
from qr.manifest import RunManifest
from qr.project import find_project_root, get_qr_dir
from qr.storage.local import RunStorage, resolve_run_id

SCHEMA_VERSION = 1
RunRecord = Tuple[RunStorage, RunManifest]


def load_report_run(query: str) -> RunRecord:
    project_root = find_project_root()
    if project_root is None:
        raise click.ClickException("No QR project found.")
    qr_dir = get_qr_dir(project_root)
    if not query or query in {".", ".."} or any(char in query for char in "/\\:"):
        raise click.ClickException("Expected a run ID or shorthand, not a path.")
    try:
        run_id = resolve_run_id(qr_dir, query)
        storage = RunStorage(qr_dir, run_id)
        storage.manifest_path.resolve().relative_to((qr_dir / "runs").resolve())
        return storage, storage.load_manifest()
    except FileNotFoundError:
        raise click.ClickException(f"Run '{query}' not found or shorthand is ambiguous.") from None
    except (OSError, RuntimeError, ValueError):
        raise click.ClickException(f"Cannot read the manifest for run '{query}'.") from None


def _json_values(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_values(item) for item in value]
    return value


def write_report(report: Dict[str, Any]) -> None:
    click.echo(json.dumps(_json_values(report), ensure_ascii=True, allow_nan=False))


def _saved_file(storage: RunStorage, relative_path: Optional[str]) -> Optional[Path]:
    if not relative_path or Path(relative_path).is_absolute():
        return None
    try:
        root = storage.run_dir.resolve()
        path = (root / relative_path).resolve()
        path.relative_to(root)
        return path if path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def inspect_run(storage: RunStorage, manifest: RunManifest) -> Dict[str, Any]:
    stdout = _saved_file(storage, manifest.stdout_file)
    stderr = _saved_file(storage, manifest.stderr_file)
    evidence = None
    if manifest.status == "failed":
        if manifest.diagnostics:
            fatal_list = [d for d in manifest.diagnostics if d.severity == "fatal"]
            anomaly_list = [d for d in manifest.diagnostics if d.severity == "anomaly"]
            primary = fatal_list[0] if fatal_list else (anomaly_list[0] if anomaly_list else manifest.diagnostics[0])
            resolved_src = _saved_file(storage, primary.source)
            evidence = {
                "category": primary.category,
                "summary": primary.summary,
                "path": str(resolved_src) if resolved_src is not None else primary.source,
                "line_hint": primary.line_number,
                "excerpt": (primary.matched_text or primary.summary)[:500],
            }
        else:
            for log in (stderr, stdout):
                match = scan_file_for_fatal_errors(log) if log else None
                if match:
                    evidence = {
                        "category": match.category,
                        "summary": match.summary,
                        "path": str(log),
                        "line_hint": match.line_number,
                        "excerpt": match.matched_text[:500],
                    }
                    break
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": manifest.run_id,
        "parent_run_id": manifest.parent_run_id,
        "status": manifest.status,
        "exit_code": manifest.exit_code,
        "command": manifest.command,
        "cwd": manifest.cwd,
        "timestamps": manifest.timestamps.model_dump(mode="json"),
        "parameters": manifest.inputs.parameters,
        "restorability_score": manifest.restorability_score,
        "restorability_status": manifest.restorability_status,
        "error_reason": manifest.error_reason,
        "error_evidence": evidence,
        "diagnostics": [d.model_dump(mode="json") for d in manifest.diagnostics],
        "telemetry_summary": (
            manifest.telemetry_summary.model_dump(mode="json")
            if manifest.telemetry_summary is not None
            else None
        ),
        "logs": {
            "stdout": str(stdout) if stdout else None,
            "stderr": str(stderr) if stderr else None,
        },
    }


def latest_metrics(path: Optional[Path]) -> Dict[str, Any]:
    if path is not None:
        try:
            with path.open(encoding="utf-8") as stream:
                lines = deque((line for line in stream if line.strip()), maxlen=1)
            if lines:
                record = json.loads(lines[0])
                if isinstance(record, dict):
                    return record
        except (OSError, ValueError):
            pass
    return {}


def _comparison(baseline: Any, current: Any) -> Dict[str, Any]:
    baseline, current = _json_values(baseline), _json_values(current)
    if baseline is None or current is None:
        status = "unknown"
    else:
        status = "unchanged" if baseline == current else "changed"
    return {"status": status, "baseline": baseline, "current": current}


def _compare_fields(baseline: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    return {key: _comparison(baseline.get(key), current.get(key)) for key in sorted(baseline.keys() | current.keys())}


def _packages(storage: RunStorage, manifest: RunManifest) -> Optional[Dict[str, str]]:
    path = _saved_file(storage, manifest.runtime.packages_lock)
    if path is not None:
        try:
            return parse_freeze_text(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            pass
    return None


def _compare_packages(baseline: RunRecord, current: RunRecord) -> Dict[str, Any]:
    before, after = _packages(*baseline), _packages(*current)
    if before is None or after is None:
        return {
            "status": "unknown",
            "missing": [side for side, packages in (("baseline", before), ("current", after)) if packages is None],
            "changes": {},
        }
    changes = {}
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if old != new:
            changes[name] = {
                "status": "added" if old is None else "removed" if new is None else "changed",
                "baseline": old,
                "current": new,
            }
    return {"status": "changed" if changes else "unchanged", "missing": [], "changes": changes}


def _dataset_fingerprints(manifest: RunManifest) -> Dict[Tuple[str, str], Optional[str]]:
    fingerprints: Dict[Tuple[str, str], Optional[str]] = {}
    for dataset in manifest.inputs.datasets:
        key = dataset.name, dataset.tag or ""
        fingerprint = dataset.sha256 or dataset.fingerprint
        if fingerprint:
            fingerprint = fingerprint.removeprefix("sha256:") or None
        if key in fingerprints and fingerprints[key] != fingerprint:
            fingerprint = None  # Multiple inputs under this name and split cannot be paired.
        fingerprints[key] = fingerprint
    return fingerprints


def compare_runs(baseline: RunRecord, current: RunRecord) -> Dict[str, Any]:
    old_storage, old = baseline
    new_storage, new = current
    old_data, new_data = _dataset_fingerprints(old), _dataset_fingerprints(new)
    old_metrics = latest_metrics(_saved_file(old_storage, old.metrics_file))
    new_metrics = latest_metrics(_saved_file(new_storage, new.metrics_file))
    for metrics in (old_metrics, new_metrics):
        for field in ("timestamp", "epoch", "step"):
            metrics.pop(field, None)

    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_run_id": old.run_id,
        "current_run_id": new.run_id,
        "run": {
            "status": _comparison(old.status, new.status),
            "exit_code": _comparison(old.exit_code, new.exit_code),
            "command": _comparison(old.command, new.command),
            "git_commit": _comparison(old.git.commit if old.git else None, new.git.commit if new.git else None),
            "git_dirty": _comparison(old.git.dirty if old.git else None, new.git.dirty if new.git else None),
            "python_version": _comparison(old.runtime.python_version, new.runtime.python_version),
            "os": _comparison(old.runtime.os, new.runtime.os),
            "gpu": _comparison(old.hardware.gpu, new.hardware.gpu),
        },
        "parameters": _compare_fields(old.inputs.parameters, new.inputs.parameters),
        "latest_metrics": _compare_fields(old_metrics, new_metrics),
        "packages": _compare_packages(baseline, current),
        "datasets": [
            {"name": name, "tag": tag or None, **_comparison(old_data.get((name, tag)), new_data.get((name, tag)))}
            for name, tag in sorted(old_data.keys() | new_data.keys())
        ],
    }
