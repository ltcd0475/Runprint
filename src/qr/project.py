"""
Project Discovery and Management
================================
Detects QR workspace root, initializes `.qr/` metadata, and manages project config.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

QR_DIR_NAME = ".qr"
PROJECT_FILE = "project.json"
RUNS_DIR_NAME = "runs"


def find_project_root(start_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Traverse upwards from start_dir to find the nearest directory containing `.qr/`
    or `.git/`. Returns None if not inside a recognized project.
    """
    current = (start_dir or Path.cwd()).resolve()
    for parent in [current, *current.parents]:
        if (parent / QR_DIR_NAME).is_dir():
            return parent
        if (parent / ".git").exists():
            # If inside a git repo, worktree, or submodule without .qr/, it's a candidate root
            return parent
    return None


def get_qr_dir(repo_root: Optional[Path] = None) -> Path:
    """Get the `.qr` directory path for the given or detected project root."""
    root = repo_root or find_project_root()
    if root is None:
        raise FileNotFoundError(
            "Not inside a QR project. Run 'qr init' first to initialize this directory."
        )
    return root / QR_DIR_NAME


def is_project_initialized(root_path: Path) -> bool:
    """Check if .qr/ exists and has project.json."""
    return (root_path / QR_DIR_NAME / PROJECT_FILE).is_file()


def init_project(root_path: Path, project_name: Optional[str] = None) -> Path:
    """
    Initialize a new QR project in root_path.
    Creates:
      .qr/
      .qr/project.json
      .qr/runs/
    """
    qr_dir = root_path / QR_DIR_NAME
    runs_dir = qr_dir / RUNS_DIR_NAME

    qr_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    project_file = qr_dir / PROJECT_FILE
    name = project_name or root_path.resolve().name

    if not project_file.exists():
        metadata: Dict[str, Any] = {
            "schema_version": "0.1",
            "project_id": f"proj_{uuid.uuid4().hex[:12]}",
            "project_name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "root_path": str(root_path.resolve()),
        }
        project_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return qr_dir


def load_project_metadata(root_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load metadata from .qr/project.json."""
    qr_dir = get_qr_dir(root_path)
    proj_file = qr_dir / PROJECT_FILE
    if not proj_file.exists():
        raise FileNotFoundError(f"Project metadata not found at {proj_file}")
    return json.loads(proj_file.read_text(encoding="utf-8"))


EXCLUDED_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    ".env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".tox",
    ".idea",
    ".vscode",
}


def _inspect_project_dir(proj_dir: Path) -> Optional[Dict[str, Any]]:
    """Helper to inspect a directory containing .qr/ and extract project info."""
    qr_dir = proj_dir / QR_DIR_NAME
    if not qr_dir.is_dir():
        return None

    project_file = qr_dir / PROJECT_FILE
    proj_id = f"proj_{proj_dir.name}"
    proj_name = proj_dir.name
    created_at = None

    GENERIC_PROJECT_NAMES = {"working", "content", "root", "home", "code"}
    if project_file.is_file():
        try:
            meta = json.loads(project_file.read_text(encoding="utf-8"))
            proj_id = meta.get("project_id", proj_id)
            saved_name = meta.get("project_name")
            if saved_name and saved_name.lower() not in GENERIC_PROJECT_NAMES:
                proj_name = saved_name
            else:
                proj_name = proj_dir.name
            created_at = meta.get("created_at")
        except Exception:
            pass

    # Count runs and find last active timestamp
    runs_dir = qr_dir / RUNS_DIR_NAME
    runs_count = 0
    last_active = created_at

    if runs_dir.is_dir():
        try:
            run_entries = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
            runs_count = len(run_entries)
            if run_entries:
                # Find latest mtime among manifests
                latest_mtime = max((d / "manifest.json").stat().st_mtime for d in run_entries)
                last_active = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat()
        except Exception:
            pass

    return {
        "id": proj_id,
        "name": proj_name,
        "root_path": str(proj_dir.resolve()),
        "qr_dir": str(qr_dir.resolve()),
        "runs_count": runs_count,
        "last_active": last_active,
    }


def find_workspace_child_projects(start_dir: Optional[Path] = None, max_depth: int = 2) -> List[Dict[str, Any]]:
    """
    Scan subdirectories of start_dir (excluding start_dir itself) up to max_depth
    to find all valid QR projects.
    A valid QR project contains a `.qr/` directory.
    Excludes typical noise/cache directories like .git, node_modules, venv, .venv, etc.
    Returns a list of project metadata dicts sorted by name.
    """
    base = (start_dir or Path.cwd()).resolve()
    projects: List[Dict[str, Any]] = []
    seen_roots: Set[str] = set()

    def _scan(current_dir: Path, current_depth: int):
        if current_depth > max_depth:
            return

        try:
            subdirs = [p for p in current_dir.iterdir() if p.is_dir()]
        except (PermissionError, OSError):
            return

        for sub in subdirs:
            if sub.name in EXCLUDED_DIR_NAMES or sub.name == QR_DIR_NAME:
                continue

            info = _inspect_project_dir(sub)
            if info:
                if info["root_path"] not in seen_roots:
                    projects.append(info)
                    seen_roots.add(info["root_path"])
                # Do not descend further into a recognized project root
                continue

            # Recurse deeper if not a project root
            if current_depth < max_depth:
                _scan(sub, current_depth + 1)

    _scan(base, 1)
    projects.sort(key=lambda p: p["name"].lower())
    return projects


def find_workspace_projects(start_dir: Optional[Path] = None, max_depth: int = 2) -> List[Dict[str, Any]]:
    """
    Scan start_dir and its subdirectories up to max_depth to find all valid QR projects.
    If sub-projects exist inside subdirectories, start_dir is treated as a workspace container/hub:
      - If start_dir has its own recorded runs, it is included in the project list.
      - If start_dir has 0 runs and only contains sub-projects, it is omitted to avoid clutter.
    If no child projects exist, start_dir is included if it contains a `.qr/` directory.
    Returns a list of project metadata dicts sorted by name.
    """
    base = (start_dir or Path.cwd()).resolve()
    child_projects = find_workspace_child_projects(base, max_depth=max_depth)
    base_info = _inspect_project_dir(base)

    if child_projects:
        # Child projects exist!
        if base_info and base_info.get("runs_count", 0) > 0:
            projects = [base_info] + child_projects
        else:
            projects = child_projects
    elif base_info:
        projects = [base_info]
    else:
        projects = []

    projects.sort(key=lambda p: p["name"].lower())
    return projects


class WorkspaceManager:
    """Manages multi-project workspace state, cross-project aggregation, and run lookup."""

    def __init__(self, workspace_root: Path, projects: Optional[List[Dict[str, Any]]] = None):
        self.workspace_root = workspace_root.resolve()
        self._projects_list: List[Dict[str, Any]] = []
        if projects is not None:
            self._projects_list = projects
        else:
            self.refresh_projects()

    def refresh_projects(self, max_depth: int = 2) -> List[Dict[str, Any]]:
        """Rescan workspace for projects."""
        self._projects_list = find_workspace_projects(self.workspace_root, max_depth=max_depth)
        return self._projects_list

    @property
    def projects(self) -> List[Dict[str, Any]]:
        return self._projects_list

    def get_project(self, identifier: str) -> Optional[Dict[str, Any]]:
        """Find project by project_id, project_name, or root_path."""
        if not identifier:
            return None
        for p in self._projects_list:
            if p["id"] == identifier or p["name"] == identifier or str(p["root_path"]) == identifier:
                return p
        # Case insensitive name search
        for p in self._projects_list:
            if p["name"].lower() == identifier.lower():
                return p
        return None

    def find_project_for_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Locate which project owns a specific run ID."""
        for p in self._projects_list:
            p_qr = Path(p["qr_dir"])
            manifest_file = p_qr / RUNS_DIR_NAME / run_id / "manifest.json"
            if manifest_file.is_file():
                return p
            # Also check SQLite index if manifest file check misses
            db_file = p_qr / "index.sqlite"
            if db_file.is_file():
                try:
                    import sqlite3
                    with sqlite3.connect(str(db_file), timeout=1.0) as conn:
                        row = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
                        if row:
                            return p
                except Exception:
                    pass
        return None

