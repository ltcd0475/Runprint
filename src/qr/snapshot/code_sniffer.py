"""
Code Tree Dependency Sniffer
============================
Analyzes abstract syntax trees (AST) and execution contexts to extract the
Minimal Execution Footprint of a running script.
Captures only relevant local Python modules, helper packages, and configuration files,
excluding venvs, datasets, caches, and repository junk.
"""

from __future__ import annotations

import ast
from collections import deque
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Directory names strictly excluded from code dependency analysis
IGNORED_DIR_NAMES: Set[str] = {
    ".git",
    ".qr",
    ".venv",
    "venv",
    ".env",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".tox",
    ".eggs",
}

# Maximum single file size to include in code snapshot (10 MB)
MAX_CODE_FILE_SIZE_BYTES = 10 * 1024 * 1024

# Configuration and resource file extensions scanned
CONFIG_EXTENSIONS: Set[str] = {
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".cfg",
}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hex digest for a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class CodeTreeSniffer:
    """Discovers and packages the minimal code dependency tree for an execution."""

    def __init__(self, repo_root: Path, run_dir: Path):
        self.repo_root = repo_root.resolve()
        self.run_dir = run_dir.resolve()
        self.code_snapshot_dir = self.run_dir / "code_snapshot"
        self.code_manifest_path = self.run_dir / "code_manifest.json"

    def _is_path_in_repo(self, path: Path) -> bool:
        """Check if path is strictly inside the repo_root."""
        try:
            path.resolve().relative_to(self.repo_root)
            return True
        except ValueError:
            return False

    def _is_ignored_path(self, path: Path) -> bool:
        """Check if any parent folder in the relative path is in IGNORED_DIR_NAMES."""
        try:
            rel = path.resolve().relative_to(self.repo_root)
            parts = rel.parts
            return any(part in IGNORED_DIR_NAMES for part in parts)
        except ValueError:
            return True

    def _resolve_module_to_file(
        self,
        module_name: Optional[str],
        imported_symbols: List[str],
        current_file_dir: Path,
        level: int = 0,
    ) -> List[Path]:
        """
        Given an import statement, resolve whether it corresponds to one or more local
        Python files in repo_root.
        """
        matched_files: List[Path] = []

        # Determine base directory to resolve from
        if level > 0:
            # Relative import: level 1 = current_file_dir, level 2 = current_file_dir.parent, etc.
            base_dir = current_file_dir
            for _ in range(level - 1):
                base_dir = base_dir.parent
        else:
            base_dir = self.repo_root

        mod_parts = module_name.split(".") if module_name else []

        # Candidate 1: base_dir / <module_path>.py
        if mod_parts:
            cand_file = base_dir.joinpath(*mod_parts).with_suffix(".py")
            if cand_file.is_file() and self._is_path_in_repo(cand_file) and not self._is_ignored_path(cand_file):
                matched_files.append(cand_file)

            # Candidate 2: base_dir / <module_path> / __init__.py
            cand_pkg = base_dir.joinpath(*mod_parts) / "__init__.py"
            if cand_pkg.is_file() and self._is_path_in_repo(cand_pkg) and not self._is_ignored_path(cand_pkg):
                matched_files.append(cand_pkg)

        # Candidate 3: imported symbols could be submodules inside package (e.g. from models import resnet)
        for sym in imported_symbols:
            if sym == "*":
                continue
            cand_sym_file = base_dir.joinpath(*(mod_parts + [sym])).with_suffix(".py")
            if cand_sym_file.is_file() and self._is_path_in_repo(cand_sym_file) and not self._is_ignored_path(cand_sym_file):
                matched_files.append(cand_sym_file)

            cand_sym_pkg = base_dir.joinpath(*(mod_parts + [sym])) / "__init__.py"
            if cand_sym_pkg.is_file() and self._is_path_in_repo(cand_sym_pkg) and not self._is_ignored_path(cand_sym_pkg):
                matched_files.append(cand_sym_pkg)

        # Also fallback: if level == 0, also check relative to current_file_dir (standard python script execution behaviour)
        if level == 0 and current_file_dir != self.repo_root:
            cand_local = self._resolve_module_to_file(module_name, imported_symbols, current_file_dir, level=1)
            for f in cand_local:
                if f not in matched_files:
                    matched_files.append(f)

        return matched_files

    def _extract_ast_dependencies(self, file_path: Path) -> Tuple[List[Path], Set[str]]:
        """Parse AST of a Python file and discover local file dependencies and external import names."""
        local_files: List[Path] = []
        external_names: Set[str] = set()

        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(content, filename=str(file_path))
        except (SyntaxError, UnicodeDecodeError, OSError):
            return local_files, external_names

        current_dir = file_path.parent

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    resolved = self._resolve_module_to_file(alias.name, [], current_dir, level=0)
                    if resolved:
                        local_files.extend(resolved)
                    else:
                        external_names.add(root_pkg)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module
                symbols = [a.name for a in node.names]
                resolved = self._resolve_module_to_file(mod, symbols, current_dir, level=node.level)
                if resolved:
                    local_files.extend(resolved)
                else:
                    if mod:
                        root_pkg = mod.split(".")[0]
                        external_names.add(root_pkg)

        return local_files, external_names

    def _discover_cli_configs(self, cmd_list: Optional[List[str]]) -> List[Path]:
        """Detect config files specified in command line arguments."""
        if not cmd_list:
            return []

        configs: List[Path] = []
        for i, arg in enumerate(cmd_list):
            # Check flag values like --config foo.yaml or -c foo.yaml
            cand_path: Optional[Path] = None
            if arg.startswith(("--config=", "-c=", "--cfg=")):
                val = arg.split("=", 1)[1]
                cand_path = Path(val)
            elif arg in ("--config", "-c", "--cfg") and i + 1 < len(cmd_list):
                cand_path = Path(cmd_list[i + 1])
            elif any(arg.endswith(ext) for ext in CONFIG_EXTENSIONS):
                cand_path = Path(arg)

            if cand_path:
                full_p = (self.repo_root / cand_path).resolve() if not cand_path.is_absolute() else cand_path.resolve()
                if (
                    full_p.is_file()
                    and self._is_path_in_repo(full_p)
                    and not self._is_ignored_path(full_p)
                    and full_p.stat().st_size <= MAX_CODE_FILE_SIZE_BYTES
                ):
                    configs.append(full_p)

        return configs

    def sniff_and_package(
        self,
        entrypoint: Optional[str],
        cmd_list: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze code tree starting from entrypoint, copy minimal footprint to code_snapshot/,
        and write code_manifest.json.
        """
        if not entrypoint:
            return None

        entry_path = Path(entrypoint)
        if not entry_path.is_absolute():
            entry_path = (self.repo_root / entrypoint).resolve()
        else:
            entry_path = entry_path.resolve()

        if not entry_path.is_file():
            return None

        if self._is_ignored_path(entry_path):
            return None

        # Discovered files set (relative string paths normalized with forward slashes)
        discovered_files: Set[Path] = {entry_path}
        queue: deque[Path] = deque([entry_path])
        visited: Set[Path] = set()
        all_external_imports: Set[str] = set()

        # Recursive AST search
        while queue:
            curr = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)

            if curr.suffix.lower() == ".py":
                deps, exts = self._extract_ast_dependencies(curr)
                all_external_imports.update(exts)
                for dep in deps:
                    dep_resolved = dep.resolve()
                    if dep_resolved not in discovered_files:
                        discovered_files.add(dep_resolved)
                        queue.append(dep_resolved)

                    # Also if it's in a package directory, make sure __init__.py is included
                    init_py = dep_resolved.parent / "__init__.py"
                    if init_py.is_file() and init_py.resolve() not in discovered_files and not self._is_ignored_path(init_py):
                        discovered_files.add(init_py.resolve())

        # Include CLI detected configs
        for cfg in self._discover_cli_configs(cmd_list):
            discovered_files.add(cfg.resolve())

        # Clean destination directory
        self.code_snapshot_dir.mkdir(parents=True, exist_ok=True)

        manifest_files: List[Dict[str, Any]] = []
        total_bytes = 0

        # Copy files preserving relative structure
        for fpath in sorted(discovered_files):
            try:
                rel_path = fpath.relative_to(self.repo_root)
            except ValueError:
                continue

            target_file = self.code_snapshot_dir / rel_path
            target_file.parent.mkdir(parents=True, exist_ok=True)

            try:
                raw_bytes = fpath.read_bytes()
                target_file.write_bytes(raw_bytes)
                file_size = len(raw_bytes)
                sha256 = hashlib.sha256(raw_bytes).hexdigest()
                total_bytes += file_size

                manifest_files.append(
                    {
                        "path": str(rel_path).replace("\\", "/"),
                        "size": file_size,
                        "sha256": sha256,
                    }
                )
            except Exception:
                pass

        try:
            entrypoint_rel = str(entry_path.relative_to(self.repo_root)).replace("\\", "/")
        except ValueError:
            entrypoint_rel = str(entry_path)

        code_manifest: Dict[str, Any] = {
            "entrypoint": entrypoint_rel,
            "total_files": len(manifest_files),
            "total_bytes": total_bytes,
            "files": manifest_files,
            "external_imports": sorted(all_external_imports),
        }

        # Write code_manifest.json
        self.code_manifest_path.write_text(
            json.dumps(code_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        return code_manifest
