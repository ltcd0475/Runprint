"""
Script & Parameter Inspection Engine
====================================
Statically analyzes Python scripts using the Python standard library AST module.
Discovers runnable scripts, extracts CLI parameters (argparse and click),
and merges current AST parameters with historical run configurations to handle
modified files cleanly.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def _ast_to_literal(node: Optional[ast.AST]) -> Any:
    """Safely convert an AST node to a Python literal value if possible."""
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except Exception:
        pass

    if isinstance(node, ast.Name):
        if node.id == "True":
            return True
        elif node.id == "False":
            return False
        elif node.id == "None":
            return None
        return node.id
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USys if hasattr(ast, "USys") else ast.USub):
        val = _ast_to_literal(node.operand)
        if isinstance(val, (int, float)):
            return -val
    elif isinstance(node, ast.Attribute):
        return node.attr
    return None


def _resolve_type_name(node: Optional[ast.AST]) -> str:
    """Extract a human-readable type string from an AST node."""
    if node is None:
        return "str"
    if isinstance(node, ast.Name):
        if node.id in ("int", "float", "str", "bool"):
            return node.id
        return node.id.lower()
    elif isinstance(node, ast.Attribute):
        return node.attr.lower()
    return "str"


def inspect_script_ast(script_path: Path) -> List[Dict[str, Any]]:
    """
    Parse the script using Python's AST to extract argument declarations
    from `argparse` (parser.add_argument) and `click` (@click.option/@click.argument).
    Runs completely static without executing any code.
    """
    if not script_path.is_file():
        return []

    try:
        source = script_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(script_path))
    except Exception:
        return []

    parameters: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()

    for node in ast.walk(tree):
        # 1. Parse argparse: parser.add_argument(...)
        if isinstance(node, ast.Call):
            is_add_arg = False
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                is_add_arg = True

            if is_add_arg:
                flags: List[str] = []
                for arg in node.args:
                    lit = _ast_to_literal(arg)
                    if isinstance(lit, str):
                        flags.append(lit)

                if not flags:
                    continue

                # Primary long flag or positional
                long_flags = [f for f in flags if f.startswith("--")]
                primary_flag = long_flags[0] if long_flags else flags[0]
                param_name = primary_flag.lstrip("-").replace("-", "_")

                if param_name in seen_names:
                    continue
                seen_names.add(param_name)

                kwargs: Dict[str, ast.AST] = {kw.arg: kw.value for kw in node.keywords if kw.arg}

                action = _ast_to_literal(kwargs.get("action"))
                type_node = kwargs.get("type")
                type_name = _resolve_type_name(type_node)
                default_val = _ast_to_literal(kwargs.get("default"))
                help_text = _ast_to_literal(kwargs.get("help")) or ""
                required = bool(_ast_to_literal(kwargs.get("required")))

                if action in ("store_true", "store_false"):
                    type_name = "bool"
                    if default_val is None:
                        default_val = False if action == "store_true" else True

                # Infer type from default if type was not explicitly set
                if type_name == "str" and default_val is not None:
                    if isinstance(default_val, bool):
                        type_name = "bool"
                    elif isinstance(default_val, int):
                        type_name = "int"
                    elif isinstance(default_val, float):
                        type_name = "float"

                parameters.append({
                    "name": param_name,
                    "flag": primary_flag,
                    "flags": flags,
                    "type": type_name,
                    "default": default_val,
                    "help": str(help_text),
                    "required": required,
                })

        # 2. Parse click: @click.option(...) or @click.command decorated functions
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if dec.func.attr in ("option", "argument"):
                        flags = []
                        for arg in dec.args:
                            lit = _ast_to_literal(arg)
                            if isinstance(lit, str):
                                flags.append(lit)

                        if not flags:
                            continue

                        long_flags = [f for f in flags if f.startswith("--")]
                        primary_flag = long_flags[0] if long_flags else flags[0]
                        param_name = primary_flag.lstrip("-").replace("-", "_")

                        if param_name in seen_names:
                            continue
                        seen_names.add(param_name)

                        kwargs = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                        default_val = _ast_to_literal(kwargs.get("default"))
                        help_text = _ast_to_literal(kwargs.get("help")) or ""
                        is_flag = bool(_ast_to_literal(kwargs.get("is_flag")))
                        type_node = kwargs.get("type")
                        type_name = "bool" if is_flag else _resolve_type_name(type_node)

                        if type_name == "str" and default_val is not None:
                            if isinstance(default_val, bool):
                                type_name = "bool"
                            elif isinstance(default_val, int):
                                type_name = "int"
                            elif isinstance(default_val, float):
                                type_name = "float"

                        parameters.append({
                            "name": param_name,
                            "flag": primary_flag,
                            "flags": flags,
                            "type": type_name,
                            "default": default_val,
                            "help": str(help_text),
                            "required": bool(_ast_to_literal(kwargs.get("required"))),
                        })

    return parameters


def _normalize_key(key: str) -> str:
    """Normalize flag or parameter name for matching (e.g. '--batch-size' -> 'batch_size')."""
    return key.lstrip("-").replace("-", "_").lower()


def merge_script_parameters(
    script_path: Path,
    base_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Statically inspect the current script on disk and merge its parameters
    with a historical run's parameters (base_params).

    Handles modified scripts seamlessly:
      - Matched parameters retain the customized historical value, with code default as reference.
      - New parameters in code are tagged as 'new_in_code' with the code's default value.
      - Parameters from history that were removed from the script are tagged as 'removed_in_code'.
    """
    current_params = inspect_script_ast(script_path)
    base_params = base_params or {}

    # Map normalized key -> (original_key, value)
    norm_base: Dict[str, Tuple[str, Any]] = {
        _normalize_key(k): (k, v) for k, v in base_params.items()
    }

    matched_keys: Set[str] = set()
    result: List[Dict[str, Any]] = []

    for p in current_params:
        norm_name = _normalize_key(p["name"])
        if norm_name in norm_base:
            orig_k, prev_val = norm_base[norm_name]
            matched_keys.add(norm_name)
            result.append({
                "name": p["name"],
                "flag": p["flag"],
                "type": p["type"],
                "value": prev_val,
                "code_default": p["default"],
                "help": p["help"],
                "required": p["required"],
                "status": "matched",
            })
        else:
            # Parameter was added to the code
            result.append({
                "name": p["name"],
                "flag": p["flag"],
                "type": p["type"],
                "value": p["default"],
                "code_default": p["default"],
                "help": p["help"],
                "required": p["required"],
                "status": "new_in_code",
            })

    # Include parameters that existed in the historical run but are no longer in the script
    for norm_name, (orig_k, prev_val) in norm_base.items():
        if norm_name not in matched_keys:
            # Determine inferred type
            inferred_type = "str"
            if isinstance(prev_val, bool):
                inferred_type = "bool"
            elif isinstance(prev_val, int):
                inferred_type = "int"
            elif isinstance(prev_val, float):
                inferred_type = "float"

            flag = orig_k if orig_k.startswith("-") else f"--{orig_k.replace('_', '-')}"
            result.append({
                "name": _normalize_key(orig_k),
                "flag": flag,
                "type": inferred_type,
                "value": prev_val,
                "code_default": None,
                "help": "This parameter was logged in the historical run, but is not declared in the current script AST.",
                "required": False,
                "status": "removed_in_code",
            })

    return result


def _extract_script_from_command(command: str, project_root: Path) -> Optional[str]:
    """Attempt to identify the script file being run inside a CLI command string."""
    try:
        tokens = shlex.split(command, posix=False)
    except Exception:
        tokens = command.split()

    for token in tokens:
        clean = token.strip("\"'")
        if clean.endswith(".py"):
            path = Path(clean)
            if not path.is_absolute():
                path = project_root / path
            if path.is_file():
                try:
                    return str(path.relative_to(project_root)).replace("\\", "/")
                except ValueError:
                    return str(path).replace("\\", "/")
    return None


_script_discovery_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def discover_runnable_scripts(
    project_root: Path,
    qr_dir: Path,
    max_depth: int = 3,
    max_scripts: int = 80,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Find scripts that can be executed:
      1. 'recent': Scripts previously executed in recorded runs (ordered by recency).
      2. 'project': Discoverable Python scripts in the workspace.
    Optimized with max_depth limit, chunked static detection, and 5-second TTL cache.
    """
    import time
    cache_key = f"{project_root.resolve()}::{qr_dir.resolve() if qr_dir else ''}"
    now = time.time()
    if cache_key in _script_discovery_cache:
        cached_time, cached_result = _script_discovery_cache[cache_key]
        if now - cached_time < 5.0:
            return cached_result

    recent_scripts: List[Dict[str, Any]] = []
    project_scripts: List[Dict[str, Any]] = []
    seen_recent_paths: Set[str] = set()

    # 1. Discover from run history
    if qr_dir:
        runs_dir = qr_dir / "runs"
        if runs_dir.is_dir():
            from qr.manifest import RunManifest
            try:
                manifest_files = list(runs_dir.glob("*/manifest.json"))
                manifest_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)

                for mf in manifest_files[:30]:
                    try:
                        m = RunManifest.from_file(mf)
                        cmd = " ".join(m.command) if isinstance(m.command, list) else str(m.command)
                        script_rel = _extract_script_from_command(cmd, project_root)
                        if script_rel and script_rel not in seen_recent_paths:
                            seen_recent_paths.add(script_rel)
                            recent_scripts.append({
                                "path": script_rel,
                                "name": Path(script_rel).name,
                                "last_run_id": m.run_id,
                                "last_command": cmd,
                                "timestamp": m.timestamps.started_at,
                            })
                    except Exception:
                        continue
            except Exception:
                pass

    # 2. Discover project scripts with max_depth and early bailout
    skip_dirs = {
        ".git", ".qr", ".venv", "venv", "env", "site-packages",
        "__pycache__", "tests", "build", "dist", "node_modules",
        ".gemini", ".agents", ".pytest_cache", ".ruff_cache",
        ".idea", ".vscode", ".tox", "cache", ".cache",
        "output", "outputs", "checkpoints", "wandb", "data", "dataset", "datasets", "runs", "logs",
    }

    seen_project_paths: Set[str] = set()

    for root, dirs, files in os.walk(project_root):
        # Depth check relative to project_root
        try:
            rel_root = Path(root).resolve().relative_to(project_root.resolve())
            depth = len(rel_root.parts)
        except Exception:
            depth = 0

        if depth >= max_depth:
            dirs[:] = []
            continue

        # Filter directories in-place
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]

        for file in files:
            if len(project_scripts) >= max_scripts:
                dirs[:] = []
                break

            if not file.endswith(".py") or file.startswith("."):
                continue
            full_path = Path(root) / file
            try:
                rel_path = str(full_path.resolve().relative_to(project_root.resolve())).replace("\\", "/")
            except Exception:
                rel_path = str(full_path).replace("\\", "/")

            if rel_path in seen_project_paths:
                continue

            # Check if file has __main__ or appears to be a runnable entrypoint
            is_runnable = False
            if "scripts" in rel_path.lower() or Path(root).resolve() == project_root.resolve():
                is_runnable = True
            else:
                try:
                    # Fast scan head (8KB) and tail (4KB) instead of entire file
                    file_size = full_path.stat().st_size
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        head = f.read(8192)
                    if "__main__" in head or "argparse" in head or "click" in head:
                        is_runnable = True
                    elif file_size > 8192:
                        with open(full_path, "rb") as f:
                            f.seek(max(0, file_size - 4096))
                            tail = f.read().decode("utf-8", errors="ignore")
                        if "__main__" in tail:
                            is_runnable = True
                except Exception:
                    pass

            if is_runnable:
                seen_project_paths.add(rel_path)
                project_scripts.append({
                    "path": rel_path,
                    "name": file,
                    "is_recent": rel_path in seen_recent_paths,
                })

        if len(project_scripts) >= max_scripts:
            break

    # Sort project scripts alphabetically by relative path
    project_scripts.sort(key=lambda s: s["path"].lower())

    result = {
        "recent": recent_scripts,
        "project": project_scripts,
    }
    _script_discovery_cache[cache_key] = (now, result)
    return result
