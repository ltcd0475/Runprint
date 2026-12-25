"""
Runtime Environment Collector
=============================
Captures OS, Python runtime, installed package snapshot (in-process importlib.metadata
with site-packages mtime caching), direct AST-imported packages, and safe allowlisted
environment variables (redacting secrets).
"""

from __future__ import annotations

import ast
import importlib.metadata as md
import json
import os
import platform
import re
import site
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from qr.cache import get_user_cache_dir, is_cache_disabled, read_json_cache, write_json_cache_atomic
from qr.manifest import RuntimeSnapshot

# Default pip freeze exclusions so in-process freeze matches `pip freeze` parity
_PIP_FREEZE_EXCLUDED: Set[str] = {"pip", "setuptools", "wheel", "distribute"}

_RUNTIME_LOCK = threading.Lock()
_FREEZE_MEM_CACHE: Dict[str, str] = {}
_MOD_MAP_MEM_CACHE: Dict[str, Tuple[Dict[str, Tuple[str, str]], Dict[str, Tuple[str, str]]]] = {}

# Strict allowlist of environment variables relevant to execution determinism & reproducibility
SAFE_REPRODUCIBILITY_ENV_VARS: Set[str] = {
    # CUDA / GPU determinism & config
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "CUBLAS_WORKSPACE_CONFIG",
    "TORCH_USE_CUDA_DSA",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
    "NCCL_DEBUG",
    # Threading & CPU parallelism
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    # Python determinism
    "PYTHONHASHSEED",
    "PYTHONOPTIMIZE",
    "PYTHONPATH",
    # Framework determinism & offline flags
    "TF_DETERMINISTIC_OPS",
    "TF_CUDNN_DETERMINISTIC",
    "TOKENIZERS_PARALLELISM",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    # Environment & locale
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
}

SENSITIVE_KEY_PATTERNS: List[str] = [
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "KEY",
    "AUTH",
    "CREDENTIAL",
    "PRIVATE",
    "AWS_",
    "GITHUB_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "API",
]


def _clear_caches() -> None:
    """Clear in-memory runtime caches (intended for unit tests)."""
    with _RUNTIME_LOCK:
        _FREEZE_MEM_CACHE.clear()
        _MOD_MAP_MEM_CACHE.clear()


def _canon_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def is_sensitive_key(key: str) -> bool:
    """Check whether an environment variable name likely contains secrets."""
    upper_key = key.upper()
    return any(pattern in upper_key for pattern in SENSITIVE_KEY_PATTERNS)


def load_custom_env_allowlist(repo_root: Optional[Path] = None) -> Set[str]:
    """Load user-defined allowed environment variable keys from .qr/project.json if present."""
    if repo_root is None:
        return set()
    proj_file = repo_root / ".qr" / "project.json"
    if not proj_file.is_file():
        return set()
    try:
        data = json.loads(proj_file.read_text(encoding="utf-8"))
        custom_keys = data.get("capture_env", [])
        if isinstance(custom_keys, list):
            return {str(k) for k in custom_keys}
    except Exception:
        pass
    return set()


def filter_environment_variables(
    repo_root: Optional[Path] = None,
    extra_allowed_keys: Optional[Set[str]] = None,
) -> Dict[str, str]:
    """
    Capture only safe reproducibility-related environment variables using a strict allowlist.
    Never dumps arbitrary credentials or system variables.
    """
    allowed = set(SAFE_REPRODUCIBILITY_ENV_VARS)
    if extra_allowed_keys:
        allowed.update(extra_allowed_keys)
    if repo_root:
        allowed.update(load_custom_env_allowlist(repo_root))

    safe_env: Dict[str, str] = {}
    for k, v in os.environ.items():
        if k in allowed or k.startswith("QR_") or k.startswith("RUNPRINT_"):
            if is_sensitive_key(k):
                continue
            safe_env[k] = v[:500]
    return safe_env


def _norm_abs_exe(exe: str) -> str:
    """Normalize an executable path WITHOUT dereferencing symlinks (safe for POSIX venvs)."""
    return os.path.normcase(os.path.abspath(exe))


def _resolve_site_packages_dirs(python_executable: Optional[str] = None) -> Tuple[Optional[List[Path]], List[Path]]:
    """
    Resolve (site_packages_dirs, extra_watched_files) for the given Python executable.
    Returns (None, []) when an external interpreter layout cannot be scanned directly
    (e.g., include-system-site-packages = true or non-standard layout), signaling fallback.
    """
    py_bin = python_executable or sys.executable
    is_current = _norm_abs_exe(py_bin) == _norm_abs_exe(sys.executable)
    watched_files: List[Path] = []

    if is_current:
        candidates: List[Path] = []
        try:
            for sp in site.getsitepackages():
                p = Path(sp)
                if p.is_dir() and p.name.lower() in ("site-packages", "dist-packages"):
                    candidates.append(p)
        except Exception:
            pass

        if getattr(site, "ENABLE_USER_SITE", False):
            try:
                usp = site.getusersitepackages()
                if usp:
                    p = Path(usp)
                    if p.is_dir():
                        candidates.append(p)
            except Exception:
                pass

        def _dir_has_dist_metadata(dir_path: Path) -> bool:
            try:
                with os.scandir(dir_path) as it:
                    for entry in it:
                        if entry.name.endswith((".dist-info", ".egg-info")):
                            return True
            except OSError:
                pass
            return False

        # Avoid scanning large CPython stdlib / DLLs directories for .dist-info on every warm lookup
        skip_scan_dirs = {
            os.path.normcase(os.path.abspath(os.path.dirname(os.__file__))),
            os.path.normcase(os.path.abspath(str(Path(sys.base_prefix) / "DLLs"))),
            os.path.normcase(os.path.abspath(str(Path(sys.prefix) / "DLLs"))),
        }
        already_queued = {os.path.normcase(os.path.abspath(str(c))) for c in candidates}

        for entry in sys.path:
            if not entry:
                continue
            norm_entry = os.path.normcase(os.path.abspath(entry))
            if norm_entry in already_queued or norm_entry in skip_scan_dirs:
                continue
            p = Path(entry)
            if p.is_dir() and (
                p.name.lower() in ("site-packages", "dist-packages")
                or _dir_has_dist_metadata(p)
            ):
                candidates.append(p)
                already_queued.add(norm_entry)

        # Deduplicate preserving order
        seen: Set[str] = set()
        sp_dirs: List[Path] = []
        for p in candidates:
            key = os.path.normcase(os.path.abspath(str(p)))
            if key not in seen:
                seen.add(key)
                sp_dirs.append(p)

        cfg_p = Path(sys.prefix) / "pyvenv.cfg"
        if cfg_p.is_file():
            watched_files.append(cfg_p)

        return (sp_dirs if sp_dirs else None), watched_files

    # External interpreter / virtualenv: never resolve symlinks on python_executable!
    venv_root = Path(os.path.abspath(py_bin)).parent.parent
    cfg_p = venv_root / "pyvenv.cfg"
    if cfg_p.is_file():
        watched_files.append(cfg_p)
        try:
            cfg_txt = cfg_p.read_text(encoding="utf-8", errors="replace").lower()
            if re.search(r"include-system-site-packages\s*=\s*true", cfg_txt):
                # Fallback to subprocess pip freeze so inherited system packages are captured accurately
                return None, watched_files
        except Exception:
            pass

    sp_dirs = []
    win_sp = venv_root / "Lib" / "site-packages"
    if win_sp.is_dir():
        sp_dirs.append(win_sp)
    for lib_name in ("lib", "lib64"):
        lib_dir = venv_root / lib_name
        if lib_dir.is_dir():
            for pat in ("python*/site-packages", "python*/dist-packages"):
                for cand in sorted(lib_dir.glob(pat)):
                    if cand.is_dir():
                        sp_dirs.append(cand)

    # Deduplicate
    seen = set()
    deduped: List[Path] = []
    for p in sp_dirs:
        key = os.path.normcase(os.path.abspath(str(p)))
        if key not in seen:
            seen.add(key)
            deduped.append(p)

    return (deduped if deduped else None), watched_files


def _build_env_cache_key(
    python_executable: Optional[str],
    sp_dirs: List[Path],
    watched_files: List[Path],
) -> str:
    """Build deterministic cache key from interpreter path, site-packages mtimes, and .pth/pyvenv.cfg mtimes."""
    py_norm = _norm_abs_exe(python_executable or sys.executable)
    parts: List[str] = [py_norm]
    for d in sp_dirs:
        try:
            parts.append(f"d:{os.path.normcase(os.path.abspath(str(d)))}:{d.stat().st_mtime_ns}")
            # Include *.pth files since editing .pth in-place does not update parent dir mtime
            for pth in sorted(d.glob("*.pth")):
                try:
                    parts.append(f"p:{pth.name}:{pth.stat().st_mtime_ns}")
                except OSError:
                    pass
        except OSError:
            pass
    for wf in watched_files:
        try:
            parts.append(f"f:{wf.name}:{wf.stat().st_mtime_ns}")
        except OSError:
            pass
    return "|".join(parts)


def _format_distribution_line(dist: md.Distribution) -> Optional[Tuple[str, str]]:
    """
    Format an `importlib.metadata.Distribution` into `(canonical_name, freeze_line)`.
    Returns None for invalid or excluded bootstrap packages.
    """
    try:
        name = dist.metadata.get("Name")
        version = dist.version
    except Exception:
        return None
    if not name or not version:
        return None

    canon = _canon_pkg(name)
    if canon in _PIP_FREEZE_EXCLUDED:
        return None

    try:
        direct_url_raw = dist.read_text("direct_url.json")
    except Exception:
        direct_url_raw = None

    if direct_url_raw:
        try:
            du = json.loads(direct_url_raw)
            url = du.get("url")
            subdir = du.get("subdirectory")
            sub_suffix = f"#subdirectory={subdir}" if subdir else ""
            vcs_info = du.get("vcs_info")
            if isinstance(vcs_info, dict) and url:
                vcs = vcs_info.get("vcs", "git")
                commit_id = vcs_info.get("commit_id")
                if commit_id:
                    return canon, f"{name} @ {vcs}+{url}@{commit_id}{sub_suffix}"
                return canon, f"{name} @ {vcs}+{url}{sub_suffix}"
            if url:
                # Covers both editable (`dir_info.editable == True`) and non-editable local/archive direct URLs
                return canon, f"{name} @ {url}{sub_suffix}"
        except Exception:
            pass

    return canon, f"{name}=={version}"


def _subprocess_pip_freeze(python_executable: Optional[str]) -> Optional[str]:
    py_bin = python_executable or sys.executable
    try:
        proc = subprocess.run(
            [py_bin, "-m", "pip", "freeze"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception:
        pass
    return None


def generate_pip_freeze_text(python_executable: Optional[str] = None) -> Optional[str]:
    """
    Generate `pip freeze`-compatible requirements text in-process via `importlib.metadata`,
    cached by `(python_executable, site-packages mtimes, .pth mtimes)`.
    Shared by both `capture_pip_freeze()` and `qr.env.get_current_environment_packages()`.
    """
    sp_dirs, watched_files = _resolve_site_packages_dirs(python_executable)
    if not sp_dirs:
        return _subprocess_pip_freeze(python_executable)

    cache_disabled = is_cache_disabled()
    cache_key = _build_env_cache_key(python_executable, sp_dirs, watched_files)

    if not cache_disabled:
        with _RUNTIME_LOCK:
            cached = _FREEZE_MEM_CACHE.get(cache_key)
            if cached is not None:
                return cached

        cache_file = get_user_cache_dir() / "pip_freeze_cache.json"
        disk_cache = read_json_cache(cache_file)
        if disk_cache and isinstance(disk_cache.get(cache_key), str):
            text = disk_cache[cache_key]
            with _RUNTIME_LOCK:
                _FREEZE_MEM_CACHE[cache_key] = text
            return text

    # Cold scan via importlib.metadata.distributions(path=...)
    seen_pkgs: Dict[str, str] = {}
    found_any_dist = False
    try:
        search_paths = [str(d) for d in sp_dirs]
        for dist in md.distributions(path=search_paths):
            found_any_dist = True
            formatted = _format_distribution_line(dist)
            if formatted:
                canon, line = formatted
                if canon not in seen_pkgs:
                    seen_pkgs[canon] = line
    except Exception:
        return _subprocess_pip_freeze(python_executable)

    if not seen_pkgs and not found_any_dist:
        return _subprocess_pip_freeze(python_executable)

    lines = sorted(seen_pkgs.values(), key=str.lower)
    text = ("\n".join(lines) + "\n") if lines else ""

    if not cache_disabled:
        with _RUNTIME_LOCK:
            _FREEZE_MEM_CACHE[cache_key] = text
        cache_file = get_user_cache_dir() / "pip_freeze_cache.json"
        disk_cache = read_json_cache(cache_file) or {}
        # Cap disk cache to 16 recent environments to prevent unbounded growth
        if len(disk_cache) >= 16 and cache_key not in disk_cache:
            oldest_key = next(iter(disk_cache))
            disk_cache.pop(oldest_key, None)
        disk_cache[cache_key] = text
        write_json_cache_atomic(cache_file, disk_cache)

    return text


def capture_pip_freeze(env_dir: Path, python_executable: Optional[str] = None) -> Optional[str]:
    """Generate package lock and write output to environment/pip-freeze.txt."""
    env_dir.mkdir(parents=True, exist_ok=True)
    freeze_file = env_dir / "pip-freeze.txt"
    text = generate_pip_freeze_text(python_executable=python_executable)
    if text is not None:
        try:
            freeze_file.write_text(text, encoding="utf-8")
            return "environment/pip-freeze.txt"
        except Exception:
            pass
    return None


def _get_module_to_package_maps(
    python_executable: Optional[str] = None,
) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, Tuple[str, str]]]:
    """
    Build and cache `(top_level_mod -> (pkg_name, version), canon_pkg_name -> (pkg_name, version))`
    strictly from the target interpreter's `site-packages` directories.
    Reads `top_level.txt` first; falls back to lightweight raw `RECORD` line scanning only for
    PEP 517 wheels that omit `top_level.txt` (e.g., sklearn, PIL, yaml, cv2).
    """
    sp_dirs, watched_files = _resolve_site_packages_dirs(python_executable)
    if not sp_dirs:
        return {}, {}

    cache_disabled = is_cache_disabled()
    cache_key = _build_env_cache_key(python_executable, sp_dirs, watched_files)

    if not cache_disabled:
        with _RUNTIME_LOCK:
            cached = _MOD_MAP_MEM_CACHE.get(cache_key)
            if cached is not None:
                return cached
        disk_cache = read_json_cache(get_user_cache_dir() / "mod_map_cache.json")
        if isinstance(disk_cache, dict) and cache_key in disk_cache:
            entry = disk_cache[cache_key]
            if isinstance(entry, dict) and "mod_map" in entry and "canon_map" in entry:
                try:
                    mod_loaded = {k: (v[0], v[1]) for k, v in entry["mod_map"].items()}
                    canon_loaded = {k: (v[0], v[1]) for k, v in entry["canon_map"].items()}
                    loaded = (mod_loaded, canon_loaded)
                    with _RUNTIME_LOCK:
                        _MOD_MAP_MEM_CACHE[cache_key] = loaded
                    return loaded
                except Exception:
                    pass

    mod_map: Dict[str, Tuple[str, str]] = {}
    canon_map: Dict[str, Tuple[str, str]] = {}

    try:
        search_paths = [str(d) for d in sp_dirs]
        for dist in md.distributions(path=search_paths):
            try:
                pkg_name = dist.metadata.get("Name")
                version = dist.version
            except Exception:
                continue
            if not pkg_name:
                continue
            ver_str = version or "unknown"
            canon = _canon_pkg(pkg_name)
            if canon not in canon_map:
                canon_map[canon] = (pkg_name, ver_str)

            # 1. Fast path: top_level.txt
            top_levels: List[str] = []
            try:
                tl_txt = dist.read_text("top_level.txt")
                if tl_txt:
                    top_levels = [line.strip() for line in tl_txt.splitlines() if line.strip()]
            except Exception:
                pass

            # 2. Modern PEP 517 wheel fallback: raw RECORD string scan (no PackagePath allocation)
            if not top_levels:
                try:
                    rec_txt = dist.read_text("RECORD")
                    if rec_txt:
                        found_tl: Set[str] = set()
                        for rec_line in rec_txt.splitlines():
                            path_part = rec_line.split(",", 1)[0].strip().strip('"')
                            if not path_part or path_part.startswith(".."):
                                continue
                            has_slash = "/" in path_part
                            first = path_part.split("/", 1)[0]
                            if not first or first.endswith((".dist-info", ".data", ".egg-info", ".pth")):
                                continue
                            if has_slash:
                                # Top-level package directory (must not contain dots)
                                if "." in first:
                                    continue
                                mod_cand = first
                            else:
                                # Single top-level file: only accept Python modules and native extensions
                                lower_f = first.lower()
                                if lower_f.endswith(".py"):
                                    mod_cand = first[:-3]
                                elif lower_f.endswith((".so", ".pyd")):
                                    mod_cand = first.split(".", 1)[0]
                                else:
                                    continue
                            if mod_cand and mod_cand.isidentifier() and not mod_cand.startswith("_"):
                                found_tl.add(mod_cand)
                        top_levels = sorted(found_tl)
                except Exception:
                    pass

            for tl in top_levels:
                if tl not in mod_map:
                    mod_map[tl] = (pkg_name, ver_str)
    except Exception:
        pass

    result = (mod_map, canon_map)
    if not cache_disabled:
        with _RUNTIME_LOCK:
            _MOD_MAP_MEM_CACHE[cache_key] = result
        cache_file = get_user_cache_dir() / "mod_map_cache.json"
        disk_cache = read_json_cache(cache_file) or {}
        if len(disk_cache) >= 16 and cache_key not in disk_cache:
            oldest_key = next(iter(disk_cache))
            disk_cache.pop(oldest_key, None)
        disk_cache[cache_key] = {
            "mod_map": {k: [v[0], v[1]] for k, v in mod_map.items()},
            "canon_map": {k: [v[0], v[1]] for k, v in canon_map.items()},
        }
        write_json_cache_atomic(cache_file, disk_cache)
    return result


def extract_direct_packages(
    script_path: Optional[Path],
    env_dir: Path,
    python_executable: Optional[str] = None,
) -> Tuple[List[dict], Optional[str]]:
    """Scan script AST for directly imported modules, map to PyPI distributions and versions."""
    if not script_path or not script_path.is_file():
        return [], None

    try:
        source_text = script_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source_text)
    except Exception:
        return [], None

    imported_top_levels: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_top_levels.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_top_levels.add(node.module.split(".")[0])

    # Exclude standard library and built-ins
    stdlib_names: Set[str] = set(getattr(sys, "stdlib_module_names", set()))
    stdlib_names.update(getattr(sys, "builtin_module_names", ()))
    stdlib_names.update(
        {
            "os", "sys", "re", "json", "time", "datetime", "math", "pathlib",
            "subprocess", "shutil", "typing", "collections", "itertools",
            "functools", "logging", "threading", "multiprocessing", "hashlib",
            "tempfile", "io", "urllib", "http", "unittest",
        }
    )

    direct_candidates = [m for m in imported_top_levels if m and m not in stdlib_names]
    if not direct_candidates:
        return [], None

    mod_map, canon_map = _get_module_to_package_maps(python_executable)

    packages_direct: List[dict] = []
    lines_for_txt: List[str] = []

    for mod in sorted(direct_candidates):
        hit = mod_map.get(mod) or canon_map.get(_canon_pkg(mod))
        if hit:
            pkg_name, version = hit
        else:
            pkg_name, version = mod, "unknown"

        item = {
            "module": mod,
            "package": pkg_name,
            "version": version or "unknown",
        }
        packages_direct.append(item)
        lines_for_txt.append(f"{pkg_name}=={version}" if version and version != "unknown" else pkg_name)

    rel_file = None
    if packages_direct:
        env_dir.mkdir(parents=True, exist_ok=True)
        txt_file = env_dir / "direct-packages.txt"
        json_file = env_dir / "direct-packages.json"
        try:
            txt_file.write_text("\n".join(lines_for_txt) + "\n", encoding="utf-8")
            json_file.write_text(json.dumps(packages_direct, indent=2), encoding="utf-8")
            rel_file = "environment/direct-packages.txt"
        except Exception:
            pass

    return packages_direct, rel_file


def extract_os_details() -> dict:
    """Extract granular OS platform, build, release, and kernel specs."""
    res: Dict[str, Any] = {
        "system": platform.system(),
        "platform": platform.platform(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "architecture": platform.architecture()[0],
    }
    if platform.system() == "Windows" and hasattr(sys, "getwindowsversion"):
        try:
            wv = sys.getwindowsversion()
            b = getattr(wv, "build", None)
            res["build"] = b
            res["windows_build"] = b
            res["windows_major"] = getattr(wv, "major", None)
            res["windows_minor"] = getattr(wv, "minor", None)
            res["service_pack"] = getattr(wv, "service_pack", None)
        except Exception:
            pass
    return res


def capture_runtime_snapshot(
    run_dir: Path,
    repo_root: Optional[Path] = None,
    extra_allowed_keys: Optional[Set[str]] = None,
    python_executable: Optional[str] = None,
    pid: Optional[int] = None,
    script_path: Optional[Path] = None,
) -> RuntimeSnapshot:
    """Capture runtime environment snapshot, save package lock, direct packages, and record pid."""
    env_dir = run_dir / "environment"
    lock_rel = capture_pip_freeze(env_dir, python_executable=python_executable)
    packages_direct, direct_file = extract_direct_packages(
        script_path, env_dir, python_executable=python_executable
    )
    os_details = extract_os_details()

    os_desc = f"{platform.system()} {platform.release()} ({platform.machine()})"

    py_bin = python_executable or sys.executable
    py_ver = platform.python_version()
    if python_executable and _norm_abs_exe(python_executable) != _norm_abs_exe(sys.executable):
        try:
            ver_proc = subprocess.run(
                [python_executable, "-c", "import platform; print(platform.python_version())"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if ver_proc.returncode == 0 and ver_proc.stdout.strip():
                py_ver = ver_proc.stdout.strip()
        except Exception:
            pass

    resolved_pid = pid or os.getpid()
    try:
        (run_dir / "run.pid").write_text(str(resolved_pid), encoding="utf-8")
    except Exception:
        pass

    return RuntimeSnapshot(
        os=os_desc,
        python_version=py_ver,
        python_executable=py_bin,
        packages_lock=lock_rel,
        env_vars=filter_environment_variables(repo_root=repo_root, extra_allowed_keys=extra_allowed_keys),
        pid=resolved_pid,
        os_details=os_details,
        packages_direct=packages_direct,
        packages_direct_file=direct_file,
    )
