"""
Atomic JSON Cache Utility
=========================
Lightweight, cross-platform JSON cache helper with Windows NTFS retry safety.
All cache reads/writes degrade gracefully so caching never crashes a run.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


def is_cache_disabled() -> bool:
    """Return True if Runprint caching is disabled via QR_NO_CACHE."""
    return os.environ.get("QR_NO_CACHE", "").strip().lower() in ("1", "true", "yes")


def get_user_cache_dir() -> Path:
    """Resolve user-level cache directory (override via QR_CACHE_DIR)."""
    override = os.environ.get("QR_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    try:
        return Path.home() / ".cache" / "runprint"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / "runprint_cache"


def read_json_cache(path: Path) -> Optional[Dict[str, Any]]:
    """Read a JSON object from disk with brief retries for Windows NTFS contention."""
    if not path.is_file():
        return None
    for attempt in range(3):
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except PermissionError:
            if attempt < 2:
                time.sleep(0.015 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    return None


def write_json_cache_atomic(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write a JSON object to disk with Windows retry backoff."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    tmp_name = f".{path.name}.{os.getpid()}.{threading.get_ident()}.{random.randint(1000, 9999)}.tmp"
    tmp_path = path.parent / tmp_name
    try:
        payload = json.dumps(data, ensure_ascii=False)
        tmp_path.write_text(payload, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(str(tmp_path), str(path))
                return
            except (PermissionError, OSError):
                if attempt < 4:
                    time.sleep(0.01 * (attempt + 1) + random.uniform(0.0, 0.01))
                    continue
                return
    except Exception:
        return
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
