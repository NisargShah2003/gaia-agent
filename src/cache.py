"""Tiny disk cache: one JSON file per key. Only successful results are stored."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from . import config


def make_key(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _path(namespace: str, key: str) -> Path:
    d = config.CACHE_DIR / namespace
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def get(namespace: str, key_obj: Any, default: Any = None) -> Any:
    p = _path(namespace, make_key(key_obj))
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def put(namespace: str, key_obj: Any, value: Any) -> None:
    p = _path(namespace, make_key(key_obj))
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)  # atomic, so a crash never leaves a half-written file
