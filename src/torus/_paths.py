"""Portable runtime, stdlib program, and per-UID cache directory resolution for TORUS."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def _resolve_dir(env_var: str, pkg_subdir: str, repo_subdir: str) -> Path:
    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val).expanduser().resolve()
        if p.exists():
            return p
    # 1. Wheel-bundled package data inside src/torus/
    bundled = _PKG_DIR / pkg_subdir
    if bundled.exists():
        return bundled
    # 2. Editable / source-checkout layout (repo_root/runtime, repo_root/programs)
    repo_candidate = _PKG_DIR.parents[1] / repo_subdir
    if repo_candidate.exists():
        return repo_candidate
    return repo_candidate


def get_runtime_dir() -> Path:
    return _resolve_dir("TORUS_RUNTIME_DIR", "_runtime", "runtime")


def get_programs_dir() -> Path:
    return _resolve_dir("TORUS_PROGRAMS_DIR", "_programs", "programs")


def get_cache_dir() -> Path:
    env_val = os.environ.get("TORUS_CACHE_DIR")
    if env_val:
        d = Path(env_val).expanduser().resolve()
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        d = Path(tempfile.gettempdir()) / f"torus_cache_{uid}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
