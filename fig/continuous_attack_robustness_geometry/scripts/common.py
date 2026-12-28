#!/usr/bin/env python3
"""Shared utilities for the continuous-attack-strength task.

Provides path-safety helpers (all writes stay inside the task root), hashing,
atomic save, deterministic seed derivation, and environment isolation
(TMPDIR/MPLCONFIGDIR/XDG_CACHE_HOME/TORCH_HOME pointed at task-local tmp/).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------

def realpath(p: str) -> str:
    return os.path.realpath(os.path.abspath(p))


def ensure_inside_root(path: str) -> str:
    """Return the resolved absolute path and assert it is inside ROOT."""
    rp = realpath(path)
    root_rp = realpath(ROOT) + os.sep
    if not (rp == realpath(ROOT) or rp.startswith(root_rp)):
        raise RuntimeError(
            f"refusing to write outside task root: {rp} not under {realpath(ROOT)}")
    return rp


def out_path(*parts: str) -> str:
    """Join parts onto ROOT and verify the result stays inside ROOT."""
    p = os.path.join(ROOT, *parts)
    return ensure_inside_root(p)


# ---------------------------------------------------------------------------
# Environment isolation (called once at process start)
# ---------------------------------------------------------------------------

def isolate_environment() -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    tmpdir = out_path("tmp")
    os.makedirs(tmpdir, exist_ok=True)
    os.environ["TMPDIR"] = out_path("tmp")
    os.environ["MPLCONFIGDIR"] = out_path("tmp", "matplotlib")
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = out_path("tmp", "cache")
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    os.environ["TORCH_HOME"] = out_path("tmp", "torch")
    os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_arrays(**arrays) -> str:
    """Deterministic hash over a set of numpy arrays (names + bytes)."""
    import numpy as np
    h = hashlib.sha256()
    for name in sorted(arrays.keys()):
        a = np.asarray(arrays[name])
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Atomic save
# ---------------------------------------------------------------------------

def atomic_write_bytes(path: str, data: bytes) -> str:
    rp = ensure_inside_root(path)
    d = os.path.dirname(rp)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, rp)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return rp


def atomic_write_text(path: str, text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str, obj) -> str:
    return atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

def derive_seed(base: str, kind: str, **fields) -> int:
    s = base + "|" + kind + "|" + "|".join(
        f"{k}={repr(v)}" for k, v in sorted(fields.items()))
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def load_config() -> dict:
    with open(os.path.join(ROOT, "config", "config.json")) as fh:
        return json.load(fh)


if __name__ == "__main__":
    print("common.py: import me")
