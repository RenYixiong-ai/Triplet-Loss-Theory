"""Small IO / environment helpers for the E5 package (R2-Q8 / R2-Q3).

No hard-coded absolute paths: everything is relative to the package location.
Layout (relative to studies/):
    code/E5_smoothing_hinge/{README.md,config/,scripts/,logs/}
    data/processed/E5_smoothing_hinge/<tag>/
    figure/E5_smoothing_hinge/<figure-id>/
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                       # code/E5_smoothing_hinge
CODE = os.path.dirname(PKG)                       # code
PR_ROOT = os.path.dirname(os.path.dirname(PKG))   # studies
REPO_ROOT = os.path.dirname(PR_ROOT)  # repo root

COMMON = os.path.join(CODE, "common")
if COMMON not in sys.path:
    sys.path.insert(0, COMMON)

DATA_ROOT = os.path.join(PR_ROOT, "data", "processed", "E5_smoothing_hinge")
FIG_ROOT = os.path.join(PR_ROOT, "figure", "E5_smoothing_hinge")
LOG_ROOT = os.path.join(PKG, "logs")


def now_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def rel(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), REPO_ROOT)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_info() -> dict:
    info = dict(python=platform.python_version(), platform=platform.platform(),
                host=platform.node(), cwd=os.getcwd())
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        out = subprocess.run([sys.executable, "-c", "import sys;print(sys.executable)"],
                             capture_output=True, text=True, timeout=20)
        info["executable"] = out.stdout.strip()
    except Exception:
        pass
    return info


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def write_csv(path: str, header: list, rows: list, meta: dict | None = None) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if meta is not None:
            fh.write("# " + json.dumps(meta, ensure_ascii=False) + "\n")
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(r.get(h, "")) for h in header])


def _fmt(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, float):      # includes np.float64 (a float subclass)
        fv = float(v)
        if fv != fv:
            return "nan"
        return repr(fv)
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            return _fmt(v.item())
        except Exception:
            return v
    return v


def append_csv(path: str, header: list, rows: list) -> None:
    """Append rows to a result CSV (creates it with the header if new).

    Used for incremental flushing of long shard runs so that a killed process
    keeps the completed stages; the final meta JSON is still written at the end
    of the run by the driver.
    """
    ensure_dir(os.path.dirname(path))
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        for r in rows:
            w.writerow([_fmt(r.get(h, "")) for h in header])


def read_csv(path: str):
    meta = None
    with open(path, "r", encoding="utf-8", newline="") as fh:
        first = fh.readline()
        if first.startswith("# "):
            meta = json.loads(first[2:])
        else:
            fh.seek(0)
        rd = csv.DictReader(fh)
        rows = list(rd)
    return meta, rows


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
        fh.write("\n")


def load_config(name: str = "tau_scan_v1.json") -> dict:
    with open(os.path.join(PKG, "config", name), "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_dir(tag: str) -> str:
    d = os.path.join(DATA_ROOT, tag)
    ensure_dir(d)
    return d


def figure_dir(fig_id: str) -> str:
    d = os.path.join(FIG_ROOT, fig_id)
    ensure_dir(d)
    return d


def data_path(*parts) -> str:
    return os.path.join(DATA_ROOT, *parts)


def pr_path(*parts) -> str:
    return os.path.join(PR_ROOT, *parts)


def repo_path(*parts) -> str:
    return os.path.join(REPO_ROOT, *parts)
