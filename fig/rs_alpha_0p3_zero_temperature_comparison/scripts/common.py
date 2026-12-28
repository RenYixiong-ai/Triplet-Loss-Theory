"""common.py -- shared local environment, path-boundary and I/O helpers.

Task: fig/rs_alpha_0p3_zero_temperature_comparison (see ../PLAN.md, ../AGENTS.md).
Everything written by this task must stay inside this task directory.  This module
is imported first by every other script in scripts/ so that (a) interpreter caches
and matplotlib caches are redirected into tmp/, (b) no __pycache__ is emitted
anywhere (including in the read-only reference workspaces), and (c) every output
path is boundary-checked before a file is opened for writing.
"""
from __future__ import annotations

import os
import sys
import json
import hashlib
import datetime
import platform

# --- byte-code / cache redirection (AGENTS.md rule 3 and rule 6) ------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                    # .../rs_alpha_0p3_zero_temperature_comparison
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["TMPDIR"] = os.path.join(ROOT, "tmp")
os.environ["TEMP"] = os.path.join(ROOT, "tmp")
os.environ["TMP"] = os.path.join(ROOT, "tmp")
os.environ["MPLCONFIGDIR"] = os.path.join(ROOT, "tmp", "matplotlib")
os.environ["XDG_CACHE_HOME"] = os.path.join(ROOT, "tmp", "cache")
for _d in ("tmp", os.path.join("tmp", "matplotlib"), os.path.join("tmp", "cache")):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)

PATHS = {
    "root": ROOT,
    "config": os.path.join(ROOT, "config"),
    "scripts": os.path.join(ROOT, "scripts"),
    "data": os.path.join(ROOT, "data"),
    "logs": os.path.join(ROOT, "logs"),
    "output": os.path.join(ROOT, "output"),
    "tmp": os.path.join(ROOT, "tmp"),
}

ROOT_REAL = os.path.realpath(ROOT)


def P(*parts) -> str:
    """Absolute path inside the task directory (first part may be a PATHS key)."""
    if parts and parts[0] in PATHS and parts[0] != "root":
        parts = (PATHS[parts[0]],) + tuple(parts[1:])
    return os.path.join(ROOT, *parts)


def within_root(path: str, must_exist_parent: bool = False) -> str:
    """Resolve *path* and refuse anything that escapes the task directory.

    Guards against absolute paths, '..' components and symlinks pointing outside
    (AGENTS.md file-boundary rule 5).  Returns the real path.
    """
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    rp = os.path.realpath(p)
    if rp != ROOT_REAL and not rp.startswith(ROOT_REAL + os.sep):
        raise SystemExit("[common] refusing path outside task directory: " + rp)
    return rp


def assert_inside(path: str) -> str:
    """Boundary check for a path that is about to be written."""
    rp = within_root(path)
    parent = os.path.dirname(rp)
    if not os.path.isdir(parent):
        raise SystemExit("[common] refusing write, parent missing: " + parent)
    return rp


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def command_line() -> str:
    return " ".join([os.path.basename(sys.executable)] + sys.argv)


def env_info() -> dict:
    import numpy
    import scipy
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }
    try:
        import matplotlib
        info["matplotlib"] = matplotlib.__version__
    except Exception:                                   # pragma: no cover
        info["matplotlib"] = None
    return info


# --- writers that always carry provenance ----------------------------------
def write_csv(path: str, header: list, rows: list, meta: dict) -> str:
    """Write a CSV with a leading '#' metadata block (skipped by read_csv).

    Uses the csv module so that string fields containing commas (for example the
    JSON 'branch_review' column) are quoted instead of shifting the columns.
    """
    import csv as _csv
    path = assert_inside(path)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("# " + json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n")
        w = _csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(v) for v in r])
    return path


def _fmt(v) -> str:
    if isinstance(v, float):
        if v != v:
            return "nan"
        return repr(round(v, 12)) if abs(v) < 1e15 else "%.12g" % v
    return str(v)


def read_csv(path: str):
    """Read a CSV written by write_csv; returns (meta, header, rows)."""
    import csv as _csv
    path = within_root(path)
    meta, header, rows = {}, None, []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        first = fh.readline()
        if first.startswith("#"):
            meta = json.loads(first[1:].strip())
        else:
            fh.seek(0)
        for parts in _csv.reader(fh):
            if not parts:
                continue
            if header is None:
                header = parts
            else:
                rows.append(parts)
    return meta, header, rows


def write_json(path: str, obj, meta: dict | None = None) -> str:
    path = assert_inside(path)
    payload = {"_meta": meta or {}, "data": obj}
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")
    return path


def read_json(path: str):
    with open(within_root(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_meta_md(path: str, meta: dict) -> str:
    """Sidecar *.meta.md next to a data file (limit_zero convention)."""
    path = assert_inside(path)
    lines = ["# metadata", ""]
    for k, v in meta.items():
        lines.append("- **%s**: %s" % (k, v))
    lines.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    return path


def save_npz(path: str, arrays: dict, meta: dict) -> str:
    import numpy as np
    path = assert_inside(path)
    np.savez_compressed(path, cfg=json.dumps(meta), **arrays)
    return path
