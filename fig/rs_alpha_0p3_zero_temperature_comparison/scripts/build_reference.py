"""build_reference.py -- lock the finite-temperature beta=20 reference.

Reads the ORIGINAL, read-only data of the neighbouring task
    ../rs_alpha_0p3/data/rs_alpha_0p3_scan_final.csv  (+ .npz)
and extracts the 60 first-round coordinates of PLAN Sec. 4.1 by EXACT coordinate
matching (no interpolation, PLAN Sec. 5.3).  For every matched point it records
the source row number, every field of the original row, and cross-checks the
CSV against the NPZ arrays of the same tag.

Outputs (all inside this task directory):
    data/reference_index.csv   60 matched reference rows + provenance columns
    data/reference_npz_check.csv   CSV-vs-NPZ agreement per point
    data/source_hashes.json    sha256 of every read-only file that was consumed
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                  # noqa: E402
import numpy as np                                             # noqa: E402

REPO = os.path.abspath(os.path.join(common.ROOT, "..", ".."))
REF_CSV = os.path.join(REPO, "fig", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.csv")
REF_NPZ = os.path.join(REPO, "fig", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.npz")

DF_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
DELTA_GRID = [0.1, 0.3, 0.6, 0.9, 1.2, 1.5]
TOL = 1e-9

FIELDS = ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "residual", "converged",
          "nontrivial", "n_iter", "lamAT", "KAT"]


def load_reference_csv(path):
    """Read the ORIGINAL csv (no '#' metadata block in that file)."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    header = lines[0].split(",")
    rows = [ln.split(",") for ln in lines[1:]]
    idx = {k: i for i, k in enumerate(header)}
    return header, rows, idx


def main():
    for p in (REF_CSV, REF_NPZ):
        if not os.path.isfile(p):
            raise SystemExit("[build_reference] missing reference file: " + p)

    hashes = {
        "reference_csv": {"path": REF_CSV, "sha256": common.sha256_file(REF_CSV),
                          "bytes": os.path.getsize(REF_CSV)},
        "reference_npz": {"path": REF_NPZ, "sha256": common.sha256_file(REF_NPZ),
                          "bytes": os.path.getsize(REF_NPZ)},
        "read_date": common.now_iso(),
    }

    header, rows, idx = load_reference_csv(REF_CSV)
    print("[build_reference] reference rows: %d, header: %s" % (len(rows), header),
          flush=True)

    d = np.load(REF_NPZ, allow_pickle=True)
    npz = {k: d[k] for k in d.files}
    npz_dF = np.asarray(npz["dF"], dtype=float).ravel()
    npz_D = np.asarray(npz["Delta"], dtype=float).ravel()
    npz_cfg = str(npz.get("cfg", ""))
    d.close()
    print("[build_reference] npz grid: Delta=%d dF=%d" % (npz_D.size, npz_dF.size),
          flush=True)

    out_rows, chk_rows = [], []
    n_exact = n_missing = 0
    for dlt in DELTA_GRID:
        for dfv in DF_GRID:
            hit = None
            for r_i, r in enumerate(rows):
                if abs(float(r[idx["Delta"]]) - dlt) < TOL and \
                   abs(float(r[idx["dF"]]) - dfv) < TOL:
                    hit = (r_i, r)
                    break
            if hit is None:
                n_missing += 1
                print("  MISSING in CSV: Delta=%.4f dF=%.4f" % (dlt, dfv), flush=True)
                continue
            n_exact += 1
            r_i, r = hit
            vals = {k: r[idx[k]] for k in FIELDS}
            out_rows.append([dlt, dfv, r_i + 2] + [vals[k] for k in FIELDS])

            # NPZ cross-check at the same coordinate
            j = int(np.argmin(np.abs(npz_D - dlt)))
            i = int(np.argmin(np.abs(npz_dF - dfv)))
            agree = []
            for key, csvkey in (("Acc", "Acc"), ("Dm2", "Dm2"), ("Dp2", "Dp2"),
                                ("M", "M"), ("Q", "Q"), ("q", "q")):
                a = float(npz[key][j, i])
                b = float(vals[csvkey])
                agree.append(abs(a - b) / (1.0 + abs(b)))
            chk_rows.append([dlt, dfv, npz_D[j], npz_dF[i]] + agree +
                            [max(agree), int(np.all(np.asarray(agree) < 1e-9))])

    meta = {
        "script": "scripts/build_reference.py",
        "created": common.now_iso(),
        "command": common.command_line(),
        "source_csv": REF_CSV,
        "source_csv_sha256": hashes["reference_csv"]["sha256"],
        "source_npz": REF_NPZ,
        "source_npz_sha256": hashes["reference_npz"]["sha256"],
        "matching": "exact |value - target| < %g, no interpolation" % TOL,
        "n_points_requested": len(DELTA_GRID) * len(DF_GRID),
        "n_points_matched": n_exact,
        "n_points_missing": n_missing,
        "note": ("CSV column names follow the ORIGINAL task convention: Q = self "
                 "overlap (= paper Q), q = inter-replica overlap (= paper q). "
                 "Coordinates exist does NOT mean they passed this task's "
                 "accuracy review (PLAN Sec. 2)."),
    }
    common.write_csv(common.P("data", "reference_index.csv"),
                     ["Delta", "dF", "src_row"] + FIELDS, out_rows, meta)
    common.write_meta_md(common.P("data", "reference_index.csv.meta.md"), meta)
    common.write_csv(common.P("data", "reference_npz_check.csv"),
                     ["Delta", "dF", "npz_Delta", "npz_dF", "dAcc", "dDm2", "dDp2",
                      "dM", "dQ", "dq", "max_abs_rel", "ok"],
                     chk_rows, dict(meta, purpose="CSV vs NPZ consistency at the 60 coordinates"))
    common.write_json(common.P("data", "source_hashes.json"), hashes,
                      dict(script="scripts/build_reference.py", created=common.now_iso()))

    print("[build_reference] matched %d/%d coordinates, missing %d"
          % (n_exact, len(DELTA_GRID) * len(DF_GRID), n_missing), flush=True)
    if chk_rows:
        mx = max(r[10] for r in chk_rows)
        nbad = sum(1 for r in chk_rows if r[11] == 0)
        print("[build_reference] CSV-vs-NPZ max abs relative difference: %.3e; "
              "points failing 1e-9: %d" % (mx, nbad), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
