"""Continue an interrupted zero_T_phase_grid scan: computes ONLY the
(alpha, Delta) tasks whose 33 dF-rows are missing from an existing CSV
fragment, writing a NEW fragment file.  Merge afterwards with
merge_grid_fragments.py (key-disjointness is asserted there).

Same solver parameters as the original production scan (GH-8, tau=0.02,
n_samples=8192, tol=2e-4, procs=8, no cross-task warm start).
"""
import argparse
import csv
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from zero_T_saddle import CSV_FIELDS, solve_row

DATA = Path(__file__).resolve().parent.parent / "data"


def missing_tasks(existing, alphas, delta_min, delta_max, delta_n):
    rows = list(csv.DictReader(open(existing)))
    c = Counter((r["alpha"], float(r["Delta"])) for r in rows)
    todo = []
    for alpha in alphas:
        for i in range(delta_n):
            D = round(delta_min + i * (delta_max - delta_min) / (delta_n - 1), 10)
            if c[(str(alpha), D)] < 33:
                todo.append((alpha, D))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    ap.add_argument("--dF", type=float, nargs=3, default=[0, 4, 33])
    ap.add_argument("--Delta", type=float, nargs=3, default=[0.1, 2.5, 25])
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--n-samples", type=int, default=8192)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--n-gh", type=int, default=8)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=str(DATA / "scratch" /
                                        "zero_T_phase_grid_cont.csv"))
    args = ap.parse_args()

    todo = missing_tasks(args.existing, args.alpha, *args.Delta)
    if not todo:
        print("nothing to do: grid complete")
        return 0
    dF_list = np.linspace(args.dF[0], args.dF[1], int(args.dF[2]))
    tasks = [(float(a), float(D), dF_list, args.lam, args.m, args.tau,
              args.n_samples, args.tol, None, True, args.n_gh)
             for a, D in todo]
    print(f"continuing {len(todo)} tasks: {todo[:6]} ...")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.procs) as ex:
            for i, rrows in enumerate(ex.map(solve_row, tasks)):
                for row in rrows:
                    writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
                f.flush()
                print(f"[{i+1}/{len(todo)}] done, t={time.time()-t0:.0f}s",
                      flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
