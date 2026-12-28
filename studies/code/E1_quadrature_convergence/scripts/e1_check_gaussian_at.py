"""Check the AT signs at the Gaussian comparison points without modifying the traces."""
import csv
import json
import platform
from datetime import datetime
from pathlib import Path

from e1_extend_zt_at import read, ref, solve, state


def key(row):
    return tuple(float(row[k]) for k in ("alpha", "Delta", "dF"))


def main():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config" /
                      "gaussian_at_check_20261228.json").read_text())
    out = ref.DATA_ROOT / cfg["output"]
    if out.exists():
        raise SystemExit("Choose a new output tag to preserve the previous check.")
    source = ref.DATA_ROOT / cfg["zero"]
    run = json.loads((source / "run.json").read_text())
    if run["model"] != ref.MODEL or run["node"] != ref.NODE or run["tol"] != ref.TOL:
        raise ValueError("Zero-temperature settings differ from the source trace.")
    v, w = ref.core.make_nodes(**run["node"])
    ft = {key(x): x for x in read(ref.DATA_ROOT.parent / cfg["finite"])}
    zt = {key(x): x for x in read(source / "zt_at_line_profile.csv") if x["stage"] == "grid"}
    with (ref.DATA_ROOT.parent / cfg["comparison"]).open() as fh:
        comparison = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    for x in comparison:
        if any(float(x[k + "_b20"]) != float(ft[key(x)][k]) for k in ("Acc", "Dm2", "Dp2")):
            raise ValueError(f"Finite-temperature reference mismatch at {key(x)}")
    rows = []
    for a, d, f in sorted(set(map(key, comparison))):
        finite, zero = ft[a, d, f], zt[a, d, f]
        original = zero["status"]
        if original != "ok":
            prev = zt[a, round(d + run["dstep"], 6), f]
            if prev["status"] != "ok":
                raise ValueError(f"No converged neighbour at {(a,d,f)}")
            zero = solve(a, f, d, state(prev), v, w, None, run, "reverse")
        rows.append(dict(alpha=a, Delta=d, dF=f, ft_converged=finite["converged"],
                         lamAT=finite["lamAT"], initial_status=original, status=zero["status"],
                         method=zero["method"], lamAT0=zero["lamAT0"], residual=zero["residual"],
                         M=zero["M"], q=zero["q"], chi=zero["chi"]))
    out.mkdir()
    with (out / "gaussian_at.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(cfg, date=datetime.now().astimezone().isoformat(), script=Path(__file__).name,
                check_id="R1-M5, R2-Q7", beta=20, python=platform.python_version(),
                grid={k: sorted({r[k] for r in rows}) for k in ("alpha", "Delta", "dF")},
                retry="One grid step from higher Delta, using e1_extend_zt_at.solve",
                zero_settings={k: run[k] for k in ("model", "node", "env_seed", "env_kw",
                              "tol", "dstep", "warm_iterations", "polish_evaluations")})
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(rows), "points,", sum(x["initial_status"] != "ok" for x in rows), "retried")
    for k in ("lamAT", "lamAT0"):
        print(k, "positive at", sum(float(x[k]) > 0 for x in rows), "points")


if __name__ == "__main__":
    main()
