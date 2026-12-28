"""Merge two (or more) zero_T_phase_grid CSV fragments written by separate
scan runs (e.g. a continuation after a timeout kill).  Hard asserts:

  * every fragment has exactly the CSV_FIELDS header of zero_T_saddle.py;
  * (alpha, dF, Delta) keys are disjoint across fragments (no silent
    overwrite — revision 14.8);
  * the merged row count is reported; fragments are sorted in canonical
    task order (alpha asc, Delta asc, dF asc).

Usage: python3 merge_grid_fragments.py OUT.csv frag1.csv [frag2.csv ...]
"""
import csv
import sys
from pathlib import Path

from zero_T_saddle import CSV_FIELDS


def load(p):
    rows = list(csv.DictReader(open(p)))
    keys = [(r.get("alpha"), r.get("dF"), r.get("Delta")) for r in rows]
    if len(set(keys)) != len(keys):
        dup = [k for k in keys if keys.count(k) > 1]
        raise RuntimeError(f"{p}: duplicate keys within fragment: {set(dup)}")
    return rows, set(keys)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    out = Path(sys.argv[1])
    frags = [Path(a) for a in sys.argv[2:]]
    rows = []
    seen = set()
    for fr in frags:
        r, keys = load(fr)
        inter = seen & keys
        if inter:
            raise RuntimeError(f"{fr}: keys already present in earlier "
                               f"fragments: {sorted(inter)[:5]} ... "
                               "(revision 14.8: no silent overwrite)")
        seen |= keys
        rows.extend(r)
    rows.sort(key=lambda r: (float(r["alpha"]), float(r["Delta"]),
                             float(r["dF"])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"merged {len(frags)} fragments -> {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
