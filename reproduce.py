"""Replot the nine data figures offline, keeping source inputs read-only."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
E1 = Path("studies/code/E1_quadrature_convergence")
E2 = Path("studies/code/E2_zero_temperature")
E3 = Path("studies/code/E3_phase_diagram")
E6 = Path("studies/code/E6_multiclass_geometry")
ROBUST = Path("fig/rs_robustness_alpha_0p3")

# Each row defines one command and the final plots to collect. The E2 program
# also draws two auxiliary diagnostics that are not numbered as main figures.
JOBS = [
    (E2, ["scripts/e2_manuscript.py", "--config", "config/manuscript_r1_m1_style.json"],
     {2: "fig2_margin_sections_E2", 7: "fig7_gaussian_comparison_E2"}),
    (ROBUST, ["scripts/make_robustness_figure.py"],
     {3: "rs_alpha_0p3_gaussian_robustness", 4: "rs_alpha_0p3_fgsm_robustness"}),
    (E3, ["scripts/e3_make_figure_phase_combined.py"], {5: "fig_phase_combined_E3"}),
    (E1, ["scripts/e1_plot_at_overlay.py", "--config", "config/at_overlay_clean_20261228.json"],
     {6: "fig22_at_overlay_clean_E1"}),
    (E6, ["scripts/e6_figure8.py", "config/figure8_ce.json"], {8: "fig8_geometry_E6"}),
    (E6, ["scripts/e6_replot_image_fgsm_df3.py"], {9: "image_fgsm_response"}),
    (E6, ["scripts/e6_replot_image_gaussian_df3.py"], {10: "image_gaussian_response"}),
]


def reproduce(numbers, output):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="triplet-") as tmp:
        work = Path(tmp)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"),
                   PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(work / "cache"))
        # Copy only scripts and configs. Never pick up a local run or checkpoint.
        for folder in ("fig", "studies/code"):
            for file in (ROOT / folder).rglob("*"):
                rel = file.relative_to(ROOT)
                if file.suffix == ".py" or (file.suffix == ".json" and "config" in rel.parts):
                    dest = work / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
        shutil.copytree(ROOT / "reference", work, dirs_exist_ok=True)
        for package, args, products in JOBS:
            if not numbers.intersection(products):
                continue
            print("Running", package / args[0], flush=True)
            subprocess.run([sys.executable, *args], cwd=work / package, env=env, check=True)
            for n, stem in products.items():
                if n not in numbers:
                    continue
                for suffix in ["pdf", "png"]:
                    path, = work.rglob(f"{stem}.{suffix}")
                    shutil.copyfile(path, output / f"fig{n:02d}.{suffix}")
            if package == E2:
                audit, = work.glob("studies/data/processed/E2*/**/run.json")
                shutil.copyfile(audit, output / "margin_audit.json")
        print(f"Saved {len(numbers)} figures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, choices=range(2, 11), default=range(2, 11))
    parser.add_argument("--output", type=Path, default=ROOT / "build/figures")
    args = parser.parse_args()
    reproduce(set(args.figures), args.output)
