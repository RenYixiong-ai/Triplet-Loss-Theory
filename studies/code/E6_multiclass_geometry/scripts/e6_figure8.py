"""Reproduce Fig. 8 from the archived summary and the clean centroid measurements."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig_e6_fig8')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
CONFIG = HERE.parents[1] / 'config/figure8.json'
STYLES = {
    'clean': ('Clean', '#25282b', 'o', '-'),
    'gaussian': (r'Gaussian, $\sigma=0.2$', '#0072B2', 's', '--'),
    'fgsm': (r'FGSM, $\varepsilon=0.2$', '#D55E00', '^', '-.'),
    'min_sq': (r'Closest centroids, $C_{\min}^2$ (clean)', '#008166', 'D', '-'),
    'ce': ('CE baseline', '#7b3294', None, '--'),
}


def style(key):
    _, color, marker, ls = STYLES[key]
    out = dict(color=color, marker=marker, ls=ls, lw=1.15)
    if marker is not None:
        out.update(ms=3.35, markerfacecolor='white', markeredgewidth=.85)
    return out


def draw(cfg):
    sm = np.load(ROOT / cfg['archive'] / 'summary/summary.npz')
    frame = pd.read_csv(ROOT / cfg['data'] / 'clean_geometry.csv')
    ce = {}
    ce_path = cfg.get('ce_baseline')
    if ce_path:
        ce_frame = pd.read_csv(ROOT / ce_path)
        ce = {row.dataset: (float(row.mean_acc), float(row.sd_acc))
              for row in ce_frame.itertuples()}
    grid = sm['dF']
    cols = ['Acc', 'Dminus2', 'Dplus2', 'Dminus2']
    titles = ['Accuracy', r'Inter-class $D_-^2$', r'Intra-class $D_+^2$', 'Clean distances']
    plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 8.7,
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#596169', 'axes.linewidth': .65})
    fig, axes = plt.subplots(2, 4, figsize=(7.65, 3.94), sharex=True)
    fig.subplots_adjust(left=.074, right=.992, bottom=.208, top=.926, wspace=.30, hspace=.30)
    for row, name in enumerate(cfg['datasets']):
        idx = list(sm['datasets']).index(name)
        group = frame.loc[frame.dataset == name].groupby('dF')
        np.testing.assert_array_equal(group.size().index, grid)
        np.testing.assert_array_equal(group.size(), sm['n'][idx])
        for j, field in enumerate(['acc', 'Dm', 'Dp']):
            np.testing.assert_allclose(group[field].mean(), sm['mean'][idx, 0, j], atol=cfg['agreement_atol'])
        for col, (field, title) in enumerate(zip(cols, titles)):
            ax = axes[row, col]
            ax.set_title(f'({chr(97 + 4*row + col)})  {title}', loc='left',
                         fontsize=9.3, fontweight='bold', pad=5)
            ax.set_xlim(-.16, 4.66)
            ax.set_xticks(range(5))
            ax.set_ylim([(-.025, 1.04), (-.04, 2.38), (-.025, 1.86), (-.115, 2.38)][col])
            ax.set_yticks([np.arange(0, 1.01, .2), np.arange(0, 2.1, .5),
                           np.arange(0, 1.81, .4), np.arange(0, 2.1, .5)][col])
            ax.tick_params(length=2.5, width=.6, pad=2, labelsize=8.1)
            ax.grid(axis='y', color='#dce1e5', lw=.5)
            ax.axvline(20/9, color='.43', ls=':', lw=.9, zorder=1)
            if col == 0:
                ax.axhline(.1, color='.55', ls='--', lw=.75, zorder=1)
                ax.set_ylabel(name, fontsize=9.3)
                if name in ce:
                    mean, sd = ce[name]
                    ax.axhspan(mean - sd, mean + sd, color=STYLES['ce'][1],
                               alpha=.10, lw=0, zorder=1)
                    ax.axhline(mean, color=STYLES['ce'][1], ls='--',
                               lw=1.05, zorder=2)
            if col == 3:
                ax.text(3.5, 1.79, r'$D_-^2$', ha='center', color=STYLES['clean'][1], fontsize=9.3)
                ax.text(3.5, .25, r'$C_{\min}^2$', ha='center', color=STYLES['min_sq'][1], fontsize=9.3)
            if row == 1:
                ax.set_xlabel(r'$d_{\rm F}$', fontsize=9.3, labelpad=1)
            for key in (['clean', 'min_sq'] if col == 3 else ['clean', 'gaussian', 'fgsm']):
                if key == 'min_sq':
                    m, s = group.min_sq.mean(), group.min_sq.std(ddof=1)
                else:
                    pos = (idx, list(sm['conditions']).index(key), list(sm['obs']).index(field))
                    m, s = sm['mean'][pos], sm['sd'][pos]
                ax.errorbar(grid, m, yerr=s, elinewidth=.75, capsize=1.55, zorder=3, **style(key))
    handles = [Line2D([], [], label=value[0], **style(key)) for key, value in STYLES.items()]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8.1,
               handlelength=2.2, handletextpad=.55, columnspacing=1.6, borderaxespad=0,
               bbox_to_anchor=(.5, .038))
    return fig


if __name__ == '__main__':
    cfg = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG).read_text())
    fig = draw(cfg)
    out = ROOT / cfg['figures']
    out.mkdir(parents=True, exist_ok=False)
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'fig8_geometry_E6.{ext}', bbox_inches='tight', pad_inches=.04, dpi=300)
