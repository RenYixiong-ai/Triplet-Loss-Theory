"""Shared plotting style for the figures embedded in the response letter.

The response letter is a single-column A4 document.  All figures are included
at ``width=\\linewidth`` (about 6.22 in).  To make the typography uniform, every
figure is drawn on a canvas of the same width (10.4 in) with the same STIX
font sizes used by the manuscript figures; the PDF is then scaled by the same
factor when LaTeX inserts it, so all labels, ticks and legends end up at the
same physical size.

Use ``apply()`` before creating the axes.  Do not override individual font
sizes unless a panel genuinely has no space; save with the default bbox (no
``bbox_inches='tight'``) so the canvas width stays identical for every figure.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import to_rgb

#: Canvas width shared by every response-letter figure (inches).
FIG_WIDTH = 10.4

#: Deep tab10 cycle used for all figures that do not set colours explicitly.
_TAB10 = plt.get_cmap("tab10").colors
_DEEP = [tuple(0.82 * v for v in to_rgb(c)) for c in _TAB10]

#: STIX typography and axis/grid/legend conventions shared by all figures.
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 12.1,
    "axes.labelsize": 12.9,
    "axes.titlesize": 12.9,
    "axes.titlepad": 6,
    "xtick.labelsize": 11.3,
    "ytick.labelsize": 11.3,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#303945",
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#dce2e8",
    "grid.linewidth": 0.5,
    "grid.alpha": 1.0,
    "legend.frameon": False,
    "legend.fontsize": 11.3,
    "legend.handlelength": 1.8,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "lines.solid_capstyle": "round",
    "lines.linewidth": 1.2,
    "lines.markersize": 5.0,
    "pdf.fonttype": 42,
    "axes.formatter.useoffset": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.prop_cycle": cycler(color=_DEEP),
}


def apply() -> None:
    """Apply the common response-letter plotting style."""
    plt.rcParams.update(STYLE)
