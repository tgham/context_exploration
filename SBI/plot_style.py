"""Shared matplotlib style for the SBI figures, matching the rcParams in
analysis.ipynb. Import this module before creating any figure."""
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,          # embed fonts as real text, not outlines
    "svg.fonttype": "none",      # same for SVG: keep text editable
    "font.family": "Arial",
    "font.size": 16,
    "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.linewidth": 0.6,
    # "savefig.transparent": True, # no white box behind panels
    "axes.unicode_minus": False,
    # Math-text symbols ($\lambda$, $W$, ...) in Arial too, not DejaVu
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})

# Explicit sizes for text the rcParams don't cover
LABEL_FONTSIZE = 14
TICK_FONTSIZE = 14
TITLE_FONTSIZE = 14
ANNOT_FONTSIZE = 12              # in-panel text (stats, confusion-matrix cells)
