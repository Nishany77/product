"""Shared plotting style: minimal, clean, restrained palette (one accent)."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Restrained palette: muted navy/slate base, single warm accent for "the problem".
INK = "#1f2a37"        # near-black text
SLATE = "#64748b"      # secondary
NAVY = "#27408b"       # primary series
MUTED = "#cbd5e1"      # neutral / context bars
ACCENT = "#b4232a"     # sparing red — used ONLY to flag the key problem/insight
GRID = "#e9edf2"

PALETTE = [NAVY, "#7f9cc9", SLATE, MUTED]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": SLATE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 1.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def savefig(fig, path: str) -> None:
    fig.savefig(path)
    plt.close(fig)
