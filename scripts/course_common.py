"""Shared helpers for the course-method analyses (course_*.py scripts).

Everything here is small on purpose: paths, data loading, one figure style,
and the extra sequence representations motivated by the exploratory analysis.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "course"
FIG_PNG = ROOT / "results" / "figures" / "course"
FIG_PDF = ROOT / "paper" / "figures"
SEED = 42
SOURCES = (1, 2, 3)

# Same per-source colours as the original paper figures.
COLORS = {1: "#3E7CB1", 2: "#CD7849", 3: "#168783"}
NAVY = "#17365B"
GREY = "#7F7F7F"


def set_style():
    """MATLAB-like axes: black box, outward ticks, Computer Modern math labels."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.labelcolor": "black",
        "axes.titleweight": "bold",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.top": False,
        "ytick.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.dpi": 110,
    })


def titled(ax, letter, text):
    """Panel title of the form '(a) text'."""
    ax.set_title(f"({letter}) {text}")


def save(fig, stem):
    """Write a PNG for the README/report and a PDF for the LaTeX paper."""
    FIG_PNG.mkdir(parents=True, exist_ok=True)
    FIG_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG / f"{stem}.png")
    fig.savefig(FIG_PDF / f"{stem}.pdf")
    plt.close(fig)


def load():
    """Return raw bits X (6000x100, uint8), labels y, and the saved split."""
    feats = np.load(DATA / "features.npz")
    split = np.load(DATA / "split_indices.npz")
    return feats["X_raw"].astype(np.uint8), feats["y"], split["train_idx"], split["test_idx"]


# ----------------------------------------------------------------------------
# Representations
# ----------------------------------------------------------------------------
# Positions are 1-based in the paper. Index 0 is position 1 (odd), index 1 is
# position 2 (even), so a 100-bit row splits into 50 (odd, even) pairs.

PAIR_NAMES = ("00", "01", "10", "11")


def odd_even(X):
    """Fraction of ones at odd and even positions: (n, 2)."""
    return np.c_[X[:, 0::2].mean(1), X[:, 1::2].mean(1)]


def pair_counts(X):
    """Counts of the four (odd, even) bit pairs in each row: (n, 4), rows sum to 50."""
    code = 2 * X[:, 0::2].astype(int) + X[:, 1::2]
    return np.stack([(code == k).sum(1) for k in range(4)], axis=1)


def autocorr(X, max_lag=16):
    """Sample autocorrelation of the +/-1 sequence at lags 1..max_lag: (n, max_lag)."""
    s = 2.0 * X - 1.0
    s = s - s.mean(1, keepdims=True)
    var = (s ** 2).mean(1)
    var[var == 0] = 1.0
    return np.stack([(s[:, :-k] * s[:, k:]).mean(1) / var for k in range(1, max_lag + 1)], axis=1)


def periodogram(X):
    """Power spectrum |DFT|^2 / n of the mean-removed +/-1 sequence: (n, 51)."""
    s = 2.0 * X - 1.0
    s = s - s.mean(1, keepdims=True)
    return np.abs(np.fft.rfft(s, axis=1)) ** 2 / X.shape[1]


def signal_features(X):
    """Signal-processing summary in the spirit of the Ch.12 modulation example."""
    ac = autocorr(X, 8)
    P = periodogram(X)
    n = X.shape[1]
    freqs = np.fft.rfftfreq(n)
    centroid = (P[:, 1:] * freqs[1:]).sum(1) / np.maximum(P[:, 1:].sum(1), 1e-12)
    zero_cross = (np.diff(X.astype(int), axis=1) != 0).mean(1)
    return np.c_[X.mean(1), ac, P[:, -1], P[:, 1:6].mean(1), centroid, zero_cross]


SIGNAL_NAMES = (["f1"] + [f"acf{k}" for k in range(1, 9)]
                + ["P_nyquist", "P_low", "spec_centroid", "zero_cross"])


def fmt_ci(mean, lo, hi, digits=3):
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
