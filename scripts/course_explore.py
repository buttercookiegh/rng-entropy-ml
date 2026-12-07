"""Explore the bitstreams before modelling (Course Ch. 4 statistics + visualisation,
Ch. 12 signal-feature view).

Uses the 4,800 development rows only, so nothing here looks at test labels.

Figures  (results/figures/course/*.png and paper/figures/*.pdf)
  eda_bit_raster      the data as an image, one panel per source
  eda_distributions   ones-count vs Binomial PMF, odd/even boxplots, feature correlations
  eda_structure       autocorrelation, power spectrum, pair patterns, odd/even plane
Tables   (results/course/)
  eda_source_summary.csv, eda_pair_probabilities.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import binom

from course_common import (COLORS, GREY, NAVY, PAIR_NAMES, RESULTS, SOURCES, autocorr,
                           load, odd_even, pair_counts, titled, periodogram, save,
                           set_style)


def longest_run(row):
    edges = np.flatnonzero(np.diff(np.r_[-1, row.astype(int), -1]))
    return np.diff(edges).max()


def bit_raster(X, y):
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 2.6), hspace=0.08, wspace=0.12)
    rng = np.random.default_rng(0)
    for j, k in enumerate(SOURCES):
        Xk = X[y == k]
        rows = Xk[rng.choice(len(Xk), 70, replace=False)]
        ax_top = fig.add_subplot(gs[0, j])
        p = Xk.mean(0)
        t = np.arange(1, 101)
        ax_top.plot(t, p, color=COLORS[k], lw=0.9)
        ax_top.axhline(0.5, color=GREY, lw=0.6, ls="--")
        ax_top.set_xlim(0.5, 100.5)
        ax_top.set_ylim(0.38, 0.72)
        ax_top.set_xticks([])
        ax_top.set_title(f"Source {k}", color=COLORS[k])
        if j == 0:
            ax_top.set_ylabel(r"$\hat P(b_t{=}1)$")
        else:
            ax_top.set_yticklabels([])
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(rows, cmap="Greys", aspect="auto", interpolation="nearest",
                  extent=(0.5, 100.5, 70.5, 0.5))
        ax.set_xlabel(r"bit position $t$")
        if j == 0:
            ax.set_ylabel("sequence")
        else:
            ax.set_yticklabels([])
    save(fig, "eda_bit_raster")


def distributions(X, y):
    ones = X.sum(1)
    oe = odd_even(X)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": (1.25, 1, 1.05), "wspace": 0.5})

    ax = axes[0]
    bins = np.arange(30.5, 81.5, 2)
    grid = np.arange(30, 82)
    for k in SOURCES:
        c = ones[y == k]
        ax.hist(c, bins=bins, density=True, histtype="stepfilled", alpha=0.18, color=COLORS[k])
        ax.hist(c, bins=bins, density=True, histtype="step", lw=1.0, color=COLORS[k],
                label=fr"S{k}: $\hat p={c.mean() / 100:.3f}$")
        ax.plot(grid, binom.pmf(grid, 100, c.mean() / 100), ".", ms=2.5, color=COLORS[k])
    ax.set_xlabel(r"ones per sequence, $\sum_t b_t$")
    ax.set_ylabel("density")
    ax.legend(loc="upper left", fontsize=6.3, handlelength=1.0, frameon=True, framealpha=0.9,
              edgecolor="none")
    titled(ax, "a", "Ones vs. binomial PMF")

    ax = axes[1]
    data, pos, cols = [], [], []
    for j, k in enumerate(SOURCES):
        for i, part in enumerate((0, 1)):
            data.append(oe[y == k, part])
            pos.append(j * 3 + i)
            cols.append(COLORS[k])
    bp = ax.boxplot(data, positions=pos, widths=0.75, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 0.9})
    for patch, c, i in zip(bp["boxes"], cols, range(len(cols))):
        patch.set_facecolor(c)
        patch.set_alpha(0.35 if i % 2 == 0 else 0.85)
    ax.axhline(0.5, color=GREY, lw=0.6, ls="--")
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels(["S1", "S2", "S3"])
    ax.set_ylabel("fraction of ones")
    titled(ax, "b", "Odd (light), even (dark)")

    ax = axes[2]
    runs = np.array([longest_run(r) for r in X])
    trans = (np.diff(X.astype(int), axis=1) != 0).mean(1)
    lag2 = (X[:, :-2] == X[:, 2:]).mean(1)
    F = pd.DataFrame({r"$f_1$": X.mean(1), r"$f_{odd}$": oe[:, 0], r"$f_{even}$": oe[:, 1],
                      r"$T$": trans, r"$A_2$": lag2, r"$L_{max}$": runs})
    C = F.corr().to_numpy()
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(F.columns)))
    ax.set_yticks(range(len(F.columns)))
    ax.set_xticklabels(F.columns, rotation=60, fontsize=7.5)
    ax.set_yticklabels(F.columns, fontsize=7.5)
    for i in range(len(C)):
        for j in range(len(C)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=5.6,
                    color="white" if abs(C[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
    titled(ax, "c", "Feature correlation")
    save(fig, "eda_distributions")

    rows = []
    for k in SOURCES:
        m = y == k
        rows.append({
            "source": k, "n_dev": int(m.sum()),
            "mean_f1": X[m].mean(), "var_count": ones[m].var(ddof=1),
            "binomial_var_count": 100 * X[m].mean() * (1 - X[m].mean()),
            "mean_odd": oe[m, 0].mean(), "mean_even": oe[m, 1].mean(),
            "mean_transition": trans[m].mean(), "mean_longest_run": runs[m].mean(),
        })
    return pd.DataFrame(rows)


def signal_view(X, y, axes, letters="ab"):
    ac = autocorr(X, 16)
    P = periodogram(X)
    freqs = np.fft.rfftfreq(X.shape[1])
    ax = axes[0]
    lags = np.arange(1, 17)
    # White noise with the per-sequence mean removed has E[rho] ~ -1/n.
    band = 1.96 / np.sqrt(100 * (y == 1).sum())
    ax.axhspan(-0.01 - band, -0.01 + band, color=GREY, alpha=0.2, lw=0,
               label="white noise 95%")
    ax.axhline(0, color="black", lw=0.6)
    for j, k in enumerate(SOURCES):
        ax.plot(lags + (j - 1) * 0.18, ac[y == k].mean(0), "o-", ms=3, lw=0.9,
                color=COLORS[k], label=f"Source {k}")
    ax.set_xlabel(r"lag $\ell$")
    ax.set_ylabel(r"mean $\hat\rho(\ell)$")
    ax.legend(fontsize=5.8, loc="upper right", handlelength=1.2, borderaxespad=0.2)
    titled(ax, letters[0], "Autocorrelation")

    ax = axes[1]
    ax.axhline(1.0, color=GREY, lw=0.8, ls="--", label="ideal white noise")
    for k in SOURCES:
        ax.plot(freqs[1:], P[y == k, 1:].mean(0), lw=1.0, color=COLORS[k], label=f"Source {k}")
    ax.annotate("Nyquist peak\n(odd/even\nalternation)", xy=(0.5, P[y == 2, -1].mean()),
                xytext=(0.05, 1.45), fontsize=6.3,
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": NAVY})
    ax.set_xlabel(r"frequency $\nu$ (cycles/bit)")
    ax.set_ylabel(r"power $|S(\nu)|^2/n$")
    ax.set_xlim(0, 0.5)
    titled(ax, letters[1], "Periodogram")


def pairs_view(X, y, axes, letters="cd"):
    C = pair_counts(X) / 50.0
    oe = odd_even(X)
    ax = axes[0]
    width = 0.26
    rows = []
    for j, k in enumerate(SOURCES):
        p = C[y == k].mean(0)
        pa, pb = p[2] + p[3], p[1] + p[3]
        indep = np.array([(1 - pa) * (1 - pb), (1 - pa) * pb, pa * (1 - pb), pa * pb])
        x = np.arange(4) + (j - 1) * width
        ax.bar(x, p, width, color=COLORS[k], label=f"Source {k}")
        ax.plot(x, indep, "_", color="black", ms=7, mew=1.2,
                label="independent" if j == 0 else None)
        corr = (p[3] - pa * pb) / np.sqrt(pa * (1 - pa) * pb * (1 - pb))
        rows.append({"source": k, **{f"p{n}": v for n, v in zip(PAIR_NAMES, p)},
                     "p_odd_one": pa, "p_even_one": pb, "within_pair_corr": corr})
    ax.set_xticks(range(4))
    ax.set_xticklabels(list(PAIR_NAMES))
    ax.set_xlabel(r"pair $(b_{2i-1}, b_{2i})$")
    ax.set_ylabel("probability")
    ax.set_ylim(0, 0.47)
    h, l = ax.get_legend_handles_labels()
    ax.legend([h[l.index("independent")]], ["if independent"], fontsize=5.8, loc="upper left",
              handlelength=1.0)
    titled(ax, letters[0], "Pair patterns")

    ax = axes[1]
    rng = np.random.default_rng(1)
    for k in SOURCES:
        Z = oe[y == k]
        sub = Z[rng.choice(len(Z), 450, replace=False)]
        jitter = rng.uniform(-0.009, 0.009, sub.shape)
        ax.scatter(*(sub + jitter).T, s=3, alpha=0.35, color=COLORS[k], lw=0)
        mu, cov = Z.mean(0), np.cov(Z.T)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(*vecs[:, 1][::-1]))
        for nsig, ls in ((1, "-"), (2, "--")):
            ax.add_patch(Ellipse(mu, *(2 * nsig * np.sqrt(vals[::-1])), angle=ang, fill=False,
                                 color=COLORS[k], lw=1.1, ls=ls))
        ax.plot(*mu, "X", color=COLORS[k], mec="black", mew=0.5, ms=6, label=f"S{k} mean")
    ax.set_xlabel(r"$f_{odd}$")
    ax.set_ylabel(r"$f_{even}$")
    titled(ax, letters[1], "Odd/even plane")
    return pd.DataFrame(rows)


def main():
    set_style()
    X, y, train_idx, _ = load()
    X, y = X[train_idx], y[train_idx]
    RESULTS.mkdir(parents=True, exist_ok=True)
    bit_raster(X, y)
    summary = distributions(X, y)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.5})
    signal_view(X, y, axes[:2])
    pairs = pairs_view(X, y, axes[2:])
    save(fig, "eda_structure")
    summary.to_csv(RESULTS / "eda_source_summary.csv", index=False)
    pairs.to_csv(RESULTS / "eda_pair_probabilities.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
