"""Dimensionality reduction and clustering (Course Ch. 10 PCA, Ch. 11 unsupervised).

Questions
  * How much structure does PCA find in 100 nearly-random bits?
  * Does PCA help a classifier ("model reduction"), and how many components are needed?
  * Without labels, do K-means / GMM / agglomerative clusters line up with the sources?

Development rows only. Outputs:
  results/figures/course/pca_overview.png, clustering.png  (+ PDFs in paper/figures/)
  results/course/pca_components_cv.csv, clustering_scores.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from course_common import (COLORS, GREY, NAVY, RESULTS, SEED, SOURCES, load, odd_even,
                           pair_counts, save, set_style, titled)


def pca_figure(X, y):
    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    evr = pca.explained_variance_ratio_
    # Reference: eigenvalues of the covariance of 100 independent coins (Marchenko-Pastur edge).
    n, d = Z.shape
    mp_edge = (1 + np.sqrt(d / n)) ** 2 / d

    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    ks = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100]
    rows = []
    for k in ks:
        model = make_pipeline(StandardScaler(), PCA(k, random_state=SEED),
                              LogisticRegression(max_iter=2000))
        s = cross_val_score(model, X, y, cv=folds, scoring="f1_macro")
        rows.append({"components": k, "cv_macro_f1": s.mean(), "fold_sd": s.std(ddof=1)})
    curve = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.55})
    ax = axes[0]
    m = np.arange(1, d + 1)
    ax.plot(m, evr, color=NAVY, lw=1.0, label="data")
    ax.axhline(mp_edge, color="crimson", lw=0.8, ls="--", label="pure-noise edge")
    ax.set_xlabel(r"component $m$")
    ax.legend(fontsize=5.8, loc="lower left", handlelength=1.2)
    ax.set_ylim(0, 0.034)
    ax.set_ylabel("explained var. ratio")
    titled(ax, "a", "Scree plot")
    ins = ax.inset_axes([0.33, 0.55, 0.64, 0.4])
    pc1 = pca.components_[0] * np.sign(pca.components_[0].sum())
    pos = np.arange(1, d + 1)
    ins.bar(pos[0::2], pc1[0::2], width=1.0, color="#B8C7D9", label="odd $t$")
    ins.bar(pos[1::2], pc1[1::2], width=1.0, color=NAVY, label="even $t$")
    ins.set_title("PC1 loadings", fontsize=5.8, pad=1.5, fontweight="normal")
    ins.tick_params(labelsize=5.5, length=2)
    ins.set_xticks([1, 50, 100])


    ax = axes[1]
    P = pca.transform(Z)[:, :2]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(P))[:1500]
    for k in SOURCES:
        sel = idx[y[idx] == k]
        ax.scatter(P[sel, 0], P[sel, 1], s=3, alpha=0.45, lw=0, color=COLORS[k], label=f"S{k}")
        ax.plot(*P[y == k, :2].mean(0), "X", color=COLORS[k], mec="black", mew=0.5, ms=7)
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}%)")
    titled(ax, "b", "PC1 vs. PC2")

    ax = axes[2]
    ax.errorbar(curve.components, curve.cv_macro_f1, yerr=curve.fold_sd, fmt="o-", ms=3.5,
                lw=1, color=NAVY, capsize=2)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.set_xticklabels(["1", "3", "10", "30", "100"])
    ax.axhline(1 / 3, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel("components kept")
    ax.set_ylabel("CV macro-F1")
    titled(ax, "c", "PCA + LR")

    ax = axes[3]
    oe = odd_even(X)
    lab = GaussianMixture(3, covariance_type="full", n_init=5, random_state=SEED).fit(
        StandardScaler().fit_transform(oe)).predict(StandardScaler().fit_transform(oe))
    cmap = ["#6C4F9E", "#D9A21B", "#4D4D4D"]
    jit = rng.uniform(-0.009, 0.009, (len(idx), 2))
    for c in range(3):
        sel = lab[idx] == c
        ax.scatter(*(oe[idx][sel] + jit[sel]).T, s=2.5, lw=0, alpha=0.55, color=cmap[c])
    ax.text(0.04, 0.04, f"ARI = {adjusted_rand_score(y, lab):.3f}", transform=ax.transAxes,
            fontsize=7, bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1})
    ax.set_xlabel(r"$f_{odd}$")
    ax.set_ylabel(r"$f_{even}$")
    titled(ax, "d", "GMM, no labels")
    save(fig, "pca_overview")

    loading = pd.DataFrame({"position": np.arange(1, d + 1), "pc1": pca.components_[0],
                            "pc2": pca.components_[1]})
    return curve, evr, loading


def clustering(X, y):
    reps = {
        "PCA (2) of raw bits": PCA(2, random_state=SEED).fit_transform(StandardScaler().fit_transform(X)),
        "Odd/even fractions (2)": StandardScaler().fit_transform(odd_even(X)),
        "Pair-pattern counts (4)": StandardScaler().fit_transform(pair_counts(X)),
    }
    algos = {
        "K-means": lambda F: KMeans(3, n_init=20, random_state=SEED).fit_predict(F),
        "GMM (full cov.)": lambda F: GaussianMixture(3, covariance_type="full", n_init=5,
                                                      random_state=SEED).fit(F).predict(F),
        "Agglomerative (Ward)": lambda F: AgglomerativeClustering(3, linkage="ward").fit_predict(F),
    }
    rows, labels_for_plot = [], {}
    for rname, F in reps.items():
        for aname, fit in algos.items():
            lab = fit(F)
            rows.append({
                "representation": rname, "algorithm": aname,
                "ARI": adjusted_rand_score(y, lab), "NMI": normalized_mutual_info_score(y, lab),
                "silhouette": silhouette_score(F, lab, sample_size=3000, random_state=SEED),
                "davies_bouldin": davies_bouldin_score(F, lab),
                "calinski_harabasz": calinski_harabasz_score(F, lab),
            })
            labels_for_plot[(rname, aname)] = lab
    scores = pd.DataFrame(rows)

    best = scores.sort_values("ARI", ascending=False).iloc[0]
    oe = odd_even(X)
    gmm_lab = labels_for_plot[("Odd/even fractions (2)", "GMM (full cov.)")]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45),
                             gridspec_kw={"wspace": 0.38, "width_ratios": (1, 1, 1.15)})
    rng = np.random.default_rng(3)
    idx = rng.permutation(len(X))[:1500]
    jit = rng.uniform(-0.009, 0.009, (len(idx), 2))
    for k in SOURCES:
        sel = y[idx] == k
        axes[0].scatter(*(oe[idx][sel] + jit[sel]).T, s=3, lw=0, alpha=0.5, color=COLORS[k],
                        label=f"S{k}")
    titled(axes[0], "a", "True sources")
    cmap = ["#6C4F9E", "#D9A21B", "#4D4D4D"]
    for c in range(3):
        sel = gmm_lab[idx] == c
        axes[1].scatter(*(oe[idx][sel] + jit[sel]).T, s=3, lw=0, alpha=0.5, color=cmap[c],
                        label=f"cluster {c + 1}")
    titled(axes[1], "b", "GMM clusters (unlabelled)")
    for ax in axes[:2]:
        ax.set_xlabel(r"$f_{odd}$")
        ax.set_ylabel(r"$f_{even}$")
        ax.legend(fontsize=6.2, markerscale=3, loc="lower right", handletextpad=0.1)

    ax = axes[2]
    piv = scores.pivot(index="representation", columns="algorithm", values="ARI")
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0, vmax=0.3)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([c.split(" ")[0].replace("Agglomerative", "Agglom.") for c in piv.columns],
                       fontsize=7)
    ax.set_yticks(range(piv.shape[0]))
    short = {"PCA (2) of raw bits": "PCA-2", "Odd/even fractions (2)": "odd/even",
             "Pair-pattern counts (4)": "pairs"}
    ax.set_yticklabels([short[r] for r in piv.index], fontsize=7)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iat[i, j]:.3f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
    titled(ax, "c", "Adjusted Rand index")
    save(fig, "clustering")
    return scores, best


def main():
    set_style()
    X, y, train_idx, _ = load()
    X, y = X[train_idx].astype(float), y[train_idx]
    RESULTS.mkdir(parents=True, exist_ok=True)
    curve, evr, loading = pca_figure(X, y)
    scores, best = clustering(X, y)
    curve.to_csv(RESULTS / "pca_components_cv.csv", index=False)
    loading.to_csv(RESULTS / "pca_loadings.csv", index=False)
    scores.to_csv(RESULTS / "clustering_scores.csv", index=False)
    print(f"PC1/PC2 explain {100 * evr[0]:.2f}% / {100 * evr[1]:.2f}% of the variance")
    print(curve.round(4).to_string(index=False))
    print(scores.round(3).to_string(index=False))
    print(f"Best clustering: {best.algorithm} on {best.representation}, ARI={best.ARI:.3f}")


if __name__ == "__main__":
    main()
