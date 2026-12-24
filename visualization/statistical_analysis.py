"""Advanced statistical views: PCA, clustering, outliers, regime tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from indpensim_utils import batch_regime
from visualization.data import DatasetEngine
from visualization.style import CATEGORICAL, PALETTE, add_subtitle, apply_style, regime_color, save_figure, short_label
from visualization.process_analysis import _pick_columns


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    schema = engine.schema
    cols = _pick_columns(schema.process_columns, limit=8)
    usecols = [schema.batch_column] + cols
    sample = engine.reservoir_sample(usecols, engine.config.scatter_sample_rows, seed=7)
    sample["regime"] = pd.to_numeric(sample[schema.batch_column], errors="coerce").apply(batch_regime)

    _process_pca(sample, cols, out_dir, catalog, dpi)
    _clustering(sample, cols, out_dir, catalog, dpi)
    _outliers(sample, cols[0], out_dir, catalog, dpi)
    _regime_tests(sample, cols[:4], out_dir, catalog, dpi)


def _process_pca(sample, cols, out_dir, catalog, dpi) -> None:
    X = sample[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    mask = np.isfinite(X).all(axis=1)
    X = X[mask]
    reg = sample.loc[mask, "regime"]
    if len(X) < 50:
        return
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    scores = pca.fit_transform(Xs)
    loadings = pca.components_.T

    fig, ax = plt.subplots(figsize=(9, 6))
    for regime in reg.unique():
        m = reg == regime
        ax.scatter(scores[m, 0], scores[m, 1], s=14, alpha=0.45, label=regime, c=regime_color(regime), rasterized=True)
    for i, col in enumerate(cols):
        ax.arrow(0, 0, loadings[i, 0] * 3, loadings[i, 1] * 3, color=PALETTE["navy"], alpha=0.5, head_width=0.03)
        ax.annotate(
            short_label(col).split(" (")[0], (loadings[i, 0] * 3.2, loadings[i, 1] * 3.2), fontsize=8,
            ha="center", bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA biplot (process variables)")
    add_subtitle(ax, f"Reservoir sample n={len(X):,}; loadings scaled for display")
    ax.legend(fontsize=7)
    save_figure(fig, out_dir, "process_pca_biplot", dpi=dpi, catalog=catalog, meta=_meta(
        "Process PCA biplot", ", ".join(short_label(c) for c in cols),
        f"Sample n={len(X):,}", "Standardize + PCA(2)",
        "Shows multivariate process structure and variable contributions.",
        "Sample-based PCA; biplot arrows are scaled for readability.",
    ))


def _clustering(sample, cols, out_dir, catalog, dpi) -> None:
    X = sample[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(X) < 200:
        return
    Xs = StandardScaler().fit_transform(X.to_numpy())
    k = 4
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
    pca = PCA(n_components=2, random_state=42)
    pts = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster, color in zip(range(k), CATEGORICAL[1:]):
        m = labels == cluster
        ax.scatter(pts[m, 0], pts[m, 1], color=color, s=12, alpha=0.5, label=f"Cluster {cluster + 1}", rasterized=True)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"K-means clustering (k={k}) in process PCA space")
    add_subtitle(ax, f"Exploratory only; k chosen to mirror four operating regimes; n={len(X):,} sample")
    ax.legend()
    save_figure(fig, out_dir, "process_clustering", dpi=dpi, catalog=catalog, meta=_meta(
        "K-means exploration", "Process PCA coordinates",
        "Reservoir sample", f"KMeans k={k}",
        "Hypothesis-generating clusters; not validated fault taxonomy.",
        "Cluster count is not optimized; not ground-truth fault labels.",
    ))


def _outliers(sample, col, out_dir, catalog, dpi) -> None:
    y = pd.to_numeric(sample[col], errors="coerce").dropna()
    z = np.abs(stats.zscore(y))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(z, bins=50, kde=True, ax=ax, color=PALETTE["blue"])
    ax.axvline(3, color=PALETTE["coral"], ls="--", label="|z| = 3")
    ax.set_xlabel("|z-score|")
    ax.set_title(f"Outlier distribution ({short_label(col)})")
    add_subtitle(ax, f"Global z-scores on reservoir sample (n={len(y):,})")
    ax.legend()
    save_figure(fig, out_dir, "outlier_distribution", dpi=dpi, catalog=catalog, meta=_meta(
        "Univariate outlier screen", short_label(col),
        f"Sample n={len(y):,}", "Z-score on sample",
        "Highlights extreme observations for manual review; not anomaly detection performance.",
    ))


def _regime_tests(sample, cols, out_dir, catalog, dpi) -> None:
    records = []
    for col in cols:
        groups = []
        names = []
        for regime in sample["regime"].unique():
            vals = pd.to_numeric(sample.loc[sample["regime"] == regime, col], errors="coerce").dropna()
            if len(vals) > 10:
                groups.append(vals)
                names.append(regime[:20])
        if len(groups) >= 2:
            stat, p = stats.kruskal(*groups)
            records.append({"variable": short_label(col), "kruskal_H": stat, "p_value": p})
    if not records:
        return
    res = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(res["variable"], -np.log10(res["p_value"].clip(lower=1e-300)), color=PALETTE["purple"])
    ax.set_ylabel("−log10(p)  (Kruskal–Wallis)")
    ax.set_title("Statistical comparison across operating regimes")
    add_subtitle(ax, "Non-parametric test on reservoir sample; exploratory significance only")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha="right")
    save_figure(fig, out_dir, "regime_statistical_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime comparison tests", "Kruskal–Wallis across regimes",
        "Reservoir sample", "scipy.stats.kruskal",
        "Indicates whether distributions differ by regime; not causal inference.",
        "Multiple tests without correction; treat as exploratory.",
    ))


def _meta(title, variables, subset, prep, interp, limits="") -> dict:
    return {
        "title": title, "purpose": interp, "variables": variables, "subset": subset,
        "preprocessing": prep, "interpretation": interp, "limitations": limits or "",
    }
