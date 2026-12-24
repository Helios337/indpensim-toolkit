"""Raman spectroscopy visualizations with chunked full-channel statistics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from indpensim_utils import batch_regime
from visualization.data import DatasetEngine
from visualization.style import PALETTE, REGIME_COLORS, add_subtitle, apply_style, regime_color, save_figure


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    channels, mean, std = engine.compute_raman_mean_std()

    _example_spectrum(engine, channels, out_dir, catalog, dpi)
    _mean_with_band(channels, mean, std, out_dir, catalog, dpi)
    _batch_compare(engine, channels, out_dir, catalog, dpi)
    _spectral_heatmap(engine, channels, out_dir, catalog, dpi)
    _regime_variation(engine, mean, out_dir, catalog, dpi)
    _pca_analysis(engine, out_dir, catalog, dpi)
    _variability_hist(std, out_dir, catalog, dpi)


def _example_spectrum(engine: DatasetEngine, channels: np.ndarray, out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    bid = engine.config.representative_batches[0]
    df = engine.extract_batch(bid, [schema.time_column] + schema.raman_columns)
    if df.empty:
        return
    row_idx = min(100, len(df) - 1)
    row = pd.to_numeric(df.iloc[row_idx][schema.raman_columns], errors="coerce").to_numpy()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(channels, row, color=PALETTE["purple"], lw=0.8)
    ax.set_xlabel("Raman channel")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(f"Raman spectrum (batch {bid}, t≈{df.iloc[row_idx][schema.time_column]:.1f} h)")
    add_subtitle(ax, "Single observation; channel axis uses dataset column indices")
    save_figure(fig, out_dir, "raman_example_spectrum", dpi=dpi, catalog=catalog, meta=_meta(
        "Example Raman spectrum", "All 2,200 channels",
        f"Batch {bid}, one row index {row_idx}", "Sorted channel numbers",
        "Illustrates spectral shape at a fixed process time.",
    ))


def _mean_with_band(channels, mean, std, out_dir, catalog, dpi) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(channels, mean, color=PALETTE["navy"], lw=1.0, label="Mean intensity")
    ax.fill_between(channels, mean - std, mean + std, color=PALETTE["blue"], alpha=0.25, label="±1 SD")
    ax.set_xlabel("Raman channel")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Mean Raman spectrum with variability band")
    add_subtitle(ax, "Full-dataset mean ± sample SD (all 113,935 observations, 2,200 channels)")
    ax.legend(loc="upper right")
    save_figure(fig, out_dir, "raman_mean_spectrum", dpi=dpi, catalog=catalog, meta=_meta(
        "Population mean spectrum", "2,200 channels",
        "All rows", "Two-pass incremental mean/std",
        "Captures typical spectral envelope; SD band shows channel-wise spread across all batches.",
        "Not a confidence interval; uses population SD across rows.",
    ))


def _batch_compare(engine, channels, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    targets = set(engine.config.representative_batches)
    n_ch = len(schema.raman_columns)
    sums = {b: np.zeros(n_ch, dtype=np.float64) for b in targets}
    counts = {b: 0 for b in targets}
    usecols = [schema.batch_column] + schema.raman_columns
    for chunk in engine.iter_chunks(usecols=usecols, chunksize=2000):
        batch = pd.to_numeric(chunk[schema.batch_column], errors="coerce")
        vals = chunk[schema.raman_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        for bid in targets:
            mask = (batch == bid).to_numpy()
            if not mask.any():
                continue
            sums[bid] += np.nansum(vals[mask], axis=0)
            counts[bid] += int(mask.sum())
    fig, ax = plt.subplots(figsize=(10, 5))
    for bid in engine.config.representative_batches:
        if counts.get(bid, 0) == 0:
            continue
        batch_mean = sums[bid] / counts[bid]
        ax.plot(channels, batch_mean, lw=1.0, color=regime_color(batch_regime(bid)), label=f"Batch {bid}, {batch_regime(bid)}")
    ax.set_xlabel("Raman channel")
    ax.set_ylabel("Mean intensity per batch (a.u.)")
    ax.set_title("Raman spectra compared across selected batches")
    add_subtitle(ax, "Batch mean spectrum (all time points in batch)")
    ax.legend()
    save_figure(fig, out_dir, "raman_batch_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Inter-batch spectral means", "Representative batches",
        "All observations within each batch", "Per-batch channel means",
        "Reveals batch/regime-specific spectral offsets.",
    ))


def _spectral_heatmap(engine, channels, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    bid = engine.config.representative_batches[1]
    df = engine.extract_batch(bid, [schema.time_column] + schema.raman_columns)
    if df.empty:
        return
    time = pd.to_numeric(df[schema.time_column], errors="coerce").to_numpy()
    mat = df[schema.raman_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    n_bins = engine.config.raman_heatmap_time_bins
    edges = np.linspace(time.min(), time.max(), n_bins + 1)
    rows = []
    t_centers = []
    for i in range(n_bins):
        mask = (time >= edges[i]) & (time < edges[i + 1] if i < n_bins - 1 else time <= edges[i + 1])
        if not mask.any():
            continue
        rows.append(np.nanmean(mat[mask], axis=0))
        t_centers.append(0.5 * (edges[i] + edges[i + 1]))
    heat = np.vstack(rows)
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(
        heat, aspect="auto", origin="lower",
        extent=[channels[0], channels[-1], t_centers[0], t_centers[-1]],
        cmap="magma",
    )
    ax.grid(False)
    ax.set_xlabel("Raman channel")
    ax.set_ylabel("Process time (h)")
    ax.set_title(f"Raman spectral heatmap (batch {bid})")
    add_subtitle(ax, f"Time axis binned into {len(t_centers)} windows; channel axis complete 201–2400")
    fig.colorbar(im, ax=ax, label="Mean intensity (a.u.)")
    save_figure(fig, out_dir, "raman_spectral_heatmap", dpi=dpi, catalog=catalog, meta=_meta(
        "Time–channel intensity map", f"Batch {bid}",
        "Single batch", f"Time-bin mean spectra, {len(t_centers)} bins",
        "Shows when spectral features evolve during fermentation.",
        "Time-aggregated bins; not single-scan resolution.",
    ))


def _regime_variation(engine, global_mean, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    usecols = [schema.batch_column] + schema.raman_columns
    per_batch_sum: dict[int, float] = {}
    per_batch_count: dict[int, int] = {}
    for chunk in engine.iter_chunks(usecols=usecols, chunksize=2000):
        batch = pd.to_numeric(chunk[schema.batch_column], errors="coerce")
        row_mean = chunk[schema.raman_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        for b in batch.dropna().unique():
            bi = int(b)
            mask = batch == b
            per_batch_sum[bi] = per_batch_sum.get(bi, 0.0) + float(row_mean[mask].sum())
            per_batch_count[bi] = per_batch_count.get(bi, 0) + int(mask.sum())
    regime_means: dict[str, list[float]] = {}
    for bi, total in per_batch_sum.items():
        r = batch_regime(bi)
        regime_means.setdefault(r, []).append(total / per_batch_count[bi])
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [{"regime": r, "mean_intensity": v} for r, vals in regime_means.items() for v in vals]
    sns.boxplot(data=pd.DataFrame(data), x="regime", y="mean_intensity", hue="regime", ax=ax, palette=REGIME_COLORS, legend=False)
    ax.set_xlabel("Operating regime")
    ax.set_ylabel("Mean intensity (a.u.)")
    ax.axhline(global_mean.mean(), color=PALETTE["coral"], ls="--", label="Global channel mean (scalar)")
    ax.set_title("Raman mean intensity variation across operating regimes")
    add_subtitle(ax, "Per-batch scalar: mean across all channels and times (exploratory summary)")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
    ax.legend()
    save_figure(fig, out_dir, "raman_regime_variation", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime-level spectral intensity", "Scalar batch summary",
        "Batches 1–100", "Per-batch full spectral mean",
        "Summarizes overall spectral brightness shifts; not a full spectral comparison.",
    ))


def _pca_analysis(engine, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    usecols = [schema.time_column, schema.batch_column] + schema.raman_columns
    sample = engine.reservoir_sample(usecols, engine.config.raman_pca_samples, seed=42)
    sample["regime"] = pd.to_numeric(sample[schema.batch_column], errors="coerce").apply(batch_regime)
    X = sample[schema.raman_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    X = np.nan_to_num(X, nan=0.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    n_comp = min(10, Xs.shape[1], Xs.shape[0])
    pca = PCA(n_components=n_comp, random_state=42)
    scores = pca.fit_transform(Xs)

    fig = plt.figure(figsize=(11, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1])
    ax0 = fig.add_subplot(gs[0, 0])
    for regime in sample["regime"].unique():
        mask = sample["regime"] == regime
        ax0.scatter(scores[mask, 0], scores[mask, 1], s=12, alpha=0.5, label=regime, c=regime_color(regime), rasterized=True)
    ax0.set_xlabel("PC1")
    ax0.set_ylabel("PC2")
    ax0.set_title("PCA scores (Raman spectra)")
    add_subtitle(ax0, f"Reservoir sample n={len(sample):,}; standardized 2,200 channels")
    ax0.legend(fontsize=7, loc="best")

    ax1 = fig.add_subplot(gs[0, 1])
    evr = pca.explained_variance_ratio_[:8]
    ax1.bar(range(1, len(evr) + 1), evr * 100, color=PALETTE["teal"])
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance (%)")
    ax1.set_title("PCA explained variance")
    add_subtitle(ax1, "Sample-based PCA; not full-dataset eigen decomposition")
    fig.tight_layout()
    save_figure(fig, out_dir, "raman_pca_analysis", dpi=dpi, catalog=catalog, meta=_meta(
        "Raman PCA", "2,200 channels",
        f"Reservoir n={engine.config.raman_pca_samples}", "Standardize + PCA",
        "Explores low-dimensional structure of spectral variability across regimes.",
        "PCA fit on reservoir sample; explained variance is sample-specific.",
    ))


def _variability_hist(std, out_dir, catalog, dpi) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(std, kde=True, bins=60, ax=ax, color=PALETTE["purple"])
    ax.set_xlabel("Channel standard deviation (a.u.)")
    ax.set_title("Raman spectral variability across channels")
    add_subtitle(ax, "Full-dataset per-channel SD")
    save_figure(fig, out_dir, "raman_variability_distribution", dpi=dpi, catalog=catalog, meta=_meta(
        "Channel-wise variability", "Per-channel SD",
        "All observations", "Two-pass incremental std",
        "Identifies channels with high run-to-run spectral dispersion.",
    ))


def _meta(title, variables, subset, prep, interp, limits="") -> dict:
    return {
        "title": title, "purpose": interp, "variables": variables, "subset": subset,
        "preprocessing": prep, "interpretation": interp, "limitations": limits or "",
    }
