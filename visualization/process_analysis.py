"""Process variable exploration and time-series figures."""
from __future__ import annotations

from itertools import cycle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from visualization.data import DatasetEngine
from indpensim_utils import batch_regime
from visualization.style import (
    CATEGORICAL, PALETTE, REGIME_COLORS, add_subtitle, apply_style, regime_color, save_figure, short_label,
)


KEY_PROCESS_NAMES = (
    "Temperature",
    "pH",
    "Dissolved oxygen",
    "Substrate",
    "Penicillin",
    "OUR",
    "Oxygen Uptake",
    "Agitator",
    "Aeration",
    "pressure",
    "CER",
)


def _pick_columns(schema_columns: list[str], limit: int = 12) -> list[str]:
    chosen: list[str] = []
    for token in KEY_PROCESS_NAMES:
        for col in schema_columns:
            if token.lower() in col.lower() and col not in chosen:
                chosen.append(col)
        if len(chosen) >= limit:
            break
    if len(chosen) < limit:
        for col in schema_columns:
            if col not in chosen:
                chosen.append(col)
            if len(chosen) >= limit:
                break
    return chosen[:limit]


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    cfg = engine.config
    schema = engine.schema
    frame = engine.load_process_frame()
    frame["batch_id"] = pd.to_numeric(frame[schema.batch_column], errors="coerce")
    frame["regime"] = frame["batch_id"].apply(batch_regime)

    cols = _pick_columns(schema.process_columns)
    sample = frame.sample(min(cfg.scatter_sample_rows, len(frame)), random_state=42) if len(frame) > cfg.scatter_sample_rows else frame

    _distributions(sample, cols, out_dir, catalog, dpi)
    _violin_box(frame, cols[:6], out_dir, catalog, dpi)
    _correlation_heatmap(frame, cols, out_dir, catalog, dpi)
    _pairplot(sample, cols[:5], out_dir, catalog, dpi)
    _fermentation_trajectories(engine, cols[:6], out_dir, catalog, dpi)
    _multi_panel_batches(engine, cols[:6], cfg.representative_batches, out_dir, catalog, dpi)
    _batch_comparison(engine, cols[0], cfg.representative_batches, out_dir, catalog, dpi)


def _distributions(sample: pd.DataFrame, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.2 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for ax, col in zip(axes, cols):
        vals = pd.to_numeric(sample[col], errors="coerce").dropna()
        sns.histplot(vals, kde=True, ax=ax, color=PALETTE["teal"], edgecolor="white", bins=40)
        ax.set_title(short_label(col), fontsize=10)
        ax.set_xlabel("")
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(f"Distributions of key online process variables (sample of {len(sample):,} rows)",
                 fontweight="semibold", color=PALETTE["navy"])
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_dir, "process_variable_distributions", dpi=dpi, catalog=catalog, meta=_meta(
        "Univariate process distributions", ", ".join(short_label(c) for c in cols),
        f"Sample ≤{len(sample):,} rows", "Gaussian KDE overlay on histogram",
        "Shows typical operating ranges; use for scaling and outlier screening.",
        f"Reservoir sample of {len(sample):,} rows when dataset larger than cap.",
    ))


def _violin_box(frame: pd.DataFrame, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    # The variables have very different scales, so each one gets its own panel.
    order = [regime for regime in REGIME_COLORS if regime in set(frame["regime"])]
    short_names = [regime.split(" (")[0].replace("-", "-\n") for regime in order]
    nrow = int(np.ceil(len(cols) / 3))
    fig, axes = plt.subplots(nrow, 3, figsize=(13, 4 * nrow), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        plot = pd.DataFrame({"regime": frame["regime"], "value": pd.to_numeric(frame[col], errors="coerce")})
        sns.violinplot(
            data=plot, x="regime", y="value", hue="regime", order=order, hue_order=order, ax=ax,
            palette=REGIME_COLORS, density_norm="width", inner="box", cut=0, linewidth=0.8, legend=False,
        )
        ax.set_title(short_label(col))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks(range(len(order)), short_names, fontsize=9)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    fig.suptitle("Process variable distributions across operating regimes", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, out_dir, "process_regime_violin_box", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime comparison", "Selected process columns × regime",
        "All rows loaded for process columns only", "One panel per variable",
        "Highlights systematic shifts between recipe, operator, APC, and fault regimes.",
        "Does not imply causation; confounded by batch-wise operating policy.",
    ))


def _correlation_heatmap(frame: pd.DataFrame, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    numeric = frame[cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr(method="pearson")
    labels = [short_label(c) for c in cols]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, vmin=-1, vmax=1, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Correlation heatmap (online process variables)")
    add_subtitle(ax, f"Pearson correlation on {len(frame):,} rows (process-column subset only)")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=40, ha="right")
    save_figure(fig, out_dir, "process_variable_correlation", dpi=dpi, catalog=catalog, meta=_meta(
        "Pairwise linear associations", "Pearson r among selected process variables",
        f"All {len(frame):,} rows", "Pairwise complete observations",
        "Identifies coupled dynamics (e.g., DO, OUR, off-gas); correlation ≠ causation.",
    ))


def _pairplot(sample: pd.DataFrame, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    plot = sample[cols + ["regime"]].copy()
    for c in cols:
        plot[c] = pd.to_numeric(plot[c], errors="coerce")
    plot["regime"] = plot["regime"].astype(str)
    g = sns.pairplot(
        plot, vars=cols, hue="regime", corner=True, diag_kind="kde", palette=REGIME_COLORS,
        plot_kws={"alpha": 0.25, "s": 8, "linewidth": 0, "rasterized": True},
        height=2.2,
    )
    for ax in g.axes.flat:
        if ax is not None:
            ax.set_xlabel(short_label(ax.get_xlabel()).replace(" ", "\n"), fontsize=9)
            ax.set_ylabel(short_label(ax.get_ylabel()).replace(" ", "\n"), fontsize=9)
    g.fig.suptitle("Pairwise process relationships (sampled)", y=1.02, fontweight="semibold")
    g.savefig(out_dir / "process_pairplot.png", dpi=dpi, bbox_inches="tight")
    g.savefig(out_dir / "process_pairplot.svg", bbox_inches="tight")
    plt.close(g.fig)
    catalog.append({
        "filename_png": "process_pairplot.png",
        "filename_svg": "process_pairplot.svg",
        "subdir": out_dir.name,
        "title": "Pairplot of process variables",
        "purpose": "Visualize multivariate structure and regime separation.",
        "variables": ", ".join(short_label(c) for c in cols),
        "subset": f"Reservoir sample n={len(sample):,}",
        "preprocessing": "Regime colour from published batch ranges",
        "interpretation": "Cloud overlap shows shared dynamics; separated clouds suggest regime-specific operation.",
        "limitations": "Sampled scatter; density estimates on sample only.",
    })


def _fermentation_trajectories(engine: DatasetEngine, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    bid = engine.config.representative_batches[0]
    df = engine.extract_batch(bid, [schema.time_column, schema.batch_column] + cols)
    fig, axes = plt.subplots(len(cols), 1, figsize=(10, 1.7 * len(cols)), sharex=True, squeeze=False)
    time = pd.to_numeric(df[schema.time_column], errors="coerce")
    for ax, col, color in zip(axes.flat, cols, cycle(CATEGORICAL)):
        ax.plot(time, pd.to_numeric(df[col], errors="coerce"), color=color, linewidth=1.2)
        ax.set_title(short_label(col), loc="left", fontsize=10)
    axes[-1, 0].set_xlabel("Time (h)")
    fig.suptitle(f"Fermentation trajectories (batch {bid})", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, out_dir, "fermentation_trajectories", dpi=dpi, catalog=catalog, meta=_meta(
        "Single-batch dynamics", f"Batch {bid}, " + ", ".join(short_label(c) for c in cols),
        f"All rows for batch {bid}", "Sorted by Time (h)",
        "Shows coupled evolution of key signals during a recipe-driven reference batch.",
    ))


def _multi_panel_batches(engine: DatasetEngine, cols: list[str], batches: tuple[int, ...], out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    nrows, ncols = len(cols), len(batches)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.6 * nrows), sharex=True)
    axes = np.atleast_2d(axes)
    for j, bid in enumerate(batches):
        df = engine.extract_batch(bid, [schema.time_column] + cols)
        t = pd.to_numeric(df[schema.time_column], errors="coerce")
        for i, col in enumerate(cols):
            ax = axes[i, j]
            ax.plot(t, pd.to_numeric(df[col], errors="coerce"), color=regime_color(batch_regime(bid)), lw=1.1)
            if i == 0:
                ax.set_title(f"Batch {bid}", fontsize=10, fontweight="semibold")
            if j == 0:
                ax.set_ylabel(short_label(col), fontsize=8)
            if i == nrows - 1:
                ax.set_xlabel("Time (h)")
    fig.suptitle("Multi-panel process trajectories (representative batches)", fontweight="semibold", y=1.01)
    fig.tight_layout()
    save_figure(fig, out_dir, "multi_panel_process_trajectories", dpi=dpi, catalog=catalog, meta=_meta(
        "Representative batch panel", f"Batches {batches}", "All observations per batch", "Chronological time order",
        "Compares recipe (10), operator (45), and fault (95) fermentation signatures.",
    ))


def _batch_comparison(engine: DatasetEngine, col: str, batches: tuple[int, ...], out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    fig, ax = plt.subplots(figsize=(10, 5))
    for bid in batches:
        df = engine.extract_batch(bid, [schema.time_column, col])
        t = pd.to_numeric(df[schema.time_column], errors="coerce")
        y = pd.to_numeric(df[col], errors="coerce")
        ax.plot(t, y, color=regime_color(batch_regime(bid)), label=f"Batch {bid}, {batch_regime(bid)}", lw=1.3)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(short_label(col))
    ax.set_title(f"Batch-wise comparison: {short_label(col)}")
    ax.legend()
    save_figure(fig, out_dir, "batch_process_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Cross-batch trajectory overlay", short_label(col),
        f"Batches {batches}", "Full batch extraction",
        "Visualizes run-to-run spread for a single critical quality-related signal.",
    ))


def _meta(title, variables, subset, prep, interp, limits="") -> dict:
    return {
        "title": title, "purpose": interp, "variables": variables, "subset": subset,
        "preprocessing": prep, "interpretation": interp, "limitations": limits or "Exploratory visualization.",
    }
