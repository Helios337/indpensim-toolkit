"""Process variable exploration and time-series figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

from visualization.data import DatasetEngine
from visualization.style import PALETTE, add_subtitle, apply_style, regime_color, save_figure, short_label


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
    frame["regime"] = frame["batch_id"].apply(lambda b: __import__("indpensim_utils", fromlist=["batch_regime"]).batch_regime(b))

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
    fig.suptitle("Distributions of key online process variables", fontweight="semibold", color=PALETTE["navy"])
    add_subtitle(axes[0], f"Reservoir sample n={len(sample):,} rows (full dataset n={len(sample):,} if smaller)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_dir, "process_variable_distributions", dpi=dpi, catalog=catalog, meta=_meta(
        "Univariate process distributions", ", ".join(short_label(c) for c in cols),
        f"Sample ≤{len(sample):,} rows", "Gaussian KDE overlay on histogram",
        "Shows typical operating ranges; use for scaling and outlier screening.",
        f"Reservoir sample of {len(sample):,} rows when dataset larger than cap.",
    ))


def _violin_box(frame: pd.DataFrame, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    melted = frame[["regime"] + cols].melt(id_vars="regime", var_name="variable", value_name="value")
    melted["variable"] = melted["variable"].map(short_label)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=melted, x="variable", y="value", hue="regime", ax=axes[0], palette="husl", linewidth=0.6)
    axes[0].set_title("Box plots by operating regime")
    axes[0].tick_params(axis="x", rotation=30)
    sns.violinplot(
        data=melted, x="variable", y="value", hue="regime", ax=axes[1],
        split=False, density_norm="width", inner="quartile",
    )
    axes[1].set_title("Violin plots by operating regime")
    axes[1].tick_params(axis="x", rotation=30)
    fig.suptitle("Process variable distributions across operating regimes", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, out_dir, "process_regime_violin_box", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime comparison", "Selected process columns × regime",
        "All rows loaded for process columns only", "Melted long format",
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
        plot, vars=cols, hue="regime", corner=True, diag_kind="kde",
        plot_kws={"alpha": 0.25, "s": 8, "linewidth": 0},
        height=2.2,
    )
    for ax in g.axes.flat:
        if ax is not None:
            labels = ax.get_xticklabels() + ax.get_yticklabels()
            for c in cols:
                if c in (ax.get_xlabel(), ax.get_ylabel()):
                    ax.set_xlabel(short_label(c))
                    ax.set_ylabel(short_label(c))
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
        "preprocessing": "Regime colour from PAT_ref batch ranges",
        "interpretation": "Cloud overlap shows shared dynamics; separated clouds suggest regime-specific operation.",
        "limitations": "Sampled scatter; density estimates on sample only.",
    })


def _fermentation_trajectories(engine: DatasetEngine, cols: list[str], out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    bid = engine.config.representative_batches[0]
    df = engine.extract_batch(bid, [schema.time_column, schema.batch_column] + cols)
    fig, ax = plt.subplots(figsize=(10, 5))
    time = pd.to_numeric(df[schema.time_column], errors="coerce")
    for col in cols:
        y = pd.to_numeric(df[col], errors="coerce")
        ax.plot(time, y, label=short_label(col), linewidth=1.2)
    ax.set_xlabel("Time (h)")
    ax.set_title(f"Fermentation trajectories (batch {bid})")
    add_subtitle(ax, "Online process variables vs process time")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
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
            ax.plot(t, pd.to_numeric(df[col], errors="coerce"), color=regime_color(__import__("indpensim_utils", fromlist=["batch_regime"]).batch_regime(bid)), lw=1.1)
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
        "Compares recipe (10), APC (45), and fault (95) fermentation signatures.",
    ))


def _batch_comparison(engine: DatasetEngine, col: str, batches: tuple[int, ...], out_dir: Path, catalog: list, dpi: int) -> None:
    schema = engine.schema
    fig, ax = plt.subplots(figsize=(10, 5))
    for bid in batches:
        df = engine.extract_batch(bid, [schema.time_column, col])
        t = pd.to_numeric(df[schema.time_column], errors="coerce")
        y = pd.to_numeric(df[col], errors="coerce")
        ax.plot(t, y, label=f"Batch {bid} ({__import__('indpensim_utils', fromlist=['batch_regime']).batch_regime(bid)})", lw=1.3)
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
