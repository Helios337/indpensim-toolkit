"""Dataset overview and missing-data figures."""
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


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    schema = engine.schema
    batch_stats = engine.build_or_load_batch_stats()
    missing = engine.build_or_load_missing_summary()

    _composition_infographic(engine, batch_stats, out_dir, catalog, dpi)
    _batch_regime_distribution(batch_stats, out_dir, catalog, dpi)
    _observations_per_batch(batch_stats, out_dir, catalog, dpi)
    _batch_duration(batch_stats, out_dir, catalog, dpi)
    _missing_overview(missing, out_dir, catalog, dpi)
    _missing_heatmap(missing, out_dir, catalog, dpi)
    _feature_availability(missing, schema, out_dir, catalog, dpi)


def _composition_infographic(
    engine: DatasetEngine,
    batch_stats: pd.DataFrame,
    out_dir: Path,
    catalog: list,
    dpi: int,
) -> None:
    schema = engine.schema
    fig = plt.figure(figsize=(10, 6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    metrics = [
        ("Batches", f"{len(batch_stats):,}", "Distinct PAT_ref batch IDs"),
        ("Observations", f"{int(batch_stats['n_observations'].sum()):,}", "Rows in source table"),
        ("Process variables", f"{len(schema.process_columns)}", "Online / in-vessel measurements"),
        ("Raman channels", f"{len(schema.raman_columns)}", "Channels 201–2400 (verified names)"),
        ("Offline assays", f"{len(schema.offline_columns)}", "Subject to 4 h availability delay"),
        ("Control inputs", f"{len(schema.control_columns)}", "Manipulated flow / setpoint signals"),
    ]
    for i, (title, value, sub) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ax.axis("off")
        ax.text(0.5, 0.62, value, ha="center", va="center", fontsize=22, fontweight="bold", color=PALETTE["navy"])
        ax.text(0.5, 0.38, title, ha="center", va="center", fontsize=12, color=PALETTE["teal"])
        ax.text(0.5, 0.12, sub, ha="center", va="center", fontsize=8.5, color=PALETTE["slate"])

    fig.suptitle(
        "IndPenSim Dataset Composition",
        fontsize=15,
        fontweight="semibold",
        color=PALETTE["navy"],
        y=0.98,
    )
    save_figure(
        fig, out_dir, "dataset_overview",
        dpi=dpi, catalog=catalog,
        meta={
            "title": "Dataset composition infographic",
            "purpose": "Summarize scale and data modalities for the digital-twin benchmark.",
            "variables": "Batch count, row count, process/Raman/offline/control column counts",
            "subset": "Full file metadata + aggregated batch stats",
            "preprocessing": "Chunked batch aggregation; column discovery from header",
            "interpretation": "Confirms multi-modal structure: process trajectories, wide Raman, delayed assays.",
            "limitations": "Row count from scanned table only.",
        },
    )


def _batch_regime_distribution(batch_stats: pd.DataFrame, out_dir: Path, catalog: list, dpi: int) -> None:
    counts = batch_stats.groupby("regime", sort=False).size().reset_index(name="batches")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [regime_color(r) for r in counts["regime"]]
    bars = ax.barh(counts["regime"], counts["batches"], color=colors, edgecolor="white", height=0.65)
    for bar, n in zip(bars, counts["batches"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, str(n), va="center", fontsize=10)
    ax.set_xlabel("Number of batches")
    ax.set_title("Batch distribution by operating regime")
    add_subtitle(ax, "Regimes from published batch ranges (PAT_ref batch index)")
    save_figure(fig, out_dir, "batch_regime_distribution", dpi=dpi, catalog=catalog, meta=_meta(
        "Operating regime batch counts", "PAT_ref batch index → published regime labels",
        "All batches", "Groupby regime", "Shows balance across recipe, operator, APC, and fault regimes.",
    ))


def _observations_per_batch(batch_stats: pd.DataFrame, out_dir: Path, catalog: list, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    order = batch_stats.sort_values("batch_id")
    palette = [regime_color(r) for r in order["regime"]]
    ax.bar(order["batch_id"], order["n_observations"], color=palette, width=0.85, edgecolor="none")
    ax.set_xlabel("Batch ID (PAT_ref)")
    ax.set_ylabel("Observation count")
    ax.set_title("Observations per batch")
    add_subtitle(ax, "Full dataset row counts by batch identifier")
    save_figure(fig, out_dir, "observations_per_batch", dpi=dpi, catalog=catalog, meta=_meta(
        "Per-batch observation counts", "n_observations from chunked scan",
        "All 100 batches", "Incremental batch counting", "Reveals approximately uniform sampling density per batch.",
    ))


def _batch_duration(batch_stats: pd.DataFrame, out_dir: Path, catalog: list, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(
        data=batch_stats, x="regime", y="duration_h", hue="regime",
        palette=REGIME_PALETTE(batch_stats["regime"].unique()), legend=False, ax=ax, inner="quartile", cut=0,
    )
    ax.set_xlabel("Operating regime")
    ax.set_ylabel("Batch duration (h)")
    ax.set_title("Batch duration distribution")
    add_subtitle(ax, "Duration = max(Time) − min(Time) within each batch")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=18, ha="right")
    save_figure(fig, out_dir, "batch_duration_distribution", dpi=dpi, catalog=catalog, meta=_meta(
        "Fermentation time span by regime", "Time (h)",
        "All batches", "Per-batch min/max time", "Compares operational length across control strategies.",
    ))


def _missing_overview(missing: pd.DataFrame, out_dir: Path, catalog: list, dpi: int) -> None:
    summary = (
        missing.groupby("classification", dropna=False)["missing_percent"].agg(["mean", "max", "count"]).reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(summary))
    ax.bar(x - 0.2, summary["mean"], width=0.35, label="Mean missing %", color=PALETTE["blue"])
    ax.bar(x + 0.2, summary["max"], width=0.35, label="Max missing %", color=PALETTE["coral"])
    ax.set_xticks(x)
    ax.set_xticklabels(summary["classification"], rotation=25, ha="right")
    ax.set_ylabel("Missing values (%)")
    ax.set_title("Missing-value overview by column class")
    add_subtitle(ax, "Process + offline + subsampled Raman channels (see heatmap note)")
    ax.legend()
    save_figure(fig, out_dir, "missing_values_overview", dpi=dpi, catalog=catalog, meta=_meta(
        "Missing data by classification", "column_missing cache",
        "All rows; Raman subsample every ~55 channels", "Chunked NA counts", "Offline assays typically sparse by design.",
    ))


def _missing_heatmap(missing: pd.DataFrame, out_dir: Path, catalog: list, dpi: int) -> None:
    plot_df = missing.sort_values("missing_percent", ascending=False).head(40).copy()
    plot_df["short"] = plot_df["column"].apply(lambda c: short_label(c)[:45])
    fig, ax = plt.subplots(figsize=(10, 8))
    data = plot_df["missing_percent"].to_numpy().reshape(-1, 1)
    sns.heatmap(
        data, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Missing (%)"},
        yticklabels=plot_df["short"], xticklabels=["Missing %"], ax=ax,
    )
    ax.set_title("Missing-value heatmap (top 40 columns)")
    add_subtitle(ax, "Includes subsampled Raman channels; not all 2,200 channels shown")
    save_figure(fig, out_dir, "missing_values_heatmap", dpi=dpi, catalog=catalog, meta=_meta(
        "Missingness heatmap", "missing_percent",
        "Top 40 columns by missing %", "Single-column heat strip", "Use column_profile.csv for exhaustive Raman missing audit.",
    ))


def _feature_availability(missing: pd.DataFrame, schema, out_dir: Path, catalog: list, dpi: int) -> None:
    groups = {
        "Online process": missing[~missing["column"].isin(schema.offline_columns + schema.raman_columns)],
        "Offline assay": missing[missing["column"].isin(schema.offline_columns)],
        "Raman (sampled)": missing[missing["raman_channel_sampled"] == True],  # noqa: E712
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    labels, rates = [], []
    for name, part in groups.items():
        if part.empty:
            continue
        labels.append(name)
        rates.append(100.0 - part["missing_percent"].mean())
    ax.bar(labels, rates, color=[PALETTE["teal"], PALETTE["gold"], PALETTE["purple"]][: len(labels)])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean non-missing rate (%)")
    ax.set_title("Feature availability overview")
    add_subtitle(ax, "Higher bar = more frequently observed across fermentation rows")
    save_figure(fig, out_dir, "feature_availability", dpi=dpi, catalog=catalog, meta=_meta(
        "Measurement frequency proxy", "1 − missing%",
        "Representative column groups", "Chunked missing audit", "Offline assays expected to appear less often than online sensors.",
    ))


def REGIME_PALETTE(regimes) -> dict:
    return {r: regime_color(r) for r in regimes}


def _meta(title: str, variables: str, subset: str, prep: str, interp: str, limits: str = "") -> dict:
    return {
        "title": title,
        "purpose": interp,
        "variables": variables,
        "subset": subset,
        "preprocessing": prep,
        "interpretation": interp,
        "limitations": limits or "Exploratory only; not performance metrics.",
    }
