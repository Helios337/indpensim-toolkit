"""Batch-level monitoring, golden-batch reference, and fault summaries."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from indpensim_utils import batch_regime
from visualization.data import DatasetEngine
from visualization.style import PALETTE, REGIME_COLORS, add_subtitle, apply_style, save_figure, short_label


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    schema = engine.schema
    batch_stats = engine.build_or_load_batch_stats()
    temp_col = _find_column(schema.process_columns, "Temperature")
    if not temp_col:
        temp_col = schema.process_columns[0]

    _single_batch(engine, temp_col, out_dir, catalog, dpi)
    _healthy_vs_fault(engine, temp_col, out_dir, catalog, dpi)
    _golden_batch(engine, temp_col, out_dir, catalog, dpi)
    _deviation_plot(engine, temp_col, out_dir, catalog, dpi)
    _fault_distribution(batch_stats, out_dir, catalog, dpi)
    _regime_process_compare(engine, temp_col, out_dir, catalog, dpi)
    _phase_note(out_dir, catalog, dpi)


def _find_column(cols: list[str], token: str) -> str | None:
    for c in cols:
        if token.lower() in c.lower():
            return c
    return None


def _single_batch(engine, col, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    bid = 95
    df = engine.extract_batch(bid, [schema.time_column, col])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    t = pd.to_numeric(df[schema.time_column], errors="coerce")
    ax.plot(t, pd.to_numeric(df[col], errors="coerce"), color=PALETTE["coral"], lw=1.3)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(short_label(col))
    ax.set_title(f"Batch trajectory (batch {bid}, fault-containing regime)")
    add_subtitle(ax, "Batches 91–100 are the ones published as containing faults")
    save_figure(fig, out_dir, f"batch_trajectory_{bid}", dpi=dpi, catalog=catalog, meta=_meta(
        f"Batch {bid} monitoring", short_label(col), f"Batch {bid}", "Chronological sort",
        "Fault-regime trajectory for digital-twin monitoring context.",
    ))


def _healthy_vs_fault(engine, col, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    healthy, fault = engine.config.comparison_batches
    fig, ax = plt.subplots(figsize=(10, 5))
    for bid, style in [(healthy, PALETTE["teal"]), (fault, PALETTE["coral"])]:
        df = engine.extract_batch(bid, [schema.time_column, col])
        t = pd.to_numeric(df[schema.time_column], errors="coerce")
        ax.plot(t, pd.to_numeric(df[col], errors="coerce"), lw=1.4, color=style, label=f"Batch {bid}, {batch_regime(bid)}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(short_label(col))
    ax.set_title("Reference vs fault-containing batch comparison")
    add_subtitle(ax, f"Batches {healthy} (recipe-driven) vs {fault} (fault-containing); not a performance metric")
    ax.legend()
    save_figure(fig, out_dir, "healthy_vs_fault_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Healthy vs fault trajectory", short_label(col),
        f"Batches {healthy}, {fault}", "Full batch series",
        "Contrasts nominal and fault-regime dynamic using published batch ranges only.",
    ))


def _golden_batch(engine, col, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    frame = engine.load_process_frame()
    values = pd.DataFrame({
        "batch": pd.to_numeric(frame[schema.batch_column], errors="coerce"),
        "time": pd.to_numeric(frame[schema.time_column], errors="coerce").round(3),
        "value": pd.to_numeric(frame[col], errors="coerce"),
    })
    values = values[values["batch"].isin(engine.config.reference_batches)]
    if values.empty:
        return
    # Batches run for different lengths, so line them up by time and keep the part that all of them cover.
    table = values.pivot_table(index="time", columns="batch", values="value").dropna()
    n_batches = table.shape[1]
    quartiles = table.quantile([0.25, 0.5, 0.75], axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(table.index, quartiles.loc[0.5], color=PALETTE["navy"], lw=1.2, label="Golden profile (median)")
    ax.fill_between(table.index, quartiles.loc[0.25], quartiles.loc[0.75], color=PALETTE["teal"], alpha=0.35,
                    label=f"Middle half of the {n_batches} batches")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(short_label(col))
    ax.set_title("Golden-batch reference profile")
    add_subtitle(ax, f"Median and quartiles of {n_batches} recipe-driven batches, over the time that all of them cover")
    ax.legend()
    save_figure(fig, out_dir, "golden_batch_reference", dpi=dpi, catalog=catalog, meta=_meta(
        "Golden batch", short_label(col), f"{n_batches} batches from the range 1–30", "Aligned by time, median and quartiles",
        "Reference envelope for monitoring deviations.",
        "Stops where the shortest reference batch ends.",
    ))


def _deviation_plot(engine, col, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    bid = 95
    curves = []
    for bid_r in engine.config.reference_batches[:5]:
        ref = engine.extract_batch(bid_r, [schema.time_column, col])
        if not ref.empty:
            curves.append(pd.to_numeric(ref[col], errors="coerce").to_numpy())
    if not curves:
        return
    # Batches run for different lengths, so compare over the time that all of them cover.
    shortest = min(len(curve) for curve in curves)
    ref_curve = np.mean([curve[:shortest] for curve in curves], axis=0)
    df = engine.extract_batch(bid, [schema.time_column, col])
    t = pd.to_numeric(df[schema.time_column], errors="coerce")
    y = pd.to_numeric(df[col], errors="coerce").to_numpy()
    n = min(len(ref_curve), len(y))
    dev = y[:n] - ref_curve[:n]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhline(0, color=PALETTE["slate"], lw=0.8)
    ax.plot(t.iloc[:n], dev, color=PALETTE["coral"], lw=1.2)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(f"Δ {short_label(col)} vs ref mean")
    ax.set_title(f"Process deviation from short reference mean (batch {bid})")
    add_subtitle(ax, "Reference = mean of batches 1–5; exploratory deviation, not fault detection score")
    save_figure(fig, out_dir, "process_deviation_batch95", dpi=dpi, catalog=catalog, meta=_meta(
        "Deviation trace", short_label(col), f"Batch {bid}", "Subtract reference mean trajectory",
        "Highlights periods of departure from early recipe-driven reference behavior.",
    ))


def _fault_distribution(batch_stats, out_dir, catalog, dpi) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    sns.countplot(data=batch_stats, x="regime", hue="regime", ax=axes[0], palette=REGIME_COLORS, legend=False)
    axes[0].set_title("Batches per regime")
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15, ha="right")
    sns.countplot(
        data=batch_stats, x="fault_reference", hue="regime", ax=axes[1],
        palette=REGIME_COLORS, legend=False,
    )
    axes[1].set_title("Fault reference flag distribution")
    axes[1].set_xlabel("Fault reference (max per batch, same colours)")
    fig.suptitle("Batch-level fault and regime distribution", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, out_dir, "fault_regime_distribution", dpi=dpi, catalog=catalog, meta=_meta(
        "Fault/regime counts", "Fault_ref, regime",
        "All batches", "Max Fault_ref per batch from chunked scan",
        "Documents presence of fault labels in batches 91–100 per published description.",
    ))


def _regime_process_compare(engine, col, out_dir, catalog, dpi) -> None:
    frame = engine.load_process_frame()
    schema = engine.schema
    frame["regime"] = pd.to_numeric(frame[schema.batch_column], errors="coerce").apply(batch_regime)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=frame, x="regime", y=col, hue="regime", ax=ax, palette=REGIME_COLORS, linewidth=0.6, legend=False)
    ax.set_xlabel("Operating regime")
    ax.set_ylabel(short_label(col))
    ax.set_title("Process behavior across operating regimes")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
    save_figure(fig, out_dir, "regime_process_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime boxplots", short_label(col), "All rows (process columns)", "Regime from published batch ranges",
        "Shows distributional shifts in a core process variable between control policies.",
    ))


def _phase_note(out_dir, catalog, dpi) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.text(
        0.5, 0.5,
        "Phase labels (lag / growth / production) are not present as explicit columns\n"
        "in 100_Batches_IndPenSim_V3.csv. Phase-specific figures were not generated.\n"
        "Use Time (h) and process trajectories for manual phase interpretation.",
        ha="center", va="center", fontsize=11, color=PALETTE["slate"],
    )
    ax.set_title("Process phase visualization status", fontweight="semibold")
    save_figure(fig, out_dir, "process_phase_unavailable", dpi=dpi, catalog=catalog, meta=_meta(
        "Phase label availability", "N/A",
        "Schema inspection", "No fabricated phase boundaries",
        "Honest documentation of unavailable labeled phases.",
    ))


def _meta(title, variables, subset, prep, interp, limits="") -> dict:
    return {
        "title": title, "purpose": interp, "variables": variables, "subset": subset,
        "preprocessing": prep, "interpretation": interp, "limitations": limits or "",
    }
