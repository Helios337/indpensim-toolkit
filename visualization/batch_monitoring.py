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
from visualization.style import PALETTE, add_subtitle, apply_style, regime_color, save_figure, short_label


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
    add_subtitle(ax, f"Fault_ref documented for batches 91–100; batch fault flag in data")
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
        ax.plot(t, pd.to_numeric(df[col], errors="coerce"), lw=1.4, color=style, label=f"Batch {bid} ({batch_regime(bid)})")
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
    bids = pd.to_numeric(frame[schema.batch_column], errors="coerce")
    refs = list(engine.config.reference_batches)
    series: list[np.ndarray] = []
    t_ref = None
    for bid in refs:
        sub = frame.loc[bids == bid, [schema.time_column, col]]
        if sub.empty:
            continue
        sub = sub.sort_values(schema.time_column)
        t = pd.to_numeric(sub[schema.time_column], errors="coerce").to_numpy()
        y = pd.to_numeric(sub[col], errors="coerce").to_numpy()
        if t_ref is None:
            t_ref = t
        if len(y) == len(t_ref):
            series.append(y)
    if not series:
        return
    stack = np.vstack(series)
    median = np.nanmedian(stack, axis=0)
    q25 = np.nanpercentile(stack, 25, axis=0)
    q75 = np.nanpercentile(stack, 75, axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_ref, median, color=PALETTE["navy"], lw=2, label="Golden profile (median)")
    ax.fill_between(t_ref, q25, q75, color=PALETTE["teal"], alpha=0.25, label="IQR (batches 1–30)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(short_label(col))
    ax.set_title("Golden-batch reference profile")
    add_subtitle(ax, "Median ± IQR across recipe-driven batches 1–30 (equal-length trajectories only)")
    ax.legend()
    save_figure(fig, out_dir, "golden_batch_reference", dpi=dpi, catalog=catalog, meta=_meta(
        "Golden batch", short_label(col), "Batches 1–30", "Per-batch median/IQR aligned by index",
        "Reference envelope for monitoring deviations; excludes batches with differing lengths.",
        "Uses trajectory index alignment when time vectors match; review batch_stats for duration.",
    ))


def _deviation_plot(engine, col, out_dir, catalog, dpi) -> None:
    schema = engine.schema
    bid = 95
    refs = list(engine.config.reference_batches[:5])
    ref_curve = None
    for bid_r in refs:
        df = engine.extract_batch(bid_r, [schema.time_column, col])
        y = pd.to_numeric(df[col], errors="coerce").to_numpy()
        ref_curve = y if ref_curve is None else ref_curve + y
    if ref_curve is None:
        return
    ref_curve = ref_curve / len(refs)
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
    sns.countplot(data=batch_stats, x="regime", hue="regime", ax=axes[0], palette="husl", legend=False)
    axes[0].set_title("Batches per regime")
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15, ha="right")
    sns.countplot(
        data=batch_stats, x="fault_reference", hue="regime", ax=axes[1],
        palette="husl",
    )
    axes[1].set_title("Fault reference flag distribution")
    axes[1].set_xlabel("Fault reference (max per batch)")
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
    sns.boxplot(data=frame, x="regime", y=col, hue="regime", ax=ax, palette="husl", linewidth=0.6, legend=False)
    ax.set_ylabel(short_label(col))
    ax.set_title("Process behavior across operating regimes")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
    save_figure(fig, out_dir, "regime_process_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Regime boxplots", short_label(col), "All rows (process columns)", "PAT_ref regime mapping",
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
