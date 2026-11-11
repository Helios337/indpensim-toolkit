"""Online vs offline measurement timing and assay-delay visualizations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from visualization.data import ASSAY_DELAY_H, DatasetEngine
from visualization.style import PALETTE, add_subtitle, apply_style, save_figure, short_label


def generate(engine: DatasetEngine, out_dir: Path, catalog: list[dict[str, Any]], dpi: int) -> None:
    apply_style()
    schema = engine.schema
    delay = engine.config.assay_delay_h
    online = schema.process_columns[:8]
    offline = schema.offline_columns
    if not offline:
        _unavailable_figure(out_dir, catalog, dpi, "No offline assay columns discovered.")
        return

    cols = [schema.time_column, schema.batch_column] + online + offline
    bid = engine.config.representative_batches[0]
    df = engine.extract_batch(bid, cols)

    _online_vs_offline_timeline(df, schema, online, offline, delay, bid, out_dir, catalog, dpi)
    _assay_delay_diagram(delay, out_dir, catalog, dpi)
    _measurement_availability(df, schema, online, offline, out_dir, catalog, dpi)
    _timestamp_comparison(df, schema, offline[0], delay, bid, out_dir, catalog, dpi)


def _online_vs_offline_timeline(df, schema, online, offline, delay, bid, out_dir, catalog, dpi) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    t = pd.to_numeric(df[schema.time_column], errors="coerce")
    if online:
        ax.plot(t, pd.to_numeric(df[online[0]], errors="coerce"), color=PALETTE["teal"], label=f"Online: {short_label(online[0])}")
    if offline:
        off = offline[0]
        y = pd.to_numeric(df[off], errors="coerce")
        ax.scatter(t[y.notna()], y[y.notna()], color=PALETTE["gold"], s=28, label=f"Offline assay: {short_label(off)}", zorder=3)
    ax.set_xlabel("Process time (h)")
    ax.set_title(f"Online vs offline measurements (batch {bid})")
    add_subtitle(ax, "Offline points appear at sampling time; availability for modeling requires +4 h delay")
    ax.legend()
    save_figure(fig, out_dir, "online_vs_offline_measurements", dpi=dpi, catalog=catalog, meta=_meta(
        "Sensor vs assay timing", "One online + one offline column",
        f"Batch {bid}", "Recorded timestamps as in CSV",
        "Offline assays must not be treated as instantaneously available at sample time.",
    ))


def _assay_delay_diagram(delay, out_dir, catalog, dpi) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1)
    ax.axvspan(0, 6, color=PALETTE["teal"], alpha=0.2, label="Fermentation timeline (example)")
    ax.plot([4, 4], [0.2, 0.8], color=PALETTE["gold"], lw=3, label="Assay drawn at t")
    ax.plot([4 + delay, 4 + delay], [0.2, 0.8], color=PALETTE["coral"], lw=3, label=f"Emulated availability t+{delay:g} h")
    ax.annotate("Sample", (4, 0.85), ha="center", fontsize=10)
    ax.annotate("Available to model", (4 + delay, 0.85), ha="center", fontsize=10)
    ax.set_xlabel("Time (h)")
    ax.set_title("Four-hour offline assay delay (project definition)")
    ax.legend(loc="lower right")
    ax.set_yticks([])
    save_figure(fig, out_dir, "assay_delay_visualization", dpi=dpi, catalog=catalog, meta=_meta(
        "Assay delay schematic", "Documentation constant",
        "Conceptual", f"Delay = {delay} h per project report",
        "Clarifies decision-time availability for digital-twin feature engineering.",
    ))


def _measurement_availability(df, schema, online, offline, out_dir, catalog, dpi) -> None:
    t = pd.to_numeric(df[schema.time_column], errors="coerce")
    rows = []
    for col in online:
        present = pd.to_numeric(df[col], errors="coerce").notna()
        rows.append({"channel": short_label(col), "type": "Online", "availability": present.mean()})
    for col in offline:
        present = pd.to_numeric(df[col], errors="coerce").notna()
        rows.append({"channel": short_label(col), "type": "Offline assay", "availability": present.mean()})
    plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(plot))))
    sns.barplot(data=plot, y="channel", x="availability", hue="type", ax=ax, palette=[PALETTE["teal"], PALETTE["gold"]])
    ax.set_xlabel("Fraction non-missing (batch slice)")
    ax.set_title("Measurement availability over process record")
    save_figure(fig, out_dir, "measurement_availability", dpi=dpi, catalog=catalog, meta=_meta(
        "Availability fractions", "Selected online/offline columns",
        "Single representative batch", "Non-missing rate",
        "Offline sparsity reflects assay sampling schedule.",
    ))


def _timestamp_comparison(df, schema, offline_col, delay, bid, out_dir, catalog, dpi) -> None:
    t = pd.to_numeric(df[schema.time_column], errors="coerce")
    mask = pd.to_numeric(df[offline_col], errors="coerce").notna()
    if mask.sum() == 0:
        return
    sample_t = t[mask].to_numpy()
    emulated = sample_t + delay
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (ts, av) in enumerate(zip(sample_t, emulated)):
        ax.plot([ts, av], [i, i], color=PALETTE["blue"], lw=2)
        ax.scatter([ts], [i], color=PALETTE["gold"], s=20, zorder=3)
        ax.scatter([av], [i], color=PALETTE["coral"], s=20, zorder=3)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Assay event index")
    ax.set_title(f"Assay sample time vs emulated availability (batch {bid})")
    add_subtitle(ax, f"Gold = recorded time; coral = time + {delay:g} h emulated availability")
    save_figure(fig, out_dir, "assay_timestamp_comparison", dpi=dpi, catalog=catalog, meta=_meta(
        "Timestamp emulation", short_label(offline_col),
        f"Batch {bid}", f"Emulated availability = t + {delay} h",
        "Side-by-side view of assay draw and modeling availability times.",
    ))


def _unavailable_figure(out_dir, catalog, dpi, message: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center")
    save_figure(fig, out_dir, "measurement_availability_unavailable", dpi=dpi, catalog=catalog, meta=_meta(
        "Unavailable", "N/A", "N/A", "N/A", message,
    ))


def _meta(title, variables, subset, prep, interp, limits="") -> dict:
    return {
        "title": title, "purpose": interp, "variables": variables, "subset": subset,
        "preprocessing": prep, "interpretation": interp, "limitations": limits or "",
    }
