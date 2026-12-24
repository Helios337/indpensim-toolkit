#!/usr/bin/env python3
"""Rank finished batches by how far their measurements move away from all the other batches.

The ranking never looks at a fault label. If the file has labels, they are added to the result
afterwards, so you can check the ranking against them.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from indpensim_utils import (
    batch_regime, classify_column, detect_batch_column, detect_time_column, portable_path,
    read_header, read_table_chunks,
)
from visualization.style import PALETTE, add_subtitle, apply_style

FAULT_COLUMN = "Fault reference(Fault_ref:Fault ref)"
# An hour is compared only when at least this many other batches were still running.
MIN_OTHER_BATCHES = 10
# The smallest spread that counts, as a share of the variable's overall spread.
# Without it, an hour in which a variable barely changes would give a huge score.
MIN_SPREAD = 0.05


def hourly_means(path: Path, columns: Optional[list[str]] = None,
                 chunksize: int = 20000) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    """Return the mean of each variable per batch and hour, and which batches have a recorded fault."""
    names = read_header(path)
    batch_column, time_column = detect_batch_column(names), detect_time_column(names)
    if batch_column is None or time_column is None:
        raise SystemExit(f"{path.name} needs a batch column and a time column.")
    if columns is None:
        columns = [name for name in names if classify_column(name)[0] == "process_measurement_candidate"]
    unknown = [name for name in columns if name not in names]
    if unknown or not columns:
        raise SystemExit(f"Not in {path.name}: {', '.join(unknown)}" if unknown else "No process measurements found.")

    has_faults = FAULT_COLUMN in names
    wanted = [batch_column, time_column, *columns, *([FAULT_COLUMN] if has_faults else [])]
    totals = faults = None
    for chunk in read_table_chunks(path, chunksize=chunksize, usecols=wanted):
        batch, hour = chunk[batch_column].rename("batch"), chunk[time_column].round().rename("hour")
        part = chunk[columns].groupby([batch, hour]).agg(["sum", "count"])
        totals = part if totals is None else totals.add(part, fill_value=0)
        if has_faults:
            part = chunk[FAULT_COLUMN].groupby(batch).max()
            faults = part if faults is None else faults.combine(part, max, fill_value=0)
    means = totals.xs("sum", axis=1, level=1) / totals.xs("count", axis=1, level=1)
    return means[columns], None if faults is None else faults > 0


def rank_batches(hourly: pd.DataFrame) -> pd.DataFrame:
    """Score every batch against the mean and spread of all the other batches at the same hour.

    The distance of an hour is that of the variable furthest away, in standard deviations.
    The score is the 95th percentile of those distances, so one odd hour cannot decide it.
    """
    batches = hourly.index.unique("batch")
    hours = hourly.index.unique("hour").sort_values()
    values = hourly.reindex(pd.MultiIndex.from_product([batches, hours])).to_numpy(dtype=float)
    values = values.reshape(len(batches), len(hours), -1)
    values = values - np.nanmean(values, axis=(0, 1))
    present = ~np.isnan(values)
    filled = np.where(present, values, 0.0)

    # Take each batch out of the numbers it is compared with.
    others = present.sum(axis=0) - present
    total = filled.sum(axis=0) - filled
    squares = (filled**2).sum(axis=0) - filled**2
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / others
        spread = np.sqrt(np.maximum(squares - others * mean**2, 0) / (others - 1))
        spread = np.maximum(spread, MIN_SPREAD * np.nanstd(values, axis=(0, 1)))
        distance = np.abs(values - mean) / spread
    distance[(others < MIN_OTHER_BATCHES) | ~np.isfinite(distance)] = -1  # not compared

    rows = []
    for batch, table in zip(batches, distance):
        furthest, variable = table.max(axis=1), table.argmax(axis=1)
        compared = furthest >= 0
        if not compared.any():
            continue
        score = np.percentile(furthest[compared], 95)
        rows.append({
            "batch": batch,
            "score": round(float(score), 2),
            "main_variable": hourly.columns[np.bincount(variable[furthest >= score]).argmax()],
            "hour_of_largest_distance": hours[furthest.argmax()],
            "hours_compared": int(compared.sum()),
        })
    if not rows:
        raise SystemExit(f"Nothing to compare: an hour needs {MIN_OTHER_BATCHES + 1} batches or more.")
    ranking = pd.DataFrame(rows).sort_values("score", ascending=False, kind="stable", ignore_index=True)
    ranking.insert(0, "rank", ranking.index + 1)
    return ranking


def draw(ranking: pd.DataFrame, path: Path) -> None:
    """Draw one dot per batch, in the order of the batch numbers."""
    apply_style()
    in_order = ranking.sort_values("batch", ignore_index=True)
    fault = in_order["fault_recorded"] if "fault_recorded" in in_order else pd.Series(False, index=in_order.index)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for shown, label, color, size in (
        (~fault, "No fault recorded", PALETTE["slate"], 34),
        (fault, "Fault recorded", PALETTE["coral"], 60),
    ):
        if shown.any():
            ax.scatter(in_order.index[shown], in_order.loc[shown, "score"], s=size, color=color,
                       edgecolor="white", linewidth=1, label=label, zorder=3)
    for position, row in in_order.nsmallest(5, "rank").iterrows():
        ax.annotate(str(row["batch"]), (position, row["score"]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=9, color=PALETTE["navy"])
    step = max(1, round(len(in_order) / 10))
    ticks = in_order.index[step - 1::step]
    ax.set_xticks(ticks, in_order.loc[ticks, "batch"].astype(str))
    # A few batches can be ten times further away than the rest, so equal steps mean equal factors.
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(in_order["score"].min() / 1.3, in_order["score"].max() * 1.35)
    ax.set_xlabel("Batch")
    ax.set_ylabel("Distance (standard deviations, log scale)")
    ax.set_title("How far each batch moves away from all the others")
    add_subtitle(ax, "95th percentile of the hourly distances. The ranking does not use the fault labels.")
    if fault.any():
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, borderaxespad=0.2)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank batches by how far they move away from all the others.")
    parser.add_argument("--data", required=True, help="The dataset file (CSV, Parquet or Excel).")
    parser.add_argument("--output-dir", default="indpensim_analysis", help="Directory for the table and the picture.")
    parser.add_argument("--columns", default=None,
                        help="Variables to compare, separated by commas. Defaults to all process measurements.")
    parser.add_argument("--chunksize", type=int, default=20000)
    args = parser.parse_args()

    path = Path(args.data).expanduser()
    if not path.is_file():
        raise SystemExit(f"Dataset not found: {path}")
    columns = [name.strip() for name in args.columns.split(",") if name.strip()] if args.columns else None
    hourly, faults = hourly_means(path, columns, args.chunksize)
    ranking = rank_batches(hourly)
    ranking["regime_from_published_batch_ranges"] = ranking["batch"].map(batch_regime)
    if faults is not None:
        ranking["fault_recorded"] = ranking["batch"].map(faults)

    output = Path(args.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output / "batch_ranking.csv", index=False)
    draw(ranking, output / "batch_ranking.png")

    shown = ["rank", "batch", "score", "main_variable"] + (["fault_recorded"] if faults is not None else [])
    print(ranking[shown].head(10).to_string(index=False))
    if faults is not None and faults.any():
        ranks = ranking.loc[ranking["fault_recorded"], "rank"]
        print(f"\n{len(ranks)} of {len(ranking)} batches have a recorded fault. Their ranks: {ranks.tolist()}")
    print(f"\nSaved batch_ranking.csv and batch_ranking.png in {portable_path(output)}")


if __name__ == "__main__":
    main()
