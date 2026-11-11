#!/usr/bin/env python3
"""Plot selected process trajectories and (optionally) a Raman spectrum for one batch."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from indpensim_utils import (
    TABULAR_EXTENSIONS, batch_number_from_filename, detect_batch_column,
    detect_time_column, discover_files, raman_channel_number, read_table_chunks,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create batch-specific time-series and Raman plots.")
    parser.add_argument("--data-dir", required=True, help="Root folder containing dataset files.")
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--file", default=None, help="Specific table file; otherwise auto-select the largest table or per-batch file.")
    parser.add_argument("--columns", default="", help="Comma-separated process columns to plot, exactly as in the CSV header.")
    parser.add_argument("--raman", action="store_true", help="Also plot the Raman spectrum at one selected row.")
    parser.add_argument("--raman-row", type=int, default=0, help="Zero-based row within the extracted batch for Raman plot.")
    parser.add_argument("--output-dir", default="indpensim_analysis/plots")
    parser.add_argument("--chunksize", type=int, default=10000)
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.file:
        source = Path(args.file).expanduser()
        if not source.is_absolute():
            source = (root / source).resolve()
        if not source.is_file():
            raise SystemExit(f"Input file not found: {source}")
    else:
        files = discover_tabular_files(root, exclude_paths=[output_dir])
        matching = [p for p in files if batch_number_from_filename(p) == args.batch]
        if matching:
            source = max(matching, key=lambda p: p.stat().st_size)
        elif files:
            source = max(files, key=lambda p: p.stat().st_size)
        else:
            raise SystemExit("No supported tabular files found.")

    pieces = []
    batch_col = None
    time_col = None
    batch_encoded_in_filename = batch_number_from_filename(source) == args.batch

    for chunk in read_table_chunks(source, chunksize=args.chunksize):
        if batch_col is None:
            batch_col = detect_batch_column(chunk.columns)
            time_col = detect_time_column(chunk.columns)
        if batch_col:
            ids = chunk[batch_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            selected = chunk.loc[ids == str(args.batch)]
        elif batch_encoded_in_filename:
            selected = chunk
        else:
            raise SystemExit(
                f"No batch column found in {source.name}, and the file name does not indicate batch {args.batch}."
            )
        if not selected.empty:
            pieces.append(selected)

    if not pieces:
        raise SystemExit(f"No records found for batch {args.batch} in {source}.")
    frame = pd.concat(pieces, ignore_index=True)
    if time_col and time_col in frame.columns:
        x = pd.to_numeric(frame[time_col], errors="coerce")
        x_label = time_col
        if x.isna().all():
            x = pd.Series(range(len(frame)))
            x_label = "Observation index"
    else:
        x = pd.Series(range(len(frame)))
        x_label = "Observation index"

    if args.columns.strip():
        selected_columns = [name.strip() for name in args.columns.split(",") if name.strip()]
        missing = [name for name in selected_columns if name not in frame.columns]
        if missing:
            raise SystemExit(f"Requested column(s) not found: {missing}\nAvailable columns are in 01_inventory.py output.")
    else:
        selected_columns = []
        for column in frame.columns:
            if column == batch_col or column == time_col or raman_channel_number(str(column)) is not None:
                continue
            series = pd.to_numeric(frame[column], errors="coerce")
            if series.notna().sum() > 0:
                selected_columns.append(str(column))
            if len(selected_columns) >= 6:
                break

    if selected_columns:
        fig, axes = plt.subplots(len(selected_columns), 1, figsize=(12, max(3, 2.6 * len(selected_columns))), sharex=True)
        if len(selected_columns) == 1:
            axes = [axes]
        for axis, column in zip(axes, selected_columns):
            y = pd.to_numeric(frame[column], errors="coerce")
            axis.plot(x, y, linewidth=1.1)
            axis.set_ylabel(column)
            axis.grid(True, alpha=0.25)
        axes[-1].set_xlabel(x_label)
        fig.suptitle(f"IndPenSim batch {args.batch:03d}: process trajectories", y=1.01)
        fig.tight_layout()
        trajectory_path = output_dir / f"batch_{args.batch:03d}_trajectories.png"
        fig.savefig(trajectory_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved process plot: {trajectory_path}")
    else:
        print("No numeric process columns selected; skipping trajectory plot.")

    if args.raman:
        raman_columns = []
        channels = []
        for column in frame.columns:
            channel = raman_channel_number(str(column))
            if channel is not None:
                raman_columns.append(str(column))
                channels.append(channel)
        ordered = sorted(zip(channels, raman_columns))
        if not ordered:
            print("No Raman channels identified from column names. Review column names in column_profile.csv.")
        else:
            row_index = max(0, min(args.raman_row, len(frame) - 1))
            row = frame.iloc[row_index]
            intensities = pd.to_numeric(row[[col for _, col in ordered]], errors="coerce").to_numpy()
            fig, axis = plt.subplots(figsize=(12, 4.5))
            axis.plot([channel for channel, _ in ordered], intensities, linewidth=1.0)
            axis.set_xlabel("Raman channel / wavenumber index")
            axis.set_ylabel("Intensity")
            axis.set_title(f"IndPenSim batch {args.batch:03d}: Raman spectrum at batch row {row_index}")
            axis.grid(True, alpha=0.25)
            fig.tight_layout()
            raman_path = output_dir / f"batch_{args.batch:03d}_raman_row_{row_index}.png"
            fig.savefig(raman_path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Raman plot: {raman_path}")

    print(f"Batch {args.batch:03d}: {len(frame):,} rows, {len(frame.columns):,} columns, source={source}")


if __name__ == "__main__":
    main()
