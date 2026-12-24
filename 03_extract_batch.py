#!/usr/bin/env python3
"""Extract one batch from a large tabular file using streaming/chunked reads."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from indpensim_utils import (
    batch_number_from_filename, detect_batch_column, discover_tabular_files,
    human_bytes, portable_path, read_table_chunks, safe_json_dump,
)


def normalized_batch(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip()
    return values.str.replace(r"\.0$", "", regex=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-extract a single IndPenSim batch to a smaller CSV.")
    parser.add_argument("--data-dir", required=True, help="Root folder containing the extracted dataset.")
    parser.add_argument("--batch", required=True, type=int, help="Batch number, e.g. 95.")
    parser.add_argument("--file", default=None, help="Specific CSV/Parquet/Excel file. Defaults to best matching file or largest table.")
    parser.add_argument("--output", default=None, help="Output CSV path. Defaults to <output-dir>/batch_095.csv.")
    parser.add_argument("--output-dir", default="indpensim_analysis", help="Directory for extracted data and metadata.")
    parser.add_argument("--chunksize", type=int, default=10000)
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")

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
        else:
            if not files:
                raise SystemExit("No supported CSV/Parquet/Excel tables found.")
            source = max(files, key=lambda p: p.stat().st_size)

    out_path = Path(args.output).expanduser().resolve() if args.output else output_dir / f"batch_{args.batch:03d}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    source_batch = batch_number_from_filename(source)
    first_chunk = True
    rows_written = 0
    batch_col = None

    try:
        for chunk in read_table_chunks(source, chunksize=args.chunksize):
            if batch_col is None:
                batch_col = detect_batch_column(chunk.columns)
                if batch_col is None:
                    if source_batch == args.batch:
                        shutil.copy2(source, out_path)
                        rows_written = -1
                        break
                    raise SystemExit(
                        f"No batch identifier column found in {source.name}. "
                        "The file name also does not identify the requested batch. "
                        "Use --file to select a per-batch file whose name contains 'Batch_XX'."
                    )
            keep = normalized_batch(chunk[batch_col]) == str(args.batch)
            selected = chunk.loc[keep]
            if not selected.empty:
                selected.to_csv(out_path, mode="w" if first_chunk else "a", header=first_chunk, index=False)
                first_chunk = False
                rows_written += len(selected)

    except Exception as exc:
        if out_path.exists():
            out_path.unlink()
        raise SystemExit(f"Batch extraction failed: {exc}") from exc

    if rows_written == 0:
        raise SystemExit(
            f"No rows found for batch {args.batch} in {source}. "
            "Check the batch ID column values and the selected file."
        )

    metadata = {
        "requested_batch": args.batch,
        "source_file": portable_path(source),
        "source_file_size": human_bytes(source.stat().st_size),
        "batch_identifier_column": batch_col or "batch encoded in file name",
        "rows_written": "copied full per-batch file" if rows_written == -1 else rows_written,
        "output_file": portable_path(out_path),
        "warning": "This is a row extraction only; it does not define valid model features or prevent delayed-assay leakage.",
    }
    safe_json_dump(metadata, out_path.with_suffix(".metadata.json"))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
