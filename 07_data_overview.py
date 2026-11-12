#!/usr/bin/env python3
"""Create a compact overview of the IndPenSim CSV without loading it all into RAM.

Outputs:
  overview.md              Human-readable dataset summary
  first_50_rows.csv        First 50 observations for quick inspection
  column_profile.csv       Missingness, dtype, and numeric statistics
  overview_summary.json    Machine-readable summary

Example:
  python 07_data_overview.py --data 100_Batches_IndPenSim_V3.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def find_batch_column(columns: list[str]) -> str | None:
    """Prefer the actual PAT reference field, then common batch-ID names."""
    for col in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(col).lower())
        if "patref" in norm:
            return col
    for col in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(col).lower())
        if norm in {"batchref", "batchid", "batchnumber", "batchno"}:
            return col
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a large IndPenSim CSV in chunks.")
    parser.add_argument("--data", default="100_Batches_IndPenSim_V3.csv", help="Path to the dataset CSV.")
    parser.add_argument("--output-dir", default="indpensim_analysis/quick_overview")
    parser.add_argument("--sample-rows", type=int, default=50)
    parser.add_argument("--chunksize", type=int, default=5000)
    parser.add_argument("--batch-column", default=None, help="Optional exact batch column name.")
    args = parser.parse_args()

    data_path = Path(args.data).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"Dataset file not found: {data_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    header = pd.read_csv(data_path, nrows=0, encoding="utf-8-sig")
    columns = header.columns.astype(str).tolist()
    batch_col = args.batch_column or find_batch_column(columns)
    if args.batch_column and args.batch_column not in columns:
        raise SystemExit(f"Batch column '{args.batch_column}' not found. Check column names.")

    sample = pd.read_csv(data_path, nrows=args.sample_rows, encoding="utf-8-sig", low_memory=False)
    sample.to_csv(out_dir / "first_50_rows.csv", index=False)

    stats = {
        col: {"non_null": 0, "missing": 0, "numeric_count": 0,
              "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None}
        for col in columns
    }
    selected_unique_cols = [
        c for c in [batch_col, "Batch_ref", "Fault_code", "Time (h)"] if c and c in columns
    ]
    unique_values = {c: set() for c in selected_unique_cols}
    total_rows = 0
    first_dtypes = {str(k): str(v) for k, v in sample.dtypes.items()}

    print(f"Scanning {data_path.name} in chunks of {args.chunksize:,} rows...")
    for chunk_no, chunk in enumerate(
        pd.read_csv(data_path, chunksize=args.chunksize, encoding="utf-8-sig", low_memory=False),
        start=1,
    ):
        total_rows += len(chunk)
        for col in columns:
            series = chunk[col]
            missing = int(series.isna().sum())
            st = stats[col]
            st["missing"] += missing
            st["non_null"] += int(len(series) - missing)

            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                values = numeric.to_numpy(dtype=np.float64, copy=False)
                st["numeric_count"] += int(values.size)
                st["sum"] += float(values.sum())
                st["sum_sq"] += float(np.square(values).sum())
                current_min, current_max = float(values.min()), float(values.max())
                st["min"] = current_min if st["min"] is None else min(st["min"], current_min)
                st["max"] = current_max if st["max"] is None else max(st["max"], current_max)

        for col in selected_unique_cols:
            vals = chunk[col].dropna().astype(str).unique()
            unique_values[col].update(vals.tolist())

        if chunk_no % 5 == 0:
            print(f"  scanned {total_rows:,} rows")

    profile_rows = []
    for col in columns:
        st = stats[col]
        n = st["numeric_count"]
        mean = st["sum"] / n if n else None
        variance = max(st["sum_sq"] / n - mean**2, 0.0) if n and mean is not None else None
        profile_rows.append({
            "column": col,
            "sample_dtype": first_dtypes.get(col, "unknown"),
            "non_null": st["non_null"],
            "missing": st["missing"],
            "missing_percent": round(100 * st["missing"] / total_rows, 3) if total_rows else 0,
            "numeric_count": n,
            "numeric_mean": mean,
            "numeric_std": float(np.sqrt(variance)) if variance is not None else None,
            "numeric_min": st["min"],
            "numeric_max": st["max"],
        })

    profile = pd.DataFrame(profile_rows)
    profile.to_csv(out_dir / "column_profile.csv", index=False)

    summary = {
        "dataset_file": str(data_path),
        "file_size_gb": round(data_path.stat().st_size / (1024**3), 3),
        "total_rows": total_rows,
        "total_columns": len(columns),
        "sample_rows_exported": len(sample),
        "batch_column_candidate": batch_col,
        "selected_unique_counts": {c: len(v) for c, v in unique_values.items()},
        "columns_with_missing_values": int((profile["missing"] > 0).sum()),
        "columns_all_missing": int((profile["non_null"] == 0).sum()),
        "largest_missing_percent_columns": (
            profile.sort_values("missing_percent", ascending=False)
            [["column", "missing", "missing_percent"]].head(15).to_dict("records")
        ),
        "column_names": columns,
    }
    (out_dir / "overview_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# IndPenSim Quick Dataset Overview", "",
        f"- File: {data_path.name}",
        f"- File size: {summary['file_size_gb']} GB",
        f"- Rows: {total_rows:,}",
        f"- Columns: {len(columns):,}",
        f"- Sample exported: {len(sample)} rows",
        f"- Batch column candidate: {batch_col or 'Not detected — inspect column names'}",
        "", "## Selected unique-value counts", "",
    ]
    if unique_values:
        lines += [f"- {col}: {len(vals):,}" for col, vals in unique_values.items()]
    else:
        lines.append("- No standard batch/fault/time columns were detected.")
    lines += [
        "", "## Missing values: highest 15 columns", "",
        "| Column | Missing | Missing % |", "|---|---:|---:|",
    ]
    for item in summary["largest_missing_percent_columns"]:
        lines.append(f"| {item['column']} | {item['missing']:,} | {item['missing_percent']:.3f}% |")
    lines += ["", "## Output files", "",
              "- first_50_rows.csv — inspect the first observations",
              "- column_profile.csv — per-column missingness and numeric statistics",
              "- overview_summary.json — complete machine-readable summary", ""]
    (out_dir / "overview.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nOverview complete.")
    print(f"Rows: {total_rows:,} | Columns: {len(columns):,}")
    print(f"Batch column candidate: {batch_col or 'not detected'}")
    print(f"Reports saved to: {out_dir}")


if __name__ == "__main__":
    main()
