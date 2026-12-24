#!/usr/bin/env python3
"""Profile large IndPenSim tables in chunks and create research-oriented audit files."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from indpensim_utils import (
    batch_regime, batch_number_from_filename, classify_column,
    detect_batch_column, detect_time_column, discover_tabular_files, human_bytes,
    portable_path, raman_channel_number, read_table_chunks, safe_json_dump,
)

EXPECTED_ROWS = 113_935
EXPECTED_BATCHES = 100
EXPECTED_ONLINE_VARIABLES = 39


def clean_batch_value(value) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def new_state() -> dict:
    return {
        "rows_seen": 0,
        "non_null": 0,
        "missing": 0,
        "dtype_names": set(),
        "numeric_count": 0,
        "numeric_sum": 0.0,
        "numeric_sumsq": 0.0,
        "numeric_min": None,
        "numeric_max": None,
        "sample_values": [],
        "unique_sample": set(),
        "unique_capped": False,
        "top_values": Counter(),
    }


def update_state(state: dict, series: pd.Series, chunk_rows: int) -> None:
    state["rows_seen"] += chunk_rows
    state["missing"] += int(series.isna().sum())
    state["non_null"] += int(series.notna().sum())
    state["dtype_names"].add(str(series.dtype))

    if len(state["sample_values"]) < 5:
        sample = series.dropna().head(5 - len(state["sample_values"]))
        state["sample_values"].extend(str(x) for x in sample.tolist())

    non_null = series.dropna()
    if non_null.empty:
        return

    numeric = pd.to_numeric(non_null, errors="coerce")
    numeric_count = int(numeric.notna().sum())
    is_numeric = pd.api.types.is_numeric_dtype(series.dtype) or numeric_count >= max(1, math.ceil(len(non_null) * 0.98))

    if is_numeric and numeric_count:
        values = numeric.dropna().to_numpy(dtype=np.float64, copy=False)
        state["numeric_count"] += int(values.size)
        state["numeric_sum"] += float(np.sum(values, dtype=np.float64))
        state["numeric_sumsq"] += float(np.dot(values, values))
        current_min = float(np.min(values))
        current_max = float(np.max(values))
        state["numeric_min"] = current_min if state["numeric_min"] is None else min(state["numeric_min"], current_min)
        state["numeric_max"] = current_max if state["numeric_max"] is None else max(state["numeric_max"], current_max)
    else:
        # Keep categorical profiling bounded; this is especially important for wide Raman tables.
        values = non_null.astype(str)
        top = values.value_counts(dropna=True).head(20)
        state["top_values"].update({str(k): int(v) for k, v in top.items()})
        for value in values.head(2000).tolist():
            if len(state["unique_sample"]) >= 10000:
                state["unique_capped"] = True
                break
            state["unique_sample"].add(str(value))


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk-profile IndPenSim CSV/Parquet/Excel tables.")
    parser.add_argument("--data-dir", required=True, help="Root folder containing extracted dataset files.")
    parser.add_argument("--output-dir", default="indpensim_analysis", help="Directory for profile CSV/JSON outputs.")
    parser.add_argument("--chunksize", type=int, default=10000, help="Rows per chunk (10,000 is a safe starting point for 16 GB RAM).")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")
    if args.chunksize < 100:
        raise SystemExit("Choose --chunksize of at least 100 rows.")

    output.mkdir(parents=True, exist_ok=True)
    files = discover_tabular_files(root, exclude_paths=[output])
    if not files:
        raise SystemExit(
            "No CSV/TSV/TXT/Parquet/Excel tables found. Run 01_inventory.py first. "
            "If the dataset is MATLAB .mat, review mat_variables.csv and use the MATLAB-specific inspection route."
        )

    column_states: dict[tuple[str, str], dict] = {}
    file_profiles: list[dict] = []
    batch_counts: Counter = Counter()
    batch_sources: dict[str, set[str]] = {}
    raman_columns: set[str] = set()
    table_row_counts: dict[str, int] = {}
    all_column_names: set[str] = set()
    detected_batch_columns: dict[str, str] = {}
    detected_time_columns: dict[str, str] = {}

    for file_index, path in enumerate(files, start=1):
        relative = str(path.relative_to(root))
        print(f"\n[{file_index}/{len(files)}] Profiling: {relative} ({human_bytes(path.stat().st_size)})")
        rows = 0
        columns_for_file: set[str] = set()
        batch_column = None
        time_column = None
        filename_batch = batch_number_from_filename(path)

        try:
            for chunk_number, chunk in enumerate(read_table_chunks(path, chunksize=args.chunksize), start=1):
                rows += len(chunk)
                columns_for_file.update(str(c) for c in chunk.columns)
                all_column_names.update(str(c) for c in chunk.columns)
                if batch_column is None:
                    batch_column = detect_batch_column(chunk.columns)
                    time_column = detect_time_column(chunk.columns)
                    if batch_column:
                        detected_batch_columns[relative] = batch_column
                    if time_column:
                        detected_time_columns[relative] = time_column

                for col in chunk.columns:
                    col_name = str(col)
                    key = (relative, col_name)
                    state = column_states.setdefault(key, new_state())
                    update_state(state, chunk[col], len(chunk))
                    if raman_channel_number(col_name) is not None or any(
                        word in col_name.lower() for word in ("raman", "spectrum", "spectra", "wavenumber")
                    ):
                        raman_columns.add(col_name)

                if batch_column and batch_column in chunk.columns:
                    values = chunk[batch_column].dropna().map(clean_batch_value)
                    counts = values.value_counts()
                    for batch, count in counts.items():
                        batch_counts[str(batch)] += int(count)
                        batch_sources.setdefault(str(batch), set()).add(relative)
                elif filename_batch is not None:
                    batch_counts[str(filename_batch)] += len(chunk)
                    batch_sources.setdefault(str(filename_batch), set()).add(relative)

                if chunk_number % 5 == 0:
                    print(f"  processed {rows:,} rows so far")

            table_row_counts[relative] = rows
            file_profiles.append({
                "relative_path": relative,
                "size_bytes": path.stat().st_size,
                "rows": rows,
                "columns": len(columns_for_file),
                "batch_column": batch_column or "",
                "time_column": time_column or "",
                "batch_number_from_filename": filename_batch if filename_batch is not None else "",
                "read_status": "ok",
            })
            print(f"  completed: {rows:,} rows x {len(columns_for_file):,} columns")

        except Exception as exc:
            file_profiles.append({
                "relative_path": relative,
                "size_bytes": path.stat().st_size,
                "rows": rows,
                "columns": len(columns_for_file),
                "batch_column": batch_column or "",
                "time_column": time_column or "",
                "batch_number_from_filename": filename_batch if filename_batch is not None else "",
                "read_status": f"error: {exc}",
            })
            print(f"  ERROR: {exc}")

    profile_rows: list[dict] = []
    for (relative, col_name), state in column_states.items():
        category, recommendation = classify_column(col_name)
        count = state["numeric_count"]
        mean = state["numeric_sum"] / count if count else None
        std = None
        if count > 1:
            variance = max(0.0, (state["numeric_sumsq"] - (state["numeric_sum"] ** 2) / count) / (count - 1))
            std = math.sqrt(variance)
        non_null = state["non_null"]
        missing_pct = (state["missing"] / state["rows_seen"] * 100) if state["rows_seen"] else None
        unique_count = len(state["unique_sample"])
        profile_rows.append({
            "file_path": relative,
            "column_name": col_name,
            "classification": category,
            "observed_dtypes": ", ".join(sorted(state["dtype_names"])),
            "rows_seen": state["rows_seen"],
            "non_null_count": non_null,
            "missing_count": state["missing"],
            "missing_percent": round(missing_pct, 4) if missing_pct is not None else None,
            "numeric_value_count": count,
            "numeric_min": state["numeric_min"],
            "numeric_max": state["numeric_max"],
            "numeric_mean": mean,
            "numeric_std_sample": std,
            "sampled_unique_count_for_categorical": unique_count if state["unique_sample"] else "",
            "unique_count_capped_at_10000": state["unique_capped"],
            "sample_values": " | ".join(state["sample_values"]),
            "top_values": " | ".join(f"{k}: {v}" for k, v in state["top_values"].most_common(10)),
            "model_input_guidance": recommendation,
        })

    profile_df = pd.DataFrame(profile_rows)
    if not profile_df.empty:
        profile_df.to_csv(output / "column_profile.csv", index=False)
        classification_df = profile_df[["file_path", "column_name", "classification", "model_input_guidance"]].copy()
        classification_df.to_csv(output / "column_classification.csv", index=False)

    files_df = pd.DataFrame(file_profiles)
    files_df.to_csv(output / "table_file_profile.csv", index=False)

    batch_rows = []
    for batch, count in sorted(batch_counts.items(), key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else item[0])):
        batch_rows.append({
            "batch_id": batch,
            "regime_from_published_batch_ranges": batch_regime(batch),
            "row_observations_across_scanned_files": count,
            "source_files": " | ".join(sorted(batch_sources.get(batch, set()))),
        })
    pd.DataFrame(batch_rows).to_csv(output / "batch_profile.csv", index=False)

    numeric_raman_channels = sorted({
        channel for column in raman_columns
        if (channel := raman_channel_number(column)) is not None
    })
    successful_files = [x for x in file_profiles if x["read_status"] == "ok"]
    observed_batch_ids = sorted(batch_counts.keys(), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    total_rows_all_files = int(sum(table_row_counts.values()))
    # The download also has a table with one summary row per batch. It has no time column.
    measurement_rows = sum(row["rows"] for row in file_profiles if row["time_column"])
    largest_table = max(table_row_counts.items(), key=lambda x: x[1]) if table_row_counts else (None, 0)
    explicit_online_count = int((profile_df["classification"] == "online_measurement_candidate").sum()) if not profile_df.empty else 0
    process_measurement_candidates = int((profile_df["classification"] == "process_measurement_candidate").sum()) if not profile_df.empty else 0
    report_check = {
        "reference_values_from_project_report": {
            "batches": EXPECTED_BATCHES,
            "rows": EXPECTED_ROWS,
            "online_variables": EXPECTED_ONLINE_VARIABLES,
            "raman_channel_start": 201,
            "raman_channel_end": 2400,
        },
        "detected_values": {
            "distinct_batch_ids_or_filename_batch_ids": len(observed_batch_ids),
            "batch_ids": observed_batch_ids,
            "rows_in_largest_single_table": int(largest_table[1]),
            "largest_table_path": largest_table[0],
            "sum_of_rows_across_all_tabular_files": total_rows_all_files,
            "sum_of_rows_in_tables_with_a_time_column": measurement_rows,
            "union_of_distinct_column_names": len(all_column_names),
            "raman_named_or_numbered_columns": len(raman_columns),
            "numeric_raman_channel_count_detected_from_names": len(numeric_raman_channels),
            "numeric_raman_channel_min": min(numeric_raman_channels) if numeric_raman_channels else None,
            "numeric_raman_channel_max": max(numeric_raman_channels) if numeric_raman_channels else None,
            "online_variable_count_explicitly_named_online_or_sensor": explicit_online_count,
            "additional_process_measurement_candidates_by_name_only": process_measurement_candidates,
        },
        "checks": {
            "batch_count_matches_100": len(observed_batch_ids) == EXPECTED_BATCHES,
            "a_single_table_matches_113935_rows": any(x == EXPECTED_ROWS for x in table_row_counts.values()),
            "sum_of_table_rows_matches_113935": measurement_rows == EXPECTED_ROWS,
            "raman_range_matches_201_to_2400": bool(numeric_raman_channels) and min(numeric_raman_channels) == 201 and max(numeric_raman_channels) == 2400,
            "online_count_is_heuristic_only": True,
        },
        "important_note": (
            "The row total across multiple files can double-count auxiliary or duplicate tables. "
            "The online-variable count is not inferred reliably from arbitrary names; review column_classification.csv."
        ),
    }
    safe_json_dump(report_check, output / "project_report_alignment.json")

    summary = {
        "dataset_root": portable_path(root),
        "tabular_files_found": len(files),
        "tabular_files_profiled_successfully": len(successful_files),
        "total_rows_across_all_scanned_tables_may_include_duplicates": total_rows_all_files,
        "largest_table": {"path": largest_table[0], "rows": int(largest_table[1])},
        "unique_column_names_across_files": len(all_column_names),
        "distinct_batch_ids_detected": len(observed_batch_ids),
        "raman_named_or_numbered_columns": len(raman_columns),
        "numeric_raman_channels_detected": len(numeric_raman_channels),
        "output_directory": portable_path(output),
        "outputs": [
            "table_file_profile.csv", "column_profile.csv", "column_classification.csv",
            "batch_profile.csv", "project_report_alignment.json", "dataset_summary.json",
        ],
    }
    safe_json_dump(summary, output / "dataset_summary.json")
    print("\nProfiling complete.")
    print(json.dumps(summary, indent=2))
    print(f"\nAlignment check: {output / 'project_report_alignment.json'}")


if __name__ == "__main__":
    main()
