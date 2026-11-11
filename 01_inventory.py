#!/usr/bin/env python3
"""Inventory IndPenSim files and inspect their structures without loading the full dataset."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

from indpensim_utils import (
    ARCHIVE_EXTENSIONS, MAT_EXTENSIONS, TABULAR_EXTENSIONS,
    discover_files, human_bytes, inspect_mat_variables, safe_json_dump, sniff_delimiter, looks_like_delimited_text,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="List IndPenSim files, formats, columns and MATLAB variable shapes.")
    parser.add_argument("--data-dir", required=True, help="Root folder containing the extracted IndPenSim dataset.")
    parser.add_argument("--output-dir", default="indpensim_analysis", help="Where inventory reports will be saved.")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist or is not a folder: {root}")

    output.mkdir(parents=True, exist_ok=True)
    all_extensions = TABULAR_EXTENSIONS | MAT_EXTENSIONS | ARCHIVE_EXTENSIONS | {".json", ".jsonl", ".h5", ".hdf5"}
    files = discover_files(root, all_extensions, exclude_paths=[output])
    manifest: list[dict] = []
    mat_rows: list[dict] = []
    archive_rows: list[dict] = []

    for index, path in enumerate(files, start=1):
        relative = str(path.relative_to(root))
        size = path.stat().st_size
        record = {
            "relative_path": relative,
            "file_name": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": size,
            "size_human": human_bytes(size),
            "structure": "not inspected",
            "rows": None,
            "columns": None,
            "column_names": "",
            "notes": "",
        }
        suffix = path.suffix.lower()

        if suffix in {".csv", ".txt", ".tsv"}:
            delimiter = sniff_delimiter(path)
            if suffix == ".txt" and not looks_like_delimited_text(path):
                record.update({"structure": "plain text / notes file", "notes": "Not scanned as a delimited table."})
                manifest.append(record)
                print(f"[{index:>3}/{len(files)}] {relative}  ({human_bytes(size)})  {record['structure']}")
                continue
            try:
                columns = pd.read_csv(path, sep=delimiter, nrows=0, encoding="utf-8-sig", encoding_errors="replace").columns.tolist()
            except TypeError:
                columns = pd.read_csv(path, sep=delimiter, nrows=0, encoding="utf-8-sig").columns.tolist()
            except Exception as exc:
                columns = []
                record["notes"] = f"Could not read header: {exc}"
            record.update({
                "structure": "delimited text table",
                "columns": len(columns),
                "column_names": " | ".join(str(c) for c in columns),
                "notes": (record["notes"] + f" Delimiter={repr(delimiter)}; row count not scanned in inventory.").strip(),
            })

        elif suffix in {".parquet", ".pq"}:
            try:
                import pyarrow.parquet as pq
                parquet = pq.ParquetFile(path)
                columns = parquet.schema.names
                record.update({
                    "structure": "Parquet table",
                    "rows": parquet.metadata.num_rows,
                    "columns": len(columns),
                    "column_names": " | ".join(columns),
                    "notes": f"Row groups={parquet.metadata.num_row_groups}",
                })
            except Exception as exc:
                record["notes"] = f"Install pyarrow or inspect failure: {exc}"

        elif suffix in {".xlsx", ".xls"}:
            try:
                excel = pd.ExcelFile(path)
                record.update({"structure": "Excel workbook", "notes": "Sheets: " + ", ".join(excel.sheet_names)})
            except Exception as exc:
                record["notes"] = f"Could not inspect workbook: {exc}"

        elif suffix == ".mat":
            variables = inspect_mat_variables(path)
            record.update({
                "structure": "MATLAB file",
                "columns": len(variables),
                "column_names": " | ".join(v["variable"] for v in variables),
                "notes": f"{len(variables)} variable(s); dimensions/classes saved in mat_variables.csv",
            })
            for item in variables:
                mat_rows.append({"relative_path": relative, **item})

        elif suffix in {".h5", ".hdf5"}:
            variables = inspect_mat_variables(path)
            record.update({
                "structure": "HDF5 file",
                "columns": len(variables),
                "column_names": " | ".join(v["variable"] for v in variables),
                "notes": f"{len(variables)} dataset(s); dimensions saved in mat_variables.csv",
            })
            for item in variables:
                mat_rows.append({"relative_path": relative, **item})

        elif suffix == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    members = archive.infolist()
                    archive_rows.extend({
                        "archive": relative,
                        "member": item.filename,
                        "compressed_bytes": item.compress_size,
                        "uncompressed_bytes": item.file_size,
                    } for item in members)
                    record.update({"structure": "ZIP archive", "notes": f"{len(members)} member(s); not extracted"})
            except Exception as exc:
                record["notes"] = f"Could not inspect ZIP: {exc}"
        else:
            record["structure"] = "file"

        manifest.append(record)
        print(f"[{index:>3}/{len(files)}] {relative}  ({human_bytes(size)})  {record['structure']}")

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(output / "file_manifest.csv", index=False)
    if mat_rows:
        pd.DataFrame(mat_rows).to_csv(output / "mat_variables.csv", index=False)
    if archive_rows:
        pd.DataFrame(archive_rows).to_csv(output / "archive_contents.csv", index=False)

    summary = {
        "dataset_root": str(root),
        "file_count": len(files),
        "total_file_bytes": int(sum(item["size_bytes"] for item in manifest)),
        "total_file_size_human": human_bytes(sum(item["size_bytes"] for item in manifest)),
        "files_by_extension": manifest_df["extension"].value_counts().to_dict() if not manifest_df.empty else {},
        "tabular_files": int(manifest_df["structure"].isin(["delimited text table", "Parquet table", "Excel workbook"]).sum()) if not manifest_df.empty else 0,
        "matlab_files": int(manifest_df["extension"].isin(MAT_EXTENSIONS).sum()) if not manifest_df.empty else 0,
        "archive_files": int(manifest_df["extension"].isin(ARCHIVE_EXTENSIONS).sum()) if not manifest_df.empty else 0,
        "output_directory": str(output),
    }
    safe_json_dump(summary, output / "inventory_summary.json")

    print("\nInventory complete.")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {output / 'file_manifest.csv'}")
    if mat_rows:
        print(f"Saved: {output / 'mat_variables.csv'}")
    if archive_rows:
        print(f"Saved: {output / 'archive_contents.csv'}")


if __name__ == "__main__":
    main()
