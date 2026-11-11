#!/usr/bin/env python3
"""Inspect MATLAB .mat variable names and dimensions without loading the whole file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from indpensim_utils import inspect_mat_variables


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect .mat metadata and optionally preview a small variable.")
    parser.add_argument("--file", required=True, help="Path to a MATLAB .mat file.")
    parser.add_argument("--output-dir", default="indpensim_analysis")
    parser.add_argument("--variable", default=None, help="Optional variable name to preview.")
    parser.add_argument("--max-elements", type=int, default=2_000_000,
                        help="Refuse to load legacy MAT variables larger than this many elements.")
    args = parser.parse_args()

    path = Path(args.file).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.suffix.lower() != ".mat":
        raise SystemExit(f"Please provide an existing .mat file: {path}")

    variables = inspect_mat_variables(path)
    metadata_path = output / f"{path.stem}_mat_variables.csv"
    pd.DataFrame(variables).to_csv(metadata_path, index=False)
    print(pd.DataFrame(variables).to_string(index=False))
    print(f"\nSaved variable metadata: {metadata_path}")

    if not args.variable:
        print("No --variable specified; metadata-only inspection completed (large arrays were not loaded).")
        return

    try:
        import h5py
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as h5:
                if args.variable not in h5:
                    # Also allow a nested dataset path to be passed.
                    if args.variable not in h5.keys():
                        raise SystemExit(f"Variable/dataset path not found: {args.variable}")
                dataset = h5[args.variable]
                print(f"\nVariable: {args.variable}")
                print(f"Shape: {dataset.shape}; dtype: {dataset.dtype}")
                if dataset.shape:
                    selection = tuple(slice(0, min(dimension, 5)) for dimension in dataset.shape)
                    preview = dataset[selection]
                else:
                    preview = dataset[()]
                print("Preview (up to first five values per dimension):")
                print(preview)
            return
    except ImportError:
        pass

    # Legacy MAT v5-v7.2 files: load only the requested variable, with a size guard.
    from scipy.io import loadmat, whosmat
    metadata = {name: (shape, class_name) for name, shape, class_name in whosmat(str(path))}
    if args.variable not in metadata:
        raise SystemExit(f"Variable not found: {args.variable}. Names: {', '.join(metadata)}")
    shape, class_name = metadata[args.variable]
    elements = 1
    for dimension in shape:
        elements *= dimension
    if elements > args.max_elements:
        raise SystemExit(
            f"Variable {args.variable} has {elements:,} elements ({shape}, {class_name}). "
            "To protect RAM it was not loaded. Raise --max-elements only after confirming available memory."
        )
    data = loadmat(str(path), variable_names=[args.variable], squeeze_me=False)
    value = data[args.variable]
    print(f"\nVariable: {args.variable}; shape={value.shape}; dtype={value.dtype}")
    print("Preview:")
    print(value.reshape(-1)[:20])


if __name__ == "__main__":
    main()
