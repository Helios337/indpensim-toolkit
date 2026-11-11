#!/usr/bin/env python3
"""Create reproducible train/validation/test assignments at the batch level."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def allocate_group(values: list[str], rng: np.random.Generator) -> dict[str, str]:
    shuffled = list(values)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        counts = (1, 0, 0)
    elif n == 2:
        counts = (1, 1, 0)
    else:
        n_train = max(1, int(round(0.70 * n)))
        n_validation = max(1, int(round(0.15 * n)))
        n_test = n - n_train - n_validation
        if n_test < 1:
            n_test = 1
            n_train = max(1, n - n_validation - n_test)
        counts = (n_train, n_validation, n_test)
    train_n, val_n, test_n = counts
    result = {}
    for batch in shuffled[:train_n]:
        result[batch] = "train"
    for batch in shuffled[train_n:train_n + val_n]:
        result[batch] = "validation"
    for batch in shuffled[train_n + val_n:train_n + val_n + test_n]:
        result[batch] = "test"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a no-batch-overlap split plan from batch_profile.csv.")
    parser.add_argument("--batch-profile", default="indpensim_analysis/batch_profile.csv")
    parser.add_argument("--output", default="indpensim_analysis/batch_split.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.batch_profile).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Batch profile not found: {input_path}. Run 02_profile.py first.")

    batches = pd.read_csv(input_path, dtype={"batch_id": str})
    required = {"batch_id", "regime_from_published_batch_ranges"}
    if not required.issubset(batches.columns):
        raise SystemExit(f"Input must contain columns: {sorted(required)}")
    batches = batches.drop_duplicates(subset=["batch_id"]).copy()
    rng = np.random.default_rng(args.seed)
    assignments: dict[str, str] = {}
    for _, group in batches.groupby("regime_from_published_batch_ranges", dropna=False):
        ids = group["batch_id"].astype(str).tolist()
        assignments.update(allocate_group(ids, rng))

    batches["split"] = batches["batch_id"].astype(str).map(assignments)
    batches["random_seed"] = args.seed
    batches["split_rule"] = "70/15/15 within published operating regime; integer rounding; one or two batch groups use best-possible split"
    batches = batches.sort_values("batch_id", key=lambda s: pd.to_numeric(s, errors="coerce"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    batches.to_csv(output_path, index=False)

    print(f"Saved split plan: {output_path}")
    print("Batch counts by regime and split:")
    print(pd.crosstab(batches["regime_from_published_batch_ranges"], batches["split"]).to_string())
    print("\nImportant: this is only a batch-level assignment. Choose features using decision-time availability rules before model training.")


if __name__ == "__main__":
    main()
