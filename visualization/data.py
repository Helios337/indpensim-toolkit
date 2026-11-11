"""Chunked data access, schema discovery, and cached aggregates for IndPenSim."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

from indpensim_utils import (
    batch_regime,
    classify_column,
    detect_time_column,
    raman_channel_number,
    read_table_chunks,
    safe_json_dump,
)

ASSAY_DELAY_H = 4.0


@dataclass
class DatasetSchema:
    source_path: Path
    time_column: str
    batch_column: str
    control_column: Optional[str]
    fault_ref_column: Optional[str]
    fault_flag_column: Optional[str]
    pat_column: Optional[str]
    raman_mode_column: Optional[str]
    process_columns: list[str]
    control_columns: list[str]
    offline_columns: list[str]
    label_columns: list[str]
    raman_columns: list[str]
    raman_channel_numbers: list[int]
    n_rows_reported: int = 0

    @property
    def short_names(self) -> dict[str, str]:
        from visualization.style import short_label

        return {c: short_label(c) for c in self.process_columns}


def resolve_batch_column(columns: list[str]) -> str:
    """Prefer PAT_ref batch index (1-100) over generic Batch ID."""
    lookup = {str(c): str(c) for c in columns}
    for c in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(c).lower())
        if "patref" in norm or (norm.endswith("patref") and "batch" not in norm):
            if "pat" in norm:
                return str(c)
    for pattern in ("PAT_ref", "PAT ref", "pat_ref"):
        for c in columns:
            if pattern.lower() in str(c).lower():
                return str(c)
    for c in columns:
        if "2-PAT control" in str(c) and "PAT" in str(c):
            return str(c)
    for c in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(c).lower())
        if "batch" in norm and any(t in norm for t in ("ref", "number", "num")) and "batchid" not in norm:
            return str(c)
    for c in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(c).lower())
        if norm == "batchid":
            return str(c)
    raise ValueError("No batch column found; expected PAT_ref or Batch_ref.")


def discover_schema(path: Path) -> DatasetSchema:
    path = path.expanduser().resolve()
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    time_col = detect_time_column(header) or "Time (h)"
    batch_col = resolve_batch_column(header)
    process_cols: list[str] = []
    control_cols: list[str] = []
    offline_cols: list[str] = []
    label_cols: list[str] = []
    raman_cols: list[str] = []
    raman_nums: list[int] = []
    control_column = None
    fault_ref = None
    fault_flag = None
    pat_column = None
    raman_mode = None

    for col in header:
        name = str(col)
        lower = name.lower()
        category, _ = classify_column(name)
        if category == "raman_spectral_channel":
            raman_cols.append(name)
            ch = raman_channel_number(name)
            if ch is not None:
                raman_nums.append(ch)
            continue
        if "control_ref" in lower or "operator controlled" in lower:
            control_column = name
        if "fault_ref" in lower and "fault flag" not in lower:
            fault_ref = name
        if "fault flag" in lower:
            fault_flag = name
        if "pat_ref" in lower or "pat control" in lower:
            pat_column = name
        if "raman spec" in lower and "recorded" in lower:
            raman_mode = name
        if category == "delayed_offline_assay":
            offline_cols.append(name)
        elif category in ("benchmark_label_or_target",):
            label_cols.append(name)
        elif category == "manipulated_or_control_variable":
            control_cols.append(name)
        elif category == "process_measurement_candidate":
            if "offline" not in lower:
                process_cols.append(name)
        elif category == "batch_identifier" and name != batch_col:
            label_cols.append(name)

    pair = sorted(zip(raman_nums, raman_cols), key=lambda x: x[0])
    raman_nums = [p[0] for p in pair]
    raman_cols = [p[1] for p in pair]

    return DatasetSchema(
        source_path=path,
        time_column=time_col,
        batch_column=batch_col,
        control_column=control_column,
        fault_ref_column=fault_ref,
        fault_flag_column=fault_flag,
        pat_column=pat_column,
        raman_mode_column=raman_mode,
        process_columns=process_cols,
        control_columns=control_cols,
        offline_columns=offline_cols,
        label_columns=label_cols,
        raman_columns=raman_cols,
        raman_channel_numbers=raman_nums,
    )


@dataclass
class VisualizationConfig:
    data_path: Path
    output_root: Path = Path("outputs/visualizations")
    cache_dir: Path = field(default_factory=lambda: Path("outputs/visualizations/cache"))
    chunksize: int = 5000
    trajectory_sample_rows: int = 2500
    scatter_sample_rows: int = 8000
    raman_pca_samples: int = 4000
    raman_heatmap_time_bins: int = 120
    representative_batches: tuple[int, ...] = (10, 45, 95)
    reference_batches: tuple[int, ...] = tuple(range(1, 31))
    comparison_batches: tuple[int, ...] = (10, 95)
    assay_delay_h: float = ASSAY_DELAY_H
    dpi: int = 400

    def __post_init__(self) -> None:
        self.data_path = Path(self.data_path).expanduser().resolve()
        self.output_root = Path(self.output_root).expanduser().resolve()
        self.cache_dir = Path(self.cache_dir).expanduser().resolve()


class DatasetEngine:
    """Chunked reads with incremental statistics and optional disk cache."""

    def __init__(self, config: VisualizationConfig) -> None:
        self.config = config
        self.schema = discover_schema(config.data_path)
        self.cache_dir = config.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def iter_chunks(self, usecols: Optional[list[str]] = None, chunksize: Optional[int] = None) -> Iterator[pd.DataFrame]:
        size = chunksize or self.config.chunksize
        path = self.schema.source_path
        if path.suffix.lower() in {".csv", ".txt", ".tsv"} and usecols is not None:
            from indpensim_utils import sniff_delimiter

            delimiter = sniff_delimiter(path)
            try:
                reader = pd.read_csv(
                    path,
                    sep=delimiter,
                    usecols=lambda c: c in set(usecols),
                    chunksize=size,
                    low_memory=True,
                    encoding="utf-8-sig",
                    encoding_errors="replace",
                    on_bad_lines="warn",
                )
            except TypeError:
                reader = pd.read_csv(
                    path, sep=delimiter, usecols=lambda c: c in set(usecols),
                    chunksize=size, low_memory=True, encoding="utf-8-sig", on_bad_lines="warn",
                )
            yield from reader
            return
        for chunk in read_table_chunks(path, chunksize=size):
            if usecols is not None:
                present = [c for c in usecols if c in chunk.columns]
                chunk = chunk[present]
            yield chunk

    def _batch_series(self, frame: pd.DataFrame) -> pd.Series:
        return pd.to_numeric(frame[self.schema.batch_column], errors="coerce").astype("Int64")

    def build_or_load_batch_stats(self, force: bool = False) -> pd.DataFrame:
        cache = self.cache_dir / "batch_stats.parquet"
        if cache.is_file() and not force:
            return pd.read_parquet(cache)

        cols = [
            self.schema.batch_column,
            self.schema.time_column,
            self.schema.fault_ref_column,
            self.schema.control_column,
        ]
        cols = [c for c in cols if c is not None]
        stats: dict[int, dict] = {}

        for chunk in self.iter_chunks(usecols=cols):
            batch = self._batch_series(chunk)
            time = pd.to_numeric(chunk[self.schema.time_column], errors="coerce")
            for b in batch.dropna().unique():
                bi = int(b)
                mask = batch == b
                t = time.loc[mask]
                if bi not in stats:
                    stats[bi] = {
                        "batch_id": bi,
                        "n_obs": 0,
                        "t_min": float("inf"),
                        "t_max": float("-inf"),
                        "fault_ref_max": 0,
                        "control_ref_mode": None,
                    }
                st = stats[bi]
                st["n_obs"] += int(mask.sum())
                if t.notna().any():
                    st["t_min"] = min(st["t_min"], float(t.min()))
                    st["t_max"] = max(st["t_max"], float(t.max()))
                if self.schema.fault_ref_column and self.schema.fault_ref_column in chunk.columns:
                    fr = pd.to_numeric(chunk.loc[mask, self.schema.fault_ref_column], errors="coerce")
                    if fr.notna().any():
                        st["fault_ref_max"] = max(st["fault_ref_max"], int(fr.max()))
                if self.schema.control_column and self.schema.control_column in chunk.columns:
                    st["control_ref_mode"] = float(
                        chunk.loc[mask, self.schema.control_column].mode(dropna=True).iloc[0]
                    ) if mask.any() else st["control_ref_mode"]

        rows = []
        for bi, st in sorted(stats.items()):
            duration = st["t_max"] - st["t_min"] if st["t_max"] > st["t_min"] else np.nan
            rows.append({
                "batch_id": bi,
                "regime": batch_regime(bi),
                "n_observations": st["n_obs"],
                "time_min_h": st["t_min"],
                "time_max_h": st["t_max"],
                "duration_h": duration,
                "fault_reference": st["fault_ref_max"],
            })
        df = pd.DataFrame(rows)
        df.to_parquet(cache, index=False)
        safe_json_dump(
            {"source": str(self.schema.source_path), "batch_column": self.schema.batch_column, "n_batches": len(df)},
            self.cache_dir / "batch_stats_meta.json",
        )
        return df

    def build_or_load_missing_summary(self, force: bool = False) -> pd.DataFrame:
        cache = self.cache_dir / "column_missing.parquet"
        if cache.is_file() and not force:
            return pd.read_parquet(cache)

        meta_cols = (
            [self.schema.time_column, self.schema.batch_column]
            + self.schema.process_columns
            + self.schema.offline_columns
            + self.schema.control_columns[:6]
        )
        meta_cols = list(dict.fromkeys(meta_cols))
        raman_sample = self.schema.raman_columns[:: max(1, len(self.schema.raman_columns) // 40)]
        usecols = meta_cols + raman_sample

        totals = {c: {"missing": 0, "rows": 0} for c in usecols}
        n_rows = 0
        for chunk in self.iter_chunks(usecols=usecols):
            n_rows += len(chunk)
            for c in usecols:
                if c not in chunk.columns:
                    continue
                totals[c]["rows"] += len(chunk)
                totals[c]["missing"] += int(chunk[c].isna().sum())

        rows = []
        for c, st in totals.items():
            pct = 100.0 * st["missing"] / st["rows"] if st["rows"] else 0.0
            category, _ = classify_column(c)
            rows.append({
                "column": c,
                "classification": category,
                "missing_count": st["missing"],
                "missing_percent": pct,
                "rows_seen": st["rows"],
                "raman_channel_sampled": c in raman_sample and c not in meta_cols,
            })
        df = pd.DataFrame(rows)
        df.to_parquet(cache, index=False)
        meta = {"total_rows": n_rows, "raman_columns_full_count": len(self.schema.raman_columns)}
        safe_json_dump(meta, self.cache_dir / "missing_meta.json")
        return df

    def load_process_frame(self, max_rows: Optional[int] = None) -> pd.DataFrame:
        """Load online process + meta columns only (memory-conscious width)."""
        cache = self.cache_dir / "process_frame.parquet"
        if cache.is_file() and max_rows is None:
            return pd.read_parquet(cache)

        cols = (
            [self.schema.time_column, self.schema.batch_column]
            + self.schema.process_columns
            + [c for c in [self.schema.fault_ref_column, self.schema.control_column] if c]
        )
        cols = list(dict.fromkeys(cols))
        pieces: list[pd.DataFrame] = []
        seen = 0
        for chunk in self.iter_chunks(usecols=cols):
            batch = self._batch_series(chunk)
            chunk = chunk.assign(_batch_id=batch)
            pieces.append(chunk)
            seen += len(chunk)
            if max_rows and seen >= max_rows:
                break
        frame = pd.concat(pieces, ignore_index=True)
        if max_rows is None:
            frame.to_parquet(cache, index=False)
        return frame

    def reservoir_sample(
        self,
        usecols: list[str],
        n: int,
        seed: int = 42,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        reservoir: list[pd.DataFrame] = []
        count = 0
        for chunk in self.iter_chunks(usecols=usecols):
            for idx in range(len(chunk)):
                if count < n:
                    reservoir.append(chunk.iloc[[idx]])
                else:
                    j = rng.integers(0, count + 1)
                    if j < n:
                        reservoir[j] = chunk.iloc[[idx]]
                count += 1
        if not reservoir:
            return pd.DataFrame(columns=usecols)
        return pd.concat(reservoir, ignore_index=True)

    def compute_raman_mean_std(self, force: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-dataset mean and std per Raman channel (two-pass incremental, all rows)."""
        cache_mean = self.cache_dir / "raman_mean.npy"
        cache_std = self.cache_dir / "raman_std.npy"
        cache_channels = self.cache_dir / "raman_channels.npy"
        if not force and cache_mean.is_file() and cache_std.is_file() and cache_channels.is_file():
            return np.load(cache_channels), np.load(cache_mean), np.load(cache_std)

        channels = np.array(self.schema.raman_channel_numbers, dtype=np.int32)
        n_ch = len(self.schema.raman_columns)
        row_count = 0
        sums = np.zeros(n_ch, dtype=np.float64)
        for chunk in self.iter_chunks(usecols=self.schema.raman_columns, chunksize=2000):
            vals = chunk[self.schema.raman_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            sums += np.nansum(vals, axis=0)
            row_count += len(vals)
        mean = sums / max(row_count, 1)

        var_sum = np.zeros(n_ch, dtype=np.float64)
        for chunk in self.iter_chunks(usecols=self.schema.raman_columns, chunksize=2000):
            vals = chunk[self.schema.raman_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            diff = vals - mean
            var_sum += np.nansum(diff * diff, axis=0)
        std = np.sqrt(var_sum / max(row_count - 1, 1))

        np.save(cache_channels, channels)
        np.save(cache_mean, mean)
        np.save(cache_std, std)
        safe_json_dump(
            {"n_rows_used": row_count, "n_channels": n_ch, "full_dataset": True},
            self.cache_dir / "raman_mean_meta.json",
        )
        return channels, mean, std

    def extract_batch(self, batch_id: int, columns: list[str]) -> pd.DataFrame:
        required = [self.schema.batch_column, self.schema.time_column]
        usecols = list(dict.fromkeys(required + columns))
        pieces = []
        for chunk in self.iter_chunks(usecols=usecols):
            b = self._batch_series(chunk)
            sel = chunk.loc[b == batch_id]
            if not sel.empty:
                pieces.append(sel)
        if not pieces:
            return pd.DataFrame(columns=columns)
        frame = pd.concat(pieces, ignore_index=True)
        time = pd.to_numeric(frame[self.schema.time_column], errors="coerce")
        return frame.iloc[time.argsort()].reset_index(drop=True)

    def merge_time_series_by_batch(
        self,
        batch_ids: list[int],
        value_column: str,
    ) -> pd.DataFrame:
        rows = []
        for bid in batch_ids:
            df = self.extract_batch(bid, [self.schema.time_column, self.schema.batch_column, value_column])
            if df.empty:
                continue
            df = df.rename(columns={value_column: "value"})
            df["batch_id"] = bid
            df["regime"] = batch_regime(bid)
            rows.append(df[[self.schema.time_column, "batch_id", "regime", "value"]])
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
