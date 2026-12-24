"""Shared helpers for the IndPenSim large-dataset inspection toolkit."""
from __future__ import annotations

import csv
import json
import re
import warnings
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

TABULAR_EXTENSIONS = {".csv", ".txt", ".tsv", ".parquet", ".pq", ".xlsx", ".xls"}
MAT_EXTENSIONS = {".mat"}
ARCHIVE_EXTENSIONS = {".zip", ".7z", ".tar", ".gz"}


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def discover_files(root: Path, extensions: Optional[set[str]] = None,
                   exclude_paths: Optional[list[Path]] = None) -> list[Path]:
    root = root.expanduser().resolve()
    excluded = [p.expanduser().resolve() for p in (exclude_paths or [])]
    found: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.name.startswith("."):
            continue
        resolved = path.resolve()
        if any(resolved == item or item in resolved.parents for item in excluded):
            continue
        if extensions is None or path.suffix.lower() in extensions:
            found.append(path)
    return sorted(found)


def sniff_delimiter(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        return "\t"
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            sample = handle.read(65536)
        if not sample:
            return ","
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
            return dialect.delimiter
        except csv.Error:
            first_line = sample.splitlines()[0]
            candidates = [",", "\t", ";", "|"]
            return max(candidates, key=first_line.count) if any(c in first_line for c in candidates) else ","
    except OSError:
        return ","


# The published CSV has one column name with commas in it, written without quotes:
#   1- No Raman spec, 1-Raman spec recorded,2-PAT control(PAT_ref:PAT ref)
# A CSV reader sees three names, so every later column gets the name of the one two places before it.
SPLIT_COLUMN_NAME = ("1- No Raman spec", "1-Raman spec recorded", "2-PAT control(PAT_ref:PAT ref)")


def repair_header(names: list[str], fields_in_row: Optional[int] = None) -> list[str]:
    """Join the column name that the published CSV header splits into three.

    Nothing changes when the rows already have as many values as there are names.
    """
    if fields_in_row is not None and fields_in_row != len(names) - 2:
        return names
    for i in range(len(names) - 2):
        if tuple(name.strip() for name in names[i:i + 3]) == SPLIT_COLUMN_NAME:
            return names[:i] + [", ".join(SPLIT_COLUMN_NAME)] + names[i + 3:]
    return names


def read_header(path: Path) -> list[str]:
    """Return the column names of a delimited or Parquet table, with the split name repaired."""
    if path.suffix.lower() in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema_arrow.names)
    delimiter = sniff_delimiter(path)
    names = pd.read_csv(path, sep=delimiter, nrows=0, encoding="utf-8-sig",
                        encoding_errors="replace").columns.astype(str).tolist()
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = (row for row in csv.reader(handle, delimiter=delimiter) if row)
        next(rows, None)
        first_row = next(rows, None)
    return repair_header(names, None if first_row is None else len(first_row))


def portable_path(path: Path) -> str:
    """Return a path that is safe to write into a report that gets shared.

    It is relative to the current folder, or only the file name when the path is outside it,
    so folder names from someone's computer never end up in a published file.
    """
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def looks_like_delimited_text(path: Path) -> bool:
    """Avoid treating README/requirements/plain notes .txt files as tables."""
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            first_line = next((line.strip() for line in handle if line.strip()), "")
        if not first_line:
            return False
        delimiter = sniff_delimiter(path)
        return first_line.count(delimiter) >= 1
    except OSError:
        return False


def discover_tabular_files(root: Path, exclude_paths: Optional[list[Path]] = None) -> list[Path]:
    files = discover_files(root, TABULAR_EXTENSIONS, exclude_paths=exclude_paths)
    return [p for p in files if p.suffix.lower() != ".txt" or looks_like_delimited_text(p)]


def read_table_chunks(path: Path, chunksize: int = 20000,
                      usecols: Optional[list[str]] = None) -> Iterator[pd.DataFrame]:
    """Yield table chunks without reading a large CSV/Parquet file all at once.

    `usecols` limits the read to those columns; names that are not in the table are ignored.
    """
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt", ".tsv"}:
        names = read_header(path)
        yield from pd.read_csv(
            path,
            sep=sniff_delimiter(path),
            # Skip the header line instead of replacing it: pandas would see more names there than
            # values in the rows, and quietly turn the first columns into an index.
            names=names,
            header=None,
            skiprows=1,
            index_col=False,
            usecols=None if usecols is None else [name for name in names if name in set(usecols)],
            chunksize=chunksize,
            low_memory=True,
            encoding="utf-8-sig",
            encoding_errors="replace",
            on_bad_lines="warn",
        )
        return

    if suffix in {".parquet", ".pq"}:
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Parquet input requires pyarrow. Install it with: pip install pyarrow") from exc
        parquet_file = pq.ParquetFile(path)
        names = parquet_file.schema_arrow.names
        columns = None if usecols is None else [name for name in names if name in set(usecols)]
        for batch in parquet_file.iter_batches(batch_size=chunksize, columns=columns):
            yield batch.to_pandas()
        return

    if suffix in {".xlsx", ".xls"}:
        if path.stat().st_size > 100 * 1024 * 1024:
            warnings.warn(f"{path.name} is over 100 MB; Excel files are loaded as a whole and may use substantial RAM.")
        excel = pd.ExcelFile(path)
        for sheet in excel.sheet_names:
            frame = pd.read_excel(path, sheet_name=sheet)
            if usecols is not None:
                frame = frame[[name for name in frame.columns if name in set(usecols)]]
            if not frame.empty:
                frame.attrs["sheet_name"] = sheet
                yield frame
        return

    raise ValueError(f"Unsupported tabular format: {path.suffix}")


def detect_batch_column(columns) -> Optional[str]:
    exact = {
        "batch", "batchref", "batch_ref", "batchid", "batch_id", "batchnumber",
        "batch_number", "batchno", "batch_no", "batchnum", "batch_num",
    }
    normalized = {str(c): re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in columns}
    for original, norm in normalized.items():
        if norm in {re.sub(r"[^a-z0-9]", "", x) for x in exact}:
            return original
    for original, norm in normalized.items():
        if "batch" in norm and any(token in norm for token in ("ref", "id", "number", "num", "no")):
            return original
    return None


def detect_time_column(columns) -> Optional[str]:
    preferred = [
        "time (h)", "time_h", "time", "process_time", "processtime",
        "elapsed_time", "elapsed time", "batch_time", "batch time",
    ]
    lookup = {str(c).strip().lower(): str(c) for c in columns}
    for name in preferred:
        if name in lookup:
            return lookup[name]
    for original in columns:
        norm = re.sub(r"[^a-z0-9]", "", str(original).lower())
        if norm in {"timeh", "timehr", "timehours", "processtime", "elapsedtime", "batchtime"}:
            return str(original)
    return None


def raman_channel_number(column_name: str) -> Optional[int]:
    name = str(column_name).strip()
    patterns = [
        r"(?i)(?:raman|spectrum|spectra|wavenumber|shift)[^0-9]*(\d{3,4})",
        r"^(\d{3,4})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            value = int(match.group(1))
            if 201 <= value <= 2400:
                return value
    return None


def classify_column(name: str) -> tuple[str, str]:
    """Conservative name-only classification; unknown columns need human review."""
    raw = str(name).strip()
    norm = re.sub(r"[^a-z0-9]", "", raw.lower())
    lower = raw.lower()

    if norm in {"batch", "batchref", "batchid", "batchnumber", "batchno", "batchnum"} or (
        "batch" in norm and any(x in norm for x in ("ref", "id", "number", "num", "no"))
    ):
        return "batch_identifier", "Use for grouping/splitting; do not feed as a process measurement."
    if detect_time_column([raw]):
        return "process_time", "Use to order observations or as a time axis; review before using as a feature."
    if "patref" in norm:
        return "unknown_needs_manual_review", "Says whether Raman or PAT control was in use (1 or 2); it is not a spectral channel."
    if raman_channel_number(raw) is not None or any(x in lower for x in ("raman", "spectrum", "spectra", "wavenumber")):
        return "raman_spectral_channel", "Potential online spectral input; verify the measurement timestamp and preprocessing."
    if any(x in norm for x in ("offline", "assay", "labresult", "laboratory", "sampleanalysis")):
        return "delayed_offline_assay", "Do not treat as immediately available; apply the documented four-hour availability delay."
    if any(x in norm for x in ("truestate", "groundtruth", "referencevalue", "simulatedtrue", "actualstate")):
        return "retrospective_true_state_or_reference", "Keep out of online model inputs; reserve for reference/evaluation."
    if norm in {"fault", "faultcode", "faultlabel", "faultclass", "label", "target", "outcome"} or any(
        x in norm for x in ("faultcode", "faultlabel", "endpointlabel", "belowtarget")
    ):
        return "benchmark_label_or_target", "Target/evaluation label only; do not include as an input feature."
    if any(x in norm for x in ("feed", "aeration", "agitator", "rpm", "acid", "base", "cooling", "heating", "discharge", "controller", "setpoint", "valve")):
        return "manipulated_or_control_variable", "Potential input; verify whether it is available at the model decision time."
    if "online" in norm or "sensor" in norm:
        return "online_measurement_candidate", "Potential input; verify data semantics and timestamp availability."
    process_tokens = (
        "temperature", "temp", "ph", "oxygen", "do2", "dissolved", "offgas", "carbon dioxide",
        "co2", "substrate", "penicillin", "biomass", "viscosity", "our", "cer", "paa", "ammonia",
        "nh3", "volume", "weight", "pressure", "heat", "agitation", "rpm", "foam",
    )
    if any(token in norm for token in process_tokens):
        return "process_measurement_candidate", "Potential process input; verify whether this is an online signal or delayed/retrospective measurement."
    return "unknown_needs_manual_review", "Do not automatically include; inspect source documentation and measurement timing."


def batch_regime(batch_value) -> str:
    try:
        number = int(float(str(batch_value).strip()))
    except (TypeError, ValueError):
        return "unknown"
    if 1 <= number <= 30:
        return "recipe-driven (batches 1-30)"
    if 31 <= number <= 60:
        return "operator-controlled (batches 31-60)"
    if 61 <= number <= 90:
        return "APC-controlled (batches 61-90)"
    if 91 <= number <= 100:
        return "fault-containing (batches 91-100)"
    return "outside documented 1-100 range"


def batch_number_from_filename(path: Path) -> Optional[int]:
    match = re.search(r"(?i)\bbatch[\s_-]*0*(\d{1,3})\b", path.stem)
    return int(match.group(1)) if match else None


def safe_json_dump(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)


def inspect_mat_variables(path: Path) -> list[dict]:
    """Return MATLAB variable names/shapes without loading large arrays into RAM."""
    try:
        from scipy.io import whosmat
        return [
            {"variable": name, "shape": "x".join(str(x) for x in shape), "class": class_name, "source": "MAT v5-v7.2 metadata"}
            for name, shape, class_name in whosmat(str(path))
        ]
    except Exception:
        pass

    try:
        import h5py
        rows: list[dict] = []
        with h5py.File(path, "r") as h5:
            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    rows.append({
                        "variable": name,
                        "shape": "x".join(str(x) for x in obj.shape),
                        "class": str(obj.dtype),
                        "source": "MAT v7.3/HDF5 metadata",
                    })
            h5.visititems(visitor)
        return rows
    except Exception as exc:
        return [{"variable": "<unreadable>", "shape": "", "class": str(exc), "source": "MAT inspection failed"}]
