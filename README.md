# IndPenSim Large Dataset Toolkit

A memory-conscious Python toolkit for inspecting the downloaded IndPenSim dataset (approximately 2.5 GB). It scans files recursively and processes large CSV/Parquet tables in chunks instead of loading the complete dataset into RAM.

![Overview of the dataset](outputs/visualizations/dataset_overview/dataset_overview.png)

## How it works

```mermaid
flowchart TD
    data[("IndPenSim files<br/>about 2.5 GB")] --> inventory["01 Inventory<br/>what is there"]
    inventory --> profile["02 Profile<br/>types, gaps, ranges, batches"]
    profile --> extract["03 Extract one batch"]
    extract --> plot["04 Plot trajectories and Raman"]
    profile --> split["06 Split by batch<br/>train, validate, test"]
    inventory --> mat["05 Inspect MATLAB files"]
    profile --> figures["visualization/<br/>36 figures and a gallery"]
```

Large tables are read in chunks, so the whole dataset never has to fit in memory.

## The published file has a broken header

One column name in `100_Batches_IndPenSim_V3.csv` contains two commas, and the file does not put quotes around it:

```text
1- No Raman spec, 1-Raman spec recorded,2-PAT control(PAT_ref:PAT ref)
```

A program that reads the file sees three names there instead of one.
Every column after it then gets the wrong name, including the batch number.
Counting the batches that way gives 47,361 instead of 100.

The scripts here notice the broken name and join it again, so you can use the file exactly as you downloaded it.

## What the scripts do

| Script | Purpose | Main output |
|---|---|---|
| `01_inventory.py` | Finds files, reports sizes/formats, reads table headers, lists MATLAB variables and dimensions, lists ZIP members without extracting them | `file_manifest.csv`, `mat_variables.csv`, `archive_contents.csv` |
| `02_profile.py` | Counts rows and columns; profiles types, missing values, numeric ranges, means/std; detects batch and time columns; identifies likely Raman channels; compares findings to the supplied project report | `dataset_summary.json`, `table_file_profile.csv`, `column_profile.csv`, `column_classification.csv`, `batch_profile.csv`, `project_report_alignment.json` |
| `03_extract_batch.py` | Extracts one batch from a large CSV/Parquet/Excel table in chunks | `batch_XXX.csv` and metadata JSON |
| `04_plot_batch.py` | Plots process trajectories for one batch and optionally one Raman spectrum | PNG plots |
| `05_inspect_mat.py` | Inspects `.mat` variable names/dimensions and previews a selected variable while guarding against large legacy MAT loads | `*_mat_variables.csv` |
| `06_make_batch_split.py` | Creates deterministic train/validation/test assignments by batch, grouped within the published operating regime | `batch_split.csv` |
| `07_data_overview.py` | Writes a short, readable summary of one CSV file | `overview.md`, `first_50_rows.csv`, `column_profile.csv` |
| `08_rank_batches.py` | Compares every batch with all the others and puts the most unusual one first | `batch_ranking.csv`, `batch_ranking.png` |

## 1. Install on macOS

Open Terminal and move into this toolkit folder:

```bash
cd /path/to/indpensim_toolkit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.10+ is recommended. `pyarrow` is used for chunk-wise Parquet reading; `scipy` and `h5py` are used for MATLAB `.mat` metadata inspection.

## 2. Point the scripts to the extracted dataset

Extract the downloaded archive first if it is still a ZIP file. Do not move or rename the original data. Pass the directory containing the extracted files as `--data-dir`; recursive scanning is enabled.

Example (replace this with the real location on your Mac):

```bash
DATA="$HOME/Downloads/IndPenSim"
```

## 3. First run: inventory the dataset

```bash
python 01_inventory.py --data-dir "$DATA" --output-dir indpensim_analysis
```

Open these files first:

- `indpensim_analysis/file_manifest.csv`: every discovered file, file size, extension, and table column names.
- `indpensim_analysis/mat_variables.csv`: variable names, dimensions, and data types when MATLAB files are present.
- `indpensim_analysis/archive_contents.csv`: contents of ZIP archives; the script does not extract them.

This first pass is designed to be light on memory. For delimited text it reads the header only; it does not scan all rows.

## 4. Full data profile (chunked)

```bash
python 02_profile.py --data-dir "$DATA" --output-dir indpensim_analysis --chunksize 5000
```

`--chunksize 5000` is a conservative starting point for a machine with 16 GB RAM. Increase to `10000` or `20000` if memory use is comfortable. Lower it to `1000` if a very wide Raman table causes memory pressure.

Important outputs:

- `table_file_profile.csv`: rows and columns for each table file.
- `column_profile.csv`: each column's inferred type, non-missing count, missing count/percentage, numeric min/max/mean/std, sample values, and top categorical values.
- `column_classification.csv`: conservative column-role classification and model-input warning.
- `batch_profile.csv`: observations by batch and the published operating regime associated with that batch range.
- `project_report_alignment.json`: compares detected counts with values stated in the uploaded project report: 100 batches, 113,935 rows, 39 online variables, and Raman channel range 201–2400.

The report comparison is diagnostic, not a pass/fail test. If the dataset is split across many files, the sum of all file rows can double-count summary/duplicate tables. Check the largest-table row count and the per-file table before concluding that the dataset differs from the report. The number of online variables is not safely inferable from arbitrary column names, so review the classification CSV manually.

## 5. Extract a single batch

For a combined table that has a batch identifier column (such as `Batch_ref`):

```bash
python 03_extract_batch.py --data-dir "$DATA" --batch 95 --output-dir indpensim_analysis --chunksize 5000
```

For a particular input file:

```bash
python 03_extract_batch.py --data-dir "$DATA" --file "path/to/large_table.csv" --batch 95 --output-dir indpensim_analysis
```

The script streams through the source file and writes only matching rows. If the dataset stores one batch per file and the filename includes something like `Batch_95`, it can copy that per-batch file without attempting to combine the entire dataset.

## 6. Plot a batch

Automatically choose up to six numeric process columns:

```bash
python 04_plot_batch.py --data-dir "$DATA" --batch 95 --output-dir indpensim_analysis/plots
```

Specify the columns exactly as written in the CSV header:

```bash
python 04_plot_batch.py --data-dir "$DATA" --file "path/to/large_table.csv" --batch 95 \
  --columns "pH(pH:pH),Temperature(T:K)" --output-dir indpensim_analysis/plots
```

Plot a Raman spectrum from one row in the selected batch:

```bash
python 04_plot_batch.py --data-dir "$DATA" --batch 95 --raman --raman-row 100 \
  --output-dir indpensim_analysis/plots
```

The Raman option expects Raman channel numbers to be present in the column names (for example, `201`, `Raman_201`, etc.). If the Raman values are stored in a separate matrix or nested MATLAB variable, use the `.mat` inspection script first; do not assume the channel layout.

## 7. If the files are MATLAB `.mat`

The inventory script will list all variable names and dimensions without loading the large arrays. To inspect a file directly:

```bash
python 05_inspect_mat.py --file "$DATA/path/to/file.mat" --output-dir indpensim_analysis
```

To preview a particular variable:

```bash
python 05_inspect_mat.py --file "$DATA/path/to/file.mat" --variable "variable_name" --output-dir indpensim_analysis
```

For MATLAB v7.3 files, `h5py` reads a small slice of a selected HDF5 dataset. For older MAT files, the script refuses to load variables exceeding the default two-million-element safety limit. Do not raise that limit unless you understand the variable size and available RAM.

The current `02_profile.py`, `03_extract_batch.py`, and `04_plot_batch.py` perform full tabular profiling/extraction for CSV, TSV, TXT, Parquet, and Excel files; `.mat` files are inventoried separately rather than automatically flattened. This avoids accidentally materialising a large or nested MATLAB structure in memory.

## 8. Create a batch-level model split

After `02_profile.py` has created `batch_profile.csv`:

```bash
python 06_make_batch_split.py --batch-profile indpensim_analysis/batch_profile.csv \
  --output indpensim_analysis/batch_split.csv --seed 42
```

The split is assigned by batch rather than by individual row. That prevents rows from the same fermentation batch from leaking across train/validation/test sets. The 91–100 fault-containing regime has only ten batches, so any split involving those batches will have small sample sizes; report that limitation when evaluating fault detection.

## 9. Draw the figures

```bash
python -m visualization.generate_all --data-path "$DATA/100_Batches_IndPenSim_V3.csv"
```

This draws 36 figures and saves each one as PNG and SVG.
Open `outputs/visualizations/gallery.html` to see them all on one page.
[FIGURE_CATALOG.md](outputs/visualizations/FIGURE_CATALOG.md) says what each figure shows and which data it uses.

### Process

![Trajectories of the main process variables](outputs/visualizations/process_variables/multi_panel_process_trajectories.png)

![Correlation between process variables](outputs/visualizations/process_variables/process_variable_correlation.png)

### Raman spectra

![Raman spectra of one batch over time](outputs/visualizations/raman_spectroscopy/raman_spectral_heatmap.png)

![Mean Raman spectrum of each operating regime](outputs/visualizations/raman_spectroscopy/raman_regime_variation.png)

### Monitoring

![Temperature of a faulty batch compared with the average of five good batches](outputs/visualizations/batch_monitoring/process_deviation_batch95.png)

![Batches grouped by their process variables](outputs/visualizations/statistical_analysis/process_pca_biplot.png)

### When each measurement is known

![Online and laboratory measurements over time](outputs/visualizations/measurement_availability/online_vs_offline_measurements.png)

## 10. Find unusual batches

```bash
python 08_rank_batches.py --data "$DATA/100_Batches_IndPenSim_V3.csv"
```

The script compares every batch with all the others, hour by hour, and puts the batch that moved furthest away first.
`batch_ranking.csv` also says which variable was the main reason.

![One dot per batch. The ten batches with a recorded fault are among the furthest away](indpensim_analysis/batch_ranking.png)

The script never looks at the fault labels.
Even so, all ten batches with a recorded fault are in the first 17 places out of 100.

The other seven are batches 7, 20, 39, 44, 67, 73 and 75.
In batches 7, 67 and 75 the pH falls to 5.7, 5.4 and 6.0, while it stays near 6.5 in a normal batch.

Two limits to know about:

- The score needs the whole batch, so it is for looking back and not for raising an alarm during a run.
- This way of scoring was chosen after comparing a few on these same 100 batches. It describes this dataset, and other data can give a different result.

## Test it

```bash
pip install pytest
python -m pytest
```

The tests need no download.
They make a small dataset with the same broken header, run every script on it, and check the results.

To check your copy of the real data, run `02_profile.py` and open `project_report_alignment.json`.
Every value under `checks` should be `true`: 100 batches, 113,935 rows, and Raman channels 201 to 2400.

## Research and modelling guardrails

The supplied project report describes the current benchmark as 100 simulated batches and states 113,935 rows, 39 online variables, and Raman channels 201–2400. The published Mendeley description identifies the operating groups as batches 1–30 recipe-driven, 31–60 operator-controlled, 61–90 APC-controlled, and 91–100 fault-containing.

Keep these distinctions when preparing model inputs:

1. **Online-style process measurements:** possible inputs only after confirming their meaning and timestamp.
2. **Raman channels:** potential online spectral inputs; verify when each spectrum became available and apply consistent preprocessing.
3. **Offline laboratory assays:** the report uses a four-hour delay. Do not feed the assay value to a model before its simulated availability time.
4. **Retrospective true-state/reference variables:** reserve for reference or evaluation, not online model features.
5. **Batch IDs and fault/endpoint labels:** use for grouping, splitting, and target evaluation; do not feed labels into the model as predictors.

Column classification is intentionally conservative and name-based. Treat it as an audit starting point, not a substitute for the dataset dictionary or source documentation. A column labelled `unknown_needs_manual_review` should not be used automatically.

## Suggested first workflow

1. Run `01_inventory.py` and inspect `file_manifest.csv`.
2. Run `02_profile.py` with `--chunksize 5000`.
3. Review `project_report_alignment.json`, `batch_profile.csv`, and `column_classification.csv`.
4. Extract one healthy batch (for example, batch 10) and one fault-containing batch (for example, batch 95) using `03_extract_batch.py`.
5. Plot selected variables and Raman data using `04_plot_batch.py`.
6. Create `batch_split.csv` only after confirming that the detected batch identifiers are correct.

Do not use any performance claims from the profile output; the scripts inspect the data and do not train or validate the monitoring/soft-sensor models.

## Licence

The code is under the [MIT License](LICENSE).
The IndPenSim dataset has its own licence, given on its Mendeley Data page.
