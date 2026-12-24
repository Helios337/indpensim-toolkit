"""Run the scripts the way the README does, on the small dataset."""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from conftest import BATCHES, CHANNELS, ROOT


def run(script, *args, cwd, expect=0):
    command = [sys.executable, *(script if isinstance(script, list) else [str(ROOT / script)]), *map(str, args)]
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"},
    )
    assert result.returncode == expect, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.fixture(scope="module")
def profiled(dataset, tmp_path_factory):
    folder = tmp_path_factory.mktemp("work")
    run("01_inventory.py", "--data-dir", dataset.parent, cwd=folder)
    run("02_profile.py", "--data-dir", dataset.parent, "--chunksize", 100, cwd=folder)
    return folder


def test_the_profile_finds_every_batch(profiled):
    batches = pd.read_csv(profiled / "indpensim_analysis/batch_profile.csv")
    assert sorted(batches["batch_id"]) == sorted(BATCHES)


def test_reports_do_not_show_folder_names(profiled, dataset):
    for path in (profiled / "indpensim_analysis").iterdir():
        assert dataset.parent.parent.name not in path.read_text(encoding="utf-8"), path.name
    summary = json.loads((profiled / "indpensim_analysis/dataset_summary.json").read_text())
    assert summary["dataset_root"] == "dataset"
    assert summary["output_directory"] == "indpensim_analysis"


def test_one_batch_is_extracted_without_naming_the_file(dataset, tmp_path):
    run("03_extract_batch.py", "--data-dir", dataset.parent, "--batch", 95, "--chunksize", 100, cwd=tmp_path)
    frame = pd.read_csv(tmp_path / "indpensim_analysis/batch_095.csv")
    assert frame["Batch ID"].unique().tolist() == [95]
    assert frame["2400"].between(2400, 2400.1).all()


def test_a_batch_that_does_not_exist_is_an_error(dataset, tmp_path):
    output = run("03_extract_batch.py", "--data-dir", dataset.parent, "--batch", 77, cwd=tmp_path, expect=1)
    assert "No rows found for batch 77" in output


def test_a_batch_is_plotted(dataset, tmp_path):
    run("04_plot_batch.py", "--data-dir", dataset.parent, "--batch", 95, "--raman", "--raman-row", 5,
        "--columns", "pH(pH:pH),Temperature(T:K)", cwd=tmp_path)
    names = {path.name for path in (tmp_path / "indpensim_analysis/plots").iterdir()}
    assert names == {"batch_095_trajectories.png", "batch_095_raman_row_5.png"}


def test_the_split_never_shares_a_batch(profiled):
    run("06_make_batch_split.py", cwd=profiled)
    first = pd.read_csv(profiled / "indpensim_analysis/batch_split.csv")
    run("06_make_batch_split.py", cwd=profiled)
    pd.testing.assert_frame_equal(first, pd.read_csv(profiled / "indpensim_analysis/batch_split.csv"))
    assert first["batch_id"].is_unique
    assert set(first["split"]) == {"train", "validation", "test"}


def test_the_quick_overview(dataset, tmp_path):
    run("07_data_overview.py", "--data", dataset, cwd=tmp_path)
    folder = tmp_path / "indpensim_analysis/quick_overview"
    summary = json.loads((folder / "overview_summary.json").read_text())
    assert summary["batch_column_candidate"] == "Batch ID"
    assert summary["selected_unique_counts"]["Batch ID"] == len(BATCHES)
    assert summary["dataset_file"] == dataset.name
    assert "Batch column candidate: Batch ID" in (folder / "overview.md").read_text(encoding="utf-8")


def test_the_summary_table_does_not_count_as_measurements(dataset, tmp_path):
    """The download has a second table, with one row per batch. The row check used to fail because of it."""
    folder = tmp_path / "download"
    folder.mkdir()
    (folder / dataset.name).symlink_to(dataset)
    (folder / "Statistics.csv").write_text(
        "Batch ref,Yield (kg)\n" + "".join(f"{batch},5\n" for batch in BATCHES), encoding="utf-8")
    run("02_profile.py", "--data-dir", folder, "--chunksize", 100, cwd=tmp_path)
    values = json.loads((tmp_path / "indpensim_analysis/project_report_alignment.json").read_text())["detected_values"]
    rows = len(dataset.read_text(encoding="utf-8").splitlines()) - 1
    assert values["sum_of_rows_across_all_tabular_files"] == rows + len(BATCHES)
    assert values["sum_of_rows_in_tables_with_a_time_column"] == rows


def test_every_figure_is_drawn_and_listed(dataset, tmp_path):
    run(["-m", "visualization.generate_all"], "--data-path", dataset, "--output-root", "figures",
        "--dpi", 40, "--raman-pca-samples", 100, cwd=tmp_path)
    folder = tmp_path / "figures"
    report = json.loads((folder / "generation_report.json").read_text())
    assert [section["status"] for section in report["sections"]] == ["ok"] * 6
    assert report["schema"]["raman_columns"] == len(CHANNELS)

    pictures = sorted(path.relative_to(folder).as_posix() for path in folder.glob("*/*.png"))
    catalog = (folder / "FIGURE_CATALOG.md").read_text(encoding="utf-8")
    gallery = (folder / "gallery.html").read_text(encoding="utf-8")
    assert report["figure_count"] == len(pictures) > 0
    for picture in pictures:
        assert f"`{picture}`" in catalog
        assert f'src="{picture}"' in gallery
    for text in (catalog, gallery, json.dumps(report)):
        assert str(tmp_path) not in text and str(dataset.parent) not in text


def test_a_failed_section_is_not_hidden(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("Time (h),Batch ID,Temperature(T:K)\n0.2,1,298\n0.4,1,299\n", encoding="utf-8")
    output = run(["-m", "visualization.generate_all"], "--data-path", table, "--dpi", 40, cwd=tmp_path, expect=1)
    assert "did not finish" in output
