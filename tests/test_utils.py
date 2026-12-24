from pathlib import Path

import pandas as pd
import pytest

from conftest import BATCHES, CHANNELS
from indpensim_utils import (
    SPLIT_COLUMN_NAME, batch_regime, classify_column, detect_batch_column, portable_path,
    raman_channel_number, read_header, read_table_chunks, repair_header,
)
from visualization.style import short_label


def test_the_split_column_name_is_joined(dataset):
    names = read_header(dataset)
    assert ", ".join(SPLIT_COLUMN_NAME) in names
    assert names[-1] == str(CHANNELS[-1])


def test_values_stay_under_their_own_column(dataset):
    frame = pd.concat(read_table_chunks(dataset, chunksize=100))
    assert sorted(frame["Batch ID"].unique()) == sorted(BATCHES)
    assert set(frame["Fault flag"]) == {0, 1}
    assert frame["Time (h)"].min() == 0.2
    for channel in (CHANNELS[0], CHANNELS[1], CHANNELS[-1]):
        assert frame[str(channel)].between(channel, channel + 0.1).all()


def test_a_correct_header_is_left_alone(tmp_path):
    names = ["Time (h)", *SPLIT_COLUMN_NAME, "Batch ID"]
    assert repair_header(names, fields_in_row=len(names)) == names

    # Reading back a file that this toolkit wrote must not repair it a second time.
    path = tmp_path / "copy.csv"
    pd.DataFrame([[0.2, 1, 7]], columns=repair_header(names)).to_csv(path, index=False)
    chunk = next(read_table_chunks(path))
    assert chunk["Batch ID"].tolist() == [7]


@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_only_the_wanted_columns_are_read(dataset, tmp_path, kind):
    path = dataset
    if kind == "parquet":
        path = tmp_path / "table.parquet"
        pd.concat(read_table_chunks(dataset)).to_parquet(path, index=False)
    chunk = next(read_table_chunks(path, chunksize=10, usecols=["Batch ID", "Time (h)", "not there"]))
    assert list(chunk.columns) == ["Time (h)", "Batch ID"]
    assert chunk["Batch ID"].tolist() == [BATCHES[0]] * 10


def test_a_shared_report_never_holds_a_full_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert portable_path(tmp_path / "outputs" / "figures") == "outputs/figures"
    assert portable_path(Path.home() / "Documents" / "data.csv") == "data.csv"


@pytest.mark.parametrize("name, expected", [
    ("Batch ID", "batch_identifier"),
    ("Time (h)", "process_time"),
    ("2400", "raman_spectral_channel"),
    ("Offline Penicillin concentration(P_offline:P(g L^{-1}))", "delayed_offline_assay"),
    ("Sugar feed rate(Fs:L/h)", "manipulated_or_control_variable"),
    ("Temperature(T:K)", "process_measurement_candidate"),
    (", ".join(SPLIT_COLUMN_NAME), "unknown_needs_manual_review"),
])
def test_columns_get_the_right_role(name, expected):
    assert classify_column(name)[0] == expected


@pytest.mark.parametrize("batch, regime", [
    (1, "recipe"), (30, "recipe"), (31, "operator"), (60, "operator"),
    (61, "APC"), (90, "APC"), (91, "fault"), (100, "fault"), (101, "outside"), ("x", "unknown"),
])
def test_regime_boundaries(batch, regime):
    assert batch_regime(batch).startswith(regime)


def test_raman_channels_are_only_201_to_2400():
    assert raman_channel_number("201") == 201
    assert raman_channel_number("Raman_2400") == 2400
    assert raman_channel_number("200") is None
    assert raman_channel_number("2401") is None


def test_the_batch_column_is_found():
    assert detect_batch_column(["Time (h)", "Batch ID"]) == "Batch ID"
    assert detect_batch_column(["Time (h)", "Temperature(T:K)"]) is None


@pytest.mark.parametrize("column, label", [
    ("Temperature(T:K)", "Temperature (K)"),
    ("pH(pH:pH)", "pH"),
    ("Oxygen Uptake Rate(OUR:(g min^{-1}))", "Oxygen Uptake Rate (g/min)"),
    ("NH_3 concentration off-line(NH3_offline:NH3 (g L^{-1}))", "NH_3 concentration off-line (g/L)"),
    ("Time (h)", "Time (h)"),
])
def test_axis_labels(column, label):
    assert short_label(column) == label
