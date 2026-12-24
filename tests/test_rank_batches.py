"""The batch ranking finds the batch that behaves differently, without being told which one it is."""
import importlib

import numpy as np
import pandas as pd
import pytest

from test_scripts import run

ranking = importlib.import_module("08_rank_batches")
VARIABLES = ["Temperature(T:K)", "pH(pH:pH)"]


def table(odd_batch=17, batches=30, hours=40):
    """Thirty similar batches. One of them loses its pH control after hour 20."""
    rng = np.random.default_rng(5)
    rows = []
    for batch in range(1, batches + 1):
        for step in range(hours * 5 - batch % 7):
            time = 0.2 * (step + 1)
            ph = 6.5 - (0.4 if batch == odd_batch and time > 20 else 0)
            rows.append((time, batch, 298 + rng.normal(0, 0.2), ph + rng.normal(0, 0.03), int(batch == 3)))
    return pd.DataFrame(rows, columns=["Time (h)", "Batch ID", *VARIABLES, ranking.FAULT_COLUMN])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("ranking") / "batches.csv"
    table().to_csv(path, index=False)
    return path


def test_the_odd_batch_comes_first(data):
    hourly, faults = ranking.hourly_means(data, chunksize=700)
    first = ranking.rank_batches(hourly).iloc[0]
    assert (first["batch"], first["main_variable"]) == (17, "pH(pH:pH)")
    assert first["hour_of_largest_distance"] > 20
    assert first["score"] > 5
    assert faults[faults].index.tolist() == [3]


def test_small_chunks_give_the_same_means(data):
    whole, _ = ranking.hourly_means(data, chunksize=100_000)
    parts, _ = ranking.hourly_means(data, chunksize=130)
    pd.testing.assert_frame_equal(whole, parts)


def test_a_batch_is_compared_with_the_others_only(data):
    """Compare the fast calculation with the plain one: remove the batch, then take mean and spread."""
    hourly, _ = ranking.hourly_means(data)
    result = ranking.rank_batches(hourly).set_index("batch")
    floor = hourly.std(ddof=0) * ranking.MIN_SPREAD
    for batch in (1, 17, 30):
        rest = hourly.drop(index=batch, level="batch").groupby("hour")
        enough = rest.count() >= ranking.MIN_OTHER_BATCHES
        spread = rest.std().clip(lower=floor, axis=1)
        distance = ((hourly.loc[batch] - rest.mean()).abs() / spread).where(enough)
        expected = np.percentile(distance.max(axis=1).dropna(), 95)
        assert result.loc[batch, "score"] == pytest.approx(expected, abs=0.006)


def test_a_constant_variable_and_a_gap_do_not_break_the_score(data):
    hourly, _ = ranking.hourly_means(data)
    hourly = hourly.assign(constant=1.0)
    hourly.iloc[5:40, 0] = np.nan
    result = ranking.rank_batches(hourly)
    assert len(result) == 30 and np.isfinite(result["score"]).all()
    assert "constant" not in set(result["main_variable"])


def test_the_script_does_not_use_the_fault_labels(data, tmp_path):
    output = run("08_rank_batches.py", "--data", data, cwd=tmp_path)
    assert "1 of 30 batches have a recorded fault" in output
    assert (tmp_path / "indpensim_analysis/batch_ranking.png").stat().st_size > 10_000
    first = pd.read_csv(tmp_path / "indpensim_analysis/batch_ranking.csv")

    other = tmp_path / "other.csv"
    pd.read_csv(data).drop(columns=ranking.FAULT_COLUMN).to_csv(other, index=False)
    run("08_rank_batches.py", "--data", other, "--output-dir", "second", cwd=tmp_path)
    second = pd.read_csv(tmp_path / "second/batch_ranking.csv")
    pd.testing.assert_frame_equal(first.drop(columns="fault_recorded"), second)


@pytest.mark.parametrize(
    "arguments,message",
    [(["--columns", "Colour"], "Not in batches.csv: Colour"), (["--data", "missing.csv"], "Dataset not found")],
)
def test_wrong_input_gets_a_clear_message(data, tmp_path, arguments, message):
    assert message in run("08_rank_batches.py", "--data", data, *arguments, cwd=tmp_path, expect=1)


def test_too_few_batches_get_a_clear_message(tmp_path):
    path = tmp_path / "few.csv"
    table(batches=5, hours=5).to_csv(path, index=False)
    assert "needs 11 batches or more" in run("08_rank_batches.py", "--data", path, cwd=tmp_path, expect=1)
