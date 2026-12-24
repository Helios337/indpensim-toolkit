"""A small stand-in for the 2.4 GB dataset, with the same broken header as the real file."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHANNELS = list(range(2400, 2300, -1))
PROCESS = [
    "Substrate concentration(S:g/L)",
    "Dissolved oxygen concentration(DO2:mg/L)",
    "Penicillin concentration(P:g/L)",
    "pH(pH:pH)",
    "Temperature(T:K)",
    "Oxygen Uptake Rate(OUR:(g min^{-1}))",
]
BATCHES = (1, 2, 3, 4, 5, 10, 45, 75, 95)


def header() -> str:
    names = [
        "Time (h)",
        "Sugar feed rate(Fs:L/h)",
        *PROCESS,
        "Offline Penicillin concentration(P_offline:P(g L^{-1}))",
        "Fault reference(Fault_ref:Fault ref)",
        "0 - Recipe driven 1 - Operator controlled(Control_ref:Control ref)",
        # One column. The published file does not quote it, so it reads as three.
        "1- No Raman spec, 1-Raman spec recorded,2-PAT control(PAT_ref:PAT ref)",
        "Batch reference(Batch_ref:Batch ref)",
        "Batch ID",
        "Fault flag",
        *[str(channel) for channel in CHANNELS],
    ]
    return ",".join(names)


def batch_rows(batch: int, rng: np.random.Generator) -> list[str]:
    """Batches differ in length, as they do in the real data."""
    rows = []
    for step in range(60 + batch % 4):
        time = round(0.2 * (step + 1), 1)
        process = [5 + rng.random(), 12 + rng.random(), step / 10, 6.5 + rng.random() / 10,
                   298 + rng.random(), 1 + rng.random()]
        assay = f"{step / 10:.2f}" if step % 12 == 0 else ""
        fault = int(batch > 90)
        # Every channel holds its own number plus a little noise, so a shifted column is easy to spot.
        raman = [channel + rng.random() / 10 for channel in CHANNELS]
        rows.append(",".join([
            str(time), "8", *[f"{value:.4f}" for value in process], assay, str(fault), str(int(30 < batch <= 60)),
            "1", str(batch), str(batch), str(fault), *[f"{value:.3f}" for value in raman],
        ]))
    return rows


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("private-folder-name") / "dataset"
    folder.mkdir()
    rng = np.random.default_rng(0)
    lines = [header()]
    for batch in BATCHES:
        lines += batch_rows(batch, rng)
    path = folder / "100_Batches_IndPenSim_V3.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
