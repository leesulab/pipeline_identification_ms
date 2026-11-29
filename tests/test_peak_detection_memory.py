"""Tests de préparation mémoire des données MS1."""

import numpy as np
import pandas as pd

from scripts.processing.peak_detection import (
    PeakDetector,
)


def test_prepare_data_selects_ms1_and_float32() -> None:
    raw = pd.DataFrame(
        {
            "mslevel": [1, 2, 1, 1],
            "mz": [100.123456, 200.0, 300.5, np.inf],
            "intensity": [1000.0, 2000.0, 3000.0, 4.0],
            "rt": [1.0, 2.0, 3.0, 4.0],
            "dt": [10.0, 20.0, 30.0, 40.0],
            "unused_large_column": [
                "a" * 100,
                "b" * 100,
                "c" * 100,
                "d" * 100,
            ],
        }
    )

    prepared = PeakDetector().prepare_data(raw)

    assert prepared is not None

    assert list(prepared.columns) == [
        "mz",
        "intensity",
        "drift_time",
        "retention_time",
    ]

    assert len(prepared) == 2

    assert all(
        dtype == np.dtype("float32")
        for dtype in prepared.dtypes
    )

    # Le DataFrame source n’est pas modifié.
    assert "unused_large_column" in raw.columns
    assert raw["mslevel"].dtype == np.dtype("int64")


def test_prepare_data_rejects_missing_columns() -> None:
    raw = pd.DataFrame(
        {
            "mslevel": [1],
            "mz": [100.0],
        }
    )

    try:
        PeakDetector().prepare_data(raw)
    except ValueError as error:
        assert "Colonnes requises absentes" in str(error)
    else:
        raise AssertionError(
            "Une ValueError était attendue."
        )
