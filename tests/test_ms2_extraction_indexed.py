import numpy as np
import pandas as pd

from scripts.config.config import Config
from scripts.processing.feature_matrix import (
    FeatureProcessor,
)


def reference_extract(
    ms2,
    source_rt,
    source_dt,
):
    rt_tolerance = (
        Config.MS2_EXTRACTION.rt_tolerance
    )
    dt_tolerance = (
        Config.MS2_EXTRACTION.dt_tolerance
    )
    decimals = (
        Config.MS2_EXTRACTION
        .mz_round_decimals
    )
    scale = (
        Config.MS2_EXTRACTION
        .intensity_scale
    )
    max_peaks = (
        Config.MS2_EXTRACTION.max_peaks
    )

    window = ms2.loc[
        ms2["rt"].between(
            source_rt - rt_tolerance,
            source_rt + rt_tolerance,
            inclusive="both",
        )
        & ms2["dt"].between(
            source_dt - dt_tolerance,
            source_dt + dt_tolerance,
            inclusive="both",
        )
    ].copy()

    if window.empty:
        return [], [], 0

    window["mz_rounded"] = (
        window["mz"].round(decimals)
    )

    spectrum = (
        window
        .groupby(
            "mz_rounded",
            as_index=False,
            sort=True,
        )["intensity"]
        .sum()
    )

    maximum = spectrum["intensity"].max()

    spectrum["normalized"] = (
        spectrum["intensity"]
        / maximum
        * scale
    ).round(0).astype(int)

    spectrum = spectrum.nlargest(
        max_peaks,
        "intensity",
    )

    return (
        spectrum["mz_rounded"].tolist(),
        spectrum["normalized"].tolist(),
        len(window),
    )


def test_indexed_ms2_matches_between_reference(
    monkeypatch,
):
    monkeypatch.setattr(
        Config.MS2_EXTRACTION,
        "rt_tolerance",
        0.01,
    )
    monkeypatch.setattr(
        Config.MS2_EXTRACTION,
        "dt_tolerance",
        0.5,
    )

    features = pd.DataFrame([
        {
            "source_sample": "sample_A",
            "source_rt": 10.0,
            "source_dt": 5.0,
        },
        {
            "source_sample": "sample_A",
            "source_rt": 12.0,
            "source_dt": 7.0,
        },
    ])

    ms2 = pd.DataFrame([
        {
            "scanid": 1,
            "rt": 9.99,
            "dt": 4.5,
            "mz": 100.0001,
            "intensity": 10.0,
        },
        {
            "scanid": 2,
            "rt": 10.0,
            "dt": 5.0,
            "mz": 100.0002,
            "intensity": 20.0,
        },
        {
            "scanid": 3,
            "rt": 10.01,
            "dt": 5.5,
            "mz": 150.0,
            "intensity": 30.0,
        },
        {
            "scanid": 4,
            "rt": 10.011,
            "dt": 5.0,
            "mz": 999.0,
            "intensity": 999.0,
        },
        {
            "scanid": 5,
            "rt": 12.0,
            "dt": 7.0,
            "mz": 200.0,
            "intensity": 50.0,
        },
        {
            "scanid": 6,
            "rt": np.nan,
            "dt": 5.0,
            "mz": 300.0,
            "intensity": 60.0,
        },
    ])

    result = (
        FeatureProcessor()
        ._extract_ms2_spectra_optimized(
            features,
            {"sample_A": ms2},
        )
    )
    assert "peaks_mz_ms2" in features.columns
    assert "ms2_scan_count" in features.columns
    assert "ms2_rt_tolerance_used" in features.columns

    for position, feature in (
        features.iterrows()
    ):
        expected = reference_extract(
            ms2,
            feature["source_rt"],
            feature["source_dt"],
        )

        assert (
            result.iloc[position][
                "peaks_mz_ms2"
            ]
            == expected[0]
        )
        assert (
            result.iloc[position][
                "peaks_intensities_ms2"
            ]
            == expected[1]
        )
        assert (
            result.iloc[position][
                "ms2_fragment_count_raw"
            ]
            == expected[2]
        )

    assert (
        result.iloc[0][
            "ms2_rt_tolerance_used"
        ]
        == 0.01
    )
    assert (
        result.iloc[0][
            "ms2_dt_tolerance_used"
        ]
        == 0.5
    )
