import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from scripts.processing.ms2_comparaison import (
    MS2Comparator,
    classify_ms2_comparison,
)


def similarity(comparator, exp, ref):
    aligned_exp, aligned_ref = (
        comparator.align_spectra_vectorized(
            np.asarray(exp[0], dtype=float),
            np.asarray(exp[1], dtype=float),
            np.asarray(ref[0], dtype=float),
            np.asarray(ref[1], dtype=float),
        )
    )

    return 1.0 - cosine(
        aligned_exp,
        aligned_ref,
    )


def test_identical_spectra_have_similarity_one():
    comparator = MS2Comparator(
        tolerance_mz=0.01
    )

    score = similarity(
        comparator,
        ([100.0, 150.0], [1000, 500]),
        ([100.0, 150.0], [1000, 500]),
    )

    assert np.isclose(score, 1.0)


def test_close_fragments_are_aligned():
    comparator = MS2Comparator(
        tolerance_mz=0.01
    )

    score = similarity(
        comparator,
        ([100.004, 150.005], [1000, 500]),
        ([100.000, 150.000], [1000, 500]),
    )

    assert np.isclose(score, 1.0)


def test_unmatched_fragments_reduce_similarity():
    comparator = MS2Comparator(
        tolerance_mz=0.01
    )

    score = similarity(
        comparator,
        ([100.0, 150.0], [1000, 500]),
        ([100.0, 250.0], [1000, 500]),
    )

    assert 0.0 < score < 1.0


def test_disjoint_spectra_have_zero_similarity():
    comparator = MS2Comparator(
        tolerance_mz=0.01
    )

    score = similarity(
        comparator,
        ([100.0, 150.0], [1000, 500]),
        ([200.0, 250.0], [1000, 500]),
    )

    assert np.isclose(score, 0.0)


def test_hybrid_tolerance_uses_da_floor_at_low_mass():
    comparator = MS2Comparator(
        tolerance_mode="hybrid_ppm",
        tolerance_ppm=10.0,
        tolerance_da_min=0.002,
    )

    tolerances = comparator.fragment_tolerances(
        np.asarray(
            [100.0, 200.0, 500.0, 1000.0]
        )
    )

    assert np.allclose(
        tolerances,
        [0.002, 0.002, 0.005, 0.010],
    )


def test_hybrid_tolerance_aligns_within_ppm_window():
    comparator = MS2Comparator(
        tolerance_mode="hybrid_ppm",
        tolerance_ppm=10.0,
        tolerance_da_min=0.002,
    )

    score = similarity(
        comparator,
        ([500.004], [1000]),
        ([500.000], [1000]),
    )

    assert np.isclose(score, 1.0)


def test_hybrid_tolerance_rejects_outside_ppm_window():
    comparator = MS2Comparator(
        tolerance_mode="hybrid_ppm",
        tolerance_ppm=10.0,
        tolerance_da_min=0.002,
    )

    score = similarity(
        comparator,
        ([500.006], [1000]),
        ([500.000], [1000]),
    )

    assert np.isclose(score, 0.0)


def test_absolute_mode_preserves_historical_behavior():
    comparator = MS2Comparator(
        tolerance_mz=0.01,
        tolerance_mode="absolute_da",
    )

    score = similarity(
        comparator,
        ([100.009], [1000]),
        ([100.000], [1000]),
    )

    assert np.isclose(score, 1.0)


def test_has_ms2_peaks_accepts_parquet_arrays():
    from scripts.processing.ms2_comparaison import (
        has_ms2_peaks,
    )

    assert has_ms2_peaks([100.0])
    assert has_ms2_peaks((100.0,))
    assert has_ms2_peaks(
        np.asarray([100.0])
    )

    assert not has_ms2_peaks([])
    assert not has_ms2_peaks(
        np.asarray([])
    )
    assert not has_ms2_peaks(None)


def test_match_peak_indices_are_one_to_one():
    comparator = MS2Comparator(
        tolerance_mz=0.01,
        tolerance_mode="absolute_da",
    )

    pairs = comparator.match_peak_indices(
        np.asarray(
            [100.000, 100.006, 150.000]
        ),
        np.asarray(
            [100.004, 150.003]
        ),
    )

    assert len(pairs) == 2

    experimental_indices = [
        pair[0] for pair in pairs
    ]
    reference_indices = [
        pair[1] for pair in pairs
    ]

    assert (
        len(experimental_indices)
        == len(set(experimental_indices))
    )
    assert (
        len(reference_indices)
        == len(set(reference_indices))
    )


def test_similarity_result_keeps_best_reference():
    comparator = MS2Comparator(
        tolerance_mz=0.01,
        tolerance_mode="absolute_da",
    )

    row = pd.Series(
        {
            "peaks_mz_ms2": [
                100.0,
                150.0,
            ],
            "peaks_intensities_ms2": [
                1000,
                500,
            ],
            "match_name": "Molecule A",
            "match_adduct": "[M+H]+",
        },
        name=7,
    )

    cache = {
        "Molecule A_[M+H]+": [
            {
                "index": 10,
                "collision_energy": "10 eV",
                "mz": np.asarray(
                    [200.0, 250.0]
                ),
                "intensity": np.asarray(
                    [1000.0, 500.0]
                ),
            },
            {
                "index": 11,
                "collision_energy": "20 eV",
                "mz": np.asarray(
                    [100.0, 150.0]
                ),
                "intensity": np.asarray(
                    [1000.0, 500.0]
                ),
            },
        ]
    }

    index, result = (
        comparator.calculate_similarity_batch(
            (row, cache)
        )
    )

    assert index == 7
    assert np.isclose(
        result["score"],
        1.0,
    )
    assert (
        result["reference_spectrum_index"]
        == 11
    )
    assert (
        result["reference_collision_energy"]
        == "20 eV"
    )
    assert (
        result["matched_peak_count"]
        == 2
    )
    assert (
        result[
            "matched_experimental_indices"
        ]
        == [0, 1]
    )
    assert (
        result[
            "matched_reference_indices"
        ]
        == [0, 1]
    )
    assert np.allclose(
        result["matched_mass_errors_da"],
        [0.0, 0.0],
    )
    assert np.allclose(
        result["matched_mass_errors_ppm"],
        [0.0, 0.0],
    )


def test_ms2_comparison_statuses():
    common = {
        "has_database_reference": True,
        "has_experimental_spectrum": True,
        "comparison_performed": True,
        "score_threshold": 0.2,
    }

    assert classify_ms2_comparison(
        **common,
        matched_peak_count=5,
        similarity_score=0.8,
    ) == "above_threshold"

    assert classify_ms2_comparison(
        **common,
        matched_peak_count=2,
        similarity_score=0.15,
    ) == "below_threshold"

    assert classify_ms2_comparison(
        **common,
        matched_peak_count=0,
        similarity_score=0.0,
    ) == "no_matched_peaks"

    assert classify_ms2_comparison(
        has_database_reference=False,
        has_experimental_spectrum=True,
        comparison_performed=False,
        matched_peak_count=0,
        similarity_score=0.0,
        score_threshold=0.2,
    ) == "not_available"

    assert classify_ms2_comparison(
        has_database_reference=True,
        has_experimental_spectrum=False,
        comparison_performed=False,
        matched_peak_count=0,
        similarity_score=0.0,
        score_threshold=0.2,
    ) == "not_compared"
