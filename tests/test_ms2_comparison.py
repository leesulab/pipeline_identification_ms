import numpy as np
from scipy.spatial.distance import cosine

from scripts.processing.ms2_comparaison import (
    MS2Comparator,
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
