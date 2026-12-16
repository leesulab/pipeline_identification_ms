"""Tests des distributions de preuves scientifiques."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from api.result_summary import (
    summarize_identified_features,
)


def test_evidence_distributions(tmp_path: Path) -> None:
    path = tmp_path / "features_complete.parquet"

    pq.write_table(
        pa.table({
            "feature_idx": [1, 1, 2, 3, 4],
            "match_name": [
                "A", "B", "C", "D", None,
            ],
            "global_score": [
                0.9, 0.8, 0.7, 0.6, None,
            ],
            "confidence_level": [
                1, 2, 2, 3, None,
            ],
            "samples": [
                "S1", "S1", "S2", "S3", "S3",
            ],
            "rt_source": [
                "obs", "obs", "pred", "none", None,
            ],
            "ccs_source": [
                "exp", "exp", "pred", "none", None,
            ],
            "ms2_comparison_performed": [
                True, True, True, False, False,
            ],
            "ms2_score_applied_to_confidence": [
                True, False, False, False, False,
            ],
        }),
        path,
    )

    summary = summarize_identified_features(path)

    assert summary["rt_source_distribution"] == [
        {
            "source": "none",
            "row_count": 1,
            "feature_count": 1,
        },
        {
            "source": "obs",
            "row_count": 2,
            "feature_count": 1,
        },
        {
            "source": "pred",
            "row_count": 1,
            "feature_count": 1,
        },
    ]

    assert summary["ccs_source_distribution"] == [
        {
            "source": "exp",
            "row_count": 2,
            "feature_count": 1,
        },
        {
            "source": "none",
            "row_count": 1,
            "feature_count": 1,
        },
        {
            "source": "pred",
            "row_count": 1,
            "feature_count": 1,
        },
    ]

    assert summary["ms2_confidence_distribution"] == [
        {
            "status": "contributive",
            "row_count": 1,
            "feature_count": 1,
        },
        {
            "status": "informative",
            "row_count": 2,
            "feature_count": 2,
        },
        {
            "status": "not_compared",
            "row_count": 1,
            "feature_count": 1,
        },
    ]


def test_legacy_evidence_distributions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "features_complete.parquet"

    pq.write_table(
        pa.table({
            "feature_idx": [1],
            "match_name": ["A"],
            "global_score": [0.8],
            "confidence_level": [2],
            "samples": ["S1"],
        }),
        path,
    )

    summary = summarize_identified_features(path)

    assert summary["rt_source_distribution"] == []
    assert summary["ccs_source_distribution"] == []
    assert summary["ms2_confidence_distribution"] == []
