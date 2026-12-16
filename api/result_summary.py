"""Synthèse scientifique des résultats d’identification."""

from pathlib import Path
from typing import Any, Dict, Optional

import duckdb
import pyarrow.parquet as pq


def _safe_integer(value: Any) -> int:
    """Convertit une valeur agrégée absente en zéro."""
    return int(value) if value is not None else 0


def _safe_float(
    value: Any,
) -> Optional[float]:
    """Convertit une valeur agrégée en nombre flottant."""
    return float(value) if value is not None else None


MS2_SUMMARY_COLUMNS = {
    "has_ms2_db",
    "peaks_mz_ms2",
    "ms2_comparison_performed",
    "ms2_comparison_status",
    "ms2_similarity_score",
    "ms2_matched_peak_count",
}


def _empty_ms2_summary() -> Dict[str, Any]:
    """Résumé compatible pour les anciens résultats."""
    return {
        "ms2_summary_available": False,
        "ms2_database_reference_count": 0,
        "ms2_experimental_spectrum_count": 0,
        "ms2_comparison_count": 0,
        "ms2_positive_count": 0,
        "ms2_below_threshold_count": 0,
        "ms2_no_matched_peaks_count": 0,
        "ms2_not_compared_count": 0,
        "ms2_positive_rate": None,
        "ms2_median_similarity_score": None,
        "ms2_max_similarity_score": None,
        "ms2_median_matched_peak_count": None,
        "ms2_status_distribution": [],
    }


def _summarize_source_distribution(
    connection: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    column_name: str,
    available_columns: set,
) -> list:
    """
    Répartit les candidats identifiés selon une provenance.

    Les anciens Parquet sans colonne de provenance
    retournent une distribution vide.
    """
    allowed_columns = {
        "rt_source",
        "ccs_source",
    }

    if column_name not in allowed_columns:
        raise ValueError(
            f"Colonne de provenance non autorisée : "
            f"{column_name}"
        )

    if column_name not in available_columns:
        return []

    rows = connection.execute(
        f"""
        SELECT
            CAST({column_name} AS VARCHAR) AS source,
            COUNT(*) AS row_count,
            COUNT(DISTINCT feature_idx)
                AS feature_count
        FROM read_parquet(?)
        WHERE match_name IS NOT NULL
          AND TRIM(match_name) <> ''
          AND {column_name} IS NOT NULL
        GROUP BY source
        ORDER BY source
        """,
        [str(parquet_path)],
    ).fetchall()

    return [
        {
            "source": str(source),
            "row_count": _safe_integer(row_count),
            "feature_count": _safe_integer(
                feature_count
            ),
        }
        for source, row_count, feature_count in rows
    ]


def _summarize_ms2_confidence_distribution(
    connection: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    available_columns: set,
) -> list:
    """Répartit les candidats selon la contribution MS2."""

    required_columns = {
        "ms2_comparison_performed",
        "ms2_score_applied_to_confidence",
    }

    if not required_columns.issubset(
        available_columns
    ):
        return []

    rows = connection.execute(
        """
        SELECT
            CASE
                WHEN ms2_comparison_performed
                     IS DISTINCT FROM TRUE
                    THEN 'not_compared'
                WHEN ms2_score_applied_to_confidence
                     IS TRUE
                    THEN 'contributive'
                ELSE 'informative'
            END AS status,
            COUNT(*) AS row_count,
            COUNT(DISTINCT feature_idx)
                AS feature_count
        FROM read_parquet(?)
        WHERE match_name IS NOT NULL
          AND TRIM(match_name) <> ''
        GROUP BY status
        ORDER BY status
        """,
        [str(parquet_path)],
    ).fetchall()

    return [
        {
            "status": str(status),
            "row_count": _safe_integer(row_count),
            "feature_count": _safe_integer(
                feature_count
            ),
        }
        for status, row_count, feature_count in rows
    ]


def _summarize_ms2(
    connection: duckdb.DuckDBPyConnection,
    parquet_path: Path,
) -> Dict[str, Any]:
    """
    Calcule les indicateurs MS2 sur les candidats identifiés.

    Les lignes sans candidat, issues de la fusion gauche des
    features, ne participent pas aux statistiques.
    """
    column_names = set(
        pq.ParquetFile(
            parquet_path
        ).schema_arrow.names
    )

    if not MS2_SUMMARY_COLUMNS.issubset(
        column_names
    ):
        return _empty_ms2_summary()

    aggregate = connection.execute(
        """
        SELECT
            COUNT(*) FILTER (
                WHERE has_ms2_db = 1
            ) AS database_reference_count,

            COUNT(*) FILTER (
                WHERE peaks_mz_ms2 IS NOT NULL
                AND ARRAY_LENGTH(peaks_mz_ms2) > 0
            ) AS experimental_spectrum_count,

            COUNT(*) FILTER (
                WHERE ms2_comparison_performed = TRUE
            ) AS comparison_count,

            COUNT(*) FILTER (
                WHERE ms2_comparison_status =
                    'above_threshold'
            ) AS positive_count,

            COUNT(*) FILTER (
                WHERE ms2_comparison_status =
                    'below_threshold'
            ) AS below_threshold_count,

            COUNT(*) FILTER (
                WHERE ms2_comparison_status =
                    'no_matched_peaks'
            ) AS no_matched_peaks_count,

            COUNT(*) FILTER (
                WHERE ms2_comparison_status =
                    'not_compared'
            ) AS not_compared_count,

            MEDIAN(ms2_similarity_score) FILTER (
                WHERE ms2_comparison_performed = TRUE
            ) AS median_similarity_score,

            MAX(ms2_similarity_score) FILTER (
                WHERE ms2_comparison_performed = TRUE
            ) AS max_similarity_score,

            MEDIAN(ms2_matched_peak_count) FILTER (
                WHERE ms2_comparison_performed = TRUE
            ) AS median_matched_peak_count

        FROM read_parquet(?)

        WHERE match_name IS NOT NULL
        AND TRIM(match_name) <> ''
        """,
        [str(parquet_path)],
    ).fetchone()

    status_rows = connection.execute(
        """
        SELECT
            ms2_comparison_status,
            COUNT(*) AS row_count,
            COUNT(DISTINCT feature_idx)
                AS feature_count

        FROM read_parquet(?)

        WHERE match_name IS NOT NULL
        AND TRIM(match_name) <> ''
        AND ms2_comparison_status IS NOT NULL

        GROUP BY ms2_comparison_status
        ORDER BY ms2_comparison_status
        """,
        [str(parquet_path)],
    ).fetchall()

    (
        database_reference_count,
        experimental_spectrum_count,
        comparison_count,
        positive_count,
        below_threshold_count,
        no_matched_peaks_count,
        not_compared_count,
        median_similarity_score,
        max_similarity_score,
        median_matched_peak_count,
    ) = aggregate

    comparison_count = _safe_integer(
        comparison_count
    )
    positive_count = _safe_integer(
        positive_count
    )

    positive_rate = (
        positive_count / comparison_count
        if comparison_count > 0
        else None
    )

    return {
        "ms2_summary_available": True,
        "ms2_database_reference_count":
            _safe_integer(
                database_reference_count
            ),
        "ms2_experimental_spectrum_count":
            _safe_integer(
                experimental_spectrum_count
            ),
        "ms2_comparison_count":
            comparison_count,
        "ms2_positive_count":
            positive_count,
        "ms2_below_threshold_count":
            _safe_integer(
                below_threshold_count
            ),
        "ms2_no_matched_peaks_count":
            _safe_integer(
                no_matched_peaks_count
            ),
        "ms2_not_compared_count":
            _safe_integer(
                not_compared_count
            ),
        "ms2_positive_rate":
            positive_rate,
        "ms2_median_similarity_score":
            _safe_float(
                median_similarity_score
            ),
        "ms2_max_similarity_score":
            _safe_float(
                max_similarity_score
            ),
        "ms2_median_matched_peak_count":
            _safe_float(
                median_matched_peak_count
            ),
        "ms2_status_distribution": [
            {
                "status": str(status),
                "row_count":
                    _safe_integer(row_count),
                "feature_count":
                    _safe_integer(feature_count),
            }
            for (
                status,
                row_count,
                feature_count,
            ) in status_rows
        ],
    }


def summarize_identified_features(
    parquet_path: Path,
) -> Dict[str, Any]:
    """
    Calcule les indicateurs principaux sans charger le Parquet
    complet dans pandas.

    Une même feature peut produire plusieurs lignes lorsqu’elle
    possède plusieurs correspondances dans la base.
    """
    if not parquet_path.is_file():
        raise FileNotFoundError(
            "Table des features complètes introuvable : "
            f"{parquet_path}."
        )

    connection = duckdb.connect()

    try:
        aggregate = connection.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT feature_idx)
                    AS unique_feature_count,
                COUNT(*) FILTER (
                    WHERE match_name IS NOT NULL
                      AND TRIM(match_name) <> ''
                ) AS identified_row_count,
                COUNT(DISTINCT feature_idx) FILTER (
                    WHERE match_name IS NOT NULL
                      AND TRIM(match_name) <> ''
                ) AS identified_feature_count,
                COUNT(DISTINCT match_name) FILTER (
                    WHERE match_name IS NOT NULL
                      AND TRIM(match_name) <> ''
                ) AS distinct_molecule_count,
                MEDIAN(global_score) FILTER (
                    WHERE global_score IS NOT NULL
                ) AS median_global_score
            FROM read_parquet(?)
            """,
            [str(parquet_path)],
        ).fetchone()

        parquet_columns = {
            str(row[0])
            for row in connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [str(parquet_path)],
            ).fetchall()
        }

        rt_source_distribution = (
         _summarize_source_distribution(
          connection,
          parquet_path,
          "rt_source",
          parquet_columns,
         )
        )

        ccs_source_distribution = (
         _summarize_source_distribution(
          connection,
          parquet_path,
          "ccs_source",
          parquet_columns,
         )
        )

        ms2_confidence_distribution = (
            _summarize_ms2_confidence_distribution(
                connection,
                parquet_path,
                parquet_columns,
            )
        )

        has_confidence_sublevel = (
            "confidence_sublevel"
            in parquet_columns
        )

        confidence_rows = connection.execute(
            """
            SELECT
            CAST(confidence_level AS INTEGER)
            AS confidence_level,
            COUNT(*) AS row_count,
            COUNT(DISTINCT feature_idx)
            AS feature_count
            FROM read_parquet(?)
            WHERE confidence_level IS NOT NULL
            GROUP BY confidence_level
            ORDER BY confidence_level
            """,
            [str(parquet_path)],
        ).fetchall()

        if has_confidence_sublevel:
            confidence_sublevel_rows = (
                connection.execute(
                    """
                    SELECT
                    CAST(confidence_level AS INTEGER)
                    AS confidence_level,
                    CAST(confidence_sublevel AS VARCHAR)
                    AS confidence_sublevel,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT feature_idx)
                    AS feature_count
                    FROM read_parquet(?)
                    WHERE confidence_level IS NOT NULL
                    AND confidence_sublevel IS NOT NULL
                    AND TRIM(
                        CAST(
                            confidence_sublevel
                            AS VARCHAR
                        )
                    ) <> ''
                    GROUP BY
                        confidence_level,
                        confidence_sublevel
                    ORDER BY
                        confidence_level,
                        confidence_sublevel
                    """,
                    [str(parquet_path)],
                ).fetchall()
            )
        else:
            confidence_sublevel_rows = []

        sample_statistics_rows = connection.execute(
            """
            WITH expanded_samples AS (
                SELECT
                    feature_idx,
                    match_name,
                    global_score,
                    TRIM(sample_name) AS sample_name
                FROM read_parquet(?),
                UNNEST(
                    STRING_SPLIT(samples, ',')
                ) AS expanded(sample_name)
                WHERE samples IS NOT NULL
                  AND TRIM(samples) <> ''
                  AND TRIM(sample_name) <> ''
            )
            SELECT
                sample_name,
                COUNT(DISTINCT feature_idx)
                    AS unique_feature_count,
                COUNT(DISTINCT feature_idx) FILTER (
                    WHERE match_name IS NOT NULL
                      AND TRIM(match_name) <> ''
                ) AS identified_feature_count,
                COUNT(*) FILTER (
                    WHERE match_name IS NOT NULL
                      AND TRIM(match_name) <> ''
                ) AS identified_row_count,
                MEDIAN(global_score) FILTER (
                    WHERE global_score IS NOT NULL
                ) AS median_global_score
            FROM expanded_samples
            GROUP BY sample_name
            ORDER BY sample_name
            """,
            [str(parquet_path)],
        ).fetchall()

        sample_rows = connection.execute(
            """
            SELECT DISTINCT
                TRIM(sample_name) AS sample_name
            FROM (
                SELECT
                    UNNEST(
                        STRING_SPLIT(samples, ',')
                    ) AS sample_name
                FROM read_parquet(?)
                WHERE samples IS NOT NULL
                  AND TRIM(samples) <> ''
            )
            WHERE TRIM(sample_name) <> ''
            """,
            [str(parquet_path)],
        ).fetchall()
        ms2_summary = _summarize_ms2(
            connection,
            parquet_path,
        )

    finally:
        connection.close()

    (
        row_count,
        unique_feature_count,
        identified_row_count,
        identified_feature_count,
        distinct_molecule_count,
        median_global_score,
    ) = aggregate

    row_count = _safe_integer(row_count)
    identified_row_count = _safe_integer(
        identified_row_count
    )
    identified_feature_count = _safe_integer(
        identified_feature_count
    )
    unique_feature_count = _safe_integer(
        unique_feature_count
    )

    identification_rate = (
        identified_row_count / row_count
        if row_count > 0
        else 0.0
    )

    feature_identification_rate = (
        identified_feature_count
        / unique_feature_count
        if unique_feature_count > 0
        else 0.0
    )

    sample_statistics = []

    for (
        sample_name,
        sample_feature_count,
        sample_identified_feature_count,
        sample_identified_row_count,
        sample_median_global_score,
    ) in sample_statistics_rows:
        sample_feature_count = _safe_integer(
            sample_feature_count
        )

        sample_identified_feature_count = (
            _safe_integer(
                sample_identified_feature_count
            )
        )

        sample_feature_identification_rate = (
            sample_identified_feature_count
            / sample_feature_count
            if sample_feature_count > 0
            else 0.0
        )

        sample_statistics.append(
            {
                "sample_name": str(sample_name),
                "unique_feature_count":
                    sample_feature_count,
                "identified_feature_count":
                    sample_identified_feature_count,
                "feature_identification_rate":
                    sample_feature_identification_rate,
                "identified_row_count":
                    _safe_integer(
                        sample_identified_row_count
                    ),
                "median_global_score":
                    _safe_float(
                        sample_median_global_score
                    ),
            }
        )

    sublevels_by_level = {}

    for (
        level,
        sublevel,
        sublevel_rows,
        sublevel_features,
    ) in confidence_sublevel_rows:
        numeric_level = int(level)

        sublevels_by_level.setdefault(
            numeric_level,
            [],
        ).append({
            "confidence_sublevel": str(
                sublevel
            ),
            "row_count": _safe_integer(
                sublevel_rows
            ),
            "feature_count": _safe_integer(
                sublevel_features
            ),
        })

    confidence_distribution = [
        {
            "confidence_level": int(level),
            "row_count": _safe_integer(
                level_rows
            ),
            "feature_count": _safe_integer(
                feature_count
            ),
            "sublevels": sublevels_by_level.get(
                int(level),
                [],
            ),
        }
        for (
            level,
            level_rows,
            feature_count,
        ) in confidence_rows
    ]

    return {
        "row_count": row_count,
        "unique_feature_count": unique_feature_count,
        "identified_row_count": identified_row_count,
        "identification_rate": identification_rate,
        "identified_feature_count":
            identified_feature_count,
        "feature_identification_rate":
            feature_identification_rate,
        "distinct_molecule_count": _safe_integer(
            distinct_molecule_count
        ),
        "median_global_score": _safe_float(
            median_global_score
        ),
        "sample_count": len(sample_rows),
        "sample_statistics": sample_statistics,
        "rt_source_distribution":
  rt_source_distribution,
 "ms2_confidence_distribution":
  ms2_confidence_distribution,
 "ccs_source_distribution":
  ccs_source_distribution,
 "confidence_distribution":
            confidence_distribution,
        **ms2_summary,
    }
