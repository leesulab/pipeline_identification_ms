"""Données bornées pour les graphiques par échantillon."""

from pathlib import Path
from typing import Any, Dict

import duckdb


DEFAULT_MAX_POINTS = 5000
MIN_MAX_POINTS = 100
MAX_MAX_POINTS = 10000


def build_sample_scatter(
    parquet_path: Path,
    sample_name: str,
    max_points: int = DEFAULT_MAX_POINTS,
) -> Dict[str, Any]:
    """
    Construit une série scientifique bornée pour un échantillon.

    Une seule ligne est conservée par feature. Lorsqu’une feature
    possède plusieurs candidats, le meilleur niveau de confiance,
    puis le meilleur score global, est retenu.
    """
    if not parquet_path.is_file():
        raise FileNotFoundError(
            "Table des features complètes introuvable : "
            f"{parquet_path}."
        )

    sample_name = sample_name.strip()

    if not sample_name:
        raise ValueError(
            "Le nom de l’échantillon est obligatoire."
        )

    if (
        max_points < MIN_MAX_POINTS
        or max_points > MAX_MAX_POINTS
    ):
        raise ValueError(
            "max_points doit être compris entre "
            f"{MIN_MAX_POINTS} et {MAX_MAX_POINTS}."
        )

    connection = duckdb.connect(database=":memory:")

    try:
        # Le résultat est petit, mais le scan du Parquet peut être
        # parallélisé sans laisser DuckDB consommer toute la RAM.
        connection.execute("SET memory_limit = '512MB'")
        connection.execute("SET threads = 4")

        rows = connection.execute(
            """
            WITH matching_rows AS (
                SELECT
                    feature_idx,
                    mz,
                    retention_time,
                    intensity,
                    CAST(confidence_level AS INTEGER)
                        AS confidence_level,
                    match_name,
                    global_score,
                    ROW_NUMBER() OVER (
                        PARTITION BY feature_idx
                        ORDER BY
                            confidence_level ASC NULLS LAST,
                            global_score DESC NULLS LAST,
                            intensity DESC NULLS LAST
                    ) AS candidate_rank
                FROM read_parquet(?)
                WHERE EXISTS (
                    SELECT 1
                    FROM UNNEST(
                        STRING_SPLIT(samples, ',')
                    ) AS expanded(sample_value)
                    WHERE TRIM(sample_value) = ?
                )
                  AND mz IS NOT NULL
                  AND retention_time IS NOT NULL
                  AND intensity IS NOT NULL
                  AND intensity > 0
            ),
            unique_features AS (
                SELECT
                    feature_idx,
                    mz,
                    retention_time,
                    intensity,
                    confidence_level,
                    match_name,
                    global_score
                FROM matching_rows
                WHERE candidate_rank = 1
            ),
            ranked AS (
                SELECT
                    *,
                    COUNT(*) OVER () AS source_count,
                    ROW_NUMBER() OVER (
                        ORDER BY mz, feature_idx
                    ) AS mz_rank,
                    ROW_NUMBER() OVER (
                        ORDER BY intensity DESC, feature_idx
                    ) AS intensity_rank
                FROM unique_features
            ),
            selected AS (
                SELECT *
                FROM ranked
                WHERE source_count <= ?
                   OR intensity_rank <= 100
                   OR MOD(
                        mz_rank - 1,
                        GREATEST(
                            1,
                            CEIL(
                                source_count::DOUBLE / ?
                            )::BIGINT
                        )
                   ) = 0
                ORDER BY mz
                LIMIT ?
            )
            SELECT
                feature_idx,
                mz,
                retention_time,
                intensity,
                confidence_level,
                match_name,
                global_score,
                source_count
            FROM selected
            ORDER BY mz
            """,
            [
                str(parquet_path),
                sample_name,
                max_points,
                max_points,
                max_points,
            ],
        ).fetchall()

    finally:
        connection.close()

    source_count = (
        int(rows[0][7])
        if rows
        else 0
    )

    points = [
        {
            "feature_idx": int(row[0]),
            "mz": float(row[1]),
            "retention_time": float(row[2]),
            "intensity": float(row[3]),
            "confidence_level": (
                int(row[4])
                if row[4] is not None
                else None
            ),
            "match_name": (
                str(row[5])
                if row[5] is not None
                else None
            ),
            "global_score": (
                float(row[6])
                if row[6] is not None
                else None
            ),
        }
        for row in rows
    ]

    return {
        "sample_name": sample_name,
        "source_count": source_count,
        "returned_count": len(points),
        "truncated": len(points) < source_count,
        "points": points,
    }
