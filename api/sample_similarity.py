"""Similarité moléculaire entre échantillons."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb


DEFAULT_CONFIDENCE_LEVELS = [1, 2, 3]
MAX_SELECTED_SAMPLES = 100


def build_sample_jaccard_matrix(
    parquet_path: Path,
    confidence_levels: Optional[List[int]] = None,
    selected_samples: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calcule la similarité de Jaccard entre échantillons.

    Chaque échantillon est représenté par l’ensemble des noms
    de molécules identifiées uniques. Les adduits multiples et
    les candidats dupliqués ne sont donc comptés qu’une fois.
    """
    if not parquet_path.is_file():
        raise FileNotFoundError(
            "Table des features complètes introuvable : "
            f"{parquet_path}."
        )

    levels = (
        sorted(set(confidence_levels))
        if confidence_levels
        else DEFAULT_CONFIDENCE_LEVELS
    )

    if not levels:
        raise ValueError(
            "Au moins un niveau de confiance est requis."
        )

    if any(
        not isinstance(level, int) or level < 1
        for level in levels
    ):
        raise ValueError(
            "Les niveaux de confiance doivent être "
            "des entiers positifs."
        )

    requested_samples = None

    if selected_samples:
        requested_samples = []

        for sample in selected_samples:
            normalized = sample.strip()

            if (
                normalized
                and normalized not in requested_samples
            ):
                requested_samples.append(normalized)

        if len(requested_samples) > MAX_SELECTED_SAMPLES:
            raise ValueError(
                "Un maximum de 100 échantillons "
                "peut être comparé."
            )

    connection = duckdb.connect(database=":memory:")

    try:
        connection.execute("SET memory_limit = '512MB'")
        connection.execute("SET threads = 4")

        rows = connection.execute(
            """
            SELECT DISTINCT
                TRIM(sample_name) AS sample_name,
                TRIM(match_name) AS match_name
            FROM read_parquet(?),
            UNNEST(
                STRING_SPLIT(samples, ',')
            ) AS expanded(sample_name)
            WHERE samples IS NOT NULL
              AND TRIM(sample_name) <> ''
              AND match_name IS NOT NULL
              AND TRIM(match_name) <> ''
              AND CAST(confidence_level AS INTEGER)
                  IN (
                      SELECT *
                      FROM UNNEST(?::INTEGER[])
                  )
            ORDER BY sample_name, match_name
            """,
            [
                str(parquet_path),
                levels,
            ],
        ).fetchall()

        all_sample_rows = connection.execute(
            """
            SELECT DISTINCT
                TRIM(sample_name) AS sample_name
            FROM read_parquet(?),
            UNNEST(
                STRING_SPLIT(samples, ',')
            ) AS expanded(sample_name)
            WHERE samples IS NOT NULL
              AND TRIM(sample_name) <> ''
            ORDER BY sample_name
            """,
            [str(parquet_path)],
        ).fetchall()

    finally:
        connection.close()

    available_samples = [
        str(row[0])
        for row in all_sample_rows
    ]

    if requested_samples is not None:
        unknown = [
            sample
            for sample in requested_samples
            if sample not in available_samples
        ]

        if unknown:
            raise ValueError(
                "Échantillons inconnus : "
                + ", ".join(unknown)
                + "."
            )

        samples = requested_samples
    else:
        samples = available_samples

    molecules_by_sample = {
        sample: set()
        for sample in samples
    }

    for sample_name, match_name in rows:
        sample = str(sample_name)

        if sample in molecules_by_sample:
            molecules_by_sample[sample].add(
                str(match_name)
            )

    matrix = []
    intersections = []
    unions = []

    for left_sample in samples:
        matrix_row = []
        intersection_row = []
        union_row = []

        left_molecules = molecules_by_sample[
            left_sample
        ]

        for right_sample in samples:
            right_molecules = molecules_by_sample[
                right_sample
            ]

            intersection_count = len(
                left_molecules & right_molecules
            )
            union_count = len(
                left_molecules | right_molecules
            )

            similarity = (
                intersection_count / union_count
                if union_count > 0
                else 0.0
            )

            matrix_row.append(float(similarity))
            intersection_row.append(intersection_count)
            union_row.append(union_count)

        matrix.append(matrix_row)
        intersections.append(intersection_row)
        unions.append(union_row)

    return {
        "confidence_levels": levels,
        "samples": samples,
        "molecule_counts": {
            sample: len(molecules_by_sample[sample])
            for sample in samples
        },
        "matrix": matrix,
        "intersection_counts": intersections,
        "union_counts": unions,
    }
