import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from scipy.spatial.distance import cdist
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import multiprocessing as mp
from ..config.config import Config
from ..utils.matching_utils import assign_confidence_level

class MS2Comparator:
    def __init__(
        self,
        tolerance_mz: float = 0.01,
        tolerance_mode: str = "absolute_da",
        tolerance_ppm: float = 10.0,
        tolerance_da_min: float = 0.002,
    ):
        if tolerance_mode not in {
            "absolute_da",
            "hybrid_ppm",
        }:
            raise ValueError(
                "Mode de tolérance MS2 inconnu : "
                f"{tolerance_mode}."
            )

        if tolerance_mz < 0:
            raise ValueError(
                "La tolérance MS2 absolue doit être "
                "positive ou nulle."
            )

        if tolerance_ppm < 0:
            raise ValueError(
                "La tolérance MS2 en ppm doit être "
                "positive ou nulle."
            )

        if tolerance_da_min < 0:
            raise ValueError(
                "Le plancher MS2 en Da doit être "
                "positif ou nul."
            )

        self.tolerance_mz = float(
            tolerance_mz
        )
        self.tolerance_mode = str(
            tolerance_mode
        )
        self.tolerance_ppm = float(
            tolerance_ppm
        )
        self.tolerance_da_min = float(
            tolerance_da_min
        )

        self.logger = logging.getLogger(
            __name__
        )

        # Utiliser 75 % des cœurs disponibles pour
        # limiter la surcharge.
        self.n_workers = max(
            1,
            int(mp.cpu_count() * 0.75),
        )

    def fragment_tolerances(
        self,
        ref_mz: np.ndarray,
    ) -> np.ndarray:
        """
        Retourne la tolérance en Da de chaque fragment
        de référence.

        absolute_da :
            tolérance fixe historique.

        hybrid_ppm :
            max(plancher en Da,
                abs(m/z référence) * ppm * 1e-6)
        """
        reference_mz = np.asarray(
            ref_mz,
            dtype=float,
        )

        if self.tolerance_mode == "absolute_da":
            return np.full(
                reference_mz.shape,
                self.tolerance_mz,
                dtype=float,
            )

        ppm_tolerances = (
            np.abs(reference_mz)
            * self.tolerance_ppm
            * 1e-6
        )

        return np.maximum(
            ppm_tolerances,
            self.tolerance_da_min,
        )

    def normalize_spectrum(self, mz: np.ndarray, intensity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Normalisation vectorisée des spectres."""
        if len(mz) == 0 or len(intensity) == 0:
            return np.array([]), np.array([])
            
        max_intensity = np.max(intensity)
        if max_intensity == 0:
            return np.array([]), np.array([])
            
        return mz, (intensity / max_intensity) * 1000

    def match_peak_indices(
        self,
        exp_mz: np.ndarray,
        ref_mz: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """
        Retourne les couples de fragments appariés.

        L’appariement est univoque et déterministe :
        les plus petits écarts m/z sont sélectionnés
        en premier, puis chaque pic ne peut être utilisé
        qu’une seule fois.
        """
        experimental_mz = np.asarray(
            exp_mz,
            dtype=float,
        )
        reference_mz = np.asarray(
            ref_mz,
            dtype=float,
        )

        if (
            experimental_mz.size == 0
            or reference_mz.size == 0
        ):
            return []

        distances = np.abs(
            experimental_mz[:, np.newaxis]
            - reference_mz[np.newaxis, :]
        )

        tolerances = self.fragment_tolerances(
            reference_mz
        )

        candidate_pairs = np.argwhere(
            distances
            <= tolerances[np.newaxis, :]
        )

        ordered_pairs = sorted(
            (
                (
                    float(
                        distances[
                            experimental_index,
                            reference_index,
                        ]
                    ),
                    int(experimental_index),
                    int(reference_index),
                )
                for (
                    experimental_index,
                    reference_index,
                ) in candidate_pairs
            ),
            key=lambda item: (
                item[0],
                item[1],
                item[2],
            ),
        )

        matched_experimental = set()
        matched_reference = set()
        matched_pairs = []

        for (
            _,
            experimental_index,
            reference_index,
        ) in ordered_pairs:
            if (
                experimental_index
                in matched_experimental
                or reference_index
                in matched_reference
            ):
                continue

            matched_experimental.add(
                experimental_index
            )
            matched_reference.add(
                reference_index
            )
            matched_pairs.append(
                (
                    experimental_index,
                    reference_index,
                )
            )

        return matched_pairs

    def align_spectra_vectorized(
        self,
        exp_mz: np.ndarray,
        exp_int: np.ndarray,
        ref_mz: np.ndarray,
        ref_int: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aligne deux spectres sur un axe commun.

        Chaque fragment est apparié au fragment disponible
        le plus proche dans la tolérance m/z. Les fragments
        non appariés restent présents avec une intensité nulle
        dans l’autre spectre, afin de pénaliser les différences.
        """
        exp_mz = np.asarray(
            exp_mz,
            dtype=float,
        )
        exp_int = np.asarray(
            exp_int,
            dtype=float,
        )
        ref_mz = np.asarray(
            ref_mz,
            dtype=float,
        )
        ref_int = np.asarray(
            ref_int,
            dtype=float,
        )

        if (
            exp_mz.size == 0
            or ref_mz.size == 0
            or exp_int.size != exp_mz.size
            or ref_int.size != ref_mz.size
        ):
            return np.array([]), np.array([])

        distances = np.abs(
            exp_mz[:, np.newaxis]
            - ref_mz[np.newaxis, :]
        )

        tolerances = self.fragment_tolerances(
            ref_mz
        )

        # Chaque colonne de la matrice correspond à un
        # fragment de référence et possède sa propre
        # tolérance effective.
        matches = (
            distances
            <= tolerances[np.newaxis, :]
        )

        candidate_pairs = np.argwhere(
            matches
        )

        # Traiter d’abord les paires les plus proches.
        ordered_pairs = sorted(
            (
                (
                    float(distances[exp_index, ref_index]),
                    int(exp_index),
                    int(ref_index),
                )
                for exp_index, ref_index
                in candidate_pairs
            ),
            key=lambda item: (
                item[0],
                item[1],
                item[2],
            ),
        )

        matched_exp = set()
        matched_ref = set()
        matched_pairs = []

        for _, exp_index, ref_index in ordered_pairs:
            if (
                exp_index in matched_exp
                or ref_index in matched_ref
            ):
                continue

            matched_exp.add(exp_index)
            matched_ref.add(ref_index)
            matched_pairs.append(
                (exp_index, ref_index)
            )

        unmatched_exp = [
            index
            for index in range(exp_mz.size)
            if index not in matched_exp
        ]

        unmatched_ref = [
            index
            for index in range(ref_mz.size)
            if index not in matched_ref
        ]

        vector_length = (
            len(matched_pairs)
            + len(unmatched_exp)
            + len(unmatched_ref)
        )

        if vector_length == 0:
            return np.array([]), np.array([])

        aligned_exp = np.zeros(
            vector_length,
            dtype=float,
        )
        aligned_ref = np.zeros(
            vector_length,
            dtype=float,
        )

        position = 0

        # Les fragments appariés occupent le même indice.
        for exp_index, ref_index in matched_pairs:
            aligned_exp[position] = exp_int[exp_index]
            aligned_ref[position] = ref_int[ref_index]
            position += 1

        # Fragments expérimentaux sans correspondance.
        for exp_index in unmatched_exp:
            aligned_exp[position] = exp_int[exp_index]
            position += 1

        # Fragments de référence sans correspondance.
        for ref_index in unmatched_ref:
            aligned_ref[position] = ref_int[ref_index]
            position += 1

        return aligned_exp, aligned_ref

    def calculate_similarity_batch(
        self,
        batch_data: Tuple[pd.Series, Dict],
    ) -> Tuple[int, Dict]:
        """
        Calcule le meilleur score et conserve le spectre
        de référence exact ainsi que les fragments appariés.
        """
        row, ref_spectra_dict = batch_data

        empty_result = {
            "score": 0.0,
            "reference_spectrum_index": None,
            "reference_collision_energy": None,
            "reference_peaks_mz": [],
            "reference_peaks_intensities": [],
            "matched_experimental_indices": [],
            "matched_reference_indices": [],
            "matched_peak_count": 0,
            "experimental_peak_count": 0,
            "reference_peak_count": 0,
            "matched_mass_errors_da": [],
            "matched_mass_errors_ppm": [],
        }

        try:
            experimental_mz = np.asarray(
                row["peaks_mz_ms2"],
                dtype=float,
            )
            experimental_intensity = np.asarray(
                row["peaks_intensities_ms2"],
                dtype=float,
            )

            empty_result[
                "experimental_peak_count"
            ] = int(experimental_mz.size)

            if (
                experimental_mz.size == 0
                or experimental_intensity.size == 0
                or experimental_mz.size
                != experimental_intensity.size
            ):
                return row.name, empty_result

            (
                normalized_experimental_mz,
                normalized_experimental_intensity,
            ) = self.normalize_spectrum(
                experimental_mz,
                experimental_intensity,
            )

            cache_key = (
                f"{row['match_name']}_"
                f"{row['match_adduct']}"
            )

            best_result = dict(empty_result)

            for reference in ref_spectra_dict.get(
                cache_key,
                [],
            ):
                reference_mz = reference["mz"]
                reference_intensity = reference[
                    "intensity"
                ]

                (
                    aligned_experimental,
                    aligned_reference,
                ) = self.align_spectra_vectorized(
                    normalized_experimental_mz,
                    normalized_experimental_intensity,
                    reference_mz,
                    reference_intensity,
                )

                if (
                    aligned_experimental.size == 0
                    or aligned_reference.size == 0
                    or not np.any(aligned_experimental)
                    or not np.any(aligned_reference)
                ):
                    similarity = 0.0
                else:
                    similarity = 1.0 - cdist(
                        aligned_experimental.reshape(
                            1,
                            -1,
                        ),
                        aligned_reference.reshape(
                            1,
                            -1,
                        ),
                        metric="cosine",
                    )[0, 0]

                    if not np.isfinite(similarity):
                        similarity = 0.0

                similarity = max(
                    0.0,
                    float(similarity),
                )

                matched_pairs = (
                    self.match_peak_indices(
                        normalized_experimental_mz,
                        reference_mz,
                    )
                )

                experimental_indices = [
                    experimental_index
                    for (
                        experimental_index,
                        _,
                    ) in matched_pairs
                ]

                reference_indices = [
                    reference_index
                    for (
                        _,
                        reference_index,
                    ) in matched_pairs
                ]

                mass_errors_da = [
                    float(
                        normalized_experimental_mz[
                            experimental_index
                        ]
                        - reference_mz[
                            reference_index
                        ]
                    )
                    for (
                        experimental_index,
                        reference_index,
                    ) in matched_pairs
                ]

                mass_errors_ppm = [
                    float(
                        (
                            normalized_experimental_mz[
                                experimental_index
                            ]
                            - reference_mz[
                                reference_index
                            ]
                        )
                        / reference_mz[
                            reference_index
                        ]
                        * 1e6
                    )
                    if reference_mz[
                        reference_index
                    ] != 0
                    else float("nan")
                    for (
                        experimental_index,
                        reference_index,
                    ) in matched_pairs
                ]

                # Le premier spectre rencontré est conservé
                # en cas d’égalité pour garantir un choix
                # déterministe selon l’ordre de la base.
                if (
                    best_result[
                        "reference_spectrum_index"
                    ] is None
                    or similarity
                    > best_result["score"]
                ):
                    best_result = {
                        "score": similarity,
                        "reference_spectrum_index":
                            reference["index"],
                        "reference_collision_energy":
                            reference[
                                "collision_energy"
                            ],
                        "reference_peaks_mz":
                            reference_mz.tolist(),
                        "reference_peaks_intensities":
                            reference_intensity.tolist(),
                        "matched_experimental_indices":
                            experimental_indices,
                        "matched_reference_indices":
                            reference_indices,
                        "matched_peak_count":
                            len(matched_pairs),
                        "experimental_peak_count":
                            int(
                                experimental_mz.size
                            ),
                        "reference_peak_count":
                            int(reference_mz.size),
                        "matched_mass_errors_da":
                            mass_errors_da,
                        "matched_mass_errors_ppm":
                            mass_errors_ppm,
                    }

            return row.name, best_result

        except Exception as error:
            self.logger.error(
                "Erreur dans le calcul du score de "
                "similarité : %s",
                error,
            )

            return row.name, empty_result

def classify_ms2_comparison(
    *,
    has_database_reference: bool,
    has_experimental_spectrum: bool,
    comparison_performed: bool,
    matched_peak_count: int,
    similarity_score: float,
    score_threshold: float,
) -> str:
    """Décrit l’état scientifique de la comparaison MS2."""
    if not has_database_reference:
        return "not_available"

    if (
        not has_experimental_spectrum
        or not comparison_performed
    ):
        return "not_compared"

    if matched_peak_count <= 0:
        return "no_matched_peaks"

    if similarity_score >= score_threshold:
        return "above_threshold"

    return "below_threshold"

def has_ms2_peaks(value) -> bool:
    """Indique si une valeur contient des fragments MS2."""
    return (
        isinstance(
            value,
            (list, tuple, np.ndarray),
        )
        and len(value) > 0
    )


def add_ms2_scores(matches_df: pd.DataFrame, identifier: object) -> None:
    """
    Ajoute les scores de similarité MS2 et recalcule les niveaux de confiance.
    
    Args:
        matches_df: DataFrame des correspondances
        identifier: Instance de CompoundIdentifier
    """
    try:
        print("\n🔬 Analyse des spectres MS2...")
        identification_config = (
            Config.IDENTIFICATION
        )

        comparator = MS2Comparator(
            tolerance_mz=float(
                identification_config
                .ms2_fragment_tolerance_da
            ),
            tolerance_mode=str(
                identification_config
                .ms2_fragment_tolerance_mode
            ),
            tolerance_ppm=float(
                identification_config
                .ms2_fragment_tolerance_ppm
            ),
            tolerance_da_min=float(
                identification_config
                .ms2_fragment_tolerance_da_min
            ),
        )

        # Conserver dans chaque ligne la méthode exacte
        # ayant servi au calcul du score.
        matches_df[
            "ms2_similarity_tolerance_mode"
        ] = comparator.tolerance_mode

        matches_df[
            "ms2_similarity_tolerance_da"
        ] = comparator.tolerance_mz

        matches_df[
            "ms2_similarity_tolerance_ppm"
        ] = comparator.tolerance_ppm

        matches_df[
            "ms2_similarity_tolerance_da_min"
        ] = comparator.tolerance_da_min

        # Initialisation
        matches_df['ms2_similarity_score'] = 0.0

        score_threshold = float(
            identification_config.ms2_score_threshold
        )

        matches_df[
            "ms2_score_threshold_used"
        ] = score_threshold

        matches_df[
            "ms2_comparison_performed"
        ] = False

        matches_df[
            "ms2_comparison_status"
        ] = "not_compared"

        matches_df[
            "ms2_score_margin"
        ] = float("nan")

        matches_df[
            "ms2_score_applied_to_confidence"
        ] = False

        matches_df[
            "ms2_reference_spectrum_index"
        ] = None
        matches_df[
            "ms2_reference_collision_energy"
        ] = None
        matches_df[
            "ms2_reference_peaks_mz"
        ] = [
            [] for _ in range(len(matches_df))
        ]
        matches_df[
            "ms2_reference_peaks_intensities"
        ] = [
            [] for _ in range(len(matches_df))
        ]
        matches_df[
            "ms2_matched_experimental_indices"
        ] = [
            [] for _ in range(len(matches_df))
        ]
        matches_df[
            "ms2_matched_reference_indices"
        ] = [
            [] for _ in range(len(matches_df))
        ]
        matches_df[
            "ms2_matched_peak_count"
        ] = 0
        matches_df[
            "ms2_experimental_peak_count"
        ] = 0
        matches_df[
            "ms2_reference_peak_count"
        ] = 0
        matches_df[
            "ms2_matched_mass_errors_da"
        ] = [
            [] for _ in range(len(matches_df))
        ]
        matches_df[
            "ms2_matched_mass_errors_ppm"
        ] = [
            [] for _ in range(len(matches_df))
        ]

        
        # Pré-filtrage
        matches_to_analyze = matches_df[
            (matches_df["has_ms2_db"] == 1)
            & matches_df[
                "peaks_mz_ms2"
            ].apply(has_ms2_peaks)
        ]
        
        n_matches_with_ms2 = len(matches_to_analyze)
        print(f"   ✓ {n_matches_with_ms2}/{len(matches_df)} matches avec MS2 à analyser")
        
        # Préparer les spectres de référence avec leurs
        # métadonnées. L’index de la base identifie de façon
        # stable le spectre retenu pour le graphique.
        ref_spectra_dict = {}

        unique_candidates = (
            matches_to_analyze[
                ["match_name", "match_adduct"]
            ]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

        for name, adduct in unique_candidates:
            reference_rows = identifier.db[
                (identifier.db["Name"] == name)
                & (
                    identifier.db["adduct"]
                    == adduct
                )
            ]

            normalized_spectra = []

            for (
                reference_index,
                reference_row,
            ) in reference_rows.iterrows():
                reference_mz = np.asarray(
                    reference_row[
                        "peaks_ms2_mz"
                    ],
                    dtype=float,
                )
                reference_intensity = np.asarray(
                    reference_row[
                        "peaks_ms2_intensities"
                    ],
                    dtype=float,
                )

                (
                    reference_mz,
                    reference_intensity,
                ) = comparator.normalize_spectrum(
                    reference_mz,
                    reference_intensity,
                )

                if (
                    reference_mz.size == 0
                    or reference_intensity.size == 0
                    or reference_mz.size
                    != reference_intensity.size
                ):
                    continue

                collision_energy = (
                    reference_row.get(
                        "Collision_energy"
                    )
                )

                if pd.isna(collision_energy):
                    collision_energy = None

                normalized_spectra.append({
                    "index": int(
                        reference_index
                    ),
                    "collision_energy":
                        collision_energy,
                    "mz": reference_mz,
                    "intensity":
                        reference_intensity,
                })

            if normalized_spectra:
                ref_spectra_dict[
                    f"{name}_{adduct}"
                ] = normalized_spectra

        # Préparation des lots
        batch_data = [(row, ref_spectra_dict) for _, row in matches_to_analyze.iterrows()]
        
        # Traitement parallèle
        with ProcessPoolExecutor(
            max_workers=comparator.n_workers
        ) as executor:
            futures = [
                executor.submit(
                    comparator
                    .calculate_similarity_batch,
                    data,
                )
                for data in batch_data
            ]

            for future in tqdm(
                futures,
                total=len(batch_data),
                desc="Calcul scores MS2",
            ):
                index, result = future.result()

                matches_df.at[
                    index,
                    "ms2_similarity_score",
                ] = result["score"]

                matches_df.at[
                    index,
                    "ms2_reference_spectrum_index",
                ] = result[
                    "reference_spectrum_index"
                ]

                matches_df.at[
                    index,
                    "ms2_reference_collision_energy",
                ] = result[
                    "reference_collision_energy"
                ]

                list_fields = {
                    "ms2_reference_peaks_mz":
                        "reference_peaks_mz",
                    "ms2_reference_peaks_intensities":
                        "reference_peaks_intensities",
                    "ms2_matched_experimental_indices":
                        "matched_experimental_indices",
                    "ms2_matched_reference_indices":
                        "matched_reference_indices",
                    "ms2_matched_mass_errors_da":
                        "matched_mass_errors_da",
                    "ms2_matched_mass_errors_ppm":
                        "matched_mass_errors_ppm",
                }

                for (
                    column,
                    result_field,
                ) in list_fields.items():
                    matches_df.at[
                        index,
                        column,
                    ] = result[result_field]

                scalar_fields = {
                    "ms2_matched_peak_count":
                        "matched_peak_count",
                    "ms2_experimental_peak_count":
                        "experimental_peak_count",
                    "ms2_reference_peak_count":
                        "reference_peak_count",
                }

                for (
                    column,
                    result_field,
                ) in scalar_fields.items():
                    matches_df.at[
                        index,
                        column,
                    ] = result[result_field]

        # Qualifier explicitement le résultat de chaque
        # comparaison, y compris les scores nuls.
        for index in matches_df.index:
            has_database_reference = bool(
                matches_df.at[index, "has_ms2_db"] == 1
            )

            has_experimental_spectrum = has_ms2_peaks(
                matches_df.at[index, "peaks_mz_ms2"]
            )

            comparison_performed = (
                matches_df.at[
                    index,
                    "ms2_reference_spectrum_index",
                ]
                is not None
                and not pd.isna(
                    matches_df.at[
                        index,
                        "ms2_reference_spectrum_index",
                    ]
                )
            )

            similarity_score = float(
                matches_df.at[
                    index,
                    "ms2_similarity_score",
                ]
            )

            matched_peak_count = int(
                matches_df.at[
                    index,
                    "ms2_matched_peak_count",
                ]
            )

            status = classify_ms2_comparison(
                has_database_reference=(
                    has_database_reference
                ),
                has_experimental_spectrum=(
                    has_experimental_spectrum
                ),
                comparison_performed=(
                    comparison_performed
                ),
                matched_peak_count=(
                    matched_peak_count
                ),
                similarity_score=similarity_score,
                score_threshold=score_threshold,
            )

            matches_df.at[
                index,
                "ms2_comparison_performed",
            ] = comparison_performed

            matches_df.at[
                index,
                "ms2_comparison_status",
            ] = status

            if comparison_performed:
                matches_df.at[
                    index,
                    "ms2_score_margin",
                ] = (
                    similarity_score
                    - score_threshold
                )

            # Le MS2 intervient dans la classification finale
            # uniquement lorsqu’une comparaison a été exécutée.
            matches_df.at[
                index,
                "ms2_score_applied_to_confidence",
            ] = comparison_performed

        # Recalcul des niveaux de confiance
        print("\n📊 Calcul des niveaux de confiance...")
        # Toutes les lignes sont reclassées après le
        # calcul MS2. Le modèle de confiance est distinct
        # des tolérances d’appariement des fragments.
        for idx in tqdm(
            matches_df.index,
            desc="Attribution niveaux",
        ):
            confidence_assignment = (
                assign_confidence_level(
                    matches_df.loc[idx],
                    confidence_model=(
                        identification_config
                        .confidence_model
                    ),
                )
            )

            matches_df.at[
                idx,
                "confidence_level",
            ] = confidence_assignment.level

            matches_df.at[
                idx,
                "confidence_sublevel",
            ] = confidence_assignment.sublevel

            matches_df.at[
                idx,
                "confidence_reason",
            ] = confidence_assignment.reason

        total_candidates = len(matches_df)
        unique_molecules = matches_df['match_name'].nunique()
        print(f"   ✓ {total_candidates} candidats potentiels"
              f" ({unique_molecules} molécules uniques)")

    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"Erreur lors du calcul des scores MS2: {str(e)}")
        raise