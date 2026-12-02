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

    def calculate_similarity_batch(self, batch_data: Tuple[pd.Series, Dict]) -> Tuple[int, float]:
        """Calcule la similarité pour un lot de données."""
        row, ref_spectra_dict = batch_data
        
        try:
            best_score = 0.0
            exp_mz = np.array(row['peaks_mz_ms2'])
            exp_int = np.array(row['peaks_intensities_ms2'])
            
            if len(exp_mz) == 0 or len(exp_int) == 0:
                return row.name, 0.0

            # Normaliser le spectre expérimental une seule fois
            exp_mz, exp_int = self.normalize_spectrum(exp_mz, exp_int)
            
            # Récupérer les spectres de référence pré-normalisés
            cache_key = f"{row['match_name']}_{row['match_adduct']}"
            if cache_key in ref_spectra_dict:
                for ref_mz, ref_int in ref_spectra_dict[cache_key]:
                    aligned_exp, aligned_ref = self.align_spectra_vectorized(
                        exp_mz, exp_int, ref_mz, ref_int
                    )
                    if len(aligned_exp) > 0:
                        # Utiliser cdist pour le calcul vectorisé de la distance cosinus
                        similarity = 1 - cdist(
                            aligned_exp.reshape(1, -1),
                            aligned_ref.reshape(1, -1),
                            metric='cosine'
                        )[0, 0]
                        best_score = max(best_score, similarity)

            return row.name, max(0, best_score)
            
        except Exception as e:
            self.logger.error(f"Erreur dans le calcul du score de similarité : {str(e)}")
            return row.name, 0.0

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
        level1_mask = matches_df['confidence_level'] == 1
        
        # Pré-filtrage
        matches_to_analyze = matches_df[
            (~level1_mask) &
            (matches_df['has_ms2_db'] == 1) &
            matches_df[
                'peaks_mz_ms2'
            ].apply(has_ms2_peaks)
        ]
        
        n_matches_with_ms2 = len(matches_to_analyze)
        print(f"   ✓ {n_matches_with_ms2}/{len(matches_df)} matches avec MS2 à analyser")
        
        # Préparation silencieuse du cache des spectres
        ref_spectra_dict = {}
        for name, adduct in matches_to_analyze[['match_name', 'match_adduct']].drop_duplicates().values:
            ref_spectra = identifier.db[
                (identifier.db['Name'] == name) & 
                (identifier.db['adduct'] == adduct)
            ]
            
            normalized_spectra = []
            for _, ref_row in ref_spectra.iterrows():
                if not (isinstance(ref_row['peaks_ms2_mz'], (list, np.ndarray)) and 
                       isinstance(ref_row['peaks_ms2_intensities'], (list, np.ndarray))):
                    continue
                    
                ref_mz = np.array(ref_row['peaks_ms2_mz'])
                ref_int = np.array(ref_row['peaks_ms2_intensities'])
                ref_mz, ref_int = comparator.normalize_spectrum(ref_mz, ref_int)
                if len(ref_mz) > 0:
                    normalized_spectra.append((ref_mz, ref_int))
                    
            if normalized_spectra:
                ref_spectra_dict[f"{name}_{adduct}"] = normalized_spectra

        # Préparation des lots
        batch_data = [(row, ref_spectra_dict) for _, row in matches_to_analyze.iterrows()]
        
        # Traitement parallèle
        with ProcessPoolExecutor(max_workers=comparator.n_workers) as executor:
            futures = [executor.submit(comparator.calculate_similarity_batch, data) 
                      for data in batch_data]
            
            for future in tqdm(futures, total=len(batch_data), desc="Calcul scores MS2"):
                idx, score = future.result()
                matches_df.loc[idx, 'ms2_similarity_score'] = score

        # Recalcul des niveaux de confiance
        print("\n📊 Calcul des niveaux de confiance...")
        for idx in tqdm(matches_df.index, desc="Attribution niveaux"):
            if not level1_mask[idx]:
                confidence_level, confidence_reason = assign_confidence_level(matches_df.loc[idx])
                matches_df.loc[idx, ['confidence_level', 'confidence_reason']] = [confidence_level, confidence_reason] 

        total_candidates = len(matches_df)
        unique_molecules = matches_df['match_name'].nunique()
        print(f"   ✓ {total_candidates} candidats potentiels"
              f" ({unique_molecules} molécules uniques)")

    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"Erreur lors du calcul des scores MS2: {str(e)}")
        raise