#scripts/processing/feature_matrix.py
# -*- coding:utf-8 -*-

import logging
import numpy as np
import pandas as pd
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.cluster import DBSCAN
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import multiprocessing
from ..processing.identification import CompoundIdentifier
from ..processing.ms2_comparaison import add_ms2_scores
from ..utils.matching_utils import find_matches_window
from ..config.config import Config

class FeatureProcessor:
    """Classe pour le traitement et l'alignement des features."""
    
    def __init__(self):
        """Initialise le processeur de features avec la configuration."""
        self.config = Config.FEATURE_ALIGNMENT
        self.logger = logging.getLogger(__name__)

    def align_features_across_samples(
        self,
        samples_dir: Path
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        Aligne les features entre plusieurs échantillons.
        
        Args:
            samples_dir: Répertoire contenant les sous-dossiers d'échantillons
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, Dict]: 
                (intensity_matrix, feature_df, raw_files)
        """
        print("\n🔄 Alignement des features entre échantillons...")
        
        all_peaks = []
        sample_names = []
        
        # Chargement des pics pour chaque échantillon
        for sample_dir in samples_dir.glob("*"):
            if sample_dir.is_dir():
                peaks_file = sample_dir / "ms1" / "common_peaks.parquet"
                if peaks_file.exists():
                    peaks = pd.read_parquet(peaks_file)
                    if not peaks.empty:
                        print(f"   ✓ Chargement de {sample_dir.name}: {len(peaks)} pics")
                        peaks = peaks.assign(
                            sample=sample_dir.name,
                            orig_rt=peaks['retention_time'],
                            orig_dt=peaks['drift_time']
                        )
                        all_peaks.append(peaks)
                        sample_names.append(sample_dir.name)
        
        if not all_peaks:
            raise ValueError("Aucun pic trouvé dans les échantillons")
        
        # Fusion des données de tous les échantillons
        df = pd.concat(all_peaks, ignore_index=True)
        print(f"   ✓ Total: {len(df)} pics à travers {len(sample_names)} échantillons")
        
        print("\n🎯 Clustering des features...")
        X = df[['mz', 'drift_time', 'retention_time']].to_numpy()
        median_mz = np.median(X[:, 0])
        
        X_scaled = np.column_stack([
            X[:, 0] / (median_mz * self.config.mz_ppm * 1e-6),
            X[:, 1] / self.config.dt_tolerance,
            X[:, 2] / self.config.rt_tolerance
        ])
        
        # Clustering avec DBSCAN
        clusters = DBSCAN(
            eps=self.config.dbscan_eps,
            min_samples=self.config.dbscan_min_samples,
            algorithm=self.config.algorithm,
            n_jobs=-1
        ).fit_predict(X_scaled)
        
        df['cluster'] = clusters
        non_noise_clusters = np.unique(clusters[clusters != -1])
        
        print("\n📊 Génération des features alignées...")
        cluster_groups = df[df['cluster'].isin(non_noise_clusters)].groupby('cluster')
        features = []
        intensities = {}
        
        for cluster_id, cluster_data in cluster_groups:
            max_intensity_idx = cluster_data['intensity'].idxmax()
            max_intensity_row = cluster_data.loc[max_intensity_idx]
            
            feature = {
                'mz': cluster_data['mz'].mean(),
                'retention_time': cluster_data['retention_time'].mean(),
                'drift_time': cluster_data['drift_time'].mean(),
                'intensity': max_intensity_row['intensity'],
                'source_sample': max_intensity_row['sample'],
                'source_rt': max_intensity_row['orig_rt'],
                'source_dt': max_intensity_row['orig_dt'],
                'n_samples': cluster_data['sample'].nunique(),
                'samples': ','.join(sorted(cluster_data['sample'].unique())),
                'feature_id': f"F{len(features) + 1:04d}"
            }
            
            if 'CCS' in cluster_data.columns:
                feature['CCS'] = cluster_data['CCS'].mean()
            
            features.append(feature)
            
            feature_name = f"{feature['feature_id']}_mz{feature['mz']:.4f}"
            sample_intensities = cluster_data.groupby('sample')['intensity'].max()
            intensities[feature_name] = sample_intensities
        
        feature_df = pd.DataFrame(features)
        print(f"   ✓ {len(feature_df)} features uniques détectées")
        
        # Création de la matrice d'intensités
        intensity_matrix = pd.DataFrame(intensities, index=sample_names).fillna(0)
        
        # Résoudre les fichiers bruts depuis le dossier
        # configuré du job, jamais depuis le dépôt courant.
        raw_files = {}
        missing_raw_samples = []

        for sample_dir in sorted(
            samples_dir.glob("*")
        ):
            if not sample_dir.is_dir():
                continue

            sample_name = sample_dir.name

            exact_candidate = (
                Config.PATHS.INPUT_SAMPLES
                / f"{sample_name}.parquet"
            )

            if exact_candidate.is_file():
                candidates = [exact_candidate]
            else:
                candidates = sorted(
                    Config.PATHS.INPUT_SAMPLES.glob(
                        f"{sample_name}"
                        "_replicate_*.parquet"
                    )
                )

            if not candidates:
                missing_raw_samples.append(
                    sample_name
                )
                continue

            raw_files[sample_name] = candidates[0]

            if len(candidates) > 1:
                self.logger.warning(
                    "Plusieurs fichiers bruts trouvés "
                    "pour %s ; le premier réplicat sera "
                    "utilisé pour l’extraction MS2 : %s",
                    sample_name,
                    candidates[0],
                )

        if missing_raw_samples:
            raise FileNotFoundError(
                "Fichier(s) brut(s) introuvable(s) "
                "pour l’extraction MS2 : "
                + ", ".join(missing_raw_samples)
                + ". Dossier consulté : "
                + str(Config.PATHS.INPUT_SAMPLES)
            )

        if not raw_files:
            raise FileNotFoundError(
                "Aucun fichier brut disponible pour "
                "l’extraction MS2 dans "
                f"{Config.PATHS.INPUT_SAMPLES}."
            )

        return intensity_matrix, feature_df, raw_files

    def process_features(
        self,
        feature_df: pd.DataFrame,
        raw_files: Dict,
        identifier: CompoundIdentifier
    ) -> pd.DataFrame:
        """
        Traite les features pour l'identification et l'extraction MS2.
        
        Args:
            feature_df: DataFrame des features
            raw_files: Dictionnaire des fichiers raw
            identifier: Instance de CompoundIdentifier
            
        Returns:
            pd.DataFrame: Features identifiées avec MS2
        """
        try:
            # Chargement des données MS2 par échantillon
            ms2_data = self._load_ms2_data(raw_files)
            
            # Extraction des spectres MS2
            feature_df = self._extract_ms2_spectra_optimized(feature_df, ms2_data)
            n_with_ms2 = sum(1 for x in feature_df['peaks_mz_ms2'] if len(x) > 0)
            print(f"{n_with_ms2}/{len(feature_df)} features avec spectres MS2")

            # Identification des composés
            matches = self._identify_features(feature_df, identifier)
            
            if not matches.empty:
                # Ajout des scores MS2
                add_ms2_scores(matches, identifier)
                
                # Tri final des colonnes
                cols = [col for col in matches.columns if col != 'confidence_level'] + ['confidence_level']
                matches = matches[cols]
                
            return matches

        except Exception as e:
            self.logger.error(f"Erreur lors du traitement des features : {str(e)}")
            raise

    def _load_ms2_data(self, raw_files: Dict) -> Dict[str, pd.DataFrame]:
        """Charge toutes les données MS2 en une fois."""
        ms2_data = {}
        for sample_name, raw_file in raw_files.items():
            raw_data = pd.read_parquet(raw_file)
            ms2_data[sample_name] = raw_data[raw_data['mslevel'].astype(int) == 2].copy()
        return ms2_data

    def _extract_ms2_spectra_optimized(
        self,
        feature_df: pd.DataFrame,
        ms2_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Extrait des spectres MS2 consensus avec indexation RT.

        Les tolérances et paramètres sont ceux configurés par
        l’utilisateur dans Config.MS2_EXTRACTION. La méthode
        scientifique reste identique : tous les fragments situés
        dans la fenêtre inclusive RT/DT sont fusionnés.
        """
        # Enrichir le DataFrame transmis afin que create_feature_matrix()
        # conserve les spectres et leur provenance dans feature_info,
        # y compris pour les features sans identification.
        row_count = len(feature_df)

        feature_df['peaks_mz_ms2'] = [
            [] for _ in range(row_count)
        ]
        feature_df['peaks_intensities_ms2'] = [
            [] for _ in range(row_count)
        ]

        feature_df['ms2_scan_count'] = 0
        feature_df['ms2_slice_count'] = 0
        feature_df['ms2_fragment_count_raw'] = 0
        feature_df['ms2_fragment_count_grouped'] = 0

        feature_df['ms2_rt_min'] = float('nan')
        feature_df['ms2_rt_max'] = float('nan')
        feature_df['ms2_dt_min'] = float('nan')
        feature_df['ms2_dt_max'] = float('nan')

        feature_df['ms2_consensus'] = False

        # Enregistrer les paramètres réellement utilisés, afin
        # que le résultat reste interprétable même si la
        # configuration change ultérieurement.
        rt_tolerance = float(
            Config.MS2_EXTRACTION.rt_tolerance
        )
        dt_tolerance = float(
            Config.MS2_EXTRACTION.dt_tolerance
        )
        mz_round_decimals = int(
            Config.MS2_EXTRACTION.mz_round_decimals
        )
        max_peaks = int(
            Config.MS2_EXTRACTION.max_peaks
        )
        intensity_scale = int(
            Config.MS2_EXTRACTION.intensity_scale
        )

        if rt_tolerance < 0:
            raise ValueError(
                "La tolérance RT MS2 doit être positive "
                "ou nulle."
            )

        if dt_tolerance < 0:
            raise ValueError(
                "La tolérance DT MS2 doit être positive "
                "ou nulle."
            )

        if max_peaks < 1:
            raise ValueError(
                "Le nombre maximal de fragments MS2 doit "
                "être supérieur ou égal à 1."
            )

        if intensity_scale < 1:
            raise ValueError(
                "L’échelle d’intensité MS2 doit être "
                "supérieure ou égale à 1."
            )

        feature_df['ms2_rt_tolerance_used'] = (
            rt_tolerance
        )
        feature_df['ms2_dt_tolerance_used'] = (
            dt_tolerance
        )
        feature_df['ms2_mz_round_decimals_used'] = (
            mz_round_decimals
        )
        feature_df['ms2_max_peaks_used'] = max_peaks
        feature_df['ms2_intensity_scale_used'] = (
            intensity_scale
        )

        required_columns = {
            'scanid',
            'rt',
            'dt',
            'mz',
            'intensity',
        }

        grouped_features = feature_df.groupby(
            'source_sample',
            sort=False,
        )

        for sample_name, group in tqdm(
            grouped_features,
            desc="Extraction MS2",
        ):
            if sample_name not in ms2_data:
                self.logger.warning(
                    "Aucune donnée MS2 chargée pour "
                    "l’échantillon %s.",
                    sample_name,
                )
                continue

            sample_ms2 = ms2_data[sample_name]

            missing_columns = (
                required_columns
                - set(sample_ms2.columns)
            )

            if missing_columns:
                raise ValueError(
                    "Colonnes MS2 manquantes pour "
                    f"{sample_name} : "
                    + ", ".join(sorted(missing_columns))
                )

            # Trier une seule fois les millions de fragments
            # selon RT. Les bornes de chaque feature sont ensuite
            # localisées en O(log n) avec searchsorted().
            indexed_ms2 = (
                sample_ms2.loc[
                    :,
                    [
                        'scanid',
                        'rt',
                        'dt',
                        'mz',
                        'intensity',
                    ],
                ]
                .dropna(
                    subset=[
                        'rt',
                        'dt',
                        'mz',
                        'intensity',
                    ]
                )
                .sort_values(
                    'rt',
                    kind='mergesort',
                )
                .reset_index(drop=True)
            )

            if indexed_ms2.empty:
                continue

            rt_values = indexed_ms2[
                'rt'
            ].to_numpy(dtype=float, copy=False)

            dt_values = indexed_ms2[
                'dt'
            ].to_numpy(dtype=float, copy=False)

            for idx, feature in group.iterrows():
                source_rt = float(feature['source_rt'])
                source_dt = float(feature['source_dt'])

                rt_min = source_rt - rt_tolerance
                rt_max = source_rt + rt_tolerance
                dt_min = source_dt - dt_tolerance
                dt_max = source_dt + dt_tolerance

                # side='left' pour la borne minimale et
                # side='right' pour la borne maximale reproduisent
                # exactement pandas.Series.between(inclusive='both').
                left = int(
                    np.searchsorted(
                        rt_values,
                        rt_min,
                        side='left',
                    )
                )
                right = int(
                    np.searchsorted(
                        rt_values,
                        rt_max,
                        side='right',
                    )
                )

                if left >= right:
                    continue

                local_dt_values = dt_values[left:right]

                dt_mask = (
                    (local_dt_values >= dt_min)
                    & (local_dt_values <= dt_max)
                )

                if not dt_mask.any():
                    continue

                rt_slice = indexed_ms2.iloc[
                    left:right
                ]

                ms2_window = rt_slice.loc[
                    dt_mask,
                    [
                        'scanid',
                        'rt',
                        'dt',
                        'mz',
                        'intensity',
                    ],
                ].copy()

                if ms2_window.empty:
                    continue

                raw_fragment_count = len(ms2_window)

                scan_count = int(
                    ms2_window['scanid'].nunique()
                )

                slice_count = int(
                    ms2_window[
                        ['scanid', 'rt', 'dt']
                    ]
                    .drop_duplicates()
                    .shape[0]
                )

                feature_df.at[
                    idx,
                    'ms2_scan_count',
                ] = scan_count
                feature_df.at[
                    idx,
                    'ms2_slice_count',
                ] = slice_count
                feature_df.at[
                    idx,
                    'ms2_fragment_count_raw',
                ] = raw_fragment_count

                feature_df.at[
                    idx,
                    'ms2_rt_min',
                ] = float(ms2_window['rt'].min())
                feature_df.at[
                    idx,
                    'ms2_rt_max',
                ] = float(ms2_window['rt'].max())
                feature_df.at[
                    idx,
                    'ms2_dt_min',
                ] = float(ms2_window['dt'].min())
                feature_df.at[
                    idx,
                    'ms2_dt_max',
                ] = float(ms2_window['dt'].max())

                feature_df.at[
                    idx,
                    'ms2_consensus',
                ] = (
                    scan_count > 1
                    or slice_count > 1
                )

                ms2_window['mz_rounded'] = (
                    ms2_window['mz'].round(
                        mz_round_decimals
                    )
                )

                spectrum = (
                    ms2_window
                    .groupby(
                        'mz_rounded',
                        as_index=False,
                        sort=True,
                    )['intensity']
                    .sum()
                )

                feature_df.at[
                    idx,
                    'ms2_fragment_count_grouped',
                ] = len(spectrum)

                max_intensity = spectrum[
                    'intensity'
                ].max()

                if (
                    pd.isna(max_intensity)
                    or max_intensity <= 0
                ):
                    continue

                spectrum[
                    'intensity_normalized'
                ] = (
                    spectrum['intensity']
                    / max_intensity
                    * intensity_scale
                ).round(0).astype(int)

                # nlargest conserve la logique historique.
                spectrum = spectrum.nlargest(
                    max_peaks,
                    'intensity',
                )

                feature_df.at[
                    idx,
                    'peaks_mz_ms2',
                ] = spectrum[
                    'mz_rounded'
                ].tolist()

                feature_df.at[
                    idx,
                    'peaks_intensities_ms2',
                ] = spectrum[
                    'intensity_normalized'
                ].tolist()

        return feature_df

    def _identify_features(
        self,
        feature_df: pd.DataFrame,
        identifier: CompoundIdentifier
    ) -> pd.DataFrame:
        """Identifie les features dans la base de données."""
        db = identifier.db.copy()
        db = db.sort_values('mz')
        db_mz = db['mz'].values

        all_matches = []
        
        for idx, feature in tqdm(feature_df.iterrows(), total=len(feature_df),
                               desc="Identification"):
            mz_tolerance = feature['mz'] * Config.IDENTIFICATION.tolerances['mz_ppm'] * 1e-6
            mz_min, mz_max = feature['mz'] - mz_tolerance, feature['mz'] + mz_tolerance

            idx_start = np.searchsorted(db_mz, mz_min, side='left')
            idx_end = np.searchsorted(db_mz, mz_max, side='right')

            if idx_start == idx_end:
                continue

            feature_data = pd.DataFrame([{
                'mz': feature['mz'],
                'retention_time': feature['retention_time'],
                'drift_time': feature['drift_time'],
                'CCS': feature['CCS'],
                'intensity': feature['intensity']
            }])

            matches_for_feature = find_matches_window(
                feature_data,
                db.iloc[idx_start:idx_end]
            )
            
            if not matches_for_feature.empty:
                matches_for_feature[
                    'feature_idx'
                ] = idx

                ms2_columns = [
                    'peaks_mz_ms2',
                    'peaks_intensities_ms2',
                    'ms2_scan_count',
                    'ms2_slice_count',
                    'ms2_fragment_count_raw',
                    'ms2_fragment_count_grouped',
                    'ms2_rt_min',
                    'ms2_rt_max',
                    'ms2_dt_min',
                    'ms2_dt_max',
                    'ms2_consensus',
                    'ms2_rt_tolerance_used',
                    'ms2_dt_tolerance_used',
                    'ms2_mz_round_decimals_used',
                    'ms2_max_peaks_used',
                    'ms2_intensity_scale_used',
                ]

                for column in ms2_columns:
                    if column not in feature.index:
                        continue

                    value = feature[column]

                    if isinstance(
                        value,
                        (list, tuple, np.ndarray),
                    ):
                        copied_value = list(value)

                        matches_for_feature[column] = [
                            copied_value.copy()
                            for _ in range(
                                len(matches_for_feature)
                            )
                        ]
                    else:
                        matches_for_feature[column] = value

                all_matches.append(
                    matches_for_feature
                )

        if all_matches:
            return pd.concat(all_matches, ignore_index=True)
        return pd.DataFrame()

    def create_feature_matrix(
        self,
        input_dir: Path,
        output_dir: Path,
        identifier: CompoundIdentifier
    ) -> None:
        """
        Crée la matrice de features et les identifications.
        """
        try:
            # 1. Alignement des features
            matrix, feature_info, raw_files = self.align_features_across_samples(input_dir)
            
            # 2. Identification et MS2
            identifications = self.process_features(feature_info, raw_files, identifier)
            
            # 3. Sauvegardes
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Sauvegarder la matrice d'intensités
            matrix.to_parquet(output_dir / "feature_matrix.parquet")
            matrix.to_csv(output_dir / "feature_matrix.csv")
            
            # Si on a des identifications, créer les fichiers combinés
            if not identifications.empty:
                # Les spectres et leur provenance décrivent
                # la feature expérimentale. feature_info reste
                # donc la source canonique de ces colonnes, y
                # compris pour les features non identifiées.
                ms2_feature_columns = [
                    'peaks_mz_ms2',
                    'peaks_intensities_ms2',
                    'ms2_scan_count',
                    'ms2_slice_count',
                    'ms2_fragment_count_raw',
                    'ms2_fragment_count_grouped',
                    'ms2_rt_min',
                    'ms2_rt_max',
                    'ms2_dt_min',
                    'ms2_dt_max',
                    'ms2_consensus',
                    'ms2_rt_tolerance_used',
                    'ms2_dt_tolerance_used',
                    'ms2_mz_round_decimals_used',
                    'ms2_max_peaks_used',
                    'ms2_intensity_scale_used',
                ]

                feature_info_for_merge = (
                    feature_info
                    .reset_index()
                    .rename(
                        columns={'index': 'feature_idx'}
                    )
                )

                # Les colonnes MS2 ont été copiées dans
                # identifications pour le calcul des scores.
                # Les retirer avant la fusion évite les suffixes
                # _x/_y et préserve la provenance des features
                # sans candidat moléculaire.
                identification_columns_to_drop = [
                    column
                    for column in ms2_feature_columns
                    if column in identifications.columns
                ]

                identifications_for_merge = (
                    identifications.drop(
                        columns=identification_columns_to_drop
                    )
                )

                # Éviter les autres chevauchements tout en
                # conservant feature_info comme source canonique.
                other_overlaps = [
                    column
                    for column
                    in identifications_for_merge.columns
                    if (
                        column != 'feature_idx'
                        and column
                        in feature_info_for_merge.columns
                    )
                ]

                if other_overlaps:
                    identifications_for_merge = (
                        identifications_for_merge.drop(
                            columns=other_overlaps
                        )
                    )

                summary_df = pd.merge(
                    feature_info_for_merge,
                    identifications_for_merge,
                    on='feature_idx',
                    how='left',
                    validate='one_to_many',
                )

                # Sauvegarder en parquet
                summary_df.to_parquet(output_dir / "features_complete.parquet")
                
                # Pour le CSV, sérialiser uniquement les
                # colonnes contenant des listes de fragments.
                # Les métadonnées numériques et booléennes MS2
                # doivent rester intactes.
                csv_df = summary_df.copy()

                ms2_list_columns = [
                    'peaks_mz_ms2',
                    'peaks_intensities_ms2',
                ]

                for column in ms2_list_columns:
                    if column not in csv_df.columns:
                        continue

                    csv_df[column] = csv_df[column].apply(
                        lambda value: ';'.join(
                            map(str, value)
                        )
                        if isinstance(
                            value,
                            (list, tuple, np.ndarray),
                        )
                        else ''
                    )

                # Sauvegarde en CSV
                csv_df.to_csv(output_dir / "features_complete.csv", index=False)
            
            # 4. Affichage des statistiques
            self._print_feature_matrix_stats(matrix, feature_info, identifications)
            
        except Exception as e:
            print(f"❌ Erreur lors de la création de la matrice: {str(e)}")
            raise
                    
                    
                    
    def _print_feature_matrix_stats(
        self,
        matrix: pd.DataFrame,
        feature_info: pd.DataFrame,  # Ajout de ce paramètre manquant
        identifications: pd.DataFrame
    ) -> None:
        """
        Affiche les statistiques de la matrice de features.
        
        Args:
            matrix: Matrice d'intensités
            feature_info: DataFrame des informations sur les features
            identifications: DataFrame des identifications
        """
        print("\n✅ Création de la matrice des features terminée avec succès")
        print(f"   • {matrix.shape[1]} features")
        print(f"   • {matrix.shape[0]} échantillons")
        
        if not identifications.empty:
            print("\n📊 Distribution des niveaux de confiance:")
            for sample in sorted(matrix.index):
                print(f"\n   • {sample}:")
                
                # Trouver les features présentes dans cet échantillon
                sample_features = [idx for idx, name in enumerate(matrix.columns)
                                if matrix.loc[sample, name] > 0]
                
                # Filtrer les identifications pour ces features
                sample_identifications = identifications[
                    identifications['feature_idx'].isin(sample_features)
                ]

                if len(sample_identifications) > 0:
                    for level in sorted(sample_identifications['confidence_level'].unique()):
                        level_df = sample_identifications[
                            sample_identifications['confidence_level'] == level
                        ]
                        unique_molecules = level_df['match_name'].nunique()
                        print(f"      Niveau {level}: {unique_molecules} molécules uniques")
                else:
                    print("      Aucune identification")

def create_feature_matrix(
    input_dir: Path,
    output_dir: Path,
    identifier: CompoundIdentifier
) -> None:
    """
    Fonction wrapper pour créer la matrice de features.
    
    Args:
        input_dir: Répertoire d'entrée
        output_dir: Répertoire de sortie
        identifier: Instance de CompoundIdentifier
    """
    processor = FeatureProcessor()
    processor.create_feature_matrix(input_dir, output_dir, identifier)