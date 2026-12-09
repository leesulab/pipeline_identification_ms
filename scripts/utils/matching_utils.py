#scripts/utils/matching_utils.py
#-*- coding:utf-8 -*-


# Importation des modules
import numpy as np
import pandas as pd
from ..config.config import Config
from typing import Optional, Dict, Tuple, Any
from typing import NamedTuple

def calculate_match_scores(
	match: Dict[str, float],
	tolerances: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
	"""
	Calcule les scores individuels et globaux pour une correspondance.

	Args:
		match (Dict[str, float]): Informations sur une correspondance (m/z, CCS, RT, etc.).
		tolerances (Optional[Dict[str, float]]): Tolérances pour les erreurs m/z, CCS et RT.

	Returns:
		Dict[str, Any]: Scores individuels, score global, et sources CCS/RT.
	"""
	# Définit les tolérances par défaut si elles ne sont pas fournies
	if tolerances is None:
		tolerances = {
			'mz_ppm': 10,          # Tolérance pour l'erreur m/z (en ppm)
			'ccs_percent': 12,     # Tolérance pour l'erreur CCS (en pourcentage)
			'rt_min': 2           # Tolérance pour l'erreur RT (en minutes)
		}

	# Poids par défaut pour chaque score (doivent totaliser 1 une fois normalisés)
	weights = {'mz': 0.4, 'ccs': 0.4, 'rt': 0.2}
	scores = {}

	# Calcul du score m/z basé sur l'erreur ppm
	scores['mz'] = max(0, 1 - abs(match['mz_error_ppm']) / tolerances['mz_ppm'])

	# Calcul du score CCS
	if pd.notna(match['match_ccs_exp']):  # Si une CCS expérimentale est disponible
		ccs_error = abs(match['ccs_error_percent'])
		weights['ccs'] *= 1.2  # Augmente le poids du CCS si une valeur expérimentale est utilisée
		scores['ccs'] = max(0, 1 - ccs_error / tolerances['ccs_percent'])
	elif pd.notna(match['match_ccs_pred']):  # Si une CCS prédite est disponible
		# Calcule l'erreur CCS par rapport à la valeur prédite
		match['ccs_error_percent'] = (match['peak_ccs'] - match['match_ccs_pred']) / match['match_ccs_pred'] * 100
		ccs_error = abs(match['ccs_error_percent'])
		weights['ccs'] *= 0.6  # Réduit le poids si la CCS prédite est utilisée
		scores['ccs'] = max(0, 1 - ccs_error / tolerances['ccs_percent'])
	else:  # Si aucune information CCS n'est disponible
		scores['ccs'] = 0

	# Calcul du score RT
	if pd.notna(match['match_rt_obs']):  # Si un temps de rétention observé est disponible
		rt_error = abs(match['rt_error_min'])
		weights['rt'] *= 1.2  # Augmente le poids du RT si une valeur observée est utilisée
		scores['rt'] = max(0, 1 - rt_error / tolerances['rt_min'])
	elif pd.notna(match['match_rt_pred']):  # Si un temps de rétention prédit est disponible
		# Calcule l'erreur RT par rapport à la valeur prédite
		match['rt_error_min'] = abs(match['peak_rt'] - match['match_rt_pred'])
		rt_error = match['rt_error_min']
		weights['rt'] *= 0.6  # Réduit le poids si le RT prédit est utilisé
		scores['rt'] = max(0, 1 - rt_error / tolerances['rt_min'])
	else:  # Si aucune information RT n'est disponible
		scores['rt'] = 0

	# Normalisation des poids pour garantir qu'ils totalisent 1
	total_weight = sum(weights.values())
	weights = {k: v / total_weight for k, v in weights.items()}

	# Calcul du score global comme moyenne pondérée des scores individuels
	global_score = sum(scores[key] * weights[key] for key in weights)

	# Retourne les scores individuels, le score global, et les sources utilisées pour CCS et RT
	return {
		'individual_scores': scores,
		'global_score': global_score,
		'ccs_source': 'exp' if pd.notna(match['match_ccs_exp']) else 'pred',
		'rt_source': 'obs' if pd.notna(match['match_rt_obs']) else 'pred'
	}

class ConfidenceAssignment(NamedTuple):
    """Résultat explicite de l’attribution de confiance."""

    level: int
    sublevel: str
    reason: str

def assign_confidence_level(
    match: Dict[str, Any],
    confidence_model: Optional[
        Dict[str, Dict[str, float]]
    ] = None,
) -> ConfidenceAssignment:
    """
    Attribue un niveau de confiance à partir de la nature
    et de la qualité des preuves disponibles.

    Les seuils de classification sont indépendants :
    - des fenêtres de recherche des candidats ;
    - des tolérances d’appariement des fragments MS2.
    """
    model = (
        confidence_model
        if confidence_model is not None
        else Config.IDENTIFICATION.confidence_model
    )

    def finite_number(
        value: Any,
        ) -> Optional[float]:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None

        return (
            numeric
            if np.isfinite(numeric)
            else None
        )

    mz_error = finite_number(
        match.get("mz_error_ppm")
    )
    rt_source_hint = str(
        match.get("rt_source", "")
    ).strip().lower()

    ccs_source_hint = str(
        match.get("ccs_source", "")
    ).strip().lower()

    rt_error_obs = finite_number(
        match.get("rt_error_obs_min")
    )
    rt_error_pred = finite_number(
        match.get("rt_error_pred_min")
    )

    ccs_error_exp = finite_number(
        match.get("ccs_error_exp_percent")
    )
    ccs_error_pred = finite_number(
        match.get("ccs_error_pred_percent")
    )

    # Compatibilité avec les anciens résultats ne
    # contenant que les colonnes canoniques.
    legacy_rt_error = finite_number(
        match.get("rt_error_min")
    )
    legacy_ccs_error = finite_number(
        match.get("ccs_error_percent")
    )

    rt_error = (
        rt_error_obs
        if rt_source_hint == "obs"
        else rt_error_pred
        if rt_source_hint == "pred"
        else legacy_rt_error
    )

    ccs_error = (
        ccs_error_exp
        if ccs_source_hint == "exp"
        else ccs_error_pred
        if ccs_source_hint == "pred"
        else legacy_ccs_error
    )
    ms2_score = finite_number(
        match.get("ms2_similarity_score")
    )

    rt_source = str(
        match.get("rt_source", "")
    ).strip().lower()

    ccs_source = str(
        match.get("ccs_source", "")
    ).strip().lower()

    # Lors de l’identification initiale, les colonnes
    # source ne sont pas encore nécessairement présentes.
    # La priorité reste alors observé/expérimental.
    if rt_source not in {"obs", "pred", "none"}:
        if pd.notna(match.get("match_rt_obs")):
            rt_source = "obs"
        elif pd.notna(match.get("match_rt_pred")):
            rt_source = "pred"
        else:
            rt_source = "none"

    if ccs_source not in {"exp", "pred", "none"}:
        if pd.notna(match.get("match_ccs_exp")):
            ccs_source = "exp"
        elif pd.notna(match.get("match_ccs_pred")):
            ccs_source = "pred"
        else:
            ccs_source = "none"

    has_rt_obs = (
        rt_source == "obs"
        and pd.notna(match.get("match_rt_obs"))
    )

    has_rt_pred = (
        rt_source == "pred"
        and pd.notna(match.get("match_rt_pred"))
    )

    has_ccs_exp = (
        ccs_source == "exp"
        and pd.notna(match.get("match_ccs_exp"))
    )

    has_ccs_pred = (
        ccs_source == "pred"
        and pd.notna(match.get("match_ccs_pred"))
    )

    ms2_performed = bool(
        match.get(
            "ms2_comparison_performed",
            False,
        )
    )

    # Une valeur par défaut n’est pas une comparaison.
    ms2_available = (
        ms2_performed
        and ms2_score is not None
    )

    def within(
        value: Optional[float],
        threshold: float,
    ) -> bool:
        return (
            value is not None
            and abs(value) <= float(threshold)
        )

    level_1 = model["level_1"]
    level_2a = model["level_2a"]
    level_2b = model["level_2b"]
    level_3 = model["level_3"]
    level_4 = model["level_4"]
    level_5 = model["level_5"]

    mz_level_1 = within(
        mz_error,
        level_1["mz_ppm"],
    )

    ccs_exp_level_1 = (
        has_ccs_exp
        and within(
            ccs_error,
            level_1["ccs_exp_percent"],
        )
    )

    rt_obs_level_1 = (
        has_rt_obs
        and within(
            rt_error,
            level_1["rt_obs_min"],
        )
    )

    ms2_level_1 = (
        ms2_available
        and ms2_score
        >= float(level_1["ms2_score"])
    )

    if (
        mz_level_1
        and ccs_exp_level_1
        and rt_obs_level_1
        and ms2_level_1
    ):
        return ConfidenceAssignment(
            1,
            "1",
            (
                "Structure confirmée : masse exacte, "
                "CCS expérimental, RT observé et "
                "comparaison MS2 forte"
            ),
        )

    mz_level_2a = within(
        mz_error,
        level_2a["mz_ppm"],
    )

    ccs_exp_level_2a = (
        has_ccs_exp
        and within(
            ccs_error,
            level_2a[
                "ccs_exp_percent"
            ],
        )
    )

    rt_level_2a = (
        (
            has_rt_obs
            and within(
                rt_error,
                level_2a["rt_obs_min"],
            )
        )
        or (
            has_rt_pred
            and within(
                rt_error,
                level_2a["rt_pred_min"],
            )
        )
    )

    ms2_level_2a = (
        ms2_available
        and ms2_score
        >= float(level_2a["ms2_score"])
    )

    if (
        mz_level_2a
        and ccs_exp_level_2a
        and rt_level_2a
        and ms2_level_2a
    ):
        return ConfidenceAssignment(
            2,
            "2a",
            (
                "Structure probable 2a : CCS "
                "expérimental, RT compatible et "
                "comparaison MS2 concluante"
            ),
        )

    mz_level_2b = within(
        mz_error,
        level_2b["mz_ppm"],
    )

    ccs_pred_level_2b = (
        has_ccs_pred
        and within(
            ccs_error,
            level_2b[
                "ccs_pred_percent"
            ],
        )
    )

    rt_level_2b = (
        (
            has_rt_obs
            and within(
                rt_error,
                level_2b["rt_obs_min"],
            )
        )
        or (
            has_rt_pred
            and within(
                rt_error,
                level_2b["rt_pred_min"],
            )
        )
    )

    ms2_level_2b = (
        ms2_available
        and ms2_score
        >= float(level_2b["ms2_score"])
    )

    if (
        mz_level_2b
        and ccs_pred_level_2b
        and rt_level_2b
        and ms2_level_2b
    ):
        return ConfidenceAssignment(
            2,
            "2b",
            (
                "Structure probable 2b : CCS "
                "prédit, RT compatible et "
                "comparaison MS2 concluante"
            ),
        )

    mz_level_3 = within(
        mz_error,
        level_3["mz_ppm"],
    )

    ccs_level_3 = (
        (
            has_ccs_exp
            and within(
                ccs_error,
                level_3[
                    "ccs_exp_percent"
                ],
            )
        )
        or (
            has_ccs_pred
            and within(
                ccs_error,
                level_3[
                    "ccs_pred_percent"
                ],
            )
        )
    )

    rt_level_3 = (
        (
            has_rt_obs
            and within(
                rt_error,
                level_3["rt_obs_min"],
            )
        )
        or (
            has_rt_pred
            and within(
                rt_error,
                level_3["rt_pred_min"],
            )
        )
    )

    if (
        mz_level_3
        and ccs_level_3
        and rt_level_3
    ):
        return ConfidenceAssignment(
            3,
            "3",
            (
                "Candidat plausible : masse exacte, "
                "CCS et RT compatibles, mais preuve "
                "MS2 insuffisante pour le niveau 2"
            ),
        )

    mz_level_4 = within(
        mz_error,
        level_4["mz_ppm"],
    )

    ccs_level_4 = (
        (
            has_ccs_exp
            and within(
                ccs_error,
                level_4[
                    "ccs_exp_percent"
                ],
            )
        )
        or (
            has_ccs_pred
            and within(
                ccs_error,
                level_4[
                    "ccs_pred_percent"
                ],
            )
        )
    )

    if mz_level_4 and ccs_level_4:
        return ConfidenceAssignment(
            4,
            "4",
            (
                "Formule ou candidat compatible "
                "avec la masse exacte et le CCS"
            ),
        )

    if within(
        mz_error,
        level_5["mz_ppm"],
    ):
        return ConfidenceAssignment(
            5,
            "5",
            "Masse exacte d’intérêt uniquement",
        )

    return ConfidenceAssignment(
        5,
        "5",
        "Correspondance m/z hors du seuil de confiance",
    )

def find_matches_asof(
	peaks_df: pd.DataFrame,
	db_df: pd.DataFrame,
	tolerances: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
	"""
	Trouve des correspondances entre les pics et la base de données en utilisant `merge_asof`.

	Args:
		peaks_df (pd.DataFrame): Données des pics.
		db_df (pd.DataFrame): Base de données de référence.
		tolerances (Optional[Dict[str, float]]): Tolérances pour la correspondance.

	Returns:
		pd.DataFrame: Résultats des correspondances sous forme de DataFrame.
	"""
	# Utilise les tolérances par défaut si aucune n'est spécifiée
	if tolerances is None:
		tolerances = Config.IDENTIFICATION['tolerances']

	# Trie les DataFrames par 'mz' pour garantir le bon fonctionnement de `merge_asof`
	peaks_df = peaks_df.sort_values('mz')
	db_df = db_df.sort_values('mz')

	# Calcule la tolérance m/z en unités absolues (Da) à partir de la tolérance ppm
	mz_tolerance = peaks_df['mz'].mean() * tolerances['mz_ppm'] * 1e-6

	# Utilise `merge_asof` pour trouver les correspondances les plus proches en m/z
	matches = pd.merge_asof(
		peaks_df,
		db_df,
		on='mz',
		direction='nearest',  # Cherche la correspondance la plus proche en m/z
		tolerance=mz_tolerance  # Applique la tolérance en m/z
	)

	# Retourne le DataFrame contenant les correspondances
	return matches


def find_matches_window(
		peaks_df: pd.DataFrame,
		db_df: pd.DataFrame,
		tolerances: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Trouve les correspondances entre les pics et une base de données de molécules dans une fenêtre définie par des tolérances.

    Args:
        peaks_df (pd.DataFrame): Données des pics détectés (m/z, RT, CCS, etc.).
        db_df (pd.DataFrame): Base de données des molécules de référence.
        tolerances (Optional[Dict[str, float]]): Tolérances pour les correspondances (m/z en ppm, CCS en %, RT en minutes).

    Returns:
        pd.DataFrame: DataFrame contenant les correspondances avec les scores et niveaux de confiance.
    """
    # Définit les tolérances par défaut si elles ne sont pas fournies
    if tolerances is None:
        tolerances = {
            'mz_ppm': 10,           # Tolérance en ppm pour la valeur m/z
            'ccs_percent': 12,      # Tolérance en pourcentage pour la CCS
            'rt_min': 2            # Tolérance en minutes pour le temps de rétention
        }

    # Création de clés composites dans `db_df` pour 'Name', 'adduct' et 'SMILES'
    db_df['Name_str'] = db_df['Name'].astype(str).fillna('')
    db_df['adduct_str'] = db_df['adduct'].astype(str).fillna('')
    db_df['SMILES_str'] = db_df['SMILES'].astype(str).fillna('')

    # Génère un identifiant unique par molécule basé sur 'Name' et 'adduct', ou sur 'SMILES' si indisponibles
    db_df['molecule_id'] = db_df.apply(
        lambda row: f"{row['Name_str']}_{row['adduct_str']}" if row['Name_str'] and row['adduct_str'] else row['SMILES_str'],
        axis=1
    )

    # Ajoute une colonne pour indiquer la disponibilité des données MS2
    db_df['has_ms2_db'] = db_df['peaks_ms2_mz'].apply(lambda x: 1 if isinstance(x, list) else 0)

    # Agrège par `molecule_id` pour vérifier si MS2 est disponible au moins une fois
    ms2_df = db_df.groupby('molecule_id')['has_ms2_db'].max().reset_index()
    db_df = db_df.drop(columns=['has_ms2_db']).merge(ms2_df, on='molecule_id', how='left')

    # Trie la base de données par m/z pour une recherche optimisée
    db_df = db_df.sort_values('mz').reset_index(drop=True)
    db_mz = db_df['mz'].values

    all_matches = []  # Stocke les correspondances trouvées

    # Parcourt chaque pic dans les données des pics détectés
    for peak in peaks_df.itertuples():
        # Calcule les limites de tolérance pour le m/z
        mz_tolerance = peak.mz * tolerances['mz_ppm'] * 1e-6
        mz_min, mz_max = peak.mz - mz_tolerance, peak.mz + mz_tolerance

        # Recherche efficace des indices correspondant aux limites de tolérance
        idx_start = np.searchsorted(db_mz, mz_min, side='left')
        idx_end = np.searchsorted(db_mz, mz_max, side='right')
        matches = db_df.iloc[idx_start:idx_end]

        if not matches.empty:
            # Parcourt chaque correspondance potentielle
            for match in matches.itertuples():
                # Vérification des tolérances pour le temps de rétention (RT)
                rt_error, rt_match = None, False
                if pd.notna(match.Observed_RT):
                    rt_error = abs(peak.retention_time - match.Observed_RT)
                    rt_match = rt_error <= tolerances['rt_min']
                elif pd.notna(match.Predicted_RT):
                    rt_error = abs(peak.retention_time - match.Predicted_RT)
                    rt_match = rt_error <= tolerances['rt_min']

                # Vérification des tolérances pour la CCS
                ccs_error, ccs_match = None, False
                if pd.notna(match.ccs_exp):
                    ccs_error = abs((peak.CCS - match.ccs_exp) / match.ccs_exp * 100)
                    ccs_match = ccs_error <= tolerances['ccs_percent']
                elif pd.notna(match.ccs_pred):
                    ccs_error = abs((peak.CCS - match.ccs_pred) / match.ccs_pred * 100)
                    ccs_match = ccs_error <= tolerances['ccs_percent']

                # Ajoute la correspondance si elle respecte les tolérances
                if (rt_match or rt_error is None) and (ccs_match or ccs_error is None):
                    match_details = {
                        'peak_mz': peak.mz,
                        'peak_rt': peak.retention_time,
                        'peak_dt': peak.drift_time,
                        'peak_intensity': peak.intensity,
                        'peak_ccs': peak.CCS,
                        'match_name': match.Name,
                        'match_adduct': match.adduct,
                        'match_smiles': match.SMILES,
                        'categories': match.categories,
                        'match_mz': match.mz,
                        'mz_error_ppm': (peak.mz - match.mz) / match.mz * 1e6,
                        'match_ccs_exp': match.ccs_exp,
                        'match_ccs_pred': match.ccs_pred,
                        'match_rt_obs': match.Observed_RT,
                        'match_rt_pred': match.Predicted_RT,
                        'rt_error_min': rt_error,
                        'ccs_error_percent': ccs_error,
                        'has_ms2_db': match.has_ms2_db,
                        'molecule_id': match.molecule_id,
                        'daphnia_LC50_48_hr_ug/L': float(matches.iloc[match.Index]['LC50_48_hr_ug/L']) if pd.notna(matches.iloc[match.Index]['LC50_48_hr_ug/L']) else None,
                        'algae_EC50_72_hr_ug/L': float(matches.iloc[match.Index]['EC50_72_hr_ug/L']) if pd.notna(matches.iloc[match.Index]['EC50_72_hr_ug/L']) else None,
                        'pimephales_LC50_96_hr_ug/L': float(matches.iloc[match.Index]['LC50_96_hr_ug/L']) if pd.notna(matches.iloc[match.Index]['LC50_96_hr_ug/L']) else None
                    }

                    # Calcul des scores et du niveau de confiance
                    score_details = calculate_match_scores(
                        match_details
                    )

                    confidence_assignment = (
                        assign_confidence_level(
                            match_details,
                            confidence_model=(
                                Config.IDENTIFICATION
                                .confidence_model
                            ),
                        )
                    )

                    match_details.update({
                        "individual_scores":
                            score_details["individual_scores"],
                        "global_score":
                            score_details["global_score"],
                        "ccs_source":
                            score_details["ccs_source"],
                        "rt_source":
                            score_details["rt_source"],
                        "confidence_level":
                            confidence_assignment.level,
                        "confidence_sublevel":
                            confidence_assignment.sublevel,
                        "confidence_reason":
                            confidence_assignment.reason,
                    })
                    all_matches.append(match_details)

    # Conversion des correspondances en DataFrame
    matches_df = pd.DataFrame(all_matches) if all_matches else pd.DataFrame()

    if not matches_df.empty:
        # Trie pour prioriser les correspondances avec MS2 et le score global
        matches_df = matches_df.sort_values(
            ['molecule_id', 'has_ms2_db', 'global_score'],
            ascending=[True, False, False]
        )
        # Supprime les doublons en conservant les meilleures correspondances
        matches_df = matches_df.drop_duplicates(subset='molecule_id', keep='first')

        # Trie final par niveau de confiance et score global
        matches_df = matches_df.sort_values(['confidence_level', 'global_score'], ascending=[True, False])

    return matches_df
