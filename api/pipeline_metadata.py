"""Métadonnées d’affichage des paramètres de la pipeline."""

from typing import Any, Dict


PARAMETER_METADATA: Dict[str, Dict[str, Any]] = {
    "threshold": {
        "label": "Seuil d’intensité",
        "minimum": 0,
        "step": 1,
        "unit": "intensité",
    },
    "smooth_iterations": {
        "label": "Itérations de lissage",
        "minimum": 0,
        "step": 1,
    },
    "mz_ppm": {
        "label": "Tolérance m/z",
        "minimum": 0.01,
        "maximum": 100.0,
        "step": 0.1,
        "unit": "ppm",
    },
    "dt_tolerance": {
        "label": "Tolérance du temps de dérive",
        "minimum": 0.0,
        "step": 0.01,
        "unit": "ms",
    },
    "rt_tolerance": {
        "label": "Tolérance du temps de rétention",
        "minimum": 0.0,
        "step": 0.001,
        "unit": "min",
    },
    "dbscan_eps": {
        "label": "Rayon DBSCAN",
        "minimum": 0.001,
        "step": 0.01,
    },
    "dbscan_min_samples": {
        "label": "Minimum de points DBSCAN",
        "minimum": 1,
        "step": 1,
    },
    "algorithm": {
        "label": "Algorithme de voisinage",
        "choices": [
            "kd_tree",
            "ball_tree",
            "brute",
            "auto",
        ],
    },
    "cluster_ratio": {
        "label": "Ratio minimal de cluster",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
    },
    "min_replicates": {
        "label": "Nombre minimal de réplicats",
        "minimum": 1,
        "step": 1,
    },
    "database_file": {
        "label": "Fichier de base d’identification",
    },
    "database_key": {
        "label": "Mode d’ionisation",
        "choices": ["positive", "negative"],
    },
    "ms2_score_threshold": {
        "label": "Seuil du score MS2",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
    },
    "ms2_fragment_tolerance_mode": {
        "label": "Mode de tolérance des fragments MS2",
        "choices": [
            "absolute_da",
            "hybrid_ppm",
        ],
    },
    "ms2_fragment_tolerance_da": {
        "label": "Tolérance absolue des fragments MS2 (Da)",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.001,
    },
    "ms2_fragment_tolerance_ppm": {
        "label": "Tolérance relative des fragments MS2 (ppm)",
        "minimum": 0.0,
        "maximum": 1000.0,
        "step": 1.0,
    },
    "ms2_fragment_tolerance_da_min": {
        "label": "Plancher de tolérance MS2 (Da)",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.001,
    },
    "mz_round_decimals": {
        "label": "Décimales m/z",
        "minimum": 0,
        "maximum": 10,
        "step": 1,
    },
    "max_peaks": {
        "label": "Nombre maximal de pics MS2",
        "minimum": 1,
        "step": 1,
    },
    "intensity_scale": {
        "label": "Échelle d’intensité MS2",
        "minimum": 1,
        "step": 1,
    },
    "parallel_max_workers": {
        "label": "Nombre maximal de processus",
        "minimum": 1,
        "step": 1,
    },
    "batch_size": {
        "label": "Taille des lots",
        "minimum": 1,
        "step": 1,
    },
    "intensity_threshold": {
        "label": "Seuil général d’intensité",
        "minimum": 0.0,
        "step": 1.0,
        "unit": "intensité",
    },
}


PATH_METADATA: Dict[str, Dict[str, Any]] = {
    "smooth_radius.mz": {
        "label": "Rayon de lissage m/z",
        "minimum": 0,
        "step": 1,
    },
    "smooth_radius.drift_time": {
        "label": "Rayon de lissage du temps de dérive",
        "minimum": 0,
        "step": 1,
    },
    "smooth_radius.retention_time": {
        "label": "Rayon de lissage du temps de rétention",
        "minimum": 0,
        "step": 1,
    },
    "peak_radius.mz": {
        "label": "Rayon de pic m/z",
        "minimum": 0,
        "step": 1,
    },
    "peak_radius.drift_time": {
        "label": "Rayon de pic du temps de dérive",
        "minimum": 0,
        "step": 1,
    },
    "peak_radius.retention_time": {
        "label": "Rayon de pic du temps de rétention",
        "minimum": 0,
        "step": 1,
    },
    "tolerances.mz_ppm": {
        "label": "Tolérance d’identification m/z",
        "minimum": 0.01,
        "maximum": 100.0,
        "step": 0.1,
        "unit": "ppm",
    },
    "tolerances.ccs_percent": {
        "label": "Tolérance CCS",
        "minimum": 0.0,
        "maximum": 100.0,
        "step": 0.1,
        "unit": "%",
    },
    "tolerances.rt_min": {
        "label": "Tolérance d’identification du temps de rétention",
        "minimum": 0.0,
        "step": 0.001,
        "unit": "min",
    },
    "weights.mz": {
        "label": "Poids m/z",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
        "group": "Poids d’identification",
    },
    "weights.ccs": {
        "label": "Poids CCS",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
        "group": "Poids d’identification",
    },
    "weights.rt": {
        "label": "Poids du temps de rétention",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
        "group": "Poids d’identification",
    },
}



# BEGIN CONFIDENCE MODEL METADATA

CONFIDENCE_GROUP_LABELS = {
    "level_1": (
        "Niveau 1 · Structure confirmée"
    ),
    "level_2a": (
        "Niveau 2a · Structure probable, "
        "CCS expérimental"
    ),
    "level_2b": (
        "Niveau 2b · Structure probable, "
        "CCS prédit"
    ),
    "level_3": (
        "Niveau 3 · Candidat plausible"
    ),
    "level_4": (
        "Niveau 4 · CCS compatible"
    ),
    "level_5": (
        "Niveau 5 · Masse exacte d’intérêt"
    ),
}

CONFIDENCE_FIELD_METADATA = {
    "mz_ppm": {
        "label": "Tolérance m/z",
        "unit": "ppm",
        "minimum": 0.01,
        "maximum": 100.0,
        "step": 0.1,
    },
    "ccs_exp_percent": {
        "label": (
            "Tolérance CCS expérimental"
        ),
        "unit": "%",
        "minimum": 0.0,
        "maximum": 100.0,
        "step": 0.1,
    },
    "ccs_pred_percent": {
        "label": "Tolérance CCS prédit",
        "unit": "%",
        "minimum": 0.0,
        "maximum": 100.0,
        "step": 0.1,
    },
    "rt_obs_min": {
        "label": "Tolérance RT observé",
        "unit": "min",
        "minimum": 0.0,
        "step": 0.01,
    },
    "rt_pred_min": {
        "label": "Tolérance RT prédit",
        "unit": "min",
        "minimum": 0.0,
        "step": 0.01,
    },
    "ms2_score": {
        "label": "Score MS2 minimal",
        "minimum": 0.0,
        "maximum": 1.0,
        "step": 0.01,
    },
}

CONFIDENCE_LEVEL_FIELDS = {
    "level_1": (
        "mz_ppm",
        "ccs_exp_percent",
        "rt_obs_min",
        "ms2_score",
    ),
    "level_2a": (
        "mz_ppm",
        "ccs_exp_percent",
        "rt_obs_min",
        "rt_pred_min",
        "ms2_score",
    ),
    "level_2b": (
        "mz_ppm",
        "ccs_pred_percent",
        "rt_obs_min",
        "rt_pred_min",
        "ms2_score",
    ),
    "level_3": (
        "mz_ppm",
        "ccs_exp_percent",
        "ccs_pred_percent",
        "rt_obs_min",
        "rt_pred_min",
    ),
    "level_4": (
        "mz_ppm",
        "ccs_exp_percent",
        "ccs_pred_percent",
    ),
    "level_5": (
        "mz_ppm",
    ),
}

CONFIDENCE_LEVEL_METADATA: Dict[
    str,
    Dict[str, Any],
] = {}

for (
    confidence_level,
    field_names,
) in CONFIDENCE_LEVEL_FIELDS.items():
    group_label = CONFIDENCE_GROUP_LABELS[
        confidence_level
    ]

    for field_name in field_names:
        metadata = dict(
            CONFIDENCE_FIELD_METADATA[
                field_name
            ]
        )
        metadata["group"] = group_label

        path_name = (
            "confidence_model."
            f"{confidence_level}."
            f"{field_name}"
        )

        CONFIDENCE_LEVEL_METADATA[
            path_name
        ] = metadata

PATH_METADATA.update(
    CONFIDENCE_LEVEL_METADATA
)

# Fenêtres de présélection utilisées pour rechercher les
# entrées compatibles dans la base. Elles interviennent
# avant le calcul MS2 et avant l’attribution du niveau de
# confiance.
candidate_search_group = (
    "Présélection des candidats dans la base"
)

for candidate_path in (
    "tolerances.mz_ppm",
    "tolerances.ccs_percent",
    "tolerances.rt_min",
):
    PATH_METADATA[
        candidate_path
    ]["group"] = candidate_search_group

PATH_METADATA[
    "tolerances.mz_ppm"
].update({
    "label": "Fenêtre de masse exacte",
    "description": (
        "Écart m/z maximal autorisé pour qu’une entrée "
        "de la base soit conservée comme candidat. "
        "Ce paramètre intervient avant l’attribution du "
        "niveau de confiance."
    ),
})

PATH_METADATA[
    "tolerances.ccs_percent"
].update({
    "label": "Fenêtre CCS de présélection",
    "description": (
        "Écart CCS maximal utilisé pour présélectionner "
        "les candidats dans la base. La valeur de 8 % "
        "constitue une fenêtre de recherche et non le "
        "seuil CCS expérimental des niveaux 1 ou 2a."
    ),
})

PATH_METADATA[
    "tolerances.rt_min"
].update({
    "label": "Fenêtre RT de présélection",
    "description": (
        "Écart de temps de rétention maximal utilisé "
        "pendant la recherche initiale des candidats. "
        "Ce seuil est distinct des critères RT propres "
        "aux niveaux de confiance."
    ),
})

# Seuil général utilisé pour le statut MS2 et le résumé.
# Il est distinct des seuils MS2 des niveaux 1, 2a et 2b.
PARAMETER_METADATA[
    "ms2_score_threshold"
]["group"] = "Rapport et statut MS2"

PARAMETER_METADATA[
    "ms2_score_threshold"
]["label"] = (
    "Seuil général de reporting MS2"
)

# Tolérances utilisées uniquement pour apparier les
# fragments des spectres expérimental et de référence.
for fragment_parameter in (
    "ms2_fragment_tolerance_mode",
    "ms2_fragment_tolerance_da",
    "ms2_fragment_tolerance_ppm",
    "ms2_fragment_tolerance_da_min",
):
    PARAMETER_METADATA[
        fragment_parameter
    ]["group"] = (
        "Appariement des fragments MS2"
    )

# END CONFIDENCE MODEL METADATA

def get_parameter_metadata(
    path: str,
) -> Dict[str, Any]:
    """Fusionne les métadonnées générales et spécifiques."""
    leaf_name = path.split(".")[-1]

    metadata = dict(
        PARAMETER_METADATA.get(
            leaf_name,
            {},
        )
    )

    metadata.update(
        PATH_METADATA.get(
            path,
            {},
        )
    )

    return metadata
