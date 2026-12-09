"""Tests du modèle configurable de confiance."""

from scripts.utils.matching_utils import (
    assign_confidence_level,
)


def base_match():
    return {
        "mz_error_ppm": 1.0,
        "rt_error_min": 0.05,
        "ccs_error_percent": 1.0,
        "match_rt_obs": 5.0,
        "match_rt_pred": None,
        "match_ccs_exp": 150.0,
        "match_ccs_pred": None,
        "ms2_similarity_score": 0.8,
        "ms2_comparison_performed": True,
    }


def test_level_1_requires_strong_ms2():
    assignment = assign_confidence_level(
        base_match()
    )

    assert assignment.level == 1
    assert assignment.sublevel == "1"


def test_level_1_is_not_assigned_without_comparison():
    match = base_match()
    match["ms2_comparison_performed"] = False
    match["ms2_similarity_score"] = 0.0

    assignment = assign_confidence_level(match)

    assert assignment.level == 3
    assert assignment.sublevel == "3"


def test_level_2a_uses_experimental_ccs():
    match = base_match()
    match["match_rt_obs"] = None
    match["match_rt_pred"] = 5.0
    match["rt_error_min"] = 0.5
    match["ms2_similarity_score"] = 0.6

    assignment = assign_confidence_level(match)

    assert assignment.level == 2
    assert assignment.sublevel == "2a"


def test_level_2b_uses_predicted_ccs():
    match = base_match()
    match["match_rt_obs"] = None
    match["match_rt_pred"] = 5.0
    match["match_ccs_exp"] = None
    match["match_ccs_pred"] = 150.0
    match["rt_error_min"] = 0.5
    match["ccs_error_percent"] = 5.0
    match["ms2_similarity_score"] = 0.6

    assignment = assign_confidence_level(match)

    assert assignment.level == 2
    assert assignment.sublevel == "2b"


def test_single_ms2_score_without_performed_flag_is_ignored():
    match = base_match()
    match["ms2_comparison_performed"] = False
    match["ms2_similarity_score"] = 0.95

    assignment = assign_confidence_level(match)

    assert assignment.level != 1
    assert assignment.level != 2


def test_level_4_requires_ccs_but_not_rt():
    match = base_match()
    match["match_rt_obs"] = None
    match["match_rt_pred"] = None
    match["rt_error_min"] = None
    match["ms2_comparison_performed"] = False

    assignment = assign_confidence_level(match)

    assert assignment.level == 4
    assert assignment.sublevel == "4"


def test_level_5_uses_exact_mass_only():
    match = base_match()
    match["match_rt_obs"] = None
    match["match_rt_pred"] = None
    match["match_ccs_exp"] = None
    match["match_ccs_pred"] = None
    match["rt_error_min"] = None
    match["ccs_error_percent"] = None
    match["ms2_comparison_performed"] = False

    assignment = assign_confidence_level(match)

    assert assignment.level == 5
    assert assignment.sublevel == "5"


def test_experimental_ccs_does_not_fall_back_to_prediction():
    """
    Une prédiction disponible ne doit pas servir au niveau 2b
    lorsque l’erreur stockée provient du CCS expérimental.
    """
    match = base_match()
    match.update({
        "ccs_source": "exp",
        "match_ccs_exp": 163.79,
        "match_ccs_pred": 161.0,
        "ccs_error_percent": 3.80,
        "rt_source": "obs",
        "match_rt_obs": 13.25,
        "match_rt_pred": 13.36,
        "rt_error_min": 0.087,
        "ms2_similarity_score": 0.71,
        "ms2_comparison_performed": True,
    })

    assignment = assign_confidence_level(match)

    assert assignment.sublevel != "2b"
    assert assignment.level == 5


def test_observed_rt_does_not_fall_back_to_prediction():
    """
    Une prédiction RT disponible ne doit pas remplacer une
    preuve RT observée lorsque rt_source vaut obs.
    """
    match = base_match()
    match.update({
        "rt_source": "obs",
        "match_rt_obs": 5.0,
        "match_rt_pred": 5.1,
        "rt_error_min": 0.5,
        "ccs_source": "exp",
        "ms2_similarity_score": 0.8,
        "ms2_comparison_performed": True,
    })

    assignment = assign_confidence_level(match)

    assert assignment.level != 1
    assert assignment.level != 2


def test_separate_experimental_ccs_error_is_used():
    match = base_match()
    match.update({
        "ccs_source": "exp",
        "ccs_error_exp_percent": 1.5,
        "ccs_error_pred_percent": 7.5,
        "ccs_error_percent": 99.0,
        "ms2_similarity_score": 0.8,
    })

    assignment = assign_confidence_level(match)

    assert assignment.level == 1
    assert assignment.sublevel == "1"


def test_separate_predicted_errors_are_used():
    match = base_match()
    match.update({
        "match_ccs_exp": None,
        "match_ccs_pred": 150.0,
        "ccs_source": "pred",
        "ccs_error_exp_percent": None,
        "ccs_error_pred_percent": 5.0,
        "ccs_error_percent": 99.0,
        "match_rt_obs": None,
        "match_rt_pred": 5.0,
        "rt_source": "pred",
        "rt_error_obs_min": None,
        "rt_error_pred_min": 0.5,
        "rt_error_min": 99.0,
        "ms2_similarity_score": 0.6,
    })

    assignment = assign_confidence_level(match)

    assert assignment.level == 2
    assert assignment.sublevel == "2b"
