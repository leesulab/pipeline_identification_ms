"""Tests du schéma de configuration dynamique."""

from api.pipeline_schema import build_pipeline_schema


def test_pipeline_schema_contains_nine_sections() -> None:
    schema = build_pipeline_schema()

    assert schema["version"] == 1
    assert len(schema["sections"]) == 9


def test_pipeline_schema_flattens_nested_parameters() -> None:
    schema = build_pipeline_schema()

    parameter_paths = {
        parameter["path"]
        for section in schema["sections"]
        for parameter in section["parameters"]
    }

    assert "threshold" in parameter_paths
    assert "smooth_radius.mz" in parameter_paths
    assert "peak_radius.drift_time" in parameter_paths
    assert "tolerances.ccs_percent" in parameter_paths
    assert "weights.rt" in parameter_paths


def test_pipeline_schema_contains_expected_editable_values() -> None:
    schema = build_pipeline_schema()

    parameter_count = sum(
        len(section["parameters"])
        for section in schema["sections"]
    )

    assert parameter_count == 83

    identification = next(
        section
        for section in schema["sections"]
        if section["id"] == "IDENTIFICATION"
    )

    paths = {
        parameter["path"]
        for parameter in identification["parameters"]
    }

    assert {
        "confidence_model.level_1.mz_ppm",
        "confidence_model.level_1.ccs_exp_percent",
        "confidence_model.level_1.rt_obs_min",
        "confidence_model.level_1.ms2_score",
        "confidence_model.level_2a.ms2_score",
        "confidence_model.level_2b.ccs_pred_percent",
        "confidence_model.level_3.rt_pred_min",
        "confidence_model.level_4.ccs_pred_percent",
        "confidence_model.level_5.mz_ppm",
    }.issubset(paths)

def test_pipeline_schema_preserves_defaults() -> None:
    schema = build_pipeline_schema()

    identification = next(
        section
        for section in schema["sections"]
        if section["id"] == "IDENTIFICATION"
    )

    defaults = {
        parameter["path"]: parameter["default"]
        for parameter in identification["parameters"]
    }

    assert defaults["database_key"] == "positive"
    assert defaults["tolerances.mz_ppm"] == 5
    assert defaults["weights.mz"] == 0.4
    assert defaults["ms2_score_threshold"] == 0.2


def test_pipeline_schema_contains_scientific_metadata() -> None:
    schema = build_pipeline_schema()

    parameters = {
        parameter["path"]: parameter
        for section in schema["sections"]
        for parameter in section["parameters"]
    }

    assert parameters["mz_ppm"]["unit"] == "ppm"
    assert parameters["mz_ppm"]["minimum"] == 0.01
    assert parameters["dt_tolerance"]["unit"] == "ms"
    assert parameters["rt_tolerance"]["unit"] == "min"

    assert (
        parameters["tolerances.ccs_percent"]["unit"]
        == "%"
    )

    assert parameters["weights.mz"]["minimum"] == 0.0
    assert parameters["weights.mz"]["maximum"] == 1.0


def test_pipeline_schema_contains_choice_lists() -> None:
    schema = build_pipeline_schema()

    parameters = {
        parameter["path"]: parameter
        for section in schema["sections"]
        for parameter in section["parameters"]
    }

    assert parameters["algorithm"]["choices"] == [
        "kd_tree",
        "ball_tree",
        "brute",
        "auto",
    ]

    assert parameters["database_key"]["choices"] == [
        "positive",
        "negative",
    ]


def test_identification_exposes_ms2_fragment_tolerance():
    schema = build_pipeline_schema()

    parameters = {
        parameter["path"]: parameter
        for section in schema["sections"]
        if section["id"] == "IDENTIFICATION"
        for parameter in section["parameters"]
    }

    assert (
        parameters[
            "ms2_fragment_tolerance_mode"
        ]["default"]
        == "absolute_da"
    )

    assert parameters[
        "ms2_fragment_tolerance_mode"
    ]["choices"] == [
        "absolute_da",
        "hybrid_ppm",
    ]

    assert (
        parameters[
            "ms2_fragment_tolerance_da"
        ]["default"]
        == 0.01
    )

    assert (
        parameters[
            "ms2_fragment_tolerance_ppm"
        ]["default"]
        == 10.0
    )

    assert (
        parameters[
            "ms2_fragment_tolerance_da_min"
        ]["default"]
        == 0.002
    )
