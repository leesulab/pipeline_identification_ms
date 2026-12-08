"""Tests HTTP du schéma dynamique de la pipeline."""

from fastapi.testclient import TestClient

from api.app import app


client = TestClient(app)


def test_pipeline_schema_endpoint() -> None:
    response = client.get(
        "/api/v1/pipeline/schema"
    )

    assert response.status_code == 200

    schema = response.json()

    assert schema["version"] == 1
    assert len(schema["sections"]) == 9

    parameter_count = sum(
        len(section["parameters"])
        for section in schema["sections"]
    )

    assert parameter_count >= 83

    identification_section = next(
        section
        for section in schema["sections"]
        if section["id"] == "IDENTIFICATION"
    )

    identification_paths = {
        parameter["path"]
        for parameter
        in identification_section["parameters"]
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
    }.issubset(identification_paths)


def test_pipeline_schema_contains_defaults() -> None:
    schema = client.get(
        "/api/v1/pipeline/schema"
    ).json()

    peak_detection = next(
        section
        for section in schema["sections"]
        if section["id"] == "PEAK_DETECTION"
    )

    defaults = {
        parameter["path"]: parameter["default"]
        for parameter in peak_detection["parameters"]
    }

    assert defaults["threshold"] == 100
    assert defaults["smooth_iterations"] == 7
    assert defaults["smooth_radius.mz"] == 0
    assert defaults["peak_radius.drift_time"] == 10


def test_pipeline_schema_is_visible_in_openapi() -> None:
    openapi = client.get("/openapi.json").json()

    assert (
        "/api/v1/pipeline/schema"
        in openapi["paths"]
    )
