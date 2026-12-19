"""Tests des journaux persistants des analyses."""

from pathlib import Path

import pytest

from api.jobs import (
    create_job,
    run_job,
)


def test_job_logging_success(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(
        steps=["file_discovery"],
    )

    def fake_pipeline_runner(
        base_dir,
        steps,
        progress_callback,
    ):
        progress_callback({
            "status": "running",
            "step": "file_discovery",
            "progress": 0.5,
            "message": "🔬 Détection des fichiers terminée",
        })

        return {"test": True}

    result = run_job(
        job["job_id"],
        fake_pipeline_runner,
    )

    assert result["status"] == "success"

    log_file = (
        tmp_path
        / "jobs"
        / job["job_id"]
        / "logs"
        / "pipeline.log"
    )

    assert log_file.exists()

    content = log_file.read_text(
        encoding="utf-8",
    )

    assert "🚀 Démarrage" in content
    assert "🔬 Détection" in content
    assert "Pipeline terminée avec succès" in content


def test_job_logging_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(
        steps=["file_discovery"],
    )

    def failing_pipeline_runner(
        base_dir,
        steps,
        progress_callback,
    ):
        raise ValueError(
            "Erreur scientifique : données invalides"
        )

    with pytest.raises(ValueError):
        run_job(
            job["job_id"],
            failing_pipeline_runner,
        )

    log_file = (
        tmp_path
        / "jobs"
        / job["job_id"]
        / "logs"
        / "pipeline.log"
    )

    content = log_file.read_text(
        encoding="utf-8",
    )

    assert "ValueError" in content
    assert "données invalides" in content
    assert "Traceback" in content


def test_job_logs_are_isolated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    first = create_job(
        steps=["file_discovery"],
    )

    second = create_job(
        steps=["file_discovery"],
    )

    def fake_runner(
        base_dir,
        steps,
        progress_callback,
    ):
        progress_callback({
            "status": "running",
            "message": str(base_dir),
        })

        return {}

    run_job(first["job_id"], fake_runner)
    run_job(second["job_id"], fake_runner)

    first_log = (
        tmp_path / "jobs" / first["job_id"]
        / "logs" / "pipeline.log"
    ).read_text(encoding="utf-8")

    second_log = (
        tmp_path / "jobs" / second["job_id"]
        / "logs" / "pipeline.log"
    ).read_text(encoding="utf-8")

    assert first["job_id"] in first_log
    assert second["job_id"] not in first_log

    assert second["job_id"] in second_log
    assert first["job_id"] not in second_log

from api.jobs import (
    append_job_log,
    read_job_log,
)


def test_incremental_log_reading_preserves_utf8(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(
        steps=["file_discovery"],
    )

    job_id = job["job_id"]

    append_job_log(
        job_id,
        "INFO",
        "🚀 Analyse scientifique",
    )

    log_file = (
        tmp_path
        / "jobs"
        / job_id
        / "logs"
        / "pipeline.log"
    )

    raw = log_file.read_bytes()

    emoji_position = raw.index(
        "🚀".encode("utf-8")
    )

    first = read_job_log(
        job_id,
        offset=0,
        max_bytes=emoji_position + 2,
    )

    second = read_job_log(
        job_id,
        offset=first["next_offset"],
        max_bytes=65536,
    )

    assert (
        first["content"] + second["content"]
        == raw.decode("utf-8")
    )

    assert second["has_more"] is False


def test_read_job_log_rejects_invalid_uuid(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    with pytest.raises(ValueError):
        read_job_log("../../etc/passwd")


def test_read_job_log_handles_missing_log(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(
        steps=["file_discovery"],
    )

    result = read_job_log(job["job_id"])

    assert result == {
        "content": "",
        "next_offset": 0,
        "has_more": False,
    }
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def test_job_logs_api(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(steps=["file_discovery"])
    job_id = job["job_id"]

    append_job_log(
        job_id,
        "INFO",
        "🚀 Analyse démarrée",
    )

    response = client.get(
        f"/api/v1/jobs/{job_id}/logs"
    )

    assert response.status_code == 200

    data = response.json()

    assert "🚀 Analyse démarrée" in data["content"]
    assert data["next_offset"] > 0
    assert data["has_more"] is False

    # Aucun nouveau contenu à récupérer.
    response = client.get(
        f"/api/v1/jobs/{job_id}/logs",
        params={"offset": data["next_offset"]},
    )

    assert response.status_code == 200
    assert response.json()["content"] == ""


def test_job_logs_api_invalid_uuid() -> None:
    response = client.get(
        "/api/v1/jobs/invalid-id/logs"
    )

    assert response.status_code == 422


def test_job_logs_api_unknown_job() -> None:
    response = client.get(
        "/api/v1/jobs/"
        "00000000-0000-0000-0000-000000000000/logs"
    )

    assert response.status_code == 404
