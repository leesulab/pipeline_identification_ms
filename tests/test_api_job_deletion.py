"""Tests de la suppression sécurisée des jobs."""

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from api.app import app
from api.jobs import (
    create_job,
    update_job,
)


client = TestClient(app)


def test_delete_completed_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    jobs_dir = tmp_path / "jobs"

    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(jobs_dir),
    )

    job = create_job(
        steps=["file_discovery"],
        parameters={
            "project": "Suppression test",
        },
    )

    update_job(
        job["job_id"],
        status="success",
        progress=1.0,
        message="Pipeline terminée",
    )

    job_dir = jobs_dir / job["job_id"]
    result_file = (
        job_dir
        / "data/output/result.bin"
    )
    result_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    result_file.write_bytes(b"0123456789")

    expected_minimum_size = sum(
        path.stat().st_size
        for path in job_dir.rglob("*")
        if path.is_file()
    )

    response = client.delete(
        f"/api/v1/jobs/{job['job_id']}"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["job_id"] == job["job_id"]
    assert result["deleted"] is True
    assert (
        result["deleted_size_bytes"]
        >= expected_minimum_size
    )
    assert not job_dir.exists()

    get_response = client.get(
        f"/api/v1/jobs/{job['job_id']}"
    )

    assert get_response.status_code == 404


def test_delete_created_job(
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

    response = client.delete(
        f"/api/v1/jobs/{job['job_id']}"
    )

    assert response.status_code == 200

    assert not Path(
        job["working_dir"]
    ).exists()


def test_delete_running_job_is_rejected(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    job = create_job(
        steps=["samples"],
    )

    update_job(
        job["job_id"],
        status="running",
        progress=0.4,
    )

    response = client.delete(
        f"/api/v1/jobs/{job['job_id']}"
    )

    assert response.status_code == 409
    assert Path(job["working_dir"]).exists()


def test_delete_unknown_job_returns_404(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    response = client.delete(
        f"/api/v1/jobs/{uuid4()}"
    )

    assert response.status_code == 404


def test_delete_invalid_job_id_returns_400(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "PIPELINE_JOBS_DIR",
        str(tmp_path / "jobs"),
    )

    response = client.delete(
        "/api/v1/jobs/../../etc"
    )

    # Le routage normalise ce chemin avant d’atteindre
    # éventuellement la fonction. Tester aussi une chaîne
    # simple garantit le comportement applicatif.
    invalid_response = client.delete(
        "/api/v1/jobs/not-a-uuid"
    )

    assert invalid_response.status_code == 400
    assert response.status_code in {400, 404}


def test_delete_rejects_mismatched_working_dir(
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

    external_dir = tmp_path / "external"
    external_dir.mkdir()

    update_job(
        job["job_id"],
        working_dir=str(external_dir),
    )

    response = client.delete(
        f"/api/v1/jobs/{job['job_id']}"
    )

    assert response.status_code == 400
    assert Path(
        tmp_path
        / "jobs"
        / job["job_id"]
    ).exists()
    assert external_dir.exists()


def test_delete_route_is_in_openapi() -> None:
    path = (
        "/api/v1/jobs/{job_id}"
    )

    operation = client.get(
        "/openapi.json"
    ).json()["paths"][path]

    assert "delete" in operation
