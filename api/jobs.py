"""Création et stockage persistant des jobs de pipeline."""

import json
import os
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.pipeline_runtime import (
    pipeline_configuration_scope,
)
from api.job_console import capture_job_console
from uuid import UUID, uuid4


DEFAULT_JOBS_DIR = Path(__file__).parent.parent / "jobs"


def get_jobs_dir() -> Path:
    """Retourne le dossier racine des jobs."""
    configured_dir = os.environ.get("PIPELINE_JOBS_DIR")

    if configured_dir:
        return Path(configured_dir).expanduser().resolve()

    return DEFAULT_JOBS_DIR.resolve()


def get_job_dir(job_id: str) -> Path:
    """Retourne le dossier d'un job."""
    return get_jobs_dir() / job_id


def get_job_file(job_id: str) -> Path:
    """Retourne le fichier JSON décrivant un job."""
    return get_job_dir(job_id) / "job.json"


def utc_now() -> str:
    """Retourne l'heure UTC au format ISO 8601."""
    return datetime.now(timezone.utc).isoformat()

def append_job_log(
    job_id: str,
    level: str,
    message: str,
) -> None:
    """Ajoute un événement au journal UTF-8 du job."""
    log_file = get_job_dir(job_id) / "logs" / "pipeline.log"

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = utc_now()

    with log_file.open(
        "a",
        encoding="utf-8",
    ) as stream:
        stream.write(
            f"[{timestamp}] [{level}] {message}\n"
        )
def write_job(job: Dict[str, Any]) -> None:
    """Écrit atomiquement le fichier d'état d'un job."""
    job_dir = get_job_dir(job["job_id"])
    job_dir.mkdir(parents=True, exist_ok=True)

    job_file = job_dir / "job.json"
    temporary_file = job_dir / "job.json.tmp"

    temporary_file.write_text(
        json.dumps(
            job,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_file.replace(job_file)


def create_job(
    steps: List[str],
    parameters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Crée un job persistant sans lancer son exécution."""
    job_id = str(uuid4())
    created_at = utc_now()
    job_dir = get_job_dir(job_id)

    for relative_dir in [
        "data/input/samples",
        "data/input/blanks",
        "data/input/calibration",
        "data/input/databases",
        "data/intermediate/samples",
        "data/output",
        "logs",
        "state",
    ]:
        (job_dir / relative_dir).mkdir(
            parents=True,
            exist_ok=True,
        )

    job = {
        "job_id": job_id,
        "status": "created",
        "steps": steps,
        "parameters": parameters or {},
        "progress": 0.0,
        "current_step": None,
        "message": "Job créé",
        "created_at": created_at,
        "updated_at": created_at,
        "started_at": None,
        "completed_at": None,
        "error": None,
        "result": None,
        "working_dir": str(job_dir),
    }

    write_job(job)
    return job


def read_job(job_id: str) -> Dict[str, Any]:
    """Charge l'état persistant d'un job."""
    job_file = get_job_file(job_id)

    if not job_file.exists():
        raise FileNotFoundError(
            f"Job introuvable : {job_id}"
        )

    return json.loads(
        job_file.read_text(encoding="utf-8")
    )


def update_job(
    job_id: str,
    **changes: Any,
) -> Dict[str, Any]:
    """Met à jour puis persiste l'état d'un job."""
    job = read_job(job_id)
    job.update(changes)
    job["updated_at"] = utc_now()
    write_job(job)
    return job


def run_job(
    job_id: str,
    pipeline_runner,
) -> Dict[str, Any]:
    """Exécute un job avec le moteur de pipeline fourni."""
    job = read_job(job_id)

    if job["status"] == "running":
        raise RuntimeError(
            f"Le job {job_id} est déjà en cours d'exécution."
        )

    if job["status"] == "success":
        raise RuntimeError(
            f"Le job {job_id} est déjà terminé avec succès."
        )

    started_at = utc_now()

    update_job(
        job_id,
        status="running",
        progress=0.0,
        current_step=None,
        message="Démarrage de la pipeline",
        started_at=started_at,
        completed_at=None,
        error=None,
        result=None,
    )

    append_job_log(
        job_id,
        "INFO",
        "🚀 Démarrage de la pipeline",
    )

    def progress_callback(event: Dict[str, Any]) -> None:
        progress = event.get("progress")

        changes = {
            "status": (
                "error"
                if event.get("status") == "error"
                else "running"
            ),
            "current_step": event.get("step"),
            "message": event.get("message", ""),
        }

        if progress is not None:
            changes["progress"] = float(progress)

        update_job(job_id, **changes)

        if event.get("message"):
            append_job_log(
                job_id,
                (
                    "ERROR"
                    if event.get("status") == "error"
                    else "INFO"
                ),
                str(event["message"]),
            )

    try:
        pipeline_configuration = (
            job.get("parameters", {}).get(
                "pipeline_configuration"
            )
        )

        console_log = (
            get_job_dir(job_id)
            / "logs"
            / "pipeline-console.log"
        )

        with capture_job_console(console_log):
            with pipeline_configuration_scope(
                pipeline_configuration
            ):
                result = pipeline_runner(
                    base_dir=job["working_dir"],
                    steps=job["steps"],
                    progress_callback=progress_callback,
                )
        append_job_log(
            job_id,
            "INFO",
            "Pipeline terminée avec succès",
        )

        return update_job(
            job_id,
            status="success",
            progress=1.0,
            current_step=None,
            message="Pipeline terminée",
            completed_at=utc_now(),
            error=None,
            result=result,
        )

    except Exception as error:
        append_job_log(
            job_id,
            "ERROR",
            traceback.format_exc(),
        )

        update_job(
            job_id,
            status="error",
            current_step=None,
            message=str(error),
            completed_at=utc_now(),
            error={
                "type": type(error).__name__,
                "message": str(error),
            },
            result=None,
        )

        raise


def list_jobs() -> List[Dict[str, Any]]:
    """Liste les jobs persistants, du plus récent au plus ancien."""
    jobs_dir = get_jobs_dir()

    if not jobs_dir.exists():
        return []

    jobs = []

    for job_file in jobs_dir.glob("*/job.json"):
        try:
            job = json.loads(
                job_file.read_text(encoding="utf-8")
            )
        except (
            OSError,
            json.JSONDecodeError,
        ):
            continue

        jobs.append(job)

    jobs.sort(
        key=lambda job: job.get("created_at", ""),
        reverse=True,
    )

    return jobs



def _validate_job_id(job_id: str) -> str:
    """Valide et normalise un identifiant UUID de job."""
    try:
        normalized = str(UUID(job_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(
            "Identifiant de job invalide."
        ) from error

    if normalized != job_id.lower():
        raise ValueError(
            "Identifiant de job invalide."
        )

    return normalized

def read_job_log(
    job_id: str,
    offset: int = 0,
    max_bytes: int = 65536,
    mode: str = "diagnostic",
) -> Dict[str, Any]:
    """Lit une portion du journal UTF-8 d'un job."""

    normalized_id = _validate_job_id(job_id)

    # Vérifier que le job existe.
    read_job(normalized_id)

    if offset < 0:
        raise ValueError("Offset invalide.")

    if not 1 <= max_bytes <= 65536:
        raise ValueError(
            "La taille de lecture doit être comprise "
            "entre 1 et 65536 octets."
        )

    log_names = {
        "console": "pipeline-console.log",
        "diagnostic": "pipeline.log",
    }

    if mode not in log_names:
       raise ValueError("Mode de journal invalide.")

    log_file = (
        get_job_dir(normalized_id)
        / "logs"
        / log_names[mode]
    )

    if not log_file.exists():
        return {
            "content": "",
            "next_offset": 0,
            "has_more": False,
        }

    with log_file.open("rb") as stream:
        stream.seek(0, 2)
        file_size = stream.tell()

        if offset > file_size:
            offset = 0

        stream.seek(offset)

        data = stream.read(max_bytes)

        # Ne pas couper un caractère UTF-8.
        while data:
            try:
                content = data.decode("utf-8")
                break
            except UnicodeDecodeError as error:
                if error.reason != "unexpected end of data":
                    raise ValueError(
                        "Le journal contient des données UTF-8 invalides."
                    ) from error

                data = data[:error.start]
        else:
            content = ""

        next_offset = offset + len(data)

    return {
        "content": content,
        "next_offset": next_offset,
        "has_more": next_offset < file_size,
    }

def _directory_size_bytes(directory: Path) -> int:
    """Calcule la taille totale des fichiers d’un dossier."""
    total = 0

    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        try:
            total += path.stat().st_size
        except FileNotFoundError:
            # Un fichier temporaire peut disparaître entre
            # l’énumération et la lecture de ses métadonnées.
            continue

    return total


def delete_job(job_id: str) -> Dict[str, Any]:
    """
    Supprime définitivement un job non actif.

    La cible doit être un enfant direct du dossier racine
    des jobs et son état persistant doit être lisible.
    """
    normalized_job_id = _validate_job_id(job_id)
    job = read_job(normalized_job_id)

    if job.get("status") == "running":
        raise RuntimeError(
            "Un job en cours d’exécution ne peut pas "
            "être supprimé."
        )

    jobs_dir = get_jobs_dir().resolve()
    job_dir = get_job_dir(
        normalized_job_id
    ).resolve()

    try:
        relative_job_dir = job_dir.relative_to(
            jobs_dir
        )
    except ValueError as error:
        raise ValueError(
            "Le dossier du job sort du répertoire "
            "autorisé."
        ) from error

    if (
        len(relative_job_dir.parts) != 1
        or relative_job_dir.name
        != normalized_job_id
    ):
        raise ValueError(
            "Chemin de job invalide."
        )

    if not job_dir.exists() or not job_dir.is_dir():
        raise FileNotFoundError(
            f"Job introuvable : {normalized_job_id}"
        )

    working_dir = Path(
        str(job.get("working_dir", ""))
    ).expanduser().resolve()

    if working_dir != job_dir:
        raise ValueError(
            "Le dossier de travail enregistré ne "
            "correspond pas au dossier du job."
        )

    deleted_size_bytes = _directory_size_bytes(
        job_dir
    )

    shutil.rmtree(job_dir)

    return {
        "job_id": normalized_job_id,
        "deleted": True,
        "deleted_size_bytes": (
            deleted_size_bytes
        ),
    }



def recover_interrupted_jobs() -> List[Dict[str, Any]]:
    """
    Marque comme interrompus les jobs laissés en cours par un ancien
    processus du backend.
    """
    recovered_jobs = []

    for job in list_jobs():
        if job.get("status") != "running":
            continue

        job_id = job.get("job_id")

        if not isinstance(job_id, str) or not job_id:
            continue

        recovered_job = update_job(
            job_id,
            status="interrupted",
            progress=job.get("progress", 0.0),
            current_step=None,
            message=(
                "Le backend a été arrêté pendant "
                "l'exécution du job."
            ),
            completed_at=utc_now(),
            error={
                "type": "JobInterruptedError",
                "message": (
                    "Le backend a été arrêté pendant "
                    "l'exécution du job."
                ),
            },
            result=None,
        )

        recovered_jobs.append(recovered_job)

    return recovered_jobs
