"""Application FastAPI exposant la pipeline d'identification MS."""

import json
import os
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    StreamingResponse,
)

from api.pipeline_schema import build_pipeline_schema
from api.pipeline_presets import (
    build_default_preset,
    validate_pipeline_preset,
)
from api.result_manifest import (
    build_result_manifest,
)
from api.result_summary import (
    summarize_identified_features,
)
from api.sample_scatter import (
    DEFAULT_MAX_POINTS,
    build_sample_scatter,
)
from api.sample_similarity import (
    DEFAULT_CONFIDENCE_LEVELS,
    build_sample_jaccard_matrix,
)
from api.table_preview import (
    DEFAULT_LIMIT,
    preview_table,
    resolve_table_result,
    stream_parquet_csv,
)

from api.pipeline_validation import (
    validate_pipeline_configuration,
)

from api.jobs import (
    delete_job,
    create_job,
    get_job_dir,
    list_jobs,
    read_job,
    run_job,
    read_job_log,
)
from main import (
    PIPELINE_STEPS,
    normalize_steps,
    run_pipeline,
)


class PipelineParameterSchema(BaseModel):
    """Paramètre éditable d’une section de configuration."""

    path: str
    label: str
    type: str
    default: Any
    required: bool
    description: Optional[str] = None
    unit: Optional[str] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[List[str]] = None
    group: Optional[str] = None


class ConfigurationValidationRequest(BaseModel):
    """Configuration partielle envoyée par l’application."""

    configuration: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict
    )


class ConfigurationValidationResponse(BaseModel):
    """Résultat de validation et configuration normalisée."""

    valid: bool
    configuration: Dict[str, Dict[str, Any]]
    errors: List[str]


class PipelinePreset(BaseModel):
    """Preset versionné de configuration de pipeline."""

    format_version: int
    schema_version: int
    id: Optional[str] = None
    name: str
    description: str
    built_in: bool
    created_at: Optional[str]
    configuration: Dict[str, Dict[str, Any]]


class PipelinePresetValidationRequest(BaseModel):
    """Preset JSON à valider avant son import."""

    preset: Dict[str, Any]


class PipelinePresetValidationResponse(BaseModel):
    """Résultat de la validation d’un preset."""

    valid: bool
    preset: Optional[PipelinePreset] = None
    errors: List[str]


class PipelineSectionSchema(BaseModel):
    """Section configurable de la pipeline."""

    id: str
    label: str
    class_name: str
    parameters: List[PipelineParameterSchema]


class PipelineSchemaResponse(BaseModel):
    """Schéma dynamique consommé par l’application desktop."""

    version: int
    sections: List[PipelineSectionSchema]


class JobResultEntry(BaseModel):
    """Résultat scientifique présent dans un job."""

    id: str
    title: str
    group: str
    kind: str
    format: str
    relative_path: str
    size_bytes: int
    order: int


class TablePreviewColumn(BaseModel):
    """Colonne exposée dans l’aperçu tabulaire."""

    name: str
    type: str


class TablePreviewResponse(BaseModel):
    """Page de prévisualisation CSV ou Parquet."""

    result_id: str
    format: str
    columns: List[TablePreviewColumn]
    rows: List[Dict[str, Any]]
    offset: int
    limit: int
    returned: int
    total: int
    has_more: bool
    sort_by: Optional[str] = None
    sort_direction: Optional[str] = None
    filters: List[Dict[str, Any]] = Field(
        default_factory=list
    )


class ConfidenceSublevelEntry(BaseModel):
    """Répartition détaillée d’un sous-niveau."""

    confidence_sublevel: str
    row_count: int
    feature_count: int


class EvidenceDistributionEntry(BaseModel):
    """Répartition des preuves RT, CCS ou MS2."""

    source: str
    row_count: int
    feature_count: int


class MS2ConfidenceDistributionEntry(BaseModel):
    """Contribution du MS2 à la confiance."""

    status: str
    row_count: int
    feature_count: int


class ConfidenceDistributionEntry(BaseModel):
    """Répartition des résultats par niveau de confiance."""

    confidence_level: int
    row_count: int
    feature_count: int
    sublevels: List[
        ConfidenceSublevelEntry
    ] = Field(default_factory=list)


class SampleIdentificationStatistics(BaseModel):
    """Indicateurs d’identification pour un échantillon."""

    sample_name: str
    unique_feature_count: int
    identified_feature_count: int
    feature_identification_rate: float
    identified_row_count: int
    median_global_score: Optional[float]


class SampleScatterPoint(BaseModel):
    """Feature représentée dans un graphique d’échantillon."""

    feature_idx: int
    mz: float
    retention_time: float
    intensity: float
    confidence_level: Optional[int] = None
    match_name: Optional[str] = None
    global_score: Optional[float] = None


class SampleScatterResponse(BaseModel):
    """Série bornée destinée aux graphiques interactifs."""

    sample_name: str
    source_count: int
    returned_count: int
    truncated: bool
    points: List[SampleScatterPoint]


class SampleJaccardResponse(BaseModel):
    """Matrice de Jaccard entre échantillons."""

    confidence_levels: List[int]
    samples: List[str]
    molecule_counts: Dict[str, int]
    matrix: List[List[float]]
    intersection_counts: List[List[int]]
    union_counts: List[List[int]]


class MS2StatusDistributionEntry(BaseModel):
    """Répartition des comparaisons par statut MS2."""

    status: str
    row_count: int
    feature_count: int


class IdentificationSummaryResponse(BaseModel):
    """Synthèse scientifique des features identifiées."""

    row_count: int
    unique_feature_count: int
    identified_row_count: int
    identification_rate: float
    identified_feature_count: int
    feature_identification_rate: float
    distinct_molecule_count: int
    median_global_score: Optional[float]
    sample_count: int
    sample_statistics: List[
        SampleIdentificationStatistics
    ]
    confidence_distribution: List[
        ConfidenceDistributionEntry
    ]

    rt_source_distribution: List[
        EvidenceDistributionEntry
    ] = Field(default_factory=list)

    ccs_source_distribution: List[
        EvidenceDistributionEntry
    ] = Field(default_factory=list)

    ms2_confidence_distribution: List[
        MS2ConfidenceDistributionEntry
    ] = Field(default_factory=list)

    ms2_summary_available: bool = False
    ms2_database_reference_count: int = 0
    ms2_experimental_spectrum_count: int = 0
    ms2_comparison_count: int = 0
    ms2_positive_count: int = 0
    ms2_below_threshold_count: int = 0
    ms2_no_matched_peaks_count: int = 0
    ms2_not_compared_count: int = 0
    ms2_positive_rate: Optional[float] = None
    ms2_median_similarity_score: Optional[
        float
    ] = None
    ms2_max_similarity_score: Optional[
        float
    ] = None
    ms2_median_matched_peak_count: Optional[
        float
    ] = None
    ms2_status_distribution: List[
        MS2StatusDistributionEntry
    ] = Field(default_factory=list)


class JobResultManifest(BaseModel):
    """Manifeste versionné des résultats d’un job."""

    version: int
    job_id: str
    results: List[JobResultEntry]


class HealthResponse(BaseModel):
    """Réponse du contrôle de santé de l'API."""

    status: str
    service: str
    version: str


class JobCreateRequest(BaseModel):
    """Paramètres de création d'un job."""

    steps: Optional[List[str]] = None
    parameters: Dict[str, Any] = Field(
        default_factory=dict
    )


class FileUploadResponse(BaseModel):
    """Résultat du dépôt d'un fichier dans un job."""

    job_id: str
    destination: str
    filename: str
    size_bytes: int
    relative_path: str


class JobResponse(BaseModel):
    """État persistant d'un job."""

    job_id: str
    status: str
    steps: List[str]
    parameters: Dict[str, Any]
    progress: float
    current_step: Optional[str]
    message: str
    created_at: str
    updated_at: str
    started_at: Optional[str]
    completed_at: Optional[str]
    error: Optional[Dict[str, Any]]
    result: Optional[Dict[str, Any]]
    working_dir: str

class JobLogResponse(BaseModel):
    """Portion du journal d'exécution d'une analyse."""

    content: str
    next_offset: int
    has_more: bool
class JobLogResponse(BaseModel):
    """Portion du journal d'exécution d'une analyse."""

    content: str
    next_offset: int
    has_more: bool

app = FastAPI(
    title="Pipeline Identification MS API",
    description=(
        "API d'exécution de la pipeline d'identification HRMS "
        "utilisée par LASSO."
    ),
    version="1.3.1",
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Système"],
)
def health() -> HealthResponse:
    """Vérifie que le service HTTP fonctionne."""
    return HealthResponse(
        status="ok",
        service="pipeline-identification-ms",
        version=app.version,
    )


@app.get(
    "/api/v1/pipeline/schema",
    response_model=PipelineSchemaResponse,
    tags=["Pipeline"],
)
def get_pipeline_schema() -> PipelineSchemaResponse:
    """Expose les sections, paramètres et valeurs par défaut."""
    return PipelineSchemaResponse(
        **build_pipeline_schema()
    )


@app.get(
    "/api/v1/pipeline/presets",
    response_model=List[PipelinePreset],
    tags=["Pipeline"],
)
def list_pipeline_presets() -> List[PipelinePreset]:
    """Liste les presets intégrés au moteur."""
    return [
        PipelinePreset(**build_default_preset())
    ]


@app.post(
    "/api/v1/pipeline/presets/validate",
    response_model=PipelinePresetValidationResponse,
    tags=["Pipeline"],
)
def validate_preset(
    request: PipelinePresetValidationRequest,
) -> PipelinePresetValidationResponse:
    """Valide et normalise un preset JSON importé."""
    normalized, errors = validate_pipeline_preset(
        request.preset
    )

    return PipelinePresetValidationResponse(
        valid=not errors,
        preset=(
            PipelinePreset(**normalized)
            if normalized is not None
            else None
        ),
        errors=errors,
    )


@app.post(
    "/api/v1/pipeline/configuration/validate",
    response_model=ConfigurationValidationResponse,
    tags=["Pipeline"],
)
def validate_configuration(
    request: ConfigurationValidationRequest,
) -> ConfigurationValidationResponse:
    """Valide et complète une configuration de pipeline."""
    normalized, errors = validate_pipeline_configuration(
        request.configuration
    )

    return ConfigurationValidationResponse(
        valid=not errors,
        configuration=normalized,
        errors=errors,
    )


@app.get(
    "/api/v1/steps",
    response_model=List[str],
    tags=["Pipeline"],
)
def list_steps() -> List[str]:
    """Liste les étapes disponibles dans leur ordre canonique."""
    return list(PIPELINE_STEPS)


@app.get(
    "/api/v1/jobs",
    response_model=List[JobResponse],
    tags=["Jobs"],
)
def list_pipeline_jobs() -> List[JobResponse]:
    """Liste les jobs persistants du plus récent au plus ancien."""
    return [
        JobResponse(**job)
        for job in list_jobs()
    ]

@app.get(
    "/api/v1/jobs/{job_id}/logs",
    response_model=JobLogResponse,
    tags=["Journaux"],
)
def get_job_logs(
    job_id: str,
    offset: int = 0,
    mode: str = "diagnostic",
) -> JobLogResponse:
    """Retourne une portion du journal UTF-8 d'un job."""

    try:
        result = read_job_log(
            job_id,
            offset=offset,
            max_bytes=65536,
            mode=mode,
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    return JobLogResponse(**result)

@app.post(
    "/api/v1/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Jobs"],
)
def create_pipeline_job(
    request: JobCreateRequest,
) -> JobResponse:
    """Crée un job sans encore lancer la pipeline."""
    try:
        selected_steps = normalize_steps(request.steps)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    parameters = dict(request.parameters)

    submitted_configuration = parameters.get(
        "pipeline_configuration",
        {},
    )

    normalized_configuration, configuration_errors = (
        validate_pipeline_configuration(
            submitted_configuration
        )
    )

    if configuration_errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": (
                    "La configuration de la pipeline "
                    "est invalide."
                ),
                "errors": configuration_errors,
            },
        )

    parameters["pipeline_configuration"] = (
        normalized_configuration
    )

    job = create_job(
        steps=selected_steps,
        parameters=parameters,
    )

    return JobResponse(**job)


UPLOAD_DESTINATIONS = {
    "samples": {
        "directory": "data/input/samples",
        "extensions": {".parquet"},
    },
    "blanks": {
        "directory": "data/input/blanks",
        "extensions": {".parquet"},
    },
    "calibration": {
        "directory": "data/input/calibration",
        "extensions": {".csv"},
    },
    "databases": {
        "directory": "data/input/databases",
        "extensions": {".h5", ".hdf5"},
    },
}

DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024


@app.post(
    "/api/v1/jobs/{job_id}/files",
    response_model=FileUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Fichiers"],
)
async def upload_job_file(
    job_id: str,
    destination: str = Form(...),
    uploaded_file: UploadFile = File(...),
) -> FileUploadResponse:
    """Dépose un fichier d'entrée dans l'espace isolé du job."""
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    if job["status"] not in {"created", "error"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Les fichiers ne peuvent être modifiés que pour "
                "un job créé ou en erreur."
            ),
        )

    destination_config = UPLOAD_DESTINATIONS.get(
        destination
    )

    if destination_config is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Destination inconnue. Valeurs autorisées : "
                + ", ".join(UPLOAD_DESTINATIONS)
            ),
        )

    raw_filename = uploaded_file.filename or ""
    safe_filename = Path(raw_filename).name

    if (
        not safe_filename
        or safe_filename in {".", ".."}
        or safe_filename != raw_filename
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nom de fichier invalide.",
        )

    extension = Path(safe_filename).suffix.lower()
    allowed_extensions = destination_config[
        "extensions"
    ]

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Extension {extension or '(absente)'} interdite "
                f"pour {destination}. Extensions autorisées : "
                + ", ".join(sorted(allowed_extensions))
            ),
        )

    max_upload_bytes = int(
        os.environ.get(
            "PIPELINE_MAX_UPLOAD_BYTES",
            DEFAULT_MAX_UPLOAD_BYTES,
        )
    )

    job_dir = get_job_dir(job_id)
    destination_dir = (
        job_dir / destination_config["directory"]
    )
    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_file = destination_dir / safe_filename
    temporary_file = destination_dir / (
        safe_filename + ".uploading"
    )

    size_bytes = 0
    chunk_size = 1024 * 1024

    try:
        with temporary_file.open("wb") as output:
            while True:
                chunk = await uploaded_file.read(
                    chunk_size
                )

                if not chunk:
                    break

                size_bytes += len(chunk)

                if size_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            "Fichier trop volumineux. "
                            f"Limite : {max_upload_bytes} octets."
                        ),
                    )

                output.write(chunk)

        temporary_file.replace(target_file)

    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    finally:
        await uploaded_file.close()

    relative_path = str(
        target_file.relative_to(job_dir)
    )

    return FileUploadResponse(
        job_id=job_id,
        destination=destination,
        filename=safe_filename,
        size_bytes=size_bytes,
        relative_path=relative_path,
    )


def execute_job_in_background(job_id: str) -> None:
    """Exécute un job et conserve l'erreur dans son état persistant."""
    try:
        run_job(
            job_id,
            run_pipeline,
        )
    except Exception:
        # run_job a déjà persisté le statut et le détail de l'erreur.
        return


@app.post(
    "/api/v1/jobs/{job_id}/run",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Jobs"],
)
def start_pipeline_job(
    job_id: str,
    background_tasks: BackgroundTasks,
) -> JobResponse:
    """Planifie l'exécution d'un job existant."""
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    if job["status"] == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Le job {job_id} est déjà en cours.",
        )

    if job["status"] == "success":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Le job {job_id} est déjà terminé.",
        )

    background_tasks.add_task(
        execute_job_in_background,
        job_id,
    )

    return JobResponse(**job)


@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobResponse,
    tags=["Jobs"],
)
def get_pipeline_job(job_id: str) -> JobResponse:
    """Consulte l'état persistant d'un job."""
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    return JobResponse(**job)


class JobDeletionResponse(BaseModel):
    """Résultat de la suppression définitive d’un job."""

    job_id: str
    deleted: bool
    deleted_size_bytes: int


@app.delete(
    "/api/v1/jobs/{job_id}",
    response_model=JobDeletionResponse,
    tags=["Jobs"],
)
def delete_pipeline_job(
    job_id: str,
) -> JobDeletionResponse:
    """Supprime définitivement un job non actif."""
    try:
        result = delete_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    return JobDeletionResponse(**result)


class JobFileResponse(BaseModel):
    """Métadonnées d'un fichier appartenant à un job."""

    relative_path: str
    size_bytes: int
    category: str


def classify_job_file(relative_path: Path) -> str:
    """Classe un fichier du job selon son emplacement."""
    path_text = relative_path.as_posix()

    if path_text.startswith("data/input/"):
        return "input"

    if path_text.startswith("data/intermediate/"):
        return "intermediate"

    if path_text.startswith("data/output/"):
        return "output"

    if path_text.startswith("logs/"):
        return "log"

    if path_text.startswith("state/"):
        return "state"

    return "metadata"


@app.get(
    "/api/v1/jobs/{job_id}/tables/{result_id}/export.csv",
    response_class=StreamingResponse,
    tags=["Résultats"],
)
def export_job_table_csv(
    job_id: str,
    result_id: str,
    columns: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_direction: Optional[str] = None,
    filters: Optional[str] = None,
    filename: Optional[str] = None,
) -> StreamingResponse:
    """Exporte une vue filtrée et triée au format CSV."""
    try:
        job = read_job(job_id)

        selected_columns = (
            [
                value.strip()
                for value in columns.split(",")
                if value.strip()
            ]
            if columns
            else None
        )

        selected_filters = None

        if filters:
            try:
                decoded_filters = json.loads(filters)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Le paramètre filters doit être "
                    "un tableau JSON valide."
                ) from error

            if not isinstance(decoded_filters, list):
                raise ValueError(
                    "Le paramètre filters doit contenir "
                    "un tableau JSON."
                )

            if len(decoded_filters) > 20:
                raise ValueError(
                    "Un maximum de 20 filtres est autorisé."
                )

            selected_filters = decoded_filters

        job_dir = Path(job["working_dir"])

        table_path = resolve_table_result(
            job_id=job_id,
            job_dir=job_dir,
            result_id=result_id,
        )

        if table_path.suffix.lower() != ".parquet":
            raise ValueError(
                "L’export de vue filtrée est actuellement "
                "réservé aux tables Parquet."
            )

        stream = stream_parquet_csv(
            path=table_path,
            columns=selected_columns,
            sort_by=sort_by,
            sort_direction=sort_direction,
            filters=selected_filters,
        )

        requested_filename = (
            filename.strip()
            if filename
            else f"{result_id}-filtered.csv"
        )

        safe_filename = "".join(
            character
            if character.isalnum()
            or character in {"-", "_", "."}
            else "-"
            for character in requested_filename
        ).strip(".-")

        if not safe_filename:
            safe_filename = (
                f"{result_id}-filtered.csv"
            )

        if not safe_filename.lower().endswith(".csv"):
            safe_filename += ".csv"

        return StreamingResponse(
            stream,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": (
                    'attachment; filename="'
                    f'{safe_filename}"'
                ),
            },
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error


@app.get(
    "/api/v1/jobs/{job_id}/tables/{result_id}/preview",
    response_model=TablePreviewResponse,
    tags=["Résultats"],
)
def preview_job_table(
    job_id: str,
    result_id: str,
    offset: int = 0,
    limit: int = DEFAULT_LIMIT,
    columns: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_direction: Optional[str] = None,
    filters: Optional[str] = None,
) -> TablePreviewResponse:
    """Retourne une page d’une table scientifique."""
    try:
        job = read_job(job_id)

        selected_columns = (
            [
                value.strip()
                for value in columns.split(",")
                if value.strip()
            ]
            if columns
            else None
        )

        selected_filters = None

        if filters:
            try:
                decoded_filters = json.loads(filters)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Le paramètre filters doit être "
                    "un tableau JSON valide."
                ) from error

            if not isinstance(decoded_filters, list):
                raise ValueError(
                    "Le paramètre filters doit contenir "
                    "un tableau JSON."
                )

            if len(decoded_filters) > 20:
                raise ValueError(
                    "Un maximum de 20 filtres est autorisé."
                )

            selected_filters = decoded_filters

        preview = preview_table(
            job_id=job_id,
            job_dir=Path(job["working_dir"]),
            result_id=result_id,
            offset=offset,
            limit=limit,
            columns=selected_columns,
            sort_by=sort_by,
            sort_direction=sort_direction,
            filters=selected_filters,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    return TablePreviewResponse(**preview)


@app.get(
    "/api/v1/jobs/{job_id}/results/sample-jaccard",
    response_model=SampleJaccardResponse,
    tags=["Résultats"],
)
def get_job_sample_jaccard(
    job_id: str,
    confidence_levels: Optional[str] = None,
    samples: Optional[str] = None,
) -> SampleJaccardResponse:
    """
    Calcule la similarité moléculaire entre échantillons.

    Les listes sont transmises sous forme de valeurs séparées
    par des virgules. Les niveaux 1, 2 et 3 sont utilisés par
    défaut.
    """
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    selected_levels = DEFAULT_CONFIDENCE_LEVELS

    if confidence_levels:
        try:
            selected_levels = [
                int(value.strip())
                for value in confidence_levels.split(",")
                if value.strip()
            ]
        except ValueError as error:
            raise HTTPException(
                status_code=(
                    status.HTTP_422_UNPROCESSABLE_ENTITY
                ),
                detail=(
                    "confidence_levels doit contenir "
                    "des entiers séparés par des virgules."
                ),
            ) from error

    selected_samples = (
        [
            value.strip()
            for value in samples.split(",")
            if value.strip()
        ]
        if samples
        else None
    )

    features_file = (
        Path(job["working_dir"])
        / "data"
        / "output"
        / "feature_matrix"
        / "features_complete.parquet"
    )

    try:
        result = build_sample_jaccard_matrix(
            features_file,
            confidence_levels=selected_levels,
            selected_samples=selected_samples,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Impossible de calculer la similarité "
                f"de Jaccard : {error}"
            ),
        ) from error

    return SampleJaccardResponse(**result)


@app.get(
    "/api/v1/jobs/{job_id}/results/sample-scatter",
    response_model=SampleScatterResponse,
    tags=["Résultats"],
)
def get_job_sample_scatter(
    job_id: str,
    sample_name: str,
    max_points: int = DEFAULT_MAX_POINTS,
) -> SampleScatterResponse:
    """
    Retourne les features d’un échantillon pour les
    graphiques m/z et temps de rétention.
    """
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    features_file = (
        Path(job["working_dir"])
        / "data"
        / "output"
        / "feature_matrix"
        / "features_complete.parquet"
    )

    try:
        scatter = build_sample_scatter(
            features_file,
            sample_name=sample_name,
            max_points=max_points,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Impossible de préparer les graphiques "
                f"de l’échantillon : {error}"
            ),
        ) from error

    return SampleScatterResponse(**scatter)


@app.get(
    "/api/v1/jobs/{job_id}/results/summary",
    response_model=IdentificationSummaryResponse,
    tags=["Résultats"],
)
def get_job_result_summary(
    job_id: str,
) -> IdentificationSummaryResponse:
    """Retourne la synthèse scientifique d’un job."""
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    features_file = (
        Path(job["working_dir"])
        / "data"
        / "output"
        / "feature_matrix"
        / "features_complete.parquet"
    )

    try:
        summary = summarize_identified_features(
            features_file
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Impossible de calculer la synthèse "
                f"scientifique : {error}"
            ),
        ) from error

    return IdentificationSummaryResponse(**summary)


@app.get(
    "/api/v1/jobs/{job_id}/results",
    response_model=JobResultManifest,
    tags=["Résultats"],
)
def get_job_results(
    job_id: str,
) -> JobResultManifest:
    """Retourne le manifeste scientifique des résultats."""
    try:
        job = read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    manifest = build_result_manifest(
        job_id,
        Path(job["working_dir"]),
    )

    return JobResultManifest(**manifest)


@app.get(
    "/api/v1/jobs/{job_id}/files",
    response_model=List[JobFileResponse],
    tags=["Fichiers"],
)
def list_job_files(
    job_id: str,
) -> List[JobFileResponse]:
    """Listedans l'espace isolé du job."""
    try:
        read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    job_dir = get_job_dir(job_id)
    files = []

    for path in sorted(job_dir.rglob("*")):
        if not path.is_file():
            continue

        if path.name.endswith(".uploading"):
            continue

        relative_path = path.relative_to(job_dir)

        files.append(
            JobFileResponse(
                relative_path=relative_path.as_posix(),
                size_bytes=path.stat().st_size,
                category=classify_job_file(
                    relative_path
                ),
            )
        )

    return files

def resolve_job_file(
    job_id: str,
    relative_path: str,
) -> Path:
    """Résout un fichier du job sans autoriser de sortie du dossier."""
    try:
        read_job(job_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    requested_path = Path(relative_path)

    if (
        requested_path.is_absolute()
        or not requested_path.parts
        or any(
            part in {"", ".", ".."}
            for part in requested_path.parts
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chemin de fichier invalide.",
        )

    job_dir = get_job_dir(job_id).resolve()
    target_file = (job_dir / requested_path).resolve()

    try:
        target_file.relative_to(job_dir)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Le chemin demandé sort du dossier du job.",
        ) from error

    if (
        not target_file.exists()
        or not target_file.is_file()
        or target_file.name.endswith(".uploading")
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Fichier introuvable dans le job : "
                f"{relative_path}"
            ),
        )

    return target_file


@app.get(
    "/api/v1/jobs/{job_id}/files/{relative_path:path}",
    response_class=FileResponse,
    tags=["Fichiers"],
)
def download_job_file(
    job_id: str,
    relative_path: str,
) -> FileResponse:
    """Télécharge un fichier appartenant au job."""
    target_file = resolve_job_file(
        job_id,
        relative_path,
    )

    return FileResponse(
        path=target_file,
        filename=target_file.name,
        media_type="application/octet-stream",
    )


@app.middleware("http")
async def require_local_api_token(
    request: Request,
    call_next,
):
    """
    Protège les routes /api/v1 lorsque PIPELINE_API_TOKEN est défini.

    /health reste public afin que l'application Tauri puisse vérifier
    que le backend local est démarré.
    """
    expected_token = os.environ.get(
        "PIPELINE_API_TOKEN",
        "",
    )

    if (
        expected_token
        and request.url.path.startswith("/api/v1/")
    ):
        authorization = request.headers.get(
            "Authorization",
            "",
        )

        scheme, separator, provided_token = (
            authorization.partition(" ")
        )

        valid_token = (
            separator == " "
            and scheme.lower() == "bearer"
            and bool(provided_token)
            and secrets.compare_digest(
                provided_token,
                expected_token,
            )
        )

        if not valid_token:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "detail": (
                        "Jeton d'authentification local "
                        "absent ou invalide."
                    )
                },
                headers={
                    "WWW-Authenticate": "Bearer",
                },
            )

    return await call_next(request)

TAURI_ALLOWED_ORIGINS = [
    # Serveur Vite utilisé par `tauri dev`.
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    # Origines possibles du protocole Tauri en production.
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=TAURI_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Accept",
        "Authorization",
        "Content-Type",
    ],
)
