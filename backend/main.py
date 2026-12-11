"""FastAPI entry point for FibroLens AI backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from config import settings
from database import get_db, init_db
from model_service import model_service
from models import (
    create_analysis,
    delete_analysis_by_id,
    get_analysis_by_id,
    get_dashboard_stats,
    list_analyses,
)
from performance import get_performance_payload, resolve_evaluation_graph_path
from robustness_testing import run_robustness_suite
from schemas import (
    AnalysisRecord,
    AnalyzeResponse,
    DashboardStatsResponse,
    HealthResponse,
    HistoryListResponse,
    InferenceResultResponse,
    PerformanceResponse,
    RobustnessResponse,
)

RESEARCH_DISCLAIMER = (
    "FibroLens AI is an academic research prototype, not a clinically validated diagnostic "
    "system. Results and Grad-CAM heatmaps are for research and educational purposes only "
    "and must not replace assessment by a qualified healthcare professional."
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    model_service.load_models()
    yield


app = FastAPI(
    title="FibroLens AI Backend",
    description="Hybrid U-Net + Swin-Inspired Deep Learning with Explainable AI API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(**model_service.health_payload())


@app.get("/api/dashboard/stats", response_model=DashboardStatsResponse)
def dashboard_stats() -> DashboardStatsResponse:
    with get_db() as conn:
        stats = get_dashboard_stats(conn)
    return DashboardStatsResponse(**stats)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_ultrasound(
    file: UploadFile = File(...),
    mm_per_pixel: float | None = Form(default=None),
) -> AnalyzeResponse:
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the backend. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    if mm_per_pixel is not None and mm_per_pixel <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mm_per_pixel calibration factor must be greater than 0.",
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = model_service.analyze_image(
            file_bytes, filename, mm_per_pixel=mm_per_pixel
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed safely: {exc}",
        ) from exc

    with get_db() as conn:
        record = create_analysis(
            conn,
            filename=filename,
            image_thumbnail=result["image_thumbnail"],
            suitable=result["suitable"],
            suitability_score=result["suitability_score"],
            classification=result["classification"],
            model_score=result["model_score"],
            gradcam_heatmap=result["gradcam_heatmap"],
            gradcam_overlay=result["gradcam_overlay"],
            gradcam_layer_name=result["gradcam_layer_name"],
            gradcam_available=result["gradcam_available"],
            gradcam_error=result["gradcam_error"],
            instance_segmentation=result["instance_segmentation"],
            explanation=result["explanation"],
            suitability_model_version=result["suitability_model_version"],
            hybrid_model_version=result["hybrid_model_version"],
        )

    return AnalyzeResponse(
        suitable=result["suitable"],
        message=result["message"],
        suitability_score=result["suitability_score"],
        classification=result["classification"],
        model_score=result["model_score"],
        gradcam_heatmap=result["gradcam_heatmap"],
        gradcam_overlay=result["gradcam_overlay"],
        gradcam_layer_name=result["gradcam_layer_name"],
        gradcam_available=result["gradcam_available"],
        gradcam_error=result["gradcam_error"],
        instance_segmentation=result["instance_segmentation"],
        explanation=result["explanation"],
        disclaimer=RESEARCH_DISCLAIMER,
        analysis=AnalysisRecord(**record),
    )


@app.post("/api/infer", response_model=InferenceResultResponse)
async def infer_ultrasound(
    file: UploadFile = File(...),
    mm_per_pixel: float | None = Form(default=None),
) -> InferenceResultResponse:
    """Stateless inference + Grad-CAM endpoint invoked by the Node.js Express API gateway."""
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the Python AI service. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    if mm_per_pixel is not None and mm_per_pixel <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mm_per_pixel calibration factor must be greater than 0.",
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = model_service.analyze_image(
            file_bytes, filename, mm_per_pixel=mm_per_pixel
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed safely: {exc}",
        ) from exc

    return InferenceResultResponse(
        suitable=result["suitable"],
        message=result["message"],
        suitability_score=result["suitability_score"],
        classification=result["classification"],
        model_score=result["model_score"],
        gradcam_heatmap=result["gradcam_heatmap"],
        gradcam_overlay=result["gradcam_overlay"],
        gradcam_layer_name=result["gradcam_layer_name"],
        gradcam_available=result["gradcam_available"],
        gradcam_error=result["gradcam_error"],
        instance_segmentation=result["instance_segmentation"],
        explanation=result["explanation"],
        disclaimer=RESEARCH_DISCLAIMER,
        image_thumbnail=result["image_thumbnail"],
        suitability_model_version=result["suitability_model_version"],
        hybrid_model_version=result["hybrid_model_version"],
    )


@app.get("/api/history", response_model=HistoryListResponse)
def get_history() -> HistoryListResponse:
    with get_db() as conn:
        items = list_analyses(conn)
    return HistoryListResponse(
        total=len(items),
        items=[AnalysisRecord(**item) for item in items],
    )


@app.get("/api/history/{analysis_id}", response_model=AnalysisRecord)
def get_history_item(analysis_id: int) -> AnalysisRecord:
    with get_db() as conn:
        record = get_analysis_by_id(conn, analysis_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found.",
        )
    return AnalysisRecord(**record)


@app.delete("/api/history/{analysis_id}")
def delete_history_item(analysis_id: int) -> dict[str, str]:
    with get_db() as conn:
        deleted = delete_analysis_by_id(conn, analysis_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found.",
        )
    return {"message": "Analysis record deleted."}


@app.get("/api/model/performance", response_model=PerformanceResponse)
def model_performance() -> PerformanceResponse:
    return PerformanceResponse(**get_performance_payload())


@app.get("/api/model/performance/image/{filename}")
def model_performance_image(filename: str) -> FileResponse:
    resolved = resolve_evaluation_graph_path(filename)
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation graph file not found.",
        )
    return FileResponse(resolved, media_type="image/png")


@app.post("/api/analyze/robustness", response_model=RobustnessResponse)
async def analyze_robustness(file: UploadFile = File(...)) -> RobustnessResponse:
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the backend. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = run_robustness_suite(model_service, file_bytes, filename)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Robustness testing failed safely: {exc}",
        ) from exc

    return RobustnessResponse(
        suitable=result["suitable"],
        message=result["message"],
        suitability_score=result["suitability_score"],
        baseline=result["baseline"],
        perturbations=result["perturbations"],
        summary=result["summary"],
        note=result["note"],
        disclaimer=RESEARCH_DISCLAIMER,
    )
