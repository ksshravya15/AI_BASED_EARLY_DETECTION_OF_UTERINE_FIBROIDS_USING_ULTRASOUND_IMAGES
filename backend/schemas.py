"""Pydantic schemas for FibroLens AI FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel


class AnalysisRecord(BaseModel):
    id: int
    filename: str
    image_thumbnail: str | None = None
    suitable: bool
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    explanation: str
    suitability_model_version: str | None = None
    hybrid_model_version: str | None = None
    created_at: str


class AnalyzeResponse(BaseModel):
    suitable: bool
    message: str
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    explanation: str
    disclaimer: str
    analysis: AnalysisRecord | None = None


class InferenceResultResponse(BaseModel):
    suitable: bool
    message: str
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    explanation: str
    disclaimer: str
    image_thumbnail: str | None = None
    suitability_model_version: str | None = None
    hybrid_model_version: str | None = None


class HistoryListResponse(BaseModel):
    total: int
    items: list[AnalysisRecord]


class DashboardStatsResponse(BaseModel):
    total_analyses: int
    suitable_count: int
    unsuitable_count: int
    fibroid_count: int
    non_fibroid_count: int
    recent_analyses: list[AnalysisRecord]
    latest_gradcam: AnalysisRecord | None = None


class HealthResponse(BaseModel):
    status: str
    backend: str
    models_loaded: bool
    suitability_model_loaded: bool
    hybrid_model_loaded: bool
    suitability_model_path: str
    hybrid_model_path: str
    suitability_input_shape: list[int | None] | None = None
    hybrid_input_shape: list[int | None] | None = None
    suitability_preprocess_mode: str | None = None
    hybrid_preprocess_mode: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_ready: bool = False
    error: str | None = None


class EvaluationGraphInfo(BaseModel):
    key: str
    title: str
    filename: str
    available: bool
    url: str | None = None


class PerformanceResponse(BaseModel):
    hybrid: dict
    suitability: dict
    graphs: list[EvaluationGraphInfo]
