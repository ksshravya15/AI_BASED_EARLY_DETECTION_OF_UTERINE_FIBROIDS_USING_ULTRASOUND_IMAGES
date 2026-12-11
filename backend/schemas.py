"""Pydantic schemas for FibroLens AI FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class Centroid(BaseModel):
    x: float
    y: float


class RegionMorphology(BaseModel):
    perimeter_px: float
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    eccentricity: float
    circularity: float
    solidity: float
    mean_intensity: float | None = None
    std_intensity: float | None = None
    mean_activation: float | None = None
    peak_activation: float | None = None
    shape_descriptor: str
    calibrated: bool = False
    mm_per_pixel: float | None = None
    area_mm2: float | None = None
    perimeter_mm: float | None = None
    major_axis_mm: float | None = None
    minor_axis_mm: float | None = None


class InstanceRegion(BaseModel):
    region_id: int
    area_px: int
    area_ratio: float
    centroid: Centroid
    bounding_box: BoundingBox
    binary_mask: str
    morphology: RegionMorphology | None = None


class InstanceSegmentationResult(BaseModel):
    available: bool = False
    total_regions: int = 0
    min_area_px: int = 80
    activation_threshold: float = 0.5
    mm_per_pixel: float | None = None
    image_width: int | None = None
    image_height: int | None = None
    combined_overlay: str | None = None
    binary_mask: str | None = None
    regions: list[InstanceRegion] = Field(default_factory=list)
    note: str | None = None
    error: str | None = None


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
    instance_segmentation: InstanceSegmentationResult | None = None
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
    instance_segmentation: InstanceSegmentationResult | None = None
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
    instance_segmentation: InstanceSegmentationResult | None = None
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


class RobustnessBaseline(BaseModel):
    model_score: float
    classification: str
    region_count: int
    overlay: str | None = None


class RobustnessPerturbationItem(BaseModel):
    key: str
    label: str
    model_score: float
    score_delta: float
    classification: str
    classification_consistent: bool
    region_count: int
    region_count_delta: int
    mask_dice: float
    mask_iou: float
    overlay: str | None = None


class RobustnessSummary(BaseModel):
    total_perturbations: int
    classification_consistency_rate: float
    mean_abs_score_delta: float
    mean_mask_dice: float
    mean_mask_iou: float
    stability_grade: str


class RobustnessResponse(BaseModel):
    suitable: bool
    message: str
    suitability_score: float | None = None
    baseline: RobustnessBaseline | None = None
    perturbations: list[RobustnessPerturbationItem] = Field(default_factory=list)
    summary: RobustnessSummary | None = None
    note: str | None = None
    disclaimer: str
