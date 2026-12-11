export type AppPage =
  | 'overview'
  | 'new-analysis'
  | 'history'
  | 'performance'
  | 'explainable-ai'
  | 'robustness'
  | 'about'
  | 'results';

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Centroid {
  x: number;
  y: number;
}

export interface RegionMorphology {
  perimeter_px: number;
  major_axis_px: number;
  minor_axis_px: number;
  aspect_ratio: number;
  eccentricity: number;
  circularity: number;
  solidity: number;
  mean_intensity: number | null;
  std_intensity: number | null;
  mean_activation: number | null;
  peak_activation: number | null;
  shape_descriptor: string;
  calibrated?: boolean;
  mm_per_pixel?: number | null;
  area_mm2?: number | null;
  perimeter_mm?: number | null;
  major_axis_mm?: number | null;
  minor_axis_mm?: number | null;
}

export interface InstanceRegion {
  region_id: number;
  area_px: number;
  area_ratio: number;
  centroid: Centroid;
  bounding_box: BoundingBox;
  binary_mask: string;
  morphology?: RegionMorphology | null;
}

export interface InstanceSegmentationResult {
  available: boolean;
  total_regions: number;
  min_area_px: number;
  activation_threshold: number;
  mm_per_pixel?: number | null;
  image_width: number | null;
  image_height: number | null;
  combined_overlay: string | null;
  binary_mask: string | null;
  regions: InstanceRegion[];
  note: string | null;
  error: string | null;
}

export interface AnalysisRecord {
  id: number;
  filename: string;
  image_thumbnail: string | null;
  suitable: boolean;
  suitability_score: number | null;
  classification: 'Fibroid' | 'Non-Fibroid' | null;
  model_score: number | null;
  gradcam_heatmap: string | null;
  gradcam_overlay: string | null;
  gradcam_layer_name: string | null;
  gradcam_available: boolean;
  gradcam_error: string | null;
  instance_segmentation?: InstanceSegmentationResult | null;
  explanation: string;
  suitability_model_version: string | null;
  hybrid_model_version: string | null;
  created_at: string;
}

export interface AnalyzeResponse {
  suitable: boolean;
  message: string;
  suitability_score: number | null;
  classification: 'Fibroid' | 'Non-Fibroid' | null;
  model_score: number | null;
  gradcam_heatmap: string | null;
  gradcam_overlay: string | null;
  gradcam_layer_name: string | null;
  gradcam_available: boolean;
  gradcam_error: string | null;
  instance_segmentation?: InstanceSegmentationResult | null;
  explanation: string;
  disclaimer: string;
  analysis: AnalysisRecord | null;
}

export interface HistoryListResponse {
  total: number;
  items: AnalysisRecord[];
}

export interface DashboardStats {
  total_analyses: number;
  suitable_count: number;
  unsuitable_count: number;
  fibroid_count: number;
  non_fibroid_count: number;
  recent_analyses: AnalysisRecord[];
  latest_gradcam: AnalysisRecord | null;
}

export interface HealthStatus {
  status: string;
  backend: string;
  fastapi_connected?: boolean;
  models_loaded: boolean;
  suitability_model_loaded: boolean;
  hybrid_model_loaded: boolean;
  suitability_model_file_present?: boolean;
  hybrid_model_file_present?: boolean;
  suitability_model_path: string;
  hybrid_model_path: string;
  suitability_input_shape: Array<number | null> | null;
  hybrid_input_shape: Array<number | null> | null;
  suitability_preprocess_mode: string | null;
  hybrid_preprocess_mode: string | null;
  gradcam_layer_name: string | null;
  gradcam_ready: boolean;
  error: string | null;
}

export interface ClassificationReportRow {
  label: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface EvaluationGraphInfo {
  key: string;
  title: string;
  filename: string;
  available: boolean;
  url: string | null;
}

export interface PerformanceData {
  hybrid: {
    model_name: string;
    accuracy: number;
    auc: number;
    total_test_samples: number;
    confusion_matrix: number[][];
    labels: string[];
    classification_report: ClassificationReportRow[];
    roc_summary_points: Array<{ fpr: number; tpr: number }>;
  };
  suitability: {
    model_name: string;
    test_split_accuracy: number;
    limitation_note: string;
  };
  graphs: EvaluationGraphInfo[];
}

export interface RobustnessBaseline {
  model_score: number;
  classification: string;
  region_count: number;
  overlay: string | null;
}

export interface RobustnessPerturbationItem {
  key: string;
  label: string;
  model_score: number;
  score_delta: number;
  classification: string;
  classification_consistent: boolean;
  region_count: number;
  region_count_delta: number;
  mask_dice: number;
  mask_iou: number;
  overlay: string | null;
}

export interface RobustnessSummary {
  total_perturbations: number;
  classification_consistency_rate: number;
  mean_abs_score_delta: number;
  mean_mask_dice: number;
  mean_mask_iou: number;
  stability_grade: string;
}

export interface RobustnessResponse {
  suitable: boolean;
  message: string;
  suitability_score: number | null;
  baseline: RobustnessBaseline | null;
  perturbations: RobustnessPerturbationItem[];
  summary: RobustnessSummary | null;
  note: string | null;
  disclaimer: string;
}
