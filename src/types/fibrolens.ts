export type AppPage =
  | 'overview'
  | 'new-analysis'
  | 'history'
  | 'performance'
  | 'explainable-ai'
  | 'about'
  | 'results';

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
