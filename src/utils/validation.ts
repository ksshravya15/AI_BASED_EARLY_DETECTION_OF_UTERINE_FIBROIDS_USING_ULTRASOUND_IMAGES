import type { AnalysisRecord } from '../types/fibrolens';

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ALLOWED_IMAGE_MIME_TYPES = new Set(['image/jpeg', 'image/jpg', 'image/png']);
export const ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png'];

export const RESEARCH_DISCLAIMER =
  'FibroLens AI is an academic research prototype, not a clinically validated diagnostic system. Predictions and Grad-CAM heatmaps are for research and educational purposes only and must not replace assessment by a qualified healthcare professional.';

export const GRADCAM_BOUNDARY_NOTE =
  'Grad-CAM highlights regions influencing the model output and does not confirm exact lesion boundaries.';

export function clampComparisonPercent(value: number): number {
  if (!Number.isFinite(value)) return 50;
  return Math.min(100, Math.max(0, Math.round(value)));
}

export interface FileValidationInput {
  name: string;
  type: string;
  size: number;
}

export interface FileValidationResult {
  valid: boolean;
  error: string | null;
}

export function validateUltrasoundFile(file: FileValidationInput): FileValidationResult {
  const lowerName = (file.name || '').toLowerCase();
  const hasAllowedExt = ALLOWED_IMAGE_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const hasAllowedMime = file.type ? ALLOWED_IMAGE_MIME_TYPES.has(file.type.toLowerCase()) : true;

  if (!hasAllowedExt || !hasAllowedMime) {
    return {
      valid: false,
      error: 'Unsupported format. Please select a JPG, JPEG, or PNG ultrasound image.',
    };
  }

  if (file.size <= 0) {
    return {
      valid: false,
      error: 'The selected file is empty. Please choose a valid ultrasound image.',
    };
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return {
      valid: false,
      error: 'File exceeds the 10 MB limit. Please upload a smaller JPG or PNG image.',
    };
  }

  return { valid: true, error: null };
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return new Intl.DateTimeFormat('en-US', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

export function formatCurrentDate(date: Date = new Date()): string {
  return new Intl.DateTimeFormat('en-US', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
  }).format(date);
}

export function formatModelScore(score: number | null | undefined): string {
  if (score === null || score === undefined || Number.isNaN(score)) return '—';
  return score.toFixed(4);
}

export function buildAnalysisSummaryText(record: AnalysisRecord): string {
  return [
    'FIBROLENS AI — ACADEMIC RESEARCH ANALYSIS SUMMARY',
    '================================================',
    `Analysis ID: #${record.id}`,
    `Filename: ${record.filename}`,
    `Timestamp: ${formatTimestamp(record.created_at)}`,
    `Suitability Gate: ${record.suitable ? 'Suitable (Passed)' : 'Unsuitable (Rejected)'}`,
    `Prediction Label: ${record.classification || 'N/A'}`,
    `Raw Model Output Score: ${formatModelScore(record.model_score)} (uncalibrated model output, not a clinical probability)`,
    `Suitability Model: ${record.suitability_model_version || 'Ultrasound_Suitability_Checker.keras'}`,
    `Hybrid Classifier: ${record.hybrid_model_version || 'Hybrid_UNet_Swin_Final.keras'}`,
    `Grad-CAM Layer: ${record.gradcam_layer_name || (record.gradcam_available ? 'U-Net Conv2D' : 'Not available')}`,
    '',
    'Explanation:',
    record.explanation,
    '',
    'Research Disclaimer:',
    RESEARCH_DISCLAIMER,
    '',
  ].join('\n');
}
