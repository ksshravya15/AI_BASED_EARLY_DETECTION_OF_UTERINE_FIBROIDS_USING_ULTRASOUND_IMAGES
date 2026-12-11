import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileImage,
  Layers,
  Upload,
} from 'lucide-react';
import type { AnalysisRecord, AppPage } from '../types/fibrolens';
import {
  buildAnalysisSummaryText,
  formatModelScore,
  formatTimestamp,
  GRADCAM_BOUNDARY_NOTE,
} from '../utils/validation';
import { GradCamComparisonSlider } from './GradCamComparisonSlider';
import { ResearchDisclaimer } from './ResearchDisclaimer';

interface ResultsPageProps {
  record: AnalysisRecord;
  previewUrl: string | null;
  onNavigate: (page: AppPage) => void;
}

export function ResultsPage({ record, previewUrl, onNavigate }: ResultsPageProps) {
  const originalImage = previewUrl || record.image_thumbnail;
  const isFibroid = record.classification === 'Fibroid';

  const handleDownloadSummary = () => {
    const content = buildAnalysisSummaryText(record);
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `fibrolens-analysis-${record.id}.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <div className="care-card flex flex-col justify-between gap-4 p-6 lg:flex-row lg:items-center">
        <div>
          <p className="font-mono text-xs text-charcoal-500">
            Analysis #{record.id} · {record.filename} · {formatTimestamp(record.created_at)}
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <CheckCircle2
              className={`h-6 w-6 shrink-0 ${isFibroid ? 'text-burgundy-700' : 'text-sage-600'}`}
              aria-hidden="true"
            />
            <h2 className="font-serif text-2xl font-semibold text-charcoal-900 sm:text-3xl">
              {record.classification || 'Unsuitable Scan'}
            </h2>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleDownloadSummary}
            className="btn-blush text-xs py-2.5 px-4"
          >
            <Download className="h-4 w-4" aria-hidden="true" />
            <span>Download Result Summary</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('new-analysis')}
            className="btn-burgundy text-xs py-2.5 px-4"
          >
            <Upload className="h-4 w-4" aria-hidden="true" />
            <span>Analyze Another Image</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('overview')}
            className="btn-ivory text-xs py-2.5 px-4"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            <span>Overview</span>
          </button>
        </div>
      </div>

      {/* Summary Strip */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div
          className={`care-card p-5 ${
            isFibroid ? 'border-blush-200 bg-blush-50' : 'border-sage-200 bg-sage-50'
          }`}
        >
          <p className="text-xs font-medium text-charcoal-600">Prediction Label</p>
          <p className="mt-1.5 font-serif text-2xl font-semibold text-charcoal-900">
            {record.classification || 'Rejected'}
          </p>
          <p className="mt-1 text-xs text-charcoal-600">
            Suitability Gate: {record.suitable ? 'Passed' : 'Unsuitable'}
          </p>
        </div>

        <div className="care-card p-5 bg-ivory-50">
          <p className="text-xs font-medium text-charcoal-600">Model Output Score</p>
          <p className="mt-1.5 font-mono text-2xl font-bold text-charcoal-900 tabular-nums">
            {formatModelScore(record.model_score)}
          </p>
          <p className="mt-1 text-xs text-charcoal-500">
            Raw network output score (not a calibrated clinical probability)
          </p>
        </div>

        <div className="care-card p-5 border-lavender-200 bg-lavender-50">
          <p className="text-xs font-medium text-lavender-600">Grad-CAM Target Layer</p>
          <p className="mt-1.5 truncate font-mono text-sm font-semibold text-charcoal-900">
            {record.gradcam_layer_name || (record.gradcam_available ? 'U-Net Conv2D' : 'Unavailable')}
          </p>
          <p className="mt-1 text-xs text-charcoal-600">Computed via TensorFlow GradientTape</p>
        </div>
      </div>

      {/* Interactive Comparison Slider + 3-Panel Visual Gallery */}
      <section className="care-card p-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-ivory-200 pb-4">
          <div className="flex items-center gap-2.5">
            <Layers className="h-5 w-5 text-burgundy-700" aria-hidden="true" />
            <div>
              <h3 className="font-serif text-lg font-semibold text-charcoal-900">
                Grad-CAM Visual Explanation (U-Net Branch)
              </h3>
              <p className="text-xs text-charcoal-500">
                Original ultrasound scan, GradientTape heatmap, blended overlay, and interactive
                comparison slider
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 text-xs text-charcoal-600">
            <span>Low Influence</span>
            <div
              className="h-3 w-28 rounded-full border border-ivory-300"
              style={{
                background:
                  'linear-gradient(90deg, #00008B 0%, #0077FF 25%, #00E5A3 50%, #FFD500 75%, #D91E18 100%)',
              }}
              aria-label="Grad-CAM color scale from blue low influence to red high influence"
            />
            <span>High Influence</span>
          </div>
        </div>

        {!record.gradcam_available ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="overflow-hidden rounded-2xl border border-ivory-200 bg-charcoal-900 p-3 lg:col-span-5">
              {originalImage ? (
                <img
                  src={originalImage}
                  alt={`Original ultrasound ${record.filename}`}
                  className="mx-auto max-h-[280px] w-full object-contain"
                />
              ) : (
                <div className="flex h-60 items-center justify-center text-charcoal-400">
                  <FileImage className="h-8 w-8" />
                </div>
              )}
            </div>
            <div className="flex items-start gap-3 rounded-2xl border border-blush-200 bg-blush-50/70 p-5 text-charcoal-800 lg:col-span-7">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
              <div className="space-y-1.5">
                <h4 className="font-serif text-sm font-semibold text-charcoal-900">
                  Grad-CAM Heatmap Unavailable
                </h4>
                <p className="text-sm leading-relaxed text-charcoal-600">
                  {record.gradcam_error ||
                    'A suitable convolutional layer in the U-Net branch could not be accessed for GradientTape computation. No synthetic heatmap was generated.'}
                </p>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-8">
            {originalImage && record.gradcam_overlay && (
              <GradCamComparisonSlider
                originalSrc={originalImage}
                overlaySrc={record.gradcam_overlay}
                filename={record.filename}
                layerName={record.gradcam_layer_name}
              />
            )}

            <div className="grid grid-cols-1 gap-5 md:grid-cols-3 border-t border-ivory-200 pt-6">
              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  {originalImage ? (
                    <img
                      src={originalImage}
                      alt={`Original ultrasound scan ${record.filename}`}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <FileImage className="h-8 w-8 text-charcoal-400" />
                  )}
                </div>
                <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                  1. Original Ultrasound Image
                </figcaption>
              </figure>

              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  <img
                    src={record.gradcam_heatmap || ''}
                    alt={`Grad-CAM heatmap for ${record.filename}`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                  2. Grad-CAM Heatmap
                </figcaption>
              </figure>

              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  <img
                    src={record.gradcam_overlay || ''}
                    alt={`Grad-CAM overlay for ${record.filename}`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                  3. Heatmap Overlay
                </figcaption>
              </figure>
            </div>
          </div>
        )}
      </section>

      {/* Multi-Fibroid Instance Segmentation */}
      {record.suitable && record.instance_segmentation && (
        <section className="care-card p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-ivory-200 pb-4">
            <div>
              <h3 className="font-serif text-lg font-semibold text-charcoal-900">
                Multi-Fibroid Instance Segmentation (Connected Regions)
              </h3>
              <p className="text-xs text-charcoal-500">
                OpenCV connected-component analysis (min area {record.instance_segmentation.min_area_px} px, threshold{' '}
                {record.instance_segmentation.activation_threshold.toFixed(2)})
              </p>
            </div>
            <div className="rounded-xl border border-burgundy-200 bg-blush-50 px-3.5 py-2 text-xs font-semibold text-burgundy-800">
              Detected Regions: {record.instance_segmentation.total_regions}
            </div>
          </div>

          {record.instance_segmentation.total_regions === 0 ? (
            <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-4 text-sm text-charcoal-600">
              {record.instance_segmentation.error ||
                'No connected foreground regions met the minimum area threshold. No synthetic regions were generated.'}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="lg:col-span-5 space-y-3">
                <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                  <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                    <img
                      src={record.instance_segmentation.combined_overlay || ''}
                      alt={`Color-coded instance segmentation overlay for ${record.filename}`}
                      className="h-full w-full object-contain"
                    />
                  </div>
                  <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                    Color-Coded Instance Overlay ({record.instance_segmentation.total_regions}{' '}
                    {record.instance_segmentation.total_regions === 1 ? 'region' : 'regions'})
                  </figcaption>
                </figure>
              </div>

              <div className="lg:col-span-7 space-y-3">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {record.instance_segmentation.regions.map((region) => (
                    <div
                      key={region.region_id}
                      className="flex items-start gap-3 rounded-xl border border-ivory-200 bg-ivory-50 p-3.5"
                    >
                      <div className="h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-ivory-300 bg-charcoal-900">
                        <img
                          src={region.binary_mask}
                          alt={`Binary mask for region ${region.region_id}`}
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <div className="min-w-0 flex-1 space-y-1 text-xs">
                        <p className="font-semibold text-charcoal-900">
                          Region #{region.region_id}
                        </p>
                        <p className="font-mono text-charcoal-600">
                          Area: {region.area_px} px² ({(region.area_ratio * 100).toFixed(2)}%)
                        </p>
                        <p className="font-mono text-charcoal-600">
                          Centroid: ({region.centroid.x.toFixed(1)}, {region.centroid.y.toFixed(1)})
                        </p>
                        <p className="font-mono text-charcoal-600">
                          BBox: x={region.bounding_box.x}, y={region.bounding_box.y},{' '}
                          {region.bounding_box.width}×{region.bounding_box.height}
                        </p>
                        {region.morphology && (
                          <div className="mt-2 border-t border-ivory-200 pt-2 space-y-0.5 text-[11px] text-charcoal-600">
                            <p className="font-medium text-burgundy-800">
                              Shape: {region.morphology.shape_descriptor}
                            </p>
                            <p className="font-mono">
                              Axes: {region.morphology.major_axis_px.toFixed(1)} ×{' '}
                              {region.morphology.minor_axis_px.toFixed(1)} px (AR{' '}
                              {region.morphology.aspect_ratio.toFixed(2)})
                            </p>
                            <p className="font-mono">
                              Circ: {region.morphology.circularity.toFixed(2)} · Sol:{' '}
                              {region.morphology.solidity.toFixed(2)} · Ecc:{' '}
                              {region.morphology.eccentricity.toFixed(2)}
                            </p>
                            {region.morphology.mean_intensity !== null && (
                              <p className="font-mono">
                                Echogenicity: {region.morphology.mean_intensity.toFixed(1)} ±{' '}
                                {(region.morphology.std_intensity ?? 0).toFixed(1)}
                              </p>
                            )}
                            {region.morphology.peak_activation !== null && (
                              <p className="font-mono">
                                Activation: mean {(region.morphology.mean_activation ?? 0).toFixed(2)} · peak{' '}
                                {region.morphology.peak_activation.toFixed(2)}
                              </p>
                            )}
                            {region.morphology.calibrated && region.morphology.area_mm2 != null ? (
                              <p className="font-mono text-sage-800">
                                Physical ({region.morphology.mm_per_pixel} mm/px):{' '}
                                {region.morphology.area_mm2.toFixed(2)} mm² ·{' '}
                                {(region.morphology.major_axis_mm ?? 0).toFixed(2)}×
                                {(region.morphology.minor_axis_mm ?? 0).toFixed(2)} mm
                              </p>
                            ) : (
                              <p className="font-mono text-charcoal-500">
                                Calibration: Uncalibrated (px only)
                              </p>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {record.instance_segmentation.note && (
            <p className="rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs leading-relaxed text-charcoal-600">
              {record.instance_segmentation.note}
            </p>
          )}
        </section>
      )}

      {/* Explainable AI Interpretation Notes */}
      <section className="care-card p-6 space-y-4">
        <h3 className="font-serif text-lg font-semibold text-charcoal-900">
          Interpretation Summary &amp; Transparency
        </h3>
        <p className="text-sm leading-relaxed text-charcoal-600">{record.explanation}</p>
        <p className="rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs leading-relaxed text-charcoal-600">
          {GRADCAM_BOUNDARY_NOTE}
        </p>
      </section>

      <ResearchDisclaimer />
    </div>
  );
}
