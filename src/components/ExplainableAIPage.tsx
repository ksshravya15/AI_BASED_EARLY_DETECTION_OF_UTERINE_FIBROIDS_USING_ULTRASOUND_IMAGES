import { ArrowRight, Layers, ScanSearch, ShieldCheck } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { AnalysisRecord, AppPage, HealthStatus } from '../types/fibrolens';
import { formatModelScore, formatTimestamp, GRADCAM_BOUNDARY_NOTE } from '../utils/validation';
import { EmptyState } from './EmptyState';
import { GradCamComparisonSlider } from './GradCamComparisonSlider';
import { ResearchDisclaimer } from './ResearchDisclaimer';

interface ExplainableAIPageProps {
  history: AnalysisRecord[];
  health: HealthStatus | null;
  onNavigate: (page: AppPage) => void;
  onViewResult: (record: AnalysisRecord) => void;
}

export function ExplainableAIPage({
  history,
  health,
  onNavigate,
  onViewResult,
}: ExplainableAIPageProps) {
  const gradcamRecords = useMemo(
    () => history.filter((item) => item.suitable && item.gradcam_available && item.gradcam_overlay),
    [history],
  );

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const activeRecord =
    gradcamRecords.find((r) => r.id === selectedId) || gradcamRecords[0] || null;

  return (
    <div className="space-y-6">
      {/* Interactive Grad-CAM Inspector */}
      <section className="care-card p-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ivory-200 pb-4">
          <div className="flex items-center gap-2.5">
            <Layers className="h-5 w-5 text-burgundy-700" aria-hidden="true" />
            <div>
              <h2 className="font-serif text-lg font-semibold text-charcoal-900">
                Interactive Grad-CAM Comparison Inspector
              </h2>
              <p className="text-xs text-charcoal-500">
                Target layer:{' '}
                <span className="font-mono text-charcoal-700">
                  {health?.gradcam_layer_name || 'Auto U-Net Conv2D'}
                </span>
              </p>
            </div>
          </div>

          {gradcamRecords.length > 0 && activeRecord && (
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="xai-record-select" className="text-xs text-charcoal-600">
                Saved Scan:
              </label>
              <select
                id="xai-record-select"
                value={activeRecord.id}
                onChange={(e) => setSelectedId(Number(e.target.value))}
                className="rounded-xl border border-ivory-200 bg-ivory-50 px-3 py-1.5 text-xs font-medium text-charcoal-900"
              >
                {gradcamRecords.map((item) => (
                  <option key={item.id} value={item.id}>
                    #{item.id} · {item.filename} ({item.classification})
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => onViewResult(activeRecord)}
                className="btn-ivory text-xs py-1.5 px-3"
              >
                <span>Open Full Result</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>

        {!activeRecord || !activeRecord.image_thumbnail || !activeRecord.gradcam_overlay ? (
          <EmptyState
            icon={ScanSearch}
            title="No Real Grad-CAM Heatmaps Stored Yet"
            description="FibroLens AI never generates synthetic or dummy heatmaps. Upload a suitable uterine ultrasound scan while the Python Keras service is running to inspect real GradientTape visualizations here."
            action={
              <button
                type="button"
                onClick={() => onNavigate('new-analysis')}
                className="btn-burgundy text-xs py-2.5 px-4"
              >
                <ScanSearch className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Run Ultrasound Analysis</span>
              </button>
            }
          />
        ) : (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-charcoal-600">
              <span>
                Record #{activeRecord.id} · {activeRecord.filename} ·{' '}
                {formatTimestamp(activeRecord.created_at)}
              </span>
              <span className="font-mono text-charcoal-900">
                {activeRecord.classification} · Score {formatModelScore(activeRecord.model_score)}
              </span>
            </div>

            <GradCamComparisonSlider
              originalSrc={activeRecord.image_thumbnail}
              overlaySrc={activeRecord.gradcam_overlay}
              filename={activeRecord.filename}
              layerName={activeRecord.gradcam_layer_name}
            />

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  <img
                    src={activeRecord.image_thumbnail}
                    alt={`Original ultrasound ${activeRecord.filename}`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <figcaption className="px-3 py-2 text-center text-xs font-medium text-charcoal-700">
                  Original Ultrasound
                </figcaption>
              </figure>
              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  <img
                    src={activeRecord.gradcam_heatmap || ''}
                    alt={`Grad-CAM heatmap ${activeRecord.filename}`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <figcaption className="px-3 py-2 text-center text-xs font-medium text-charcoal-700">
                  Grad-CAM Heatmap
                </figcaption>
              </figure>
              <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                  <img
                    src={activeRecord.gradcam_overlay}
                    alt={`Grad-CAM overlay ${activeRecord.filename}`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <figcaption className="px-3 py-2 text-center text-xs font-medium text-charcoal-700">
                  Blended Overlay
                </figcaption>
              </figure>
            </div>
          </div>
        )}
      </section>

      {/* XAI Methodology Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <article className="care-card p-6 bg-blush-50/70 border-blush-200 space-y-2.5">
          <h3 className="font-serif text-base font-semibold text-charcoal-900">
            01. U-Net Layer Selection
          </h3>
          <p className="text-sm leading-relaxed text-charcoal-700">
            Python inspects <span className="font-mono text-xs">Hybrid_UNet_Swin_Final.keras</span>{' '}
            and selects a 4D convolutional layer in the U-Net branch (excluding Swin window-attention
            blocks) so spatial gradients retain anatomical geometry.
          </p>
        </article>

        <article className="care-card p-6 bg-lavender-50/80 border-lavender-200 space-y-2.5">
          <h3 className="font-serif text-base font-semibold text-charcoal-900">
            02. TensorFlow GradientTape
          </h3>
          <p className="text-sm leading-relaxed text-charcoal-700">
            During forward inference, <span className="font-mono text-xs">tf.GradientTape</span>{' '}
            records gradients of the binary classification output with respect to the chosen U-Net
            feature map, averages them channel-wise, and applies ReLU normalization.
          </p>
        </article>

        <article className="care-card p-6 bg-sage-50/80 border-sage-200 space-y-2.5">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-sage-700 shrink-0" aria-hidden="true" />
            <h3 className="font-serif text-base font-semibold text-sage-700">
              03. Boundary Interpretation Caveat
            </h3>
          </div>
          <p className="text-sm leading-relaxed text-charcoal-700">{GRADCAM_BOUNDARY_NOTE}</p>
        </article>
      </div>

      <ResearchDisclaimer compact />
    </div>
  );
}
