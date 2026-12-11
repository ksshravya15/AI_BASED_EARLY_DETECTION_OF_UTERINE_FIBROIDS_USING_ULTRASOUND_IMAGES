import { AlertTriangle, CheckCircle2, Loader2, ShieldCheck, Upload } from 'lucide-react';
import { type ChangeEvent, useState } from 'react';
import { ApiError, fibrolensApi } from '../services/api';
import type { HealthStatus, RobustnessResponse } from '../types/fibrolens';
import { ResearchDisclaimer } from './ResearchDisclaimer';

interface RobustnessPageProps {
  health: HealthStatus | null;
}

export function RobustnessPage({ health }: RobustnessPageProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RobustnessResponse | null>(null);

  const modelsReady = Boolean(health?.suitability_model_loaded && health?.hybrid_model_loaded);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
    setResult(null);
    setError(null);
    if (file) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(null);
    }
  };

  const handleRunTest = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const response = await fibrolensApi.runRobustnessTest(selectedFile);
      setResult(response);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError('Robustness test failed. Please verify the FastAPI backend is running.');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="care-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-ivory-200 pb-4">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-burgundy-700" aria-hidden="true" />
            <div>
              <h2 className="font-serif text-xl font-semibold text-charcoal-900">
                Segmentation Robustness Testing
              </h2>
              <p className="text-xs text-charcoal-500">
                Runs live Hybrid U-Net + Swin inference and Grad-CAM region extraction across 5
                controlled ultrasound perturbations (speckle noise, blur, brightness, contrast,
                and probe rotation).
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5 space-y-4">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-ivory-300 bg-ivory-50 px-6 py-8 text-center transition hover:border-burgundy-300 hover:bg-blush-50/40">
              <Upload className="h-7 w-7 text-burgundy-700" aria-hidden="true" />
              <span className="mt-2 text-sm font-medium text-charcoal-900">
                {selectedFile ? selectedFile.name : 'Select an ultrasound scan (JPG/PNG)'}
              </span>
              <span className="mt-1 text-xs text-charcoal-500">
                Evaluated in-memory; does not alter audit history
              </span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                onChange={handleFileChange}
                className="sr-only"
              />
            </label>

            {previewUrl && (
              <div className="overflow-hidden rounded-xl border border-ivory-200 bg-charcoal-900 p-2">
                <img
                  src={previewUrl}
                  alt="Selected ultrasound preview"
                  className="mx-auto max-h-52 w-full object-contain"
                />
              </div>
            )}

            <button
              type="button"
              disabled={!selectedFile || !modelsReady || loading}
              onClick={handleRunTest}
              className="btn-burgundy w-full justify-center py-2.5 text-sm disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Running 5 Perturbation Passes...</span>
                </>
              ) : (
                <span>Run Robustness Test</span>
              )}
            </button>

            {!modelsReady && (
              <p className="text-xs text-amber-700">
                Waiting for FastAPI models to finish loading before running live perturbation tests.
              </p>
            )}
          </div>

          <div className="lg:col-span-7 space-y-4">
            {error && (
              <div className="flex items-start gap-3 rounded-xl border border-blush-200 bg-blush-50 p-4 text-sm text-burgundy-900">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{error}</span>
              </div>
            )}

            {result && !result.suitable && (
              <div className="flex items-start gap-3 rounded-xl border border-blush-200 bg-blush-50 p-4 text-sm text-charcoal-800">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
                <div>
                  <p className="font-semibold text-charcoal-900">{result.message}</p>
                  {result.note && <p className="mt-1 text-xs text-charcoal-600">{result.note}</p>}
                </div>
              </div>
            )}

            {result && result.suitable && result.summary && result.baseline && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5">
                    <p className="text-[11px] text-charcoal-500">Stability Grade</p>
                    <p className="mt-1 font-serif text-lg font-semibold text-charcoal-900">
                      {result.summary.stability_grade}
                    </p>
                  </div>
                  <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5">
                    <p className="text-[11px] text-charcoal-500">Label Consistency</p>
                    <p className="mt-1 font-mono text-lg font-bold text-charcoal-900">
                      {(result.summary.classification_consistency_rate * 100).toFixed(0)}%
                    </p>
                  </div>
                  <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5">
                    <p className="text-[11px] text-charcoal-500">Mean Mask Dice</p>
                    <p className="mt-1 font-mono text-lg font-bold text-charcoal-900">
                      {result.summary.mean_mask_dice.toFixed(3)}
                    </p>
                  </div>
                  <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5">
                    <p className="text-[11px] text-charcoal-500">Mean |Score Δ|</p>
                    <p className="mt-1 font-mono text-lg font-bold text-charcoal-900">
                      {result.summary.mean_abs_score_delta.toFixed(4)}
                    </p>
                  </div>
                </div>

                <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5 text-xs text-charcoal-700">
                  <span className="font-semibold text-charcoal-900">Baseline:</span>{' '}
                  {result.baseline.classification} (score {result.baseline.model_score.toFixed(4)},{' '}
                  {result.baseline.region_count}{' '}
                  {result.baseline.region_count === 1 ? 'region' : 'regions'})
                </div>
              </div>
            )}
          </div>
        </div>

        {result && result.suitable && result.perturbations.length > 0 && (
          <div className="space-y-4 border-t border-ivory-200 pt-5">
            <h3 className="font-serif text-base font-semibold text-charcoal-900">
              Perturbation Breakdown
            </h3>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
              {result.perturbations.map((item) => (
                <div
                  key={item.key}
                  className="rounded-xl border border-ivory-200 bg-ivory-50 p-4 space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-semibold text-charcoal-900">{item.label}</p>
                    {item.classification_consistent ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-sage-100 px-2 py-0.5 text-[11px] font-medium text-sage-800">
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                        Consistent
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-blush-100 px-2 py-0.5 text-[11px] font-medium text-burgundy-800">
                        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                        Flipped
                      </span>
                    )}
                  </div>

                  {item.overlay && (
                    <div className="aspect-square overflow-hidden rounded-lg border border-ivory-200 bg-charcoal-900">
                      <img
                        src={item.overlay}
                        alt={`${item.label} overlay`}
                        className="h-full w-full object-contain"
                      />
                    </div>
                  )}

                  <div className="space-y-1 font-mono text-[11px] text-charcoal-600">
                    <p>
                      Label: {item.classification} ({item.model_score.toFixed(4)}, Δ{' '}
                      {item.score_delta >= 0 ? '+' : ''}
                      {item.score_delta.toFixed(4)})
                    </p>
                    <p>
                      Mask Dice: {item.mask_dice.toFixed(3)} · IoU: {item.mask_iou.toFixed(3)}
                    </p>
                    <p>
                      Regions: {item.region_count} (Δ {item.region_count_delta >= 0 ? '+' : ''}
                      {item.region_count_delta})
                    </p>
                  </div>
                </div>
              ))}
            </div>

            {result.note && (
              <p className="rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs text-charcoal-600">
                {result.note}
              </p>
            )}
          </div>
        )}
      </section>

      <ResearchDisclaimer />
    </div>
  );
}
