import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Contrast,
  Eye,
  FileImage,
  Loader2,
  RotateCcw,
  ScanSearch,
  Trash2,
  UploadCloud,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { motion } from 'motion/react';
import { type ChangeEvent, type DragEvent, useEffect, useRef, useState } from 'react';
import { ApiError, fibrolensApi } from '../services/api';
import type { AnalysisRecord, AnalyzeResponse, HealthStatus } from '../types/fibrolens';
import { formatFileSize, validateUltrasoundFile } from '../utils/validation';
import { ResearchDisclaimer } from './ResearchDisclaimer';

interface NewAnalysisPageProps {
  health: HealthStatus | null;
  onAnalysisComplete: (record: AnalysisRecord, previewUrl: string) => void;
}

const PIPELINE_STEPS = [
  'Validating Upload',
  'Suitability Screening',
  'Hybrid U-Net + Swin',
  'GradientTape Grad-CAM',
];

export function NewAnalysisPage({ health, onAnalysisComplete }: NewAnalysisPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  // Interactive viewer controls
  const [zoom, setZoom] = useState(100);
  const [grayscale, setGrayscale] = useState(false);
  const [contrast, setContrast] = useState(100);

  // Analysis states
  const [analyzing, setAnalyzing] = useState(false);
  const [stageIndex, setStageIndex] = useState(0);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [mmPerPixelInput, setMmPerPixelInput] = useState<string>('');
  const [unsuitableMessage, setUnsuitableMessage] = useState<string | null>(null);
  const [modelUnavailableDetail, setModelUnavailableDetail] = useState<string | null>(null);
  const [serverError, setServerError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!analyzing) {
      setStageIndex(0);
      return;
    }
    const timer = window.setInterval(() => {
      setStageIndex((prev) => (prev < 3 ? prev + 1 : prev));
    }, 600);
    return () => window.clearInterval(timer);
  }, [analyzing]);

  const resetViewer = () => {
    setZoom(100);
    setGrayscale(false);
    setContrast(100);
  };

  const applyFile = (file: File | undefined | null) => {
    setValidationError(null);
    setUnsuitableMessage(null);
    setModelUnavailableDetail(null);
    setServerError(null);

    if (!file) return;
    const check = validateUltrasoundFile({
      name: file.name,
      type: file.type,
      size: file.size,
    });
    if (!check.valid) {
      setValidationError(check.error);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    resetViewer();
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    applyFile(e.target.files?.[0]);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    applyFile(e.dataTransfer.files?.[0]);
  };

  const handleRemove = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setValidationError(null);
    setUnsuitableMessage(null);
    setModelUnavailableDetail(null);
    setServerError(null);
    resetViewer();
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleAnalyze = async () => {
    if (!selectedFile || !previewUrl) return;
    setAnalyzing(true);
    setStageIndex(0);
    setValidationError(null);
    setUnsuitableMessage(null);
    setModelUnavailableDetail(null);
    setServerError(null);

    try {
      const parsedCalibration = mmPerPixelInput.trim()
        ? Number(mmPerPixelInput.trim())
        : null;
      const validCalibration =
        parsedCalibration !== null &&
        Number.isFinite(parsedCalibration) &&
        parsedCalibration > 0
          ? parsedCalibration
          : null;
      const response: AnalyzeResponse = await fibrolensApi.analyzeImage(
        selectedFile,
        validCalibration,
      );
      if (!response.suitable) {
        setUnsuitableMessage(
          response.message || 'Please upload an appropriate uterine ultrasound image.',
        );
        return;
      }

      if (response.analysis) {
        onAnalysisComplete(response.analysis, previewUrl);
      } else {
        onAnalysisComplete(
          {
            id: Date.now(),
            filename: selectedFile.name,
            image_thumbnail: previewUrl,
            suitable: true,
            suitability_score: response.suitability_score,
            classification: response.classification,
            model_score: response.model_score,
            gradcam_heatmap: response.gradcam_heatmap,
            gradcam_overlay: response.gradcam_overlay,
            gradcam_layer_name: response.gradcam_layer_name,
            gradcam_available: response.gradcam_available,
            gradcam_error: response.gradcam_error,
            explanation: response.explanation,
            suitability_model_version: 'Ultrasound_Suitability_Checker.keras',
            hybrid_model_version: 'Hybrid_UNet_Swin_Final.keras',
            created_at: new Date().toISOString(),
          },
          previewUrl,
        );
      }
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 503 || err.code === 'MODEL_SERVICE_UNAVAILABLE') {
          setModelUnavailableDetail(err.message);
        } else {
          setServerError(err.message);
        }
      } else {
        setServerError('Unable to reach the Express / Python inference backend.');
      }
    } finally {
      setAnalyzing(false);
    }
  };

  const progressPercent = Math.round(((stageIndex + 1) / PIPELINE_STEPS.length) * 100);

  return (
    <div className="space-y-6">
      {/* Status / Error Alerts */}
      {unsuitableMessage && (
        <div
          role="alert"
          className="care-card p-5 border-dusty-300 bg-blush-50/70 text-charcoal-800"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
            <div className="space-y-1">
              <p className="font-serif text-base font-semibold text-burgundy-800">
                {unsuitableMessage}
              </p>
              <p className="text-sm text-charcoal-600">
                Ultrasound_Suitability_Checker.keras rejected this upload. The Hybrid U-Net + Swin
                classifier and Grad-CAM generator were not executed.
              </p>
            </div>
          </div>
        </div>
      )}

      {modelUnavailableDetail && (
        <div
          role="alert"
          className="care-card p-5 border-lavender-200 bg-lavender-50/70 text-charcoal-800"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-lavender-600" aria-hidden="true" />
            <div className="space-y-2.5">
              <p className="font-serif text-base font-semibold text-charcoal-900">
                Python TensorFlow AI Service Not Connected
              </p>
              <p className="text-sm leading-relaxed text-charcoal-600">{modelUnavailableDetail}</p>
              <div className="rounded-xl border border-ivory-200 bg-white p-3.5 font-mono text-xs text-charcoal-700 space-y-1">
                <p>1. Place both .keras files inside backend/deployment_models/</p>
                <p>2. Inspect layers: cd backend &amp;&amp; python inspect_models.py</p>
                <p>3. Start FastAPI: uvicorn main:app --host 0.0.0.0 --port 8000</p>
                <p>4. Set FASTAPI_URL=http://127.0.0.1:8000 for Node.js Express</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {validationError && (
        <div
          role="alert"
          className="care-card flex items-start gap-2.5 border-dusty-300 bg-blush-50 px-4 py-3 text-sm text-burgundy-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{validationError}</span>
        </div>
      )}

      {serverError && (
        <div
          role="alert"
          className="care-card flex items-start gap-2.5 border-dusty-300 bg-blush-50 px-4 py-3 text-sm text-burgundy-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{serverError}</span>
        </div>
      )}

      {/* Main Two-Column Upload + Viewer Studio */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* LEFT PANEL: Upload + Pipeline Progress */}
        <section className="care-card p-6 lg:col-span-5 flex flex-col justify-between">
          <div className="space-y-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-burgundy-700">
                Stage 1 · Suitability Gate
              </p>
              <h2 className="mt-1 font-serif text-xl font-semibold text-charcoal-900">
                Upload Ultrasound Scan
              </h2>
              <p className="mt-1 text-xs text-charcoal-500">
                Supported formats: JPG, JPEG, PNG · max 10 MB
              </p>
            </div>

            <input
              ref={inputRef}
              id="ultrasound-file-input"
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={handleFileChange}
              className="sr-only"
            />

            {!selectedFile || !previewUrl ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-5 py-12 text-center transition-colors ${
                  dragActive
                    ? 'border-burgundy-700 bg-blush-50'
                    : 'border-ivory-300 bg-ivory-50 hover:border-dusty-400'
                }`}
              >
                <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-blush-100 border border-blush-200 text-burgundy-700">
                  <UploadCloud className="h-6 w-6" aria-hidden="true" />
                </div>
                <p className="mt-4 font-serif text-base font-semibold text-charcoal-900">
                  Drag &amp; drop uterine ultrasound image
                </p>
                <p className="mt-1 text-xs text-charcoal-500">
                  Or choose a scan file from your workstation
                </p>
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="btn-burgundy mt-5 text-xs py-2.5 px-5"
                >
                  Browse Files
                </button>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="flex items-center gap-3 rounded-xl border border-ivory-200 bg-ivory-50 p-3.5">
                  <div className="h-14 w-14 shrink-0 overflow-hidden rounded-lg border border-ivory-200 bg-charcoal-900">
                    <img
                      src={previewUrl}
                      alt={`Thumbnail preview of ${selectedFile.name}`}
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-serif text-sm font-semibold text-charcoal-900">
                      {selectedFile.name}
                    </p>
                    <p className="mt-0.5 font-mono text-xs text-charcoal-500">
                      {formatFileSize(selectedFile.size)} · {selectedFile.type || 'Image'}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={analyzing}
                    onClick={() => inputRef.current?.click()}
                    className="btn-ivory text-xs py-2 px-3.5"
                  >
                    Replace Image
                  </button>
                  <button
                    type="button"
                    disabled={analyzing}
                    onClick={handleRemove}
                    className="btn-blush text-xs py-2 px-3.5"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Remove</span>
                  </button>
                </div>
              </div>
            )}

            {/* Optional Pixel-to-Physical Calibration */}
            <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-3.5 space-y-1.5">
              <label
                htmlFor="mm-per-pixel-input"
                className="block text-xs font-medium text-charcoal-700"
              >
                Optional Calibration (mm / pixel)
              </label>
              <input
                id="mm-per-pixel-input"
                type="number"
                min="0.0001"
                step="0.01"
                placeholder="Leave blank for uncalibrated (px only)"
                value={mmPerPixelInput}
                disabled={analyzing}
                onChange={(e) => setMmPerPixelInput(e.target.value)}
                className="w-full rounded-lg border border-ivory-300 bg-white px-3 py-1.5 font-mono text-xs text-charcoal-900 placeholder:text-charcoal-400 focus:border-burgundy-500 focus:outline-none"
              />
            </div>

            {/* Pipeline Progress Tracker */}
            {analyzing && (
              <div
                aria-live="polite"
                className="rounded-xl bg-ivory-50 border border-ivory-200 p-4 space-y-2.5"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-charcoal-800">Pipeline Progress</span>
                  <span className="font-mono font-semibold text-burgundy-700 tabular-nums">
                    {progressPercent}%
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-ivory-200 overflow-hidden">
                  <motion.div
                    animate={{ width: `${progressPercent}%` }}
                    transition={{ duration: 0.25 }}
                    className="h-full rounded-full bg-burgundy-700"
                  />
                </div>
                <ul className="space-y-1.5 pt-1">
                  {PIPELINE_STEPS.map((label, idx) => {
                    const done = stageIndex > idx;
                    const active = analyzing && stageIndex === idx;
                    return (
                      <li
                        key={label}
                        className={`flex items-center gap-2 text-xs ${
                          done
                            ? 'text-sage-700 font-medium'
                            : active
                              ? 'text-charcoal-900 font-semibold'
                              : 'text-charcoal-400'
                        }`}
                      >
                        {done ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-sage-600 shrink-0" aria-hidden="true" />
                        ) : active ? (
                          <Loader2
                            className="h-3.5 w-3.5 text-burgundy-700 animate-spin shrink-0"
                            aria-hidden="true"
                          />
                        ) : (
                          <span className="h-3.5 w-3.5 rounded-full border border-ivory-300 shrink-0" />
                        )}
                        <span>{label}</span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}

            <div className="rounded-xl border border-ivory-200 bg-ivory-50 p-4 text-xs text-charcoal-600 space-y-1.5">
              <p className="font-semibold text-charcoal-900">Inference Pipeline Status</p>
              <p className="flex items-center gap-2">
                <CheckCircle2
                  className={`h-4 w-4 shrink-0 ${
                    health?.models_loaded ? 'text-sage-600' : 'text-burgundy-700'
                  }`}
                  aria-hidden="true"
                />
                <span>
                  {health?.models_loaded
                    ? 'Express -> Python Keras & Grad-CAM service ready.'
                    : 'Awaiting saved .keras models on Python AI service.'}
                </span>
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={!selectedFile || analyzing}
            onClick={handleAnalyze}
            className="btn-burgundy mt-6 w-full py-3"
          >
            {analyzing ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <ScanSearch className="h-4 w-4" aria-hidden="true" />
            )}
            <span>{analyzing ? 'Analyzing Ultrasound Scan...' : 'Analyze Image'}</span>
          </button>
        </section>

        {/* RIGHT PANEL: Interactive Ultrasound Inspection Canvas */}
        <section className="care-card p-6 lg:col-span-7 flex flex-col">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-ivory-200 pb-4">
            <div>
              <h3 className="font-serif text-lg font-semibold text-charcoal-900">
                Interactive Image Preview
              </h3>
              <p className="text-xs text-charcoal-500">
                Adjust zoom, grayscale, and contrast prior to inference
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={!previewUrl}
                onClick={() => setZoom((z) => Math.max(50, z - 25))}
                aria-label="Zoom out"
                className="btn-ivory h-9 px-2.5 py-1 text-xs"
              >
                <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Out</span>
              </button>
              <span className="w-12 text-center font-mono text-xs font-semibold text-charcoal-900 tabular-nums">
                {zoom}%
              </span>
              <button
                type="button"
                disabled={!previewUrl}
                onClick={() => setZoom((z) => Math.min(300, z + 25))}
                aria-label="Zoom in"
                className="btn-ivory h-9 px-2.5 py-1 text-xs"
              >
                <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
                <span>In</span>
              </button>

              <button
                type="button"
                disabled={!previewUrl}
                aria-pressed={grayscale}
                onClick={() => setGrayscale((g) => !g)}
                className={`inline-flex h-9 items-center gap-1.5 rounded-xl border px-3 text-xs font-semibold transition-colors disabled:opacity-45 whitespace-nowrap shrink-0 ${
                  grayscale
                    ? 'border-sage-200 bg-sage-50 text-sage-700'
                    : 'border-ivory-300 bg-white text-charcoal-800 hover:bg-blush-50'
                }`}
              >
                <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Grayscale</span>
              </button>

              <button
                type="button"
                disabled={!previewUrl}
                onClick={resetViewer}
                className="btn-blush h-9 px-3 py-1 text-xs"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Reset View</span>
              </button>
            </div>
          </div>

          <div className="mb-4 flex items-center gap-4 rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-2.5">
            <label
              htmlFor="viewer-contrast-slider"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-charcoal-700 whitespace-nowrap"
            >
              <Contrast className="h-3.5 w-3.5 text-burgundy-700" aria-hidden="true" />
              <span>Contrast</span>
            </label>
            <input
              id="viewer-contrast-slider"
              type="range"
              min={50}
              max={200}
              step={5}
              disabled={!previewUrl}
              value={contrast}
              onChange={(e) => setContrast(Number(e.target.value))}
              className="h-1.5 flex-1 accent-burgundy-700 disabled:opacity-40"
            />
            <span className="w-12 text-right font-mono text-xs font-semibold text-charcoal-900 tabular-nums">
              {contrast}%
            </span>
          </div>

          {/* Charcoal Inspection Viewport (matching FibroScan- contrast framing) */}
          <div className="flex flex-1 min-h-[380px] items-center justify-center overflow-auto rounded-2xl border border-ivory-200 bg-charcoal-900 p-4">
            {!previewUrl ? (
              <div className="flex flex-col items-center text-center text-ivory-200">
                <FileImage className="h-10 w-10 text-charcoal-400" aria-hidden="true" />
                <p className="mt-3 font-serif text-sm font-semibold text-white">
                  No Ultrasound Scan Loaded
                </p>
                <p className="mt-1 max-w-xs text-xs text-ivory-300">
                  Upload a JPG or PNG image on the left to inspect zoom, grayscale, and contrast.
                </p>
              </div>
            ) : (
              <img
                src={previewUrl}
                alt={`Interactive preview of ${selectedFile?.name || 'ultrasound scan'}`}
                style={{
                  transform: `scale(${zoom / 100})`,
                  filter: `${grayscale ? 'grayscale(100%) ' : ''}contrast(${contrast}%)`,
                }}
                className="max-h-[340px] max-w-full origin-center object-contain transition-transform duration-150"
              />
            )}
          </div>
        </section>
      </div>

      <ResearchDisclaimer compact />
    </div>
  );
}
