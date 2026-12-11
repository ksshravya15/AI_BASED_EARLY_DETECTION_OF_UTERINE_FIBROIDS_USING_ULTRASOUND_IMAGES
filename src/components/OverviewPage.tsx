import {
  Activity,
  ArrowRight,
  BarChart3,
  BrainCircuit,
  Clock,
  Cpu,
  FileImage,
  Layers,
  ScanSearch,
} from 'lucide-react';
import { motion } from 'motion/react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  AnalysisRecord,
  AppPage,
  DashboardStats,
  HealthStatus,
  PerformanceData,
} from '../types/fibrolens';
import { formatModelScore, formatTimestamp } from '../utils/validation';
import { EmptyState } from './EmptyState';
import { ResearchDisclaimer } from './ResearchDisclaimer';
import { StatTile } from './StatTile';
import { UterineIllustration } from './UterineIllustration';

interface OverviewPageProps {
  stats: DashboardStats | null;
  statsLoading: boolean;
  health: HealthStatus | null;
  performance: PerformanceData | null;
  onNavigate: (page: AppPage) => void;
  onSelectResult: (record: AnalysisRecord) => void;
}

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Suitability Screening',
    description:
      'Ultrasound_Suitability_Checker.keras verifies each JPG or PNG scan before classification.',
  },
  {
    step: '02',
    title: 'Hybrid U-Net + Swin',
    description:
      'Local convolutional features fuse with Swin window-attention context to classify Fibroid vs. Non-Fibroid.',
  },
  {
    step: '03',
    title: 'GradientTape Grad-CAM',
    description:
      'Computes spatial influence maps directly on the U-Net branch with an interactive comparison slider.',
  },
  {
    step: '04',
    title: 'SQLite History & Metrics',
    description:
      'Every analysis result, raw score, and Grad-CAM overlay is recorded cleanly in local SQLite storage.',
  },
];

export function OverviewPage({
  stats,
  statsLoading,
  health,
  performance,
  onNavigate,
  onSelectResult,
}: OverviewPageProps) {
  const total = stats?.total_analyses ?? 0;
  const fibroidCount = stats?.fibroid_count ?? 0;
  const nonFibroidCount = stats?.non_fibroid_count ?? 0;
  const unsuitableCount = stats?.unsuitable_count ?? 0;
  const recent = stats?.recent_analyses ?? [];
  const latestGradcam = stats?.latest_gradcam ?? null;

  const distributionData = [
    { name: 'Fibroid', count: fibroidCount, fill: '#832544' },
    { name: 'Non-Fibroid', count: nonFibroidCount, fill: '#4E6D5B' },
    { name: 'Unsuitable', count: unsuitableCount, fill: '#B86A79' },
  ];

  const accuracy = performance?.hybrid?.accuracy ?? 82.26;
  const auc = performance?.hybrid?.auc ?? 92.63;
  const modelsReady = Boolean(health?.models_loaded);

  return (
    <div className="space-y-6">
      {/* FibroScan-Style Split Editorial Hero Card */}
      <section className="care-card p-6 sm:p-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-6 space-y-4">
            <p className="text-xs font-semibold uppercase tracking-wider text-burgundy-700">
              Women&apos;s Reproductive Healthcare AI
            </p>
            <motion.h2
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28 }}
              className="text-2xl sm:text-3xl lg:text-[2.25rem] font-serif font-semibold text-charcoal-900 leading-[1.18] tracking-tight"
            >
              Early Screening of <span className="text-burgundy-700">Uterine Fibroids</span> Using
              Ultrasound Images
            </motion.h2>
            <p className="text-sm sm:text-base text-charcoal-600 leading-relaxed max-w-xl">
              A calm, focused diagnostic workspace combining{' '}
              <span className="font-medium text-charcoal-900">Ultrasound Suitability Verification</span>,{' '}
              the <span className="font-medium text-charcoal-900">Hybrid U-Net + Swin-Inspired</span>{' '}
              classifier, and <span className="font-medium text-charcoal-900">GradientTape Grad-CAM</span>.
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={() => onNavigate('new-analysis')}
                className="btn-burgundy py-3 px-6"
              >
                <ScanSearch className="h-4 w-4" aria-hidden="true" />
                <span>Analyze Ultrasound</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('performance')}
                className="btn-ivory py-3 px-5"
              >
                <BarChart3 className="h-4 w-4" aria-hidden="true" />
                <span>Model Performance</span>
              </button>
            </div>
          </div>

          <div className="lg:col-span-6">
            <UterineIllustration />
          </div>
        </div>
      </section>

      {/* Real Backend KPIs (FibroScan- StatTile Grid) */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatTile
          title="Total Scans"
          value={statsLoading ? '—' : total}
          note="Recorded SQLite screenings"
          icon={Activity}
          tone="ivory"
        />
        <StatTile
          title="Fibroid Predictions"
          value={statsLoading ? '—' : fibroidCount}
          note="Positive hybrid outputs"
          icon={ScanSearch}
          tone="blush"
        />
        <StatTile
          title="Non-Fibroid Predictions"
          value={statsLoading ? '—' : nonFibroidCount}
          note="Negative hybrid outputs"
          icon={Layers}
          tone="sage"
        />
        <StatTile
          title="Hybrid Model Status"
          value={modelsReady ? 'Loaded' : 'Awaiting'}
          note={modelsReady ? 'Python Keras runtime active' : 'Hybrid_UNet_Swin_Final.keras'}
          icon={BrainCircuit}
          tone="lavender"
        />
      </section>

      {/* Screening Workflow 4-Card Row */}
      <section className="space-y-3">
        <div className="flex items-baseline justify-between gap-2">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-burgundy-700">
              Screening Workflow
            </p>
            <h3 className="text-xl font-serif font-semibold text-charcoal-900 mt-0.5">
              How FibroLens AI Works
            </h3>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {WORKFLOW_STEPS.map((item) => (
            <div key={item.step} className="care-card p-5 space-y-2">
              <span className="text-xs font-mono font-semibold text-dusty-600">{item.step}</span>
              <h4 className="text-base font-serif font-semibold text-charcoal-900">{item.title}</h4>
              <p className="text-xs sm:text-sm text-charcoal-600 leading-relaxed">
                {item.description}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Recent Analyses + Distribution & Model Snapshot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Recent Analyses */}
        <section className="care-card p-6 lg:col-span-7 space-y-4">
          <div className="flex items-center justify-between gap-2 border-b border-ivory-200 pb-3.5">
            <div>
              <h3 className="text-lg font-serif font-semibold text-charcoal-900">
                Recent Screening Results
              </h3>
              <p className="text-xs text-charcoal-500">Latest records persisted in SQLite</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="btn-ivory text-xs py-1.5 px-3"
            >
              <span>View History</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          {recent.length === 0 ? (
            <EmptyState
              icon={FileImage}
              title="No Saved Analyses Yet"
              description="Upload a JPG or PNG uterine ultrasound image in New Analysis to inspect suitability verification, binary classification, and Grad-CAM."
              action={
                <button
                  type="button"
                  onClick={() => onNavigate('new-analysis')}
                  className="btn-burgundy text-xs py-2 px-4"
                >
                  <ScanSearch className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Analyze First Image</span>
                </button>
              }
            />
          ) : (
            <div className="space-y-3">
              {recent.slice(0, 4).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectResult(item)}
                  className="flex w-full items-center gap-3 rounded-xl border border-ivory-200 bg-ivory-50/70 p-3 text-left transition-colors hover:bg-blush-50 hover:border-dusty-300"
                >
                  <div className="h-12 w-12 shrink-0 overflow-hidden rounded-lg border border-ivory-200 bg-charcoal-900">
                    {item.image_thumbnail ? (
                      <img
                        src={item.image_thumbnail}
                        alt={`Thumbnail for ${item.filename}`}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center text-charcoal-400">
                        <FileImage className="h-4 w-4" aria-hidden="true" />
                      </div>
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-charcoal-900">
                      {item.filename}
                    </p>
                    <p className="mt-0.5 text-xs text-charcoal-600">
                      <span>{item.suitable ? item.classification : 'Unsuitable'}</span>
                      <span aria-hidden="true"> · </span>
                      <span className="font-mono tabular-nums">
                        {formatModelScore(item.model_score)}
                      </span>
                    </p>
                  </div>
                  <div className="hidden sm:flex items-center gap-1 text-xs text-charcoal-500 shrink-0">
                    <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{formatTimestamp(item.created_at)}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>

        {/* Right Column: Performance Snapshot + Distribution + Keras Stack */}
        <div className="lg:col-span-5 space-y-5">
          {/* Model Performance Snapshot */}
          <section className="care-card p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-serif font-semibold text-charcoal-900">
                Held-Out Evaluation Snapshot
              </h3>
              <button
                type="button"
                onClick={() => onNavigate('performance')}
                className="text-xs font-semibold text-burgundy-700 hover:underline whitespace-nowrap"
              >
                Full Report
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-xl bg-blush-50 border border-blush-200 p-4">
                <p className="text-xs text-burgundy-800">Test Accuracy</p>
                <p className="mt-1 font-mono text-2xl font-bold text-charcoal-900 tabular-nums">
                  {accuracy.toFixed(2)}%
                </p>
              </div>
              <div className="rounded-xl bg-sage-50 border border-sage-200 p-4">
                <p className="text-xs text-sage-700">ROC-AUC</p>
                <p className="mt-1 font-mono text-2xl font-bold text-sage-700 tabular-nums">
                  {auc.toFixed(2)}%
                </p>
              </div>
            </div>

            <p className="text-xs text-charcoal-500 leading-relaxed">
              Evaluated on n = 124 test scans (confusion matrix{' '}
              <span className="font-mono text-charcoal-800">[[68, 18], [4, 34]]</span>).
            </p>
          </section>

          {/* Local Distribution / Grad-CAM Spotlight */}
          <section className="care-card p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-serif font-semibold text-charcoal-900">
                Prediction Distribution
              </h3>
              <span className="font-mono text-xs text-charcoal-500 tabular-nums">n = {total}</span>
            </div>

            {total === 0 ? (
              <div className="rounded-xl border border-dashed border-ivory-300 bg-ivory-50 p-5 text-center space-y-1.5">
                <p className="text-sm font-medium text-charcoal-900">Waiting for First Scan</p>
                <p className="text-xs text-charcoal-500">
                  Real distribution bars populate once scans are classified by the Python Keras service.
                </p>
              </div>
            ) : (
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={distributionData}
                    margin={{ top: 8, right: 12, left: -18, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#EAE0DA" vertical={false} />
                    <XAxis dataKey="name" tick={{ fill: '#534F59', fontSize: 12 }} />
                    <YAxis allowDecimals={false} tick={{ fill: '#534F59', fontSize: 12 }} />
                    <Tooltip
                      contentStyle={{
                        borderRadius: '12px',
                        borderColor: '#EAE0DA',
                        backgroundColor: '#FFFFFF',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="count" radius={[8, 8, 0, 0]} maxBarSize={48}>
                      {distributionData.map((entry) => (
                        <Cell key={entry.name} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}

            {latestGradcam && (
              <div className="pt-3 border-t border-ivory-200 flex items-center justify-between gap-2">
                <span className="text-xs text-charcoal-600 truncate">
                  Latest Grad-CAM: #{latestGradcam.id} · {latestGradcam.classification}
                </span>
                <button
                  type="button"
                  onClick={() => onSelectResult(latestGradcam)}
                  className="text-xs font-semibold text-burgundy-700 hover:underline whitespace-nowrap"
                >
                  Inspect Heatmap
                </button>
              </div>
            )}
          </section>

          {/* Saved Keras Stack */}
          <section className="care-card p-6 space-y-3 bg-ivory-50/70">
            <div className="flex items-center gap-2.5">
              <div className="h-9 w-9 rounded-xl bg-blush-100 border border-blush-200 text-burgundy-700 flex items-center justify-center shrink-0">
                <Cpu className="h-4 w-4" aria-hidden="true" />
              </div>
              <div>
                <h3 className="text-sm font-serif font-semibold text-charcoal-900">
                  Saved Keras Models
                </h3>
                <p className="text-xs text-charcoal-500">Colab weights · FastAPI + TensorFlow</p>
              </div>
            </div>

            <dl className="space-y-2 text-xs pt-1">
              <div className="flex items-center justify-between gap-2 border-b border-ivory-200 pb-2">
                <dt className="text-charcoal-500">Suitability</dt>
                <dd className="truncate font-mono text-charcoal-800">
                  Ultrasound_Suitability_Checker.keras
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="text-charcoal-500">Classifier</dt>
                <dd className="truncate font-mono text-charcoal-800">
                  Hybrid_UNet_Swin_Final.keras
                </dd>
              </div>
            </dl>
          </section>
        </div>
      </div>

      <ResearchDisclaimer compact />
    </div>
  );
}
