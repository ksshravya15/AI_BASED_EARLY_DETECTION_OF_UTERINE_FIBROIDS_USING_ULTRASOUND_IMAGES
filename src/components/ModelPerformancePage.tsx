import { Activity, AlertTriangle, BarChart3, CheckCircle2, FileImage, Layers, ShieldCheck } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { resolveApiUrl } from '../services/api';
import type { PerformanceData } from '../types/fibrolens';
import { StatTile } from './StatTile';

interface ModelPerformancePageProps {
  performance: PerformanceData | null;
  loading: boolean;
}

export function ModelPerformancePage({ performance, loading }: ModelPerformancePageProps) {
  if (loading || !performance?.hybrid) {
    return (
      <div className="care-card p-10 text-center text-sm text-charcoal-500">
        Loading saved model evaluation metrics...
      </div>
    );
  }

  const { hybrid, suitability, graphs } = performance;
  const [[tn, fp], [fn, tp]] = hybrid.confusion_matrix;

  const classMetricChartData = hybrid.classification_report
    .filter((row) => row.label === 'Non-Fibroid' || row.label === 'Fibroid')
    .map((row) => ({
      className: row.label,
      Precision: row.precision,
      Recall: row.recall,
      'F1 Score': row.f1_score,
    }));

  const rocLineData = hybrid.roc_summary_points.map((pt) => ({
    fpr: pt.fpr,
    tpr: pt.tpr,
    baseline: pt.fpr,
  }));

  return (
    <div className="space-y-6">
      {/* KPI Strip matching FibroScan- StatTile aesthetic */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <StatTile
          title="Hybrid Classifier Accuracy"
          value={`${hybrid.accuracy.toFixed(2)}%`}
          note={`Correct: ${tn + tp} / ${hybrid.total_test_samples} held-out test scans`}
          icon={Activity}
          tone="blush"
        />
        <StatTile
          title="Hybrid Classifier ROC-AUC"
          value={`${hybrid.auc.toFixed(2)}%`}
          note="Receiver operating characteristic area"
          icon={Layers}
          tone="sage"
        />
        <StatTile
          title="Suitability Test Split Accuracy"
          value={`${suitability.test_split_accuracy.toFixed(0)}%`}
          note="Subject to dataset source limitations"
          icon={ShieldCheck}
          tone="lavender"
        />
      </section>

      {/* Confusion Matrix + Precision / Recall / F1 Recharts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="care-card p-6 lg:col-span-5">
          <h2 className="font-serif text-lg font-semibold text-charcoal-900">Confusion Matrix</h2>
          <p className="mt-0.5 text-xs text-charcoal-500">
            Actual rows vs. predicted columns · n = {hybrid.total_test_samples}
          </p>

          <div className="mt-5 grid grid-cols-3 gap-2.5 text-center text-xs">
            <div />
            <div className="rounded-xl bg-ivory-50 py-2 font-semibold text-charcoal-700 border border-ivory-200">
              Pred: Non-Fibroid
            </div>
            <div className="rounded-xl bg-ivory-50 py-2 font-semibold text-charcoal-700 border border-ivory-200">
              Pred: Fibroid
            </div>

            <div className="flex items-center justify-center rounded-xl bg-ivory-50 px-2 font-semibold text-charcoal-700 border border-ivory-200">
              Actual: Non-Fibroid
            </div>
            <div className="rounded-xl border border-sage-200 bg-sage-50 p-4">
              <p className="font-mono text-2xl font-bold text-sage-700 tabular-nums">{tn}</p>
              <p className="mt-1 text-[11px] font-medium text-sage-600">True Negative</p>
            </div>
            <div className="rounded-xl border border-ivory-200 bg-ivory-100 p-4">
              <p className="font-mono text-2xl font-bold text-charcoal-800 tabular-nums">{fp}</p>
              <p className="mt-1 text-[11px] font-medium text-charcoal-500">False Positive</p>
            </div>

            <div className="flex items-center justify-center rounded-xl bg-ivory-50 px-2 font-semibold text-charcoal-700 border border-ivory-200">
              Actual: Fibroid
            </div>
            <div className="rounded-xl border border-blush-200 bg-blush-50 p-4">
              <p className="font-mono text-2xl font-bold text-burgundy-800 tabular-nums">{fn}</p>
              <p className="mt-1 text-[11px] font-medium text-burgundy-700">False Negative</p>
            </div>
            <div className="rounded-xl border border-lavender-200 bg-lavender-50 p-4">
              <p className="font-mono text-2xl font-bold text-lavender-600 tabular-nums">{tp}</p>
              <p className="mt-1 text-[11px] font-medium text-lavender-600">True Positive</p>
            </div>
          </div>
        </section>

        <section className="care-card p-6 lg:col-span-7">
          <div className="mb-4">
            <h2 className="font-serif text-lg font-semibold text-charcoal-900">
              Per-Class Precision, Recall &amp; F1-Score (%)
            </h2>
            <p className="text-xs text-charcoal-500">
              Derived directly from held-out confusion matrix [[68, 18], [4, 34]]
            </p>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={classMetricChartData}
                margin={{ top: 10, right: 16, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE0DA" vertical={false} />
                <XAxis dataKey="className" tick={{ fill: '#534F59', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#534F59', fontSize: 12 }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: '12px',
                    borderColor: '#EAE0DA',
                    backgroundColor: '#FFFFFF',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Precision" fill="#6D1D38" radius={[8, 8, 0, 0]} maxBarSize={42} />
                <Bar dataKey="Recall" fill="#4E6D5B" radius={[8, 8, 0, 0]} maxBarSize={42} />
                <Bar dataKey="F1 Score" fill="#CE8693" radius={[8, 8, 0, 0]} maxBarSize={42} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Classification Report + ROC Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="care-card p-6 lg:col-span-7">
          <h2 className="font-serif text-lg font-semibold text-charcoal-900">
            Classification Report
          </h2>
          <p className="mt-0.5 text-xs text-charcoal-500">
            Class-level precision, recall, F1-score, and support
          </p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead className="border-b border-ivory-200 bg-ivory-50 text-xs text-charcoal-600">
                <tr>
                  <th className="px-4 py-3 font-semibold">Class / Summary</th>
                  <th className="px-4 py-3 font-semibold text-right">Precision</th>
                  <th className="px-4 py-3 font-semibold text-right">Recall</th>
                  <th className="px-4 py-3 font-semibold text-right">F1-Score</th>
                  <th className="px-4 py-3 font-semibold text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ivory-100">
                {hybrid.classification_report.map((row) => (
                  <tr key={row.label} className="hover:bg-blush-50/40">
                    <td className="px-4 py-3 font-semibold text-charcoal-900">{row.label}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-charcoal-700">
                      {row.precision.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-charcoal-700">
                      {row.recall.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-charcoal-700">
                      {row.f1_score.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-charcoal-700">
                      {row.support}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="care-card p-6 lg:col-span-5">
          <div className="mb-3">
            <h2 className="font-serif text-lg font-semibold text-charcoal-900">
              Operating Point ROC Reference
            </h2>
            <p className="text-xs text-charcoal-500">
              Reported AUC: {hybrid.auc.toFixed(2)}% · FPR {(fp / (tn + fp)).toFixed(3)} · TPR{' '}
              {(tp / (fn + tp)).toFixed(3)}
            </p>
          </div>

          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocLineData} margin={{ top: 10, right: 14, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE0DA" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#534F59' }}
                />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#534F59' }} />
                <Tooltip />
                <Line
                  type="linear"
                  dataKey="tpr"
                  name="Operating Point"
                  stroke="#832544"
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: '#6D1D38' }}
                />
                <Line
                  type="linear"
                  dataKey="baseline"
                  name="Random Baseline"
                  stroke="#8B8791"
                  strokeDasharray="4 4"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Suitability Checker Limitation Note */}
      <section className="care-card p-6 border-blush-200 bg-blush-50/50">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
          <div className="space-y-1.5">
            <h2 className="font-serif text-base font-semibold text-charcoal-900">
              Suitability Checker Evaluation Limitation ({suitability.test_split_accuracy}% Current Test Split)
            </h2>
            <p className="text-sm leading-relaxed text-charcoal-600">
              {suitability.limitation_note}
            </p>
          </div>
        </div>
      </section>

      {/* Saved Evaluation Plots from backend/evaluation_results/ */}
      <section className="care-card p-6 space-y-5">
        <div className="flex items-center gap-2.5 border-b border-ivory-200 pb-4">
          <BarChart3 className="h-5 w-5 text-burgundy-700" aria-hidden="true" />
          <div>
            <h2 className="font-serif text-lg font-semibold text-charcoal-900">
              Saved Colab Evaluation Graphs
            </h2>
            <p className="text-xs text-charcoal-500">
              Rendered directly from <span className="font-mono">backend/evaluation_results/</span>{' '}
              when your exported plots are placed there
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {graphs.map((graph) => {
            const imgSrc = resolveApiUrl(graph.url);
            return (
              <div
                key={graph.key}
                className="rounded-2xl border border-ivory-200 bg-ivory-50 p-4 space-y-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="font-serif text-sm font-semibold text-charcoal-900">
                    {graph.title}
                  </p>
                  <span className="inline-flex items-center gap-1 font-mono text-[11px] text-charcoal-500">
                    {graph.available ? (
                      <>
                        <CheckCircle2 className="h-3.5 w-3.5 text-sage-600" aria-hidden="true" />
                        <span>Loaded</span>
                      </>
                    ) : (
                      <span>Awaiting PNG</span>
                    )}
                  </span>
                </div>

                {graph.available && imgSrc ? (
                  <div className="overflow-hidden rounded-xl border border-ivory-200 bg-white">
                    <img
                      src={imgSrc}
                      alt={graph.title}
                      className="max-h-72 w-full object-contain"
                    />
                  </div>
                ) : (
                  <div className="flex h-44 flex-col items-center justify-center rounded-xl border border-dashed border-ivory-300 bg-white px-4 text-center">
                    <FileImage className="h-6 w-6 text-charcoal-400" aria-hidden="true" />
                    <p className="mt-2 font-mono text-xs text-charcoal-700">{graph.filename}</p>
                    <p className="mt-1 text-[11px] text-charcoal-500">
                      Copy this image into backend/evaluation_results/{graph.filename} to render
                      your actual saved graph.
                    </p>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
