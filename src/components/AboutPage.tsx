import { CheckCircle2 } from 'lucide-react';
import { ArchitectureDiagram } from './ArchitectureDiagram';
import { ResearchDisclaimer } from './ResearchDisclaimer';

const TECH_STACK = [
  {
    name: 'React + Tailwind CSS',
    detail: 'Responsive women’s healthcare UI in blush, burgundy, sage, lavender, and ivory tones',
  },
  {
    name: 'Node.js Express + SQLite',
    detail: 'API gateway handling file validation, dashboard statistics, history, and plots',
  },
  {
    name: 'Hybrid U-Net + Swin Classifier',
    detail: 'Fuses U-Net convolutional maps with WindowAttention blocks for binary screening',
  },
  {
    name: 'TensorFlow GradientTape',
    detail: 'Computes genuine U-Net Grad-CAM saliency overlays without synthetic heatmaps',
  },
];

export function AboutPage() {
  return (
    <div className="space-y-6">
      {/* Project Abstract matching FibroScan- AboutProjectPage */}
      <section className="care-card p-6 sm:p-8 space-y-3">
        <p className="text-xs font-semibold uppercase tracking-wider text-burgundy-700">
          Project Abstract
        </p>
        <h2 className="text-xl sm:text-2xl font-serif font-semibold text-charcoal-900">
          Hybrid Deep Learning Based Uterine Fibroid Classification System
        </h2>
        <p className="text-sm sm:text-base text-charcoal-600 leading-relaxed">
          FibroLens AI is an academic uterine ultrasound screening and explainable AI research
          platform integrating two unmodified TensorFlow/Keras models trained in Google Colab:
          first screening uploads with{' '}
          <code className="font-mono text-xs bg-ivory-100 px-1.5 py-0.5 rounded">
            Ultrasound_Suitability_Checker.keras
          </code>{' '}
          and then classifying suitable scans into <strong>Fibroid</strong> or{' '}
          <strong>Non-Fibroid</strong> via{' '}
          <code className="font-mono text-xs bg-ivory-100 px-1.5 py-0.5 rounded">
            Hybrid_UNet_Swin_Final.keras
          </code>
          .
        </p>
      </section>

      <ArchitectureDiagram />

      {/* Objectives + Two-Stage Pipeline matching FibroScan- */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="care-card p-6 space-y-4">
          <h3 className="text-base font-serif font-semibold text-charcoal-900">
            Research Objectives
          </h3>
          <ul className="space-y-2.5 text-sm text-charcoal-600">
            {[
              'Verify image suitability upfront before running downstream uterine fibroid inference.',
              'Fuse U-Net spatial localization with Swin-inspired window attention for binary classification.',
              'Surface honest model sigmoid scores and U-Net GradientTape saliency maps.',
              'Never display fabricated predictions, dummy Grad-CAM overlays, or synthetic evaluation plots.',
            ].map((item) => (
              <li key={item} className="flex items-start gap-2.5">
                <CheckCircle2 className="h-4 w-4 text-burgundy-700 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="care-card p-6 space-y-4">
          <h3 className="text-base font-serif font-semibold text-charcoal-900">
            Methodology &amp; Caveats
          </h3>
          <div className="space-y-3 text-xs sm:text-sm text-charcoal-600 leading-relaxed">
            <div className="p-3.5 rounded-xl bg-ivory-50 border border-ivory-200">
              <strong className="text-charcoal-900">Suitability Screening Gate:</strong> Non-ultrasound
              or inappropriate uploads are halted with{' '}
              <em>&ldquo;Please upload an appropriate uterine ultrasound image.&rdquo;</em> without
              invoking the classifier.
            </div>
            <div className="p-3.5 rounded-xl bg-ivory-50 border border-ivory-200">
              <strong className="text-charcoal-900">Hybrid Classification:</strong>{' '}
              <span className="font-mono text-xs">Hybrid_UNet_Swin_Final.keras</span> runs binary
              classification and extracts convolutional U-Net gradients via GradientTape.
            </div>
            <div className="p-3.5 rounded-xl bg-ivory-50 border border-ivory-200">
              <strong className="text-charcoal-900">Evaluation Transparency:</strong> Raw sigmoid
              scores are not calibrated clinical probabilities, and Grad-CAM highlights influential
              regions rather than exact lesion boundaries.
            </div>
          </div>
        </div>
      </section>

      {/* Technology Stack */}
      <section className="care-card p-6 space-y-4">
        <h3 className="text-base font-serif font-semibold text-charcoal-900">Technology Stack</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {TECH_STACK.map((t) => (
            <div key={t.name} className="p-4 rounded-xl bg-ivory-50 border border-ivory-200">
              <p className="text-sm font-semibold text-charcoal-900">{t.name}</p>
              <p className="text-xs text-charcoal-500 mt-0.5">{t.detail}</p>
            </div>
          ))}
        </div>
      </section>

      <ResearchDisclaimer />
    </div>
  );
}
