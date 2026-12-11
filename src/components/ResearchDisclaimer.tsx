import { ShieldAlert } from 'lucide-react';
import { RESEARCH_DISCLAIMER } from '../utils/validation';

interface ResearchDisclaimerProps {
  compact?: boolean;
}

export function ResearchDisclaimer({ compact = false }: ResearchDisclaimerProps) {
  return (
    <aside
      aria-label="Academic Research Disclaimer"
      className={`rounded-2xl border border-ivory-200 bg-ivory-100/75 text-charcoal-700 ${
        compact ? 'px-5 py-3.5' : 'p-5 sm:p-6'
      }`}
    >
      <div className="flex items-start gap-3">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
        <div className="space-y-1">
          <p className="font-serif text-sm font-semibold text-charcoal-900">
            Academic Research &amp; Educational Prototype
          </p>
          <p className="text-xs sm:text-sm leading-relaxed text-charcoal-600">
            {RESEARCH_DISCLAIMER}
          </p>
        </div>
      </div>
    </aside>
  );
}
