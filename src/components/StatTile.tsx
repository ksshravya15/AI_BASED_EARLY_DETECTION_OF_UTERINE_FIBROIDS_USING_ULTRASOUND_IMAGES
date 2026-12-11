import type { LucideIcon } from 'lucide-react';

export type StatTone = 'blush' | 'sage' | 'lavender' | 'rose' | 'ivory';

interface StatTileProps {
  title: string;
  value: string | number;
  note?: string;
  icon?: LucideIcon;
  tone?: StatTone;
}

const ICON_TONES: Record<StatTone, string> = {
  blush: 'bg-blush-100 text-burgundy-700 border-blush-200',
  sage: 'bg-sage-50 text-sage-600 border-sage-200',
  lavender: 'bg-lavender-50 text-lavender-600 border-lavender-200',
  rose: 'bg-dusty-100 text-dusty-600 border-dusty-300/60',
  ivory: 'bg-ivory-100 text-charcoal-700 border-ivory-200',
};

export function StatTile({ title, value, note, icon: Icon, tone = 'blush' }: StatTileProps) {
  return (
    <div className="care-card p-5 flex items-start justify-between gap-3">
      <div className="space-y-1.5 min-w-0">
        <p className="text-xs font-medium text-charcoal-500">{title}</p>
        <p className="text-2xl font-serif font-semibold text-charcoal-900 tracking-tight tabular-nums">
          {value}
        </p>
        {note && <p className="text-xs text-charcoal-500 truncate">{note}</p>}
      </div>
      {Icon && (
        <div
          className={`h-10 w-10 rounded-xl border flex items-center justify-center shrink-0 ${ICON_TONES[tone]}`}
        >
          <Icon className="h-4 w-4" aria-hidden="true" />
        </div>
      )}
    </div>
  );
}
