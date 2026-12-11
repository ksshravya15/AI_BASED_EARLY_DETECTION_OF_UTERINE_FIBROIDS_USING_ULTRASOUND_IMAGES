import type { LucideIcon } from 'lucide-react';
import type { ReactNode } from 'react';

interface EmptyStateProps {
  icon?: LucideIcon;
  title: string;
  description?: string;
  action?: ReactNode;
}

export function EmptyState({ icon: Icon, title, description, action }: EmptyStateProps) {
  return (
    <div className="rounded-2xl border border-dashed border-ivory-300 bg-ivory-50/80 p-8 sm:p-10 text-center flex flex-col items-center justify-center gap-3">
      {Icon && (
        <div className="h-11 w-11 rounded-2xl bg-blush-100 border border-blush-200 text-burgundy-700 flex items-center justify-center">
          <Icon className="h-5 w-5" aria-hidden="true" />
        </div>
      )}
      <div className="space-y-1 max-w-md">
        <h4 className="font-serif text-base font-semibold text-charcoal-900">{title}</h4>
        {description && (
          <p className="text-xs sm:text-sm text-charcoal-500 leading-relaxed">{description}</p>
        )}
      </div>
      {action && <div className="pt-1">{action}</div>}
    </div>
  );
}
