import { Clock, Eye, FileImage, Loader2, ScanSearch, Search, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { AnalysisRecord, AppPage } from '../types/fibrolens';
import { formatModelScore, formatTimestamp } from '../utils/validation';
import { EmptyState } from './EmptyState';

interface HistoryPageProps {
  history: AnalysisRecord[];
  loading: boolean;
  onNavigate: (page: AppPage) => void;
  onViewResult: (record: AnalysisRecord) => void;
  onDeleteRecord: (id: number) => Promise<void>;
}

type HistoryFilter = 'all' | 'Fibroid' | 'Non-Fibroid' | 'unsuitable';

export function HistoryPage({
  history,
  loading,
  onNavigate,
  onViewResult,
  onDeleteRecord,
}: HistoryPageProps) {
  const [filter, setFilter] = useState<HistoryFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<number | null>(null);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return history.filter((item) => {
      if (filter === 'Fibroid' && item.classification !== 'Fibroid') return false;
      if (filter === 'Non-Fibroid' && item.classification !== 'Non-Fibroid') return false;
      if (filter === 'unsuitable' && item.suitable) return false;
      if (q && !item.filename.toLowerCase().includes(q) && !String(item.id).includes(q)) {
        return false;
      }
      return true;
    });
  }, [history, filter, searchQuery]);

  const handleConfirmDelete = async (id: number) => {
    setDeletingId(id);
    try {
      await onDeleteRecord(id);
    } finally {
      setDeletingId(null);
      setConfirmDeleteId(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Filter & Search Bar */}
      <section className="care-card p-4 flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div
          className="flex flex-wrap items-center gap-1 rounded-xl bg-ivory-50 p-1 border border-ivory-200"
          role="tablist"
          aria-label="Filter predictions by classification"
        >
          {(
            [
              { id: 'all', label: 'All Records' },
              { id: 'Fibroid', label: 'Fibroid' },
              { id: 'Non-Fibroid', label: 'Non-Fibroid' },
              { id: 'unsuitable', label: 'Unsuitable' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={filter === tab.id}
              onClick={() => setFilter(tab.id)}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                filter === tab.id
                  ? 'bg-blush-100 text-burgundy-800 border border-blush-200'
                  : 'text-charcoal-600 hover:text-charcoal-900 border border-transparent'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="relative w-full md:w-72">
          <Search
            className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-charcoal-400"
            aria-hidden="true"
          />
          <label htmlFor="history-search" className="sr-only">
            Search by analysis ID or filename
          </label>
          <input
            id="history-search"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search filename or ID..."
            className="w-full rounded-xl border border-ivory-200 bg-ivory-50 py-2 pl-10 pr-3 text-sm text-charcoal-900 placeholder:text-charcoal-400 focus:border-dusty-300 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blush-200"
          />
        </div>
      </section>

      {loading ? (
        <div className="care-card flex items-center justify-center gap-2 py-16 text-sm text-charcoal-500">
          <Loader2 className="h-4 w-4 animate-spin text-burgundy-700" aria-hidden="true" />
          <span>Loading SQLite analysis records...</span>
        </div>
      ) : filteredItems.length === 0 ? (
        <EmptyState
          icon={FileImage}
          title={history.length === 0 ? 'No Analysis Records Yet' : 'No Matching Records'}
          description={
            history.length === 0
              ? 'Run an ultrasound scan in New Analysis to store predictions, scores, and Grad-CAM outputs in SQLite.'
              : 'Adjust your search query or classification filter to view other recorded screenings.'
          }
          action={
            history.length === 0 ? (
              <button
                type="button"
                onClick={() => onNavigate('new-analysis')}
                className="btn-burgundy text-xs py-2.5 px-4"
              >
                <ScanSearch className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Analyze First Image</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  setFilter('all');
                  setSearchQuery('');
                }}
                className="btn-ivory text-xs py-2 px-4"
              >
                Reset Filters
              </button>
            )
          }
        />
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
          {filteredItems.map((item) => {
            const isFibroid = item.suitable && item.classification === 'Fibroid';
            const isNonFibroid = item.suitable && item.classification === 'Non-Fibroid';
            const statusTone = isFibroid
              ? 'bg-blush-50 border-blush-200 text-burgundy-800'
              : isNonFibroid
                ? 'bg-sage-50 border-sage-200 text-sage-700'
                : 'bg-ivory-100 border-ivory-200 text-charcoal-700';

            return (
              <article
                key={item.id}
                className="care-card-interactive overflow-hidden flex flex-col justify-between"
              >
                <div>
                  <div className="p-3 pb-0">
                    <div className="aspect-[4/3] overflow-hidden rounded-xl border border-ivory-200 bg-charcoal-900">
                      {item.gradcam_overlay || item.image_thumbnail ? (
                        <img
                          src={item.gradcam_overlay || item.image_thumbnail || ''}
                          alt={`Scan thumbnail for ${item.filename}`}
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center text-charcoal-400">
                          <FileImage className="h-7 w-7" aria-hidden="true" />
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="p-5 space-y-3">
                    <div className={`rounded-xl border px-3 py-2 flex items-center justify-between gap-2 ${statusTone}`}>
                      <span className="font-serif text-sm font-semibold">
                        {item.suitable ? item.classification : 'Unsuitable (Rejected)'}
                      </span>
                      <span className="font-mono text-xs tabular-nums">#{item.id}</span>
                    </div>

                    <div>
                      <p className="truncate font-serif text-base font-semibold text-charcoal-900">
                        {item.filename}
                      </p>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-charcoal-500">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" aria-hidden="true" />
                          <span>{formatTimestamp(item.created_at)}</span>
                        </span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">
                          Score: {formatModelScore(item.model_score)}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="px-5 pb-5 pt-3 border-t border-ivory-200 flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onViewResult(item)}
                    aria-label={`View details #${item.id}`}
                    className="btn-burgundy text-xs py-2 px-3.5"
                  >
                    <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>View Details</span>
                  </button>

                  {confirmDeleteId === item.id ? (
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={deletingId === item.id}
                        onClick={() => handleConfirmDelete(item.id)}
                        className="rounded-xl bg-burgundy-700 px-3 py-2 text-xs font-semibold text-white hover:bg-burgundy-800 disabled:opacity-50 whitespace-nowrap"
                      >
                        {deletingId === item.id ? 'Deleting...' : 'Confirm'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="btn-ivory text-xs py-2 px-3"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(item.id)}
                      aria-label={`Delete record #${item.id}`}
                      className="btn-blush text-xs py-2 px-3"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Delete</span>
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
