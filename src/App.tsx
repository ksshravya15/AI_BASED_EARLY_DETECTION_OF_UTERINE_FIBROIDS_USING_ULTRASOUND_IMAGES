import { useCallback, useEffect, useState } from 'react';
import { AboutPage } from './components/AboutPage';
import { ExplainableAIPage } from './components/ExplainableAIPage';
import { HistoryPage } from './components/HistoryPage';
import { ModelPerformancePage } from './components/ModelPerformancePage';
import { NewAnalysisPage } from './components/NewAnalysisPage';
import { OverviewPage } from './components/OverviewPage';
import { ResultsPage } from './components/ResultsPage';
import { RobustnessPage } from './components/RobustnessPage';
import { SidebarShell } from './components/SidebarShell';
import { fibrolensApi } from './services/api';
import type {
  AnalysisRecord,
  AppPage,
  DashboardStats,
  HealthStatus,
  PerformanceData,
} from './types/fibrolens';

export default function App() {
  const [page, setPage] = useState<AppPage>('overview');
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [history, setHistory] = useState<AnalysisRecord[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [performance, setPerformance] = useState<PerformanceData | null>(null);
  const [performanceLoading, setPerformanceLoading] = useState(true);
  const [selectedResult, setSelectedResult] = useState<AnalysisRecord | null>(null);
  const [selectedPreviewUrl, setSelectedPreviewUrl] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    setStatsLoading(true);
    setHistoryLoading(true);
    try {
      const [healthRes, statsRes, historyRes] = await Promise.all([
        fibrolensApi.getHealth(),
        fibrolensApi.getDashboardStats(),
        fibrolensApi.getHistory(),
      ]);
      setHealth(healthRes);
      setStats(statsRes);
      setHistory(historyRes.items);
    } catch {
      // Keep graceful state if backend is still starting up
    } finally {
      setStatsLoading(false);
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
    (async () => {
      setPerformanceLoading(true);
      try {
        const perf = await fibrolensApi.getModelPerformance();
        setPerformance(perf);
      } catch {
        setPerformance(null);
      } finally {
        setPerformanceLoading(false);
      }
    })();
  }, [refreshAll]);

  // Poll backend health until FastAPI finishes importing TensorFlow and loading both models
  useEffect(() => {
    if (health?.models_loaded) return;
    const timer = window.setInterval(async () => {
      try {
        const healthRes = await fibrolensApi.getHealth();
        setHealth(healthRes);
        if (healthRes.models_loaded) {
          refreshAll();
        }
      } catch {
        // Backend is still starting up; retry on next tick
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, [health?.models_loaded, refreshAll]);

  const handleNavigate = (target: AppPage) => {
    setPage(target);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleAnalysisComplete = async (record: AnalysisRecord, previewUrl: string) => {
    setSelectedResult(record);
    setSelectedPreviewUrl(previewUrl);
    await refreshAll();
    setPage('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSelectResult = (record: AnalysisRecord) => {
    setSelectedResult(record);
    setSelectedPreviewUrl(record.image_thumbnail);
    setPage('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleDeleteRecord = async (id: number) => {
    await fibrolensApi.deleteHistoryItem(id);
    if (selectedResult?.id === id) {
      setSelectedResult(null);
      setSelectedPreviewUrl(null);
    }
    await refreshAll();
  };

  return (
    <SidebarShell currentPage={page} health={health} onNavigate={handleNavigate}>
      {page === 'overview' && (
        <OverviewPage
          stats={stats}
          statsLoading={statsLoading}
          health={health}
          performance={performance}
          onNavigate={handleNavigate}
          onSelectResult={handleSelectResult}
        />
      )}
      {page === 'new-analysis' && (
        <NewAnalysisPage health={health} onAnalysisComplete={handleAnalysisComplete} />
      )}
      {page === 'history' && (
        <HistoryPage
          history={history}
          loading={historyLoading}
          onNavigate={handleNavigate}
          onViewResult={handleSelectResult}
          onDeleteRecord={handleDeleteRecord}
        />
      )}
      {page === 'performance' && (
        <ModelPerformancePage performance={performance} loading={performanceLoading} />
      )}
      {page === 'explainable-ai' && (
        <ExplainableAIPage
          history={history}
          health={health}
          onNavigate={handleNavigate}
          onViewResult={handleSelectResult}
        />
      )}
      {page === 'robustness' && <RobustnessPage health={health} />}
      {page === 'about' && <AboutPage />}
      {page === 'results' && selectedResult && (
        <ResultsPage
          record={selectedResult}
          previewUrl={selectedPreviewUrl}
          onNavigate={handleNavigate}
        />
      )}
    </SidebarShell>
  );
}