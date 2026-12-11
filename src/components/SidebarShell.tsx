import {
  Activity,
  BarChart3,
  History,
  Info,
  Layers,
  LayoutDashboard,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  ScanLine,
  ScanSearch,
  ShieldCheck,
  X,
} from 'lucide-react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { type ReactNode, useState } from 'react';
import type { AppPage, HealthStatus } from '../types/fibrolens';
import { formatCurrentDate } from '../utils/validation';

interface SidebarShellProps {
  currentPage: AppPage;
  health: HealthStatus | null;
  onNavigate: (page: AppPage) => void;
  children: ReactNode;
}

const NAV_ITEMS: Array<{
  id: Exclude<AppPage, 'results'>;
  label: string;
  subtitle: string;
  icon: typeof LayoutDashboard;
}> = [
  {
    id: 'overview',
    label: 'Overview',
    subtitle: 'Screening workspace, live counts, and Hybrid U-Net + Swin status',
    icon: LayoutDashboard,
  },
  {
    id: 'new-analysis',
    label: 'New Analysis',
    subtitle: 'Stage 1 suitability screening, binary classification, and Grad-CAM',
    icon: ScanLine,
  },
  {
    id: 'history',
    label: 'Analysis History',
    subtitle: 'Recorded uterine ultrasound screening results in SQLite',
    icon: History,
  },
  {
    id: 'performance',
    label: 'Model Performance',
    subtitle: 'Saved Colab test split metrics, confusion matrix, and evaluation plots',
    icon: BarChart3,
  },
  {
    id: 'explainable-ai',
    label: 'Explainable AI',
    subtitle: 'U-Net GradientTape saliency maps and interactive comparison slider',
    icon: Layers,
  },
  {
    id: 'robustness',
    label: 'Robustness Testing',
    subtitle: 'Perturbation stability, mask Dice/IoU, and prediction consistency',
    icon: ShieldCheck,
  },
  {
    id: 'about',
    label: 'About FibroLens',
    subtitle: 'System architecture, two-stage Keras models, and research scope',
    icon: Info,
  },
];

export function SidebarShell({
  currentPage,
  health,
  onNavigate,
  children,
}: SidebarShellProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const activeNavId = currentPage === 'results' ? 'new-analysis' : currentPage;
  const activeMeta = NAV_ITEMS.find((n) => n.id === activeNavId) || NAV_ITEMS[0];

  const pageTitle = currentPage === 'results' ? 'Analysis Results & Grad-CAM' : activeMeta.label;
  const pageSubtitle =
    currentPage === 'results'
      ? 'Suitability gate, hybrid binary output, and U-Net GradientTape explainability'
      : activeMeta.subtitle;

  const currentDate = formatCurrentDate();
  const modelsLoaded = Boolean(health?.suitability_model_loaded && health?.hybrid_model_loaded);

  const handleNav = (id: AppPage) => {
    setMobileOpen(false);
    onNavigate(id);
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-ivory-50 text-charcoal-900 flex">
        {/* Desktop Collapsible Workspace Sidebar */}
        <aside
          aria-label="Primary Sidebar Navigation"
          className={`hidden lg:flex flex-col bg-white border-r border-ivory-200 sticky top-0 h-screen shrink-0 transition-all duration-200 ${
            collapsed ? 'w-[78px]' : 'w-64'
          }`}
        >
          <div className="h-16 px-4 flex items-center justify-between border-b border-ivory-200">
            <button
              type="button"
              aria-label="FibroLens AI Overview"
              onClick={() => handleNav('overview')}
              className="flex items-center gap-2.5 overflow-hidden text-left whitespace-nowrap focus-visible:outline-2 focus-visible:outline-burgundy-700"
            >
              <span className="h-9 w-9 rounded-xl bg-burgundy-700 text-white flex items-center justify-center shrink-0 shadow-sm">
                <Activity className="h-4 w-4" aria-hidden="true" />
              </span>
              {!collapsed && (
                <span className="font-serif text-lg font-semibold text-charcoal-900 tracking-tight">
                  FibroLens AI
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={() => setCollapsed((prev) => !prev)}
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              className="p-1.5 rounded-xl text-charcoal-500 hover:bg-ivory-100 hover:text-charcoal-900 transition-colors"
            >
              {collapsed ? (
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              ) : (
                <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </div>

          <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeNavId === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  title={collapsed ? item.label : undefined}
                  aria-current={active ? 'page' : undefined}
                  className={`flex w-full items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-blush-100 text-burgundy-800 border border-blush-200/80'
                      : 'text-charcoal-600 hover:bg-ivory-100 hover:text-charcoal-900 border border-transparent'
                  } ${collapsed ? 'justify-center px-0' : ''}`}
                >
                  <Icon
                    className={`h-4 w-4 shrink-0 ${active ? 'text-burgundy-700' : 'text-charcoal-500'}`}
                    aria-hidden="true"
                  />
                  {!collapsed && <span className="truncate">{item.label}</span>}
                </button>
              );
            })}
          </nav>

          {!collapsed && (
            <div className="p-4 border-t border-ivory-200">
              <div className="rounded-xl bg-ivory-50 border border-ivory-200 p-3.5 space-y-1.5">
                <p className="text-xs font-semibold text-charcoal-800">System Status</p>
                <p className="text-[11px] text-charcoal-600 font-mono">
                  Suitability:{' '}
                  <span className={health?.suitability_model_loaded ? 'text-sage-700' : 'text-burgundy-700'}>
                    {health?.suitability_model_loaded ? 'Loaded' : 'Not Loaded'}
                  </span>
                </p>
                <p className="text-[11px] text-charcoal-600 font-mono">
                  Hybrid Model:{' '}
                  <span className={health?.hybrid_model_loaded ? 'text-sage-700' : 'text-burgundy-700'}>
                    {health?.hybrid_model_loaded ? 'Loaded' : 'Not Loaded'}
                  </span>
                </p>
                <p className="text-[11px] text-charcoal-500 pt-0.5">
                  {modelsLoaded
                    ? 'Python Keras runtime active'
                    : health
                      ? 'Model loading issue detected'
                      : 'Waiting for Python backend...'}
                </p>
                {health?.error && (
                  <p className="text-[10px] leading-snug text-burgundy-700 break-words pt-1">
                    {health.error}
                  </p>
                )}
              </div>
            </div>
          )}
        </aside>

        {/* Mobile Drawer */}
        <AnimatePresence>
          {mobileOpen && (
            <div className="fixed inset-0 z-50 flex lg:hidden">
              <motion.button
                type="button"
                aria-label="Close navigation drawer"
                onClick={() => setMobileOpen(false)}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="fixed inset-0 bg-charcoal-900/35 backdrop-blur-xs"
              />
              <motion.aside
                initial={{ x: -272 }}
                animate={{ x: 0 }}
                exit={{ x: -272 }}
                transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
                className="relative z-10 w-68 max-w-[82vw] h-full bg-white border-r border-ivory-200 flex flex-col shadow-lifted"
              >
                <div className="h-16 px-4 flex items-center justify-between border-b border-ivory-200">
                  <div className="flex items-center gap-2.5">
                    <span className="h-9 w-9 rounded-xl bg-burgundy-700 text-white flex items-center justify-center shrink-0">
                      <Activity className="h-4 w-4" aria-hidden="true" />
                    </span>
                    <span className="font-serif text-lg font-semibold text-charcoal-900">
                      FibroLens AI
                    </span>
                  </div>
                  <button
                    type="button"
                    aria-label="Close navigation menu"
                    onClick={() => setMobileOpen(false)}
                    className="p-2 rounded-xl text-charcoal-500 hover:bg-ivory-100"
                  >
                    <X className="h-5 w-5" />
                  </button>
                </div>

                <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
                  {NAV_ITEMS.map((item) => {
                    const Icon = item.icon;
                    const active = activeNavId === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => handleNav(item.id)}
                        aria-current={active ? 'page' : undefined}
                        className={`flex w-full items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors whitespace-nowrap ${
                          active
                            ? 'bg-blush-100 text-burgundy-800 border border-blush-200/80'
                            : 'text-charcoal-600 hover:bg-ivory-100 hover:text-charcoal-900'
                        }`}
                      >
                        <Icon
                          className={`h-4 w-4 shrink-0 ${active ? 'text-burgundy-700' : 'text-charcoal-500'}`}
                          aria-hidden="true"
                        />
                        <span>{item.label}</span>
                      </button>
                    );
                  })}
                </nav>
              </motion.aside>
            </div>
          )}
        </AnimatePresence>

        {/* Main Content Area */}
        <div className="flex-1 min-w-0 flex flex-col">
          <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-ivory-200">
            <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex items-center justify-between gap-4">
              <div className="flex items-center gap-3 min-w-0">
                <button
                  type="button"
                  onClick={() => setMobileOpen(true)}
                  aria-label="Open navigation menu"
                  className="lg:hidden p-2 rounded-xl border border-ivory-200 bg-white text-charcoal-800 hover:bg-ivory-100 shrink-0"
                >
                  <Menu className="h-5 w-5" />
                </button>
                <div className="min-w-0">
                  <h1 className="text-lg sm:text-xl font-serif font-semibold text-charcoal-900 truncate">
                    {pageTitle}
                  </h1>
                  <p className="hidden sm:block text-xs text-charcoal-500 truncate">
                    {pageSubtitle}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3 shrink-0">
                <time className="hidden md:inline font-mono text-xs text-charcoal-500 tabular-nums whitespace-nowrap">
                  {currentDate}
                </time>
                <button
                  type="button"
                  onClick={() => handleNav('new-analysis')}
                  className="btn-burgundy text-xs sm:text-sm py-2 px-3.5"
                >
                  <ScanSearch className="h-4 w-4" aria-hidden="true" />
                  <span className="hidden sm:inline">Upload Ultrasound</span>
                  <span className="sm:hidden">Analyze</span>
                </button>
              </div>
            </div>
          </header>

          <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
            <AnimatePresence mode="wait">
              <motion.div
                key={currentPage}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
              >
                {children}
              </motion.div>
            </AnimatePresence>
          </main>
        </div>
      </div>
    </MotionConfig>
  );
}