import React, { useEffect, useState } from 'react';
import {
  Activity,
  Brain,
  ChevronLeft,
  ChevronRight,
  Database,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Search,
  ShieldAlert,
  Sparkles,
  Table2,
  X,
} from 'lucide-react';
import { api } from './services/api';
import CommandPalette from './components/CommandPalette';
import RawDatasetModal from './components/RawDatasetModal';
import CodeExplorerModal from './components/CodeExplorerModal';
import OverviewPage from './pages/OverviewPage';
import BigDataPage from './pages/BigDataPage';
import HypothesisPage from './pages/HypothesisPage';
import SentimentAbsaPage from './pages/SentimentAbsaPage';
import ModelsPage from './pages/ModelsPage';
import ExplorerPage from './pages/ExplorerPage';
import IsmPage from './pages/IsmPage';
import DatasetPage from './pages/DatasetPage';
import ReportsPage from './pages/ReportsPage';
import AiAssistantWidget from './components/AiAssistantWidget';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview & Scale', description: '150K+ KPIs & sentiment charts', icon: LayoutDashboard },
  { id: 'bigdata', label: 'Big Data Pipeline', description: 'Text, word frequencies & ratings', icon: Activity },
  { id: 'hypothesis', label: 'Hypothesis Testing', description: 'Correlation, ANOVA/KW & 95% CIs', icon: FlaskConical },
  { id: 'absa', label: 'Sentiment & ABSA', description: 'Hybrid analyzer & product aspects', icon: Brain },
  { id: 'models', label: 'ML Models & Errors', description: 'NB, SVM, LSTM, BERT, F1 & errors', icon: Sparkles },
  { id: 'explorer', label: 'Review Explorer', description: 'Search & filter up to 150K rows', icon: Table2 },
  { id: 'ism', label: 'ISM, Privacy & Policy', description: 'Fake risk, privacy, policy & integrity', icon: ShieldAlert },
  { id: 'dataset', label: 'Dataset Manager', description: 'KaggleHub, upload & schema map', icon: Database },
  { id: 'reports', label: 'Reports & Team', description: 'PDF export & Group 10 credits', icon: FileText },
];

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [rawModalOpen, setRawModalOpen] = useState(false);
  const [codeModalOpen, setCodeModalOpen] = useState(false);
  const [activeRole, setActiveRole] = useState('Admin');
  const [health, setHealth] = useState(null);

  const fetchHealth = async () => {
    try {
      const h = await api.health();
      setHealth(h);
    } catch {
      setHealth({ status: 'offline', dataset_loaded: false, cleaned_ready: false });
    }
  };

  useEffect(() => {
    fetchHealth();
    const timer = setInterval(fetchHealth, 30000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if (e.key === 'Escape') {
        setPaletteOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const openPdf = async () => {
    try {
      const res = await fetch(api.pdfReportUrl(activeRole));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const objectUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objectUrl;
      a.download = 'amazon_review_intelligence_report.pdf';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 10000);
    } catch {
      setActivePage('reports');
    }
  };

  const renderPage = () => {
    const goDataset = () => setActivePage('dataset');
    switch (activePage) {
      case 'overview':
        return <OverviewPage onNavigateDataset={goDataset} />;
      case 'bigdata':
        return <BigDataPage onNavigateDataset={goDataset} />;
      case 'hypothesis':
        return <HypothesisPage onNavigateDataset={goDataset} />;
      case 'absa':
        return <SentimentAbsaPage onNavigateDataset={goDataset} />;
      case 'models':
        return <ModelsPage onNavigateDataset={goDataset} activeRole={activeRole} />;
      case 'explorer':
        return <ExplorerPage onNavigateDataset={goDataset} activeRole={activeRole} />;
      case 'ism':
        return <IsmPage onNavigateDataset={goDataset} activeRole={activeRole} />;
      case 'dataset':
        return <DatasetPage onDatasetChanged={fetchHealth} activeRole={activeRole} />;
      case 'reports':
        return <ReportsPage activeRole={activeRole} />;
      default:
        return <OverviewPage onNavigateDataset={goDataset} />;
    }
  };

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-white/[0.08] px-4 py-4">
        <div className={`flex items-center gap-3 overflow-hidden ${collapsed ? 'justify-center' : ''}`}>
          <div className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-[#070B12] shadow-glowCyan">
            <img
              src="/brand-logo.jpg?v=1"
              alt="Amazon Review Intel Logo"
              className="h-full w-full scale-[1.28] object-cover"
            />
          </div>
          {!collapsed && (
            <div className="truncate">
              <div className="truncate text-sm font-bold tracking-tight text-white">
                Amazon Review Intel
              </div>
              <div className="text-[10px] font-medium uppercase tracking-widest text-cyan-400">
                Group 10 SaaS
              </div>
            </div>
          )}
        </div>
        <button
          onClick={() => setMobileOpen(false)}
          className="rounded-lg p-1 text-slate-400 hover:bg-white/10 lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-2.5 py-4">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => {
                setActivePage(item.id);
                setMobileOpen(false);
              }}
              title={collapsed ? item.label : undefined}
              className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-xs font-medium transition ${
                active
                  ? 'border border-cyan-500/30 bg-gradient-to-r from-blue-500/20 via-cyan-500/15 to-violet-500/15 text-white shadow-glowCyan'
                  : 'border border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-100'
              } ${collapsed ? 'justify-center' : ''}`}
            >
              <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-cyan-300' : 'text-slate-400 group-hover:text-cyan-300'}`} />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      <div className="hidden border-t border-white/[0.08] p-3 lg:block">
        <button
          onClick={() => setCollapsed((c) => !c)}
          className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] py-2 text-xs text-slate-400 transition hover:bg-white/[0.08] hover:text-white"
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <><ChevronLeft className="h-4 w-4" /><span>Collapse</span></>}
        </button>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen text-slate-100">
      {/* Desktop Sidebar */}
      <aside
        className={`sticky top-0 hidden h-screen shrink-0 border-r border-white/[0.08] bg-[#0B1120]/85 backdrop-blur-xl transition-all duration-200 lg:block ${
          collapsed ? 'w-[72px]' : 'w-[252px]'
        }`}
      >
        {sidebarContent}
      </aside>

      {/* Mobile Sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 h-full w-64 border-r border-white/10 bg-[#0B1120]">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-white/[0.08] bg-[#09090B]/80 px-4 py-3 backdrop-blur-xl md:px-6">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-xl border border-white/10 bg-white/[0.04] p-2 text-slate-300 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <button
              onClick={() => setPaletteOpen(true)}
              className="flex items-center gap-3 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-slate-400 transition hover:border-cyan-400/40 hover:text-slate-200"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Search or jump to module...</span>
              <kbd className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                ⌘K
              </kbd>
            </button>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href="https://github.com/Rajvardhan-21/Amazon-Review-Intelligence"
              target="_blank"
              rel="noopener noreferrer"
              title="Open GitHub Repository (Rajvardhan-21/Amazon-Review-Intelligence)"
              aria-label="Open GitHub Repository"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-white/20 bg-white/[0.06] text-white transition hover:scale-105 hover:border-cyan-400/60 hover:bg-white/[0.12] hover:text-cyan-200"
            >
              <svg viewBox="0 0 24 24" className="h-[18px] w-[18px] fill-current" aria-hidden="true">
                <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
              </svg>
            </a>

            <button
              onClick={() => setCodeModalOpen(true)}
              title="Browse & Download Entire Source Code"
              className="flex h-8 w-8 items-center justify-center overflow-hidden rounded-full border border-rose-400/50 bg-white shadow-[0_0_16px_rgba(244,63,94,0.35)] transition hover:scale-105 hover:border-rose-300"
            >
              <img
                src="/source-code-logo.jpg?v=1"
                alt="Source Code"
                className="h-full w-full object-contain"
              />
            </button>

            <button
              onClick={() => setRawModalOpen(true)}
              title="Click to view original ingested dataset"
              className="hidden items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[11px] transition hover:border-emerald-400/50 hover:bg-emerald-500/10 sm:flex"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === 'ok'
                    ? health?.cleaned_ready
                      ? 'bg-emerald-400'
                      : 'bg-amber-400'
                    : 'bg-rose-500'
                }`}
              />
              <span className="text-slate-200">
                {health?.status === 'ok'
                  ? health?.cleaned_ready
                    ? 'Dataset Ready'
                    : health?.dataset_loaded
                    ? 'Needs Cleaning'
                    : 'API Online'
                  : 'API Offline'}
              </span>
            </button>

            <select
              value={activeRole}
              onChange={(e) => setActiveRole(e.target.value)}
              title="Simulated RBAC Role"
              className="rounded-xl border border-white/10 bg-[#0B1120] px-2.5 py-1.5 text-xs font-medium text-cyan-200 outline-none focus:border-cyan-400/50"
            >
              <option value="Admin">Role: Admin</option>
              <option value="Analyst">Role: Analyst</option>
              <option value="Viewer">Role: Viewer</option>
            </select>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 md:px-6 lg:px-8">
          {renderPage()}
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        navItems={NAV_ITEMS}
        onSelect={setActivePage}
        onOpenPdf={openPdf}
      />

      <AiAssistantWidget activeRole={activeRole} />

      <RawDatasetModal
        open={rawModalOpen}
        onClose={() => setRawModalOpen(false)}
        activeRole={activeRole}
        onOpenDatasetManager={() => setActivePage('dataset')}
      />

      <CodeExplorerModal
        open={codeModalOpen}
        onClose={() => setCodeModalOpen(false)}
        activeRole={activeRole}
      />
    </div>
  );
}
