import React from 'react';
import { motion } from 'framer-motion';
import { AlertCircle, ArrowRight, Database, Sparkles } from 'lucide-react';

export function PageHeader({ title, subtitle, badge, actions }) {
  return (
    <div className="mb-6 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
      <div>
        <div className="mb-1.5 flex items-center gap-2.5">
          <h1 className="bg-gradient-to-r from-white via-slate-100 to-cyan-200 bg-clip-text text-2xl font-bold tracking-tight text-transparent md:text-3xl">
            {title}
          </h1>
          {badge && (
            <span className="badge border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
              <Sparkles className="h-3 w-3" />
              {badge}
            </span>
          )}
        </div>
        {subtitle && <p className="text-sm text-slate-400">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
    </div>
  );
}

export function KpiCard({ title, value, subtitle, icon: Icon, accent = 'cyan', badge }) {
  const accentMap = {
    cyan: 'from-cyan-500/20 to-blue-500/10 text-cyan-300 border-cyan-500/20',
    blue: 'from-blue-500/20 to-indigo-500/10 text-blue-300 border-blue-500/20',
    emerald: 'from-emerald-500/20 to-teal-500/10 text-emerald-300 border-emerald-500/20',
    rose: 'from-rose-500/20 to-orange-500/10 text-rose-300 border-rose-500/20',
    amber: 'from-amber-500/20 to-yellow-500/10 text-amber-300 border-amber-500/20',
    violet: 'from-violet-500/20 to-fuchsia-500/10 text-violet-300 border-violet-500/20',
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="glass-card-hover relative overflow-hidden p-5"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold tracking-tight text-white">{value}</span>
            {badge && (
              <span className="badge border-emerald-500/30 bg-emerald-500/15 text-emerald-300">
                {badge}
              </span>
            )}
          </div>
          {subtitle && <p className="mt-1.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`rounded-xl border bg-gradient-to-br p-2.5 ${accentMap[accent] || accentMap.cyan}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </motion.div>
  );
}

export function SkeletonBlock({ className = 'h-32 w-full' }) {
  return <div className={`animate-pulse rounded-2xl border border-white/5 bg-white/[0.04] ${className}`} />;
}

export function ErrorBanner({ message, onNavigateDataset, onRetry }) {
  const needsData =
    typeof message === 'string' &&
    (message.toLowerCase().includes('clean') ||
      message.toLowerCase().includes('dataset') ||
      message.toLowerCase().includes('loaded'));

  return (
    <div className="glass-card border-amber-500/30 bg-amber-500/[0.06] p-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/15 p-2 text-amber-300">
            {needsData ? <Database className="h-5 w-5" /> : <AlertCircle className="h-5 w-5" />}
          </div>
          <div>
            <h3 className="text-sm font-semibold text-amber-200">
              {needsData ? 'Dataset Required' : 'Something went wrong'}
            </h3>
            <p className="mt-1 text-sm text-slate-300">{message}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {onRetry && (
            <button onClick={onRetry} className="btn-secondary text-xs">
              Retry
            </button>
          )}
          {onNavigateDataset && needsData && (
            <button onClick={onNavigateDataset} className="btn-primary text-xs">
              Open Dataset Manager <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function SentimentBadge({ label }) {
  const l = (label || '').toLowerCase();
  if (l === 'positive') {
    return <span className="badge border-emerald-500/30 bg-emerald-500/15 text-emerald-300">Positive</span>;
  }
  if (l === 'negative') {
    return <span className="badge border-rose-500/30 bg-rose-500/15 text-rose-300">Negative</span>;
  }
  return <span className="badge border-amber-500/30 bg-amber-500/15 text-amber-300">Neutral</span>;
}

export function RoleBadge({ role }) {
  const r = (role || 'System').toLowerCase();
  const cls =
    r === 'admin'
      ? 'border-violet-500/35 bg-violet-500/15 text-violet-300'
      : r === 'analyst'
      ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
      : r === 'viewer'
      ? 'border-slate-500/35 bg-slate-500/15 text-slate-300'
      : 'border-blue-500/35 bg-blue-500/15 text-blue-300';
  return <span className={`badge ${cls}`}>{role || 'System'}</span>;
}
