import React, { useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  FileDown,
  FlaskConical,
  Layers,
  Loader2,
  ShieldCheck,
  Users,
  X,
} from 'lucide-react';
import { api } from '../services/api';
import { PageHeader } from '../components/UIPrimitives';

const TEAM = [
  {
    name: 'Rajvardhan Lalitkumar Yadav',
    role: 'Big Data Lead',
    focus: 'PySpark DataFrame & MLlib pipeline, Parquet caching, tokenization, partitions & scalable aggregations.',
    accent: 'from-blue-500/20 to-cyan-500/10 border-blue-500/30',
    icon: Database,
  },
  {
    name: 'Aryan Pradeep Singh',
    role: 'Hypothesis Testing Lead',
    focus: 'Pearson & Spearman correlation, ANOVA / Kruskal-Wallis assumption testing, sampling & 95% confidence intervals.',
    accent: 'from-cyan-500/20 to-teal-500/10 border-cyan-500/30',
    icon: FlaskConical,
  },
  {
    name: 'Vaibhav Saroj Sharma',
    role: 'AI/ML Lead',
    focus: 'VADER polarity, Aspect-Based Sentiment Analysis, leak-free Naive Bayes, SVM, LSTM & DistilBERT benchmarks.',
    accent: 'from-violet-500/20 to-fuchsia-500/10 border-violet-500/30',
    icon: Cpu,
  },
  {
    name: 'Darshan Rajmal Jain',
    role: 'ISM & Documentation Lead',
    focus: 'SHA-256 pseudonymization, PII redaction, fake-review anomaly matrix, RBAC audit logs & PDF executive reporting.',
    accent: 'from-emerald-500/20 to-cyan-500/10 border-emerald-500/30',
    icon: ShieldCheck,
  },
];

const ARCH_STEPS = [
  { title: 'Ingestion & Privacy', sub: 'KaggleHub / CSV / JSON → SHA-256 + PII Mask' },
  { title: 'Big Data Engine', sub: 'PySpark MLlib / Pandas Fallback → Parquet' },
  { title: 'Analytics Core', sub: 'SciPy Stats • VADER • ABSA • NB/SVM/LSTM/BERT' },
  { title: 'ISM & Audit Layer', sub: 'Risk Matrix • Anomaly Queue • SQLite Audit' },
  { title: 'Presentation', sub: 'FastAPI /docs • React 9-Module SaaS • ReportLab PDF' },
];

const TECH_STACK = [
  'FastAPI', 'Uvicorn', 'Pydantic', 'PySpark', 'Pandas', 'NumPy',
  'PyArrow (Parquet)', 'SciPy', 'Statsmodels', 'Scikit-learn', 'VADER',
  'ReportLab', 'SQLite', 'React 18', 'Vite', 'Tailwind CSS',
  'Framer Motion', 'Recharts', 'Plotly.js', 'Lucide Icons',
];

export default function ReportsPage({ activeRole }) {
  const [generating, setGenerating] = useState(false);
  const [pdfUrl, setPdfUrl] = useState(null);
  const [pdfSizeKb, setPdfSizeKb] = useState(null);
  const [statusMsg, setStatusMsg] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  const [showPreview, setShowPreview] = useState(false);

  const handleGeneratePdf = async (previewOnly = false) => {
    setGenerating(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await fetch(api.pdfReportUrl(activeRole));
      if (!res.ok) {
        let detail = `Failed to generate PDF (HTTP ${res.status})`;
        try {
          const j = await res.json();
          detail = j.detail || detail;
        } catch {}
        throw new Error(detail);
      }
      const blob = await res.blob();
      const sizeKb = (blob.size / 1024).toFixed(1);
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
      const objectUrl = URL.createObjectURL(blob);
      setPdfUrl(objectUrl);
      setPdfSizeKb(sizeKb);

      if (previewOnly) {
        setShowPreview(true);
        setStatusMsg(`Executive PDF generated (${sizeKb} KB) — preview open below.`);
      } else {
        const a = document.createElement('a');
        a.href = objectUrl;
        a.download = 'amazon_review_intelligence_report.pdf';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setStatusMsg(`Downloaded amazon_review_intelligence_report.pdf (${sizeKb} KB).`);
      }
    } catch (err) {
      setErrorMsg(err.message || 'Unable to generate PDF report.');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Reports & About Project"
        subtitle="Executive PDF export, system architecture, dataset citation, and Group 10 team credits"
        badge="Group 10 Mini Project"
        actions={
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => handleGeneratePdf(true)}
              disabled={generating}
              className="btn-secondary text-xs"
            >
              <Eye className="h-4 w-4 text-cyan-400" />
              Preview PDF
            </button>
            <button
              onClick={() => handleGeneratePdf(false)}
              disabled={generating}
              className="btn-primary text-xs"
            >
              {generating ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileDown className="h-4 w-4" />}
              {generating ? 'Generating...' : 'Download PDF Report'}
            </button>
          </div>
        }
      />

      {statusMsg && (
        <div className="mb-4 flex items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          <span className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {statusMsg}
          </span>
          {pdfUrl && (
            <button
              onClick={() => setShowPreview((p) => !p)}
              className="font-semibold text-cyan-300 underline hover:text-cyan-200"
            >
              {showPreview ? 'Hide Preview' : 'Open Preview'}
            </button>
          )}
        </div>
      )}

      {errorMsg && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {errorMsg}
        </div>
      )}

      {/* Executive PDF Banner */}
      <div className="glass-card mb-6 flex flex-col gap-4 border-cyan-500/25 bg-gradient-to-r from-blue-600/15 via-cyan-500/10 to-violet-600/15 p-6 md:flex-row md:items-center md:justify-between">
        <div>
          <h2 className="text-lg font-bold text-white">One-Click Executive PDF Summary</h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-300">
            Compiles live KPIs, Big Data cleaning metrics, Pearson/Spearman & ANOVA/Kruskal-Wallis hypothesis tests,
            95% CIs, ABSA sentiment breakdown, leak-free ML model comparison, and ISM risk findings using ReportLab.
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2">
          <button
            onClick={() => handleGeneratePdf(true)}
            disabled={generating}
            className="btn-secondary"
          >
            <Eye className="h-4 w-4 text-cyan-300" /> Preview
          </button>
          <button
            onClick={() => handleGeneratePdf(false)}
            disabled={generating}
            className="btn-primary"
          >
            {generating ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileDown className="h-4 w-4" />}
            {generating ? 'Generating PDF...' : 'Generate PDF'}
          </button>
        </div>
      </div>

      {/* Inline PDF Preview Panel */}
      {showPreview && pdfUrl && (
        <div className="glass-card mb-6 overflow-hidden border-cyan-400/35">
          <div className="flex items-center justify-between border-b border-white/10 bg-[#0F172A] px-4 py-2.5 text-xs">
            <span className="font-semibold text-white">
              amazon_review_intelligence_report.pdf {pdfSizeKb ? `(${pdfSizeKb} KB)` : ''}
            </span>
            <div className="flex items-center gap-2">
              <a
                href={pdfUrl}
                download="amazon_review_intelligence_report.pdf"
                className="btn-primary py-1 text-xs"
              >
                <FileDown className="h-3.5 w-3.5" /> Save PDF
              </a>
              <button
                onClick={() => setShowPreview(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-white/10 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
          <iframe
            src={pdfUrl}
            title="Executive PDF Summary Preview"
            className="h-[640px] w-full bg-white"
          />
        </div>
      )}

      {/* Group 10 Team & Roles */}
      <div className="mb-6">
        <div className="mb-3 flex items-center gap-2">
          <Users className="h-4 w-4 text-cyan-400" />
          <h3 className="text-base font-semibold text-white">Group 10 Team & Roles</h3>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {TEAM.map((member) => {
            const Icon = member.icon;
            return (
              <div
                key={member.name}
                className={`glass-card bg-gradient-to-br p-5 ${member.accent}`}
              >
                <div className="flex items-start gap-3.5">
                  <div className="rounded-xl border border-white/15 bg-black/30 p-2.5 text-white">
                    <Icon className="h-5 w-5" />
                  </div>
                  <div>
                    <h4 className="text-base font-bold text-white">{member.name}</h4>
                    <span className="mt-1 inline-block rounded-full border border-white/15 bg-white/10 px-2.5 py-0.5 text-xs font-medium text-cyan-200">
                      {member.role}
                    </span>
                    <p className="mt-2.5 text-xs leading-relaxed text-slate-300">
                      {member.focus}
                    </p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Architecture Flow */}
      <div className="glass-card mb-6 p-6">
        <div className="mb-4 flex items-center gap-2">
          <Layers className="h-4 w-4 text-violet-400" />
          <h3 className="text-base font-semibold text-white">End-to-End Platform Architecture</h3>
        </div>
        <div className="flex flex-col items-stretch gap-3 lg:flex-row lg:items-center">
          {ARCH_STEPS.map((step, idx) => (
            <React.Fragment key={step.title}>
              <div className="flex-1 rounded-xl border border-white/10 bg-white/[0.04] p-4">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-cyan-400">
                  Stage {idx + 1}
                </div>
                <div className="mt-1 text-sm font-semibold text-white">{step.title}</div>
                <div className="mt-1 text-[11px] leading-relaxed text-slate-400">{step.sub}</div>
              </div>
              {idx < ARCH_STEPS.length - 1 && (
                <ArrowRight className="hidden h-4 w-4 shrink-0 text-slate-500 lg:block" />
              )}
            </React.Fragment>
          ))}
        </div>
      </div>

      {/* Tech Stack & Dataset Citation */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card p-6">
          <h3 className="mb-3 text-sm font-semibold text-white">Technology Stack</h3>
          <div className="flex flex-wrap gap-2">
            {TECH_STACK.map((t) => (
              <span
                key={t}
                className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs text-slate-200"
              >
                {t}
              </span>
            ))}
          </div>
        </div>
        <div className="glass-card p-6">
          <h3 className="mb-3 text-sm font-semibold text-white">Dataset Citation</h3>
          <p className="text-xs leading-relaxed text-slate-300">
            <strong>Primary Dataset:</strong> Amazon Reviews 2018 Full Dataset (
            <code className="rounded bg-white/10 px-1.5 py-0.5 text-cyan-300">
              rogate16/amazon-reviews-2018-full-dataset
            </code>
            ), retrieved dynamically via KaggleHub with support for custom CSV, TSV, JSON, JSONL, and Parquet uploads.
          </p>
          <p className="mt-3 text-xs leading-relaxed text-slate-400">
            All metrics, hypothesis tests, ML benchmarks, ABSA distributions, and ISM risk indicators are computed dynamically
            from the loaded dataset with zero hardcoded dummy metrics.
          </p>
        </div>
      </div>
    </div>
  );
}
