import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Award,
  BookOpen,
  CheckCircle2,
  Clock,
  Cpu,
  HardDrive,
  Layers,
  Loader2,
  Play,
  Send,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import PlotlyChart from '../components/PlotlyChart';
import { ErrorBanner, PageHeader, SentimentBadge, SkeletonBlock } from '../components/UIPrimitives';

const TOOLTIP_STYLE = {
  backgroundColor: '#0F172A',
  border: '1px solid rgba(56,189,248,0.35)',
  borderRadius: '12px',
  color: '#F8FAFC',
  fontSize: '12px',
  boxShadow: '0 8px 24px rgba(0,0,0,0.6)',
};
const TOOLTIP_ITEM_STYLE = { color: '#F8FAFC', fontWeight: 600 };
const TOOLTIP_LABEL_STYLE = { color: '#38BDF8', fontWeight: 600, marginBottom: '4px' };

const FALLBACK_MODEL_META = [
  { key: 'naive_bayes', name: 'Naive Bayes (ComplementNB)' },
  { key: 'svm', name: 'SVM (LinearSVC + TF-IDF)' },
  { key: 'lstm', name: 'LSTM (PyTorch Sequence)' },
  { key: 'distilbert', name: 'DistilBERT (Transformers)' },
];

const isSuccessStatus = (s) =>
  ['successfully executed', 'completed', 'trained'].includes(String(s || '').toLowerCase());

function normalizeStatus(status) {
  const s = String(status || '').toLowerCase();
  if (isSuccessStatus(s)) return 'Successfully Executed';
  if (s === 'processing' || s === 'running') return 'Processing';
  if (s === 'failed') return 'Failed';
  return 'Not Run';
}

function StatusBadge({ status }) {
  const s = normalizeStatus(status);
  if (s === 'Successfully Executed') {
    return (
      <span className="badge border-emerald-500/35 bg-emerald-500/15 text-emerald-300">
        <CheckCircle2 className="h-3 w-3" /> Successfully Executed
      </span>
    );
  }
  if (s === 'Processing') {
    return (
      <span className="badge border-cyan-400/45 bg-cyan-500/20 text-cyan-200">
        <Loader2 className="h-3 w-3 animate-spin" /> Processing
      </span>
    );
  }
  if (s === 'Failed') {
    return (
      <span className="badge border-rose-500/35 bg-rose-500/15 text-rose-300">
        <XCircle className="h-3 w-3" /> Failed
      </span>
    );
  }
  return (
    <span className="badge border-slate-500/35 bg-slate-500/10 text-slate-300">
      <AlertCircle className="h-3 w-3" /> Not Run
    </span>
  );
}

export default function ModelsPage({ onNavigateDataset, activeRole }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [training, setTraining] = useState(false);
  const [liveStatus, setLiveStatus] = useState(null);
  const [error, setError] = useState(null);
  const [errFilter, setErrFilter] = useState('all');

  const [includeLstm, setIncludeLstm] = useState(true);
  const [includeDistilbert, setIncludeDistilbert] = useState(true);
  const [maxSamples, setMaxSamples] = useState(12000);
  const [bertSubset, setBertSubset] = useState(500);
  const [bertTrainSize, setBertTrainSize] = useState(1000);
  const [lstmEpochs, setLstmEpochs] = useState(4);
  const [bertEpochs, setBertEpochs] = useState(2);

  const [chartMetric, setChartMetric] = useState('all');
  const [activeGuideKey, setActiveGuideKey] = useState('lstm');
  const [activeClassModelKey, setActiveClassModelKey] = useState(null);

  // 3-Way Live Prediction Comparison state
  const [compareText, setCompareText] = useState(
    'Battery life is incredible and build quality feels premium, but shipping arrived late and packaging was slightly crushed.'
  );
  const [comparing, setComparing] = useState(false);
  const [compareRes, setCompareRes] = useState(null);
  const [compareError, setCompareError] = useState(null);

  const pollRef = useRef(null);

  const fetchCached = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.mlResults();
      setData(res);
      const firstOk = res?.models?.find((m) => isSuccessStatus(m.status));
      if (firstOk) setActiveClassModelKey(res.best_model_key || firstOk.key);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchCached();
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const handleTrain = async () => {
    setTraining(true);
    setError(null);
    setLiveStatus({
      is_running: true,
      progress_pct: 2,
      progress_message: 'Starting leak-free benchmark...',
      models: {
        naive_bayes: 'Processing',
        svm: 'Not Run',
        lstm: 'Not Run',
        distilbert: 'Not Run',
      },
    });

    pollRef.current = setInterval(async () => {
      try {
        const st = await api.mlStatus();
        setLiveStatus(st);
      } catch {}
    }, 800);

    try {
      const res = await api.mlTrain({
        test_size: 0.2,
        max_samples: Number(maxSamples) || 12000,
        include_lstm: includeLstm,
        include_distilbert: includeDistilbert,
        distilbert_max_samples: Number(bertSubset) || 500,
        distilbert_train_samples: Number(bertTrainSize) || 1000,
        lstm_epochs: Number(lstmEpochs) || 4,
        bert_epochs: Number(bertEpochs) || 2,
        actor_role: activeRole,
      });
      setData(res);
      setActiveClassModelKey(res.best_model_key || res.models?.[0]?.key || null);
    } catch (err) {
      setError(err.message);
    } finally {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
      setLiveStatus(null);
      setTraining(false);
    }
  };

  const handleComparePredict = async (e) => {
    e?.preventDefault();
    if (!compareText.trim()) return;
    setComparing(true);
    setCompareError(null);
    try {
      const res = await api.mlComparePredict(compareText.trim());
      setCompareRes(res);
    } catch (err) {
      setCompareError(err.message);
    } finally {
      setComparing(false);
    }
  };

  const displayModels = useMemo(() => {
    const base = data?.models || FALLBACK_MODEL_META.map((m) => ({ ...m, status: 'Not Run' }));
    if (!training || !liveStatus?.models) return base;
    return base.map((m) => ({
      ...m,
      status: liveStatus.models[m.key] || m.status,
    }));
  }, [data, training, liveStatus]);

  const completedModels = useMemo(
    () => (data?.models || []).filter((m) => isSuccessStatus(m.status)),
    [data]
  );

  const metricsChartData = useMemo(
    () =>
      completedModels.map((m) => ({
        name: m.name.replace(/\s*\(.*\)/, ''),
        Accuracy: Number((m.accuracy * 100).toFixed(2)),
        Precision: Number((m.precision_macro * 100).toFixed(2)),
        Recall: Number((m.recall_macro * 100).toFixed(2)),
        'Macro F1': Number((m.macro_f1 * 100).toFixed(2)),
      })),
    [completedModels]
  );

  const timingChartData = useMemo(
    () =>
      completedModels.map((m) => ({
        name: m.name.replace(/\s*\(.*\)/, ''),
        'Training (s)': Number((m.train_time_sec || 0).toFixed(3)),
        'Inference (s)': Number((m.inference_time_sec || 0).toFixed(3)),
      })),
    [completedModels]
  );

  const activeClassModel = useMemo(
    () => completedModels.find((m) => m.key === activeClassModelKey) || completedModels[0] || null,
    [completedModels, activeClassModelKey]
  );

  const guides = data?.algorithm_guides || {};
  const activeGuide = guides[activeGuideKey] || null;

  const filteredErrors = (data?.error_analysis?.samples || []).filter(
    (s) => errFilter === 'all' || s.error_category === errFilter
  );

  return (
    <div>
      <PageHeader
        title="Model Comparison & Error Analysis"
        subtitle="Real execution across Naive Bayes, SVM (TF-IDF), PyTorch Bi-LSTM & Fine-Tuned DistilBERT on the same held-out test set"
        badge={training ? 'Processing...' : 'Same Test Set Verified'}
        actions={
          <button onClick={handleTrain} disabled={training} className="btn-primary text-xs">
            {training ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {training ? 'Processing Models...' : 'Train & Benchmark'}
          </button>
        }
      />

      {/* Training Controls */}
      <div className="glass-card mb-5 space-y-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-slate-300">
              <span>Dataset Samples:</span>
              <select
                value={maxSamples}
                onChange={(e) => setMaxSamples(e.target.value)}
                disabled={training}
                className="rounded-lg border border-white/15 bg-[#09090B] px-2.5 py-1.5 text-white"
              >
                <option value={3000}>3,000</option>
                <option value={6000}>6,000</option>
                <option value={12000}>12,000</option>
                <option value={25000}>25,000</option>
                <option value={50000}>50,000</option>
              </select>
            </label>

            <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-cyan-500/25 bg-cyan-500/[0.06] px-2.5 py-1.5 text-cyan-200">
              <input
                type="checkbox"
                checked={includeLstm}
                disabled={training}
                onChange={(e) => setIncludeLstm(e.target.checked)}
                className="rounded accent-cyan-500"
              />
              Include LSTM (PyTorch)
            </label>

            <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-violet-500/25 bg-violet-500/[0.06] px-2.5 py-1.5 text-violet-200">
              <input
                type="checkbox"
                checked={includeDistilbert}
                disabled={training}
                onChange={(e) => setIncludeDistilbert(e.target.checked)}
                className="rounded accent-violet-500"
              />
              Include DistilBERT (Fine-Tune)
            </label>
          </div>

          <div className="flex items-center gap-1.5 text-[11px] text-emerald-300">
            <ShieldCheck className="h-4 w-4" />
            Real execution • Zero artificial metrics
          </div>
        </div>

        {(includeLstm || includeDistilbert) && (
          <div className="flex flex-wrap items-center gap-4 border-t border-white/10 pt-3 text-[11px] text-slate-300">
            {includeLstm && (
              <label className="flex items-center gap-1.5">
                <span className="text-cyan-300">LSTM Epochs:</span>
                <select
                  value={lstmEpochs}
                  disabled={training}
                  onChange={(e) => setLstmEpochs(e.target.value)}
                  className="rounded border border-white/15 bg-[#09090B] px-2 py-1 text-white"
                >
                  <option value={2}>2</option>
                  <option value={4}>4</option>
                  <option value={6}>6</option>
                </select>
              </label>
            )}
            {includeDistilbert && (
              <>
                <label className="flex items-center gap-1.5">
                  <span className="text-violet-300">DistilBERT Train Subset:</span>
                  <select
                    value={bertTrainSize}
                    disabled={training}
                    onChange={(e) => setBertTrainSize(e.target.value)}
                    className="rounded border border-white/15 bg-[#09090B] px-2 py-1 text-white"
                  >
                    <option value={400}>400 (fastest)</option>
                    <option value={800}>800</option>
                    <option value={1000}>1,000</option>
                    <option value={1500}>1,500</option>
                    <option value={2500}>2,500</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  <span className="text-violet-300">Shared Test Subset:</span>
                  <select
                    value={bertSubset}
                    disabled={training}
                    onChange={(e) => setBertSubset(e.target.value)}
                    className="rounded border border-white/15 bg-[#09090B] px-2 py-1 text-white"
                  >
                    <option value={250}>250</option>
                    <option value={500}>500</option>
                    <option value={1000}>1,000</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  <span className="text-violet-300">Epochs:</span>
                  <select
                    value={bertEpochs}
                    disabled={training}
                    onChange={(e) => setBertEpochs(e.target.value)}
                    className="rounded border border-white/15 bg-[#09090B] px-2 py-1 text-white"
                  >
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                  </select>
                </label>
              </>
            )}
          </div>
        )}

        {/* Live Progress Bar */}
        {training && liveStatus && (
          <div className="space-y-1.5 border-t border-cyan-500/20 pt-3">
            <div className="flex items-center justify-between text-xs text-cyan-200">
              <span className="flex items-center gap-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                {liveStatus.progress_message || 'Processing models...'}
              </span>
              <span className="font-mono font-semibold">{liveStatus.progress_pct || 0}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-gradient-to-r from-blue-500 via-cyan-400 to-violet-500 transition-all duration-300"
                style={{ width: `${Math.max(4, liveStatus.progress_pct || 0)}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="mb-6">
          <ErrorBanner message={error} onRetry={handleTrain} onNavigateDataset={onNavigateDataset} />
        </div>
      )}
      {loading && !data && <SkeletonBlock className="h-96" />}

      {data && (
        <div className="space-y-6">
          {/* Shared Test Dataset & Preprocessing Banner */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="glass-card border-cyan-500/20 bg-cyan-500/[0.04] p-4">
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-cyan-300">
                Text Preprocessing & Feature Engineering Pipeline
              </div>
              <div className="flex flex-wrap gap-1.5">
                {(data.preprocessing_steps || []).map((step) => (
                  <span
                    key={step}
                    className="rounded-lg border border-white/10 bg-black/30 px-2.5 py-1 text-[11px] text-slate-200"
                  >
                    ✓ {step}
                  </span>
                ))}
              </div>
            </div>
            <div className="glass-card border-emerald-500/20 bg-emerald-500/[0.04] p-4 text-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold uppercase tracking-wider text-emerald-300">
                  Shared Evaluation Methodology
                </span>
                {data.split_info?.test_set_id && (
                  <code className="rounded bg-black/35 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                    Test ID: {data.split_info.test_set_id}
                  </code>
                )}
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg bg-black/30 p-2">
                  <div className="text-[10px] text-slate-400">Train Split</div>
                  <div className="mt-0.5 font-bold text-white">
                    {(data.split_info?.train_size || 0).toLocaleString()}
                  </div>
                </div>
                <div className="rounded-lg bg-black/30 p-2">
                  <div className="text-[10px] text-slate-400">Shared Test Set</div>
                  <div className="mt-0.5 font-bold text-emerald-300">
                    {(data.split_info?.test_size || 0).toLocaleString()}
                  </div>
                </div>
                <div className="rounded-lg bg-black/30 p-2">
                  <div className="text-[10px] text-slate-400">Total Used</div>
                  <div className="mt-0.5 font-bold text-cyan-300">
                    {(data.split_info?.total_samples_used || 0).toLocaleString()}
                  </div>
                </div>
              </div>
              <p className="mt-2 text-[11px] text-slate-400">{data.split_info?.labeling_rule}</p>
            </div>
          </div>

          {/* 4-Model Status Cards */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
            {displayModels.map((m) => {
              const norm = normalizeStatus(m.status);
              const isDone = norm === 'Successfully Executed';
              const isWinner = data.best_model_key === m.key && isDone;
              return (
                <div
                  key={m.key}
                  onClick={() => setActiveGuideKey(m.key)}
                  className={`glass-card relative cursor-pointer p-5 transition hover:border-cyan-400/40 ${
                    isWinner ? 'border-cyan-400/50 shadow-glowCyan' : ''
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <Cpu className="h-4 w-4 shrink-0 text-cyan-400" />
                        <h3 className="truncate text-sm font-semibold text-white">{m.name}</h3>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                        <StatusBadge status={norm} />
                        {isWinner && (
                          <span className="badge border-cyan-400/40 bg-cyan-500/20 text-cyan-200">
                            <Award className="h-3 w-3" /> Best
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {m.algorithm_guide?.short_description && (
                    <p className="mt-2.5 text-[11px] leading-relaxed text-slate-400">
                      {m.algorithm_guide.short_description}
                    </p>
                  )}

                  {isDone ? (
                    <div className="mt-3.5 space-y-2">
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div className="rounded-lg bg-white/[0.04] p-2.5">
                          <div className="text-[10px] text-slate-400">Accuracy</div>
                          <div className="mt-0.5 text-lg font-bold text-white">
                            {(m.accuracy * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/[0.04] p-2.5">
                          <div className="text-[10px] text-slate-400">Macro F1</div>
                          <div className="mt-0.5 text-lg font-bold text-cyan-300">
                            {(m.macro_f1 * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/[0.04] p-2.5">
                          <div className="text-[10px] text-slate-400">Precision</div>
                          <div className="mt-0.5 font-semibold text-emerald-300">
                            {(m.precision_macro * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/[0.04] p-2.5">
                          <div className="text-[10px] text-slate-400">Recall</div>
                          <div className="mt-0.5 font-semibold text-violet-300">
                            {(m.recall_macro * 100).toFixed(2)}%
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-black/30 px-2.5 py-1.5 text-[11px] text-slate-300">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3 text-cyan-400" /> Train: <strong>{m.train_time_sec}s</strong>
                        </span>
                        <span>
                          Infer: <strong>{m.inference_time_sec}s</strong>
                        </span>
                      </div>
                      {(m.key === 'lstm' || m.key === 'distilbert') && m.saved && (
                        <div className="inline-flex items-center gap-1 text-[10px] text-emerald-300">
                          <HardDrive className="h-3 w-3" /> Checkpoint saved on disk
                        </div>
                      )}
                    </div>
                  ) : (
                    <div
                      className={`mt-4 rounded-xl border border-dashed p-3 text-xs leading-relaxed ${
                        norm === 'Failed'
                          ? 'border-rose-500/35 bg-rose-500/[0.06] text-rose-200'
                          : norm === 'Processing'
                          ? 'border-cyan-400/35 bg-cyan-500/[0.06] text-cyan-200'
                          : 'border-white/15 bg-black/25 text-slate-400'
                      }`}
                    >
                      {norm === 'Processing'
                        ? liveStatus?.progress_message || 'Currently executing on shared split...'
                        : m.reason || 'Toggle ON and click Train & Benchmark to run.'}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* 3-Way Live Prediction Comparison */}
          <div className="glass-card border-violet-500/25 p-6">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-2 text-base font-semibold text-white">
                  <Sparkles className="h-4 w-4 text-violet-400" />
                  Live Prediction Comparison (Existing vs LSTM vs DistilBERT)
                </h3>
                <p className="text-xs text-slate-400">
                  Enter any Amazon review to compare real predicted sentiment, confidence score, probability distribution, and execution time side-by-side
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5 text-[11px]">
                {[
                  'Battery life is incredible, but delivery arrived late and box was crushed.',
                  'Absolute garbage, stopped working after 2 days and customer service refused refund.',
                  'Worth every penny! Great build quality, fast shipping, and works perfectly.',
                ].map((ex, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setCompareText(ex)}
                    className="rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-300 hover:border-cyan-400/40 hover:text-white"
                  >
                    Sample {idx + 1}
                  </button>
                ))}
              </div>
            </div>

            <form onSubmit={handleComparePredict} className="mb-4 flex flex-col gap-3 sm:flex-row">
              <input
                value={compareText}
                onChange={(e) => setCompareText(e.target.value)}
                placeholder="Type or paste an Amazon product review to compare all 3 models..."
                className="input-dark flex-1 text-xs"
              />
              <button
                type="submit"
                disabled={comparing || !compareText.trim()}
                className="btn-primary shrink-0 text-xs"
              >
                {comparing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                {comparing ? 'Comparing...' : 'Compare Predictions'}
              </button>
            </form>

            {compareError && (
              <div className="mb-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                {compareError}
              </div>
            )}

            {compareRes?.models && (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {compareRes.models.map((cm) => (
                  <div
                    key={cm.key}
                    className="rounded-xl border border-white/10 bg-[#09090B]/70 p-4 text-xs"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="font-semibold text-white">{cm.model_name}</div>
                        {cm.trained_info && (
                          <div className="mt-0.5 text-[10px] text-slate-400">{cm.trained_info}</div>
                        )}
                      </div>
                      {cm.available && <SentimentBadge label={cm.predicted_label} />}
                    </div>

                    {cm.available ? (
                      <div className="mt-3 space-y-2.5">
                        <div className="flex items-baseline justify-between">
                          <div>
                            <span className="text-[10px] text-slate-400">Confidence</span>
                            <div className="text-2xl font-bold text-white">
                              {(cm.confidence * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div className="text-right">
                            <span className="text-[10px] text-slate-400">Exec Time</span>
                            <div className="font-mono text-sm font-semibold text-cyan-300">
                              {cm.execution_time_ms} ms
                            </div>
                          </div>
                        </div>
                        <div className="space-y-1.5">
                          {['Negative', 'Neutral', 'Positive'].map((cls) => {
                            const pct = Number(((cm.probabilities?.[cls] || 0) * 100).toFixed(1));
                            const barCol =
                              cls === 'Positive'
                                ? 'bg-emerald-400'
                                : cls === 'Negative'
                                ? 'bg-rose-400'
                                : 'bg-amber-400';
                            return (
                              <div key={cls}>
                                <div className="mb-0.5 flex justify-between text-[10px]">
                                  <span className="text-slate-300">{cls}</span>
                                  <span className="font-mono text-slate-200">{pct}%</span>
                                </div>
                                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                                  <div className={`h-full rounded-full ${barCol}`} style={{ width: `${pct}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <p className="mt-3 rounded-lg border border-dashed border-white/15 bg-black/30 p-3 text-[11px] text-amber-200">
                        {cm.reason}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Interactive Performance Charts */}
          {completedModels.length > 0 && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <div className="glass-card p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Model Performance Comparison (%)</h3>
                    <p className="text-xs text-slate-400">Same test set ({(data.split_info?.test_size || 0).toLocaleString()} reviews)</p>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {['all', 'Accuracy', 'Macro F1', 'Precision', 'Recall'].map((met) => (
                      <button
                        key={met}
                        onClick={() => setChartMetric(met)}
                        className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                          chartMetric === met
                            ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                            : 'border-white/10 text-slate-400 hover:text-white'
                        }`}
                      >
                        {met === 'all' ? 'All' : met}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="name" stroke="#94A3B8" fontSize={12} />
                      <YAxis domain={[0, 100]} stroke="#94A3B8" fontSize={11} unit="%" />
                      <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      {(chartMetric === 'all' || chartMetric === 'Accuracy') && (
                        <Bar dataKey="Accuracy" fill="#3B82F6" radius={[6, 6, 0, 0]} />
                      )}
                      {(chartMetric === 'all' || chartMetric === 'Macro F1') && (
                        <Bar dataKey="Macro F1" fill="#06B6D4" radius={[6, 6, 0, 0]} />
                      )}
                      {(chartMetric === 'all' || chartMetric === 'Precision') && (
                        <Bar dataKey="Precision" fill="#10B981" radius={[6, 6, 0, 0]} />
                      )}
                      {(chartMetric === 'all' || chartMetric === 'Recall') && (
                        <Bar dataKey="Recall" fill="#8B5CF6" radius={[6, 6, 0, 0]} />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="glass-card p-5">
                <div className="mb-3">
                  <h3 className="text-sm font-semibold text-white">Training vs Inference Time (Seconds)</h3>
                  <p className="text-xs text-slate-400">Real measured wall-clock execution time</p>
                </div>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={timingChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="name" stroke="#94A3B8" fontSize={12} />
                      <YAxis stroke="#94A3B8" fontSize={11} unit="s" />
                      <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="Training (s)" fill="#F59E0B" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="Inference (s)" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Side-by-Side Comparison Matrix Table */}
          <div className="glass-card p-5">
            <h3 className="mb-1 text-sm font-semibold text-white">4-Algorithm Comparison Matrix</h3>
            <p className="mb-4 text-xs text-slate-400">
              All executed models evaluated on the same held-out test set — “—” indicates Not Run / Failed
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Algorithm</th>
                    <th className="pb-2.5 pr-4">Status</th>
                    <th className="pb-2.5 pr-4 text-right">Accuracy</th>
                    <th className="pb-2.5 pr-4 text-right">Precision</th>
                    <th className="pb-2.5 pr-4 text-right">Recall</th>
                    <th className="pb-2.5 pr-4 text-right">Macro F1</th>
                    <th className="pb-2.5 pr-4 text-right">Train (s)</th>
                    <th className="pb-2.5 pr-4 text-right">Infer (s)</th>
                    <th className="pb-2.5 text-right">Test N</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {displayModels.map((m) => {
                    const done = isSuccessStatus(m.status);
                    return (
                      <tr key={m.key} className="hover:bg-white/[0.03]">
                        <td className="whitespace-nowrap py-2.5 pr-4 font-medium text-white">{m.name}</td>
                        <td className="whitespace-nowrap py-2.5 pr-4"><StatusBadge status={m.status} /></td>
                        <td className="py-2.5 pr-4 text-right font-mono text-slate-200">{done ? `${(m.accuracy * 100).toFixed(2)}%` : '—'}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-emerald-300">{done ? `${(m.precision_macro * 100).toFixed(2)}%` : '—'}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-violet-300">{done ? `${(m.recall_macro * 100).toFixed(2)}%` : '—'}</td>
                        <td className="py-2.5 pr-4 text-right font-mono font-semibold text-cyan-300">{done ? `${(m.macro_f1 * 100).toFixed(2)}%` : '—'}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-amber-300">{done ? `${m.train_time_sec}s` : '—'}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-slate-300">{done ? `${m.inference_time_sec}s` : '—'}</td>
                        <td className="py-2.5 text-right font-mono text-slate-400">
                          {done ? (m.test_samples_evaluated || data.split_info?.test_size || '—').toLocaleString() : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Per-Class Breakdown */}
          {activeClassModel?.per_class && (
            <div className="glass-card p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-violet-400" />
                  <h3 className="text-sm font-semibold text-white">Per-Class Classification Breakdown</h3>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {completedModels.map((m) => (
                    <button
                      key={m.key}
                      onClick={() => setActiveClassModelKey(m.key)}
                      className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                        activeClassModel.key === m.key
                          ? 'border-violet-400/50 bg-violet-500/20 text-violet-200'
                          : 'border-white/10 text-slate-400 hover:text-white'
                      }`}
                    >
                      {m.name}
                    </button>
                  ))}
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {Object.entries(activeClassModel.per_class).map(([cls, vals]) => (
                  <div key={cls} className="rounded-xl border border-white/10 bg-white/[0.03] p-4 text-xs">
                    <div className="mb-2 flex items-center justify-between">
                      <SentimentBadge label={cls} />
                      <span className="text-slate-400">Support: <strong className="text-white">{vals.support.toLocaleString()}</strong></span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-center">
                      <div className="rounded-lg bg-black/30 p-2">
                        <div className="text-[10px] text-slate-400">Precision</div>
                        <div className="mt-0.5 font-semibold text-emerald-300">{(vals.precision * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-lg bg-black/30 p-2">
                        <div className="text-[10px] text-slate-400">Recall</div>
                        <div className="mt-0.5 font-semibold text-violet-300">{(vals.recall * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-lg bg-black/30 p-2">
                        <div className="text-[10px] text-slate-400">F1 Score</div>
                        <div className="mt-0.5 font-bold text-cyan-300">{(vals.f1 * 100).toFixed(1)}%</div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Confusion Matrices */}
          {completedModels.length > 0 && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              {completedModels.map((m) => (
                <div key={m.key} className="glass-card p-5">
                  <h3 className="mb-1 text-sm font-semibold text-white">{m.name} — Confusion Matrix</h3>
                  <p className="mb-2 text-xs text-slate-400">{m.notes}</p>
                  <PlotlyChart
                    className="h-[300px] w-full"
                    data={[
                      {
                        type: 'heatmap',
                        z: m.confusion_matrix,
                        x: m.labels,
                        y: m.labels,
                        colorscale: [
                          [0, '#0B1120'],
                          [0.5, '#1D4ED8'],
                          [1, '#06B6D4'],
                        ],
                        text: m.confusion_matrix.map((row) => row.map((v) => String(v))),
                        texttemplate: '%{text}',
                        textfont: { color: '#FFFFFF', size: 13 },
                        showscale: true,
                      },
                    ]}
                    layout={{
                      xaxis: { title: 'Predicted Class' },
                      yaxis: { title: 'True Class', autorange: 'reversed' },
                      margin: { t: 24, r: 20, b: 50, l: 75 },
                    }}
                  />
                </div>
              ))}
            </div>
          )}

          {/* Working Principles of Each Algorithm */}
          {Object.keys(guides).length > 0 && (
            <div className="glass-card p-6">
              <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                <div>
                  <h3 className="flex items-center gap-2 text-base font-semibold text-white">
                    <BookOpen className="h-4 w-4 text-cyan-400" />
                    How Each Algorithm Performs Sentiment Analysis
                  </h3>
                  <p className="text-xs text-slate-400">
                    Click any algorithm to inspect its working principle, steps, math, strengths, and limitations
                  </p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {FALLBACK_MODEL_META.map((m) => (
                    <button
                      key={m.key}
                      onClick={() => setActiveGuideKey(m.key)}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs transition ${
                        activeGuideKey === m.key
                          ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                          : 'border-white/10 bg-white/[0.03] text-slate-400 hover:text-white'
                      }`}
                    >
                      {m.name.split(' ')[0]}
                    </button>
                  ))}
                </div>
              </div>

              {activeGuide && (
                <div className="space-y-4 rounded-2xl border border-white/10 bg-[#09090B]/60 p-5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h4 className="text-base font-bold text-white">{activeGuide.title}</h4>
                      <p className="mt-0.5 text-cyan-300">{activeGuide.family}</p>
                    </div>
                    <StatusBadge
                      status={displayModels.find((m) => m.key === activeGuideKey)?.status || 'Not Run'}
                    />
                  </div>
                  <p className="leading-relaxed text-slate-200">{activeGuide.working_principle}</p>
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-4">
                      <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-cyan-400">
                        Step-by-Step Pipeline on Amazon Reviews
                      </div>
                      <ol className="space-y-1.5 text-slate-300">
                        {activeGuide.steps.map((st, idx) => (
                          <li key={idx} className="flex gap-2">
                            <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-cyan-500/20 text-[10px] font-bold text-cyan-300">
                              {idx + 1}
                            </span>
                            <span>{st}</span>
                          </li>
                        ))}
                      </ol>
                    </div>
                    <div className="space-y-3">
                      <div className="rounded-xl border border-violet-500/25 bg-violet-500/[0.05] p-3.5">
                        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                          Core Mathematical Formulation
                        </div>
                        <p className="font-mono text-[11px] leading-relaxed text-violet-100">
                          {activeGuide.formula}
                        </p>
                      </div>
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                        <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/[0.04] p-3">
                          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">Strengths</div>
                          <ul className="space-y-1 text-[11px] text-slate-300">
                            {activeGuide.strengths.map((s) => <li key={s}>• {s}</li>)}
                          </ul>
                        </div>
                        <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.04] p-3">
                          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-amber-300">Limitations</div>
                          <ul className="space-y-1 text-[11px] text-slate-300">
                            {activeGuide.limitations.map((l) => <li key={l}>• {l}</li>)}
                          </ul>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Error Analysis */}
          <div className="glass-card p-6">
            <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
              <div>
                <h3 className="text-base font-semibold text-white">Error Analysis — Misclassified Reviews</h3>
                <p className="text-xs text-slate-400">
                  {data.error_analysis?.source_model} • {(data.error_analysis?.total_errors || 0).toLocaleString()} errors out of{' '}
                  {(data.error_analysis?.total_test || 0).toLocaleString()} held-out test samples
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                {['all', ...Object.keys(data.error_analysis?.category_counts || {})].map((cat) => (
                  <button
                    key={cat}
                    onClick={() => setErrFilter(cat)}
                    className={`rounded-lg border px-2.5 py-1 text-xs capitalize transition ${
                      errFilter === cat
                        ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                        : 'border-white/10 bg-white/[0.03] text-slate-400 hover:text-white'
                    }`}
                  >
                    {cat.replace(/_/g, ' ')}
                    {cat !== 'all' ? ` (${data.error_analysis.category_counts[cat]})` : ''}
                  </button>
                ))}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Review Snippet</th>
                    <th className="pb-2.5 pr-4">True</th>
                    <th className="pb-2.5 pr-4">Predicted</th>
                    <th className="pb-2.5 pr-4">Category</th>
                    <th className="pb-2.5 text-right">Polarity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {filteredErrors.slice(0, 40).map((row, idx) => (
                    <tr key={idx} className="hover:bg-white/[0.03]">
                      <td className="max-w-md py-3 pr-4 text-slate-200">{row.text}</td>
                      <td className="py-3 pr-4"><SentimentBadge label={row.true_label} /></td>
                      <td className="py-3 pr-4"><SentimentBadge label={row.predicted_label} /></td>
                      <td className="py-3 pr-4">
                        <span className="badge border-white/15 bg-white/[0.05] capitalize text-slate-300">
                          {row.error_category.replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td className="py-3 text-right font-mono text-cyan-300">
                        {row.vader_polarity >= 0 ? '+' : ''}
                        {row.vader_polarity.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
