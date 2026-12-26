import React, { useEffect, useState } from 'react';
import { Brain, RefreshCw, Send, Sparkles } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import { ErrorBanner, PageHeader, SentimentBadge, SkeletonBlock } from '../components/UIPrimitives';

const TOOLTIP_STYLE = {
  backgroundColor: '#0F172A',
  border: '1px solid rgba(56,189,248,0.35)',
  borderRadius: '12px',
  color: '#F8FAFC',
  fontSize: '12px',
};
const TOOLTIP_ITEM_STYLE = { color: '#F8FAFC', fontWeight: 600 };
const TOOLTIP_LABEL_STYLE = { color: '#38BDF8', fontWeight: 600 };

const SAMPLE_REVIEWS = [
  'Battery life is amazing and build quality feels solid, though delivery was slightly late and the box arrived damaged.',
  'Terrible durability! It broke after two days and customer service refused my refund. Totally overpriced.',
  'Great value for money, fast Prime shipping, sturdy packaging, and works perfectly every day.',
];

export default function SentimentAbsaPage({ onNavigateDataset }) {
  const [text, setText] = useState(SAMPLE_REVIEWS[0]);
  const [analysis, setAnalysis] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);

  const [absa, setAbsa] = useState(null);
  const [absaLoading, setAbsaLoading] = useState(true);
  const [absaError, setAbsaError] = useState(null);

  const runAnalyze = async (inputText = text) => {
    if (!inputText.trim()) return;
    setAnalyzing(true);
    try {
      const res = await api.analyzeSentiment(inputText);
      setAnalysis(res);
    } catch (err) {
      alert(err.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const loadAbsa = async () => {
    setAbsaLoading(true);
    setAbsaError(null);
    try {
      const res = await api.absa(25000);
      setAbsa(res);
    } catch (err) {
      setAbsaError(err.message);
    } finally {
      setAbsaLoading(false);
    }
  };

  useEffect(() => {
    runAnalyze(SAMPLE_REVIEWS[0]);
    loadAbsa();
  }, []);

  const renderHighlighted = () => {
    if (!analysis) return null;
    const posSet = new Set(analysis.trigger_words.positive.map((w) => w.word.toLowerCase()));
    const negSet = new Set(analysis.trigger_words.negative.map((w) => w.word.toLowerCase()));
    const parts = analysis.text.split(/(\b[A-Za-z']+\b)/g);
    return (
      <p className="rounded-xl border border-white/10 bg-black/30 p-4 text-sm leading-relaxed text-slate-200">
        {parts.map((tok, i) => {
          const low = tok.toLowerCase();
          if (posSet.has(low)) {
            return (
              <span key={i} className="rounded bg-emerald-500/25 px-1 py-0.5 font-medium text-emerald-200">
                {tok}
              </span>
            );
          }
          if (negSet.has(low)) {
            return (
              <span key={i} className="rounded bg-rose-500/25 px-1 py-0.5 font-medium text-rose-200">
                {tok}
              </span>
            );
          }
          return <span key={i}>{tok}</span>;
        })}
      </p>
    );
  };

  return (
    <div>
      <PageHeader
        title="AI Sentiment & ABSA Studio"
        subtitle="Compare lexicon polarity [-1, 1] vs calibrated ML confidence [0, 1] and dissect product aspect sentiment"
        badge="VADER + ML + ABSA"
      />

      {/* Live Review Analyzer */}
      <div className="glass-card mb-6 p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Brain className="h-4 w-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-white">Live Review Analyzer</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_REVIEWS.map((s, idx) => (
              <button
                key={idx}
                onClick={() => {
                  setText(s);
                  runAnalyze(s);
                }}
                className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-cyan-400/40 hover:text-cyan-200"
              >
                Sample {idx + 1}
              </button>
            ))}
          </div>
        </div>

        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste any customer review to inspect polarity, ML probability, trigger words, and product aspects..."
          className="input-dark mb-3 resize-none"
        />
        <div className="flex justify-end">
          <button onClick={() => runAnalyze()} disabled={analyzing || !text.trim()} className="btn-primary text-xs">
            <Send className="h-3.5 w-3.5" />
            {analyzing ? 'Analyzing...' : 'Analyze Review'}
          </button>
        </div>

        {analysis && (
          <div className="mt-5 space-y-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              {/* VADER Polarity */}
              <div className="rounded-xl border border-cyan-500/25 bg-cyan-500/[0.05] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                    VADER Polarity {analysis.vader.scale}
                  </span>
                  <SentimentBadge label={analysis.vader.label} />
                </div>
                <div className="mt-2 text-3xl font-bold text-white">
                  {analysis.vader.polarity >= 0 ? '+' : ''}
                  {analysis.vader.polarity.toFixed(4)}
                </div>
                <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className={`h-full rounded-full transition-all ${
                      analysis.vader.polarity >= 0.08
                        ? 'bg-emerald-400'
                        : analysis.vader.polarity <= -0.08
                        ? 'bg-rose-400'
                        : 'bg-amber-400'
                    }`}
                    style={{ width: `${((analysis.vader.polarity + 1) / 2) * 100}%` }}
                  />
                </div>
                <p className="mt-2 text-[11px] text-slate-400">{analysis.vader.note}</p>
              </div>

              {/* ML Probability / Confidence */}
              <div className="rounded-xl border border-violet-500/25 bg-violet-500/[0.05] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                    ML Confidence [0, 1]
                  </span>
                  <SentimentBadge label={analysis.ml.predicted_label} />
                </div>
                {analysis.ml.available ? (
                  <>
                    <div className="mt-2 text-3xl font-bold text-white">
                      {(analysis.ml.confidence * 100).toFixed(1)}%
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
                      {Object.entries(analysis.ml.class_probabilities).map(([cls, prob]) => (
                        <span key={cls} className="rounded-md bg-white/[0.06] px-2 py-0.5 text-slate-200">
                          {cls}: {(prob * 100).toFixed(1)}%
                        </span>
                      ))}
                    </div>
                    <p className="mt-2 text-[11px] text-slate-400">
                      {analysis.ml.model_name}
                    </p>
                  </>
                ) : (
                  <p className="mt-3 text-xs text-slate-400">{analysis.ml.note}</p>
                )}
              </div>

              {/* Hybrid Consensus Verdict */}
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.05] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                    Hybrid Consensus
                  </span>
                  <SentimentBadge label={analysis.hybrid?.verdict || analysis.vader.label} />
                </div>
                <div className="mt-2 text-3xl font-bold text-white">
                  {(analysis.hybrid?.score ?? analysis.vader.polarity) >= 0 ? '+' : ''}
                  {(analysis.hybrid?.score ?? analysis.vader.polarity).toFixed(4)}
                </div>
                <p className="mt-2 text-[11px] text-slate-400">
                  {analysis.hybrid?.note || 'Weighted ensemble of ML probability + contrast-aware VADER.'}
                </p>
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-xs font-medium text-slate-400">
                Trigger Words Highlighted (green = positive driver, red = negative driver)
              </div>
              {renderHighlighted()}
            </div>

            {analysis.aspects.length > 0 && (
              <div>
                <div className="mb-2 text-xs font-medium text-slate-400">Detected Product Aspects</div>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
                  {analysis.aspects.map((asp) => (
                    <div key={asp.aspect} className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold capitalize text-white">{asp.aspect}</span>
                        <SentimentBadge label={asp.sentiment} />
                      </div>
                      <div className="mt-1 font-mono text-xs text-cyan-300">
                        Polarity: {asp.polarity >= 0 ? '+' : ''}
                        {asp.polarity.toFixed(3)}
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-[11px] text-slate-400">“{asp.evidence}”</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Dataset-level ABSA */}
      <div className="glass-card p-6">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <Sparkles className="h-4 w-4 text-violet-400" />
              Dataset Aspect-Based Sentiment Breakdown (ABSA)
            </h2>
            <p className="text-xs text-slate-400">
              {absa ? `Sentence-level polarity across ${absa.total_analyzed.toLocaleString()} reviews` : 'Core product aspects'}
            </p>
          </div>
          <button onClick={loadAbsa} className="btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${absaLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {absaError && (
          <ErrorBanner message={absaError} onRetry={loadAbsa} onNavigateDataset={onNavigateDataset} />
        )}
        {absaLoading && <SkeletonBlock className="h-80" />}

        {!absaLoading && !absaError && absa && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={absa.aspects} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                    <YAxis type="category" dataKey="aspect_title" width={120} stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="positive" name="Positive" stackId="s" fill="#10B981" />
                    <Bar dataKey="neutral" name="Neutral" stackId="s" fill="#F59E0B" />
                    <Bar dataKey="negative" name="Negative" stackId="s" fill="#EF4444" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={absa.aspects}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis dataKey="aspect_title" stroke="#94A3B8" fontSize={11} angle={-22} textAnchor="end" height={58} />
                    <YAxis domain={[-1, 1]} stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Bar dataKey="avg_polarity" name="Avg Polarity" radius={[6, 6, 0, 0]}>
                      {absa.aspects.map((a) => (
                        <Cell key={a.aspect} fill={a.avg_polarity >= 0 ? '#06B6D4' : '#F43F5E'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Aspect</th>
                    <th className="pb-2.5 pr-4 text-right">Mentions</th>
                    <th className="pb-2.5 pr-4 text-right">Positive %</th>
                    <th className="pb-2.5 pr-4 text-right">Neutral %</th>
                    <th className="pb-2.5 pr-4 text-right">Negative %</th>
                    <th className="pb-2.5 pr-4 text-right">Avg Polarity</th>
                    <th className="pb-2.5 text-right">Avg Rating</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {absa.aspects.map((a) => (
                    <tr key={a.aspect} className="hover:bg-white/[0.03]">
                      <td className="py-2.5 pr-4 font-medium text-white">{a.aspect_title}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-200">{a.mentions.toLocaleString()}</td>
                      <td className="py-2.5 pr-4 text-right text-emerald-300">{a.positive_pct}%</td>
                      <td className="py-2.5 pr-4 text-right text-amber-300">{a.neutral_pct}%</td>
                      <td className="py-2.5 pr-4 text-right text-rose-300">{a.negative_pct}%</td>
                      <td className="py-2.5 pr-4 text-right font-mono text-cyan-300">
                        {a.avg_polarity >= 0 ? '+' : ''}
                        {a.avg_polarity.toFixed(3)}
                      </td>
                      <td className="py-2.5 text-right text-amber-200">{a.avg_rating.toFixed(2)}★</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
