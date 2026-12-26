import React, { useEffect, useState } from 'react';
import {
  Clock,
  Cpu,
  Filter,
  ImagePlus,
  Layers,
  RefreshCw,
  Trash2,
  Zap,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import { ErrorBanner, KpiCard, PageHeader, SkeletonBlock } from '../components/UIPrimitives';

const TOOLTIP_STYLE = {
  backgroundColor: '#0F172A',
  border: '1px solid rgba(56,189,248,0.35)',
  borderRadius: '12px',
  color: '#F8FAFC',
  fontSize: '12px',
};
const TOOLTIP_ITEM_STYLE = { color: '#F8FAFC', fontWeight: 600 };
const TOOLTIP_LABEL_STYLE = { color: '#38BDF8', fontWeight: 600 };

export default function BigDataPage({ onNavigateDataset }) {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [screenshotUrl, setScreenshotUrl] = useState(null);
  const [uploadingShot, setUploadingShot] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const m = await api.bigDataMetrics();
      setMetrics(m);
      setScreenshotUrl(`${api.sparkScreenshotUrl()}?t=${Date.now()}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleUploadScreenshot = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingShot(true);
    try {
      const res = await api.uploadSparkScreenshot(file);
      setScreenshotUrl(`${api.baseUrl}${res.url}`);
    } catch (err) {
      alert(err.message);
    } finally {
      setUploadingShot(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Big Data Pipeline (PySpark)"
        subtitle="Distributed DataFrame & MLlib ingestion, cleaning funnel, partitions, and token frequency metrics"
        badge={metrics?.engine === 'pyspark' ? 'PySpark Active' : 'Pandas Fallback'}
        actions={
          <button onClick={load} className="btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} onNavigateDataset={onNavigateDataset} />}
      {loading && <SkeletonBlock className="h-96" />}

      {!loading && !error && metrics && (
        <div className="space-y-6">
          {metrics.spark_note && (
            <div className="glass-card border-blue-500/25 bg-blue-500/[0.06] px-4 py-3 text-xs text-blue-200">
              <strong className="font-semibold">Engine Note:</strong> {metrics.spark_note}
            </div>
          )}

          {metrics.preprocessing_stats?.sentiment_method && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4 text-xs">
              <div className="glass-card p-3.5">
                <div className="text-slate-400">Summaries Merged</div>
                <div className="mt-1 text-lg font-bold text-cyan-300">{(metrics.preprocessing_stats.summaries_combined || 0).toLocaleString()}</div>
              </div>
              <div className="glass-card p-3.5">
                <div className="text-slate-400">HTML Reviews Cleaned</div>
                <div className="mt-1 text-lg font-bold text-violet-300">{(metrics.preprocessing_stats.html_reviews_cleaned || 0).toLocaleString()}</div>
              </div>
              <div className="glass-card p-3.5">
                <div className="text-slate-400">Contractions Expanded</div>
                <div className="mt-1 text-lg font-bold text-emerald-300">{(metrics.preprocessing_stats.contractions_normalized || 0).toLocaleString()}</div>
              </div>
              <div className="glass-card p-3.5">
                <div className="text-slate-400">Sentiment Engine</div>
                <div className="mt-1 font-medium text-white">{metrics.preprocessing_stats.sentiment_method}</div>
              </div>
            </div>
          )}

          {/* Execution KPIs */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              title="Execution Engine"
              value={metrics.engine === 'pyspark' ? 'PySpark' : 'Pandas'}
              subtitle={metrics.engine_label}
              icon={Cpu}
              accent="blue"
            />
            <KpiCard
              title="Retention Rate"
              value={`${metrics.retention_rate_pct}%`}
              subtitle={`${metrics.rows_after.toLocaleString()} / ${metrics.rows_before.toLocaleString()} rows kept`}
              icon={Filter}
              accent="emerald"
            />
            <KpiCard
              title="Partitions"
              value={metrics.partitions}
              subtitle={`${metrics.throughput_rows_per_sec.toLocaleString()} rows/sec throughput`}
              icon={Layers}
              accent="violet"
            />
            <KpiCard
              title="Processing Time"
              value={`${metrics.processing_time_sec}s`}
              subtitle={`Removed ${(metrics.nulls_removed + metrics.duplicates_removed + metrics.invalid_ratings_removed).toLocaleString()} noisy rows`}
              icon={Clock}
              accent="cyan"
            />
          </div>

          {/* Cleaning Funnel + Word Frequency */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="glass-card p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">Cleaning Funnel (Before → After)</h3>
                  <p className="text-xs text-slate-400">Row count survival at each transformation stage</p>
                </div>
                <Trash2 className="h-4 w-4 text-rose-400" />
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metrics.pipeline_stages} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                    <YAxis type="category" dataKey="stage" width={145} stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Bar dataKey="rows" name="Rows Remaining" radius={[0, 8, 8, 0]}>
                      {metrics.pipeline_stages.map((_, idx) => (
                        <Cell
                          key={idx}
                          fill={['#3B82F6', '#06B6D4', '#8B5CF6', '#10B981', '#22D3EE'][idx % 5]}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-4 grid grid-cols-3 gap-3 text-center text-xs">
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                  <div className="text-slate-400">Nulls Removed</div>
                  <div className="mt-1 font-semibold text-rose-300">{metrics.nulls_removed.toLocaleString()}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                  <div className="text-slate-400">Invalid Ratings</div>
                  <div className="mt-1 font-semibold text-amber-300">{metrics.invalid_ratings_removed.toLocaleString()}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                  <div className="text-slate-400">Duplicates</div>
                  <div className="mt-1 font-semibold text-violet-300">{metrics.duplicates_removed.toLocaleString()}</div>
                </div>
              </div>
            </div>

            <div className="glass-card p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">Top Word Frequency</h3>
                  <p className="text-xs text-slate-400">RegexTokenizer + StopWordsRemover output</p>
                </div>
                <Zap className="h-4 w-4 text-cyan-400" />
              </div>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metrics.top_words.slice(0, 18)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis dataKey="word" stroke="#94A3B8" fontSize={11} angle={-32} textAnchor="end" height={64} />
                    <YAxis stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Bar dataKey="count" name="Frequency" fill="#06B6D4" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Summary Statistics Table */}
          <div className="glass-card p-5">
            <h3 className="mb-1 text-sm font-semibold text-white">Summary Statistics Table</h3>
            <p className="mb-4 text-xs text-slate-400">Descriptive distribution of engineered numeric features</p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Feature</th>
                    <th className="pb-2.5 pr-4 text-right">Count</th>
                    <th className="pb-2.5 pr-4 text-right">Mean</th>
                    <th className="pb-2.5 pr-4 text-right">Std</th>
                    <th className="pb-2.5 pr-4 text-right">Min</th>
                    <th className="pb-2.5 pr-4 text-right">Q25</th>
                    <th className="pb-2.5 pr-4 text-right">Median</th>
                    <th className="pb-2.5 pr-4 text-right">Q75</th>
                    <th className="pb-2.5 text-right">Max</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {metrics.summary_stats.map((row) => (
                    <tr key={row.metric} className="hover:bg-white/[0.03]">
                      <td className="py-2.5 pr-4 font-mono font-medium text-cyan-300">{row.metric}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-200">{row.count.toLocaleString()}</td>
                      <td className="py-2.5 pr-4 text-right text-white">{row.mean}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-300">{row.std}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-400">{row.min}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-300">{row.q25}</td>
                      <td className="py-2.5 pr-4 text-right text-emerald-300">{row.median}</td>
                      <td className="py-2.5 pr-4 text-right text-slate-300">{row.q75}</td>
                      <td className="py-2.5 text-right text-white">{row.max}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Spark UI Screenshot Slot */}
          <div className="glass-card p-5">
            <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-white">Spark UI Evidence Screenshot (Demo Slot)</h3>
                <p className="text-xs text-slate-400">
                  Upload a capture of the Apache Spark DAG / Stages UI for viva & evaluation demos
                </p>
              </div>
              <label className="btn-secondary cursor-pointer text-xs">
                <ImagePlus className="h-3.5 w-3.5 text-cyan-400" />
                {uploadingShot ? 'Uploading...' : 'Upload Screenshot'}
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={handleUploadScreenshot}
                  className="hidden"
                />
              </label>
            </div>
            <div className="overflow-hidden rounded-xl border border-dashed border-white/15 bg-black/30">
              {screenshotUrl ? (
                <img
                  src={screenshotUrl}
                  alt="Spark UI Screenshot"
                  className="max-h-[420px] w-full object-contain"
                  onError={() => setScreenshotUrl(null)}
                />
              ) : (
                <div className="flex flex-col items-center justify-center py-14 text-center">
                  <ImagePlus className="mb-2 h-8 w-8 text-slate-600" />
                  <p className="text-sm text-slate-400">No Spark UI screenshot uploaded yet</p>
                  <p className="mt-1 text-xs text-slate-500">PNG, JPG, or WEBP supported</p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
