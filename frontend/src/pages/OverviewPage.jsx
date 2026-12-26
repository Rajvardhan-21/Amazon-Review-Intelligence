import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  MessageSquareText,
  RefreshCw,
  Star,
  ThumbsDown,
  ThumbsUp,
  Minus,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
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
  boxShadow: '0 8px 24px rgba(0,0,0,0.6)',
};
const TOOLTIP_ITEM_STYLE = { color: '#F8FAFC', fontWeight: 600 };
const TOOLTIP_LABEL_STYLE = { color: '#38BDF8', fontWeight: 600, marginBottom: '4px' };

export default function OverviewPage({ onNavigateDataset }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.overview();
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div>
      <PageHeader
        title="Overview Dashboard"
        subtitle={
          data?.source_name
            ? `Live analytics computed from: ${data.source_name}`
            : 'Executive KPIs and sentiment intelligence from your cleaned dataset'
        }
        badge={data?.kpis?.total_reviews >= 140000 ? '150K Scale' : data?.kpis?.meets_50k_badge ? '50K+ Scale' : 'Live Data'}
        actions={
          <button onClick={load} className="btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        }
      />

      {error && (
        <ErrorBanner message={error} onRetry={load} onNavigateDataset={onNavigateDataset} />
      )}

      {loading && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {Array.from({ length: 6 }).map((_, i) => (
              <SkeletonBlock key={i} className="h-28" />
            ))}
          </div>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <SkeletonBlock className="h-80" />
            <SkeletonBlock className="h-80" />
          </div>
        </div>
      )}

      {!loading && !error && data && (
        <div className="space-y-6">
          {/* 6 KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
            <KpiCard
              title="Total Reviews"
              value={data.kpis.total_reviews.toLocaleString()}
              badge={data.kpis.total_reviews >= 140000 ? '150K Verified' : data.kpis.meets_50k_badge ? '50K+ Verified' : null}
              subtitle={`${data.kpis.unique_products.toLocaleString()} products • ${data.kpis.unique_categories} categories`}
              icon={MessageSquareText}
              accent="blue"
            />
            <KpiCard
              title="Average Star Rating"
              value={`${data.kpis.avg_rating.toFixed(2)} / 5.0`}
              subtitle="Across all valid cleaned records"
              icon={Star}
              accent="amber"
            />
            <KpiCard
              title="Positive Sentiment"
              value={`${data.kpis.positive_pct.toFixed(1)}%`}
              subtitle="VADER polarity ≥ +0.05"
              icon={ThumbsUp}
              accent="emerald"
            />
            <KpiCard
              title="Negative Sentiment"
              value={`${data.kpis.negative_pct.toFixed(1)}%`}
              subtitle="VADER polarity ≤ -0.05"
              icon={ThumbsDown}
              accent="rose"
            />
            <KpiCard
              title="Neutral Sentiment"
              value={`${data.kpis.neutral_pct.toFixed(1)}%`}
              subtitle="VADER polarity between -0.05 and +0.05"
              icon={Minus}
              accent="violet"
            />
            <KpiCard
              title="Overall Sentiment Score"
              value={`${data.kpis.avg_polarity >= 0 ? '+' : ''}${data.kpis.avg_polarity.toFixed(4)}`}
              subtitle="Mean VADER compound polarity [-1, +1]"
              icon={Activity}
              accent="cyan"
            />
          </div>

          {/* Row 1: Sentiment Donut + Rating Bar */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Sentiment Distribution</h3>
              <p className="mb-4 text-xs text-slate-400">Share of Positive, Neutral, and Negative reviews</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={data.sentiment_distribution}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={62}
                      outerRadius={96}
                      paddingAngle={4}
                      stroke="rgba(255,255,255,0.08)"
                    >
                      {data.sentiment_distribution.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      itemStyle={TOOLTIP_ITEM_STYLE}
                      labelStyle={TOOLTIP_LABEL_STYLE}
                      formatter={(value, name, props) => [
                        `${Number(value).toLocaleString()} (${props?.payload?.pct ?? 0}%)`,
                        name,
                      ]}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px', color: '#E2E8F0' }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-2 grid grid-cols-3 gap-2 text-center text-xs">
                {data.sentiment_distribution.map((s) => (
                  <div
                    key={s.name}
                    className="rounded-xl border border-white/10 bg-white/[0.03] px-2 py-2"
                  >
                    <div className="flex items-center justify-center gap-1.5 text-[11px] font-medium text-slate-300">
                      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
                      {s.name}
                    </div>
                    <div className="mt-0.5 font-bold text-white">
                      {Number(s.value).toLocaleString()}
                    </div>
                    <div className="text-[10px] text-slate-400">{s.pct}%</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Star Rating Distribution</h3>
              <p className="mb-4 text-xs text-slate-400">Review volume across 1★ to 5★ ratings</p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.rating_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis dataKey="rating" stroke="#94A3B8" fontSize={12} />
                    <YAxis stroke="#94A3B8" fontSize={12} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Bar dataKey="count" name="Reviews" radius={[8, 8, 0, 0]}>
                      {data.rating_distribution.map((entry) => (
                        <Cell
                          key={entry.rating}
                          fill={
                            entry.stars >= 4
                              ? '#10B981'
                              : entry.stars === 3
                              ? '#F59E0B'
                              : '#EF4444'
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Row 2: Reviews Over Time + Pos vs Neg Comparison */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Reviews Over Time</h3>
              <p className="mb-4 text-xs text-slate-400">Volume trajectory across review timestamps</p>
              <div className="h-72">
                {data.reviews_over_time.length === 0 ? (
                  <div className="flex h-full items-center justify-center text-sm text-slate-500">
                    No parseable timestamp column mapped in this dataset.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={data.reviews_over_time}>
                      <defs>
                        <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#06B6D4" stopOpacity={0.45} />
                          <stop offset="95%" stopColor="#06B6D4" stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="period" stroke="#94A3B8" fontSize={11} />
                      <YAxis stroke="#94A3B8" fontSize={11} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                      <Area
                        type="monotone"
                        dataKey="total"
                        name="Total Reviews"
                        stroke="#06B6D4"
                        strokeWidth={2}
                        fill="url(#revGrad)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>

            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Positive vs Negative by Category</h3>
              <p className="mb-4 text-xs text-slate-400">Sentiment polarity balance across top categories</p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.top_categories.slice(0, 8)} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                    <YAxis
                      type="category"
                      dataKey="category"
                      width={110}
                      stroke="#94A3B8"
                      fontSize={11}
                    />
                    <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="positive" name="Positive" stackId="a" fill="#10B981" />
                    <Bar dataKey="neutral" name="Neutral" stackId="a" fill="#F59E0B" />
                    <Bar dataKey="negative" name="Negative" stackId="a" fill="#EF4444" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Row 3: Top Products + Top Keywords */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="glass-card p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">Top Products by Review Volume</h3>
                  <p className="text-xs text-slate-400">Highest-traffic ASINs / Product IDs</p>
                </div>
                <BarChart3 className="h-4 w-4 text-cyan-400" />
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-white/10 text-slate-400">
                    <tr>
                      <th className="pb-2.5 pr-3">Product ID</th>
                      <th className="pb-2.5 pr-3">Category</th>
                      <th className="pb-2.5 pr-3 text-right">Reviews</th>
                      <th className="pb-2.5 pr-3 text-right">Avg Rating</th>
                      <th className="pb-2.5 text-right">Polarity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {data.top_products.map((p) => (
                      <tr key={p.product_id} className="hover:bg-white/[0.03]">
                        <td className="py-2.5 pr-3 font-mono text-cyan-300">{p.product_id}</td>
                        <td className="py-2.5 pr-3 text-slate-300">{p.category}</td>
                        <td className="py-2.5 pr-3 text-right font-medium text-white">
                          {p.count.toLocaleString()}
                        </td>
                        <td className="py-2.5 pr-3 text-right text-amber-300">
                          {p.avg_rating.toFixed(2)}★
                        </td>
                        <td className="py-2.5 text-right text-emerald-300">
                          {p.avg_polarity >= 0 ? '+' : ''}
                          {p.avg_polarity.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Top Keywords</h3>
              <p className="mb-4 text-xs text-slate-400">Most frequent non-stopword terms after tokenization</p>
              {data.top_keywords.length === 0 ? (
                <p className="py-12 text-center text-sm text-slate-500">
                  Run the Big Data pipeline to generate keyword frequencies.
                </p>
              ) : (
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.top_keywords.slice(0, 12)}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="word" stroke="#94A3B8" fontSize={11} angle={-28} textAnchor="end" height={55} />
                      <YAxis stroke="#94A3B8" fontSize={11} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={TOOLTIP_ITEM_STYLE} labelStyle={TOOLTIP_LABEL_STYLE} />
                      <Bar dataKey="count" name="Mentions" fill="#8B5CF6" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
