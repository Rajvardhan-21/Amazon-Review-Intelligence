import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Search,
  Star,
  X,
} from 'lucide-react';
import { api } from '../services/api';
import { ErrorBanner, PageHeader, SentimentBadge, SkeletonBlock } from '../components/UIPrimitives';

const ASPECT_OPTIONS = [
  'battery',
  'quality',
  'price',
  'delivery',
  'packaging',
  'durability',
  'customer service',
];

export default function ExplorerPage({ onNavigateDataset, activeRole }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);

  const [filters, setFilters] = useState({
    page: 1,
    page_size: 20,
    search: '',
    rating: 'all',
    sentiment: 'all',
    aspect: 'all',
    category: 'all',
    date_from: '',
    date_to: '',
  });

  const load = async (override = filters) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getReviews(override);
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filters.page, filters.rating, filters.sentiment, filters.aspect, filters.category]);

  const applySearch = (e) => {
    e.preventDefault();
    const next = { ...filters, page: 1 };
    setFilters(next);
    load(next);
  };

  const updateFilter = (key, val) => {
    setFilters((prev) => ({ ...prev, [key]: val, page: 1 }));
  };

  return (
    <div>
      <PageHeader
        title="Product Review Explorer"
        subtitle="Server-side pagination, multi-facet filtering, pseudonymized IDs, and detail slide-over"
        badge={data ? `${data.total.toLocaleString()} matches` : null}
        actions={
          <a
            href={api.exportDatasetUrl('csv', activeRole)}
            className="btn-secondary text-xs"
            target="_blank"
            rel="noreferrer"
          >
            <Download className="h-3.5 w-3.5 text-cyan-400" />
            Export CSV
          </a>
        }
      />

      {/* Filter Bar */}
      <form onSubmit={applySearch} className="glass-card mb-5 grid grid-cols-1 gap-3 p-4 md:grid-cols-6">
        <div className="relative md:col-span-2">
          <Search className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
          <input
            value={filters.search}
            onChange={(e) => setFilters((p) => ({ ...p, search: e.target.value }))}
            placeholder="Search text, product ID, or review ID..."
            className="input-dark pl-9"
          />
        </div>
        <select
          value={filters.rating}
          onChange={(e) => updateFilter('rating', e.target.value)}
          className="input-dark"
        >
          <option value="all">All Ratings</option>
          {[5, 4, 3, 2, 1].map((r) => (
            <option key={r} value={r}>
              {r} Star{r > 1 ? 's' : ''}
            </option>
          ))}
        </select>
        <select
          value={filters.sentiment}
          onChange={(e) => updateFilter('sentiment', e.target.value)}
          className="input-dark"
        >
          <option value="all">All Sentiments</option>
          <option value="Positive">Positive</option>
          <option value="Neutral">Neutral</option>
          <option value="Negative">Negative</option>
        </select>
        <select
          value={filters.aspect}
          onChange={(e) => updateFilter('aspect', e.target.value)}
          className="input-dark"
        >
          <option value="all">All Aspects</option>
          {ASPECT_OPTIONS.map((a) => (
            <option key={a} value={a} className="capitalize">
              {a}
            </option>
          ))}
        </select>
        <select
          value={filters.category}
          onChange={(e) => updateFilter('category', e.target.value)}
          className="input-dark"
        >
          <option value="all">All Categories</option>
          {(data?.available_categories || []).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <div className="flex items-center gap-2 md:col-span-4">
          <input
            type="date"
            value={filters.date_from}
            onChange={(e) => setFilters((p) => ({ ...p, date_from: e.target.value }))}
            className="input-dark"
          />
          <span className="text-xs text-slate-500">to</span>
          <input
            type="date"
            value={filters.date_to}
            onChange={(e) => setFilters((p) => ({ ...p, date_to: e.target.value }))}
            className="input-dark"
          />
        </div>
        <div className="flex gap-2 md:col-span-2">
          <button type="submit" className="btn-primary flex-1 text-xs">
            Apply Filters
          </button>
          <button
            type="button"
            onClick={() => {
              const reset = {
                page: 1,
                page_size: 20,
                search: '',
                rating: 'all',
                sentiment: 'all',
                aspect: 'all',
                category: 'all',
                date_from: '',
                date_to: '',
              };
              setFilters(reset);
              load(reset);
            }}
            className="btn-secondary text-xs"
          >
            Reset
          </button>
        </div>
      </form>

      {error && <ErrorBanner message={error} onRetry={() => load()} onNavigateDataset={onNavigateDataset} />}
      {loading && <SkeletonBlock className="h-96" />}

      {!loading && !error && data && (
        <div className="glass-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/10 bg-white/[0.02] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Review ID</th>
                  <th className="px-4 py-3">Product / Category</th>
                  <th className="px-4 py-3">Review Preview</th>
                  <th className="px-4 py-3 text-center">Rating</th>
                  <th className="px-4 py-3">Sentiment</th>
                  <th className="px-4 py-3 text-right">Polarity</th>
                  <th className="px-4 py-3">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {data.items.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-12 text-center text-sm text-slate-500">
                      No reviews match your current filters.
                    </td>
                  </tr>
                ) : (
                  data.items.map((r) => (
                    <tr
                      key={r.review_id}
                      onClick={() => setSelected(r)}
                      className="cursor-pointer transition hover:bg-cyan-500/[0.06]"
                    >
                      <td className="whitespace-nowrap px-4 py-3 font-mono text-cyan-300">
                        {r.review_id}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <div className="font-mono text-slate-200">{r.product_id}</div>
                        <div className="text-[11px] text-slate-500">{r.category}</div>
                      </td>
                      <td className="max-w-md px-4 py-3">
                        <p className="line-clamp-2 text-slate-200">{r.review_text}</p>
                        {r.aspects_list?.length > 0 && (
                          <div className="mt-1 flex flex-wrap gap-1">
                            {r.aspects_list.slice(0, 4).map((asp) => (
                              <span
                                key={asp}
                                className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] capitalize text-violet-300"
                              >
                                {asp}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-center">
                        <span className="inline-flex items-center gap-1 font-semibold text-amber-300">
                          {Number(r.rating).toFixed(0)} <Star className="h-3 w-3 fill-amber-300" />
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <SentimentBadge label={r.sentiment_label} />
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-cyan-300">
                        {Number(r.sentiment_polarity) >= 0 ? '+' : ''}
                        {Number(r.sentiment_polarity).toFixed(3)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-slate-400">
                        {r.timestamp || '—'}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="flex items-center justify-between border-t border-white/10 px-4 py-3 text-xs text-slate-400">
            <span>
              Page <strong className="text-white">{data.page}</strong> of{' '}
              <strong className="text-white">{data.total_pages}</strong> ({data.total.toLocaleString()} records)
            </span>
            <div className="flex items-center gap-2">
              <button
                disabled={data.page <= 1}
                onClick={() => setFilters((p) => ({ ...p, page: p.page - 1 }))}
                className="btn-secondary px-3 py-1.5 text-xs"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                disabled={data.page >= data.total_pages}
                onClick={() => setFilters((p) => ({ ...p, page: p.page + 1 }))}
                className="btn-secondary px-3 py-1.5 text-xs"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Slide-over Detail Drawer */}
      <AnimatePresence>
        {selected && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setSelected(null)}
            className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-sm"
          >
            <motion.div
              initial={{ x: '100%' }}
              animate={{ x: 0 }}
              exit={{ x: '100%' }}
              transition={{ type: 'spring', stiffness: 320, damping: 32 }}
              onClick={(e) => e.stopPropagation()}
              className="flex h-full w-full max-w-lg flex-col border-l border-white/10 bg-[#0B1120] shadow-2xl"
            >
              <div className="flex items-center justify-between border-b border-white/10 px-6 py-4">
                <div>
                  <div className="font-mono text-sm font-semibold text-cyan-300">
                    {selected.review_id}
                  </div>
                  <div className="text-xs text-slate-400">
                    {selected.category} • {selected.timestamp || 'No date'}
                  </div>
                </div>
                <button
                  onClick={() => setSelected(null)}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="flex-1 space-y-5 overflow-y-auto p-6">
                <div className="grid grid-cols-3 gap-3 text-center text-xs">
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Rating</div>
                    <div className="mt-1 text-lg font-bold text-amber-300">
                      {Number(selected.rating).toFixed(0)}★
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Sentiment</div>
                    <div className="mt-1.5">
                      <SentimentBadge label={selected.sentiment_label} />
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Polarity</div>
                    <div className="mt-1 font-mono text-base font-bold text-cyan-300">
                      {Number(selected.sentiment_polarity) >= 0 ? '+' : ''}
                      {Number(selected.sentiment_polarity).toFixed(4)}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-400">
                    Full Review Text
                  </div>
                  <p className="rounded-xl border border-white/10 bg-black/35 p-4 text-sm leading-relaxed text-slate-100">
                    {selected.review_text}
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Product ID</div>
                    <div className="mt-1 font-mono text-white">{selected.product_id}</div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Pseudonymized Reviewer</div>
                    <div className="mt-1 truncate font-mono text-emerald-300">
                      {selected.reviewer_id}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Word Count</div>
                    <div className="mt-1 font-medium text-white">{selected.word_count} words</div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
                    <div className="text-slate-400">Character Length</div>
                    <div className="mt-1 font-medium text-white">{selected.review_length} chars</div>
                  </div>
                </div>

                <div>
                  <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                    Detected Aspects
                  </div>
                  {selected.aspects_list?.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                      {selected.aspects_list.map((a) => (
                        <span
                          key={a}
                          className="badge border-violet-500/35 bg-violet-500/15 capitalize text-violet-200"
                        >
                          {a}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">No core product aspects mentioned.</p>
                  )}
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
