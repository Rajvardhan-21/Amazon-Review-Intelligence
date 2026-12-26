import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ChevronLeft,
  ChevronRight,
  Database,
  Download,
  ExternalLink,
  Search,
  ShieldCheck,
  X,
} from 'lucide-react';
import { api } from '../services/api';

export default function RawDatasetModal({ open, onClose, activeRole, onOpenDatasetManager }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [searchInput, setSearchInput] = useState('');
  const [activeSearch, setActiveSearch] = useState('');
  const [expandedRow, setExpandedRow] = useState(null);

  const fetchRows = async (p = page, ps = pageSize, s = activeSearch) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.rawPreview({ page: p, page_size: ps, search: s });
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      fetchRows(page, pageSize, activeSearch);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, page, pageSize, activeSearch]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const handleSearch = (e) => {
    e.preventDefault();
    setPage(1);
    setActiveSearch(searchInput.trim());
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm md:p-6"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 12 }}
            transition={{ duration: 0.2 }}
            onClick={(e) => e.stopPropagation()}
            className="flex h-[90vh] w-full max-w-[1400px] flex-col overflow-hidden rounded-2xl border border-cyan-400/25 bg-[#0B1120] shadow-2xl"
          >
            {/* Header */}
            <div className="flex flex-col gap-3 border-b border-white/10 bg-gradient-to-r from-emerald-500/10 via-cyan-500/10 to-blue-500/10 px-5 py-4 md:flex-row md:items-center md:justify-between">
              <div className="flex items-start gap-3">
                <div className="rounded-xl border border-emerald-400/30 bg-emerald-500/15 p-2.5 text-emerald-300">
                  <Database className="h-5 w-5" />
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-bold text-white">Original Dataset Viewer</h2>
                    <span className="badge border-emerald-500/30 bg-emerald-500/15 text-emerald-300">
                      <ShieldCheck className="h-3 w-3" /> Privacy-Masked (SHA-256 + PII)
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-slate-400">
                    {data
                      ? `${data.source_name} • ${data.total.toLocaleString()} original rows • ${data.column_count} columns`
                      : 'Inspect raw ingested records before cleaning'}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={api.exportRawDatasetUrl('csv', activeRole)}
                  className="btn-secondary py-1.5 text-xs"
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download className="h-3.5 w-3.5 text-emerald-400" /> Original CSV
                </a>
                <a
                  href={api.exportRawDatasetUrl('parquet', activeRole)}
                  className="btn-secondary py-1.5 text-xs"
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download className="h-3.5 w-3.5 text-cyan-400" /> Parquet
                </a>
                {onOpenDatasetManager && (
                  <button
                    onClick={() => {
                      onClose();
                      onOpenDatasetManager();
                    }}
                    className="btn-primary py-1.5 text-xs"
                  >
                    Dataset Manager <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                )}
                <button
                  onClick={onClose}
                  className="rounded-xl border border-white/10 bg-white/[0.04] p-2 text-slate-300 hover:bg-white/10 hover:text-white"
                  title="Close (Esc)"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Search & Controls */}
            <form
              onSubmit={handleSearch}
              className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-black/25 px-5 py-3"
            >
              <div className="relative flex-1 min-w-[240px]">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  placeholder="Search across all original columns (review text, brand, item name, category...)"
                  className="input-dark py-2 pl-9 text-xs"
                />
              </div>
              <div className="flex items-center gap-2 text-xs">
                <select
                  value={pageSize}
                  onChange={(e) => {
                    setPageSize(Number(e.target.value));
                    setPage(1);
                  }}
                  className="input-dark w-28 py-2 text-xs"
                >
                  <option value={20}>20 rows</option>
                  <option value={25}>25 rows</option>
                  <option value={50}>50 rows</option>
                  <option value={100}>100 rows</option>
                </select>
                <button type="submit" className="btn-primary py-2 text-xs">
                  Search
                </button>
                {activeSearch && (
                  <button
                    type="button"
                    onClick={() => {
                      setSearchInput('');
                      setActiveSearch('');
                      setPage(1);
                    }}
                    className="btn-secondary py-2 text-xs"
                  >
                    Clear
                  </button>
                )}
              </div>
            </form>

            {/* Table Area */}
            <div className="flex-1 overflow-auto bg-[#09090B]/60">
              {error && (
                <div className="m-6 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
                  {error}
                </div>
              )}

              {loading && (
                <div className="flex h-48 items-center justify-center text-sm text-cyan-300">
                  Loading original dataset rows...
                </div>
              )}

              {!loading && !error && data && (
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 z-10 border-b border-white/10 bg-[#0F172A] text-slate-300">
                    <tr>
                      <th className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-slate-500">#</th>
                      {data.columns.map((col) => (
                        <th key={col} className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-cyan-300">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {data.rows.length === 0 ? (
                      <tr>
                        <td colSpan={data.columns.length + 1} className="py-12 text-center text-slate-500">
                          No matching rows found in the original dataset.
                        </td>
                      </tr>
                    ) : (
                      data.rows.map((row, idx) => {
                        const globalIdx = (data.page - 1) * data.page_size + idx + 1;
                        return (
                          <tr
                            key={globalIdx}
                            onClick={() => setExpandedRow({ index: globalIdx, row })}
                            className="cursor-pointer transition hover:bg-cyan-500/[0.08]"
                          >
                            <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[10px] text-slate-500">
                              {globalIdx.toLocaleString()}
                            </td>
                            {data.columns.map((col) => {
                              const val = row[col];
                              const display =
                                val === null || val === undefined || val === ''
                                  ? '—'
                                  : typeof val === 'boolean'
                                  ? String(val)
                                  : String(val);
                              return (
                                <td
                                  key={col}
                                  title={display}
                                  className="max-w-[240px] truncate px-3 py-2.5 text-slate-200"
                                >
                                  {display}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              )}
            </div>

            {/* Row Inspector Strip when a row is clicked */}
            {expandedRow && (
              <div className="max-h-48 overflow-y-auto border-t border-cyan-500/30 bg-[#0F172A]/95 px-5 py-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-cyan-300">
                    Row #{expandedRow.index.toLocaleString()} — Full Original Record
                  </span>
                  <button
                    onClick={() => setExpandedRow(null)}
                    className="text-xs text-slate-400 hover:text-white"
                  >
                    Hide details
                  </button>
                </div>
                <div className="grid grid-cols-1 gap-2 md:grid-cols-2 lg:grid-cols-3 text-[11px]">
                  {Object.entries(expandedRow.row).map(([k, v]) => (
                    <div key={k} className="rounded-lg border border-white/[0.06] bg-black/30 p-2">
                      <div className="font-mono text-[10px] text-cyan-400">{k}</div>
                      <div className="mt-0.5 break-words text-slate-200">
                        {v === null || v === undefined || v === '' ? '—' : String(v)}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Pagination Footer */}
            {data && (
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-black/30 px-5 py-3 text-xs text-slate-400">
                <span>
                  Page <strong className="text-white">{data.page.toLocaleString()}</strong> of{' '}
                  <strong className="text-white">{data.total_pages.toLocaleString()}</strong> •{' '}
                  <strong className="text-cyan-300">{data.total.toLocaleString()}</strong> original records (click any row to inspect full text)
                </span>
                <div className="flex items-center gap-2">
                  <button
                    disabled={data.page <= 1 || loading}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="btn-secondary px-3 py-1.5 text-xs"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" /> Prev
                  </button>
                  <button
                    disabled={data.page >= data.total_pages || loading}
                    onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                    className="btn-secondary px-3 py-1.5 text-xs"
                  >
                    Next <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
