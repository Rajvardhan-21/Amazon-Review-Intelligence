import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  CloudDownload,
  Database,
  Download,
  Save,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { api } from '../services/api';
import { PageHeader, SkeletonBlock } from '../components/UIPrimitives';

const CANONICAL_KEYS = [
  'review_text',
  'rating',
  'category',
  'timestamp',
  'product_id',
  'reviewer_id',
];

export default function DatasetPage({ onDatasetChanged, activeRole }) {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [schemaDraft, setSchemaDraft] = useState({});
  const [dragActive, setDragActive] = useState(false);

  const [busy, setBusy] = useState(null);
  const [statusMsg, setStatusMsg] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  const [kaggleHandle, setKaggleHandle] = useState('rogate16/amazon-reviews-2018-full-dataset');

  const loadInfo = async () => {
    setLoading(true);
    try {
      const res = await api.datasetInfo();
      setInfo(res);
      if (res?.schema_map) setSchemaDraft(res.schema_map);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInfo();
  }, []);

  const flashSuccess = (msg) => {
    setStatusMsg(msg);
    setErrorMsg(null);
  };

  const handleUploadFile = async (file) => {
    if (!file) return;
    setBusy('upload');
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.uploadDataset(file, activeRole, 150000);
      flashSuccess(`Uploaded & pseudonymized ${res.dataset.row_count.toLocaleString()} rows from ${res.dataset.source_name}.`);
      await loadInfo();
      onDatasetChanged?.();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleKaggleDownload = async () => {
    setBusy('kaggle');
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.downloadDataset({
        dataset_handle: kaggleHandle,
        max_rows: 175000,
        actor_role: activeRole,
      });
      flashSuccess(`Downloaded ${res.dataset.row_count.toLocaleString()} rows via KaggleHub.`);
      await loadInfo();
      onDatasetChanged?.();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleSaveSchema = async () => {
    setBusy('schema');
    setErrorMsg(null);
    try {
      await api.updateSchemaMap(schemaDraft, activeRole);
      flashSuccess('Schema mapping saved! Run the cleaning pipeline to apply changes.');
      await loadInfo();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleClean = async () => {
    setBusy('clean');
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.cleanDataset({
        schema_map: schemaDraft,
        top_n_words: 30,
        actor_role: activeRole,
      });
      const m = res.metrics;
      flashSuccess(
        `Cleaned ${m.rows_after.toLocaleString()} / ${m.rows_before.toLocaleString()} rows using ${m.engine_label} in ${m.processing_time_sec}s.`
      );
      await loadInfo();
      onDatasetChanged?.();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <PageHeader
        title="Dataset Management"
        subtitle="Ingest via KaggleHub or upload CSV/JSON/JSONL/Parquet, map schemas dynamically, and run PySpark/Pandas cleaning"
        badge={info?.cleaned ? 'Cleaned Ready' : info?.loaded ? 'Raw Loaded' : 'Awaiting Data'}
      />

      {statusMsg && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="mb-4 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}

      {/* Ingestion Row */}
      <div className="mb-6 grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Drag-and-drop Upload */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            handleUploadFile(e.dataTransfer.files?.[0]);
          }}
          className={`glass-card flex flex-col items-center justify-center border-dashed p-8 text-center transition ${
            dragActive ? 'border-cyan-400 bg-cyan-500/10' : 'border-white/15'
          }`}
        >
          <div className="mb-3 rounded-2xl border border-cyan-500/30 bg-cyan-500/10 p-3.5 text-cyan-300">
            <UploadCloud className="h-7 w-7" />
          </div>
          <h3 className="text-base font-semibold text-white">Upload Custom Dataset</h3>
          <p className="mt-1 max-w-sm text-xs text-slate-400">
            Drag & drop CSV, TSV, JSON, JSONL, or Parquet. Reviewer IDs are hashed with SHA-256 and emails/phones are masked automatically.
          </p>
          <label className="btn-primary mt-5 cursor-pointer text-xs">
            {busy === 'upload' ? 'Uploading & Hashing...' : 'Choose File'}
            <input
              type="file"
              accept=".csv,.tsv,.json,.jsonl,.ndjson,.parquet"
              onChange={(e) => handleUploadFile(e.target.files?.[0])}
              className="hidden"
              disabled={busy !== null}
            />
          </label>
        </div>

        {/* KaggleHub Download */}
        <div className="glass-card flex flex-col justify-between p-6">
          <div>
            <div className="mb-3 inline-flex rounded-xl border border-violet-500/30 bg-violet-500/10 p-2.5 text-violet-300">
              <CloudDownload className="h-6 w-6" />
            </div>
            <h3 className="text-base font-semibold text-white">Download via KaggleHub</h3>
            <p className="mt-1 text-xs text-slate-400">
              Automatically downloads and caches the Amazon Reviews 2018 dataset in Parquet format for 50,000+ row analytics.
            </p>
            <input
              value={kaggleHandle}
              onChange={(e) => setKaggleHandle(e.target.value)}
              className="input-dark mt-4 font-mono text-xs"
              placeholder="rogate16/amazon-reviews-2018-full-dataset"
            />
          </div>
          <button
            onClick={handleKaggleDownload}
            disabled={busy !== null}
            className="btn-secondary mt-5 w-full text-xs"
          >
            <CloudDownload className="h-4 w-4 text-violet-400" />
            {busy === 'kaggle' ? 'Downloading via KaggleHub...' : 'Trigger KaggleHub Download'}
          </button>
        </div>
      </div>

      {loading && <SkeletonBlock className="h-64" />}

      {!loading && info?.loaded && (
        <div className="space-y-6">
          {/* Action Bar + Diagnostics */}
          <div className="glass-card p-6">
            <div className="mb-5 flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
              <div className="flex items-center gap-3">
                <div className="rounded-xl border border-blue-500/30 bg-blue-500/15 p-2.5 text-blue-300">
                  <Database className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="text-base font-semibold text-white">{info.source_name}</h3>
                  <p className="text-xs text-slate-400">
                    {info.row_count.toLocaleString()} raw rows • {info.column_count} columns • {info.duplicate_count.toLocaleString()} duplicates
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <button
                  onClick={handleClean}
                  disabled={busy !== null}
                  className="btn-primary text-xs"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {busy === 'clean' ? 'Running Pipeline...' : 'Run Clean Pipeline'}
                </button>
                {info.cleaned && (
                  <>
                    <a href={api.exportDatasetUrl('csv', activeRole)} className="btn-secondary text-xs">
                      <Download className="h-3.5 w-3.5 text-emerald-400" /> CSV
                    </a>
                    <a href={api.exportDatasetUrl('parquet', activeRole)} className="btn-secondary text-xs">
                      <Download className="h-3.5 w-3.5 text-cyan-400" /> Parquet
                    </a>
                  </>
                )}
              </div>
            </div>

            {/* Dynamic Schema Mapper */}
            <div className="mb-6 rounded-xl border border-white/10 bg-black/25 p-4">
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <h4 className="text-sm font-semibold text-white">Dynamic Schema Mapper</h4>
                  <p className="text-xs text-slate-400">Map source columns to canonical keys (auto-detected on ingest)</p>
                </div>
                <button
                  onClick={handleSaveSchema}
                  disabled={busy !== null}
                  className="btn-secondary py-1.5 text-xs"
                >
                  <Save className="h-3.5 w-3.5 text-cyan-400" /> Save Map
                </button>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {CANONICAL_KEYS.map((key) => (
                  <label key={key} className="block text-xs">
                    <span className="mb-1 block font-mono text-cyan-300">
                      {key}
                      {(key === 'review_text' || key === 'rating') && (
                        <span className="ml-1 text-rose-400">*</span>
                      )}
                    </span>
                    <select
                      value={schemaDraft[key] || ''}
                      onChange={(e) =>
                        setSchemaDraft((p) => ({ ...p, [key]: e.target.value || null }))
                      }
                      className="input-dark py-2 text-xs"
                    >
                      <option value="">— Unmapped —</option>
                      {info.columns.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>
            </div>

            {/* Missing Value Diagnostics */}
            <h4 className="mb-2.5 text-sm font-semibold text-white">Missing-Value Diagnostics</h4>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
              {Object.entries(info.missing_values || {}).map(([col, cnt]) => {
                const pct = info.row_count ? ((cnt / info.row_count) * 100).toFixed(1) : '0.0';
                return (
                  <div key={col} className="rounded-xl border border-white/[0.06] bg-white/[0.03] p-3 text-xs">
                    <div className="truncate font-mono text-slate-200">{col}</div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className="text-slate-400">{info.dtypes?.[col]}</span>
                      <span className={cnt > 0 ? 'font-semibold text-amber-300' : 'text-emerald-300'}>
                        {cnt} ({pct}%)
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Sample Rows */}
          <div className="glass-card p-5">
            <h4 className="mb-3 text-sm font-semibold text-white">Sample Rows (Privacy-Masked Preview)</h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    {info.columns.slice(0, 7).map((col) => (
                      <th key={col} className="whitespace-nowrap pb-2.5 pr-4 font-mono">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {(info.sample_rows || []).slice(0, 5).map((row, idx) => (
                    <tr key={idx}>
                      {info.columns.slice(0, 7).map((col) => (
                        <td key={col} className="max-w-[220px] truncate py-2.5 pr-4 text-slate-300">
                          {row[col] !== null && row[col] !== undefined ? String(row[col]) : '—'}
                        </td>
                      ))}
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
