import React, { useEffect, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  Check,
  Code2,
  Copy,
  Download,
  FileCode2,
  FolderOpen,
  Search,
  X,
} from 'lucide-react';
import { api } from '../services/api';

export default function CodeExplorerModal({ open, onClose, activeRole = 'Admin' }) {
  const [index, setIndex] = useState(null);
  const [selectedPath, setSelectedPath] = useState(null);
  const [fileData, setFileData] = useState(null);
  const [loadingList, setLoadingList] = useState(false);
  const [loadingFile, setLoadingFile] = useState(false);
  const [error, setError] = useState(null);
  const [search, setSearch] = useState('');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!open) return;
    setLoadingList(true);
    setError(null);
    api
      .codeFiles()
      .then((res) => {
        setIndex(res);
        if (!selectedPath && res.files?.length > 0) {
          const preferred =
            res.files.find((f) => f.path === 'backend/main.py') || res.files[0];
          setSelectedPath(preferred.path);
        }
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoadingList(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open || !selectedPath) return;
    setLoadingFile(true);
    setCopied(false);
    api
      .codeFile(selectedPath)
      .then(setFileData)
      .catch((err) => setError(err.message))
      .finally(() => setLoadingFile(false));
  }, [open, selectedPath]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const grouped = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (index?.files || []).filter(
      (f) => !q || f.path.toLowerCase().includes(q)
    );
    const map = {};
    list.forEach((f) => {
      if (!map[f.folder]) map[f.folder] = [];
      map[f.folder].push(f);
    });
    return map;
  }, [index, search]);

  const handleCopy = async () => {
    if (!fileData?.content) return;
    try {
      await navigator.clipboard.writeText(fileData.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {}
  };

  const handleDownloadSingle = () => {
    if (!fileData?.content) return;
    const blob = new Blob([fileData.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileData.name || 'file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 backdrop-blur-sm md:p-6"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 12 }}
            transition={{ duration: 0.2 }}
            onClick={(e) => e.stopPropagation()}
            className="flex h-[90vh] w-full max-w-[1440px] flex-col overflow-hidden rounded-2xl border border-rose-500/35 bg-[#09090B] shadow-2xl"
          >
            {/* Header */}
            <div className="flex flex-col gap-3 border-b border-white/10 bg-gradient-to-r from-rose-600/20 via-[#0B1120] to-cyan-600/15 px-5 py-3.5 md:flex-row md:items-center md:justify-between">
              <div className="flex items-center gap-3">
                <div className="h-10 w-10 shrink-0 overflow-hidden rounded-xl border border-rose-400/50 bg-white shadow-lg">
                  <img
                    src="/source-code-logo.jpg?v=1"
                    alt="Source Code"
                    className="h-full w-full object-contain"
                  />
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-bold text-white">
                      Amazon Review Intelligence — Entire Source Code
                    </h2>
                    <span className="badge border-rose-500/35 bg-rose-500/15 text-rose-200">
                      <Code2 className="h-3 w-3" />
                      {index ? `${index.total_files} files • ${index.total_lines.toLocaleString()} lines` : 'Scanning...'}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    Inspect every backend, ML, PySpark, Big Data, ISM & React file — excludes <code>node_modules</code>, <code>.venv</code>, data binaries & secrets
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={api.codeDownloadUrl(activeRole)}
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-rose-600 via-red-500 to-cyan-500 px-4 py-2 text-xs font-semibold text-white shadow-lg transition hover:brightness-110"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Entire Code (.zip)
                </a>
                <button
                  onClick={onClose}
                  title="Close (Esc)"
                  className="rounded-xl border border-white/10 bg-white/[0.04] p-2 text-slate-300 hover:bg-white/10 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {error && (
              <div className="border-b border-rose-500/30 bg-rose-500/10 px-5 py-2.5 text-xs text-rose-200">
                {error}
              </div>
            )}

            {/* Main Split Pane */}
            <div className="flex min-h-0 flex-1 flex-col md:flex-row">
              {/* Left File Tree */}
              <div className="flex max-h-56 w-full shrink-0 flex-col border-b border-white/10 bg-[#0B1120]/90 md:max-h-none md:w-72 md:border-b-0 md:border-r">
                <div className="border-b border-white/10 p-3">
                  <div className="relative">
                    <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
                    <input
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                      placeholder="Filter files..."
                      className="input-dark py-1.5 pl-8 text-xs"
                    />
                  </div>
                </div>
                <div className="flex-1 space-y-3 overflow-y-auto p-3 text-xs">
                  {loadingList && (
                    <div className="py-8 text-center text-slate-400">Loading project files...</div>
                  )}
                  {!loadingList &&
                    Object.entries(grouped).map(([folder, files]) => (
                      <div key={folder}>
                        <div className="mb-1.5 flex items-center gap-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          <FolderOpen className="h-3 w-3 text-cyan-400" />
                          {folder} ({files.length})
                        </div>
                        <div className="space-y-0.5">
                          {files.map((f) => {
                            const active = selectedPath === f.path;
                            return (
                              <button
                                key={f.path}
                                onClick={() => setSelectedPath(f.path)}
                                className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition ${
                                  active
                                    ? 'border border-rose-400/40 bg-rose-500/15 text-white'
                                    : 'border border-transparent text-slate-300 hover:bg-white/[0.05] hover:text-white'
                                }`}
                              >
                                <span className="flex min-w-0 items-center gap-1.5">
                                  <FileCode2 className={`h-3 w-3 shrink-0 ${active ? 'text-rose-300' : 'text-cyan-400/80'}`} />
                                  <span className="truncate font-mono text-[11px]">
                                    {f.path.replace(`${folder}/`, '')}
                                  </span>
                                </span>
                                <span className="shrink-0 font-mono text-[9px] text-slate-500">
                                  {f.lines}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                </div>
              </div>

              {/* Right Code Viewer */}
              <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-[#05070B]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 bg-[#0F172A]/80 px-4 py-2.5 text-xs">
                  <div className="flex min-w-0 flex-1 items-center gap-2 font-mono text-cyan-300">
                    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-rose-300" />
                    <span className="truncate">{fileData?.path || selectedPath || 'Select a file'}</span>
                    {fileData && (
                      <span className="shrink-0 rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {fileData.lines} lines • {fileData.language}
                      </span>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      onClick={handleCopy}
                      disabled={!fileData}
                      className="btn-secondary px-2.5 py-1 text-[11px]"
                    >
                      {copied ? <><Check className="h-3 w-3 text-emerald-400" /> Copied</> : <><Copy className="h-3 w-3" /> Copy</>}
                    </button>
                    <button
                      onClick={handleDownloadSingle}
                      disabled={!fileData}
                      className="btn-secondary px-2.5 py-1 text-[11px]"
                    >
                      <Download className="h-3 w-3 text-cyan-400" /> File
                    </button>
                  </div>
                </div>

                <div className="flex-1 overflow-auto font-mono text-[12px] leading-5">
                  {loadingFile ? (
                    <div className="flex h-48 items-center justify-center text-slate-400">
                      Loading file contents...
                    </div>
                  ) : fileData ? (
                    <table className="w-full border-collapse">
                      <tbody>
                        {fileData.content.split('\n').map((line, idx) => (
                          <tr key={idx} className="hover:bg-white/[0.03]">
                            <td className="w-12 select-none border-r border-white/[0.06] pr-3 text-right align-top text-[11px] text-slate-600">
                              {idx + 1}
                            </td>
                            <td className="whitespace-pre pl-4 pr-6 text-slate-200">
                              {line || ' '}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <div className="flex h-48 items-center justify-center text-slate-500">
                      Select any file on the left to inspect its source code.
                    </div>
                  )}
                </div>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
