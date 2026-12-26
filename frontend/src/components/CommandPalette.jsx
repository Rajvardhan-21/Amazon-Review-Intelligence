import React, { useEffect, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowRight, Search, X } from 'lucide-react';

export default function CommandPalette({ open, onClose, navItems, onSelect, onOpenPdf }) {
  const [query, setQuery] = useState('');

  useEffect(() => {
    if (open) setQuery('');
  }, [open]);

  const actions = useMemo(() => {
    const base = navItems.map((item) => ({
      id: item.id,
      label: item.label,
      description: item.description,
      icon: item.icon,
      run: () => {
        onSelect(item.id);
        onClose();
      },
    }));
    base.push({
      id: 'export-pdf',
      label: 'Download Executive PDF Report',
      description: 'Generate ReportLab PDF summary of KPIs, stats, ML, ABSA & ISM',
      icon: ArrowRight,
      run: () => {
        onOpenPdf();
        onClose();
      },
    });
    const q = query.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (a) => a.label.toLowerCase().includes(q) || a.description.toLowerCase().includes(q)
    );
  }, [navItems, query, onSelect, onClose, onOpenPdf]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-[12vh] backdrop-blur-sm"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: -8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: -8 }}
            onClick={(e) => e.stopPropagation()}
            className="glass-card w-full max-w-xl overflow-hidden border-white/15 bg-[#0B1120]/95 shadow-2xl"
          >
            <div className="flex items-center gap-3 border-b border-white/10 px-4 py-3.5">
              <Search className="h-4 w-4 text-cyan-400" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Jump to a module or action..."
                className="flex-1 bg-transparent text-sm text-white placeholder-slate-400 outline-none"
              />
              <button
                onClick={onClose}
                className="rounded-lg p-1 text-slate-400 transition hover:bg-white/10 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="max-h-80 overflow-y-auto p-2">
              {actions.length === 0 ? (
                <p className="px-4 py-8 text-center text-sm text-slate-500">No matching commands found.</p>
              ) : (
                actions.map((action) => {
                  const Icon = action.icon;
                  return (
                    <button
                      key={action.id}
                      onClick={action.run}
                      className="flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left transition hover:bg-white/[0.06]"
                    >
                      <div className="flex items-center gap-3">
                        <div className="rounded-lg border border-white/10 bg-white/[0.04] p-2 text-cyan-300">
                          <Icon className="h-4 w-4" />
                        </div>
                        <div>
                          <div className="text-sm font-medium text-slate-100">{action.label}</div>
                          <div className="text-xs text-slate-400">{action.description}</div>
                        </div>
                      </div>
                      <ArrowRight className="h-4 w-4 text-slate-500" />
                    </button>
                  );
                })
              )}
            </div>
            <div className="flex items-center justify-between border-t border-white/10 bg-black/20 px-4 py-2 text-[11px] text-slate-500">
              <span>Amazon Review Intelligence • Group 10</span>
              <span>ESC to close</span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
