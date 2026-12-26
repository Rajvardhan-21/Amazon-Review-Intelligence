import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Code2,
  Eye,
  EyeOff,
  GraduationCap,
  Maximize2,
  MessageSquare,
  Minimize2,
  Send,
  ShieldCheck,
  Shuffle,
  Sparkles,
  User,
  X,
  XCircle,
} from 'lucide-react';
import { api } from '../services/api';

const QUICK_CHIPS = [
  'How many total records are in the dataset?',
  'Which category has the worst rating?',
  'Which aspect has the most complaints?',
  'What is the model accuracy and performance?',
  'What is the ANOVA & correlation p-value?',
  'How many fake or flagged reviews?',
  'Analyze: Great battery but terrible delivery',
  'Show negative reviews about packaging',
  'Did I implement Apriori?',
];

function renderInline(str) {
  if (!str) return null;
  const parts = String(str).split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((p, idx) => {
    if (p.startsWith('**') && p.endsWith('**')) {
      return (
        <strong key={idx} className="font-semibold text-white">
          {p.slice(2, -2)}
        </strong>
      );
    }
    if (p.startsWith('`') && p.endsWith('`')) {
      return (
        <code
          key={idx}
          className="rounded bg-white/10 px-1 py-0.5 font-mono text-[10px] text-cyan-300"
        >
          {p.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{p}</span>;
  });
}

function SimpleMarkdown({ text }) {
  if (!text) return null;
  const lines = String(text).split('\n');
  return (
    <div className="space-y-1.5 text-xs leading-relaxed text-slate-200">
      {lines.map((line, i) => {
        if (line.startsWith('### ')) {
          return (
            <h4 key={i} className="mt-1 text-xs font-bold text-cyan-200">
              {line.slice(4)}
            </h4>
          );
        }
        if (line.startsWith('> ')) {
          return (
            <blockquote
              key={i}
              className="rounded-lg border-l-2 border-cyan-400/60 bg-black/25 px-2.5 py-1.5 text-[11px] text-slate-300"
            >
              {renderInline(line.slice(2))}
            </blockquote>
          );
        }
        if (line.startsWith('- ')) {
          return (
            <div key={i} className="flex gap-1.5 pl-0.5 text-[12px]">
              <span className="text-cyan-400">•</span>
              <span>{renderInline(line.slice(2))}</span>
            </div>
          );
        }
        if (!line.trim()) return <div key={i} className="h-0.5" />;
        return (
          <p key={i} className="text-[12px]">
            {renderInline(line)}
          </p>
        );
      })}
    </div>
  );
}

function StatusPill({ status }) {
  if (status === 'implemented') {
    return (
      <span className="badge border-emerald-500/30 bg-emerald-500/15 px-2 py-0.5 text-[10px] text-emerald-300">
        <CheckCircle2 className="h-2.5 w-2.5" /> Implemented
      </span>
    );
  }
  if (status === 'optional_not_installed') {
    return (
      <span className="badge border-amber-500/30 bg-amber-500/15 px-2 py-0.5 text-[10px] text-amber-300">
        <AlertCircle className="h-2.5 w-2.5" /> Optional
      </span>
    );
  }
  return (
    <span className="badge border-rose-500/30 bg-rose-500/15 px-2 py-0.5 text-[10px] text-rose-300">
      <XCircle className="h-2.5 w-2.5" /> Not Implemented
    </span>
  );
}

function CompactAlgoCard({ card, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="rounded-xl border border-white/10 bg-[#09090B]/80 p-3 text-[11px]">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-start justify-between gap-2 text-left"
      >
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-semibold text-white">{card.name}</span>
            <StatusPill status={card.status} />
          </div>
          <p className="mt-1 line-clamp-2 text-[10px] text-slate-400">
            {renderInline(card.purpose)}
          </p>
        </div>
        {open ? (
          <ChevronUp className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
        ) : (
          <ChevronDown className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
        )}
      </button>

      {open && (
        <div className="mt-3 space-y-2 border-t border-white/10 pt-2.5">
          <div>
            <div className="text-[9px] font-semibold uppercase tracking-wider text-cyan-400">
              Working Principle
            </div>
            <p className="mt-0.5 leading-relaxed text-slate-300">
              {renderInline(card.working_principle)}
            </p>
          </div>
          <div>
            <div className="text-[9px] font-semibold uppercase tracking-wider text-violet-400">
              Math
            </div>
            <p className="mt-0.5 font-mono text-[10px] leading-relaxed text-violet-200">
              {card.math_explanation}
            </p>
          </div>
          <div>
            <div className="text-[9px] font-semibold uppercase tracking-wider text-emerald-400">
              Why Selected
            </div>
            <p className="mt-0.5 text-slate-300">{renderInline(card.why_selected)}</p>
          </div>
          <div className="flex items-center gap-1.5 rounded-lg bg-black/40 px-2 py-1 font-mono text-[10px] text-cyan-300">
            <Code2 className="h-3 w-3 shrink-0" />
            <span className="truncate">{card.implementation}</span>
          </div>
          {card.actual_metrics && (
            <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2 py-1 text-[10px] font-medium text-emerald-200">
              {card.actual_metrics}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function AiAssistantWidget({ activeRole = 'Admin' }) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [tab, setTab] = useState('chat');

  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      reply:
        "Hello! I'm **AI Assistant**.\n\nAsk me about **total records**, **algorithms used**, **model accuracy & Macro F1**, **dataset KPIs**, **website features**, or **Viva questions** — all verified from your live code and data!",
      transparency_badge: 'Codebase + Live Data Verified',
      suggested_followups: [
        'How many total records are in the dataset?',
        'Which algorithms are used?',
        'What is the model accuracy and performance?',
      ],
    },
  ]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);

  const [kb, setKb] = useState(null);
  const [statusFilter, setStatusFilter] = useState('all');

  const [viva, setViva] = useState(null);
  const [vivaLevel, setVivaLevel] = useState('all');
  const [revealed, setRevealed] = useState({});
  const [spotId, setSpotId] = useState(null);

  const endRef = useRef(null);

  useEffect(() => {
    // Lazy-load KB & Viva only when the user actually switches to those tabs
    if (open && tab === 'kb' && !kb) {
      api.reviewGptKb().then(setKb).catch(() => {});
    }
    if (open && tab === 'viva' && !viva) {
      api.reviewGptViva('all').then(setViva).catch(() => {});
    }
  }, [open, tab, kb, viva]);

  useEffect(() => {
    if (open && tab === 'chat') {
      endRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, open, tab]);

  const sendMessage = async (textOverride) => {
    const q = (textOverride ?? input).trim();
    if (!q || sending) return;
    setTab('chat');
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', reply: q }]);
    setSending(true);
    try {
      const historyPayload = messages.slice(-6).map((m) => ({
        role: m.role,
        content: m.reply || '',
      }));
      const res = await api.reviewGptChat({
        message: q,
        mode: 'explain',
        history: historyPayload,
        actor_role: activeRole,
      });
      setMessages((prev) => [...prev, { role: 'assistant', ...res }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          reply: `Unable to reach backend: ${err.message}`,
          transparency_badge: 'Connection Error',
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const filteredAlgos = useMemo(() => {
    if (!kb?.algorithms) return [];
    return kb.algorithms.filter((a) => statusFilter === 'all' || a.status === statusFilter);
  }, [kb, statusFilter]);

  const loadViva = (lvl) => {
    setVivaLevel(lvl);
    setSpotId(null);
    api.reviewGptViva(lvl).then(setViva).catch(() => {});
  };

  const shuffleViva = () => {
    if (!viva?.questions?.length) return;
    const pick = viva.questions[Math.floor(Math.random() * viva.questions.length)];
    setSpotId(pick.id);
    setRevealed((p) => ({ ...p, [pick.id]: false }));
  };

  return (
    <>
      {/* Floating Chat Panel */}
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 20, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 20, scale: 0.96 }}
            transition={{ duration: 0.2 }}
            className={`fixed z-50 flex flex-col overflow-hidden rounded-2xl border border-cyan-400/25 bg-[#0B1120]/95 shadow-2xl backdrop-blur-2xl ${
              expanded
                ? 'bottom-20 right-5 h-[calc(100vh-6.5rem)] w-[min(760px,calc(100vw-2.5rem))]'
                : 'bottom-24 right-5 h-[580px] max-h-[calc(100vh-7.5rem)] w-[min(420px,calc(100vw-2.5rem))]'
            }`}
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-white/10 bg-gradient-to-r from-blue-600/20 via-cyan-500/15 to-emerald-500/15 px-4 py-3">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center overflow-hidden rounded-xl border border-cyan-400/40 bg-white shadow-glowCyan">
                  <img
                    src="/ai-assistant-logo.jpg?v=2"
                    alt="AI Assistant"
                    className="h-full w-full object-contain p-0.5"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                    AI Assistant
                    <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  </div>
                  <div className="text-[10px] text-cyan-200/80">
                    Algorithms • Accuracy • Live Records • Viva
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-1">
                <button
                  onClick={() => setExpanded((e) => !e)}
                  title={expanded ? 'Shrink' : 'Expand'}
                  className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 hover:text-white"
                >
                  {expanded ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
                </button>
                <button
                  onClick={() => setOpen(false)}
                  title="Close"
                  className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Mode Tabs */}
            <div className="flex items-center gap-1 border-b border-white/10 bg-black/25 px-3 py-2">
              {[
                { id: 'chat', label: 'Chat', icon: MessageSquare },
                { id: 'kb', label: 'Algorithms', icon: BookOpen },
                { id: 'viva', label: 'Viva Prep', icon: GraduationCap },
              ].map((t) => {
                const Icon = t.icon;
                const active = tab === t.id;
                return (
                  <button
                    key={t.id}
                    onClick={() => setTab(t.id)}
                    className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] font-medium transition ${
                      active
                        ? 'border border-cyan-400/40 bg-cyan-500/20 text-cyan-200'
                        : 'text-slate-400 hover:bg-white/[0.05] hover:text-slate-200'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {t.label}
                  </button>
                );
              })}
            </div>

            {/* TAB: CHAT */}
            {tab === 'chat' && (
              <>
                <div className="flex-1 space-y-3 overflow-y-auto p-3.5">
                  {messages.map((m, i) => (
                    <div
                      key={i}
                      className={`flex gap-2 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
                    >
                      {m.role === 'assistant' && (
                        <div className="flex h-7 w-7 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-cyan-400/30 bg-white">
                          <img
                            src="/ai-assistant-logo.jpg?v=2"
                            alt="AI"
                            className="h-full w-full object-contain p-0.5"
                          />
                        </div>
                      )}
                      <div
                        className={`max-w-[85%] space-y-2 rounded-2xl p-3 ${
                          m.role === 'user'
                            ? 'border border-blue-500/35 bg-blue-600/25 text-white'
                            : 'border border-white/10 bg-white/[0.04]'
                        }`}
                      >
                        {m.transparency_badge && (
                          <div className="inline-flex items-center gap-1 rounded-full bg-black/35 px-2 py-0.5 text-[9px] font-medium text-cyan-300">
                            <ShieldCheck className="h-2.5 w-2.5" />
                            {m.transparency_badge}
                          </div>
                        )}
                        <SimpleMarkdown text={m.reply} />
                        {m.algorithm_card && (
                          <CompactAlgoCard card={m.algorithm_card} defaultOpen />
                        )}
                        {m.suggested_followups?.length > 0 && (
                          <div className="flex flex-wrap gap-1 pt-1">
                            {m.suggested_followups.slice(0, 3).map((f) => (
                              <button
                                key={f}
                                onClick={() => sendMessage(f)}
                                className="rounded-md border border-cyan-500/25 bg-cyan-500/[0.08] px-2 py-0.5 text-[10px] text-cyan-200 hover:bg-cyan-500/20"
                              >
                                {f}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                      {m.role === 'user' && (
                        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-violet-500/30 bg-violet-500/15 text-violet-300">
                          <User className="h-3.5 w-3.5" />
                        </div>
                      )}
                    </div>
                  ))}
                  {sending && (
                    <div className="flex items-center gap-2 text-[11px] text-cyan-300">
                      <Sparkles className="h-3.5 w-3.5 animate-spin" /> Checking live data & codebase...
                    </div>
                  )}
                  <div ref={endRef} />
                </div>

                {/* Quick Chips */}
                <div className="flex gap-1.5 overflow-x-auto border-t border-white/[0.06] bg-black/20 px-3 py-2">
                  {QUICK_CHIPS.map((c) => (
                    <button
                      key={c}
                      onClick={() => sendMessage(c)}
                      className="shrink-0 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[10px] text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200"
                    >
                      {c}
                    </button>
                  ))}
                </div>

                {/* Input */}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    sendMessage();
                  }}
                  className="flex items-center gap-2 border-t border-white/10 bg-black/30 p-3"
                >
                  <input
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder="Ask about algorithms, accuracy, records..."
                    className="input-dark flex-1 py-2 text-xs"
                  />
                  <button
                    type="submit"
                    disabled={sending || !input.trim()}
                    className="btn-primary px-3 py-2"
                  >
                    <Send className="h-3.5 w-3.5" />
                  </button>
                </form>
              </>
            )}

            {/* TAB: ALGORITHMS KB */}
            {tab === 'kb' && (
              <div className="flex-1 space-y-3 overflow-y-auto p-3.5">
                {kb && (
                  <div className="grid grid-cols-3 gap-2 text-center text-[10px]">
                    <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/10 py-1.5 text-emerald-300">
                      <div className="text-sm font-bold">{kb.summary_counts.implemented}</div>
                      Implemented
                    </div>
                    <div className="rounded-lg border border-amber-500/20 bg-amber-500/10 py-1.5 text-amber-300">
                      <div className="text-sm font-bold">{kb.summary_counts.optional_not_installed}</div>
                      Optional
                    </div>
                    <div className="rounded-lg border border-rose-500/20 bg-rose-500/10 py-1.5 text-rose-300">
                      <div className="text-sm font-bold">{kb.summary_counts.not_implemented}</div>
                      Absent
                    </div>
                  </div>
                )}
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="input-dark py-1.5 text-xs"
                >
                  <option value="all">All Statuses</option>
                  <option value="implemented">Implemented Only</option>
                  <option value="optional_not_installed">Optional (Not Installed)</option>
                  <option value="not_implemented">Not Implemented</option>
                </select>
                <div className="space-y-2">
                  {filteredAlgos.map((a) => (
                    <CompactAlgoCard key={a.id} card={a} />
                  ))}
                </div>
              </div>
            )}

            {/* TAB: VIVA PREP */}
            {tab === 'viva' && (
              <div className="flex-1 space-y-3 overflow-y-auto p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap gap-1">
                    {['all', 'beginner', 'intermediate', 'advanced', 'practical', 'architecture'].map(
                      (lvl) => (
                        <button
                          key={lvl}
                          onClick={() => loadViva(lvl)}
                          className={`rounded-md border px-2 py-0.5 text-[10px] capitalize ${
                            vivaLevel === lvl
                              ? 'border-violet-400/50 bg-violet-500/20 text-violet-200'
                              : 'border-white/10 text-slate-400 hover:text-white'
                          }`}
                        >
                          {lvl}
                        </button>
                      )
                    )}
                  </div>
                  <button onClick={shuffleViva} className="btn-secondary px-2 py-1 text-[10px]">
                    <Shuffle className="h-3 w-3 text-cyan-400" /> Random
                  </button>
                </div>

                <div className="space-y-2.5">
                  {(viva?.questions || [])
                    .filter((q) => !spotId || q.id === spotId)
                    .map((q) => {
                      const isOpen = !!revealed[q.id];
                      return (
                        <div key={q.id} className="rounded-xl border border-white/10 bg-[#09090B]/80 p-3">
                          <div className="mb-1 flex items-center justify-between gap-2">
                            <span className="badge border-violet-500/30 bg-violet-500/15 px-2 py-0 text-[9px] capitalize text-violet-200">
                              {q.level}
                            </span>
                            <button
                              onClick={() => setRevealed((p) => ({ ...p, [q.id]: !p[q.id] }))}
                              className="inline-flex items-center gap-1 text-[10px] font-medium text-cyan-300 hover:text-cyan-200"
                            >
                              {isOpen ? (
                                <>
                                  <EyeOff className="h-3 w-3" /> Hide
                                </>
                              ) : (
                                <>
                                  <Eye className="h-3 w-3" /> Answer
                                </>
                              )}
                            </button>
                          </div>
                          <div className="text-xs font-semibold text-white">{q.question}</div>
                          {isOpen && (
                            <div className="mt-2.5 space-y-2 border-t border-white/10 pt-2">
                              <SimpleMarkdown text={q.answer} />
                              <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-2 py-1.5 text-[10px] text-amber-200">
                                <strong>Pro Tip:</strong> {q.examiner_tip}
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  {spotId && (
                    <button onClick={() => setSpotId(null)} className="btn-secondary w-full py-1.5 text-[11px]">
                      Show All Questions
                    </button>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Bottom-Right Floating Launcher Button with Attached Logo */}
      <motion.button
        whileHover={{ scale: 1.05 }}
        whileTap={{ scale: 0.96 }}
        onClick={() => setOpen((o) => !o)}
        className="fixed bottom-5 right-5 z-50 flex items-center gap-2.5 rounded-full border border-cyan-400/45 bg-gradient-to-r from-[#0B1120]/95 via-[#0F172A]/95 to-[#0B1120]/95 py-2 pl-2 pr-4 shadow-[0_10px_35px_rgba(6,182,212,0.35)] backdrop-blur-xl transition hover:border-cyan-300"
      >
        <div className="relative flex h-12 w-12 items-center justify-center overflow-hidden rounded-full border-2 border-cyan-300/70 bg-white shadow-inner">
          <img
            src="/ai-assistant-logo.jpg?v=2"
            alt="AI Assistant Logo"
            className="h-full w-full object-contain p-0.5"
          />
          <span className="absolute bottom-0.5 right-0.5 h-2.5 w-2.5 rounded-full border border-white bg-emerald-400" />
        </div>
        <div className="text-left leading-tight">
          <div className="text-xs font-bold text-white">AI Assistant</div>
          <div className="text-[10px] text-cyan-300">{open ? 'Close chat' : 'Ask me anything'}</div>
        </div>
      </motion.button>
    </>
  );
}
