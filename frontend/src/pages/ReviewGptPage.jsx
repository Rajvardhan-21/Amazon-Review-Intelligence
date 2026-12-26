import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Code2,
  Eye,
  EyeOff,
  GraduationCap,
  Send,
  ShieldCheck,
  Shuffle,
  Sparkles,
  User,
  XCircle,
} from 'lucide-react';
import { api } from '../services/api';
import { PageHeader, SkeletonBlock } from '../components/UIPrimitives';

const QUICK_PROMPTS = [
  'Which algorithms have I used in this project?',
  'How does my VADER sentiment algorithm work?',
  'Which ML model produces the best results?',
  'Explain the math of LinearSVC',
  'Why did I choose ComplementNB?',
  'Explain ANOVA vs Kruskal-Wallis',
  'Did I implement Apriori or regression?',
  'How many reviews and KPIs are in my dataset?',
  'Explain my complete project architecture',
  'What libraries have I used and why?',
];

function StatusPill({ status }) {
  if (status === 'implemented') {
    return (
      <span className="badge border-emerald-500/30 bg-emerald-500/15 text-emerald-300">
        <CheckCircle2 className="h-3 w-3" /> Implemented
      </span>
    );
  }
  if (status === 'optional_not_installed') {
    return (
      <span className="badge border-amber-500/30 bg-amber-500/15 text-amber-300">
        <AlertCircle className="h-3 w-3" /> Optional (Not Installed)
      </span>
    );
  }
  if (status === 'imported_or_configured_only') {
    return (
      <span className="badge border-blue-500/30 bg-blue-500/15 text-blue-300">
        Configured Only
      </span>
    );
  }
  return (
    <span className="badge border-rose-500/30 bg-rose-500/15 text-rose-300">
      <XCircle className="h-3 w-3" /> Not Implemented
    </span>
  );
}

function SimpleMarkdown({ text }) {
  if (!text) return null;
  const lines = String(text).split('\n');
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
      {lines.map((line, i) => {
        if (line.startsWith('### ')) {
          return (
            <h4 key={i} className="mt-2 text-sm font-bold text-cyan-200">
              {line.slice(4)}
            </h4>
          );
        }
        if (line.startsWith('> ')) {
          return (
            <blockquote key={i} className="rounded-lg border-l-2 border-cyan-400/60 bg-black/25 px-3 py-2 text-xs text-slate-300">
              {renderInline(line.slice(2))}
            </blockquote>
          );
        }
        if (line.startsWith('- ')) {
          return (
            <div key={i} className="flex gap-2 pl-1 text-[13px]">
              <span className="text-cyan-400">•</span>
              <span>{renderInline(line.slice(2))}</span>
            </div>
          );
        }
        if (!line.trim()) return <div key={i} className="h-1" />;
        return <p key={i} className="text-[13px]">{renderInline(line)}</p>;
      })}
    </div>
  );
}

function renderInline(str) {
  const parts = str.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((p, idx) => {
    if (p.startsWith('**') && p.endsWith('**')) {
      return <strong key={idx} className="font-semibold text-white">{p.slice(2, -2)}</strong>;
    }
    if (p.startsWith('`') && p.endsWith('`')) {
      return (
        <code key={idx} className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">
          {p.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{p}</span>;
  });
}

function AlgorithmDetailCard({ card, defaultOpen = true }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="rounded-2xl border border-white/10 bg-[#09090B]/70 p-4">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-start justify-between gap-3 text-left"
      >
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h4 className="text-sm font-bold text-white">{card.name}</h4>
            <StatusPill status={card.status} />
            <span className="badge border-white/10 bg-white/[0.04] text-slate-300">{card.category}</span>
          </div>
          <p className="mt-1 text-xs text-slate-400">{card.purpose}</p>
        </div>
        {open ? <ChevronUp className="h-4 w-4 shrink-0 text-slate-400" /> : <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />}
      </button>

      {open && (
        <div className="mt-4 space-y-3 border-t border-white/10 pt-4 text-xs">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-cyan-400">2. Working Principle</div>
              <p className="leading-relaxed text-slate-300">{card.working_principle}</p>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-violet-400">3. Mathematical Explanation</div>
              <p className="font-mono text-[11px] leading-relaxed text-violet-200">{card.math_explanation}</p>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-blue-400">4. Input & Output</div>
              <p className="leading-relaxed text-slate-300">{card.input_output}</p>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-emerald-400">5. Why Selected</div>
              <p className="leading-relaxed text-slate-300">{card.why_selected}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {card.advantages?.length > 0 && (
              <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/[0.04] p-3">
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">6. Advantages</div>
                <ul className="space-y-1 text-slate-300">
                  {card.advantages.map((a, i) => <li key={i}>• {a}</li>)}
                </ul>
              </div>
            )}
            {card.limitations?.length > 0 && (
              <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.04] p-3">
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-amber-300">7. Limitations</div>
                <ul className="space-y-1 text-slate-300">
                  {card.limitations.map((l, i) => <li key={i}>• {l}</li>)}
                </ul>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-2 rounded-xl border border-white/[0.08] bg-black/35 p-3 md:flex-row md:items-center md:justify-between">
            <div className="flex items-center gap-2 font-mono text-[11px] text-cyan-300">
              <Code2 className="h-3.5 w-3.5 shrink-0" />
              <span>{card.implementation}</span>
            </div>
            {card.actual_metrics && (
              <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200">
                {card.actual_metrics}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default function ReviewGptPage({ activeRole }) {
  const [tab, setTab] = useState('chat');

  // Chat state
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      reply:
        "Welcome to **ReviewGPT** — your codebase-verified technical & viva assistant for **Amazon Review Intelligence**.\n\nEvery answer is grounded directly in an automatic AST scan of your actual source files and live Parquet/ML metrics — zero hallucinations, zero invented numbers.",
      transparency_badge: 'Codebase-Grounded Engine',
      suggested_followups: [
        'Which algorithms have I used in this project?',
        'Which ML model produces the best results?',
        'How does my VADER sentiment algorithm work?',
        'Did I implement Apriori or regression?',
      ],
    },
  ]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);

  // KB state
  const [kb, setKb] = useState(null);
  const [kbLoading, setKbLoading] = useState(false);
  const [catFilter, setCatFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');

  // Viva state
  const [viva, setViva] = useState(null);
  const [vivaLevel, setVivaLevel] = useState('all');
  const [revealed, setRevealed] = useState({});
  const [practiced, setPracticed] = useState({});
  const [spotId, setSpotId] = useState(null);

  const loadKb = async () => {
    setKbLoading(true);
    try {
      const res = await api.reviewGptKb();
      setKb(res);
    } catch (err) {
      console.error(err);
    } finally {
      setKbLoading(false);
    }
  };

  const loadViva = async (lvl = vivaLevel) => {
    try {
      const res = await api.reviewGptViva(lvl);
      setViva(res);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    loadKb();
    loadViva('all');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const sendMessage = async (textToSend) => {
    const q = (textToSend ?? input).trim();
    if (!q || sending) return;
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', reply: q }]);
    setSending(true);
    try {
      const res = await api.reviewGptChat({
        message: q,
        mode: 'explain',
        actor_role: activeRole,
      });
      setMessages((prev) => [...prev, { role: 'assistant', ...res }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          reply: `Unable to reach ReviewGPT endpoint: ${err.message}`,
          transparency_badge: 'API Error',
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const filteredAlgos = useMemo(() => {
    if (!kb?.algorithms) return [];
    return kb.algorithms.filter(
      (a) =>
        (catFilter === 'all' || a.category === catFilter) &&
        (statusFilter === 'all' || a.status === statusFilter)
    );
  }, [kb, catFilter, statusFilter]);

  const categories = useMemo(() => {
    if (!kb?.algorithms) return [];
    return ['all', ...Array.from(new Set(kb.algorithms.map((a) => a.category)))];
  }, [kb]);

  const toggleReveal = (id) => {
    setRevealed((p) => ({ ...p, [id]: !p[id] }));
    setPracticed((p) => ({ ...p, [id]: true }));
  };

  const shuffleViva = () => {
    if (!viva?.questions?.length) return;
    const pick = viva.questions[Math.floor(Math.random() * viva.questions.length)];
    setSpotId(pick.id);
    setRevealed((p) => ({ ...p, [pick.id]: false }));
  };

  return (
    <div>
      <PageHeader
        title="ReviewGPT — Technical & Viva Intelligence"
        subtitle="Understands every algorithm, formula, library, file path & live metric in your actual source code"
        badge="AST-Verified KB"
        actions={
          <div className="flex flex-wrap gap-2">
            {[
              { id: 'chat', label: 'Assistant Chat', icon: Bot },
              { id: 'kb', label: 'Algorithm KB', icon: BookOpen },
              { id: 'viva', label: 'Project Viva Mode', icon: GraduationCap },
            ].map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={tab === t.id ? 'btn-primary py-2 text-xs' : 'btn-secondary py-2 text-xs'}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
          </div>
        }
      />

      {/* Top verified KB counters */}
      {kb && (
        <div className="mb-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="glass-card p-3.5 text-xs">
            <div className="text-slate-400">Scanned Source Files</div>
            <div className="mt-1 text-lg font-bold text-white">
              {kb.codebase.python_file_count} Py • {kb.codebase.frontend_file_count} UI
            </div>
          </div>
          <div className="glass-card p-3.5 text-xs">
            <div className="text-slate-400">Implemented Algorithms</div>
            <div className="mt-1 text-lg font-bold text-emerald-300">{kb.summary_counts.implemented}</div>
          </div>
          <div className="glass-card p-3.5 text-xs">
            <div className="text-slate-400">Optional (Not Installed)</div>
            <div className="mt-1 text-lg font-bold text-amber-300">{kb.summary_counts.optional_not_installed}</div>
          </div>
          <div className="glass-card p-3.5 text-xs">
            <div className="text-slate-400">Verified Not Implemented</div>
            <div className="mt-1 text-lg font-bold text-rose-300">{kb.summary_counts.not_implemented}</div>
          </div>
        </div>
      )}

      {/* ==================== TAB 1: CHAT ==================== */}
      {tab === 'chat' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-4">
          <div className="glass-card flex h-[640px] flex-col overflow-hidden lg:col-span-3">
            <div className="flex items-center justify-between border-b border-white/10 bg-black/25 px-5 py-3">
              <div className="flex items-center gap-2 text-xs font-medium text-cyan-200">
                <Sparkles className="h-4 w-4 text-cyan-400" />
                ReviewGPT Technical Assistant
              </div>
              <span className="badge border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
                <ShieldCheck className="h-3 w-3" /> Zero Hallucination
              </span>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              {messages.map((m, i) => (
                <div key={i} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  {m.role === 'assistant' && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/15 text-cyan-300">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}
                  <div
                    className={`max-w-3xl space-y-3 rounded-2xl p-4 ${
                      m.role === 'user'
                        ? 'border border-blue-500/30 bg-blue-600/20 text-white'
                        : 'border border-white/10 bg-white/[0.03]'
                    }`}
                  >
                    {m.transparency_badge && (
                      <div className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-black/30 px-2.5 py-0.5 text-[10px] font-medium text-cyan-300">
                        {m.transparency_badge}
                      </div>
                    )}
                    <SimpleMarkdown text={m.reply} />
                    {m.algorithm_card && <AlgorithmDetailCard card={m.algorithm_card} defaultOpen />}
                    {m.citations?.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[10px] text-slate-400">
                        <Code2 className="h-3 w-3 text-slate-500" />
                        {m.citations.map((c) => (
                          <span key={c} className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-slate-300">
                            {c}
                          </span>
                        ))}
                      </div>
                    )}
                    {m.suggested_followups?.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {m.suggested_followups.map((f) => (
                          <button
                            key={f}
                            onClick={() => sendMessage(f)}
                            className="rounded-lg border border-cyan-500/25 bg-cyan-500/[0.08] px-2.5 py-1 text-[11px] text-cyan-200 transition hover:bg-cyan-500/20"
                          >
                            {f}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  {m.role === 'user' && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-violet-500/30 bg-violet-500/15 text-violet-300">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              ))}
              {sending && (
                <div className="flex items-center gap-2 text-xs text-cyan-300">
                  <Sparkles className="h-4 w-4 animate-spin" /> Scanning verified knowledge base...
                </div>
              )}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage();
              }}
              className="flex items-center gap-2.5 border-t border-white/10 bg-black/25 p-3.5"
            >
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about any algorithm, math formula, library, architecture, dataset KPI, or viva question..."
                className="input-dark flex-1"
              />
              <button type="submit" disabled={sending || !input.trim()} className="btn-primary px-4">
                <Send className="h-4 w-4" />
              </button>
            </form>
          </div>

          <div className="glass-card h-[640px] overflow-y-auto p-4">
            <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Quick Questions
            </h3>
            <div className="space-y-2">
              {QUICK_PROMPTS.map((q) => (
                <button
                  key={q}
                  onClick={() => sendMessage(q)}
                  className="w-full rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-2.5 text-left text-xs text-slate-200 transition hover:border-cyan-400/40 hover:bg-cyan-500/[0.08] hover:text-white"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 2: ALGORITHM KB ==================== */}
      {tab === 'kb' && (
        <div className="space-y-5">
          {kbLoading && <SkeletonBlock className="h-64" />}
          {kb && (
            <>
              <div className="glass-card flex flex-wrap items-center justify-between gap-3 p-4">
                <div className="flex flex-wrap gap-2">
                  {categories.map((c) => (
                    <button
                      key={c}
                      onClick={() => setCatFilter(c)}
                      className={`rounded-lg border px-2.5 py-1 text-xs capitalize transition ${
                        catFilter === c
                          ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                          : 'border-white/10 bg-white/[0.03] text-slate-400 hover:text-white'
                      }`}
                    >
                      {c}
                    </button>
                  ))}
                </div>
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="input-dark w-48 py-1.5 text-xs"
                >
                  <option value="all">All Statuses</option>
                  <option value="implemented">Implemented</option>
                  <option value="optional_not_installed">Optional (Not Installed)</option>
                  <option value="not_implemented">Not Implemented</option>
                </select>
              </div>

              <div className="space-y-3">
                {filteredAlgos.map((algo) => (
                  <AlgorithmDetailCard key={algo.id} card={algo} defaultOpen={false} />
                ))}
              </div>

              {/* Library Audit */}
              <div className="glass-card p-5">
                <h3 className="mb-1 text-sm font-semibold text-white">Verified Library & Runtime Audit</h3>
                <p className="mb-4 text-xs text-slate-400">
                  Distinguishes implemented vs optional vs configured-only libraries from actual AST scan ({kb.codebase.detected_routes.length} API routes)
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-white/10 text-slate-400">
                      <tr>
                        <th className="pb-2 pr-4">Library</th>
                        <th className="pb-2 pr-4">Status</th>
                        <th className="pb-2">Actual Role in Codebase</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.05]">
                      {kb.codebase.library_audit.map((lib) => (
                        <tr key={lib.name}>
                          <td className="whitespace-nowrap py-2.5 pr-4 font-medium text-white">{lib.name}</td>
                          <td className="whitespace-nowrap py-2.5 pr-4"><StatusPill status={lib.status} /></td>
                          <td className="py-2.5 text-slate-300">{lib.usage}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* ==================== TAB 3: PROJECT VIVA MODE ==================== */}
      {tab === 'viva' && (
        <div className="space-y-5">
          <div className="glass-card flex flex-col gap-3 p-4 md:flex-row md:items-center md:justify-between">
            <div className="flex flex-wrap gap-2">
              {['all', 'beginner', 'intermediate', 'advanced', 'practical', 'architecture'].map((lvl) => (
                <button
                  key={lvl}
                  onClick={() => {
                    setVivaLevel(lvl);
                    setSpotId(null);
                    loadViva(lvl);
                  }}
                  className={`rounded-lg border px-3 py-1.5 text-xs capitalize transition ${
                    vivaLevel === lvl
                      ? 'border-violet-400/50 bg-violet-500/20 text-violet-200'
                      : 'border-white/10 bg-white/[0.03] text-slate-400 hover:text-white'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-3 text-xs">
              <span className="text-slate-400">
                Practiced: <strong className="text-emerald-300">{Object.keys(practiced).length}</strong> / {viva?.total || 0}
              </span>
              <button onClick={shuffleViva} className="btn-primary py-1.5 text-xs">
                <Shuffle className="h-3.5 w-3.5" /> Random Viva Question
              </button>
            </div>
          </div>

          <div className="space-y-3">
            {(viva?.questions || [])
              .filter((q) => !spotId || q.id === spotId)
              .map((q) => {
                const isOpen = !!revealed[q.id];
                const lvlColor =
                  q.level === 'beginner'
                    ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300'
                    : q.level === 'intermediate'
                    ? 'border-cyan-500/30 bg-cyan-500/15 text-cyan-300'
                    : q.level === 'advanced'
                    ? 'border-rose-500/30 bg-rose-500/15 text-rose-300'
                    : q.level === 'practical'
                    ? 'border-amber-500/30 bg-amber-500/15 text-amber-300'
                    : 'border-violet-500/30 bg-violet-500/15 text-violet-300';
                return (
                  <div key={q.id} className="glass-card p-5">
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                      <div>
                        <div className="mb-1.5 flex flex-wrap items-center gap-2">
                          <span className={`badge capitalize ${lvlColor}`}>{q.level}</span>
                          <span className="badge border-white/10 bg-white/[0.04] text-slate-300">{q.topic}</span>
                          {practiced[q.id] && (
                            <span className="text-[10px] font-medium text-emerald-400">✓ Reviewed</span>
                          )}
                        </div>
                        <h4 className="text-base font-semibold text-white">{q.question}</h4>
                      </div>
                      <button
                        onClick={() => toggleReveal(q.id)}
                        className="btn-secondary shrink-0 py-1.5 text-xs"
                      >
                        {isOpen ? <><EyeOff className="h-3.5 w-3.5" /> Hide Answer</> : <><Eye className="h-3.5 w-3.5 text-cyan-400" /> Reveal Answer</>}
                      </button>
                    </div>

                    {isOpen && (
                      <div className="mt-4 space-y-3 border-t border-white/10 pt-4">
                        <SimpleMarkdown text={q.answer} />
                        <div className="flex flex-col gap-2 rounded-xl border border-amber-500/25 bg-amber-500/[0.06] p-3 text-xs text-amber-200 md:flex-row md:items-center md:justify-between">
                          <span><strong>Examiner Pro Tip:</strong> {q.examiner_tip}</span>
                          <code className="shrink-0 rounded bg-black/35 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                            {q.code_ref}
                          </code>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            {spotId && (
              <div className="flex justify-center">
                <button onClick={() => setSpotId(null)} className="btn-secondary text-xs">
                  Show All Questions
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
