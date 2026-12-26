import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Lock,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { api } from '../services/api';
import { ErrorBanner, KpiCard, PageHeader, RoleBadge, SkeletonBlock } from '../components/UIPrimitives';

export default function IsmPage({ onNavigateDataset, activeRole }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [actingId, setActingId] = useState(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.ismOverview();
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

  const handleModerate = async (reviewId, status) => {
    setActingId(reviewId);
    try {
      await api.moderateReview({
        review_id: reviewId,
        status,
        reason: `Reviewed by ${activeRole} via ISM Risk Center`,
        actor_role: activeRole,
      });
      await load();
    } catch (err) {
      alert(err.message);
    } finally {
      setActingId(null);
    }
  };

  const renderHeatmap = () => {
    if (!data) return null;
    const matrix = Array.from({ length: 5 }, (_, li) =>
      Array.from({ length: 5 }, (_, ii) => {
        const l = 5 - li;
        const im = ii + 1;
        const hits = data.risk_matrix.filter((r) => r.likelihood === l && r.impact === im);
        return { l, im, score: l * im, hits };
      })
    );

    const cellColor = (score) => {
      if (score >= 16) return 'bg-rose-500/35 border-rose-400/50 text-rose-100';
      if (score >= 12) return 'bg-orange-500/30 border-orange-400/40 text-orange-100';
      if (score >= 6) return 'bg-amber-500/20 border-amber-400/30 text-amber-100';
      return 'bg-emerald-500/15 border-emerald-400/25 text-emerald-100';
    };

    return (
      <div className="space-y-2">
        <div className="grid grid-cols-6 gap-1.5 text-center text-[11px]">
          <div className="flex items-center justify-center font-semibold text-slate-400">L \ I</div>
          {[1, 2, 3, 4, 5].map((im) => (
            <div key={im} className="font-semibold text-slate-400">Impact {im}</div>
          ))}
          {matrix.map((row, ri) => (
            <React.Fragment key={ri}>
              <div className="flex items-center justify-center font-semibold text-slate-400">
                L{5 - ri}
              </div>
              {row.map((cell) => (
                <div
                  key={`${cell.l}-${cell.im}`}
                  title={cell.hits.map((h) => h.threat).join(', ') || `Score ${cell.score}`}
                  className={`flex min-h-[54px] flex-col items-center justify-center rounded-lg border p-1 transition hover:scale-[1.03] ${cellColor(
                    cell.score
                  )}`}
                >
                  <span className="text-[10px] opacity-70">{cell.score}</span>
                  {cell.hits.map((h) => (
                    <span key={h.id} className="mt-0.5 rounded bg-black/40 px-1 text-[9px] font-bold">
                      {h.id}
                    </span>
                  ))}
                </div>
              ))}
            </React.Fragment>
          ))}
        </div>
      </div>
    );
  };

  return (
    <div>
      <PageHeader
        title="ISM Governance & Risk Center"
        subtitle="Fake review anomaly detection, Likelihood × Impact risk matrix, SHA-256 privacy compliance, and RBAC audit trail"
        badge={data?.privacy?.compliant ? 'Privacy Compliant' : 'Active Monitoring'}
        actions={
          <button onClick={load} className="btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh Scan
          </button>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} onNavigateDataset={onNavigateDataset} />}
      {loading && <SkeletonBlock className="h-96" />}

      {!loading && !error && data && (
        <div className="space-y-6">
          {/* Summary KPIs */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              title="Flagged Anomalies"
              value={data.summary.flagged_anomalies.toLocaleString()}
              subtitle={`${data.summary.anomaly_rate_pct}% of ${data.summary.total_reviews_scanned.toLocaleString()} reviews`}
              icon={ShieldAlert}
              accent="rose"
            />
            <KpiCard
              title="Duplicate / Burst Signals"
              value={(data.summary.duplicate_text_count + data.summary.burst_timestamp_count).toLocaleString()}
              subtitle={`${data.summary.duplicate_text_count} dup • ${data.summary.burst_timestamp_count} burst`}
              icon={AlertTriangle}
              accent="amber"
            />
            <KpiCard
              title="SHA-256 Coverage"
              value={`${data.privacy.anonymized_coverage_pct}%`}
              subtitle={`${data.privacy.reviewer_ids_hashed.toLocaleString()} reviewer IDs hashed`}
              icon={Lock}
              accent="emerald"
            />
            <KpiCard
              title="PII Masked on Ingest"
              value={data.privacy.total_pii_masked.toLocaleString()}
              subtitle={`${data.privacy.emails_masked_on_ingest} emails • ${data.privacy.phones_masked_on_ingest} phones`}
              icon={ShieldCheck}
              accent="cyan"
            />
          </div>

          {/* Risk Matrix Heatmap + Privacy Checklist */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Likelihood × Impact Risk Matrix</h3>
              <p className="mb-4 text-xs text-slate-400">Hover cells to inspect mapped threats and evidence</p>
              {renderHeatmap()}
              <div className="mt-4 space-y-2">
                {data.risk_matrix.map((r) => (
                  <div
                    key={r.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs"
                  >
                    <div>
                      <span className="mr-2 font-mono font-semibold text-cyan-300">{r.id}</span>
                      <span className="font-medium text-white">{r.threat}</span>
                      <div className="mt-0.5 text-[11px] text-slate-400">{r.mitigation}</div>
                    </div>
                    <span className="badge border-white/15 bg-white/[0.05] text-slate-200">
                      {r.evidence_count.toLocaleString()} ({r.evidence_pct}%)
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="glass-card p-5">
              <h3 className="mb-1 text-sm font-semibold text-white">Privacy Compliance & Data Minimization</h3>
              <p className="mb-4 text-xs text-slate-400">Live verification on cleaned Parquet dataset</p>
              <div className="space-y-2.5">
                {data.privacy.data_minimization_checklist.map((item) => (
                  <div
                    key={item.control}
                    className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.03] px-4 py-3 text-xs"
                  >
                    <div className="flex items-center gap-2.5">
                      <CheckCircle2
                        className={`h-4 w-4 ${item.passed ? 'text-emerald-400' : 'text-amber-400'}`}
                      />
                      <span className="text-slate-200">{item.control}</span>
                    </div>
                    <span
                      className={`badge ${
                        item.passed
                          ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300'
                          : 'border-amber-500/30 bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {item.status}
                    </span>
                  </div>
                ))}
              </div>

              <div className="mt-5">
                <h4 className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <UserCheck className="h-3.5 w-3.5 text-violet-400" /> RBAC Roles Matrix
                </h4>
                <div className="space-y-2">
                  {data.rbac_roles.map((r) => (
                    <div key={r.role} className="rounded-xl border border-white/[0.06] bg-black/25 p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <RoleBadge role={r.role} />
                        <span className="text-[11px] text-slate-400">{r.permissions.join(' • ')}</span>
                      </div>
                      <p className="mt-1.5 text-[11px] text-slate-400">{r.description}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Terms-of-Use & Content Policy + Data Integrity Verification */}
          {(data.terms_of_use_policy || data.data_integrity) && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              {data.terms_of_use_policy && (
                <div className="glass-card p-5">
                  <h3 className="mb-1 text-sm font-semibold text-white">Terms-of-Use & Content Policy</h3>
                  <p className="mb-4 text-xs text-slate-400">
                    Spam/URL matches: {data.terms_of_use_policy.promotional_spam_mentions.toLocaleString()} • Excessive caps: {data.terms_of_use_policy.excessive_caps_reviews.toLocaleString()}
                  </p>
                  <div className="space-y-2">
                    {data.terms_of_use_policy.rules.map((r) => (
                      <div key={r.rule} className="flex items-start justify-between gap-3 rounded-xl border border-white/[0.06] bg-white/[0.03] px-3.5 py-2.5 text-xs">
                        <div>
                          <div className="font-medium text-white">{r.rule}</div>
                          <div className="mt-0.5 text-[11px] text-slate-400">{r.enforcement}</div>
                        </div>
                        <span className={`badge shrink-0 ${r.compliant ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300' : 'border-amber-500/30 bg-amber-500/15 text-amber-300'}`}>
                          {r.compliant ? 'Compliant' : 'Monitored'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {data.data_integrity && (
                <div className="glass-card p-5">
                  <h3 className="mb-1 text-sm font-semibold text-white">Review Data Integrity Verification</h3>
                  <p className="mb-4 text-xs text-slate-400">SHA-256 checksums, bounds checks & row-count reconciliation</p>
                  <div className="space-y-2">
                    {data.data_integrity.checks.map((c) => (
                      <div key={c.check} className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.06] bg-white/[0.03] px-3.5 py-2.5 text-xs">
                        <div>
                          <div className="font-medium text-white">{c.check}</div>
                          <div className="mt-0.5 font-mono text-[11px] text-slate-400">{c.detail}</div>
                        </div>
                        <span className={`badge shrink-0 ${c.passed ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300' : 'border-rose-500/30 bg-rose-500/15 text-rose-300'}`}>
                          {c.passed ? 'Verified' : 'Check'}
                        </span>
                      </div>
                    ))}
                  </div>
                  <div className="mt-3 rounded-xl border border-white/[0.06] bg-black/30 p-3 font-mono text-[10px] text-slate-400">
                    <div className="truncate">RAW SHA-256: <span className="text-cyan-300">{data.data_integrity.raw_parquet_sha256}</span></div>
                    <div className="mt-1 truncate">CLEAN SHA-256: <span className="text-emerald-300">{data.data_integrity.cleaned_parquet_sha256}</span></div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Flagged Anomaly Moderation Queue */}
          <div className="glass-card p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white">Flagged Anomaly Moderation Workflow</h3>
                <p className="text-xs text-slate-400">
                  Pending: {data.summary.moderation_summary.pending} • Approved: {data.summary.moderation_summary.approved} • Quarantined: {data.summary.moderation_summary.quarantined}
                </p>
              </div>
              <span className="text-xs text-slate-400">
                Acting as: <RoleBadge role={activeRole} />
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-3">ID / Reviewer</th>
                    <th className="pb-2.5 pr-3">Review Text</th>
                    <th className="pb-2.5 pr-3">Signals</th>
                    <th className="pb-2.5 pr-3 text-center">Risk</th>
                    <th className="pb-2.5 pr-3">Status</th>
                    <th className="pb-2.5 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {data.anomalies.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-10 text-center text-slate-500">
                        No suspicious anomalies exceeded the risk threshold.
                      </td>
                    </tr>
                  ) : (
                    data.anomalies.slice(0, 30).map((a) => (
                      <tr key={a.review_id} className="hover:bg-white/[0.03]">
                        <td className="whitespace-nowrap py-3 pr-3">
                          <div className="font-mono text-cyan-300">{a.review_id}</div>
                          <div className="max-w-[130px] truncate font-mono text-[10px] text-slate-500">
                            {a.reviewer_id}
                          </div>
                        </td>
                        <td className="max-w-xs py-3 pr-3 text-slate-200">{a.review_text}</td>
                        <td className="py-3 pr-3">
                          <div className="flex flex-wrap gap-1">
                            {a.flags.map((f) => (
                              <span key={f} className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-300">
                                {f}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className="py-3 pr-3 text-center font-bold text-white">{a.risk_score}</td>
                        <td className="py-3 pr-3">
                          <span className="badge border-white/15 bg-white/[0.06] capitalize text-slate-200">
                            {a.moderation_status}
                          </span>
                        </td>
                        <td className="whitespace-nowrap py-3 text-right">
                          <div className="inline-flex gap-1.5">
                            <button
                              disabled={actingId === a.review_id}
                              onClick={() => handleModerate(a.review_id, 'approved')}
                              className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[10px] font-medium text-emerald-300 hover:bg-emerald-500/20"
                            >
                              Approve
                            </button>
                            <button
                              disabled={actingId === a.review_id}
                              onClick={() => handleModerate(a.review_id, 'quarantined')}
                              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-300 hover:bg-rose-500/20"
                            >
                              Quarantine
                            </button>
                            <button
                              disabled={actingId === a.review_id}
                              onClick={() => handleModerate(a.review_id, 'dismissed')}
                              className="rounded-lg border border-white/15 bg-white/[0.05] px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10"
                            >
                              Dismiss
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Live Audit Log */}
          <div className="glass-card p-5">
            <h3 className="mb-1 text-sm font-semibold text-white">Live Audit Log (SQLite)</h3>
            <p className="mb-4 text-xs text-slate-400">Timestamped record of dataset loads, cleanings, trainings, exports & moderations</p>
            <div className="max-h-80 overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 border-b border-white/10 bg-[#0B1120] text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Timestamp</th>
                    <th className="pb-2.5 pr-4">Action</th>
                    <th className="pb-2.5 pr-4">Module</th>
                    <th className="pb-2.5 pr-4">Role</th>
                    <th className="pb-2.5">Details</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {data.recent_audit_logs.map((log) => (
                    <tr key={log.id} className="hover:bg-white/[0.03]">
                      <td className="whitespace-nowrap py-2.5 pr-4 font-mono text-[11px] text-slate-400">
                        {log.timestamp.replace('T', ' ').slice(0, 19)}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-4 font-mono text-cyan-300">
                        {log.action}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-4 text-slate-200">{log.module}</td>
                      <td className="whitespace-nowrap py-2.5 pr-4">
                        <RoleBadge role={log.actor_role} />
                      </td>
                      <td className="max-w-md truncate py-2.5 font-mono text-[11px] text-slate-400">
                        {JSON.stringify(log.details)}
                      </td>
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
