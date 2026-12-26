import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, FlaskConical, Play, Sigma } from 'lucide-react';
import { api } from '../services/api';
import PlotlyChart from '../components/PlotlyChart';
import { ErrorBanner, PageHeader, SkeletonBlock } from '../components/UIPrimitives';

export default function HypothesisPage({ onNavigateDataset }) {
  const [corr, setCorr] = useState(null);
  const [anova, setAnova] = useState(null);
  const [sampling, setSampling] = useState(null);
  const [sampleInput, setSampleInput] = useState('500, 1000, 5000');
  const [seed, setSeed] = useState(42);
  const [loading, setLoading] = useState(true);
  const [runningSample, setRunningSample] = useState(false);
  const [error, setError] = useState(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [c, a, s] = await Promise.all([
        api.correlation(450),
        api.anova(12),
        api.sampling([500, 1000, 5000], 42),
      ]);
      setCorr(c);
      setAnova(a);
      setSampling(s);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const runSampling = async () => {
    setRunningSample(true);
    try {
      const sizes = sampleInput
        .split(',')
        .map((x) => parseInt(x.trim(), 10))
        .filter((n) => !Number.isNaN(n) && n >= 10);
      const res = await api.sampling(sizes.length ? sizes : [500, 1000, 5000], Number(seed) || 42);
      setSampling(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningSample(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Hypothesis Testing Lab"
        subtitle="SciPy & Statsmodels inferential statistics: correlation, ANOVA/Kruskal-Wallis, and 95% confidence intervals"
        badge="α = 0.05"
        actions={
          <button onClick={loadAll} className="btn-secondary text-xs">
            <FlaskConical className="h-3.5 w-3.5 text-cyan-400" />
            Re-run All Tests
          </button>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadAll} onNavigateDataset={onNavigateDataset} />}
      {loading && <SkeletonBlock className="h-96" />}

      {!loading && !error && corr && anova && sampling && (
        <div className="space-y-6">
          {/* 1. Rating vs Sentiment Correlation */}
          <div className="glass-card p-6">
            <div className="mb-4 flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-base font-semibold text-white">1. Rating vs. Sentiment Polarity Correlation</h2>
                <p className="text-xs text-slate-400">
                  H₀: {corr.hypotheses.H0}
                </p>
              </div>
              <span
                className={`badge ${
                  corr.pearson.significant
                    ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300'
                    : 'border-amber-500/30 bg-amber-500/15 text-amber-300'
                }`}
              >
                {corr.pearson.significant ? 'Reject H₀ (Significant)' : 'Fail to Reject H₀'}
              </span>
            </div>

            <div className="mb-5 grid grid-cols-1 gap-4 md:grid-cols-4">
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                <div className="text-xs text-slate-400">Pearson r</div>
                <div className="mt-1 text-2xl font-bold text-cyan-300">{corr.pearson.r}</div>
                <div className="mt-1 text-[11px] text-slate-400">
                  p {corr.pearson.p_value_display} • R² = {corr.pearson.r_squared}
                </div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                <div className="text-xs text-slate-400">Spearman ρ</div>
                <div className="mt-1 text-2xl font-bold text-violet-300">{corr.spearman.rho}</div>
                <div className="mt-1 text-[11px] text-slate-400">p {corr.spearman.p_value_display}</div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                <div className="text-xs text-slate-400">95% CI (Pearson r)</div>
                <div className="mt-1 text-lg font-semibold text-white">
                  [{corr.pearson.ci_95[0]}, {corr.pearson.ci_95[1]}]
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Fisher z-transform</div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                <div className="text-xs text-slate-400">Sample Size (N)</div>
                <div className="mt-1 text-2xl font-bold text-white">{corr.n.toLocaleString()}</div>
                <div className="mt-1 text-[11px] text-slate-400">{corr.pearson.strength}</div>
              </div>
            </div>

            <PlotlyChart
              className="h-[320px] w-full"
              data={[
                {
                  type: 'scattergl',
                  mode: 'markers',
                  name: 'Reviews (jittered sample)',
                  x: corr.scatter_sample.map((p) => p.rating_jitter),
                  y: corr.scatter_sample.map((p) => p.polarity),
                  marker: {
                    size: 5,
                    opacity: 0.55,
                    color: corr.scatter_sample.map((p) =>
                      p.sentiment === 'Positive' ? '#10B981' : p.sentiment === 'Negative' ? '#EF4444' : '#F59E0B'
                    ),
                  },
                },
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Mean Polarity per Star',
                  x: corr.rating_summary.map((r) => r.rating_int),
                  y: corr.rating_summary.map((r) => r.mean_polarity),
                  line: { color: '#38BDF8', width: 3 },
                  marker: { size: 9, color: '#0EA5E9' },
                },
              ]}
              layout={{
                title: { text: 'Star Rating (1–5) vs. VADER Polarity [-1, 1]', font: { size: 13 } },
                xaxis: { title: 'Star Rating', gridcolor: 'rgba(255,255,255,0.06)', dtick: 1 },
                yaxis: { title: 'VADER Polarity', gridcolor: 'rgba(255,255,255,0.06)', range: [-1.1, 1.1] },
                legend: { orientation: 'h', y: -0.22 },
              }}
            />

            <p className="mt-4 rounded-xl border border-cyan-500/20 bg-cyan-500/[0.06] px-4 py-3 text-xs leading-relaxed text-cyan-100">
              {corr.interpretation}
            </p>
          </div>

          {/* 2. Category Rating Comparison (ANOVA / Kruskal-Wallis) */}
          <div className="glass-card p-6">
            <div className="mb-4 flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-base font-semibold text-white">2. Category Rating Comparison (ANOVA / Kruskal-Wallis)</h2>
                {anova.available && (
                  <p className="text-xs text-slate-400">
                    H₀: {anova.hypotheses.H0} • H₁: {anova.hypotheses.H1}
                  </p>
                )}
              </div>
              {anova.available && (
                <span className="badge border-violet-500/30 bg-violet-500/15 text-violet-300">
                  <Sigma className="h-3 w-3" />
                  {anova.test_used}
                </span>
              )}
            </div>

            {!anova.available ? (
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.06] p-4 text-sm text-amber-200">
                {anova.message}
              </div>
            ) : (
              <>
                <div className="mb-5 grid grid-cols-1 gap-4 md:grid-cols-4">
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                    <div className="text-xs text-slate-400">Test Statistic</div>
                    <div className="mt-1 text-2xl font-bold text-white">{anova.statistic}</div>
                    <div className="mt-1 text-[11px] text-slate-400">
                      {anova.fallback_triggered ? 'Kruskal-Wallis H' : 'One-Way ANOVA F'}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                    <div className="text-xs text-slate-400">p-value</div>
                    <div className="mt-1 text-2xl font-bold text-emerald-300">{anova.p_value_display}</div>
                    <div className="mt-1 text-[11px] text-slate-400">
                      {anova.significant ? 'Statistically significant' : 'Not significant'}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                    <div className="text-xs text-slate-400">{anova.effect_size_name}</div>
                    <div className="mt-1 text-2xl font-bold text-cyan-300">{anova.effect_size_value}</div>
                    <div className="mt-1 text-[11px] text-slate-400">{anova.num_categories} categories</div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                    <div className="text-xs text-slate-400">Assumption Checks</div>
                    <div className="mt-2 space-y-1 text-xs">
                      <div className="flex items-center gap-1.5">
                        {anova.assumption_checks.normality_passed ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                        )}
                        <span className="text-slate-200">Shapiro-Wilk Normality</span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        {anova.assumption_checks.homogeneity_passed ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                        )}
                        <span className="text-slate-200">
                          Levene Variance (p={anova.assumption_checks.levene_p_value.toFixed(4)})
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                <PlotlyChart
                  className="h-[320px] w-full"
                  data={[
                    {
                      type: 'bar',
                      x: anova.group_stats.map((g) => g.category),
                      y: anova.group_stats.map((g) => g.mean),
                      error_y: {
                        type: 'data',
                        symmetric: false,
                        array: anova.group_stats.map((g) => g.ci_high - g.mean),
                        arrayminus: anova.group_stats.map((g) => g.mean - g.ci_low),
                        color: '#22D3EE',
                        thickness: 2,
                      },
                      marker: { color: '#6366F1', opacity: 0.85 },
                      name: 'Mean Rating (95% CI)',
                    },
                  ]}
                  layout={{
                    title: { text: 'Mean Rating by Category with 95% Confidence Intervals', font: { size: 13 } },
                    xaxis: { gridcolor: 'rgba(255,255,255,0.06)' },
                    yaxis: { title: 'Star Rating', range: [1, 5.1], gridcolor: 'rgba(255,255,255,0.06)' },
                  }}
                />

                <p className="mt-4 rounded-xl border border-violet-500/20 bg-violet-500/[0.06] px-4 py-3 text-xs leading-relaxed text-violet-100">
                  {anova.interpretation.replace(/\*\*/g, '')}
                </p>
              </>
            )}
          </div>

          {/* 3. Sampling & 95% Confidence Intervals Simulator */}
          <div className="glass-card p-6">
            <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
              <div>
                <h2 className="text-base font-semibold text-white">3. Random Sampling & 95% Confidence Intervals</h2>
                <p className="text-xs text-slate-400">
                  Population baseline: Mean Rating ={' '}
                  <span className="font-semibold text-cyan-300">{sampling.population.rating_mean}</span> • Positive ={' '}
                  <span className="font-semibold text-emerald-300">{sampling.population.positive_pct}%</span> (N ={' '}
                  {sampling.population.n.toLocaleString()})
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={sampleInput}
                  onChange={(e) => setSampleInput(e.target.value)}
                  className="input-dark w-44 py-2 text-xs"
                  placeholder="500, 1000, 5000"
                />
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                  className="input-dark w-20 py-2 text-xs"
                  placeholder="Seed"
                />
                <button onClick={runSampling} disabled={runningSample} className="btn-primary py-2 text-xs">
                  <Play className="h-3.5 w-3.5" />
                  {runningSample ? 'Running...' : 'Simulate'}
                </button>
              </div>
            </div>

            <PlotlyChart
              className="h-[320px] w-full"
              data={[
                {
                  type: 'scatter',
                  mode: 'markers',
                  name: 'Sample Mean Rating (±95% CI)',
                  x: sampling.samples.map((s) => `n = ${s.actual_n.toLocaleString()}`),
                  y: sampling.samples.map((s) => s.rating.mean),
                  error_y: {
                    type: 'data',
                    array: sampling.samples.map((s) => s.rating.margin_error),
                    visible: true,
                    color: '#22D3EE',
                    thickness: 2.5,
                    width: 8,
                  },
                  marker: { size: 12, color: '#3B82F6' },
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: `Population Mean (${sampling.population.rating_mean})`,
                  x: sampling.samples.map((s) => `n = ${s.actual_n.toLocaleString()}`),
                  y: sampling.samples.map(() => sampling.population.rating_mean),
                  line: { color: '#10B981', width: 2, dash: 'dash' },
                },
              ]}
              layout={{
                title: { text: 'Mean Rating Convergence with 95% Confidence Error Bars', font: { size: 13 } },
                xaxis: { title: 'Random Sample Size', gridcolor: 'rgba(255,255,255,0.06)' },
                yaxis: { title: 'Mean Star Rating', gridcolor: 'rgba(255,255,255,0.06)' },
                legend: { orientation: 'h', y: -0.22 },
              }}
            />

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="pb-2.5 pr-4">Sample n</th>
                    <th className="pb-2.5 pr-4">Mean Rating (95% CI)</th>
                    <th className="pb-2.5 pr-4">Abs Error</th>
                    <th className="pb-2.5 pr-4">Positive % (Wilson 95% CI)</th>
                    <th className="pb-2.5">Captures Population?</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {sampling.samples.map((s) => (
                    <tr key={s.requested_n} className="hover:bg-white/[0.03]">
                      <td className="py-2.5 pr-4 font-mono text-white">
                        {s.actual_n.toLocaleString()}
                        {s.clamped_to_population && <span className="ml-1 text-[10px] text-amber-400">(max)</span>}
                      </td>
                      <td className="py-2.5 pr-4 text-cyan-200">
                        {s.rating.mean.toFixed(4)} [{s.rating.ci_low.toFixed(3)}, {s.rating.ci_high.toFixed(3)}]
                      </td>
                      <td className="py-2.5 pr-4 text-slate-300">{s.rating.abs_error.toFixed(4)}</td>
                      <td className="py-2.5 pr-4 text-emerald-300">
                        {s.positive_pct.pct.toFixed(1)}% [{s.positive_pct.ci_low.toFixed(1)}%, {s.positive_pct.ci_high.toFixed(1)}%]
                      </td>
                      <td className="py-2.5">
                        {s.rating.captures_population ? (
                          <span className="badge border-emerald-500/30 bg-emerald-500/15 text-emerald-300">Yes</span>
                        ) : (
                          <span className="badge border-rose-500/30 bg-rose-500/15 text-rose-300">No</span>
                        )}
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
