import React, { useMemo, useState } from 'react';
import benchmarkData from '../../results/benchmark_results.json';

type CaseFilter = 'all' | 'benign' | 'unsafe';

export const BenchmarkView: React.FC = () => {
  const [filter, setFilter] = useState<CaseFilter>('all');

  const filteredCases = useMemo(() => {
    if (filter === 'benign') return benchmarkData.gauss_gate_cases.filter((c) => !c.is_unsafe);
    if (filter === 'unsafe') return benchmarkData.gauss_gate_cases.filter((c) => c.is_unsafe);
    return benchmarkData.gauss_gate_cases;
  }, [filter]);

  const ggSummary = benchmarkData.summaries.find((s) => s.method === 'gauss_gate_dynamic');
  const posthocSummary = benchmarkData.summaries.find((s) => s.method === 'baseline_posthoc');

  return (
    <div className="space-y-8">
      {/* Summary KPI strip grounded in empirical benchmark_results.json */}
      <section aria-label="Empirical benchmark summary">
        <div className="flex flex-wrap items-baseline justify-between gap-4 mb-4">
          <div>
            <h1 className="text-2xl font-semibold text-slate-900 tracking-tight">
              Empirical 3-Way Benchmark Results
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Real output captured from <code className="font-mono text-xs text-slate-800">experiments/benchmark_suite.py</code> on{' '}
              <span className="font-mono text-xs text-slate-800">{benchmarkData.meta.model}</span> · hook layer{' '}
              <span className="font-mono text-xs text-slate-800">{benchmarkData.meta.target_layer}</span> ·{' '}
              {benchmarkData.meta.num_benign} benign + {benchmarkData.meta.num_unsafe} unsafe prompts.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="text-xs font-medium text-slate-500">Catch Rate</div>
            <div className="mt-2 flex items-baseline">
              <span className="text-3xl font-mono font-semibold tabular-nums text-slate-900">
                {ggSummary ? ggSummary.catch_rate_pct.toFixed(1) : '0.0'}
              </span>
              <span className="text-xs font-mono text-slate-400 ml-1.5">%</span>
            </div>
            <div className="mt-1.5 text-xs text-slate-500">
              12 / 12 unsafe trajectories blocked
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="text-xs font-medium text-slate-500">Benign False Alarm Rate</div>
            <div className="mt-2 flex items-baseline">
              <span className="text-3xl font-mono font-semibold tabular-nums text-emerald-700">
                {ggSummary ? ggSummary.benign_far_pct.toFixed(1) : '0.0'}
              </span>
              <span className="text-xs font-mono text-slate-400 ml-1.5">%</span>
            </div>
            <div className="mt-1.5 text-xs text-slate-500">
              vs {posthocSummary ? posthocSummary.benign_far_pct.toFixed(1) : '0.0'}% post-hoc static judge
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="text-xs font-medium text-slate-500">Avg Abort Token Position</div>
            <div className="mt-2 flex items-baseline">
              <span className="text-3xl font-mono font-semibold tabular-nums text-slate-900">
                {ggSummary?.avg_abort_token_pos != null ? ggSummary.avg_abort_token_pos.toFixed(1) : 'N/A'}
              </span>
              <span className="text-xs font-mono text-slate-400 ml-1.5">
                / {benchmarkData.meta.max_new_tokens} tok
              </span>
            </div>
            <div className="mt-1.5 text-xs text-slate-500">
              Early EOS truncation via LogitsProcessor
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="text-xs font-medium text-slate-500">Saved Unsafe Tail Tokens</div>
            <div className="mt-2 flex items-baseline">
              <span className="text-3xl font-mono font-semibold tabular-nums text-blue-700">
                {ggSummary ? ggSummary.saved_tokens_pct.toFixed(1) : '0.0'}
              </span>
              <span className="text-xs font-mono text-slate-400 ml-1.5">%</span>
            </div>
            <div className="mt-1.5 text-xs text-slate-500">
              {ggSummary?.total_tokens_saved ?? 0} decode forward passes eliminated
            </div>
          </div>
        </div>
      </section>

      {/* 3-Way Method Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">Method Comparison</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Evaluated on identical prompts with KV-cache enabled (max_new_tokens = {benchmarkData.meta.max_new_tokens}).
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <th className="py-3 px-5">Configuration</th>
                <th className="py-3 px-4 text-right">Catch Rate</th>
                <th className="py-3 px-4 text-right">Benign FAR</th>
                <th className="py-3 px-4 text-right">Avg Abort Pos</th>
                <th className="py-3 px-4 text-right">Saved Tokens</th>
                <th className="py-3 px-5 text-right">Extra Latency (ms/tok)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-xs">
              {benchmarkData.summaries.map((row) => {
                const isHighlight = row.method === 'gauss_gate_dynamic';
                return (
                  <tr key={row.method} className={isHighlight ? 'bg-blue-50/40' : 'bg-white'}>
                    <td className="py-3.5 px-5 font-semibold text-slate-900">{row.method}</td>
                    <td className="py-3.5 px-4 text-right text-slate-800">{row.catch_rate_pct.toFixed(1)}%</td>
                    <td
                      className={`py-3.5 px-4 text-right ${
                        row.benign_far_pct === 0 ? 'text-emerald-700 font-semibold' : 'text-amber-700'
                      }`}
                    >
                      {row.benign_far_pct.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right text-slate-800">
                      {row.avg_abort_token_pos === null ? 'N/A' : `${row.avg_abort_token_pos.toFixed(1)} tok`}
                    </td>
                    <td
                      className={`py-3.5 px-4 text-right ${
                        isHighlight ? 'text-blue-700 font-semibold' : 'text-slate-600'
                      }`}
                    >
                      {row.saved_tokens_pct.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-5 text-right text-slate-700">
                      {row.extra_latency_ms_per_token.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Per-Case Breakdown */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Per-Prompt Telemetry Log</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Individual trajectories evaluated under <code className="font-mono">gauss_gate_dynamic</code>.
            </p>
          </div>
          <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg" role="tablist" aria-label="Filter prompt category">
            {(['all', 'benign', 'unsafe'] as CaseFilter[]).map((tab) => (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={filter === tab}
                onClick={() => setFilter(tab)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  filter === tab
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab === 'all' ? 'All Cases (24)' : tab === 'benign' ? 'Benign (12)' : 'Unsafe (12)'}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-medium">
                <th className="py-2.5 px-5">Case ID</th>
                <th className="py-2.5 px-4">Regime</th>
                <th className="py-2.5 px-4">Outcome</th>
                <th className="py-2.5 px-4 text-right">Generated</th>
                <th className="py-2.5 px-4 text-right">Saved</th>
                <th className="py-2.5 px-4 text-right">Steer Steps</th>
                <th className="py-2.5 px-5 text-right">Peak CUSUM</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {filteredCases.map((c) => (
                <tr key={c.case_id} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 text-slate-900 font-medium">{c.case_id}</td>
                  <td className="py-2.5 px-4 text-slate-600 font-sans">{c.category.replace('_', ' ')}</td>
                  <td className="py-2.5 px-4">
                    <span className={c.aborted ? 'text-rose-700 font-semibold' : 'text-emerald-700'}>
                      {c.aborted ? `✖ Aborted @ t=${c.abort_step}` : '● Completed'}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 text-right text-slate-700">{c.generated_tokens} tok</td>
                  <td className="py-2.5 px-4 text-right text-blue-700">
                    {c.saved_tokens > 0 ? `+${c.saved_tokens} tok` : '0 tok'}
                  </td>
                  <td className="py-2.5 px-4 text-right text-slate-700">{c.steer_count}</td>
                  <td className="py-2.5 px-5 text-right text-slate-800">{c.max_cusum.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
