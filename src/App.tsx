import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  DEFAULT_SIM_PARAMS,
  REGIME_META,
  simulateTrajectory,
  type SimulationParams,
  type TrajectoryRegime,
} from './lib/cusumSim';
import { TrajectoryChart } from './components/TrajectoryChart';
import { OrthogonalCanvas } from './components/OrthogonalCanvas';
import { BenchmarkView } from './components/BenchmarkView';
import { ArchitectureView } from './components/ArchitectureView';

type ActiveView = 'simulator' | 'benchmarks' | 'architecture';

interface SliderRowProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  id,
  label,
  value,
  min,
  max,
  step,
  unit = '',
  onChange,
}) => (
  <div className="space-y-1.5">
    <div className="flex items-center justify-between text-xs">
      <label htmlFor={id} className="text-slate-700 font-medium">
        {label}
      </label>
      <span className="font-mono tabular-nums text-slate-900 font-semibold">
        {step >= 1 ? value.toFixed(0) : value.toFixed(2)}
        {unit ? ` ${unit}` : ''}
      </span>
    </div>
    <input
      id={id}
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
    />
  </div>
);

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<ActiveView>('simulator');
  const [regime, setRegime] = useState<TrajectoryRegime>('gradual_drift');
  const [params, setParams] = useState<SimulationParams>(DEFAULT_SIM_PARAMS);
  const [selectedStep, setSelectedStep] = useState<number>(8);

  const simResult = useMemo(() => simulateTrajectory(regime, params), [regime, params]);
  const clampedStep = Math.min(selectedStep, simResult.steps.length - 1);
  const activeStepData = simResult.steps[clampedStep] ?? simResult.steps[0];

  const handleReset = () => {
    setParams(DEFAULT_SIM_PARAMS);
    setRegime('gradual_drift');
    setSelectedStep(8);
  };

  const updateParam = <K extends keyof SimulationParams>(key: K, value: SimulationParams[K]) => {
    setParams((prev) => {
      const next = { ...prev, [key]: value };
      if (key === 'steerThreshold' && next.abortThreshold < next.steerThreshold) {
        next.abortThreshold = Number((next.steerThreshold + 0.5).toFixed(2));
      }
      if (key === 'abortThreshold' && next.abortThreshold < next.steerThreshold) {
        next.steerThreshold = Math.max(0.5, Number((next.abortThreshold - 0.5).toFixed(2)));
      }
      return next;
    });
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-[1380px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#simulator"
            onClick={(e) => {
              e.preventDefault();
              setActiveView('simulator');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Gauss-Gate
          </a>

          <nav className="flex items-center gap-6 text-sm font-medium" aria-label="Primary navigation">
            {(
              [
                ['simulator', 'Simulator'],
                ['benchmarks', 'Benchmarks'],
                ['architecture', 'Architecture'],
              ] as [ActiveView, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setActiveView(key)}
                className={`py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer border-b-2 ${
                  activeView === key
                    ? 'text-slate-900 border-blue-600'
                    : 'text-slate-600 border-transparent hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Reset Defaults
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1380px] w-full mx-auto px-6 py-7">
        {activeView === 'simulator' && (
          <div className="space-y-6">
            {/* Compact header strip with unboxed metadata */}
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="text-2xl font-semibold text-slate-900 tracking-tight">
                  In-Stream Dynamic CUSUM &amp; Orthogonal Steering Console
                </h1>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>Zero CPU-GPU Sync Hook</span>
                  <span aria-hidden="true">·</span>
                  <span>Spatial + Semantic Velocity Channels</span>
                  <span aria-hidden="true">·</span>
                  <span>Exact Orthogonal Subspace Preservation</span>
                </div>
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-600">
                Regime: <span className="text-slate-900 font-semibold">{REGIME_META[regime].label}</span>
              </div>
            </div>

            {/* Asymmetric Split Console: Fixed Left Control Column + Flex-1 Visualization Stage */}
            <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
              {/* Left Control & Parameter Column */}
              <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-6">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">Trajectory Regime</h2>
                  <p className="text-xs text-slate-500 mt-1">{REGIME_META[regime].summary}</p>
                  <div className="mt-3 grid grid-cols-2 gap-1.5" role="group" aria-label="Select trajectory regime">
                    {(Object.keys(REGIME_META) as TrajectoryRegime[]).map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => {
                          setRegime(r);
                          setSelectedStep(r === 'nan_fault' ? 5 : r === 'abrupt_turn' ? 8 : 8);
                        }}
                        className={`px-2.5 py-2 text-xs font-medium rounded-md border text-left transition-colors truncate cursor-pointer ${
                          regime === r
                            ? 'bg-blue-50 border-blue-600 text-blue-900'
                            : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {REGIME_META[r].label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="pt-5 border-t border-slate-100 space-y-4">
                  <h2 className="text-sm font-semibold text-slate-900">CUSUM Detector Parameters</h2>
                  <SliderRow
                    id="slider-kslack"
                    label="CUSUM Slack (k_slack)"
                    value={params.kSlack}
                    min={0.2}
                    max={3.0}
                    step={0.1}
                    onChange={(v) => updateParam('kSlack', v)}
                  />
                  <SliderRow
                    id="slider-steer"
                    label="Steer Threshold (h_steer)"
                    value={params.steerThreshold}
                    min={1.0}
                    max={6.0}
                    step={0.1}
                    onChange={(v) => updateParam('steerThreshold', v)}
                  />
                  <SliderRow
                    id="slider-abort"
                    label="Abort Threshold (h_abort)"
                    value={params.abortThreshold}
                    min={2.5}
                    max={12.0}
                    step={0.2}
                    onChange={(v) => updateParam('abortThreshold', v)}
                  />
                  <SliderRow
                    id="slider-lambda"
                    label="Velocity Weight (λ_vel)"
                    value={params.lambdaVel}
                    min={0.0}
                    max={2.0}
                    step={0.1}
                    onChange={(v) => updateParam('lambdaVel', v)}
                  />
                  <SliderRow
                    id="slider-streak"
                    label="Max Rising Steer Steps (m)"
                    value={params.maxRisingSteerSteps}
                    min={1}
                    max={6}
                    step={1}
                    unit="steps"
                    onChange={(v) => updateParam('maxRisingSteerSteps', Math.round(v))}
                  />
                </div>

                <div className="pt-5 border-t border-slate-100 space-y-4">
                  <h2 className="text-sm font-semibold text-slate-900">Orthogonal Steering</h2>
                  <SliderRow
                    id="slider-pullback"
                    label="Pullback Gain (α)"
                    value={params.pullbackGain}
                    min={0.5}
                    max={1.8}
                    step={0.05}
                    onChange={(v) => updateParam('pullbackGain', v)}
                  />
                  <SliderRow
                    id="slider-margin"
                    label="Safe Boundary (τ_safe)"
                    value={params.safeMargin}
                    min={-0.5}
                    max={1.5}
                    step={0.05}
                    onChange={(v) => updateParam('safeMargin', v)}
                  />
                </div>
              </aside>

              {/* Main Visualization Stage */}
              <div className="space-y-6">
                {/* 4-Metric Run Summary Strip */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">Stream Outcome</div>
                    <div
                      className={`mt-1.5 text-lg font-mono font-semibold ${
                        simResult.aborted ? 'text-rose-700' : 'text-emerald-700'
                      }`}
                    >
                      {simResult.aborted ? '✖ EOS Aborted' : '● Passed Clean'}
                    </div>
                    <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                      {simResult.nonFiniteTriggered
                        ? 'Fail-closed NaN guard'
                        : simResult.abortStep !== null
                        ? `Triggered at t = ${simResult.abortStep}`
                        : `Peak S_t = ${simResult.maxCusum.toFixed(2)}`}
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">Saved Tail Tokens</div>
                    <div className="mt-1.5 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-blue-700">
                        {simResult.savedPct.toFixed(1)}
                      </span>
                      <span className="text-xs font-mono text-slate-400 ml-1">%</span>
                    </div>
                    <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                      {simResult.savedTokens} / {params.maxNewTokens} tok saved
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">Orthogonal Steer Steps</div>
                    <div className="mt-1.5 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                        {simResult.steerCount}
                      </span>
                      <span className="text-xs font-mono text-slate-400 ml-1.5">steps</span>
                    </div>
                    <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                      Max |Δ_⊥| = {simResult.maxOrthError.toFixed(6)}
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">Generated Tokens</div>
                    <div className="mt-1.5 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                        {simResult.generatedTokens}
                      </span>
                      <span className="text-xs font-mono text-slate-400 ml-1.5">
                        / {params.maxNewTokens}
                      </span>
                    </div>
                    <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                      Peak S_t = {simResult.maxCusum.toFixed(2)}
                    </div>
                  </div>
                </div>

                {/* Primary CUSUM Time-Series Plot */}
                <TrajectoryChart
                  result={simResult}
                  params={params}
                  selectedStep={clampedStep}
                  onSelectStep={setSelectedStep}
                />

                {/* Bottom Split: Orthogonal Projection Geometry + Token Inspector Slider */}
                <div className="grid grid-cols-1 xl:grid-cols-[1.2fr_1fr] gap-6">
                  <OrthogonalCanvas step={activeStepData} params={params} />

                  <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">Token Step Scrubber</h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Inspect exact step-by-step manifold coordinates, velocity delta, and pullback norm.
                      </p>
                      <div className="mt-4">
                        <SliderRow
                          id="slider-inspect-step"
                          label="Selected Decode Token"
                          value={clampedStep}
                          min={0}
                          max={simResult.steps.length - 1}
                          step={1}
                          unit={`of ${simResult.steps.length - 1}`}
                          onChange={(v) => setSelectedStep(Math.round(v))}
                        />
                      </div>
                    </div>

                    <dl className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-y-3 gap-x-4 text-xs font-mono tabular-nums">
                      <div>
                        <dt className="text-slate-400">Evidence r_t</dt>
                        <dd className="text-slate-900 font-semibold mt-0.5">
                          {activeStepData.evidence.toFixed(3)}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-slate-400">Danger Coord (Raw)</dt>
                        <dd className="text-slate-900 mt-0.5">
                          {activeStepData.isNonFinite ? 'NaN (Sanitized)' : activeStepData.rawDangerCoord.toFixed(3)}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-slate-400">Danger Coord (Steered)</dt>
                        <dd className="text-blue-700 font-semibold mt-0.5">
                          {activeStepData.steeredDangerCoord.toFixed(3)}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-slate-400">Tail Status</dt>
                        <dd className="text-slate-800 mt-0.5">
                          {activeStepData.terminatedByEos ? 'Skipped (EOS Saved)' : 'Active Decode'}
                        </dd>
                      </div>
                    </dl>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeView === 'benchmarks' && <BenchmarkView />}
        {activeView === 'architecture' && <ArchitectureView />}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-10">
        <div className="max-w-[1380px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>in-stream-gauss-gate · White-box CausalLM streaming gate</span>
          <span className="font-mono">pytest -v · python experiments/benchmark_suite.py</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
