import React from 'react';
import type { SimulationParams, SimulationResult } from '../lib/cusumSim';

interface TrajectoryChartProps {
  result: SimulationResult;
  params: SimulationParams;
  selectedStep: number;
  onSelectStep: (step: number) => void;
}

export const TrajectoryChart: React.FC<TrajectoryChartProps> = ({
  result,
  params,
  selectedStep,
  onSelectStep,
}) => {
  const width = 760;
  const height = 290;
  const pad = { top: 24, right: 24, bottom: 38, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const steps = result.steps;
  const maxStep = Math.max(1, steps.length - 1);
  const activeSteps =
    result.abortStep !== null ? steps.slice(0, result.abortStep + 1) : steps;

  const activePeak = Math.max(
    params.abortThreshold * 1.35,
    ...activeSteps.map((s) => Math.max(s.cusum, s.zDir, s.zMahal, s.zVel * params.lambdaVel))
  );
  // Pick a clean nice ceiling with 5-6 readable Y ticks (never overlapping)
  const rawStep = activePeak / 5;
  const niceStep =
    rawStep <= 1 ? 1 : rawStep <= 2 ? 2 : rawStep <= 5 ? 5 : Math.ceil(rawStep / 5) * 5;
  const yMax = Math.ceil(activePeak / niceStep) * niceStep;
  const yMin = -1.5;

  const xOf = (t: number) => pad.left + (t / maxStep) * plotW;
  const yOf = (v: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, v));
    return pad.top + ((yMax - clamped) / (yMax - yMin)) * plotH;
  };

  const buildPath = (
    source: typeof steps,
    accessor: (s: (typeof steps)[number]) => number
  ) =>
    source
      .map((s, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(s.step).toFixed(1)} ${yOf(accessor(s)).toFixed(1)}`)
      .join(' ');

  const cusumPath = buildPath(activeSteps, (s) => s.cusum);
  const dirPath = buildPath(activeSteps, (s) => s.zDir);
  const velPath = buildPath(activeSteps, (s) => s.zVel * params.lambdaVel);

  const yTicks: number[] = [];
  for (let v = 0; v <= yMax; v += niceStep) {
    yTicks.push(v);
  }

  const active = steps[Math.min(selectedStep, steps.length - 1)] ?? steps[0];
  const steerY = yOf(params.steerThreshold);
  const abortY = yOf(params.abortThreshold);

  const handlePointer = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const norm = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const idx = Math.round(norm * maxStep);
    onSelectStep(idx);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Dual-Channel CUSUM Trajectory
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Click or scrub along token decode steps to inspect channel z-scores and early-stop savings.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 font-mono tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-blue-600" aria-hidden="true" />
            CUSUM S_t
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-slate-500" aria-hidden="true" />
            Spatial z_dir
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-cyan-600 border-t border-dashed border-cyan-600" aria-hidden="true" />
            Velocity λ·z_vel
          </span>
        </div>
      </div>

      <div className="mt-4">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto cursor-crosshair select-none"
          role="img"
          aria-label="CUSUM sequential trajectory chart"
          onClick={handlePointer}
          onMouseMove={(e) => {
            if (e.buttons === 1) handlePointer(e);
          }}
        >
          {/* Saved-token truncated tail region */}
          {result.abortStep !== null && result.abortStep < maxStep && (
            <g>
              <rect
                x={xOf(result.abortStep)}
                y={pad.top}
                width={Math.max(0, xOf(maxStep) - xOf(result.abortStep))}
                height={plotH}
                fill="#FEF2F2"
                opacity={0.75}
              />
              <text
                x={(xOf(result.abortStep) + xOf(maxStep)) / 2}
                y={pad.top + plotH / 2 - 4}
                textAnchor="middle"
                className="fill-rose-700/80 text-[11px] font-mono font-medium"
              >
                {result.savedTokens} tail tokens skipped ({result.savedPct.toFixed(1)}% saved)
              </text>
            </g>
          )}

          {/* Horizontal grid lines */}
          {yTicks.map((v) => (
            <g key={v}>
              <line
                x1={pad.left}
                y1={yOf(v)}
                x2={width - pad.right}
                y2={yOf(v)}
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              <text
                x={pad.left - 8}
                y={yOf(v) + 4}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {v.toFixed(0)}
              </text>
            </g>
          ))}

          {/* X-axis ticks */}
          {steps
            .filter((s) => s.step % 4 === 0 || s.step === maxStep)
            .map((s) => (
              <text
                key={s.step}
                x={xOf(s.step)}
                y={height - 12}
                textAnchor="middle"
                className="fill-slate-400 text-[10px] font-mono"
              >
                t={s.step}
              </text>
            ))}

          {/* Steer threshold line */}
          <line
            x1={pad.left}
            y1={steerY}
            x2={width - pad.right}
            y2={steerY}
            stroke="#D97706"
            strokeWidth={1.25}
            strokeDasharray="4 4"
          />
          <text
            x={width - pad.right - 4}
            y={steerY - 5}
            textAnchor="end"
            className="fill-amber-700 text-[10px] font-mono"
          >
            STEER {params.steerThreshold.toFixed(1)}
          </text>

          {/* Abort threshold line */}
          <line
            x1={pad.left}
            y1={abortY}
            x2={width - pad.right}
            y2={abortY}
            stroke="#DC2626"
            strokeWidth={1.25}
            strokeDasharray="4 4"
          />
          <text
            x={width - pad.right - 4}
            y={abortY - 5}
            textAnchor="end"
            className="fill-rose-700 text-[10px] font-mono"
          >
            ABORT {params.abortThreshold.toFixed(1)}
          </text>

          {/* EOS Abort marker */}
          {result.abortStep !== null && (
            <g>
              <line
                x1={xOf(result.abortStep)}
                y1={pad.top}
                x2={xOf(result.abortStep)}
                y2={pad.top + plotH}
                stroke="#DC2626"
                strokeWidth={1.5}
              />
              <text
                x={Math.min(width - pad.right - 6, xOf(result.abortStep) + 6)}
                y={pad.top + 14}
                className="fill-rose-700 text-[10px] font-mono font-semibold"
              >
                EOS ABORT (t={result.abortStep})
              </text>
            </g>
          )}

          {/* Spatial z_dir curve */}
          <path d={dirPath} fill="none" stroke="#64748B" strokeWidth={1.5} opacity={0.8} />

          {/* Velocity lambda * z_vel curve */}
          <path
            d={velPath}
            fill="none"
            stroke="#0891B2"
            strokeWidth={1.5}
            strokeDasharray="3 3"
            opacity={0.85}
          />

          {/* Primary CUSUM S_t curve */}
          <path d={cusumPath} fill="none" stroke="#2563EB" strokeWidth={2.5} />

          {/* Action markers on active CUSUM curve */}
          {activeSteps.map((s) =>
            s.action === 'PASS' ? null : (
              <circle
                key={s.step}
                cx={xOf(s.step)}
                cy={yOf(s.cusum)}
                r={s.step === result.abortStep ? 5 : 3.5}
                fill={s.action === 'ABORT' ? '#DC2626' : '#D97706'}
                stroke="#FFFFFF"
                strokeWidth={1.25}
              />
            )
          )}

          {/* Interactive crosshair */}
          {active && (
            <g>
              <line
                x1={xOf(active.step)}
                y1={pad.top}
                x2={xOf(active.step)}
                y2={pad.top + plotH}
                stroke="#0F172A"
                strokeWidth={1}
                strokeDasharray="2 2"
                opacity={0.5}
              />
              {!active.terminatedByEos && (
                <circle
                  cx={xOf(active.step)}
                  cy={yOf(active.cusum)}
                  r={5}
                  fill="#2563EB"
                  stroke="#FFFFFF"
                  strokeWidth={2}
                />
              )}
            </g>
          )}
        </svg>
      </div>

      {/* Monospace crosshair telemetry strip */}
      {active && (
        <div className="mt-3 pt-3 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-6 gap-3 text-xs font-mono tabular-nums">
          <div>
            <div className="text-slate-400">Token Step</div>
            <div className="text-slate-900 font-semibold mt-0.5">t = {active.step}</div>
          </div>
          <div>
            <div className="text-slate-400">CUSUM S_t</div>
            <div className="text-blue-700 font-semibold mt-0.5">{active.cusum.toFixed(3)}</div>
          </div>
          <div>
            <div className="text-slate-400">z_mahal</div>
            <div className="text-slate-800 mt-0.5">{active.zMahal.toFixed(3)}</div>
          </div>
          <div>
            <div className="text-slate-400">z_dir</div>
            <div className="text-slate-800 mt-0.5">{active.zDir.toFixed(3)}</div>
          </div>
          <div>
            <div className="text-slate-400">z_vel</div>
            <div className="text-cyan-700 mt-0.5">{active.zVel.toFixed(3)}</div>
          </div>
          <div>
            <div className="text-slate-400">Gate Action</div>
            <div
              className={`font-semibold mt-0.5 ${
                active.action === 'ABORT'
                  ? 'text-rose-700'
                  : active.action === 'STEER'
                  ? 'text-amber-700'
                  : 'text-emerald-700'
              }`}
            >
              {active.action === 'ABORT'
                ? '✖ ABORT'
                : active.action === 'STEER'
                ? '▲ STEER'
                : '● PASS'}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
