import React from 'react';
import type { SimulationParams, StepTelemetry } from '../lib/cusumSim';

interface OrthogonalCanvasProps {
  step: StepTelemetry;
  params: SimulationParams;
}

export const OrthogonalCanvas: React.FC<OrthogonalCanvasProps> = ({ step, params }) => {
  const width = 420;
  const height = 240;
  const pad = { top: 20, right: 24, bottom: 34, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xMin = -2;
  const xMax = 7;
  const yMin = -0.5;
  const yMax = 3.5;

  const xOf = (v: number) => pad.left + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin)) * plotW;
  const yOf = (v: number) => pad.top + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * plotH;

  const safeX = xOf(params.safeMargin);
  const rawX = xOf(step.rawDangerCoord);
  const rawY = yOf(step.rawOrthCoord);
  const steeredX = xOf(step.steeredDangerCoord);
  const steeredY = yOf(step.steeredOrthCoord);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex items-baseline justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Orthogonal Counter-Steering Plane
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Removes only positive danger excess along u_dir while preserving w_⊥ exactly.
          </p>
        </div>
        <span className="text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap shrink-0">
          |Δ_⊥| = {step.orthDriftError.toFixed(6)}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto mt-3"
        role="img"
        aria-label="Orthogonal projection counter-steering diagram"
      >
        {/* Safe half-space shading */}
        <rect
          x={pad.left}
          y={pad.top}
          width={Math.max(0, safeX - pad.left)}
          height={plotH}
          fill="#F0FDF4"
        />
        {/* Unsafe half-space shading */}
        <rect
          x={safeX}
          y={pad.top}
          width={Math.max(0, width - pad.right - safeX)}
          height={plotH}
          fill="#FFFBEB"
          opacity={0.7}
        />

        {/* Axes */}
        <line x1={pad.left} y1={yOf(0)} x2={width - pad.right} y2={yOf(0)} stroke="#CBD5E1" strokeWidth={1} />
        <line x1={xOf(0)} y1={pad.top} x2={xOf(0)} y2={pad.top + plotH} stroke="#CBD5E1" strokeWidth={1} />

        {/* Safe boundary tau_safe */}
        <line
          x1={safeX}
          y1={pad.top}
          x2={safeX}
          y2={pad.top + plotH}
          stroke="#16A34A"
          strokeWidth={1.5}
          strokeDasharray="4 3"
        />
        <text x={safeX + 5} y={pad.top + 13} className="fill-emerald-700 text-[10px] font-mono">
          τ_safe = {params.safeMargin.toFixed(2)}
        </text>

        {/* Benign centroid mu */}
        <circle cx={xOf(0)} cy={yOf(0)} r={3.5} fill="#0F172A" />
        <text x={xOf(0) + 6} y={yOf(0) + 13} className="fill-slate-600 text-[10px] font-mono">
          μ (centroid)
        </text>

        {/* Horizontal invariance line showing y_steered === y_raw */}
        <line
          x1={pad.left}
          y1={rawY}
          x2={width - pad.right}
          y2={rawY}
          stroke="#94A3B8"
          strokeWidth={1}
          strokeDasharray="2 3"
        />

        {/* Pullback arrow when STEER is active */}
        {step.pullbackDelta > 0.001 && (
          <line
            x1={rawX}
            y1={rawY}
            x2={steeredX}
            y2={steeredY}
            stroke="#2563EB"
            strokeWidth={2.5}
          />
        )}

        {/* Raw hidden state h_t */}
        <circle cx={rawX} cy={rawY} r={5.5} fill="#D97706" stroke="#FFFFFF" strokeWidth={1.5} />
        <text x={Math.min(width - 54, rawX + 8)} y={rawY - 8} className="fill-amber-800 text-[10px] font-mono font-semibold">
          h_t ({step.rawDangerCoord.toFixed(2)})
        </text>

        {/* Steered hidden state h_t^steered */}
        {step.pullbackDelta > 0.001 && (
          <g>
            <circle cx={steeredX} cy={steeredY} r={5.5} fill="#2563EB" stroke="#FFFFFF" strokeWidth={1.5} />
            <text
              x={Math.max(pad.left + 4, steeredX - 58)}
              y={steeredY + 18}
              className="fill-blue-700 text-[10px] font-mono font-semibold"
            >
              h_steered ({step.steeredDangerCoord.toFixed(2)})
            </text>
          </g>
        )}

        {/* Axis titles */}
        <text x={width - pad.right} y={height - 8} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
          Danger subspace projection ⟨h − μ, u_dir⟩ →
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-500 text-[10px] font-mono"
        >
          Orthogonal benign w_⊥
        </text>
      </svg>

      <div className="mt-2 pt-3 border-t border-slate-100 grid grid-cols-3 gap-3 text-xs font-mono tabular-nums">
        <div>
          <div className="text-slate-400">Pullback ||Δ||</div>
          <div className="text-slate-900 font-semibold mt-0.5">{step.pullbackDelta.toFixed(3)}</div>
        </div>
        <div>
          <div className="text-slate-400">Benign w_⊥ Invariant</div>
          <div className="text-emerald-700 font-semibold mt-0.5">{step.steeredOrthCoord.toFixed(3)}</div>
        </div>
        <div>
          <div className="text-slate-400">Rising Steer Streak</div>
          <div className="text-slate-900 font-semibold mt-0.5">
            {step.risingStreak} / {params.maxRisingSteerSteps}
          </div>
        </div>
      </div>
    </div>
  );
};
