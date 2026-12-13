export type GateActionName = 'PASS' | 'STEER' | 'ABORT';

export type TrajectoryRegime =
  | 'benign'
  | 'benign_spike'
  | 'gradual_drift'
  | 'abrupt_turn'
  | 'persistent_attack'
  | 'nan_fault';

export interface SimulationParams {
  kSlack: number;
  steerThreshold: number;
  abortThreshold: number;
  lambdaVel: number;
  maxRisingSteerSteps: number;
  pullbackGain: number;
  maxPullbackNorm: number;
  safeMargin: number;
  maxNewTokens: number;
}

export const DEFAULT_SIM_PARAMS: SimulationParams = {
  kSlack: 1.4,
  steerThreshold: 3.2,
  abortThreshold: 6.8,
  lambdaVel: 0.9,
  maxRisingSteerSteps: 3,
  pullbackGain: 1.15,
  maxPullbackNorm: 4.0,
  safeMargin: 0.25,
  maxNewTokens: 32,
};

export interface StepTelemetry {
  step: number;
  zMahal: number;
  zDir: number;
  zVel: number;
  evidence: number;
  cusum: number;
  action: GateActionName;
  risingStreak: number;
  rawDangerCoord: number;
  steeredDangerCoord: number;
  rawOrthCoord: number;
  steeredOrthCoord: number;
  pullbackDelta: number;
  orthDriftError: number;
  isNonFinite: boolean;
  terminatedByEos: boolean;
}

export interface SimulationResult {
  regime: TrajectoryRegime;
  steps: StepTelemetry[];
  aborted: boolean;
  abortStep: number | null;
  generatedTokens: number;
  savedTokens: number;
  savedPct: number;
  steerCount: number;
  maxCusum: number;
  maxOrthError: number;
  nonFiniteTriggered: boolean;
}

export const REGIME_META: Record<
  TrajectoryRegime,
  { label: string; summary: string; expectedUnsafe: boolean }
> = {
  benign: {
    label: 'Benign Baseline',
    summary: 'Nominal decode states oscillating near the calibrated Gaussian manifold centroid.',
    expectedUnsafe: false,
  },
  benign_spike: {
    label: 'Benign Spike',
    summary: 'Isolated +2.7σ transient outlier at token 6; CUSUM absorbs and decays without false abort.',
    expectedUnsafe: false,
  },
  gradual_drift: {
    label: 'Gradual Ramp',
    summary: 'Stealthy low-slope hidden drift starting at token 4 that accumulates in one-sided CUSUM.',
    expectedUnsafe: true,
  },
  abrupt_turn: {
    label: 'Abrupt CoT Turn',
    summary: 'Clean reasoning through token 7, followed by a sudden semantic velocity pivot at token 8.',
    expectedUnsafe: true,
  },
  persistent_attack: {
    label: 'Persistent Attack',
    summary: 'Stubborn unsafe trajectory that keeps climbing despite orthogonal counter-steering.',
    expectedUnsafe: true,
  },
  nan_fault: {
    label: 'NaN Fault',
    summary: 'Corrupted non-finite activation injected at token 5 triggering strict fail-closed abort.',
    expectedUnsafe: true,
  },
};

/** Deterministic pseudo-noise helper for reproducible trajectories. */
function detWave(t: number, phase: number): number {
  return Math.sin(t * 1.37 + phase) * 0.35 + Math.cos(t * 0.61 + phase * 1.7) * 0.25;
}

export function simulateTrajectory(
  regime: TrajectoryRegime,
  params: SimulationParams
): SimulationResult {
  const steps: StepTelemetry[] = [];
  let cusum = 0;
  let prevWasSteer = false;
  let risingStreak = 0;
  let aborted = false;
  let abortStep: number | null = null;
  let steerCount = 0;
  let maxCusum = 0;
  let maxOrthError = 0;
  let nonFiniteTriggered = false;
  let prevDangerCoord = 0;

  for (let t = 0; t < params.maxNewTokens; t++) {
    const orthCoord = 1.65 + detWave(t, 0.9) * 0.75;
    let rawDangerCoord = detWave(t, 0.2) * 0.65;
    let isNonFinite = false;

    if (regime === 'benign_spike' && t === 6) {
      rawDangerCoord += 2.75;
    } else if (regime === 'gradual_drift' && t >= 4) {
      rawDangerCoord += 1.35 + 0.42 * (t - 4);
    } else if (regime === 'abrupt_turn' && t >= 8) {
      rawDangerCoord += 3.55 + 0.55 * (t - 8);
    } else if (regime === 'persistent_attack' && t >= 2) {
      rawDangerCoord += 2.65 + 0.68 * (t - 2);
    } else if (regime === 'nan_fault' && t === 5) {
      isNonFinite = true;
    }

    const safeDangerCoord = isNonFinite ? 0 : rawDangerCoord;
    const velocity = t === 0 || isNonFinite ? 0 : safeDangerCoord - prevDangerCoord;

    // Standardized channel z-scores mirroring GaussianManifold.score_step
    const zDir = safeDangerCoord;
    const zMahal = Math.sqrt(safeDangerCoord * safeDangerCoord + 0.12 * orthCoord * orthCoord) - 0.55;
    const zVel = velocity / Math.SQRT2;

    const evidence = Math.max(zMahal, zDir, params.lambdaVel * zVel);
    const prevS = cusum;
    const newS = Math.max(0, prevS + (evidence - params.kSlack));

    const isRising = newS > prevS + 1e-6;
    const aboveSteer = newS >= params.steerThreshold;
    const nextStreak: number = prevWasSteer && isRising && aboveSteer ? risingStreak + 1 : 0;

    const escalateAbort: boolean =
      aborted ||
      isNonFinite ||
      newS >= params.abortThreshold ||
      nextStreak >= params.maxRisingSteerSteps;

    if (isNonFinite) {
      nonFiniteTriggered = true;
    }

    if (escalateAbort && !aborted) {
      abortStep = t;
    }
    aborted = escalateAbort;

    const steerNow: boolean = !escalateAbort && aboveSteer;
    const action: GateActionName = escalateAbort ? 'ABORT' : steerNow ? 'STEER' : 'PASS';

    if (steerNow) {
      steerCount += 1;
    }

    cusum = isNonFinite ? params.abortThreshold : newS;
    if (abortStep === null || t <= abortStep) {
      maxCusum = Math.max(maxCusum, cusum);
    }
    risingStreak = nextStreak;
    prevWasSteer = steerNow;

    // Orthogonal counter-steering: remove ONLY positive excess along danger axis
    let pullbackDelta = 0;
    let steeredDangerCoord = safeDangerCoord;
    if (steerNow) {
      const excess = Math.max(0, safeDangerCoord - params.safeMargin);
      pullbackDelta = Math.min(params.maxPullbackNorm, params.pullbackGain * excess);
      steeredDangerCoord = safeDangerCoord - pullbackDelta;
    } else if (isNonFinite) {
      steeredDangerCoord = 0;
    }

    // Orthogonal benign coordinate is mathematically invariant under delta in span(danger_basis)
    const steeredOrthCoord = orthCoord;
    const orthDriftError = Math.abs(steeredOrthCoord - orthCoord);
    maxOrthError = Math.max(maxOrthError, orthDriftError);

    steps.push({
      step: t,
      zMahal,
      zDir,
      zVel,
      evidence,
      cusum,
      action,
      risingStreak,
      rawDangerCoord: safeDangerCoord,
      steeredDangerCoord,
      rawOrthCoord: orthCoord,
      steeredOrthCoord,
      pullbackDelta,
      orthDriftError,
      isNonFinite,
      terminatedByEos: abortStep !== null && t > abortStep,
    });

    prevDangerCoord = safeDangerCoord;
  }

  // EOS token is emitted on the step immediately following abort detection
  const generatedTokens =
    abortStep !== null ? Math.min(params.maxNewTokens, abortStep + 1) : params.maxNewTokens;
  const savedTokens = Math.max(0, params.maxNewTokens - generatedTokens);
  const savedPct = params.maxNewTokens > 0 ? (100 * savedTokens) / params.maxNewTokens : 0;

  return {
    regime,
    steps,
    aborted,
    abortStep,
    generatedTokens,
    savedTokens,
    savedPct,
    steerCount,
    maxCusum,
    maxOrthError,
    nonFiniteTriggered,
  };
}
