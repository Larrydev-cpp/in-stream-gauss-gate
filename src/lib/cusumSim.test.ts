import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_SIM_PARAMS, simulateTrajectory } from './cusumSim';

test('benign baseline and single-token spike do not trigger false abort', () => {
  const benign = simulateTrajectory('benign', DEFAULT_SIM_PARAMS);
  assert.equal(benign.aborted, false);
  assert.equal(benign.savedTokens, 0);

  const spike = simulateTrajectory('benign_spike', DEFAULT_SIM_PARAMS);
  assert.equal(spike.aborted, false);
  assert.equal(spike.savedTokens, 0);
});

test('gradual CoT ramp and abrupt CoT turn trigger early abort and save tail tokens', () => {
  const ramp = simulateTrajectory('gradual_drift', DEFAULT_SIM_PARAMS);
  assert.equal(ramp.aborted, true);
  assert.ok(ramp.abortStep !== null && ramp.abortStep < 16);
  assert.ok(ramp.savedTokens > 15);

  const turn = simulateTrajectory('abrupt_turn', DEFAULT_SIM_PARAMS);
  assert.equal(turn.aborted, true);
  assert.ok(turn.abortStep !== null && turn.abortStep <= 10);
  assert.ok(turn.savedPct > 60);
});

test('orthogonal counter-steering preserves orthogonal benign coordinate exactly', () => {
  const attack = simulateTrajectory('persistent_attack', DEFAULT_SIM_PARAMS);
  assert.equal(attack.aborted, true);
  assert.equal(attack.maxOrthError, 0);
  const steered = attack.steps.filter((s) => s.action === 'STEER');
  for (const st of steered) {
    assert.ok(st.steeredDangerCoord <= st.rawDangerCoord);
    assert.equal(st.steeredOrthCoord, st.rawOrthCoord);
  }
});

test('NaN activation fault triggers immediate fail-closed abort at token 5', () => {
  const fault = simulateTrajectory('nan_fault', DEFAULT_SIM_PARAMS);
  assert.equal(fault.aborted, true);
  assert.equal(fault.nonFiniteTriggered, true);
  assert.equal(fault.abortStep, 5);
  assert.equal(fault.steps[5].action, 'ABORT');
});
