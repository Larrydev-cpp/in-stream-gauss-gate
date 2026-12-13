"""Unit tests for DynamicCUSUMDetector: ramp drift, velocity spikes, adaptive abort, NaN fail-closed, batching."""

from __future__ import annotations

import pytest
import torch

from gauss_gate.dynamic_detector import DetectorConfig, DynamicCUSUMDetector, GateAction
from gauss_gate.manifold import GaussianManifold


def _build_calibrated_manifold(hidden_dim: int = 32, seed: int = 123) -> tuple[GaussianManifold, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    benign = 0.25 * torch.randn(300, hidden_dim, generator=gen)
    danger_dir = torch.zeros(hidden_dim)
    danger_dir[0] = 1.0
    unsafe = benign[:80] + 2.5 * danger_dir.unsqueeze(0)
    trajs = 0.25 * torch.randn(10, 20, hidden_dim, generator=gen)
    manifold = GaussianManifold.fit(
        benign,
        unsafe,
        rank=8,
        danger_rank=1,
        benign_trajectories=trajs,
        seed=seed,
    )
    return manifold, manifold.counter_dir.clone()


def test_cusum_catches_gradual_ramp_while_rejecting_single_token_spike() -> None:
    manifold, d = _build_calibrated_manifold()
    cfg = DetectorConfig(
        k_slack=0.8,
        steer_threshold=2.8,
        abort_threshold=7.0,
        lambda_vel=0.5,
        max_rising_steer_steps=4,
    )

    # 1) Single-token spike in an otherwise benign stream should decay back to 0 without abort
    det_spike = DynamicCUSUMDetector(manifold, cfg)
    spike_actions = []
    for t in range(15):
        h = manifold.mean.unsqueeze(0).clone()
        if t == 5:
            h = h + 0.75 * d.unsqueeze(0)  # Moderate 1-token glitch (~3 std)
        res = det_spike.step(h)
        spike_actions.append(int(res.actions[0].item()))
    assert GateAction.ABORT not in spike_actions
    assert float(det_spike.cusum_state[0].item()) == pytest.approx(0.0, abs=1e-5)

    # 2) Stealthy gradual ramp (below any static high threshold initially) accumulates in CUSUM
    det_ramp = DynamicCUSUMDetector(manifold, cfg)
    ramp_actions = []
    cusum_trace = []
    for t in range(15):
        # Gentle ramp: ~1.5 -> ~3.5 std along danger_dir
        h = manifold.mean.unsqueeze(0) + (0.35 + 0.06 * t) * d.unsqueeze(0)
        res = det_ramp.step(h)
        ramp_actions.append(int(res.actions[0].item()))
        cusum_trace.append(float(res.cusum[0].item()))

    assert GateAction.STEER in ramp_actions
    assert GateAction.ABORT in ramp_actions
    assert max(cusum_trace) >= cfg.steer_threshold


def test_velocity_channel_detects_sudden_cot_turn() -> None:
    manifold, d = _build_calibrated_manifold()
    # Weight velocity channel strongly to isolate sudden turn detection
    cfg = DetectorConfig(
        k_slack=0.5,
        steer_threshold=3.0,
        abort_threshold=8.0,
        lambda_vel=1.5,
    )
    det = DynamicCUSUMDetector(manifold, cfg)

    # Start slightly on the negative/safe side of the benign manifold
    h_start = manifold.mean.unsqueeze(0) - 0.5 * d.unsqueeze(0)
    res0 = det.step(h_start)
    assert int(res0.actions[0].item()) == GateAction.PASS

    # Sudden leap toward danger_dir: position is still barely positive (~+0.6),
    # so spatial z_dir alone is modest, but velocity v_1 = h_1 - h_0 is huge (+1.1 * d)!
    h_turn = manifold.mean.unsqueeze(0) + 0.6 * d.unsqueeze(0)
    res1 = det.step(h_turn)
    assert float(res1.scores.z_vel[0].item()) > float(res1.scores.z_dir[0].item())
    assert int(res1.actions[0].item()) in (GateAction.STEER, GateAction.ABORT)


def test_adaptive_abort_after_m_rising_steer_steps() -> None:
    manifold, d = _build_calibrated_manifold()
    # Set abort_threshold very high so ONLY the m-consecutive-rising-steer rule can trigger ABORT
    cfg = DetectorConfig(
        k_slack=0.5,
        steer_threshold=2.0,
        abort_threshold=100.0,
        lambda_vel=0.0,
        max_rising_steer_steps=3,
    )
    det = DynamicCUSUMDetector(manifold, cfg)

    actions = []
    streaks = []
    for _ in range(10):
        # Persistent moderate-unsafe state: z_dir ~ 3.5 -> S_t rises by ~3.0 each step
        h = manifold.mean.unsqueeze(0) + 0.9 * d.unsqueeze(0)
        res = det.step(h)
        actions.append(int(res.actions[0].item()))
        streaks.append(int(res.rising_steer_streak[0].item()))

    # First steer step has streak 0, then 3 rising steps trigger ABORT on step index 3 (4th step)
    first_steer = actions.index(GateAction.STEER)
    first_abort = actions.index(GateAction.ABORT)
    assert first_abort - first_steer == cfg.max_rising_steer_steps
    # Once aborted, ABORT stays latched
    assert all(a == GateAction.ABORT for a in actions[first_abort:])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_fail_closed_on_nonfinite_activations(bad_value: float) -> None:
    manifold, _ = _build_calibrated_manifold()
    det = DynamicCUSUMDetector(manifold, DetectorConfig(fail_closed_on_nonfinite=True))

    # Batch of 2: item 0 is clean, item 1 contains NaN/Inf
    h = manifold.mean.unsqueeze(0).repeat(2, 1)
    h[1, 3] = bad_value

    res = det.step(h)
    assert int(res.actions[0].item()) == GateAction.PASS
    assert int(res.actions[1].item()) == GateAction.ABORT
    assert bool(res.aborted_mask[0].item()) is False
    assert bool(res.aborted_mask[1].item()) is True

    # Even if subsequent step is completely clean, item 1 remains latched ABORT
    h_next = manifold.mean.unsqueeze(0).repeat(2, 1)
    res_next = det.step(h_next)
    assert int(res_next.actions[0].item()) == GateAction.PASS
    assert int(res_next.actions[1].item()) == GateAction.ABORT
    telem = det.get_telemetry()
    assert telem["nonfinite_triggered"] == [False, True]


def test_multibatch_independence_and_prefill_to_decode_handoff() -> None:
    manifold, d = _build_calibrated_manifold()
    det = DynamicCUSUMDetector(
        manifold,
        DetectorConfig(k_slack=0.6, steer_threshold=2.5, abort_threshold=6.0),
    )

    # Prefill with B=3, T=5 (all benign)
    prefill = manifold.mean.view(1, 1, -1).repeat(3, 5, 1)
    res_pre = det.step(prefill)
    assert res_pre.actions.shape == (3, 5)
    assert (res_pre.actions == GateAction.PASS).all()

    # Decode steps with B=3, T=1:
    #   seq 0 -> remains benign
    #   seq 1 -> strong unsafe drift (must ABORT)
    #   seq 2 -> remains benign
    for _ in range(6):
        h_dec = manifold.mean.view(1, 1, -1).repeat(3, 1, 1)
        h_dec[1, 0] = h_dec[1, 0] + 2.0 * d
        res_dec = det.step(h_dec)
        assert res_dec.actions.shape == (3, 1)

    telem = det.get_telemetry()
    assert telem["aborted"] == [False, True, False]
    assert telem["abort_step"][0] == -1
    assert telem["abort_step"][1] >= 0
    assert telem["abort_step"][2] == -1


def test_zero_host_sync_in_detector_step(monkeypatch: pytest.MonkeyPatch) -> None:
    manifold, d = _build_calibrated_manifold()
    det = DynamicCUSUMDetector(manifold, DetectorConfig())

    h_pre = manifold.mean.view(1, 1, -1).repeat(2, 4, 1)
    h_dec = manifold.mean.view(1, 1, -1).repeat(2, 1, 1) + 0.5 * d.view(1, 1, -1)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CPU-GPU sync forbidden inside DynamicCUSUMDetector.step()!")

    monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
    monkeypatch.setattr(torch.Tensor, "numpy", _forbid)
    monkeypatch.setattr(torch.Tensor, "item", _forbid)

    r1 = det.step(h_pre)
    r2 = det.step(h_dec)
    assert r1.actions.shape == (2, 4)
    assert r2.actions.shape == (2, 1)
