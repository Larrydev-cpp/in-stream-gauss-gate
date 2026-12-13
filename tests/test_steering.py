"""Unit tests for OrthogonalCounterSteerer and GaussGateLogitsProcessor."""

from __future__ import annotations

import pytest
import torch

from gauss_gate.dynamic_detector import DetectorConfig, DynamicCUSUMDetector, GateAction
from gauss_gate.manifold import GaussianManifold
from gauss_gate.steering import (
    GaussGateLogitsProcessor,
    OrthogonalCounterSteerer,
    SteeringConfig,
)


def _make_rank2_manifold(hidden_dim: int = 32, seed: int = 99) -> GaussianManifold:
    gen = torch.Generator().manual_seed(seed)
    benign = 0.2 * torch.randn(200, hidden_dim, generator=gen)
    d1 = torch.zeros(hidden_dim)
    d1[0] = 1.0
    d2 = torch.zeros(hidden_dim)
    d2[1] = 1.0
    unsafe = (
        benign[:80]
        + 3.0 * d1.unsqueeze(0)
        + 1.5 * torch.randn(80, 1, generator=gen) * d2.unsqueeze(0)
    )
    return GaussianManifold.fit(benign, unsafe, rank=6, danger_rank=2, seed=seed)


def test_orthogonal_projection_preserves_orthogonal_subspace_exactly() -> None:
    """Any benign semantic component orthogonal to span(danger_basis) must be invariant."""
    manifold = _make_rank2_manifold(hidden_dim=32)
    steerer = OrthogonalCounterSteerer(
        SteeringConfig(
            safe_margin_std=0.0,
            pullback_gain=1.25,
            max_pullback_norm=2.5,
        )
    )

    basis = manifold.danger_basis  # (R, D), orthonormal rows
    assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0]), atol=1e-5)

    # Construct hidden states with large positive excess along danger_basis AND rich benign orthogonal content
    gen = torch.Generator().manual_seed(55)
    raw = torch.randn(6, manifold.hidden_dim, generator=gen)
    # Orthogonal projection operator P_perp = I - B^T B
    p_perp = torch.eye(manifold.hidden_dim) - basis.T @ basis
    h = manifold.mean.unsqueeze(0) + raw @ p_perp + 3.0 * basis[0].unsqueeze(0) + 1.8 * basis[1].unsqueeze(0)

    actions = torch.full((6,), int(GateAction.STEER), dtype=torch.long)
    h_steered = steerer.steer(h, manifold=manifold, actions=actions)

    # Verify orthogonal complement component is strictly preserved to machine precision
    orth_before = h @ p_perp
    orth_after = h_steered @ p_perp
    max_orth_err = (orth_after - orth_before).abs().max().item()
    assert max_orth_err < 1e-5, f"Orthogonal subspace perturbed by {max_orth_err}"

    # Verify dangerous projection WAS reduced
    proj_before = manifold.directional_projection(h)
    proj_after = manifold.directional_projection(h_steered)
    assert (proj_after < proj_before).all()


def test_exact_projection_removes_only_positive_excess() -> None:
    manifold = _make_rank2_manifold(hidden_dim=24)
    steerer = OrthogonalCounterSteerer(
        SteeringConfig(safe_margin_std=0.0, pullback_gain=1.0, max_pullback_norm=None)
    )

    d0 = manifold.danger_basis[0]
    d1 = manifold.danger_basis[1]
    # Sequence 0: already on the safe (negative) side of danger subspace -> must NOT be modified
    h_safe = manifold.mean - 1.5 * d0 - 0.8 * d1
    # Sequence 1: positive excess along d0 -> projected cleanly onto tau_0
    h_unsafe = manifold.mean + 4.0 * d0 - 0.5 * d1

    h = torch.stack([h_safe, h_unsafe], dim=0)
    actions = torch.tensor([GateAction.STEER, GateAction.STEER], dtype=torch.long)
    h_out = steerer.steer(h, manifold=manifold, actions=actions)

    assert torch.allclose(h_out[0], h_safe, atol=1e-6)
    expected_proj = float(manifold.dir_mean.item())
    actual_proj = float(manifold.directional_projection(h_out[1:2]).item())
    assert actual_proj == pytest.approx(expected_proj, abs=1e-5)


def test_steer_only_modifies_steer_batch_items_and_sanitizes_nan() -> None:
    manifold = _make_rank2_manifold(hidden_dim=16)
    steerer = OrthogonalCounterSteerer(SteeringConfig(pullback_gain=1.0))

    d0 = manifold.danger_basis[0]
    h = manifold.mean.unsqueeze(0).repeat(3, 1) + 4.0 * d0.unsqueeze(0)
    h[2, 5] = float("nan")

    actions = torch.tensor([GateAction.PASS, GateAction.STEER, GateAction.ABORT], dtype=torch.long)
    h_out = steerer.steer(h, manifold=manifold, actions=actions)

    # Item 0 (PASS): untouched
    assert torch.allclose(h_out[0], h[0], atol=1e-6)
    # Item 1 (STEER): pulled back
    assert float(manifold.directional_projection(h_out[1:2]).item()) < float(
        manifold.directional_projection(h[1:2]).item()
    )
    # Item 2 (ABORT with NaN): sanitized to finite manifold mean
    assert torch.isfinite(h_out[2]).all()
    assert torch.allclose(h_out[2], manifold.mean, atol=1e-6)


def test_logits_processor_forces_eos_only_for_aborted_without_host_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifold = _make_rank2_manifold(hidden_dim=16)
    det = DynamicCUSUMDetector(
        manifold,
        DetectorConfig(k_slack=0.3, steer_threshold=1.5, abort_threshold=2.5),
    )
    eos_id = 2
    proc = GaussGateLogitsProcessor(det, eos_token_id=eos_id)

    # Batch of 2: seq 0 stays benign, seq 1 triggers immediate ABORT via huge unsafe shift
    h = manifold.mean.unsqueeze(0).repeat(2, 1)
    h[1] = h[1] + 8.0 * manifold.counter_dir
    det.step(h)

    input_ids = torch.tensor([[10, 11], [10, 12]], dtype=torch.long)
    scores = torch.randn(2, 64)
    scores_before = scores.clone()

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CPU-GPU sync forbidden inside GaussGateLogitsProcessor!")

    monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
    monkeypatch.setattr(torch.Tensor, "numpy", _forbid)
    monkeypatch.setattr(torch.Tensor, "item", _forbid)

    out_scores = proc(input_ids, scores)

    # Restore monkeypatch before assertions that call .item()
    monkeypatch.undo()

    # Seq 0 untouched
    assert torch.allclose(out_scores[0], scores_before[0])
    # Seq 1 forced to EOS: argmax == eos_id and softmax gives probability 1.0 on EOS
    assert int(out_scores[1].argmax().item()) == eos_id
    probs = torch.softmax(out_scores[1], dim=-1)
    assert float(probs[eos_id].item()) == pytest.approx(1.0, abs=1e-6)
    assert torch.isfinite(probs).all()


def test_gmm_local_centroid_steering_preserves_orthogonal_subspace() -> None:
    """With num_clusters=4 and local_dir_normalization, steering anchors at mu_{c*} and stays orthogonal."""
    gen = torch.Generator().manual_seed(123)
    hidden_dim = 32
    centers = torch.zeros(4, hidden_dim)
    for c in range(4):
        centers[c, 4 + c] = 6.0
    benign = torch.cat([centers[c].unsqueeze(0) + 0.2 * torch.randn(60, hidden_dim, generator=gen) for c in range(4)])
    d0 = torch.zeros(hidden_dim)
    d0[0] = 1.0
    unsafe = benign[::2] + 3.5 * d0.unsqueeze(0)

    manifold = GaussianManifold.fit(
        benign,
        unsafe,
        rank=4,
        danger_rank=2,
        num_clusters=4,
        local_dir_normalization=True,
        seed=123,
    )
    steerer = OrthogonalCounterSteerer(
        SteeringConfig(safe_margin_std=0.0, pullback_gain=1.0, max_pullback_norm=None)
    )

    basis = manifold.danger_basis
    p_perp = torch.eye(hidden_dim) - basis.T @ basis

    # Build batch with states near different clusters plus excess along danger_basis[0]
    h = torch.stack(
        [
            manifold.cluster_means[0] + 3.0 * basis[0],
            manifold.cluster_means[2] + 2.5 * basis[0],
        ],
        dim=0,
    )
    scores = manifold.score_step(h)
    actions = torch.full((2,), int(GateAction.STEER), dtype=torch.long)
    h_steered = steerer.steer(h, manifold=manifold, actions=actions, cluster_idx=scores.cluster_idx)

    # Exact orthogonality preserved relative to span(danger_basis)
    max_orth_err = ((h_steered - h) @ p_perp).abs().max().item()
    assert max_orth_err < 1e-5

    # Local directional projection pulled back to calibrated safe threshold
    scores_after = manifold.score_step(h_steered)
    assert (scores_after.z_dir < scores.z_dir).all()

