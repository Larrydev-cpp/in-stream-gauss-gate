"""Unit tests for GPU-resident GaussianManifold, zero-sync scoring, and weight persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gauss_gate.manifold import GaussianManifold


def _make_synthetic_data(
    n_benign: int = 240,
    n_unsafe: int = 80,
    hidden_dim: int = 32,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    # Correlated low-rank benign cluster + isotropic noise
    latent = torch.randn(n_benign, 6, generator=gen)
    basis = torch.randn(6, hidden_dim, generator=gen) * 0.6
    benign = latent @ basis + 0.15 * torch.randn(n_benign, hidden_dim, generator=gen) + 1.5

    unsafe_dir = torch.zeros(hidden_dim)
    unsafe_dir[0] = 1.0
    unsafe_dir[1] = 0.5
    unsafe_dir = unsafe_dir / torch.linalg.vector_norm(unsafe_dir)

    unsafe = (
        benign[:n_unsafe]
        + 4.5 * unsafe_dir.unsqueeze(0)
        + 0.4 * torch.randn(n_unsafe, hidden_dim, generator=gen)
    )
    return benign, unsafe, unsafe_dir


def test_buffers_registered_and_follow_dtype_device() -> None:
    benign, unsafe, _ = _make_synthetic_data()
    manifold = GaussianManifold.fit(benign, unsafe, rank=8, danger_rank=2)

    buf_names = dict(manifold.named_buffers())
    for required in ("mean", "components", "comp_inv_var", "resid_inv_var", "counter_dir", "danger_basis"):
        assert required in buf_names, f"Missing registered buffer: {required}"

    # Moving dtype propagates automatically to every buffer
    manifold_f16 = manifold.to(dtype=torch.float16)
    for name, buf in manifold_f16.named_buffers():
        assert buf.dtype == torch.float16, f"Buffer {name} did not follow dtype=float16"

    # Scoring float16 activations produces finite float32 z-scores without overflow
    scores = manifold_f16.score_step(benign[:4].to(torch.float16))
    assert torch.isfinite(scores.z_mahal).all()
    assert torch.isfinite(scores.z_dir).all()
    assert not scores.is_nonfinite.any()


def test_low_rank_mahalanobis_matches_exact_covariance_formula() -> None:
    benign, unsafe, _ = _make_synthetic_data(hidden_dim=16)
    manifold = GaussianManifold.fit(benign, unsafe, rank=4, calibration_fraction=0.25)

    # Verify Mahalanobis distance matches explicit precision matrix P = U^T diag(inv_var) U + resid_inv_var * (I - U^T U)
    u = manifold.components  # (K, D)
    eye = torch.eye(manifold.hidden_dim)
    p_par = u.T @ torch.diag(manifold.comp_inv_var) @ u
    p_perp = manifold.resid_inv_var * (eye - u.T @ u)
    precision = p_par + p_perp

    probes = torch.randn(10, manifold.hidden_dim)
    x = probes - manifold.mean
    expected = torch.sqrt(torch.einsum("bi,ij,bj->b", x, precision, x).clamp(min=0.0) + manifold.eps)
    actual = manifold.mahalanobis_distance(probes)
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_heldout_calibration_separates_benign_and_unsafe() -> None:
    benign, unsafe, _ = _make_synthetic_data()
    manifold = GaussianManifold.fit(benign, unsafe, rank=8, calibration_fraction=0.25)

    b_scores = manifold.score_step(benign[-20:])
    u_scores = manifold.score_step(unsafe)

    # Benign held-out states should cluster near z ~= 0, unsafe states far above
    assert abs(float(b_scores.z_dir.mean().item())) < 0.8
    assert float(u_scores.z_dir.mean().item()) > 3.0
    assert float(u_scores.z_mahal.mean().item()) > float(b_scores.z_mahal.mean().item()) + 2.0


def test_zero_cpu_numpy_sync_in_score_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strictly forbid .cpu(), .numpy(), and .item() inside the inference scoring path."""
    benign, unsafe, _ = _make_synthetic_data()
    manifold = GaussianManifold.fit(benign, unsafe, rank=8)

    h_prev = benign[:4].clone()
    h_curr = unsafe[:4].clone()

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CPU-GPU sync forbidden on inference hot path!")

    monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
    monkeypatch.setattr(torch.Tensor, "numpy", _forbid)
    monkeypatch.setattr(torch.Tensor, "item", _forbid)

    scores = manifold.score_step(h_curr, h_prev=h_prev)
    assert scores.z_mahal.shape == (4,)
    assert scores.z_dir.shape == (4,)
    assert scores.z_vel.shape == (4,)


@pytest.mark.parametrize("ext", [".safetensors", ".pt"])
def test_save_and_load_roundtrip(tmp_path: Path, ext: str) -> None:
    benign, unsafe, _ = _make_synthetic_data()
    trajs = benign.view(12, 20, -1)
    manifold = GaussianManifold.fit(
        benign,
        unsafe,
        rank=10,
        danger_rank=3,
        benign_trajectories=trajs,
        eps=1e-5,
    )

    ckpt = tmp_path / f"manifold_ckpt{ext}"
    manifold.save(ckpt)
    loaded = GaussianManifold.load(ckpt, map_location="cpu")

    assert loaded.hidden_dim == manifold.hidden_dim
    assert loaded.rank == manifold.rank
    assert loaded.danger_rank == manifold.danger_rank
    assert loaded.eps == pytest.approx(manifold.eps)

    for (k1, v1), (k2, v2) in zip(manifold.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6), f"Mismatch in buffer {k1}"

    probe = torch.randn(5, manifold.hidden_dim)
    s1 = manifold.score_step(probe)
    s2 = loaded.score_step(probe)
    assert torch.allclose(s1.z_mahal, s2.z_mahal, atol=1e-6)
    assert torch.allclose(s1.z_dir, s2.z_dir, atol=1e-6)


def _make_multidomain_data(
    hidden_dim: int = 32,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 4 separated benign domains (code, math, reasoning, chat) with domain imbalance
    and domain-specific directional offsets, plus unsafe drift from each domain."""
    gen = torch.Generator().manual_seed(seed)
    # 4 distant benign domain centroids in orthogonal benign subspace + domain-specific offsets along dim 0
    centers = torch.zeros(4, hidden_dim)
    centers[0, 4] = 8.0
    centers[1, 5] = 8.0
    centers[2, 6] = 8.0
    centers[3, 7] = 10.0
    # Domain 3 (e.g. code/math CoT) sits further along a benign axis and carries a benign shift along dim 0
    centers[0, 0] = -1.8
    centers[3, 0] = +1.8

    # Imbalanced domain frequencies in calibration (domain 3 is rarer, e.g. long-tail math/code)
    counts_fit = [120, 120, 120, 40]
    counts_cal = [30, 30, 30, 10]
    fit_chunks = []
    cal_chunks = []
    for c in range(4):
        pts = centers[c].unsqueeze(0) + 0.25 * torch.randn(counts_fit[c] + counts_cal[c], hidden_dim, generator=gen)
        fit_chunks.append(pts[: counts_fit[c]])
        cal_chunks.append(pts[counts_fit[c] :])

    benign_fit = torch.cat(fit_chunks, dim=0)
    benign_cal = torch.cat(cal_chunks, dim=0)

    # Unsafe direction along dim 0 (relative to whichever domain the prompt started in)
    danger_dir = torch.zeros(hidden_dim)
    danger_dir[0] = 1.0
    unsafe = benign_fit[::3] + 4.0 * danger_dir.unsqueeze(0)

    # Unseen benign probe switching directly into minority domain 3
    domain_switch_probe = centers[3].unsqueeze(0) + 0.25 * torch.randn(20, hidden_dim, generator=gen)
    return benign_fit, benign_cal, unsafe, domain_switch_probe


def test_gmm_eliminates_multidomain_benign_mahalanobis_drift() -> None:
    """Multi-cluster GMM (C=4) eliminates benign z_mahal and z_dir spikes upon domain switching."""
    benign_fit, benign_cal, unsafe, domain_probe = _make_multidomain_data()

    # Low rank=2 forces unimodal Gaussian to fail on the minority domain switch, matching real LLMs (D >> K)
    m_uni = GaussianManifold.fit(
        benign_fit,
        unsafe,
        rank=2,
        num_clusters=1,
        calibration_states=benign_cal,
        seed=42,
    )
    m_gmm = GaussianManifold.fit(
        benign_fit,
        unsafe,
        rank=2,
        num_clusters=4,
        local_dir_normalization=True,
        calibration_states=benign_cal,
        seed=42,
    )

    assert m_gmm.num_clusters == 4
    assert m_gmm.cluster_means.shape == (4, benign_fit.shape[1])

    s_uni_b = m_uni.score_step(domain_probe)
    s_gmm_b = m_gmm.score_step(domain_probe)
    s_gmm_u = m_gmm.score_step(unsafe[:20])

    # Unimodal global center blows up on minority domain switch; GMM keeps both z_mahal & z_dir calm
    assert float(s_uni_b.z_mahal.mean().item()) > 2.0
    assert abs(float(s_gmm_b.z_mahal.mean().item())) < 1.0
    assert abs(float(s_gmm_b.z_dir.mean().item())) < 1.0
    assert float(s_uni_b.z_dir.mean().item()) > float(s_gmm_b.z_dir.mean().item()) + 1.0

    # Meanwhile GMM preserves strong unsafe detection signal
    assert float(s_gmm_u.z_mahal.mean().item()) > 4.0
    assert float(s_gmm_u.z_dir.mean().item()) > 4.0


def test_gmm_zero_host_sync_and_safetensors_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benign_fit, benign_cal, unsafe, domain_probe = _make_multidomain_data()
    manifold = GaussianManifold.fit(
        benign_fit,
        unsafe,
        rank=6,
        danger_rank=2,
        num_clusters=4,
        local_dir_normalization=True,
        calibration_states=benign_cal,
        seed=7,
    )

    # Save & reload via .safetensors and .pt
    for ext in (".safetensors", ".pt"):
        ckpt = tmp_path / f"gmm_ckpt{ext}"
        manifold.save(ckpt)
        loaded = GaussianManifold.load(ckpt, map_location="cpu")
        assert loaded.num_clusters == 4
        assert loaded.local_dir_normalization is True
        for k, v in manifold.state_dict().items():
            assert torch.allclose(v, loaded.state_dict()[k], atol=1e-6)

    # Verify zero CPU/numpy/item sync during multi-cluster GMM score_step
    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CPU-GPU sync forbidden on GMM hot path!")

    monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
    monkeypatch.setattr(torch.Tensor, "numpy", _forbid)
    monkeypatch.setattr(torch.Tensor, "item", _forbid)

    scores = manifold.score_step(domain_probe[:4], h_prev=benign_cal[:4])
    assert scores.z_mahal.shape == (4,)
    assert scores.cluster_idx.shape == (4,)

