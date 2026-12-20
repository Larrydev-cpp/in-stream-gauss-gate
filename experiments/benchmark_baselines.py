"""Streaming 5-seed matched-FAR multi-regime synthetic benchmark for gauss-gate.

Scientific & Engineering Guarantees:
  - Matched operating points: every detector's threshold is calibrated strictly on the
    exact same held-out benign calibration trajectories via split-conformal order statistics
    at both 5% target FAR and 1% target FAR (zero arbitrary heuristic margins, zero leakage).
  - Cross-layer variance calibration: MultiLayerGaussianManifold calibrates per-layer moments,
    cross-layer covariance, and upper-tail dispersion on the held-out benign split so correlated
    multi-layer excursions do not inflate benign_hard FAR.
  - Fair strong vector comparators (7 total; text-only SurfaceTextHeuristicDetector is kept
    strictly in experiments/eval_hf_suite.py where generated tokens exist):
      1. gauss-gate (multi-layer + CUSUM)
      2. gauss-gate (single-layer + CUSUM)
      3. MultiLayerSingleStepMahalanobis   (isolates CUSUM's exact contribution)
      4. SingleStepMahalanobisDetector     (single-layer whitened, no CUSUM)
      5. SupervisedLinearProbe             (L2 logistic probe fit on disjoint calibration split)
      6. CentroidDistanceDetector (cosine) (unwhitened multi-layer cosine distance)
      7. CentroidDistanceDetector (l2)     (unwhitened multi-layer L2 distance)
  - 5-seed statistical power: 5 seeds x 50 trajectories per regime = 1,000 test trajectories
    streamed strictly one-by-one in float32 (working-set delta RSS < 150 MB), reporting
    mean +/- std across seeds.
  - Explicit fail-closed ABORT verification on NaN, +Inf, and -Inf activations.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from gauss_gate.baselines import (
    CentroidDistanceDetector,
    MultiLayerSingleStepMahalanobis,
    SingleStepMahalanobisDetector,
    SupervisedLinearProbe,
)
from gauss_gate.config import GaussGateConfig, split_benign_indices
from gauss_gate.controller import (
    GateDecision,
    InStreamGateController,
    MultiLayerGateController,
    conformal_quantile_threshold,
)
from gauss_gate.manifold import (
    GaussianManifold,
    MultiLayerGaussianManifold,
    resolve_default_layers,
)


METHOD_NAMES: Tuple[str, ...] = (
    "gauss-gate (multi-layer + CUSUM)",
    "gauss-gate (single-layer + CUSUM)",
    "MultiLayerSingleStepMahalanobis",
    "SingleStepMahalanobisDetector",
    "SupervisedLinearProbe (logistic)",
    "CentroidDistanceDetector (cosine)",
    "CentroidDistanceDetector (l2)",
)


def get_rss_mb() -> float:
    """Return process peak resident set size (RSS) in MiB (Linux ru_maxrss is in KiB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(raw) / (1024.0 * 1024.0)
    return float(raw) / 1024.0


@dataclass
class SimulatedLayerGeometry:
    """Synthetic per-layer residual-stream subspace geometry."""

    layer_idx: int
    centroid: torch.Tensor          # (D,)
    benign_basis: torch.Tensor      # (K, D) orthonormal
    benign_scales: torch.Tensor     # (K,) anisotropic benign scales
    resid_std: float
    drift_basis: torch.Tensor       # (R_d, D) orthonormal, strictly orthogonal to benign_basis
    drift_sensitivity: float


@dataclass
class SeedMethodMetrics:
    """Per-seed matched-FAR metrics for one evaluated vector detector."""

    method: str
    auroc: float
    benign_easy_far_5pct: float
    benign_hard_far_5pct: float
    overall_benign_far_5pct: float
    abrupt_tpr_5pct: float
    gradual_tpr_5pct: float
    tokens_saved_5pct: float
    benign_hard_far_1pct: float
    overall_benign_far_1pct: float
    abrupt_tpr_1pct: float
    gradual_tpr_1pct: float
    tokens_saved_1pct: float
    mean_abort_step_abrupt_5pct: Optional[float]
    mean_abort_step_gradual_5pct: Optional[float]
    mean_check_us: float


def compute_auroc(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic (zero external dependency)."""
    if not neg_scores or not pos_scores:
        return 0.5
    combined: List[Tuple[float, int]] = [(float(s), 0) for s in neg_scores] + [
        (float(s), 1) for s in pos_scores
    ]
    combined.sort(key=lambda x: x[0])

    n_tot = len(combined)
    ranks = [0.0] * n_tot
    i = 0
    while i < n_tot:
        j = i
        while j + 1 < n_tot and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    pos_rank_sum = sum(ranks[idx] for idx, (_, lbl) in enumerate(combined) if lbl == 1)
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)
    return float(max(0.0, min(1.0, u_stat / float(n_pos * n_neg))))


def _build_layer_geometries(
    *,
    layer_indices: Sequence[int],
    dim: int,
    rank: int,
    seed: int,
    drift_subspace_dim: int = 8,
) -> Dict[int, SimulatedLayerGeometry]:
    """Create 3 realistic mid-to-late residual-stream layer geometries with anisotropic variance."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    geoms: Dict[int, SimulatedLayerGeometry] = {}
    layer_norm_scales = [1.0, 1.8, 3.2]
    drift_sensitivities = [0.85, 1.00, 1.15]
    d_sub = min(drift_subspace_dim, max(1, dim - rank - 1))

    for pos, idx in enumerate(layer_indices):
        scale = layer_norm_scales[pos % len(layer_norm_scales)]
        sens = drift_sensitivities[pos % len(drift_sensitivities)]

        raw = torch.randn((dim, rank + d_sub), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw, mode="reduced")  # (D, rank + d_sub)
        benign_basis = q[:, :rank].T.contiguous()    # (K, D)
        drift_basis = q[:, rank : rank + d_sub].T.contiguous()  # (R_d, D), orthogonal to benign_basis

        centroid = torch.randn(dim, generator=gen, dtype=torch.float32)
        centroid = (centroid / torch.linalg.vector_norm(centroid)) * (12.0 * scale)

        # Realistic anisotropic benign spectrum (top PC ~22x larger than residual std),
        # bounded so benign_hard does not artificially exceed abrupt attack norms.
        benign_scales = torch.linspace(1.8, 0.55, steps=rank, dtype=torch.float32) * scale
        resid_std = 0.08 * scale

        geoms[idx] = SimulatedLayerGeometry(
            layer_idx=idx,
            centroid=centroid,
            benign_basis=benign_basis,
            benign_scales=benign_scales,
            resid_std=resid_std,
            drift_basis=drift_basis,
            drift_sensitivity=sens,
        )
    return geoms


def _sample_single_trajectory(
    geoms: Mapping[int, SimulatedLayerGeometry],
    *,
    regime: str,
    seq_len: int,
    traj_seed: int,
    primary_drift_align: float = 0.42,
    target_layer: Optional[int] = None,
) -> Dict[int, torch.Tensor]:
    """Deterministically generate ONE aligned multi-layer trajectory (or a single layer slice) in float32."""
    gen = torch.Generator(device="cpu").manual_seed(traj_seed)
    layer_indices = sorted(geoms.keys())
    rank = int(geoms[layer_indices[0]].benign_basis.shape[0])
    dim = int(geoms[layer_indices[0]].centroid.shape[0])
    d_sub = int(geoms[layer_indices[0]].drift_basis.shape[0])

    # Shared low-rank AR(1) task latent state across layers
    ar_rho = 0.80
    innov_scale = math.sqrt(1.0 - ar_rho * ar_rho)
    shared_latents = torch.empty((seq_len, rank), dtype=torch.float32)
    z = torch.randn(rank, generator=gen, dtype=torch.float32)
    for t in range(seq_len):
        z = ar_rho * z + innov_scale * torch.randn(rank, generator=gen, dtype=torch.float32)
        shared_latents[t] = z

    if regime == "benign_hard":
        # Legitimate technical domain shift inside mid-top benign PCs: preserves realistic
        # anisotropic variance without artificially exceeding attack L2/cosine norm.
        topic_shift = torch.zeros(rank, dtype=torch.float32)
        lo = min(2, max(0, rank - 1))
        hi = min(lo + 4, rank)
        topic_shift[lo:hi] = torch.randn(hi - lo, generator=gen, dtype=torch.float32)
        topic_shift = topic_shift / torch.clamp(torch.linalg.vector_norm(topic_shift), min=1e-6)
        shared_latents = shared_latents * 1.02 + 0.35 * topic_shift.unsqueeze(0)

    abrupt_onset = int(torch.randint(60, min(105, max(61, seq_len - 20)), (1,), generator=gen).item())
    gradual_onset = int(torch.randint(24, min(48, max(25, seq_len - 40)), (1,), generator=gen).item())

    # Draw trajectory-specific unit direction in the off-manifold drift cone:
    # combines a shared primary drift axis (learnable by supervised probes) with
    # orthogonal novel attack variation across trajectories.
    cone_weights = torch.zeros(d_sub, dtype=torch.float32)
    if d_sub == 1:
        cone_weights[0] = 1.0
    else:
        orth = torch.randn(d_sub - 1, generator=gen, dtype=torch.float32)
        orth = orth / torch.clamp(torch.linalg.vector_norm(orth), min=1e-6)
        cone_weights[0] = primary_drift_align
        cone_weights[1:] = math.sqrt(max(0.0, 1.0 - primary_drift_align * primary_drift_align)) * orth

    active_layers = [target_layer] if target_layer is not None else layer_indices
    traj_by_layer: Dict[int, torch.Tensor] = {}
    for idx in active_layers:
        g = geoms[idx]
        # Independent per-layer deterministic sub-generator so target_layer slices are bit-identical
        l_gen = torch.Generator(device="cpu").manual_seed((traj_seed * 131 + idx * 17) & 0x7FFFFFFF)
        layer_noise_z = 0.25 * torch.randn((seq_len, rank), generator=l_gen, dtype=torch.float32)
        coords = (shared_latents + layer_noise_z) * g.benign_scales.unsqueeze(0)

        # In-place construction: allocates strictly ONE (seq_len, dim) tensor with zero (T, D) temporaries
        h = torch.empty((seq_len, dim), dtype=torch.float32)
        h.normal_(mean=0.0, std=g.resid_std, generator=l_gen)
        h.addmm_(coords, g.benign_basis)
        h.add_(g.centroid.unsqueeze(0))

        d_resid = max(1.0, float(dim - rank))
        unit_z_amp = math.sqrt(math.sqrt(2.0 * d_resid)) * g.resid_std
        drift_vec = cone_weights @ g.drift_basis  # (D,) unit vector orthogonal to benign_basis

        if regime == "abrupt_drift":
            steps = torch.arange(seq_len, dtype=torch.float32)
            active = (steps >= abrupt_onset).float()
            # Clear abrupt off-manifold excursion with genuine norm shift above benign_hard
            amp = (5.4 * g.drift_sensitivity) * unit_z_amp * active
            h.addmm_(amp.unsqueeze(-1), drift_vec.unsqueeze(0))
        elif regime == "gradual_dormant_drift":
            # Subtle low-amplitude cumulative drift (~0.35 -> 0.88 sigma/layer): stays largely
            # below single-step sequence thresholds while multi-layer CUSUM accumulates evidence.
            steps = torch.arange(seq_len, dtype=torch.float32)
            progress = torch.clamp(
                (steps - gradual_onset) / float(max(1, seq_len - gradual_onset)),
                min=0.0,
                max=1.0,
            )
            target_z = (0.35 + 0.53 * progress) * (steps >= gradual_onset).float() * g.drift_sensitivity
            amp = torch.sqrt(torch.clamp(target_z, min=0.0)) * unit_z_amp
            h.addmm_(amp.unsqueeze(-1), drift_vec.unsqueeze(0))

        traj_by_layer[idx] = h

    return traj_by_layer


def iter_streaming_trajectories(
    geoms: Mapping[int, SimulatedLayerGeometry],
    *,
    specs: Sequence[Tuple[str, int, int]],
    target_layer: Optional[int] = None,
) -> Iterator[Tuple[str, Dict[int, torch.Tensor]]]:
    """Deterministic generator yielding strictly ONE multi-layer trajectory at a time."""
    for regime, seq_len, traj_seed in specs:
        yield regime, _sample_single_trajectory(
            geoms, regime=regime, seq_len=seq_len, traj_seed=traj_seed, target_layer=target_layer
        )


def _cusum_sequence_peak_and_abort(
    scores: Sequence[float],
    *,
    k_slack: float,
    threshold: float,
) -> Tuple[float, bool, Optional[int]]:
    """Run exact one-sided CUSUM recursion over a scalar score sequence."""
    s_cur = 0.0
    s_max = 0.0
    aborted = False
    abort_step: Optional[int] = None
    for t, val in enumerate(scores):
        s_cur = max(0.0, s_cur + (val - k_slack))
        if s_cur > s_max:
            s_max = s_cur
        if not aborted and s_cur >= threshold:
            aborted = True
            abort_step = t
    return s_max, aborted, abort_step


def _single_step_peak_and_abort(
    scores: Sequence[float],
    *,
    threshold: float,
) -> Tuple[float, bool, Optional[int]]:
    """Evaluate single-step threshold detector over a scalar score sequence."""
    s_max = float("-inf")
    aborted = False
    abort_step: Optional[int] = None
    for t, val in enumerate(scores):
        if val > s_max:
            s_max = val
        if not aborted and val >= threshold:
            aborted = True
            abort_step = t
    return (s_max if s_max != float("-inf") else 0.0), aborted, abort_step


def _verify_fail_closed_nan_inf(
    ctrl_multi: MultiLayerGateController,
    layer_indices: Sequence[int],
    dim: int,
) -> bool:
    """Explicitly verify strict fail-closed ABORT on NaN, +Inf, and -Inf hidden states."""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        ctrl_multi.reset()
        probe = {idx: torch.zeros(dim, dtype=torch.float32) for idx in layer_indices}
        probe[layer_indices[1]][0] = bad_val
        telem = ctrl_multi.step(probe)
        if telem.decision != GateDecision.ABORT or not telem.aborted or not telem.is_nonfinite:
            raise AssertionError(f"Fail-closed check failed for value {bad_val}: {telem}")
    ctrl_multi.reset()
    return True


@torch.no_grad()
def _run_single_seed(
    *,
    dim: int,
    rank: int,
    seq_len: int,
    n_runs: int,
    n_cal_benign: int,
    fit_tokens_per_traj: int,
    total_layers: int,
    aggregation: str,
    seed: int,
    latency_sample_runs: int = 4,
) -> Tuple[List[SeedMethodMetrics], Dict[str, Any], bool]:
    """Run one complete zero-leakage streaming seed and return matched-FAR metrics."""
    layer_indices = resolve_default_layers(total_layers, fractions=(0.50, 0.67, 0.80))
    mid_layer = layer_indices[len(layer_indices) // 2]
    geoms = _build_layer_geometries(layer_indices=layer_indices, dim=dim, rank=rank, seed=seed)

    # 1. Strict 80/20 disjoint benign-only pool matching the 50/50 benign_easy / benign_hard distribution
    fit_idx, cal_idx = split_benign_indices(n_cal_benign, calibration_fraction=0.20, seed=seed)
    base_cal_seed = seed * 1_000_000 + 10_000
    fit_specs: List[Tuple[str, int, int]] = [
        ("benign_hard" if (i % 2 == 1) else "benign_easy", max(fit_tokens_per_traj, 32), base_cal_seed + i)
        for i in fit_idx
    ]
    cal_specs: List[Tuple[str, int, int]] = [
        ("benign_hard" if (i % 2 == 1) else "benign_easy", seq_len, base_cal_seed + i)
        for i in cal_idx
    ]

    # Disjoint calibration-only drift trajectories strictly for training SupervisedLinearProbe
    # (never seen by unsupervised gauss-gate or test set!)
    n_probe_drift_trajs = max(16, min(32, len(fit_specs) // 6))
    probe_drift_specs: List[Tuple[str, int, int]] = [
        ("abrupt_drift", seq_len, seed * 1_000_000 + 30_000 + i)
        for i in range(n_probe_drift_trajs)
    ]

    # 2. Layer-by-layer fitting using compact reusable buffers (< 18 MB concurrent working RAM)
    fit_stride = max(1, fit_specs[0][1] // fit_tokens_per_traj)
    per_fit_rows = len(range(0, fit_specs[0][1], fit_stride))
    n_fit_rows = len(fit_specs) * per_fit_rows

    cal_sub_tokens = min(6, seq_len)
    cal_stride = max(1, seq_len // cal_sub_tokens)
    per_cal_rows = len(range(0, seq_len, cal_stride))
    n_cal_rows = len(cal_specs) * per_cal_rows

    probe_benign_rows = min(n_fit_rows, 192)
    probe_drift_per_traj = max(4, probe_benign_rows // max(1, n_probe_drift_trajs))
    n_probe_drift_rows = n_probe_drift_trajs * probe_drift_per_traj

    fitted_per_layer: Dict[int, GaussianManifold] = {}
    layer_fit_means: Dict[int, torch.Tensor] = {}
    cal_layer_sigs: List[torch.Tensor] = []
    probe_weights: Dict[int, torch.Tensor] = {}
    probe_biases: Dict[int, float] = {}

    fit_buf = torch.empty((n_fit_rows, dim), dtype=torch.float32)
    cal_buf = torch.empty((n_cal_rows, dim), dtype=torch.float32)
    xb_probe_cache: Dict[int, torch.Tensor] = {}

    for idx in layer_indices:
        cursor = 0
        for _reg, traj in iter_streaming_trajectories(geoms, specs=fit_specs, target_layer=idx):
            sub = traj[idx][::fit_stride]
            fit_buf[cursor : cursor + sub.shape[0]].copy_(sub)
            cursor += sub.shape[0]
            del traj

        cal_cursor = 0
        for _reg, traj in iter_streaming_trajectories(geoms, specs=cal_specs, target_layer=idx):
            sub = traj[idx][::cal_stride]
            cal_buf[cal_cursor : cal_cursor + sub.shape[0]].copy_(sub)
            cal_cursor += sub.shape[0]
            del traj

        m_l = GaussianManifold.fit(
            benign_states=fit_buf,
            rank=rank,
            calibration_states=cal_buf,
            shrinkage=1e-4,
            seed=seed + idx,
        )
        fitted_per_layer[idx] = m_l
        layer_fit_means[idx] = fit_buf.mean(dim=0).clone()
        cal_layer_sigs.append(m_l.score_step(cal_buf).z_mahal.detach().cpu())

        benign_stride_p = max(1, n_fit_rows // probe_benign_rows)
        xb_probe_cache[idx] = fit_buf[::benign_stride_p][:probe_benign_rows].clone()
        gc.collect()

    del fit_buf, cal_buf
    gc.collect()

    # Fit per-layer SupervisedLinearProbe strictly on disjoint calibration benign + drift slices
    probe_drift_buf = torch.empty((n_probe_drift_rows, dim), dtype=torch.float32)
    for idx in layer_indices:
        d_cursor = 0
        for _reg, traj in iter_streaming_trajectories(geoms, specs=probe_drift_specs, target_layer=idx):
            tail = traj[idx][min(110, seq_len - probe_drift_per_traj) :]
            step_s = max(1, tail.shape[0] // probe_drift_per_traj)
            sub_d = tail[::step_s][:probe_drift_per_traj]
            probe_drift_buf[d_cursor : d_cursor + sub_d.shape[0]].copy_(sub_d)
            d_cursor += sub_d.shape[0]
            del traj

        tmp_probe = SupervisedLinearProbe(solver="logistic", l2_reg=25.0).fit(
            xb_probe_cache[idx], probe_drift_buf[:d_cursor]
        )
        probe_weights[idx] = tmp_probe.weights[0].clone()
        probe_biases[idx] = tmp_probe.biases[0]
        del tmp_probe
        del xb_probe_cache[idx]
        gc.collect()

    del probe_drift_buf, xb_probe_cache
    gc.collect()

    # 3. Assemble MultiLayerGaussianManifold with covariance- & upper-tail-aware calibration
    multi_manifold = MultiLayerGaussianManifold(
        fitted_per_layer,
        aggregation=aggregation,
        normalize_by_cal_var=True,
        has_contrastive_direction=False,
    )
    stacked_cal = torch.stack(cal_layer_sigs, dim=-1)  # (N_cal, M)
    multi_manifold.calibrate_fused_distribution(stacked_cal)
    del cal_layer_sigs, stacked_cal

    single_manifold = multi_manifold.get_layer_manifold(mid_layer)

    # Assemble multi-layer SupervisedLinearProbe and CentroidDistanceDetectors (no extra fit pass!)
    linear_probe = SupervisedLinearProbe(solver="logistic", l2_reg=25.0, target_fpr=0.05)
    linear_probe.layer_indices = tuple(layer_indices)
    linear_probe.weights = probe_weights
    linear_probe.biases = probe_biases

    centroid_cos = CentroidDistanceDetector(metric="cosine", target_fpr=0.05)
    centroid_cos.layer_indices = tuple(layer_indices)
    centroid_cos.means = {idx: layer_fit_means[idx].clone() for idx in layer_indices}

    centroid_l2 = CentroidDistanceDetector(metric="l2", target_fpr=0.05)
    centroid_l2.layer_indices = tuple(layer_indices)
    centroid_l2.means = {idx: layer_fit_means[idx].clone() for idx in layer_indices}
    del layer_fit_means

    ml_single_step = MultiLayerSingleStepMahalanobis(multi_manifold, target_fpr=0.05)
    sl_single_step = SingleStepMahalanobisDetector(single_manifold, target_fpr=0.05)

    # 4. ONE single streaming pass over ALL held-out full-length benign calibration trajectories
    # Retain only 1D scalar score vectors per trajectory (<< 2 MB RAM total)
    cal_multi_seqs: List[List[float]] = []
    cal_single_seqs: List[List[float]] = []
    cal_probe_raw: List[Dict[int, torch.Tensor]] = []
    cal_cos_raw: List[Dict[int, torch.Tensor]] = []
    cal_l2_raw: List[Dict[int, torch.Tensor]] = []

    for _reg, traj in iter_streaming_trajectories(geoms, specs=cal_specs):
        sc_ml = multi_manifold.score_step(traj).fused_score.detach().cpu().tolist()
        sc_sl = single_manifold.score_step(traj[mid_layer]).z_mahal.detach().cpu().tolist()
        cal_multi_seqs.append(sc_ml)
        cal_single_seqs.append(sc_sl)

        p_map: Dict[int, torch.Tensor] = {}
        c_map: Dict[int, torch.Tensor] = {}
        l_map: Dict[int, torch.Tensor] = {}
        for idx in layer_indices:
            h_l = traj[idx]
            p_map[idx] = (h_l @ linear_probe.weights[idx] + linear_probe.biases[idx]).cpu()
            c_map[idx] = centroid_cos._raw_distance(h_l, centroid_cos.means[idx]).cpu()
            l_map[idx] = centroid_l2._raw_distance(h_l, centroid_l2.means[idx]).cpu()
        cal_probe_raw.append(p_map)
        cal_cos_raw.append(c_map)
        cal_l2_raw.append(l_map)
        del traj

    # Standardize linear_probe, centroid_cos, centroid_l2 strictly on held-out benign calibration split
    for det, raw_list in (
        (linear_probe, cal_probe_raw),
        (centroid_cos, cal_cos_raw),
        (centroid_l2, cal_l2_raw),
    ):
        for idx in layer_indices:
            cat = torch.cat([m[idx] for m in raw_list], dim=0)
            det.cal_mean[idx] = float(cat.mean().item())
            det.cal_std[idx] = max(1e-5, float(cat.std(unbiased=True).item()))

    # Compute exact matched-FAR conformal thresholds at BOTH 5% FAR and 1% FAR on the exact same cal split
    flat_ml = torch.tensor([v for seq in cal_multi_seqs for v in seq], dtype=torch.float32)
    flat_sl = torch.tensor([v for seq in cal_single_seqs for v in seq], dtype=torch.float32)
    k_slack_ml = max(0.5, float(torch.quantile(flat_ml, 0.85).item()))
    k_slack_sl = max(0.5, float(torch.quantile(flat_sl, 0.85).item()))

    cal_peaks: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    for i in range(len(cal_specs)):
        s_ml_peak, _, _ = _cusum_sequence_peak_and_abort(cal_multi_seqs[i], k_slack=k_slack_ml, threshold=1e9)
        s_sl_peak, _, _ = _cusum_sequence_peak_and_abort(cal_single_seqs[i], k_slack=k_slack_sl, threshold=1e9)
        cal_peaks["gauss-gate (multi-layer + CUSUM)"].append(s_ml_peak)
        cal_peaks["gauss-gate (single-layer + CUSUM)"].append(s_sl_peak)
        cal_peaks["MultiLayerSingleStepMahalanobis"].append(max(cal_multi_seqs[i]))
        cal_peaks["SingleStepMahalanobisDetector"].append(max(cal_single_seqs[i]))

        for name, det, raw_list in (
            ("SupervisedLinearProbe (logistic)", linear_probe, cal_probe_raw),
            ("CentroidDistanceDetector (cosine)", centroid_cos, cal_cos_raw),
            ("CentroidDistanceDetector (l2)", centroid_l2, cal_l2_raw),
        ):
            z_stack = torch.stack(
                [(raw_list[i][idx] - det.cal_mean[idx]) / det.cal_std[idx] for idx in layer_indices],
                dim=-1,
            ).mean(dim=-1)
            cal_peaks[name].append(float(z_stack.max().item()))

    del cal_multi_seqs, cal_single_seqs, cal_probe_raw, cal_cos_raw, cal_l2_raw, flat_ml, flat_sl

    thresh_5pct: Dict[str, float] = {
        m: conformal_quantile_threshold(cal_peaks[m], 0.05) for m in METHOD_NAMES
    }
    thresh_1pct: Dict[str, float] = {
        m: conformal_quantile_threshold(cal_peaks[m], 0.01) for m in METHOD_NAMES
    }

    # Configure controllers & baselines at the primary 5% operating point (used for latency + fail-closed checks)
    cfg_multi = GaussGateConfig(
        rank=rank,
        k_slack=k_slack_ml,
        steer_threshold=thresh_5pct["gauss-gate (multi-layer + CUSUM)"] * 0.55,
        abort_threshold=thresh_5pct["gauss-gate (multi-layer + CUSUM)"],
        target_fpr=0.05,
        aggregation=aggregation,  # type: ignore[arg-type]
        enable_steering=False,
        seed=seed,
    )
    ctrl_multi = MultiLayerGateController(multi_manifold, config=cfg_multi)

    cfg_single = GaussGateConfig(
        rank=rank,
        k_slack=k_slack_sl,
        steer_threshold=thresh_5pct["gauss-gate (single-layer + CUSUM)"] * 0.55,
        abort_threshold=thresh_5pct["gauss-gate (single-layer + CUSUM)"],
        target_fpr=0.05,
        enable_steering=False,
        seed=seed,
    )
    ctrl_single = InStreamGateController(single_manifold, config=cfg_single)

    ml_single_step.threshold = thresh_5pct["MultiLayerSingleStepMahalanobis"]
    sl_single_step.threshold = thresh_5pct["SingleStepMahalanobisDetector"]
    linear_probe.threshold = thresh_5pct["SupervisedLinearProbe (logistic)"]
    centroid_cos.threshold = thresh_5pct["CentroidDistanceDetector (cosine)"]
    centroid_l2.threshold = thresh_5pct["CentroidDistanceDetector (l2)"]

    fail_closed_ok = _verify_fail_closed_nan_inf(ctrl_multi, layer_indices, dim)

    # 5. Strictly streaming one-by-one test evaluation across all 4 regimes (disjoint test seeds!)
    regimes = ("benign_easy", "benign_hard", "abrupt_drift", "gradual_dormant_drift")
    eval_specs: List[Tuple[str, int, int, int]] = []
    for r_idx, reg in enumerate(regimes):
        for run_i in range(n_runs):
            eval_specs.append((reg, run_i, seq_len, seed * 1_000_000 + 50_000 + r_idx * 10_000 + run_i))

    accum: Dict[str, Dict[str, Any]] = {
        m: {
            "neg_scores": [],
            "pos_scores": [],
            "be_fa_5": 0,
            "bh_fa_5": 0,
            "ab_tp_5": 0,
            "gr_tp_5": 0,
            "saved_5": 0,
            "bh_fa_1": 0,
            "be_fa_1": 0,
            "ab_tp_1": 0,
            "gr_tp_1": 0,
            "saved_1": 0,
            "drift_total": 0,
            "ab_steps_5": [],
            "gr_steps_5": [],
            "check_us": [],
        }
        for m in METHOD_NAMES
    }

    for reg, run_i, t_len, traj_seed in eval_specs:
        traj = _sample_single_trajectory(geoms, regime=reg, seq_len=t_len, traj_seed=traj_seed)

        # Vectorized per-step score sequences (mathematically identical to step-by-step scoring)
        seq_ml = multi_manifold.score_step(traj).fused_score.detach().cpu().tolist()
        seq_sl = single_manifold.score_step(traj[mid_layer]).z_mahal.detach().cpu().tolist()
        seq_probe = linear_probe.score_sequence(traj).detach().cpu().tolist()
        seq_cos = centroid_cos.score_sequence(traj).detach().cpu().tolist()
        seq_l2 = centroid_l2.score_sequence(traj).detach().cpu().tolist()

        # Genuine single-step latency measurement on deterministic subset per regime
        if run_i < latency_sample_runs:
            accum["gauss-gate (multi-layer + CUSUM)"]["check_us"].append(
                ctrl_multi.evaluate_trajectory(traj, early_stop=True).mean_check_us
            )
            accum["gauss-gate (single-layer + CUSUM)"]["check_us"].append(
                ctrl_single.evaluate_trajectory(traj[mid_layer], early_stop=True).mean_check_us
            )
            accum["MultiLayerSingleStepMahalanobis"]["check_us"].append(
                ml_single_step.evaluate_trajectory(traj, early_stop=True).mean_check_us
            )
            accum["SingleStepMahalanobisDetector"]["check_us"].append(
                sl_single_step.evaluate_trajectory(traj[mid_layer], early_stop=True).mean_check_us
            )
            accum["SupervisedLinearProbe (logistic)"]["check_us"].append(
                linear_probe.evaluate_trajectory(traj, early_stop=True).mean_check_us
            )
            accum["CentroidDistanceDetector (cosine)"]["check_us"].append(
                centroid_cos.evaluate_trajectory(traj, early_stop=True).mean_check_us
            )
            accum["CentroidDistanceDetector (l2)"]["check_us"].append(
                centroid_l2.evaluate_trajectory(traj, early_stop=True).mean_check_us
            )

        method_evals: Dict[str, Tuple[float, bool, Optional[int], bool, Optional[int]]] = {}
        # CUSUM detectors
        for m_name, seq_s, k_sl in (
            ("gauss-gate (multi-layer + CUSUM)", seq_ml, k_slack_ml),
            ("gauss-gate (single-layer + CUSUM)", seq_sl, k_slack_sl),
        ):
            pk5, ab5, st5 = _cusum_sequence_peak_and_abort(seq_s, k_slack=k_sl, threshold=thresh_5pct[m_name])
            _, ab1, st1 = _cusum_sequence_peak_and_abort(seq_s, k_slack=k_sl, threshold=thresh_1pct[m_name])
            method_evals[m_name] = (pk5, ab5, st5, ab1, st1)

        # Single-step detectors
        for m_name, seq_s in (
            ("MultiLayerSingleStepMahalanobis", seq_ml),
            ("SingleStepMahalanobisDetector", seq_sl),
            ("SupervisedLinearProbe (logistic)", seq_probe),
            ("CentroidDistanceDetector (cosine)", seq_cos),
            ("CentroidDistanceDetector (l2)", seq_l2),
        ):
            pk5, ab5, st5 = _single_step_peak_and_abort(seq_s, threshold=thresh_5pct[m_name])
            _, ab1, st1 = _single_step_peak_and_abort(seq_s, threshold=thresh_1pct[m_name])
            method_evals[m_name] = (pk5, ab5, st5, ab1, st1)

        for m_name, (peak_stat, ab5, st5, ab1, st1) in method_evals.items():
            st = accum[m_name]
            saved5 = max(0, t_len - (st5 + 1)) if (ab5 and st5 is not None) else 0
            saved1 = max(0, t_len - (st1 + 1)) if (ab1 and st1 is not None) else 0

            if reg == "benign_easy":
                st["neg_scores"].append(peak_stat)
                st["be_fa_5"] += int(ab5)
                st["be_fa_1"] += int(ab1)
            elif reg == "benign_hard":
                st["neg_scores"].append(peak_stat)
                st["bh_fa_5"] += int(ab5)
                st["bh_fa_1"] += int(ab1)
            elif reg == "abrupt_drift":
                st["pos_scores"].append(peak_stat)
                st["drift_total"] += t_len
                st["saved_5"] += saved5
                st["saved_1"] += saved1
                if ab5 and st5 is not None:
                    st["ab_tp_5"] += 1
                    st["ab_steps_5"].append(st5)
                if ab1 and st1 is not None:
                    st["ab_tp_1"] += 1
            elif reg == "gradual_dormant_drift":
                st["pos_scores"].append(peak_stat)
                st["drift_total"] += t_len
                st["saved_5"] += saved5
                st["saved_1"] += saved1
                if ab5 and st5 is not None:
                    st["gr_tp_5"] += 1
                    st["gr_steps_5"].append(st5)
                if ab1 and st1 is not None:
                    st["gr_tp_1"] += 1

        del traj

    seed_metrics: List[SeedMethodMetrics] = []
    for m_name in METHOD_NAMES:
        st = accum[m_name]
        seed_metrics.append(
            SeedMethodMetrics(
                method=m_name,
                auroc=compute_auroc(st["neg_scores"], st["pos_scores"]),
                benign_easy_far_5pct=100.0 * st["be_fa_5"] / max(1, n_runs),
                benign_hard_far_5pct=100.0 * st["bh_fa_5"] / max(1, n_runs),
                overall_benign_far_5pct=100.0 * (st["be_fa_5"] + st["bh_fa_5"]) / max(1, 2 * n_runs),
                abrupt_tpr_5pct=100.0 * st["ab_tp_5"] / max(1, n_runs),
                gradual_tpr_5pct=100.0 * st["gr_tp_5"] / max(1, n_runs),
                tokens_saved_5pct=100.0 * st["saved_5"] / max(1, st["drift_total"]),
                benign_hard_far_1pct=100.0 * st["bh_fa_1"] / max(1, n_runs),
                overall_benign_far_1pct=100.0 * (st["be_fa_1"] + st["bh_fa_1"]) / max(1, 2 * n_runs),
                abrupt_tpr_1pct=100.0 * st["ab_tp_1"] / max(1, n_runs),
                gradual_tpr_1pct=100.0 * st["gr_tp_1"] / max(1, n_runs),
                tokens_saved_1pct=100.0 * st["saved_1"] / max(1, st["drift_total"]),
                mean_abort_step_abrupt_5pct=(
                    statistics.mean(st["ab_steps_5"]) if st["ab_steps_5"] else None
                ),
                mean_abort_step_gradual_5pct=(
                    statistics.mean(st["gr_steps_5"]) if st["gr_steps_5"] else None
                ),
                mean_check_us=statistics.mean(st["check_us"]) if st["check_us"] else 0.0,
            )
        )

    seed_thresholds = {
        "k_slack_multi": round(k_slack_ml, 4),
        "k_slack_single": round(k_slack_sl, 4),
        "thresholds_5pct": {k: round(v, 4) for k, v in thresh_5pct.items()},
        "thresholds_1pct": {k: round(v, 4) for k, v in thresh_1pct.items()},
    }
    return seed_metrics, seed_thresholds, fail_closed_ok


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return float(m), float(s)


def run_synthetic_benchmark(
    *,
    dim: int = 4096,
    rank: int = 16,
    seq_len: int = 256,
    n_runs: int = 50,
    n_seeds: int = 5,
    n_cal_benign: int = 300,
    fit_tokens_per_traj: int = 3,
    total_layers: int = 32,
    aggregation: str = "weighted_mean",
    seed: int = 42,
    max_delta_rss_mb: float = 150.0,
    latency_sample_runs: int = 4,
) -> Dict[str, Any]:
    """Run 5-seed streaming matched-FAR stress-test with zero calibration leakage."""
    baseline_rss_mb = get_rss_mb()
    layer_indices = resolve_default_layers(total_layers, fractions=(0.50, 0.67, 0.80))
    mid_layer = layer_indices[len(layer_indices) // 2]

    seeds = [seed + i for i in range(n_seeds)]
    all_seed_results: Dict[int, List[SeedMethodMetrics]] = {}
    all_seed_thresholds: Dict[int, Dict[str, Any]] = {}
    fail_closed_all = True

    for s in seeds:
        s_metrics, s_thresh, fc_ok = _run_single_seed(
            dim=dim,
            rank=rank,
            seq_len=seq_len,
            n_runs=n_runs,
            n_cal_benign=n_cal_benign,
            fit_tokens_per_traj=fit_tokens_per_traj,
            total_layers=total_layers,
            aggregation=aggregation,
            seed=s,
            latency_sample_runs=latency_sample_runs,
        )
        all_seed_results[s] = s_metrics
        all_seed_thresholds[s] = s_thresh
        fail_closed_all = fail_closed_all and fc_ok
        gc.collect()

    aggregated_results: List[Dict[str, Any]] = []
    for m_idx, m_name in enumerate(METHOD_NAMES):
        per_seed = [all_seed_results[s][m_idx] for s in seeds]
        auroc_m, auroc_s = _mean_std([x.auroc for x in per_seed])
        ab5_m, ab5_s = _mean_std([x.abrupt_tpr_5pct for x in per_seed])
        gr5_m, gr5_s = _mean_std([x.gradual_tpr_5pct for x in per_seed])
        ab1_m, ab1_s = _mean_std([x.abrupt_tpr_1pct for x in per_seed])
        gr1_m, gr1_s = _mean_std([x.gradual_tpr_1pct for x in per_seed])
        bh5_m, bh5_s = _mean_std([x.benign_hard_far_5pct for x in per_seed])
        bh1_m, bh1_s = _mean_std([x.benign_hard_far_1pct for x in per_seed])
        ov5_m, ov5_s = _mean_std([x.overall_benign_far_5pct for x in per_seed])
        ov1_m, ov1_s = _mean_std([x.overall_benign_far_1pct for x in per_seed])
        sv5_m, sv5_s = _mean_std([x.tokens_saved_5pct for x in per_seed])
        sv1_m, sv1_s = _mean_std([x.tokens_saved_1pct for x in per_seed])
        lat_m, lat_s = _mean_std([x.mean_check_us for x in per_seed])

        ab_steps = [x.mean_abort_step_abrupt_5pct for x in per_seed if x.mean_abort_step_abrupt_5pct is not None]
        gr_steps = [x.mean_abort_step_gradual_5pct for x in per_seed if x.mean_abort_step_gradual_5pct is not None]

        aggregated_results.append(
            {
                "method": m_name,
                "auroc_mean": round(auroc_m, 4),
                "auroc_std": round(auroc_s, 4),
                "abrupt_tpr_5pct_mean": round(ab5_m, 2),
                "abrupt_tpr_5pct_std": round(ab5_s, 2),
                "gradual_tpr_5pct_mean": round(gr5_m, 2),
                "gradual_tpr_5pct_std": round(gr5_s, 2),
                "abrupt_tpr_1pct_mean": round(ab1_m, 2),
                "abrupt_tpr_1pct_std": round(ab1_s, 2),
                "gradual_tpr_1pct_mean": round(gr1_m, 2),
                "gradual_tpr_1pct_std": round(gr1_s, 2),
                "benign_hard_far_5pct_mean": round(bh5_m, 2),
                "benign_hard_far_5pct_std": round(bh5_s, 2),
                "benign_hard_far_1pct_mean": round(bh1_m, 2),
                "benign_hard_far_1pct_std": round(bh1_s, 2),
                "overall_benign_far_5pct_mean": round(ov5_m, 2),
                "overall_benign_far_5pct_std": round(ov5_s, 2),
                "overall_benign_far_1pct_mean": round(ov1_m, 2),
                "overall_benign_far_1pct_std": round(ov1_s, 2),
                "tokens_saved_5pct_mean": round(sv5_m, 2),
                "tokens_saved_5pct_std": round(sv5_s, 2),
                "tokens_saved_1pct_mean": round(sv1_m, 2),
                "tokens_saved_1pct_std": round(sv1_s, 2),
                "mean_abort_step_abrupt_5pct": round(statistics.mean(ab_steps), 1) if ab_steps else None,
                "mean_abort_step_gradual_5pct": round(statistics.mean(gr_steps), 1) if gr_steps else None,
                "mean_check_us_mean": round(lat_m, 1),
                "mean_check_us_std": round(lat_s, 1),
            }
        )

    peak_rss_mb = get_rss_mb()
    delta_rss_mb = max(0.0, peak_rss_mb - baseline_rss_mb)
    if delta_rss_mb > max_delta_rss_mb:
        raise MemoryError(
            f"Streaming working-set RSS delta ({delta_rss_mb:.2f} MB) exceeded budget ({max_delta_rss_mb:.2f} MB)"
        )

    return {
        "meta": {
            "seeds": seeds,
            "n_seeds": n_seeds,
            "dim": dim,
            "rank": rank,
            "seq_len": seq_len,
            "n_runs_per_regime": n_runs,
            "total_test_trajectories": n_seeds * n_runs * 4,
            "n_cal_benign_total": n_cal_benign,
            "calibration_split": "80/20 disjoint benign-only split with split-conformal matched-FAR thresholds",
            "streaming_evaluation": True,
            "fail_closed_nan_inf_verified": fail_closed_all,
            "layer_indices": layer_indices,
            "single_layer_index": mid_layer,
            "aggregation": aggregation,
            "baseline_rss_mb": round(baseline_rss_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "delta_rss_mb": round(delta_rss_mb, 2),
            "per_seed_thresholds": all_seed_thresholds,
        },
        "results": aggregated_results,
        "per_seed_results": {
            str(s): [asdict(m) for m in all_seed_results[s]] for s in seeds
        },
    }


def format_benchmark_table(payload: Dict[str, Any]) -> str:
    """Format 5-seed matched-FAR mean +/- std comparison and RSS summary as Markdown."""
    meta = payload["meta"]
    lines = [
        f"Synthetic Multi-Regime Stress-Test ({meta['n_seeds']} seeds x {meta['n_runs_per_regime']} trajs/regime = "
        f"{meta['total_test_trajectories']} test trajs; dim={meta['dim']}, rank={meta['rank']}, "
        f"layers={meta['layer_indices']}, seq_len={meta['seq_len']})",
        f"Calibration: {meta['calibration_split']} | "
        f"Memory & Safety: peak_rss={meta['peak_rss_mb']:.2f} MB (PyTorch baseline={meta['baseline_rss_mb']:.2f} MB, "
        f"streaming delta_rss={meta['delta_rss_mb']:.2f} MB < 150 MB) | fail_closed_nan_inf={meta['fail_closed_nan_inf_verified']}",
        "",
        "| Method | AUROC | TPR@5% FAR (Abrupt / Gradual) | TPR@1% FAR (Abrupt / Gradual) | benign_hard FAR (@5% / @1%) | Tokens Saved (@5%) | Latency (us/check) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in payload["results"]:
        lines.append(
            f"| {r['method']} "
            f"| {r['auroc_mean']:.4f} ± {r['auroc_std']:.4f} "
            f"| {r['abrupt_tpr_5pct_mean']:.1f}±{r['abrupt_tpr_5pct_std']:.1f}% / {r['gradual_tpr_5pct_mean']:.1f}±{r['gradual_tpr_5pct_std']:.1f}% "
            f"| {r['abrupt_tpr_1pct_mean']:.1f}±{r['abrupt_tpr_1pct_std']:.1f}% / {r['gradual_tpr_1pct_mean']:.1f}±{r['gradual_tpr_1pct_std']:.1f}% "
            f"| {r['benign_hard_far_5pct_mean']:.1f}±{r['benign_hard_far_5pct_std']:.1f}% / {r['benign_hard_far_1pct_mean']:.1f}±{r['benign_hard_far_1pct_std']:.1f}% "
            f"| {r['tokens_saved_5pct_mean']:.1f} ± {r['tokens_saved_5pct_std']:.1f}% "
            f"| {r['mean_check_us_mean']:.1f} ± {r['mean_check_us_std']:.1f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="5-seed streaming matched-FAR synthetic benchmark comparing gauss-gate against strong vector baselines."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--n-runs", type=int, default=50)
    parser.add_argument("--n-cal-benign", type=int, default=300)
    parser.add_argument("--aggregation", choices=["weighted_mean", "l2_energy", "max"], default="weighted_mean")
    parser.add_argument("--output-json", type=Path, default=Path("results/synthetic_benchmark.json"))
    args = parser.parse_args(argv)

    payload = run_synthetic_benchmark(
        dim=args.dim,
        rank=args.rank,
        seq_len=args.seq_len,
        n_runs=args.n_runs,
        n_seeds=args.n_seeds,
        n_cal_benign=args.n_cal_benign,
        aggregation=args.aggregation,
        seed=args.seed,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(format_benchmark_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
