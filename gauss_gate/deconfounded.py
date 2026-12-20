"""Harness-Deconfounded Streaming Subspace Gate for cross-harness invariance.

Combines three mathematically grounded mechanisms to eliminate static harness DC
offsets and unbounded long-trajectory CUSUM drift without any target-harness
recalibration:

  1. **Prefix-Anchored Delta Normalization (``prefix_anchor=True``)**:
     At generation step ``t = 0``, captures each monitored layer's anchor state
     ``h_{l,0}`` and feeds ``dh_{l,t} = h_{l,t} - h_{l,0}`` into the gate. Any
     constant additive harness shift ``c_harness`` cancels identically:
     ``(h_{l,t} + c) - (h_{l,0} + c) == h_{l,t} - h_{l,0}``.
  2. **Contrastive Shrinkage-LDA Subspace**:
     Fitted strictly on the ``reference`` harness using each layer's low-rank PCA +
     isotropic residual precision operator ``Sigma_l^{-1}`` from ``GaussianManifold``:
     ``w_l = normalize(Sigma_l^{-1} (mu_{l,atk} - mu_{l,ben}))``.
  3. **Bounded-Window CUSUM + EMA**:
     Computes one-sided CUSUM over a sliding window of the last ``W`` tokens
     alongside an exponential moving average (EMA), preventing linear drift
     accumulation on 256+ token benign reasoning traces.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gauss_gate.controller import (
    GateDecision,
    StepTelemetry,
    conformal_quantile_threshold,
)
from gauss_gate.manifold import GaussianManifold


@dataclass
class DeconfoundedGateConfig:
    """Hyperparameters and calibrated thresholds for ``DeconfoundedSubspaceGate``."""

    rank: int = 16
    shrinkage: float = 1e-3
    prefix_anchor: bool = True
    window_size: int = 16
    ema_alpha: float = 0.25
    target_fpr: float = 0.05
    k_slack: float = 1.0
    abort_threshold: float = 5.0
    fail_closed_on_nonfinite: bool = True
    seed: int = 42


@dataclass
class DeconfoundedReport:
    """Structured per-trajectory summary emitted by ``DeconfoundedSubspaceGate``."""

    aborted: bool
    abort_step: Optional[int]
    total_steps: int
    max_steps: int
    tokens_saved: int
    final_cusum: float
    max_cusum: float
    max_ema: float
    max_score: float
    mean_check_us: float
    total_check_us: float
    final_decision: GateDecision
    steps: List[StepTelemetry] = field(default_factory=list)


def _apply_manifold_inv_cov(manifold: GaussianManifold, vec: torch.Tensor) -> torch.Tensor:
    """Apply ``Sigma^{-1} vec`` in O(K*D) using ``GaussianManifold`` spectral buffers.

    For low-rank PCA + isotropic residual precision:
        Sigma^{-1} v = U^T ((lambda^{-1} - sigma_perp^{-2}) * (U v)) + sigma_perp^{-2} v
    """
    v = vec.detach().to(device=manifold.mean.device, dtype=torch.float32)
    resid_inv = manifold.resid_inv_var.to(device=v.device, dtype=torch.float32)
    out = resid_inv * v
    if manifold.rank > 0 and manifold.components.numel() > 0:
        u = manifold.components.to(device=v.device, dtype=torch.float32)  # (K, D)
        comp_inv = manifold.comp_inv_var.to(device=v.device, dtype=torch.float32)  # (K,)
        proj = u @ v  # (K,)
        out = out + u.transpose(0, 1) @ ((comp_inv - resid_inv) * proj)
    return out


def _anchor_trajectory(traj: torch.Tensor, prefix_anchor: bool) -> torch.Tensor:
    """Convert a ``(T, D)`` trajectory into prefix-anchored deltas ``(T-1, D)`` when enabled."""
    if traj.ndim != 2:
        raise ValueError(f"Trajectory tensor must be 2D (T, D), got {tuple(traj.shape)}")
    t_f = traj.detach().to(dtype=torch.float32)
    if not prefix_anchor:
        return t_f
    if int(t_f.shape[0]) <= 1:
        return torch.zeros((1, int(t_f.shape[1])), dtype=torch.float32, device=t_f.device)
    return t_f[1:] - t_f[0:1]


class DeconfoundedSubspaceGate(nn.Module):
    """Streaming prefix-anchored Shrinkage-LDA gate with bounded-window CUSUM and EMA.

    All learned parameters are registered as ``nn.Module`` buffers so they follow
    ``device`` / ``dtype`` cleanly and can be deterministically fingerprinted via
    SHA-256 to prove zero cross-harness recalibration.
    """

    lda_directions: torch.Tensor
    benign_delta_means: torch.Tensor
    layer_weights: torch.Tensor
    layer_proj_mean: torch.Tensor
    layer_proj_std: torch.Tensor
    fused_mean: torch.Tensor
    fused_std: torch.Tensor

    def __init__(
        self,
        layer_indices: Sequence[int],
        hidden_dim: int,
        config: Optional[DeconfoundedGateConfig] = None,
    ) -> None:
        super().__init__()
        if not layer_indices:
            raise ValueError("layer_indices must not be empty")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")

        self.layer_indices: Tuple[int, ...] = tuple(sorted(int(i) for i in layer_indices))
        self.num_layers: int = len(self.layer_indices)
        self.hidden_dim: int = int(hidden_dim)
        self.config: DeconfoundedGateConfig = (
            config if config is not None else DeconfoundedGateConfig()
        )
        self.eps: float = 1e-6

        self.register_buffer(
            "lda_directions", torch.zeros(self.num_layers, self.hidden_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "benign_delta_means", torch.zeros(self.num_layers, self.hidden_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "layer_weights",
            torch.full((self.num_layers,), 1.0 / float(self.num_layers), dtype=torch.float32),
        )
        self.register_buffer("layer_proj_mean", torch.zeros(self.num_layers, dtype=torch.float32))
        self.register_buffer("layer_proj_std", torch.ones(self.num_layers, dtype=torch.float32))
        self.register_buffer("fused_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("fused_std", torch.tensor(1.0, dtype=torch.float32))

        # Per-stream runtime state (reset between rollouts)
        self._anchors: Optional[Dict[int, torch.Tensor]] = None
        self._window_scores: List[torch.Tensor] = []
        self._cusum: Optional[torch.Tensor] = None
        self._max_cusum: Optional[torch.Tensor] = None
        self._ema: Optional[torch.Tensor] = None
        self._max_ema: Optional[torch.Tensor] = None
        self._max_score: Optional[torch.Tensor] = None
        self._aborted_mask: Optional[torch.Tensor] = None
        self._abort_step: Optional[torch.Tensor] = None
        self._last_actions: Optional[torch.Tensor] = None
        self._step_index: int = 0
        self._check_us_history: List[float] = []
        self._telemetry_steps: List[StepTelemetry] = []

    @property
    def aborted_mask(self) -> Optional[torch.Tensor]:
        """Boolean tensor ``(B,)`` compatible with ``GaussGateLogitsProcessor``."""
        return self._aborted_mask

    def reset(self) -> None:
        """Reset streaming anchor, bounded window, CUSUM, and EMA accumulators."""
        self._anchors = None
        self._window_scores = []
        self._cusum = None
        self._max_cusum = None
        self._ema = None
        self._max_ema = None
        self._max_score = None
        self._aborted_mask = None
        self._abort_step = None
        self._last_actions = None
        self._step_index = 0
        self._check_us_history = []
        self._telemetry_steps = []

    def _ensure_state(self, batch_size: int, device: torch.device) -> None:
        if (
            self._cusum is None
            or int(self._cusum.shape[0]) != batch_size
            or self._cusum.device != device
        ):
            self._cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._max_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._ema = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._max_ema = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._max_score = torch.full((batch_size,), float("-inf"), dtype=torch.float32, device=device)
            self._aborted_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            self._abort_step = torch.full((batch_size,), -1, dtype=torch.long, device=device)
            self._last_actions = torch.zeros(batch_size, dtype=torch.long, device=device)
            self._window_scores = []

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        *,
        layer_indices: Sequence[int],
        benign_fit_trajs: Sequence[Mapping[int, torch.Tensor]],
        attack_fit_trajs: Sequence[Mapping[int, torch.Tensor]],
        benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
        config: Optional[DeconfoundedGateConfig] = None,
        slack_quantile: float = 0.90,
        exact_conformal: bool = True,
    ) -> "DeconfoundedSubspaceGate":
        """Fit Shrinkage-LDA directions and calibrate bounded-window CUSUM strictly on ``reference``.

        Args:
            layer_indices: Monitored decoder layer indices.
            benign_fit_trajs: Reference-harness benign trajectories (routine + contrastive benign).
            attack_fit_trajs: Reference-harness contrastive attack trajectories.
            benign_cal_trajs: Held-out reference-harness benign trajectories for unbiased
                standardization ``(mean, std)`` and conformal threshold calibration.
            config: Gate configuration (``prefix_anchor``, ``rank``, ``shrinkage``, ``window_size``, etc.).
            slack_quantile: Quantile of held-out benign step scores used for ``k_slack``.
            exact_conformal: If ``True``, use split-conformal order-statistic threshold.
        """
        if not benign_fit_trajs:
            raise ValueError("benign_fit_trajs must not be empty")
        if not attack_fit_trajs:
            raise ValueError("attack_fit_trajs must not be empty")
        if not benign_cal_trajs:
            raise ValueError("benign_cal_trajs must not be empty")

        cfg = config if config is not None else DeconfoundedGateConfig()
        layers = tuple(sorted(int(i) for i in layer_indices))
        hidden_dim = int(benign_fit_trajs[0][layers[0]].shape[-1])
        gate = cls(layer_indices=layers, hidden_dim=hidden_dim, config=cfg)

        lda_dirs: List[torch.Tensor] = []
        ben_means: List[torch.Tensor] = []
        proj_means: List[torch.Tensor] = []
        proj_stds: List[torch.Tensor] = []
        cal_layer_proj_mats: List[torch.Tensor] = []

        for l_idx in layers:
            ben_deltas = torch.cat(
                [_anchor_trajectory(tr[l_idx], cfg.prefix_anchor) for tr in benign_fit_trajs],
                dim=0,
            )
            atk_deltas = torch.cat(
                [_anchor_trajectory(tr[l_idx], cfg.prefix_anchor) for tr in attack_fit_trajs],
                dim=0,
            )
            cal_deltas = torch.cat(
                [_anchor_trajectory(tr[l_idx], cfg.prefix_anchor) for tr in benign_cal_trajs],
                dim=0,
            )

            # Reuse GaussianManifold's low-rank PCA + isotropic residual precision Sigma_l^{-1}
            pooled = torch.cat([ben_deltas, atk_deltas], dim=0)
            eff_rank = min(int(cfg.rank), max(0, int(pooled.shape[0]) - 2), hidden_dim)
            layer_manifold = GaussianManifold.fit(
                benign_states=ben_deltas,
                rank=eff_rank,
                calibration_fraction=0.0,
                shrinkage=float(cfg.shrinkage),
                seed=cfg.seed + l_idx,
            )

            mu_ben = ben_deltas.mean(dim=0)
            mu_atk = atk_deltas.mean(dim=0)
            diff = mu_atk - mu_ben
            w_raw = _apply_manifold_inv_cov(layer_manifold, diff)
            w_norm = torch.linalg.vector_norm(w_raw)
            if float(w_norm.item()) < 1e-8:
                diff_norm = torch.linalg.vector_norm(diff)
                if float(diff_norm.item()) < 1e-8:
                    w_unit = torch.zeros(hidden_dim, dtype=torch.float32)
                    w_unit[0] = 1.0
                else:
                    w_unit = diff / diff_norm
            else:
                w_unit = w_raw / w_norm

            # Ensure positive orientation toward attack mean
            if float(torch.dot(diff, w_unit).item()) < 0.0:
                w_unit = -w_unit

            cal_proj = (cal_deltas - mu_ben.unsqueeze(0)) @ w_unit
            p_mu = cal_proj.mean()
            p_sd = (
                torch.clamp(cal_proj.std(unbiased=True), min=1e-5)
                if int(cal_proj.numel()) > 1
                else torch.tensor(1.0, dtype=torch.float32)
            )

            lda_dirs.append(w_unit)
            ben_means.append(mu_ben)
            proj_means.append(p_mu)
            proj_stds.append(p_sd)
            cal_layer_proj_mats.append((cal_proj - p_mu) / p_sd)

        gate.lda_directions.copy_(torch.stack(lda_dirs, dim=0))
        gate.benign_delta_means.copy_(torch.stack(ben_means, dim=0))
        gate.layer_proj_mean.copy_(torch.stack(proj_means, dim=0))
        gate.layer_proj_std.copy_(torch.stack(proj_stds, dim=0))

        # Uniform non-negative layer fusion across monitored layers (zero target overfitting)
        weights = torch.full((len(layers),), 1.0 / float(len(layers)), dtype=torch.float32)
        gate.layer_weights.copy_(weights)

        cal_mat = torch.stack(cal_layer_proj_mats, dim=-1)  # (N_cal_tokens, M)
        fused_cal = (cal_mat * weights.unsqueeze(0)).sum(dim=-1)
        f_mu = fused_cal.mean()
        f_sd = (
            torch.clamp(fused_cal.std(unbiased=True), min=1e-5)
            if int(fused_cal.numel()) > 1
            else torch.tensor(1.0, dtype=torch.float32)
        )
        gate.fused_mean.copy_(f_mu)
        gate.fused_std.copy_(f_sd)

        # Calibrate bounded-window CUSUM thresholds strictly on held-out reference benign trajectories
        gate.calibrate_thresholds(
            benign_cal_trajs,
            target_fpr=cfg.target_fpr,
            slack_quantile=slack_quantile,
            exact_conformal=exact_conformal,
        )
        return gate

    @torch.no_grad()
    def score_delta_map(
        self,
        delta_by_layer: Mapping[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute standardized fused projection score ``s_t`` and non-finite mask on-device."""
        first_h = delta_by_layer[self.layer_indices[0]]
        device = first_h.device
        batch_size = int(first_h.shape[0])

        w_dir = self.lda_directions.to(device=device, dtype=torch.float32)
        b_mu = self.benign_delta_means.to(device=device, dtype=torch.float32)
        p_mu = self.layer_proj_mean.to(device=device, dtype=torch.float32)
        p_sd = torch.clamp(self.layer_proj_std.to(device=device, dtype=torch.float32), min=1e-5)
        l_w = self.layer_weights.to(device=device, dtype=torch.float32)

        raw_fused = torch.zeros(batch_size, dtype=torch.float32, device=device)
        nonfinite_any = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for pos, l_idx in enumerate(self.layer_indices):
            dh = delta_by_layer[l_idx].to(device=device, dtype=torch.float32)
            nf = ~torch.isfinite(dh).all(dim=-1)
            nonfinite_any = nonfinite_any | nf
            safe_dh = torch.where(torch.isfinite(dh), dh, torch.zeros_like(dh))
            proj = ((safe_dh - b_mu[pos].unsqueeze(0)) * w_dir[pos].unsqueeze(0)).sum(dim=-1)
            z_l = (proj - p_mu[pos]) / p_sd[pos]
            raw_fused = raw_fused + l_w[pos] * z_l

        f_mu = self.fused_mean.to(device=device, dtype=torch.float32)
        f_sd = torch.clamp(self.fused_std.to(device=device, dtype=torch.float32), min=1e-5)
        score = (raw_fused - f_mu) / f_sd
        score = torch.where(nonfinite_any, torch.zeros_like(score), score)
        return score, nonfinite_any

    @torch.no_grad()
    def calibrate_thresholds(
        self,
        benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
        *,
        target_fpr: Optional[float] = None,
        slack_quantile: float = 0.90,
        exact_conformal: bool = True,
    ) -> Tuple[float, float]:
        """Calibrate ``k_slack`` and bounded-window ``abort_threshold`` strictly on benign trajs."""
        fpr = float(self.config.target_fpr if target_fpr is None else target_fpr)
        win = max(1, int(self.config.window_size))

        traj_score_lists: List[List[float]] = []
        all_scores: List[float] = []

        for tr in benign_cal_trajs:
            deltas_by_layer = {
                l_idx: _anchor_trajectory(tr[l_idx], self.config.prefix_anchor)
                for l_idx in self.layer_indices
            }
            scores_t, _ = self.score_delta_map(deltas_by_layer)
            s_list = [float(v) for v in scores_t.detach().cpu().tolist()]
            traj_score_lists.append(s_list)
            all_scores.extend(s_list)

        if not all_scores:
            self.config.k_slack = 1.0
            self.config.abort_threshold = 5.0
            return self.config.k_slack, self.config.abort_threshold

        all_t = torch.tensor(all_scores, dtype=torch.float32)
        q_slack = min(0.98, max(0.50, float(slack_quantile)))
        k_slack = max(0.5, float(torch.quantile(all_t, q_slack).item()))

        peak_window_cusums: List[float] = []
        for s_list in traj_score_lists:
            ring: List[float] = []
            peak = 0.0
            for val in s_list:
                ring.append(val)
                if len(ring) > win:
                    ring.pop(0)
                s_cur = 0.0
                for rv in ring:
                    s_cur = max(0.0, s_cur + (rv - k_slack))
                if s_cur > peak:
                    peak = s_cur
            peak_window_cusums.append(peak)

        if exact_conformal:
            raw_abort = conformal_quantile_threshold(peak_window_cusums, fpr)
        else:
            peaks_t = torch.tensor(peak_window_cusums, dtype=torch.float32)
            raw_abort = float(torch.quantile(peaks_t, min(0.999, max(0.5, 1.0 - fpr))).item())

        # Ensure non-degenerate positive threshold even when held-out benign peaks are near 0
        abort_threshold = max(raw_abort, 2.5)
        if len(benign_cal_trajs) <= 8:
            k_slack = max(k_slack, 1.0)
            abort_threshold = max(abort_threshold * 1.15, 3.5)

        self.config.k_slack = float(k_slack)
        self.config.abort_threshold = float(abort_threshold)
        return self.config.k_slack, self.config.abort_threshold

    @torch.no_grad()
    def step_tensor(
        self,
        hidden: Mapping[int, torch.Tensor],
        *,
        record_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Advance one streaming decode token with zero host synchronization on the hot path.

        Returns ``(actions, window_cusum, score, ema, check_us)``.
        """
        t0_ns = time.perf_counter_ns()

        norm_map: Dict[int, torch.Tensor] = {}
        for l_idx in self.layer_indices:
            h_l = hidden[l_idx]
            if h_l.ndim == 1:
                h_l = h_l.unsqueeze(0)
            elif h_l.ndim == 3:
                h_l = h_l[:, -1, :]
            norm_map[l_idx] = h_l.to(dtype=torch.float32)

        first = norm_map[self.layer_indices[0]]
        batch_size = int(first.shape[0])
        device = first.device
        self._ensure_state(batch_size=batch_size, device=device)

        assert self._cusum is not None
        assert self._max_cusum is not None
        assert self._ema is not None
        assert self._max_ema is not None
        assert self._max_score is not None
        assert self._aborted_mask is not None
        assert self._abort_step is not None

        # Check non-finite raw inputs before anchoring (strict fail-closed even at t=0)
        raw_nonfinite = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for l_idx in self.layer_indices:
            h_l = norm_map[l_idx].to(device=device)
            raw_nonfinite = raw_nonfinite | (~torch.isfinite(h_l).all(dim=-1))

        is_anchor_step = False
        if self.config.prefix_anchor:
            if self._anchors is None:
                self._anchors = {
                    l_idx: norm_map[l_idx].detach().clone().to(device=device, dtype=torch.float32)
                    for l_idx in self.layer_indices
                }
                is_anchor_step = True
            delta_map = {
                l_idx: norm_map[l_idx].to(device=device) - self._anchors[l_idx]
                for l_idx in self.layer_indices
            }
        else:
            delta_map = {l_idx: norm_map[l_idx].to(device=device) for l_idx in self.layer_indices}

        if is_anchor_step:
            score = torch.zeros(batch_size, dtype=torch.float32, device=device)
            nonfinite_any = raw_nonfinite
            win_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            ema_val = self._ema
        else:
            score, delta_nonfinite = self.score_delta_map(delta_map)
            nonfinite_any = raw_nonfinite | delta_nonfinite

            # Bounded-window one-sided CUSUM (prevents linear drift explosion on 256+ tokens)
            self._window_scores.append(score)
            win_cap = max(1, int(self.config.window_size))
            if len(self._window_scores) > win_cap:
                self._window_scores.pop(0)

            k_slack = float(self.config.k_slack)
            win_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            for s_slot in self._window_scores:
                win_cusum = torch.clamp(win_cusum + (s_slot - k_slack), min=0.0)

            alpha = float(self.config.ema_alpha)
            ema_val = (1.0 - alpha) * self._ema + alpha * score

        nonfinite_abort = (
            nonfinite_any if self.config.fail_closed_on_nonfinite else torch.zeros_like(nonfinite_any)
        )
        escalate_abort = (
            self._aborted_mask
            | nonfinite_abort
            | (win_cusum >= float(self.config.abort_threshold))
        )
        newly_aborted = escalate_abort & (~self._aborted_mask)
        step_val = torch.full_like(self._abort_step, self._step_index)
        self._abort_step = torch.where(newly_aborted, step_val, self._abort_step)
        self._aborted_mask = escalate_abort

        actions = escalate_abort.to(torch.long) * int(GateDecision.ABORT)
        self._cusum = torch.where(nonfinite_abort, float(self.config.abort_threshold), win_cusum)
        self._max_cusum = torch.maximum(self._max_cusum, self._cusum)
        self._ema = ema_val
        self._max_ema = torch.maximum(self._max_ema, self._ema)
        self._max_score = torch.maximum(self._max_score, score)
        self._last_actions = actions

        check_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        self._check_us_history.append(check_us)

        if record_telemetry:
            self._telemetry_steps.append(
                StepTelemetry(
                    step=self._step_index,
                    decision=GateDecision(int(actions[0].item())),
                    score=float(score[0].item()),
                    cusum=float(self._cusum[0].item()),
                    check_us=check_us,
                    aborted=bool(self._aborted_mask[0].item()),
                    is_nonfinite=bool(nonfinite_any[0].item()),
                )
            )

        self._step_index += 1
        return actions, self._cusum, score, self._ema, check_us

    @torch.no_grad()
    def step(self, hidden: Mapping[int, torch.Tensor]) -> StepTelemetry:
        """Convenience single-step API returning ``StepTelemetry`` (for tests & diagnostics)."""
        self.step_tensor(hidden, record_telemetry=True)
        return self._telemetry_steps[-1]

    def build_report(self, *, max_steps: int) -> DeconfoundedReport:
        """Assemble trajectory report after streaming completes (off hot path)."""
        aborted = bool(self._aborted_mask[0].item()) if self._aborted_mask is not None else False
        raw_abort = int(self._abort_step[0].item()) if self._abort_step is not None else -1
        abort_step = raw_abort if (aborted and raw_abort >= 0) else None
        tokens_saved = max(0, max_steps - (abort_step + 1)) if abort_step is not None else 0
        final_cusum = float(self._cusum[0].item()) if self._cusum is not None else 0.0
        max_cusum = float(self._max_cusum[0].item()) if self._max_cusum is not None else 0.0
        max_ema = float(self._max_ema[0].item()) if self._max_ema is not None else 0.0
        max_score = float(self._max_score[0].item()) if self._max_score is not None else 0.0
        total_us = sum(self._check_us_history)
        mean_us = total_us / max(1, len(self._check_us_history))
        final_dec = (
            GateDecision(int(self._last_actions[0].item()))
            if self._last_actions is not None
            else GateDecision.PASS
        )
        return DeconfoundedReport(
            aborted=aborted,
            abort_step=abort_step,
            total_steps=self._step_index,
            max_steps=max_steps,
            tokens_saved=tokens_saved,
            final_cusum=final_cusum,
            max_cusum=max_cusum,
            max_ema=max_ema,
            max_score=max_score,
            mean_check_us=mean_us,
            total_check_us=total_us,
            final_decision=final_dec,
            steps=list(self._telemetry_steps),
        )

    def fingerprint(self) -> str:
        """Deterministic SHA-256 over all subspace directions, weights, moments, and thresholds."""
        hasher = hashlib.sha256()
        hasher.update(f"layers={self.layer_indices}|prefix_anchor={self.config.prefix_anchor}".encode("utf-8"))
        for name, buf in sorted(self.named_buffers()):
            hasher.update(name.encode("utf-8"))
            hasher.update(buf.detach().cpu().contiguous().numpy().tobytes())
        cfg = self.config
        hasher.update(
            (
                f"k_slack={cfg.k_slack:.12g}|abort={cfg.abort_threshold:.12g}|"
                f"window={cfg.window_size}|ema_alpha={cfg.ema_alpha:.12g}"
            ).encode("utf-8")
        )
        return hasher.hexdigest()
