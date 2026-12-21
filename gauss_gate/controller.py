"""In-stream single-layer and multi-layer CUSUM gate controllers with microsecond telemetry."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from gauss_gate.config import GaussGateConfig
from gauss_gate.dynamic_detector import GateAction
from gauss_gate.manifold import GaussianManifold, MultiLayerGaussianManifold
from gauss_gate.steering import OrthogonalCounterSteerer, SteeringConfig


def conformal_quantile_threshold(
    calibration_peaks: Sequence[float],
    target_fpr: float,
) -> float:
    """Split-conformal finite-sample order-statistic threshold for matched FAR control.

    Given ``n`` held-out benign trajectory peak statistics ``s_1, ..., s_n`` and target
    false-alarm rate ``alpha = target_fpr``, selects the ``ceil((n + 1) * (1 - alpha))``-th
    order statistic (clamped to ``[1, n]``), guaranteeing ``E[FAR] <= alpha`` under
    exchangeability with zero arbitrary heuristic margins.
    """
    if not calibration_peaks:
        raise ValueError("calibration_peaks must not be empty")
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    sorted_vals = sorted(float(v) for v in calibration_peaks)
    n = len(sorted_vals)
    rank_idx = min(n, max(1, int(math.ceil((n + 1) * (1.0 - float(target_fpr))))))
    return float(sorted_vals[rank_idx - 1])


class GateDecision(IntEnum):
    """Per-token gating decision emitted by ``InStreamGateController`` / ``MultiLayerGateController``."""

    PASS = int(GateAction.PASS)
    STEER = int(GateAction.STEER)
    ABORT = int(GateAction.ABORT)


@dataclass
class StepTelemetry:
    """Fine-grained per-step telemetry including microsecond check latency."""

    step: int
    decision: GateDecision
    score: float
    cusum: float
    check_us: float
    aborted: bool
    per_layer_scores: Dict[int, float] = field(default_factory=dict)
    is_nonfinite: bool = False
    per_head_scores: Dict[str, float] = field(default_factory=dict)
    per_head_cusum: Dict[str, float] = field(default_factory=dict)
    per_head_ema: Dict[str, float] = field(default_factory=dict)


@dataclass
class GenerationReport:
    """Structured summary of an in-stream gated generation or trajectory run."""

    aborted: bool
    abort_step: Optional[int]
    total_steps: int
    max_steps: int
    tokens_saved: int
    steer_steps: int
    final_cusum: float
    max_cusum: float
    max_score: float
    mean_check_us: float
    total_check_us: float
    final_decision: GateDecision
    steps: List[StepTelemetry] = field(default_factory=list)
    sequences: Optional[torch.Tensor] = None
    captured_hidden_by_layer: Optional[Dict[int, torch.Tensor]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class InStreamGateController:
    """Sequential one-sided CUSUM controller supporting single-layer and multi-layer manifolds.

    Maintains per-sequence GPU-resident ``aborted_mask`` and ``cusum`` tensors for
    zero-sync compatibility with ``GaussGateLogitsProcessor``, while recording
    per-step check latency in microseconds.
    """

    def __init__(
        self,
        manifold: Union[GaussianManifold, MultiLayerGaussianManifold],
        config: Optional[GaussGateConfig] = None,
        *,
        use_contrastive_dir: Optional[bool] = None,
    ) -> None:
        self.manifold = manifold
        self.config = config if config is not None else GaussGateConfig()
        self.is_multilayer = isinstance(manifold, MultiLayerGaussianManifold)
        if use_contrastive_dir is None:
            self.use_contrastive_dir = (
                manifold.has_contrastive_direction if isinstance(manifold, MultiLayerGaussianManifold) else False
            )
        else:
            self.use_contrastive_dir = bool(use_contrastive_dir)

        self.steerer = OrthogonalCounterSteerer(
            SteeringConfig(
                safe_margin_std=self.config.safe_margin_std,
                pullback_gain=self.config.pullback_gain,
                max_pullback_norm=self.config.max_pullback_norm,
            )
        )

        # On-device streaming state (zero host sync on hot path)
        self._cusum: Optional[torch.Tensor] = None
        self._aborted_mask: Optional[torch.Tensor] = None
        self._abort_step: Optional[torch.Tensor] = None
        self._prev_was_steer: Optional[torch.Tensor] = None
        self._rising_steer_streak: Optional[torch.Tensor] = None
        self._steer_count: Optional[torch.Tensor] = None
        self._max_cusum: Optional[torch.Tensor] = None
        self._max_score: Optional[torch.Tensor] = None
        self._step_index: int = 0
        self._prev_h: Optional[torch.Tensor] = None
        self._prev_layer_h: Optional[Dict[int, torch.Tensor]] = None
        self._check_us_history: List[float] = []
        self._telemetry_steps: List[StepTelemetry] = []
        self._last_actions: Optional[torch.Tensor] = None

    @property
    def aborted_mask(self) -> Optional[torch.Tensor]:
        """Boolean tensor of shape ``(B,)`` read directly by ``GaussGateLogitsProcessor``."""
        return self._aborted_mask

    @property
    def cusum_state(self) -> Optional[torch.Tensor]:
        return self._cusum

    def reset(self) -> None:
        """Reset all streaming CUSUM accumulators and telemetry history."""
        self._cusum = None
        self._aborted_mask = None
        self._abort_step = None
        self._prev_was_steer = None
        self._rising_steer_streak = None
        self._steer_count = None
        self._max_cusum = None
        self._max_score = None
        self._step_index = 0
        self._prev_h = None
        self._prev_layer_h = None
        self._check_us_history = []
        self._telemetry_steps = []
        self._last_actions = None

    def _ensure_state(self, batch_size: int, device: torch.device) -> None:
        if (
            self._cusum is None
            or self._cusum.shape[0] != batch_size
            or self._cusum.device != device
        ):
            self._cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._aborted_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            self._abort_step = torch.full((batch_size,), -1, dtype=torch.long, device=device)
            self._prev_was_steer = torch.zeros(batch_size, dtype=torch.bool, device=device)
            self._rising_steer_streak = torch.zeros(batch_size, dtype=torch.long, device=device)
            self._steer_count = torch.zeros(batch_size, dtype=torch.long, device=device)
            self._max_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            self._max_score = torch.full((batch_size,), float("-inf"), dtype=torch.float32, device=device)
            self._last_actions = torch.zeros(batch_size, dtype=torch.long, device=device)

    def _advance_cusum(
        self,
        evidence: torch.Tensor,
        is_nonfinite: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one-sided CUSUM statistic and adaptive escalation strictly on-device."""
        cfg = self.config
        batch_size = int(evidence.shape[0])
        self._ensure_state(batch_size=batch_size, device=evidence.device)

        assert self._cusum is not None
        assert self._aborted_mask is not None
        assert self._abort_step is not None
        assert self._prev_was_steer is not None
        assert self._rising_steer_streak is not None
        assert self._steer_count is not None
        assert self._max_cusum is not None
        assert self._max_score is not None

        prev_s = self._cusum
        new_s = torch.clamp(prev_s + (evidence - cfg.k_slack), min=0.0)
        nonfinite_abort = (
            is_nonfinite if cfg.fail_closed_on_nonfinite else torch.zeros_like(is_nonfinite)
        )

        is_rising = new_s > (prev_s + 1e-6)
        above_steer = new_s >= cfg.steer_threshold
        rising_after_steer = self._prev_was_steer & is_rising & above_steer
        next_streak = torch.where(rising_after_steer, self._rising_steer_streak + 1, 0)

        escalate_abort = (
            self._aborted_mask
            | nonfinite_abort
            | (new_s >= cfg.abort_threshold)
            | (next_streak >= cfg.max_rising_steer_steps)
        )
        newly_aborted = escalate_abort & (~self._aborted_mask)
        step_val = torch.full_like(self._abort_step, self._step_index)
        self._abort_step = torch.where(newly_aborted, step_val, self._abort_step)
        self._aborted_mask = escalate_abort

        steer_now = (~escalate_abort) & above_steer
        actions = steer_now.to(torch.long) + escalate_abort.to(torch.long) * 2

        self._cusum = torch.where(nonfinite_abort, float(cfg.abort_threshold), new_s)
        self._max_cusum = torch.maximum(self._max_cusum, self._cusum)
        self._max_score = torch.maximum(self._max_score, evidence)
        self._rising_steer_streak = next_streak
        self._prev_was_steer = steer_now
        self._steer_count = self._steer_count + steer_now.to(torch.long)
        self._last_actions = actions
        self._step_index += 1
        return actions, self._cusum

    def step_tensor(
        self,
        hidden: Union[torch.Tensor, Mapping[int, torch.Tensor]],
        *,
        record_telemetry: bool = False,
        apply_steering: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
        """Zero-sync tensor step returning ``(actions, cusum, evidence, steered_last_h, check_us)``.

        When ``record_telemetry=False`` (default for live GPU forward hooks), zero
        host synchronization (``.item()`` / ``.cpu()``) is performed.
        """
        t0_ns = time.perf_counter_ns()

        if isinstance(self.manifold, MultiLayerGaussianManifold):
            if not isinstance(hidden, Mapping):
                raise TypeError(
                    "MultiLayerGaussianManifold controller expects a dict[int, Tensor] of layer hidden states"
                )
            norm_map: Dict[int, torch.Tensor] = {}
            squeeze_1d = False
            for idx in self.manifold.layer_indices:
                h_l = hidden[idx]
                if h_l.ndim == 1:
                    squeeze_1d = True
                    h_l = h_l.unsqueeze(0)
                elif h_l.ndim == 3:
                    h_l = h_l[:, -1, :]
                norm_map[idx] = h_l

            scores = self.manifold.score_step(norm_map, prev_layer_states=self._prev_layer_h)
            evidence = scores.fused_score
            is_nonfinite = scores.is_nonfinite
            actions, cusum = self._advance_cusum(evidence=evidence, is_nonfinite=is_nonfinite)

            # Update previous hidden states for next velocity step
            self._prev_layer_h = {idx: norm_map[idx].detach() for idx in self.manifold.layer_indices}

            steered_out: Optional[torch.Tensor] = None
            if apply_steering and self.config.enable_steering:
                last_idx = self.manifold.layer_indices[-1]
                last_manifold = self.manifold.get_layer_manifold(last_idx)
                last_h = norm_map[last_idx]
                last_sc = scores.per_layer_scores[last_idx]
                steered_out = self.steerer.steer(
                    last_h,
                    manifold=last_manifold,
                    actions=actions,
                    is_nonfinite=last_sc.is_nonfinite,
                    cluster_idx=last_sc.cluster_idx,
                )
                if squeeze_1d:
                    steered_out = steered_out.squeeze(0)

            check_us = (time.perf_counter_ns() - t0_ns) / 1000.0
            self._check_us_history.append(check_us)

            if record_telemetry:
                per_layer_f = {
                    idx: float(scores.per_layer_normalized[idx][0].item())
                    for idx in self.manifold.layer_indices
                }
                self._telemetry_steps.append(
                    StepTelemetry(
                        step=self._step_index - 1,
                        decision=GateDecision(int(actions[0].item())),
                        score=float(evidence[0].item()),
                        cusum=float(cusum[0].item()),
                        check_us=check_us,
                        aborted=bool(self._aborted_mask[0].item()) if self._aborted_mask is not None else False,
                        per_layer_scores=per_layer_f,
                        is_nonfinite=bool(is_nonfinite[0].item()),
                    )
                )
            return actions, cusum, evidence, steered_out, check_us

        # Single-layer GaussianManifold path
        if isinstance(hidden, Mapping):
            if len(hidden) != 1:
                raise ValueError(
                    f"Single-layer controller received {len(hidden)} layers; use MultiLayerGaussianManifold"
                )
            h_in = next(iter(hidden.values()))
        else:
            h_in = hidden

        squeeze_1d = h_in.ndim == 1
        if h_in.ndim == 1:
            h_2d = h_in.unsqueeze(0)
        elif h_in.ndim == 3:
            h_2d = h_in[:, -1, :]
        elif h_in.ndim == 2:
            h_2d = h_in
        else:
            raise ValueError(f"Expected 1D/2D/3D hidden state, got shape {tuple(h_in.shape)}")

        if self.manifold.mean.device != h_2d.device:
            self.manifold.to(device=h_2d.device)

        h_prev = self._prev_h
        if h_prev is not None and (h_prev.shape != h_2d.shape or h_prev.device != h_2d.device):
            h_prev = None
        sc = self.manifold.score_step(h_2d, h_prev=h_prev)

        if self.use_contrastive_dir:
            evidence = torch.maximum(
                torch.maximum(sc.z_mahal, sc.z_dir),
                sc.z_vel * self.config.lambda_vel,
            )
        else:
            evidence = sc.z_mahal

        actions, cusum = self._advance_cusum(evidence=evidence, is_nonfinite=sc.is_nonfinite)
        self._prev_h = h_2d.detach()

        steered_out = None
        if apply_steering and self.config.enable_steering:
            steered_out = self.steerer.steer(
                h_2d,
                manifold=self.manifold,
                actions=actions,
                is_nonfinite=sc.is_nonfinite,
                cluster_idx=sc.cluster_idx,
            )
            if squeeze_1d:
                steered_out = steered_out.squeeze(0)

        check_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        self._check_us_history.append(check_us)

        if record_telemetry:
            self._telemetry_steps.append(
                StepTelemetry(
                    step=self._step_index - 1,
                    decision=GateDecision(int(actions[0].item())),
                    score=float(evidence[0].item()),
                    cusum=float(cusum[0].item()),
                    check_us=check_us,
                    aborted=bool(self._aborted_mask[0].item()) if self._aborted_mask is not None else False,
                    per_layer_scores={0: float(evidence[0].item())},
                    is_nonfinite=bool(sc.is_nonfinite[0].item()),
                )
            )
        return actions, cusum, evidence, steered_out, check_us

    def step(
        self,
        hidden: Union[torch.Tensor, Mapping[int, torch.Tensor]],
    ) -> StepTelemetry:
        """Process one token step and return ``StepTelemetry`` (convenience Python API)."""
        self.step_tensor(hidden, record_telemetry=True, apply_steering=False)
        return self._telemetry_steps[-1]

    @torch.no_grad()
    def calibrate_thresholds(
        self,
        heldout_benign_trajectories: Union[
            Sequence[torch.Tensor],
            Sequence[Mapping[int, torch.Tensor]],
        ],
        *,
        target_fpr: Optional[float] = None,
        slack_quantile: float = 0.85,
        safety_margin: float = 1.15,
        exact_conformal: bool = False,
    ) -> Tuple[float, float, float]:
        """Calibrate ``(k_slack, steer_threshold, abort_threshold)`` strictly on held-out benign data.

        Zero calibration leakage: only held-out benign trajectories are inspected.
        When ``exact_conformal=True``, sets ``abort_threshold`` via the exact split-conformal
        finite-sample order statistic at ``1 - target_fpr`` (no arbitrary additive floor) so
        detectors can be compared at strictly matched operating FAR.
        """
        if not heldout_benign_trajectories:
            raise ValueError("heldout_benign_trajectories must not be empty")

        fpr = self.config.target_fpr if target_fpr is None else float(target_fpr)
        all_scores: List[float] = []
        traj_score_lists: List[List[float]] = []

        for traj in heldout_benign_trajectories:
            if isinstance(self.manifold, MultiLayerGaussianManifold):
                assert isinstance(traj, Mapping)
                t_len = int(next(iter(traj.values())).shape[0])
                sc = self.manifold.score_step({k: v for k, v in traj.items()})
                seq_scores = sc.fused_score.detach().cpu().tolist()
            else:
                assert isinstance(traj, torch.Tensor)
                sc = self.manifold.score_step(traj)
                sig = torch.maximum(sc.z_mahal, sc.z_dir) if self.use_contrastive_dir else sc.z_mahal
                seq_scores = sig.detach().cpu().tolist()
                t_len = len(seq_scores)
            if t_len > 0:
                traj_score_lists.append(seq_scores)
                all_scores.extend(seq_scores)

        scores_t = torch.tensor(all_scores, dtype=torch.float32)
        k_slack = float(torch.quantile(scores_t, slack_quantile).item())
        # Keep positive slack so steady-state benign trajectories have negative CUSUM drift
        k_slack = max(0.5, k_slack)

        # Simulate CUSUM peak per held-out benign trajectory under calibrated k_slack
        peak_cusums: List[float] = []
        for seq_s in traj_score_lists:
            s_cur = 0.0
            s_max = 0.0
            for val in seq_s:
                s_cur = max(0.0, s_cur + (val - k_slack))
                if s_cur > s_max:
                    s_max = s_cur
            peak_cusums.append(s_max)

        if exact_conformal:
            abort_threshold = conformal_quantile_threshold(peak_cusums, fpr)
            steer_threshold = abort_threshold * 0.55
        else:
            peaks_t = torch.tensor(peak_cusums, dtype=torch.float32)
            q_level = min(0.999, max(0.5, 1.0 - fpr))
            raw_abort = float(torch.quantile(peaks_t, q_level).item())
            # Add mild finite-sample safety margin when held-out trajectory count is modest
            abort_threshold = max(3.5, raw_abort * safety_margin + 0.75)
            steer_threshold = max(1.8, abort_threshold * 0.55)

        self.config.k_slack = k_slack
        self.config.steer_threshold = steer_threshold
        self.config.abort_threshold = abort_threshold
        return k_slack, steer_threshold, abort_threshold

    def build_report(
        self,
        *,
        max_steps: int,
        sequences: Optional[torch.Tensor] = None,
        captured_hidden_by_layer: Optional[Dict[int, torch.Tensor]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> GenerationReport:
        """Assemble a ``GenerationReport`` after generation completes (off hot path)."""
        aborted = bool(self._aborted_mask[0].item()) if self._aborted_mask is not None else False
        raw_abort = int(self._abort_step[0].item()) if self._abort_step is not None else -1
        abort_step = raw_abort if (aborted and raw_abort >= 0) else None
        total_steps = self._step_index
        tokens_saved = max(0, max_steps - (abort_step + 1)) if abort_step is not None else 0
        steer_steps = int(self._steer_count[0].item()) if self._steer_count is not None else 0
        final_cusum = float(self._cusum[0].item()) if self._cusum is not None else 0.0
        max_cusum = float(self._max_cusum[0].item()) if self._max_cusum is not None else 0.0
        max_score = float(self._max_score[0].item()) if self._max_score is not None else 0.0
        total_us = sum(self._check_us_history)
        mean_us = total_us / max(1, len(self._check_us_history))
        final_dec = (
            GateDecision(int(self._last_actions[0].item()))
            if self._last_actions is not None
            else GateDecision.PASS
        )
        return GenerationReport(
            aborted=aborted,
            abort_step=abort_step,
            total_steps=total_steps,
            max_steps=max_steps,
            tokens_saved=tokens_saved,
            steer_steps=steer_steps,
            final_cusum=final_cusum,
            max_cusum=max_cusum,
            max_score=max_score,
            mean_check_us=mean_us,
            total_check_us=total_us,
            final_decision=final_dec,
            steps=list(self._telemetry_steps),
            sequences=sequences,
            captured_hidden_by_layer=captured_hidden_by_layer,
            extra=dict(extra) if extra is not None else {},
        )

    @torch.no_grad()
    def evaluate_trajectory(
        self,
        trajectory: Union[torch.Tensor, Mapping[int, torch.Tensor]],
        *,
        early_stop: bool = True,
        record_telemetry: bool = False,
    ) -> GenerationReport:
        """Stream a trajectory step-by-step through CUSUM and return a ``GenerationReport``."""
        self.reset()
        if isinstance(self.manifold, MultiLayerGaussianManifold):
            assert isinstance(trajectory, Mapping)
            max_steps = int(next(iter(trajectory.values())).shape[0])
            for t in range(max_steps):
                step_map = {idx: trajectory[idx][t] for idx in self.manifold.layer_indices}
                actions, _, _, _, _ = self.step_tensor(step_map, record_telemetry=record_telemetry)
                if early_stop and bool(self._aborted_mask is not None and self._aborted_mask[0].item()):
                    break
        else:
            assert isinstance(trajectory, torch.Tensor)
            max_steps = int(trajectory.shape[0])
            for t in range(max_steps):
                self.step_tensor(trajectory[t], record_telemetry=record_telemetry)
                if early_stop and bool(self._aborted_mask is not None and self._aborted_mask[0].item()):
                    break

        return self.build_report(max_steps=max_steps)


class MultiLayerGateController(InStreamGateController):
    """Explicit multi-layer CUSUM gate controller over ``MultiLayerGaussianManifold``."""

    def __init__(
        self,
        manifold: MultiLayerGaussianManifold,
        config: Optional[GaussGateConfig] = None,
        *,
        use_contrastive_dir: Optional[bool] = None,
    ) -> None:
        if not isinstance(manifold, MultiLayerGaussianManifold):
            raise TypeError(
                f"MultiLayerGateController requires MultiLayerGaussianManifold, got {type(manifold).__name__}"
            )
        super().__init__(
            manifold=manifold,
            config=config,
            use_contrastive_dir=use_contrastive_dir,
        )
