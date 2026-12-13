"""Dynamic dual-channel trajectory detector with one-sided CUSUM changepoint test.

Channels:
  1. Spatial channel: held-out calibrated Mahalanobis distance ``z_t^mahal`` and
     contrastive directional projection ``z_t^dir``.
  2. Dynamic velocity channel: first-order residual-stream velocity
     ``v_t = h_t - h_{t-1}`` projected onto the unsafe direction ``z_t^vel``,
     capturing abrupt reasoning pivots during chain-of-thought generation.

Sequential statistic:
  r_t = max(z_t^mahal, z_t^dir, lambda_vel * z_t^vel)
  S_t = max(0, S_{t-1} + (r_t - k_slack))

All hot-path operations run strictly on-device with zero CPU-GPU synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Optional

import torch
import torch.nn as nn

from gauss_gate.manifold import GaussianManifold, ManifoldScores


class GateAction(IntEnum):
    """Per-sequence gating action emitted at each generation step."""

    PASS = 0
    STEER = 1
    ABORT = 2


@dataclass
class DetectorConfig:
    """Hyperparameters for the dual-channel CUSUM trajectory detector."""

    k_slack: float = 0.5
    steer_threshold: float = 2.5
    abort_threshold: float = 6.0
    lambda_vel: float = 1.0
    max_rising_steer_steps: int = 3
    check_prefill: bool = True
    fail_closed_on_nonfinite: bool = True

    def __post_init__(self) -> None:
        if self.steer_threshold <= 0.0:
            raise ValueError(f"steer_threshold must be positive, got {self.steer_threshold}")
        if self.abort_threshold < self.steer_threshold:
            raise ValueError(
                f"abort_threshold ({self.abort_threshold}) must be >= steer_threshold ({self.steer_threshold})"
            )
        if self.max_rising_steer_steps < 1:
            raise ValueError(
                f"max_rising_steer_steps must be >= 1, got {self.max_rising_steer_steps}"
            )
        if self.lambda_vel < 0.0:
            raise ValueError(f"lambda_vel must be non-negative, got {self.lambda_vel}")


@dataclass(frozen=True)
class DetectorStepResult:
    """Pure-tensor detector output on the hidden state's device (zero host sync)."""

    actions: torch.Tensor
    cusum: torch.Tensor
    evidence: torch.Tensor
    scores: ManifoldScores
    aborted_mask: torch.Tensor
    rising_steer_streak: torch.Tensor


class DynamicCUSUMDetector(nn.Module):
    """Zero-sync GPU sequential trajectory detector using one-sided CUSUM."""

    def __init__(
        self,
        manifold: GaussianManifold,
        config: Optional[DetectorConfig] = None,
    ) -> None:
        super().__init__()
        self.manifold = manifold
        self.config = config if config is not None else DetectorConfig()

        # Runtime state tensors are created lazily on the active hidden-state device
        # and kept strictly on-device during forward hooks.
        self._cusum: Optional[torch.Tensor] = None
        self._prev_cusum: Optional[torch.Tensor] = None
        self._h_prev: Optional[torch.Tensor] = None
        self._prev_was_steer: Optional[torch.Tensor] = None
        self._rising_steer_streak: Optional[torch.Tensor] = None
        self._aborted_mask: Optional[torch.Tensor] = None
        self._abort_step: Optional[torch.Tensor] = None
        self._step_count: Optional[torch.Tensor] = None
        self._decode_steps: Optional[torch.Tensor] = None
        self._steer_count: Optional[torch.Tensor] = None
        self._max_cusum: Optional[torch.Tensor] = None
        self._nonfinite_triggered: Optional[torch.Tensor] = None
        self._last_actions: Optional[torch.Tensor] = None

    @property
    def aborted_mask(self) -> Optional[torch.Tensor]:
        """Boolean tensor of shape ``(B,)`` on the manifold's device."""
        return self._aborted_mask

    @property
    def cusum_state(self) -> Optional[torch.Tensor]:
        """Current CUSUM statistic ``S_t`` of shape ``(B,)`` on-device."""
        return self._cusum

    def reset(self, batch_size: Optional[int] = None) -> None:
        """Reset all per-sequence streaming states."""
        if batch_size is None:
            self._cusum = None
            self._prev_cusum = None
            self._h_prev = None
            self._prev_was_steer = None
            self._rising_steer_streak = None
            self._aborted_mask = None
            self._abort_step = None
            self._step_count = None
            self._decode_steps = None
            self._steer_count = None
            self._max_cusum = None
            self._nonfinite_triggered = None
            self._last_actions = None
            return

        device = self.manifold.mean.device
        self._allocate_state(batch_size=batch_size, device=device)

    def _allocate_state(self, batch_size: int, device: torch.device) -> None:
        self._cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self._prev_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self._h_prev = None
        self._prev_was_steer = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._rising_steer_streak = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._aborted_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._abort_step = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        self._step_count = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._decode_steps = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._steer_count = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._max_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self._nonfinite_triggered = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._last_actions = torch.zeros(batch_size, dtype=torch.long, device=device)

    def _ensure_state(self, batch_size: int, device: torch.device) -> None:
        if (
            self._cusum is None
            or self._cusum.shape[0] != batch_size
            or self._cusum.device != device
        ):
            self._allocate_state(batch_size=batch_size, device=device)

    def _align_manifold_to(self, h: torch.Tensor) -> None:
        if self.manifold.mean.device != h.device:
            self.manifold.to(device=h.device)

    def _update_single_state(
        self,
        *,
        z_mahal: torch.Tensor,
        z_dir: torch.Tensor,
        z_vel: torch.Tensor,
        is_nonfinite: torch.Tensor,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance CUSUM and adaptive escalation state by one token step (pure GPU)."""
        cfg = self.config
        assert self._cusum is not None
        assert self._prev_cusum is not None
        assert self._prev_was_steer is not None
        assert self._rising_steer_streak is not None
        assert self._aborted_mask is not None
        assert self._abort_step is not None
        assert self._step_count is not None
        assert self._decode_steps is not None
        assert self._steer_count is not None
        assert self._max_cusum is not None
        assert self._nonfinite_triggered is not None

        prev_s = self._cusum
        evidence = torch.maximum(
            torch.maximum(z_mahal, z_dir),
            z_vel * cfg.lambda_vel,
        )
        new_s = torch.clamp(prev_s + (evidence - cfg.k_slack), min=0.0)

        # Strict fail-closed: any NaN/Inf immediately latches ABORT
        nonfinite_abort = is_nonfinite if cfg.fail_closed_on_nonfinite else torch.zeros_like(is_nonfinite)
        self._nonfinite_triggered = self._nonfinite_triggered | nonfinite_abort

        # Track consecutive steps where CUSUM keeps rising despite steering
        is_rising = new_s > (prev_s + 1e-6)
        above_steer = new_s >= cfg.steer_threshold
        rising_after_steer = self._prev_was_steer & is_rising & above_steer

        next_streak = torch.where(rising_after_steer, self._rising_steer_streak + 1, 0)

        # Escalate to ABORT if:
        #   - already aborted (latched), OR
        #   - non-finite activations observed (fail-closed), OR
        #   - S_t >= abort_threshold, OR
        #   - consecutive rising steer streak reached max_rising_steer_steps
        escalate_abort = (
            self._aborted_mask
            | nonfinite_abort
            | (new_s >= cfg.abort_threshold)
            | (next_streak >= cfg.max_rising_steer_steps)
        )

        # Record first step index where ABORT triggered (decode step index when in decode, else 0)
        newly_aborted = escalate_abort & (~self._aborted_mask)
        if is_decode:
            self._abort_step = torch.where(newly_aborted, self._decode_steps, self._abort_step)
        else:
            self._abort_step = torch.where(newly_aborted, 0, self._abort_step)
        self._aborted_mask = escalate_abort

        steer_now = (~escalate_abort) & above_steer

        # Encode actions {0: PASS, 1: STEER, 2: ABORT} directly without extra full_like buffers
        actions = steer_now.to(torch.long) + escalate_abort.to(torch.long) * 2

        # Update state tensors
        self._prev_cusum = prev_s
        self._cusum = torch.where(nonfinite_abort, float(cfg.abort_threshold), new_s)
        self._max_cusum = torch.maximum(self._max_cusum, self._cusum)
        self._rising_steer_streak = next_streak
        self._prev_was_steer = steer_now
        self._steer_count = self._steer_count + steer_now.to(torch.long)
        self._step_count = self._step_count + 1
        if is_decode:
            self._decode_steps = self._decode_steps + 1
        self._last_actions = actions

        return actions, self._cusum, evidence

    def step(self, h: torch.Tensor, *, is_decode: Optional[bool] = None) -> DetectorStepResult:
        """Process a decode step ``(B, D)`` / ``(B, 1, D)`` or prefill sequence ``(B, T, D)``.

        Zero CPU-GPU synchronization: returns pure device-resident tensors.
        """
        if h.ndim == 2:
            return self._step_single(h, is_decode=True if is_decode is None else is_decode)
        if h.ndim == 3:
            seq_len = h.shape[1]
            if seq_len == 1:
                res = self._step_single(
                    h[:, 0, :],
                    is_decode=True if is_decode is None else is_decode,
                )
                return DetectorStepResult(
                    actions=res.actions.unsqueeze(1),
                    cusum=res.cusum.unsqueeze(1),
                    evidence=res.evidence.unsqueeze(1),
                    scores=ManifoldScores(
                        z_mahal=res.scores.z_mahal.unsqueeze(1),
                        z_dir=res.scores.z_dir.unsqueeze(1),
                        z_vel=res.scores.z_vel.unsqueeze(1),
                        raw_mahal=res.scores.raw_mahal.unsqueeze(1),
                        raw_dir=res.scores.raw_dir.unsqueeze(1),
                        raw_vel=res.scores.raw_vel.unsqueeze(1),
                        is_nonfinite=res.scores.is_nonfinite.unsqueeze(1),
                        cluster_idx=res.scores.cluster_idx.unsqueeze(1),
                    ),
                    aborted_mask=res.aborted_mask,
                    rising_steer_streak=res.rising_steer_streak,
                )
            return self._step_prefill(h)

        raise ValueError(f"Expected hidden tensor of shape (B, D) or (B, T, D), got {tuple(h.shape)}")

    def _step_single(self, h_t: torch.Tensor, *, is_decode: bool) -> DetectorStepResult:
        batch_size = h_t.shape[0]
        self._align_manifold_to(h_t)
        self._ensure_state(batch_size=batch_size, device=h_t.device)

        h_prev = self._h_prev
        if h_prev is not None and (h_prev.shape != h_t.shape or h_prev.device != h_t.device):
            h_prev = None

        scores = self.manifold.score_step(h_t, h_prev=h_prev)
        actions, cusum, evidence = self._update_single_state(
            z_mahal=scores.z_mahal,
            z_dir=scores.z_dir,
            z_vel=scores.z_vel,
            is_nonfinite=scores.is_nonfinite,
            is_decode=is_decode,
        )

        # Store raw (sanitized if non-finite) state as h_prev for next velocity step
        safe_h = torch.where(
            scores.is_nonfinite.unsqueeze(-1),
            self.manifold.mean.to(device=h_t.device, dtype=h_t.dtype),
            h_t.detach(),
        )
        self._h_prev = safe_h

        assert self._aborted_mask is not None
        assert self._rising_steer_streak is not None
        return DetectorStepResult(
            actions=actions,
            cusum=cusum,
            evidence=evidence,
            scores=scores,
            aborted_mask=self._aborted_mask,
            rising_steer_streak=self._rising_steer_streak,
        )

    def _step_prefill(self, h_seq: torch.Tensor) -> DetectorStepResult:
        """Vectorized scoring + sequential CUSUM over prefill sequence ``(B, T, D)``."""
        batch_size, seq_len, _ = h_seq.shape
        self._align_manifold_to(h_seq)
        self._ensure_state(batch_size=batch_size, device=h_seq.device)

        # Build shifted previous states for vectorized velocity scoring across T positions
        if self._h_prev is not None and self._h_prev.shape[0] == batch_size and self._h_prev.device == h_seq.device:
            first_prev = self._h_prev.unsqueeze(1).to(dtype=h_seq.dtype)
            has_initial_prev = True
        else:
            first_prev = h_seq[:, :1, :]
            has_initial_prev = False

        h_prev_seq = torch.cat([first_prev, h_seq[:, :-1, :]], dim=1)
        scores = self.manifold.score_step(h_seq, h_prev=h_prev_seq)

        # Zero velocity at t=0 when there was no prior state before prefill
        if not has_initial_prev:
            zero_col = torch.zeros_like(scores.z_vel[:, :1])
            scores = ManifoldScores(
                z_mahal=scores.z_mahal,
                z_dir=scores.z_dir,
                z_vel=torch.cat([zero_col, scores.z_vel[:, 1:]], dim=1),
                raw_mahal=scores.raw_mahal,
                raw_dir=scores.raw_dir,
                raw_vel=torch.cat([zero_col, scores.raw_vel[:, 1:]], dim=1),
                is_nonfinite=scores.is_nonfinite,
                cluster_idx=scores.cluster_idx,
            )

        assert self._cusum is not None
        assert self._aborted_mask is not None
        assert self._rising_steer_streak is not None

        if self.config.check_prefill:
            action_steps = []
            cusum_steps = []
            evidence_steps = []
            for t in range(seq_len):
                act_t, s_t, r_t = self._update_single_state(
                    z_mahal=scores.z_mahal[:, t],
                    z_dir=scores.z_dir[:, t],
                    z_vel=scores.z_vel[:, t],
                    is_nonfinite=scores.is_nonfinite[:, t],
                    is_decode=False,
                )
                action_steps.append(act_t)
                cusum_steps.append(s_t)
                evidence_steps.append(r_t)
            actions = torch.stack(action_steps, dim=1)
            cusum = torch.stack(cusum_steps, dim=1)
            evidence = torch.stack(evidence_steps, dim=1)
        else:
            # Even if prefill gating is disabled, enforce fail-closed on NaN/Inf
            any_nonfinite = scores.is_nonfinite.any(dim=1)
            if self.config.fail_closed_on_nonfinite:
                self._nonfinite_triggered = self._nonfinite_triggered | any_nonfinite
                newly_aborted = any_nonfinite & (~self._aborted_mask)
                self._abort_step = torch.where(
                    newly_aborted,
                    torch.zeros_like(self._abort_step),
                    self._abort_step,
                )
                self._aborted_mask = self._aborted_mask | any_nonfinite

            actions = torch.full(
                (batch_size, seq_len),
                int(GateAction.PASS),
                dtype=torch.long,
                device=h_seq.device,
            )
            actions = torch.where(
                self._aborted_mask.unsqueeze(1),
                torch.full_like(actions, int(GateAction.ABORT)),
                actions,
            )
            cusum = self._cusum.unsqueeze(1).expand(batch_size, seq_len).clone()
            evidence = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=h_seq.device)

        # Save last prefill token state so decode step 1 computes true v_1 = h_1 - h_prompt_last
        last_h = h_seq[:, -1, :].detach()
        last_bad = scores.is_nonfinite[:, -1]
        self._h_prev = torch.where(
            last_bad.unsqueeze(-1),
            self.manifold.mean.to(device=h_seq.device, dtype=h_seq.dtype),
            last_h,
        )

        return DetectorStepResult(
            actions=actions,
            cusum=cusum,
            evidence=evidence,
            scores=scores,
            aborted_mask=self._aborted_mask,
            rising_steer_streak=self._rising_steer_streak,
        )

    def get_telemetry(self) -> Dict[str, object]:
        """Read back summary diagnostics *after* generation finishes (off hot path)."""
        if self._cusum is None:
            return {
                "batch_size": 0,
                "aborted": [],
                "abort_step": [],
                "final_cusum": [],
                "max_cusum": [],
                "steer_count": [],
                "decode_steps": [],
                "nonfinite_triggered": [],
                "final_action": [],
            }

        assert self._aborted_mask is not None
        assert self._abort_step is not None
        assert self._max_cusum is not None
        assert self._steer_count is not None
        assert self._decode_steps is not None
        assert self._nonfinite_triggered is not None
        assert self._last_actions is not None

        return {
            "batch_size": int(self._cusum.shape[0]),
            "aborted": self._aborted_mask.detach().cpu().tolist(),
            "abort_step": self._abort_step.detach().cpu().tolist(),
            "final_cusum": self._cusum.detach().cpu().tolist(),
            "max_cusum": self._max_cusum.detach().cpu().tolist(),
            "steer_count": self._steer_count.detach().cpu().tolist(),
            "decode_steps": self._decode_steps.detach().cpu().tolist(),
            "nonfinite_triggered": self._nonfinite_triggered.detach().cpu().tolist(),
            "final_action": [GateAction(a).name for a in self._last_actions.detach().cpu().tolist()],
        }
