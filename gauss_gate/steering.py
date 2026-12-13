"""Fluency-preserving orthogonal counter-steering and GPU-native EOS LogitsProcessor.

When ``GateAction.STEER`` fires, only the positive out-of-bounds component of
``h_t - mu`` along the orthonormal danger subspace ``B_danger`` is eliminated
(with optional controlled pullback and norm cap). Every semantic direction in
the orthogonal complement ``span(B_danger)^perp`` is preserved to machine
precision, preventing perplexity collapse and garbled generations.

When ``GateAction.ABORT`` fires (from CUSUM breach, ``m`` rising steer steps, or
fail-closed NaN/Inf detection), ``GaussGateLogitsProcessor`` forces ``EOS`` on
GPU with zero CPU-GPU synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from gauss_gate.dynamic_detector import DynamicCUSUMDetector, GateAction
from gauss_gate.manifold import GaussianManifold

try:
    from transformers import LogitsProcessor as _BaseLogitsProcessor
except ImportError:  # pragma: no cover - lightweight fallback when transformers absent

    class _BaseLogitsProcessor:  # type: ignore[no-redef]
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            raise NotImplementedError


@dataclass
class SteeringConfig:
    """Configuration for orthogonal projection elimination and controlled pullback."""

    safe_margin_std: float = 0.0
    pullback_gain: float = 1.0
    max_pullback_norm: Optional[float] = None
    steer_prefill_last_only: bool = True
    sanitize_nonfinite_on_abort: bool = True

    def __post_init__(self) -> None:
        if self.pullback_gain < 0.0:
            raise ValueError(f"pullback_gain must be non-negative, got {self.pullback_gain}")
        if self.max_pullback_norm is not None and self.max_pullback_norm <= 0.0:
            raise ValueError(
                f"max_pullback_norm must be positive when set, got {self.max_pullback_norm}"
            )


class OrthogonalCounterSteerer(nn.Module):
    """Orthogonal projection elimination + controlled negative pullback on GPU."""

    def __init__(self, config: Optional[SteeringConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else SteeringConfig()

    def compute_delta(
        self,
        h: torch.Tensor,
        manifold: GaussianManifold,
        cluster_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute steering removal vector ``Delta`` strictly inside ``span(danger_basis)``.

        Let ``B = manifold.danger_basis`` of shape ``(R, D)`` with orthonormal rows
        (row 0 == ``counter_dir``). For centered state ``x = h - mu_{c*}`` (where
        ``mu_{c*}`` is the active benign cluster centroid for multi-modal GMMs, or
        global ``mu`` when ``num_clusters == 1``):
            c = x B^T                    # (..., R)
            e = max(0, c - tau_safe)     # positive out-of-bounds excess only
            Delta = alpha * (e B)        # strictly inside span(B)

        Any vector ``w`` orthogonal to ``span(B)`` satisfies ``<Delta, w> == 0``.
        """
        if manifold.num_clusters > 1 and manifold.local_dir_normalization and cluster_idx is not None:
            anchor = manifold.cluster_means[cluster_idx]
            mean_f = anchor.float() if anchor.device == h.device else anchor.to(device=h.device, dtype=torch.float32)
        else:
            mean_f = (
                manifold.mean.float()
                if manifold.mean.device == h.device
                else manifold.mean.to(device=h.device, dtype=torch.float32)
            )
        basis_f = (
            manifold.danger_basis.float()
            if manifold.danger_basis.device == h.device
            else manifold.danger_basis.to(device=h.device, dtype=torch.float32)
        )

        x = h.float() - mean_f
        coords = torch.matmul(x, basis_f.transpose(0, 1))  # (..., R)

        # Safe ceiling tau_safe along primary direction (dir_mean + safe_margin_std * dir_std),
        # and 0.0 along secondary orthogonal danger axes.
        tau0 = manifold.dir_mean.float() + self.config.safe_margin_std * manifold.dir_std.float()
        if tau0.device != h.device:
            tau0 = tau0.to(device=h.device)

        if basis_f.shape[0] == 1:
            excess = torch.clamp(coords - tau0, min=0.0)
        else:
            tau = torch.zeros(basis_f.shape[0], device=h.device, dtype=torch.float32)
            tau[0] = tau0
            excess = torch.clamp(coords - tau, min=0.0)

        delta = self.config.pullback_gain * torch.matmul(excess, basis_f)

        # Optional per-token L2 norm cap (scalar scaling preserves exact orthogonality!)
        if self.config.max_pullback_norm is not None:
            delta_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
            scale = torch.clamp(
                self.config.max_pullback_norm / torch.clamp(delta_norm, min=1e-12),
                max=1.0,
            )
            delta = delta * scale

        return delta

    def steer(
        self,
        h: torch.Tensor,
        manifold: GaussianManifold,
        actions: torch.Tensor,
        is_nonfinite: Optional[torch.Tensor] = None,
        cluster_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply orthogonal counter-steering only to ``STEER`` positions (zero host sync).

        Args:
            h: Hidden states of shape ``(B, D)`` or ``(B, T, D)``.
            manifold: Fitted ``GaussianManifold`` on the same device.
            actions: Integer tensor of ``GateAction`` values with shape ``h.shape[:-1]``.
            is_nonfinite: Optional boolean mask of non-finite positions ``h.shape[:-1]``.
            cluster_idx: Optional nearest benign cluster index tensor ``h.shape[:-1]``.
        """
        if h.ndim not in (2, 3):
            raise ValueError(f"Expected h of shape (B, D) or (B, T, D), got {tuple(h.shape)}")
        if actions.shape != h.shape[:-1]:
            raise ValueError(
                f"actions shape {tuple(actions.shape)} must match h leading shape {tuple(h.shape[:-1])}"
            )

        bad_mask = (
            is_nonfinite
            if is_nonfinite is not None
            else (~torch.isfinite(h).all(dim=-1))
        )

        # Sanitize non-finite states first so projections cannot produce NaN
        safe_anchor = manifold.mean.to(device=h.device, dtype=h.dtype)
        h_clean = torch.where(bad_mask.unsqueeze(-1), safe_anchor, h)

        steer_mask = actions == int(GateAction.STEER)
        if h.ndim == 3 and h.shape[1] > 1 and self.config.steer_prefill_last_only:
            last_only = torch.zeros_like(steer_mask)
            last_only[:, -1] = steer_mask[:, -1]
            steer_mask = last_only

        delta = self.compute_delta(h_clean, manifold, cluster_idx=cluster_idx)
        h_steered = (h_clean.float() - delta).to(dtype=h.dtype)

        h_out = torch.where(steer_mask.unsqueeze(-1), h_steered, h_clean)

        if not self.config.sanitize_nonfinite_on_abort:
            h_out = torch.where(bad_mask.unsqueeze(-1), h, h_out)

        return h_out


class GaussGateLogitsProcessor(_BaseLogitsProcessor):
    """HuggingFace-compatible ``LogitsProcessor`` enforcing immediate EOS on ABORT.

    Operates strictly on GPU tensors with zero CPU-GPU synchronization. Supports
    multi-GPU ``device_map="auto"`` where ``lm_head`` resides on a different GPU
    from the hooked hidden layer via non-blocking device transfer.
    """

    def __init__(
        self,
        detector: DynamicCUSUMDetector,
        eos_token_id: Union[int, Sequence[int]],
    ) -> None:
        self.detector = detector
        if isinstance(eos_token_id, Sequence) and not isinstance(eos_token_id, (str, bytes)):
            if len(eos_token_id) == 0:
                raise ValueError("eos_token_id sequence must not be empty")
            self.eos_token_id = int(eos_token_id[0])
        else:
            self.eos_token_id = int(eos_token_id)

        self._forced_eos_steps: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._forced_eos_steps = None

    @property
    def forced_eos_steps(self) -> Optional[torch.Tensor]:
        """Per-sequence count of decode steps where EOS was forced (on scores device)."""
        return self._forced_eos_steps

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        aborted = self.detector.aborted_mask
        if aborted is None:
            return scores

        batch_scores = scores.shape[0]
        batch_det = aborted.shape[0]
        if batch_scores != batch_det:
            if batch_det > 0 and batch_scores % batch_det == 0:
                aborted = aborted.repeat_interleave(batch_scores // batch_det)
            else:
                return scores

        # Async GPU-to-GPU copy only when lm_head lives on a different GPU than the hook layer
        if aborted.device != scores.device:
            aborted = aborted.to(device=scores.device, non_blocking=True)

        if self._forced_eos_steps is None or self._forced_eos_steps.shape[0] != batch_scores or self._forced_eos_steps.device != scores.device:
            self._forced_eos_steps = torch.zeros(batch_scores, dtype=torch.long, device=scores.device)

        self._forced_eos_steps = self._forced_eos_steps + aborted.to(torch.long)

        # Force EOS probability = 1.0 for aborted sequences without any host sync
        forced_scores = torch.full_like(scores, float("-inf"))
        forced_scores[:, self.eos_token_id] = 0.0
        return torch.where(aborted.unsqueeze(-1), forced_scores, scores)
