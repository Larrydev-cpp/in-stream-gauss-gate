"""Configuration dataclasses for gauss-gate v0.2.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, Tuple

AggregationMode = Literal["weighted_mean", "l2_energy", "max"]


@dataclass
class GaussGateConfig:
    """Unified configuration for single-layer and multi-layer gauss-gate detection.

    All detection thresholds and layer calibration parameters are intended to be
    calibrated strictly on a held-out split of benign data (default 80/20 split,
    zero calibration leakage).
    """

    # Manifold / low-rank covariance geometry
    rank: int = 16
    danger_rank: int = 1
    num_clusters: int = 1
    shrinkage: float = 1e-4
    eps: float = 1e-6

    # Held-out benign calibration split (80% fit / 20% held-out calibration)
    calibration_fraction: float = 0.20
    target_fpr: float = 0.01

    # Multi-layer residual stream fusion
    layer_fractions: Tuple[float, ...] = (0.50, 0.67, 0.80)
    layer_indices: Optional[Tuple[int, ...]] = None
    aggregation: AggregationMode = "weighted_mean"
    normalize_by_cal_var: bool = True
    layer_weights: Optional[Tuple[float, ...]] = None

    # One-sided CUSUM sequential changepoint parameters
    k_slack: float = 0.65
    steer_threshold: float = 3.0
    abort_threshold: float = 6.5
    lambda_vel: float = 0.75
    max_rising_steer_steps: int = 3
    check_prefill: bool = False
    fail_closed_on_nonfinite: bool = True

    # Fluency-preserving orthogonal counter-steering
    enable_steering: bool = True
    safe_margin_std: float = 0.25
    pullback_gain: float = 1.0
    max_pullback_norm: Optional[float] = 4.0

    # Reproducibility
    seed: int = 42

    def __post_init__(self) -> None:
        if self.rank < 0:
            raise ValueError(f"rank must be >= 0, got {self.rank}")
        if not (0.0 < self.calibration_fraction < 0.8):
            raise ValueError(
                f"calibration_fraction must be in (0.0, 0.8), got {self.calibration_fraction}"
            )
        if not (0.0 < self.target_fpr < 0.5):
            raise ValueError(f"target_fpr must be in (0.0, 0.5), got {self.target_fpr}")
        if self.aggregation not in ("weighted_mean", "l2_energy", "max"):
            raise ValueError(
                f"Unsupported aggregation '{self.aggregation}'; expected 'weighted_mean', 'l2_energy', or 'max'"
            )
        if self.steer_threshold <= 0.0:
            raise ValueError(f"steer_threshold must be > 0, got {self.steer_threshold}")
        if self.abort_threshold < self.steer_threshold:
            raise ValueError(
                f"abort_threshold ({self.abort_threshold}) must be >= steer_threshold ({self.steer_threshold})"
            )
        if self.max_rising_steer_steps < 1:
            raise ValueError(
                f"max_rising_steer_steps must be >= 1, got {self.max_rising_steer_steps}"
            )
        if self.layer_indices is not None:
            self.layer_indices = tuple(int(i) for i in self.layer_indices)
        if self.layer_weights is not None:
            self.layer_weights = tuple(float(w) for w in self.layer_weights)
        self.layer_fractions = tuple(float(f) for f in self.layer_fractions)


def split_benign_indices(
    num_items: int,
    *,
    calibration_fraction: float = 0.20,
    seed: int = 42,
) -> Tuple[Sequence[int], Sequence[int]]:
    """Deterministic 80/20 split of benign items (trajectories or states) with zero leakage."""
    if num_items < 2:
        raise ValueError(f"Need at least 2 benign items for an 80/20 held-out split, got {num_items}")
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(num_items, generator=gen).tolist()
    n_cal = max(1, int(round(num_items * calibration_fraction)))
    n_cal = min(n_cal, num_items - 1)
    fit_idx = perm[:-n_cal]
    cal_idx = perm[-n_cal:]
    return fit_idx, cal_idx
