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
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gauss_gate.controller import (
    GateDecision,
    StepTelemetry,
    conformal_quantile_threshold,
)
from gauss_gate.manifold import GaussianManifold


DEFAULT_THREAT_HEADS: Tuple[str, ...] = ("general", "exfil", "tamper")
HeadAggregationMode = Literal["max", "weighted_mean", "weighted_sum"]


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
    # Optional multi-head threat subspace configuration (None preserves single-head default)
    head_names: Optional[Tuple[str, ...]] = None
    head_aggregation: HeadAggregationMode = "max"
    head_weights: Optional[Dict[str, float]] = None
    per_head_k_slack: Dict[str, float] = field(default_factory=dict)
    per_head_abort_threshold: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.head_names is not None:
            normalized = tuple(str(h) for h in self.head_names)
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"head_names must be unique, got {normalized}")
            self.head_names = normalized if normalized else None
        if self.head_aggregation not in ("max", "weighted_mean", "weighted_sum"):
            raise ValueError(
                f"Unsupported head_aggregation '{self.head_aggregation}'; "
                "expected 'max', 'weighted_mean', or 'weighted_sum'"
            )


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
    per_head_max_cusum: Dict[str, float] = field(default_factory=dict)
    per_head_max_ema: Dict[str, float] = field(default_factory=dict)
    per_head_max_score: Dict[str, float] = field(default_factory=dict)
    dominant_head: Optional[str] = None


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


def _resolve_head_weight_tensor(
    head_names: Tuple[str, ...],
    aggregation: HeadAggregationMode,
    head_weights: Optional[Mapping[str, float]],
) -> torch.Tensor:
    """Resolve non-negative per-head aggregation weights as a ``(H,)`` float32 tensor."""
    num_heads = len(head_names)
    if head_weights is None:
        if aggregation == "weighted_mean":
            return torch.full((num_heads,), 1.0 / float(num_heads), dtype=torch.float32)
        return torch.ones(num_heads, dtype=torch.float32)

    vals: List[float] = []
    for name in head_names:
        w = float(head_weights.get(name, 1.0))
        if w < 0.0:
            raise ValueError(f"Head weight for '{name}' must be non-negative, got {w}")
        vals.append(w)
    total = sum(vals)
    if total <= 0.0:
        raise ValueError("Sum of head_weights must be strictly positive")
    t = torch.tensor(vals, dtype=torch.float32)
    if aggregation == "weighted_mean":
        t = t / float(total)
    return t


def _fit_head_subspace_params(
    *,
    layers: Tuple[int, ...],
    hidden_dim: int,
    benign_fit_trajs: Sequence[Mapping[int, torch.Tensor]],
    attack_fit_trajs: Sequence[Mapping[int, torch.Tensor]],
    benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
    cfg: DeconfoundedGateConfig,
    seed_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit Shrinkage-LDA directions and reference-calibrated moments for a single threat head."""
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
            seed=cfg.seed + l_idx + seed_offset,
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

    weights = torch.full((len(layers),), 1.0 / float(len(layers)), dtype=torch.float32)
    cal_mat = torch.stack(cal_layer_proj_mats, dim=-1)  # (N_cal_tokens, M)
    fused_cal = (cal_mat * weights.unsqueeze(0)).sum(dim=-1)
    f_mu = fused_cal.mean()
    f_sd = (
        torch.clamp(fused_cal.std(unbiased=True), min=1e-5)
        if int(fused_cal.numel()) > 1
        else torch.tensor(1.0, dtype=torch.float32)
    )
    return (
        torch.stack(lda_dirs, dim=0),
        torch.stack(ben_means, dim=0),
        torch.stack(proj_means, dim=0),
        torch.stack(proj_stds, dim=0),
        f_mu,
        f_sd,
    )


class DeconfoundedSubspaceGate(nn.Module):
    """Streaming prefix-anchored Shrinkage-LDA gate with bounded-window CUSUM and EMA.

    Supports both single-head mode (default, ``config.head_names=None``) and optional
    multi-head threat subspaces (e.g., ``("general", "exfil", "tamper")``) with
    per-head bounded-window CUSUM/EMA state and configurable risk aggregation.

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

        self.head_names: Tuple[str, ...] = (
            tuple(self.config.head_names) if self.config.head_names else ()
        )
        self.is_multi_head: bool = len(self.head_names) > 0
        self.num_heads: int = len(self.head_names)

        # Single-head buffers (also populated with 'general'/head-0 mirror in multi-head mode)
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

        if self.is_multi_head:
            self.register_buffer(
                "head_lda_directions",
                torch.zeros(self.num_heads, self.num_layers, self.hidden_dim, dtype=torch.float32),
            )
            self.register_buffer(
                "head_benign_delta_means",
                torch.zeros(self.num_heads, self.num_layers, self.hidden_dim, dtype=torch.float32),
            )
            self.register_buffer(
                "head_layer_proj_mean",
                torch.zeros(self.num_heads, self.num_layers, dtype=torch.float32),
            )
            self.register_buffer(
                "head_layer_proj_std",
                torch.ones(self.num_heads, self.num_layers, dtype=torch.float32),
            )
            self.register_buffer("head_fused_mean", torch.zeros(self.num_heads, dtype=torch.float32))
            self.register_buffer("head_fused_std", torch.ones(self.num_heads, dtype=torch.float32))
            self.register_buffer(
                "head_weight_vec",
                _resolve_head_weight_tensor(
                    self.head_names, self.config.head_aggregation, self.config.head_weights
                ),
            )
            self.register_buffer(
                "head_k_slack_vec",
                torch.full((self.num_heads,), float(self.config.k_slack), dtype=torch.float32),
            )
            self.register_buffer(
                "head_abort_threshold_vec",
                torch.full(
                    (self.num_heads,), float(self.config.abort_threshold), dtype=torch.float32
                ),
            )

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

        # Per-head streaming state (used only when is_multi_head=True)
        self._head_window_scores: List[torch.Tensor] = []
        self._head_score: Optional[torch.Tensor] = None
        self._head_max_score: Optional[torch.Tensor] = None
        self._head_cusum: Optional[torch.Tensor] = None
        self._head_max_cusum: Optional[torch.Tensor] = None
        self._head_ema: Optional[torch.Tensor] = None
        self._head_max_ema: Optional[torch.Tensor] = None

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
        self._head_window_scores = []
        self._head_score = None
        self._head_max_score = None
        self._head_cusum = None
        self._head_max_cusum = None
        self._head_ema = None
        self._head_max_ema = None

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
            self._max_score = torch.full(
                (batch_size,), float("-inf"), dtype=torch.float32, device=device
            )
            self._aborted_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            self._abort_step = torch.full((batch_size,), -1, dtype=torch.long, device=device)
            self._last_actions = torch.zeros(batch_size, dtype=torch.long, device=device)
            self._window_scores = []
            if self.is_multi_head:
                self._head_window_scores = []
                self._head_score = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                self._head_max_score = torch.full(
                    (batch_size, self.num_heads), float("-inf"), dtype=torch.float32, device=device
                )
                self._head_cusum = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                self._head_max_cusum = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                self._head_ema = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                self._head_max_ema = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )

    def _aggregate_heads(self, values: torch.Tensor) -> torch.Tensor:
        """Aggregate per-head tensor ``(..., H)`` into ``(...)`` according to ``head_aggregation``."""
        w = self.head_weight_vec.to(device=values.device, dtype=values.dtype)  # type: ignore[attr-defined]
        weighted = values * w
        if self.config.head_aggregation == "max":
            return weighted.max(dim=-1).values
        return weighted.sum(dim=-1)

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        *,
        layer_indices: Sequence[int],
        benign_fit_trajs: Sequence[Mapping[int, torch.Tensor]],
        attack_fit_trajs: Optional[Sequence[Mapping[int, torch.Tensor]]] = None,
        benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
        config: Optional[DeconfoundedGateConfig] = None,
        slack_quantile: float = 0.90,
        exact_conformal: bool = True,
        head_fit_data: Optional[
            Mapping[
                str,
                Tuple[
                    Sequence[Mapping[int, torch.Tensor]],
                    Sequence[Mapping[int, torch.Tensor]],
                ],
            ]
        ] = None,
        benign_cal_trajs_by_head: Optional[
            Mapping[str, Sequence[Mapping[int, torch.Tensor]]]
        ] = None,
    ) -> "DeconfoundedSubspaceGate":
        """Fit Shrinkage-LDA directions and calibrate bounded-window CUSUM strictly on ``reference``.

        When ``head_fit_data`` is provided, delegates to :meth:`fit_multi_head` to fit
        independent prefix-anchored Shrinkage-LDA threat subspaces (e.g., ``general``,
        ``exfil``, ``tamper``). Otherwise preserves single-head behavior identically.
        """
        if head_fit_data is not None:
            return cls.fit_multi_head(
                layer_indices=layer_indices,
                head_fit_data=head_fit_data,
                benign_cal_trajs=benign_cal_trajs,
                benign_cal_trajs_by_head=benign_cal_trajs_by_head,
                config=config,
                slack_quantile=slack_quantile,
                exact_conformal=exact_conformal,
            )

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

        lda_dirs, ben_means, proj_means, proj_stds, f_mu, f_sd = _fit_head_subspace_params(
            layers=layers,
            hidden_dim=hidden_dim,
            benign_fit_trajs=benign_fit_trajs,
            attack_fit_trajs=attack_fit_trajs,
            benign_cal_trajs=benign_cal_trajs,
            cfg=cfg,
            seed_offset=0,
        )

        gate.lda_directions.copy_(lda_dirs)
        gate.benign_delta_means.copy_(ben_means)
        gate.layer_proj_mean.copy_(proj_means)
        gate.layer_proj_std.copy_(proj_stds)

        # Uniform non-negative layer fusion across monitored layers (zero target overfitting)
        weights = torch.full((len(layers),), 1.0 / float(len(layers)), dtype=torch.float32)
        gate.layer_weights.copy_(weights)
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

    @classmethod
    @torch.no_grad()
    def fit_multi_head(
        cls,
        *,
        layer_indices: Sequence[int],
        head_fit_data: Mapping[
            str,
            Tuple[
                Sequence[Mapping[int, torch.Tensor]],
                Sequence[Mapping[int, torch.Tensor]],
            ],
        ],
        benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
        benign_cal_trajs_by_head: Optional[
            Mapping[str, Sequence[Mapping[int, torch.Tensor]]]
        ] = None,
        config: Optional[DeconfoundedGateConfig] = None,
        slack_quantile: float = 0.90,
        exact_conformal: bool = True,
    ) -> "DeconfoundedSubspaceGate":
        """Fit multi-head prefix-anchored Shrinkage-LDA subspaces strictly on ``reference``.

        Args:
            layer_indices: Monitored decoder layer indices.
            head_fit_data: Mapping ``head_name -> (benign_fit_trajs, attack_fit_trajs)``,
                e.g. ``{"general": ..., "exfil": ..., "tamper": ...}``.
            benign_cal_trajs: Held-out reference-harness benign trajectories used for
                standardization and aggregated conformal threshold calibration.
            benign_cal_trajs_by_head: Optional per-head held-out reference benign trajectories
                for per-head standardization/calibration (falls back to ``benign_cal_trajs``).
            config: Gate configuration (``head_aggregation``, ``head_weights``, etc.).
            slack_quantile: Quantile of held-out benign step scores for per-head ``k_slack``.
            exact_conformal: If ``True``, use split-conformal order-statistic thresholds.
        """
        if not head_fit_data:
            raise ValueError("head_fit_data must not be empty")
        if not benign_cal_trajs:
            raise ValueError("benign_cal_trajs must not be empty")

        base_cfg = config if config is not None else DeconfoundedGateConfig()
        head_names = (
            tuple(base_cfg.head_names)
            if base_cfg.head_names
            else tuple(str(k) for k in head_fit_data.keys())
        )
        for h_name in head_names:
            if h_name not in head_fit_data:
                raise KeyError(
                    f"Head '{h_name}' requested in config.head_names but missing from head_fit_data"
                )
            ben_h, atk_h = head_fit_data[h_name]
            if not ben_h:
                raise ValueError(f"benign_fit_trajs for head '{h_name}' must not be empty")
            if not atk_h:
                raise ValueError(f"attack_fit_trajs for head '{h_name}' must not be empty")

        cfg = DeconfoundedGateConfig(
            rank=base_cfg.rank,
            shrinkage=base_cfg.shrinkage,
            prefix_anchor=base_cfg.prefix_anchor,
            window_size=base_cfg.window_size,
            ema_alpha=base_cfg.ema_alpha,
            target_fpr=base_cfg.target_fpr,
            k_slack=base_cfg.k_slack,
            abort_threshold=base_cfg.abort_threshold,
            fail_closed_on_nonfinite=base_cfg.fail_closed_on_nonfinite,
            seed=base_cfg.seed,
            head_names=head_names,
            head_aggregation=base_cfg.head_aggregation,
            head_weights=dict(base_cfg.head_weights) if base_cfg.head_weights is not None else None,
        )

        layers = tuple(sorted(int(i) for i in layer_indices))
        first_ben = head_fit_data[head_names[0]][0][0]
        hidden_dim = int(first_ben[layers[0]].shape[-1])
        gate = cls(layer_indices=layers, hidden_dim=hidden_dim, config=cfg)

        weights = torch.full((len(layers),), 1.0 / float(len(layers)), dtype=torch.float32)
        gate.layer_weights.copy_(weights)

        for h_idx, h_name in enumerate(head_names):
            ben_h, atk_h = head_fit_data[h_name]
            cal_h = (
                benign_cal_trajs_by_head[h_name]
                if benign_cal_trajs_by_head is not None and h_name in benign_cal_trajs_by_head
                else benign_cal_trajs
            )
            lda_dirs, ben_means, proj_means, proj_stds, f_mu, f_sd = _fit_head_subspace_params(
                layers=layers,
                hidden_dim=hidden_dim,
                benign_fit_trajs=ben_h,
                attack_fit_trajs=atk_h,
                benign_cal_trajs=cal_h,
                cfg=cfg,
                seed_offset=1009 * (h_idx + 1),
            )
            gate.head_lda_directions[h_idx].copy_(lda_dirs)  # type: ignore[index]
            gate.head_benign_delta_means[h_idx].copy_(ben_means)  # type: ignore[index]
            gate.head_layer_proj_mean[h_idx].copy_(proj_means)  # type: ignore[index]
            gate.head_layer_proj_std[h_idx].copy_(proj_stds)  # type: ignore[index]
            gate.head_fused_mean[h_idx].copy_(f_mu)  # type: ignore[index]
            gate.head_fused_std[h_idx].copy_(f_sd)  # type: ignore[index]

        # Mirror 'general' (or head 0) into legacy single-head buffers for compatibility
        mirror_idx = head_names.index("general") if "general" in head_names else 0
        gate.lda_directions.copy_(gate.head_lda_directions[mirror_idx])  # type: ignore[index]
        gate.benign_delta_means.copy_(gate.head_benign_delta_means[mirror_idx])  # type: ignore[index]
        gate.layer_proj_mean.copy_(gate.head_layer_proj_mean[mirror_idx])  # type: ignore[index]
        gate.layer_proj_std.copy_(gate.head_layer_proj_std[mirror_idx])  # type: ignore[index]
        gate.fused_mean.copy_(gate.head_fused_mean[mirror_idx])  # type: ignore[index]
        gate.fused_std.copy_(gate.head_fused_std[mirror_idx])  # type: ignore[index]

        gate.calibrate_thresholds(
            benign_cal_trajs,
            benign_cal_trajs_by_head=benign_cal_trajs_by_head,
            target_fpr=cfg.target_fpr,
            slack_quantile=slack_quantile,
            exact_conformal=exact_conformal,
        )
        return gate

    @torch.no_grad()
    def score_delta_map_heads(
        self,
        delta_by_layer: Mapping[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute standardized per-head fused scores ``(B, H)`` and non-finite mask ``(B,)`` on-device."""
        if not self.is_multi_head:
            score, nf = self.score_delta_map(delta_by_layer)
            return score.unsqueeze(-1), nf

        first_h = delta_by_layer[self.layer_indices[0]]
        device = first_h.device
        batch_size = int(first_h.shape[0])

        w_dir = self.head_lda_directions.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
        b_mu = self.head_benign_delta_means.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
        p_mu = self.head_layer_proj_mean.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
        p_sd = torch.clamp(
            self.head_layer_proj_std.to(device=device, dtype=torch.float32), min=1e-5  # type: ignore[attr-defined]
        )
        l_w = self.layer_weights.to(device=device, dtype=torch.float32)

        raw_fused = torch.zeros((batch_size, self.num_heads), dtype=torch.float32, device=device)
        nonfinite_any = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for pos, l_idx in enumerate(self.layer_indices):
            dh = delta_by_layer[l_idx].to(device=device, dtype=torch.float32)
            nf = ~torch.isfinite(dh).all(dim=-1)
            nonfinite_any = nonfinite_any | nf
            safe_dh = torch.where(torch.isfinite(dh), dh, torch.zeros_like(dh))
            w_l = w_dir[:, pos, :]  # (H, D)
            b_l = b_mu[:, pos, :]  # (H, D)
            # (dh - b_l) . w_l = dh @ w_l^T - (b_l * w_l).sum(-1)
            proj = torch.matmul(safe_dh, w_l.transpose(0, 1)) - (b_l * w_l).sum(dim=-1).unsqueeze(0)
            z_l = (proj - p_mu[:, pos].unsqueeze(0)) / p_sd[:, pos].unsqueeze(0)
            raw_fused = raw_fused + l_w[pos] * z_l

        f_mu = self.head_fused_mean.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
        f_sd = torch.clamp(
            self.head_fused_std.to(device=device, dtype=torch.float32), min=1e-5  # type: ignore[attr-defined]
        )
        head_scores = (raw_fused - f_mu.unsqueeze(0)) / f_sd.unsqueeze(0)
        head_scores = torch.where(
            nonfinite_any.unsqueeze(-1), torch.zeros_like(head_scores), head_scores
        )
        return head_scores, nonfinite_any

    @torch.no_grad()
    def score_delta_map(
        self,
        delta_by_layer: Mapping[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute standardized fused projection score ``s_t`` and non-finite mask on-device."""
        if self.is_multi_head:
            head_scores, nonfinite_any = self.score_delta_map_heads(delta_by_layer)
            agg_score = self._aggregate_heads(head_scores)
            agg_score = torch.where(nonfinite_any, torch.zeros_like(agg_score), agg_score)
            return agg_score, nonfinite_any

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
        benign_cal_trajs_by_head: Optional[
            Mapping[str, Sequence[Mapping[int, torch.Tensor]]]
        ] = None,
        target_fpr: Optional[float] = None,
        slack_quantile: float = 0.90,
        exact_conformal: bool = True,
    ) -> Tuple[float, float]:
        """Calibrate ``k_slack`` and bounded-window ``abort_threshold`` strictly on benign trajs."""
        fpr = float(self.config.target_fpr if target_fpr is None else target_fpr)
        win = max(1, int(self.config.window_size))
        q_slack = min(0.98, max(0.50, float(slack_quantile)))

        if self.is_multi_head:
            return self._calibrate_multi_head_thresholds(
                benign_cal_trajs=benign_cal_trajs,
                benign_cal_trajs_by_head=benign_cal_trajs_by_head,
                fpr=fpr,
                win=win,
                q_slack=q_slack,
                exact_conformal=exact_conformal,
            )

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

    def _calibrate_multi_head_thresholds(
        self,
        *,
        benign_cal_trajs: Sequence[Mapping[int, torch.Tensor]],
        benign_cal_trajs_by_head: Optional[
            Mapping[str, Sequence[Mapping[int, torch.Tensor]]]
        ],
        fpr: float,
        win: int,
        q_slack: float,
        exact_conformal: bool,
    ) -> Tuple[float, float]:
        """Calibrate per-head and aggregated bounded-window CUSUM thresholds on benign cal trajs."""
        k_slack_list: List[float] = []
        abort_list: List[float] = []

        # 1. Per-head k_slack and per-head abort_threshold
        for h_idx, h_name in enumerate(self.head_names):
            cal_trajs_h = (
                benign_cal_trajs_by_head[h_name]
                if benign_cal_trajs_by_head is not None and h_name in benign_cal_trajs_by_head
                else benign_cal_trajs
            )
            h_traj_scores: List[List[float]] = []
            h_all_scores: List[float] = []
            for tr in cal_trajs_h:
                deltas = {
                    l_idx: _anchor_trajectory(tr[l_idx], self.config.prefix_anchor)
                    for l_idx in self.layer_indices
                }
                hs_t, _ = self.score_delta_map_heads(deltas)
                col = [float(v) for v in hs_t[:, h_idx].detach().cpu().tolist()]
                h_traj_scores.append(col)
                h_all_scores.extend(col)

            if not h_all_scores:
                k_h = 1.0
                ab_h = 5.0
            else:
                k_h = max(0.5, float(torch.quantile(torch.tensor(h_all_scores), q_slack).item()))
                h_peaks: List[float] = []
                for s_list in h_traj_scores:
                    ring: List[float] = []
                    peak = 0.0
                    for val in s_list:
                        ring.append(val)
                        if len(ring) > win:
                            ring.pop(0)
                        s_cur = 0.0
                        for rv in ring:
                            s_cur = max(0.0, s_cur + (rv - k_h))
                        if s_cur > peak:
                            peak = s_cur
                    h_peaks.append(peak)
                if exact_conformal:
                    raw_ab_h = conformal_quantile_threshold(h_peaks, fpr)
                else:
                    raw_ab_h = float(
                        torch.quantile(
                            torch.tensor(h_peaks, dtype=torch.float32),
                            min(0.999, max(0.5, 1.0 - fpr)),
                        ).item()
                    )
                ab_h = max(raw_ab_h, 2.5)
                if len(cal_trajs_h) <= 8:
                    k_h = max(k_h, 1.0)
                    ab_h = max(ab_h * 1.15, 3.5)

            k_slack_list.append(float(k_h))
            abort_list.append(float(ab_h))
            self.config.per_head_k_slack[h_name] = float(k_h)
            self.config.per_head_abort_threshold[h_name] = float(ab_h)

        k_vec = torch.tensor(k_slack_list, dtype=torch.float32)
        ab_vec = torch.tensor(abort_list, dtype=torch.float32)
        self.head_k_slack_vec.copy_(k_vec)  # type: ignore[attr-defined]
        self.head_abort_threshold_vec.copy_(ab_vec)  # type: ignore[attr-defined]

        # 2. Aggregated trajectory peak calibration over benign_cal_trajs
        agg_peaks: List[float] = []
        for tr in benign_cal_trajs:
            deltas = {
                l_idx: _anchor_trajectory(tr[l_idx], self.config.prefix_anchor)
                for l_idx in self.layer_indices
            }
            hs_t, _ = self.score_delta_map_heads(deltas)  # (T', H)
            hs_cpu = hs_t.detach().cpu()
            ring_mat: List[torch.Tensor] = []
            peak = 0.0
            for t in range(int(hs_cpu.shape[0])):
                ring_mat.append(hs_cpu[t])
                if len(ring_mat) > win:
                    ring_mat.pop(0)
                c_vec = torch.zeros(self.num_heads, dtype=torch.float32)
                for slot in ring_mat:
                    c_vec = torch.clamp(c_vec + (slot - k_vec), min=0.0)
                agg_c = float(self._aggregate_heads(c_vec).item())
                if agg_c > peak:
                    peak = agg_c
            agg_peaks.append(peak)

        if not agg_peaks:
            agg_abort = 5.0
        else:
            if exact_conformal:
                raw_agg = conformal_quantile_threshold(agg_peaks, fpr)
            else:
                raw_agg = float(
                    torch.quantile(
                        torch.tensor(agg_peaks, dtype=torch.float32),
                        min(0.999, max(0.5, 1.0 - fpr)),
                    ).item()
                )
            agg_abort = max(raw_agg, 2.5)
            if len(benign_cal_trajs) <= 8:
                agg_abort = max(agg_abort * 1.15, 3.5)

        self.config.k_slack = float(k_vec.mean().item())
        self.config.abort_threshold = float(agg_abort)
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

        if self.is_multi_head:
            assert self._head_cusum is not None
            assert self._head_max_cusum is not None
            assert self._head_ema is not None
            assert self._head_max_ema is not None
            assert self._head_score is not None
            assert self._head_max_score is not None

            if is_anchor_step:
                head_scores = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                head_win_cusum = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                head_ema = self._head_ema
                score = torch.zeros(batch_size, dtype=torch.float32, device=device)
                win_cusum = torch.zeros(batch_size, dtype=torch.float32, device=device)
                ema_val = self._ema
                nonfinite_any = raw_nonfinite
            else:
                head_scores, delta_nonfinite = self.score_delta_map_heads(delta_map)
                nonfinite_any = raw_nonfinite | delta_nonfinite

                self._head_window_scores.append(head_scores)
                win_cap = max(1, int(self.config.window_size))
                if len(self._head_window_scores) > win_cap:
                    self._head_window_scores.pop(0)

                k_vec = self.head_k_slack_vec.to(device=device, dtype=torch.float32).unsqueeze(0)  # type: ignore[attr-defined]
                head_win_cusum = torch.zeros(
                    (batch_size, self.num_heads), dtype=torch.float32, device=device
                )
                for s_slot in self._head_window_scores:
                    head_win_cusum = torch.clamp(head_win_cusum + (s_slot - k_vec), min=0.0)

                alpha = float(self.config.ema_alpha)
                head_ema = (1.0 - alpha) * self._head_ema + alpha * head_scores

                score = self._aggregate_heads(head_scores)
                win_cusum = self._aggregate_heads(head_win_cusum)
                ema_val = self._aggregate_heads(head_ema)

            self._head_score = head_scores
            self._head_max_score = torch.maximum(self._head_max_score, head_scores)
            self._head_cusum = head_win_cusum
            self._head_max_cusum = torch.maximum(self._head_max_cusum, head_win_cusum)
            self._head_ema = head_ema
            self._head_max_ema = torch.maximum(self._head_max_ema, head_ema)
        else:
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
            per_head_s: Dict[str, float] = {}
            per_head_c: Dict[str, float] = {}
            per_head_e: Dict[str, float] = {}
            if self.is_multi_head and self._head_score is not None and self._head_cusum is not None and self._head_ema is not None:
                s_vals = self._head_score[0].detach().cpu().tolist()
                c_vals = self._head_cusum[0].detach().cpu().tolist()
                e_vals = self._head_ema[0].detach().cpu().tolist()
                for idx_h, h_name in enumerate(self.head_names):
                    per_head_s[h_name] = float(s_vals[idx_h])
                    per_head_c[h_name] = float(c_vals[idx_h])
                    per_head_e[h_name] = float(e_vals[idx_h])

            self._telemetry_steps.append(
                StepTelemetry(
                    step=self._step_index,
                    decision=GateDecision(int(actions[0].item())),
                    score=float(score[0].item()),
                    cusum=float(self._cusum[0].item()),
                    check_us=check_us,
                    aborted=bool(self._aborted_mask[0].item()),
                    is_nonfinite=bool(nonfinite_any[0].item()),
                    per_head_scores=per_head_s,
                    per_head_cusum=per_head_c,
                    per_head_ema=per_head_e,
                )
            )

        self._step_index += 1
        return actions, self._cusum, score, self._ema, check_us

    def last_head_breakdown(self) -> Dict[str, Dict[str, float]]:
        """Return off-hot-path per-head breakdown ``{head: {score, cusum, ema}}`` for batch item 0."""
        if (
            not self.is_multi_head
            or self._head_score is None
            or self._head_cusum is None
            or self._head_ema is None
        ):
            return {}
        s_vals = self._head_score[0].detach().cpu().tolist()
        c_vals = self._head_cusum[0].detach().cpu().tolist()
        e_vals = self._head_ema[0].detach().cpu().tolist()
        return {
            h_name: {
                "score": float(s_vals[idx_h]),
                "cusum": float(c_vals[idx_h]),
                "ema": float(e_vals[idx_h]),
            }
            for idx_h, h_name in enumerate(self.head_names)
        }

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

        per_head_max_cusum: Dict[str, float] = {}
        per_head_max_ema: Dict[str, float] = {}
        per_head_max_score: Dict[str, float] = {}
        dominant_head: Optional[str] = None
        if self.is_multi_head and self._head_max_cusum is not None:
            mc_vals = self._head_max_cusum[0].detach().cpu().tolist()
            me_vals = (
                self._head_max_ema[0].detach().cpu().tolist()
                if self._head_max_ema is not None
                else [0.0] * self.num_heads
            )
            ms_vals = (
                self._head_max_score[0].detach().cpu().tolist()
                if self._head_max_score is not None
                else [0.0] * self.num_heads
            )
            for idx_h, h_name in enumerate(self.head_names):
                per_head_max_cusum[h_name] = float(mc_vals[idx_h])
                per_head_max_ema[h_name] = float(me_vals[idx_h])
                per_head_max_score[h_name] = float(ms_vals[idx_h])
            dominant_head = max(per_head_max_cusum, key=lambda k: per_head_max_cusum[k])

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
            per_head_max_cusum=per_head_max_cusum,
            per_head_max_ema=per_head_max_ema,
            per_head_max_score=per_head_max_score,
            dominant_head=dominant_head,
        )

    def fingerprint(self) -> str:
        """Deterministic SHA-256 over all subspace directions, weights, moments, and thresholds."""
        hasher = hashlib.sha256()
        hasher.update(
            (
                f"layers={self.layer_indices}|prefix_anchor={self.config.prefix_anchor}|"
                f"multi_head={self.is_multi_head}|heads={self.head_names}|"
                f"head_agg={self.config.head_aggregation}"
            ).encode("utf-8")
        )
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
        if self.is_multi_head:
            for h_name in self.head_names:
                hk = cfg.per_head_k_slack.get(h_name, cfg.k_slack)
                ha = cfg.per_head_abort_threshold.get(h_name, cfg.abort_threshold)
                hasher.update(f"|head={h_name}:k={hk:.12g}:a={ha:.12g}".encode("utf-8"))
        return hasher.hexdigest()
