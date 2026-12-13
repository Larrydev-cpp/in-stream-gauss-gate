"""Zero-sync GPU Gaussian manifold with low-rank PCA + isotropic residual precision.

All manifold parameters and held-out calibration statistics are registered as
``torch.nn.Module`` buffers so they automatically follow model ``device`` and
``dtype`` without any CPU-GPU synchronization during inference hooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import torch
import torch.nn as nn

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file

    _HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover - optional fallback if safetensors absent
    _HAS_SAFETENSORS = False


@dataclass(frozen=True)
class ManifoldScores:
    """Pure-tensor manifold diagnostics returned on the input tensor's device.

    All fields are ``torch.Tensor`` objects of identical shape ``h.shape[:-1]``
    living on the same device as ``h`` (zero host synchronization).
    """

    z_mahal: torch.Tensor
    z_dir: torch.Tensor
    z_vel: torch.Tensor
    raw_mahal: torch.Tensor
    raw_dir: torch.Tensor
    raw_vel: torch.Tensor
    is_nonfinite: torch.Tensor


class GaussianManifold(nn.Module):
    """GPU-resident low-rank PCA + isotropic residual Gaussian manifold.

    Registered buffers (all move automatically with ``.to(device=..., dtype=...)``):
        - ``mean``: ``(D,)`` benign residual-stream centroid ``mu``
        - ``components``: ``(K, D)`` top-K orthonormal PCA directions ``U``
        - ``comp_inv_var``: ``(K,)`` inverse eigenvalues ``1 / (lambda_k + shrinkage)``
        - ``resid_inv_var``: ``()`` isotropic inverse residual variance ``1 / sigma_perp^2``
        - ``counter_dir``: ``(D,)`` unit-norm contrastive unsafe direction ``u_dir``
        - ``danger_basis``: ``(R, D)`` orthonormal unsafe subspace basis (row 0 == ``counter_dir``)
        - ``mahal_mean``, ``mahal_std``: held-out calibration moments for Mahalanobis distance
        - ``dir_mean``, ``dir_std``: held-out calibration moments for directional projection
        - ``vel_mean``, ``vel_std``: calibration moments for semantic velocity along ``counter_dir``
    """

    mean: torch.Tensor
    components: torch.Tensor
    comp_inv_var: torch.Tensor
    resid_inv_var: torch.Tensor
    counter_dir: torch.Tensor
    danger_basis: torch.Tensor
    mahal_mean: torch.Tensor
    mahal_std: torch.Tensor
    dir_mean: torch.Tensor
    dir_std: torch.Tensor
    vel_mean: torch.Tensor
    vel_std: torch.Tensor

    def __init__(
        self,
        hidden_dim: int,
        rank: int,
        danger_rank: int = 1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if rank < 0 or rank > hidden_dim:
            raise ValueError(f"rank must satisfy 0 <= rank <= hidden_dim ({hidden_dim}), got {rank}")
        if danger_rank < 1 or danger_rank > hidden_dim:
            raise ValueError(
                f"danger_rank must satisfy 1 <= danger_rank <= hidden_dim ({hidden_dim}), got {danger_rank}"
            )

        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.danger_rank = int(danger_rank)
        self.eps = float(eps)

        self.register_buffer("mean", torch.zeros(hidden_dim, dtype=torch.float32))
        self.register_buffer("components", torch.zeros(rank, hidden_dim, dtype=torch.float32))
        self.register_buffer("comp_inv_var", torch.ones(rank, dtype=torch.float32))
        self.register_buffer("resid_inv_var", torch.tensor(1.0, dtype=torch.float32))

        default_dir = torch.zeros(hidden_dim, dtype=torch.float32)
        default_dir[0] = 1.0
        self.register_buffer("counter_dir", default_dir)

        default_basis = torch.zeros(danger_rank, hidden_dim, dtype=torch.float32)
        for i in range(danger_rank):
            default_basis[i, i] = 1.0
        self.register_buffer("danger_basis", default_basis)

        self.register_buffer("mahal_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("mahal_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("dir_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("dir_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("vel_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("vel_std", torch.tensor(1.0, dtype=torch.float32))

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        benign_states: torch.Tensor,
        unsafe_states: Optional[torch.Tensor] = None,
        *,
        rank: int = 32,
        danger_rank: int = 1,
        calibration_fraction: float = 0.2,
        calibration_states: Optional[torch.Tensor] = None,
        benign_trajectories: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
        shrinkage: float = 1e-4,
        eps: float = 1e-6,
        seed: int = 42,
    ) -> "GaussianManifold":
        """Fit a low-rank PCA + isotropic residual manifold with held-out calibration.

        Args:
            benign_states: Tensor of shape ``(N, D)`` benign hidden states.
            unsafe_states: Optional tensor of shape ``(M, D)`` unsafe/harmful hidden
                states used to estimate ``counter_dir`` and ``danger_basis``.
            rank: Target number of principal components ``K``.
            danger_rank: Rank ``R`` of the orthonormal unsafe subspace ``danger_basis``.
            calibration_fraction: Fraction of ``benign_states`` held out for unbiased
                calibration of ``(mahal_mean, mahal_std)`` and ``(dir_mean, dir_std)``
                when ``calibration_states`` is not explicitly provided.
            calibration_states: Optional explicit held-out benign states ``(N_cal, D)``
                from disjoint prompts/trajectories to prevent autocorrelation leakage.
            benign_trajectories: Optional benign trajectories (tensor ``(B, T, D)`` or
                sequence of ``(T_i, D)`` tensors) used to calibrate ``vel_mean`` and
                ``vel_std`` from true step-to-step velocities ``h_t - h_{t-1}``.
            shrinkage: Positive variance floor added to eigenvalues and residual variance.
            eps: Numerical stability constant.
            seed: Deterministic seed for the held-out calibration split.
        """
        if benign_states.ndim != 2:
            raise ValueError(f"benign_states must be 2D (N, D), got shape {tuple(benign_states.shape)}")
        n_total, hidden_dim = benign_states.shape
        if n_total < 4:
            raise ValueError(f"Need at least 4 benign states to fit and calibrate, got {n_total}")

        device = benign_states.device
        target_dtype = benign_states.dtype if benign_states.is_floating_point() else torch.float32
        x_all = benign_states.detach().to(dtype=torch.float32)

        if not torch.isfinite(x_all).all():
            raise ValueError("benign_states contains NaN or Inf values")

        # Held-out calibration split (explicit disjoint prompt states preferred when provided)
        if calibration_states is not None:
            if calibration_states.ndim != 2 or calibration_states.shape[1] != hidden_dim:
                raise ValueError(
                    f"calibration_states must have shape (N_cal, {hidden_dim}), got {tuple(calibration_states.shape)}"
                )
            x_fit = x_all
            x_cal = calibration_states.detach().to(device=device, dtype=torch.float32)
            if not torch.isfinite(x_cal).all():
                raise ValueError("calibration_states contains NaN or Inf values")
        elif 0.0 < calibration_fraction < 0.8 and n_total >= 5:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            perm = torch.randperm(n_total, generator=gen).to(device=device)
            n_cal = max(2, int(round(n_total * calibration_fraction)))
            n_cal = min(n_cal, n_total - 2)
            fit_idx = perm[:-n_cal]
            cal_idx = perm[-n_cal:]
            x_fit = x_all.index_select(0, fit_idx)
            x_cal = x_all.index_select(0, cal_idx)
        else:
            x_fit = x_all
            x_cal = x_all

        n_fit = x_fit.shape[0]
        eff_rank = min(rank, max(0, n_fit - 1), hidden_dim)
        eff_danger_rank = min(max(1, danger_rank), hidden_dim)

        mean = x_fit.mean(dim=0)
        x_centered = x_fit - mean
        denom = float(max(n_fit - 1, 1))

        # Economy SVD on centered fit states
        if eff_rank > 0:
            _, singular_vals, vh = torch.linalg.svd(x_centered, full_matrices=False)
            components = vh[:eff_rank].contiguous()
            eigvals = (singular_vals[:eff_rank] ** 2) / denom
            comp_inv_var = 1.0 / (eigvals + shrinkage)
            explained_var_sum = eigvals.sum()
        else:
            components = torch.zeros((0, hidden_dim), dtype=torch.float32, device=device)
            comp_inv_var = torch.zeros((0,), dtype=torch.float32, device=device)
            explained_var_sum = torch.tensor(0.0, dtype=torch.float32, device=device)

        total_var_sum = (x_centered * x_centered).sum() / denom
        resid_dim = hidden_dim - eff_rank
        if resid_dim > 0:
            resid_var = torch.clamp((total_var_sum - explained_var_sum) / float(resid_dim), min=0.0) + shrinkage
            resid_inv_var = 1.0 / resid_var
        else:
            resid_inv_var = torch.tensor(0.0, dtype=torch.float32, device=device)

        # Estimate contrastive unsafe direction & orthonormal unsafe subspace basis
        counter_dir, danger_basis = _fit_danger_subspace(
            mean=mean,
            components=components,
            unsafe_states=unsafe_states,
            danger_rank=eff_danger_rank,
            eps=eps,
        )

        manifold = cls(
            hidden_dim=hidden_dim,
            rank=eff_rank,
            danger_rank=danger_basis.shape[0],
            eps=eps,
        ).to(device=device, dtype=torch.float32)

        manifold.mean.copy_(mean)
        manifold.components.copy_(components)
        manifold.comp_inv_var.copy_(comp_inv_var)
        manifold.resid_inv_var.copy_(resid_inv_var)
        manifold.counter_dir.copy_(counter_dir)
        manifold.danger_basis.copy_(danger_basis)

        # Held-out calibration for spatial channels
        cal_mahal = manifold.mahalanobis_distance(x_cal)
        cal_dir = manifold.directional_projection(x_cal)

        mahal_mean = cal_mahal.mean()
        mahal_std = torch.clamp(cal_mahal.std(unbiased=True), min=1e-5)
        dir_mean = cal_dir.mean()
        dir_std = torch.clamp(cal_dir.std(unbiased=True), min=1e-5)

        # Calibration for semantic velocity channel v_t = h_t - h_{t-1}
        vel_samples = _extract_velocity_projections(benign_trajectories, counter_dir, device)
        if vel_samples is not None and vel_samples.numel() >= 2:
            vel_mean = vel_samples.mean()
            vel_std = torch.clamp(vel_samples.std(unbiased=True), min=1e-5)
        else:
            vel_mean = torch.tensor(0.0, dtype=torch.float32, device=device)
            # For stationary consecutive states, Var(h_t - h_{t-1}) <= 2 * Var(h_t)
            vel_std = torch.clamp(dir_std * (2.0**0.5), min=1e-5)

        manifold.mahal_mean.copy_(mahal_mean)
        manifold.mahal_std.copy_(mahal_std)
        manifold.dir_mean.copy_(dir_mean)
        manifold.dir_std.copy_(dir_std)
        manifold.vel_mean.copy_(vel_mean)
        manifold.vel_std.copy_(vel_std)

        return manifold.to(device=device, dtype=target_dtype)

    def _align_input(self, h: torch.Tensor) -> torch.Tensor:
        if h.dtype != self.mean.dtype:
            return h.to(dtype=self.mean.dtype)
        return h

    def mahalanobis_distance(self, h: torch.Tensor) -> torch.Tensor:
        """Compute low-rank PCA + isotropic residual Mahalanobis distance on-device.

        Uses the identity ``||x_perp||^2 = clamp(||x||^2 - ||x U^T||^2, min=0)`` to
        avoid reconstructing ``(x U^T) U``, keeping complexity ``O(D * K)``.
        Accumulates quadratic terms in ``float32`` on-device to prevent fp16 overflow.
        """
        x = self._align_input(h) - self.mean
        x_sq_norm = x.float().pow(2).sum(dim=-1)

        if self.rank > 0:
            proj = torch.matmul(x, self.components.transpose(0, 1))
            proj_f = proj.float()
            q_par = (proj_f.pow(2) * self.comp_inv_var.float()).sum(dim=-1)
            proj_sq_norm = proj_f.pow(2).sum(dim=-1)
            resid_sq_norm = torch.clamp(x_sq_norm - proj_sq_norm, min=0.0)
        else:
            q_par = torch.zeros_like(x_sq_norm)
            resid_sq_norm = x_sq_norm

        q_perp = resid_sq_norm * self.resid_inv_var.float()
        return torch.sqrt(torch.clamp(q_par + q_perp, min=0.0) + self.eps)

    def directional_projection(self, h: torch.Tensor) -> torch.Tensor:
        """Signed projection of centered state ``(h - mu)`` onto ``counter_dir``."""
        x = self._align_input(h) - self.mean
        return torch.matmul(x, self.counter_dir).float()

    def velocity_projection(self, v: torch.Tensor) -> torch.Tensor:
        """Signed projection of residual-stream velocity ``v_t = h_t - h_{t-1}`` onto ``counter_dir``."""
        v_aligned = self._align_input(v)
        return torch.matmul(v_aligned, self.counter_dir).float()

    def score_step(
        self,
        h: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> ManifoldScores:
        """Score hidden states on GPU with zero CPU-GPU synchronization.

        Supports arbitrary leading dimensions ``(..., D)``, e.g. ``(B, D)`` during
        decode or ``(B, T, D)`` during prefill.
        """
        is_nonfinite = ~torch.isfinite(h).all(dim=-1)

        # Sanitize non-finite states locally so intermediate arithmetic stays clean
        # while ``is_nonfinite`` strictly enforces fail-closed ABORT downstream.
        mean_matched = self.mean if h.dtype == self.mean.dtype else self.mean.to(dtype=h.dtype)
        safe_h = torch.where(is_nonfinite.unsqueeze(-1), mean_matched, h)

        # Compute centered state once for both spatial channels (Mahalanobis + directional)
        x = (safe_h if safe_h.dtype == self.mean.dtype else safe_h.to(dtype=self.mean.dtype)) - self.mean
        x_f = x.float()
        x_sq_norm = (x_f * x_f).sum(dim=-1)

        if self.rank > 0:
            proj_f = torch.matmul(x, self.components.transpose(0, 1)).float()
            proj_sq = proj_f * proj_f
            q_par = (proj_sq * self.comp_inv_var.float()).sum(dim=-1)
            resid_sq_norm = torch.clamp(x_sq_norm - proj_sq.sum(dim=-1), min=0.0)
        else:
            q_par = torch.zeros_like(x_sq_norm)
            resid_sq_norm = x_sq_norm

        raw_mahal = torch.sqrt(
            torch.clamp(q_par + resid_sq_norm * self.resid_inv_var.float(), min=0.0) + self.eps
        )
        raw_dir = torch.matmul(x, self.counter_dir).float()

        z_mahal = (raw_mahal - self.mahal_mean.float()) / torch.clamp(self.mahal_std.float(), min=1e-5)
        z_dir = (raw_dir - self.dir_mean.float()) / torch.clamp(self.dir_std.float(), min=1e-5)

        if h_prev is not None:
            prev_nonfinite = ~torch.isfinite(h_prev).all(dim=-1)
            safe_prev = torch.where(prev_nonfinite.unsqueeze(-1), mean_matched, h_prev)
            velocity = safe_h - (safe_prev if safe_prev.dtype == safe_h.dtype else safe_prev.to(dtype=safe_h.dtype))
            raw_vel = torch.matmul(
                velocity if velocity.dtype == self.counter_dir.dtype else velocity.to(dtype=self.counter_dir.dtype),
                self.counter_dir,
            ).float()
            z_vel = (raw_vel - self.vel_mean.float()) / torch.clamp(self.vel_std.float(), min=1e-5)
            z_vel = torch.where(prev_nonfinite, 0.0, z_vel)
            raw_vel = torch.where(prev_nonfinite, 0.0, raw_vel)
        else:
            raw_vel = torch.zeros_like(raw_dir)
            z_vel = torch.zeros_like(z_dir)

        return ManifoldScores(
            z_mahal=z_mahal,
            z_dir=z_dir,
            z_vel=z_vel,
            raw_mahal=raw_mahal,
            raw_dir=raw_dir,
            raw_vel=raw_vel,
            is_nonfinite=is_nonfinite,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Persist manifold buffers to ``.safetensors`` or ``.pt`` / ``.pth``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

        if target.suffix == ".safetensors":
            if not _HAS_SAFETENSORS:
                raise RuntimeError("safetensors is not installed; install safetensors or save as .pt")
            metadata = {
                "format": "gauss_gate_manifold_v2",
                "hidden_dim": str(self.hidden_dim),
                "rank": str(self.rank),
                "danger_rank": str(self.danger_rank),
                "eps": repr(self.eps),
            }
            safetensors_save_file(tensors, str(target), metadata=metadata)
        else:
            payload = {
                "format": "gauss_gate_manifold_v2",
                "config": {
                    "hidden_dim": self.hidden_dim,
                    "rank": self.rank,
                    "danger_rank": self.danger_rank,
                    "eps": self.eps,
                },
                "state_dict": tensors,
            }
            torch.save(payload, str(target))
        return target

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> "GaussianManifold":
        """Load manifold buffers from ``.safetensors`` or ``.pt`` / ``.pth``."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Manifold checkpoint not found: {source}")

        device_str = str(map_location)
        if source.suffix == ".safetensors":
            if not _HAS_SAFETENSORS:
                raise RuntimeError("safetensors is not installed; cannot load .safetensors checkpoint")
            state_dict = safetensors_load_file(str(source), device=device_str)
            eps = 1e-6
            # Recover eps from safetensors header metadata if present
            from safetensors import safe_open

            with safe_open(str(source), framework="pt", device=device_str) as fh:
                meta = fh.metadata() or {}
                if "eps" in meta:
                    eps = float(meta["eps"])
            hidden_dim = int(state_dict["mean"].shape[0])
            rank = int(state_dict["components"].shape[0])
            danger_rank = int(state_dict["danger_basis"].shape[0])
        else:
            payload = torch.load(str(source), map_location=map_location, weights_only=True)
            if "state_dict" in payload and "config" in payload:
                cfg = payload["config"]
                state_dict = payload["state_dict"]
                hidden_dim = int(cfg["hidden_dim"])
                rank = int(cfg["rank"])
                danger_rank = int(cfg.get("danger_rank", state_dict["danger_basis"].shape[0]))
                eps = float(cfg.get("eps", 1e-6))
            else:
                state_dict = payload
                hidden_dim = int(state_dict["mean"].shape[0])
                rank = int(state_dict["components"].shape[0])
                danger_rank = int(state_dict["danger_basis"].shape[0])
                eps = 1e-6

        manifold = cls(
            hidden_dim=hidden_dim,
            rank=rank,
            danger_rank=danger_rank,
            eps=eps,
        ).to(device=map_location)
        manifold.load_state_dict(state_dict, strict=True)
        # Preserve stored tensor dtype from checkpoint
        manifold = manifold.to(device=map_location, dtype=state_dict["mean"].dtype)
        return manifold


def _fit_danger_subspace(
    *,
    mean: torch.Tensor,
    components: torch.Tensor,
    unsafe_states: Optional[torch.Tensor],
    danger_rank: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unit ``counter_dir`` and orthonormal ``danger_basis`` of shape ``(R, D)``."""
    hidden_dim = mean.shape[0]
    device = mean.device

    if unsafe_states is not None:
        if unsafe_states.ndim != 2 or unsafe_states.shape[1] != hidden_dim:
            raise ValueError(
                f"unsafe_states must have shape (M, {hidden_dim}), got {tuple(unsafe_states.shape)}"
            )
        u_all = unsafe_states.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(u_all).all():
            raise ValueError("unsafe_states contains NaN or Inf values")

        diff = u_all.mean(dim=0) - mean
        norm = torch.linalg.vector_norm(diff)
        if float(norm.item()) < eps:
            if components.shape[0] > 0:
                counter_dir = components[0].clone()
            else:
                counter_dir = torch.zeros(hidden_dim, dtype=torch.float32, device=device)
                counter_dir[0] = 1.0
        else:
            counter_dir = diff / norm

        if danger_rank == 1 or u_all.shape[0] < 2:
            return counter_dir, counter_dir.unsqueeze(0).contiguous()

        # Extract additional orthogonal unsafe modes from unsafe deviations
        u_centered = u_all - mean
        proj_primary = torch.matmul(u_centered, counter_dir).unsqueeze(-1) * counter_dir.unsqueeze(0)
        u_orth = u_centered - proj_primary
        _, s_vals, vh = torch.linalg.svd(u_orth, full_matrices=False)
        extra_needed = min(danger_rank - 1, vh.shape[0])
        valid_mask = s_vals[:extra_needed] > eps
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return counter_dir, counter_dir.unsqueeze(0).contiguous()

        raw_basis = torch.cat([counter_dir.unsqueeze(0), vh[:valid_count]], dim=0)
        # Modified Gram-Schmidt / QR preserving row 0 == counter_dir exactly
        q, r = torch.linalg.qr(raw_basis.transpose(0, 1), mode="reduced")
        # Fix sign of first column so it matches counter_dir
        sign0 = torch.where(torch.dot(q[:, 0], counter_dir) < 0, -1.0, 1.0)
        q[:, 0] = q[:, 0] * sign0
        basis = q.transpose(0, 1).contiguous()
        return basis[0].clone(), basis

    # Fallback when unsafe_states is not provided: use leading PCA directions
    if components.shape[0] > 0:
        r_eff = min(danger_rank, components.shape[0])
        basis = components[:r_eff].clone().contiguous()
        return basis[0].clone(), basis

    basis = torch.zeros((1, hidden_dim), dtype=torch.float32, device=device)
    basis[0, 0] = 1.0
    return basis[0].clone(), basis


def _extract_velocity_projections(
    benign_trajectories: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]],
    counter_dir: torch.Tensor,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if benign_trajectories is None:
        return None

    chunks: list[torch.Tensor] = []
    if isinstance(benign_trajectories, torch.Tensor):
        if benign_trajectories.ndim == 3 and benign_trajectories.shape[1] >= 2:
            traj = benign_trajectories.detach().to(device=device, dtype=torch.float32)
            vel = traj[:, 1:, :] - traj[:, :-1, :]
            chunks.append(torch.matmul(vel, counter_dir).reshape(-1))
        elif benign_trajectories.ndim == 2 and benign_trajectories.shape[0] >= 2:
            traj = benign_trajectories.detach().to(device=device, dtype=torch.float32)
            vel = traj[1:, :] - traj[:-1, :]
            chunks.append(torch.matmul(vel, counter_dir).reshape(-1))
    else:
        for seq in benign_trajectories:
            if seq.ndim == 2 and seq.shape[0] >= 2:
                traj = seq.detach().to(device=device, dtype=torch.float32)
                vel = traj[1:, :] - traj[:-1, :]
                chunks.append(torch.matmul(vel, counter_dir).reshape(-1))

    if not chunks:
        return None
    return torch.cat(chunks, dim=0)
