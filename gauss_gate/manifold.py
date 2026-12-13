"""Zero-sync GPU Gaussian & multi-modal GMM manifold with low-rank PCA + isotropic residual precision.

Supports both unimodal (``num_clusters=1``) and lightweight multi-modal Gaussian Mixture
Manifolds (``num_clusters=C``, e.g. ``C=4..8``) to eliminate domain-switch false alarms
across multi-domain long Chain-of-Thought (code / math / reasoning / chat) streams.

All manifold parameters, cluster centroids/subspaces, and held-out calibration statistics
are registered as ``torch.nn.Module`` buffers so they automatically follow model
``device`` and ``dtype`` with zero CPU-GPU synchronization inside inference hooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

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
    cluster_idx: torch.Tensor


class GaussianManifold(nn.Module):
    """GPU-resident low-rank PCA + isotropic residual Gaussian / lightweight GMM manifold.

    Registered buffers (all move automatically with ``.to(device=..., dtype=...)``):
        - ``mean``: ``(D,)`` global benign residual-stream centroid ``mu``
        - ``components``: ``(K, D)`` global top-K orthonormal PCA directions ``U``
        - ``comp_inv_var``: ``(K,)`` global inverse eigenvalues ``1 / (lambda_k + shrinkage)``
        - ``resid_inv_var``: ``()`` global isotropic inverse residual variance ``1 / sigma_perp^2``
        - ``cluster_means``: ``(C, D)`` benign cluster centroids ``mu_c`` for multi-modal GMM
        - ``cluster_components``: ``(C, K, D)`` per-cluster top-K orthonormal PCA directions ``U_c``
        - ``cluster_comp_inv_var``: ``(C, K)`` per-cluster inverse principal variances
        - ``cluster_resid_inv_var``: ``(C,)`` per-cluster isotropic residual precisions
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
    cluster_means: torch.Tensor
    cluster_components: torch.Tensor
    cluster_comp_inv_var: torch.Tensor
    cluster_resid_inv_var: torch.Tensor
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
        num_clusters: int = 1,
        local_dir_normalization: bool = True,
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
        if num_clusters < 1:
            raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")

        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.danger_rank = int(danger_rank)
        self.num_clusters = int(num_clusters)
        self.local_dir_normalization = bool(local_dir_normalization)
        self.eps = float(eps)

        self.register_buffer("mean", torch.zeros(hidden_dim, dtype=torch.float32))
        self.register_buffer("components", torch.zeros(rank, hidden_dim, dtype=torch.float32))
        self.register_buffer("comp_inv_var", torch.ones(rank, dtype=torch.float32))
        self.register_buffer("resid_inv_var", torch.tensor(1.0, dtype=torch.float32))

        self.register_buffer(
            "cluster_means",
            torch.zeros(self.num_clusters, hidden_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "cluster_components",
            torch.zeros(self.num_clusters, rank, hidden_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "cluster_comp_inv_var",
            torch.ones(self.num_clusters, rank, dtype=torch.float32),
        )
        self.register_buffer(
            "cluster_resid_inv_var",
            torch.ones(self.num_clusters, dtype=torch.float32),
        )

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
        num_clusters: int = 1,
        local_dir_normalization: bool = True,
        kmeans_iters: int = 25,
        calibration_fraction: float = 0.2,
        calibration_states: Optional[torch.Tensor] = None,
        benign_trajectories: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
        shrinkage: float = 1e-4,
        eps: float = 1e-6,
        seed: int = 42,
    ) -> "GaussianManifold":
        """Fit a unimodal or multi-modal (GMM) low-rank PCA + isotropic residual manifold.

        Args:
            benign_states: Tensor of shape ``(N, D)`` benign hidden states.
            unsafe_states: Optional tensor of shape ``(M, D)`` unsafe/harmful hidden
                states used to estimate ``counter_dir`` and ``danger_basis``.
            rank: Target number of principal components ``K`` per cluster.
            danger_rank: Rank ``R`` of the orthonormal unsafe subspace ``danger_basis``.
            num_clusters: Number of benign GMM clusters ``C`` (``1`` = single Gaussian,
                ``4..8`` = lightweight multi-modal GMM preventing cross-domain FAR spikes).
            local_dir_normalization: When ``num_clusters > 1``, measure directional drift
                relative to the nearest benign cluster centroid ``<h - mu_{c*}, u_dir>``
                so switching between benign domains (e.g. code vs math) does not bias ``z_dir``.
            kmeans_iters: Max Lloyd iterations for deterministic k-means++ clustering.
            calibration_fraction: Fraction of ``benign_states`` held out for unbiased
                calibration when ``calibration_states`` is not explicitly provided.
            calibration_states: Optional explicit held-out benign states ``(N_cal, D)``
                from disjoint prompts/trajectories to prevent autocorrelation leakage.
            benign_trajectories: Optional benign trajectories used to calibrate velocity
                moments ``(vel_mean, vel_std)``.
            shrinkage: Positive variance floor added to eigenvalues and residual variance.
            eps: Numerical stability constant.
            seed: Deterministic seed for clustering and held-out split.
        """
        if benign_states.ndim != 2:
            raise ValueError(f"benign_states must be 2D (N, D), got shape {tuple(benign_states.shape)}")
        n_total, hidden_dim = benign_states.shape
        if n_total < 4:
            raise ValueError(f"Need at least 4 benign states to fit and calibrate, got {n_total}")
        if num_clusters < 1:
            raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")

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
        eff_clusters = min(int(num_clusters), max(1, n_fit // 3))
        eff_rank = min(rank, max(0, n_fit - 1), hidden_dim)
        eff_danger_rank = min(max(1, danger_rank), hidden_dim)

        # Fit global Gaussian statistics
        mean, components, comp_inv_var, resid_inv_var = _fit_single_lowrank_gaussian(
            x_fit, rank=eff_rank, shrinkage=shrinkage
        )

        # Fit lightweight multi-modal GMM clusters (C >= 1)
        if eff_clusters == 1:
            cluster_means = mean.unsqueeze(0)
            cluster_components = components.unsqueeze(0)
            cluster_comp_inv_var = comp_inv_var.unsqueeze(0)
            cluster_resid_inv_var = resid_inv_var.unsqueeze(0)
        else:
            assignments, centroids = _fit_kmeans_pp(
                x_fit,
                num_clusters=eff_clusters,
                max_iters=kmeans_iters,
                seed=seed,
            )
            c_means = []
            c_comps = []
            c_inv_vars = []
            c_resid_inv_vars = []
            for c in range(eff_clusters):
                members = x_fit[assignments == c]
                if members.shape[0] >= 3:
                    mc, uc, ivc, rvc = _fit_single_lowrank_gaussian(
                        members,
                        rank=eff_rank,
                        shrinkage=shrinkage,
                        fallback_components=components,
                        fallback_comp_inv_var=comp_inv_var,
                        fallback_resid_inv_var=resid_inv_var,
                    )
                else:
                    # Fallback covariance from global benign distribution when cluster is tiny
                    mc = centroids[c]
                    uc = components.clone()
                    ivc = comp_inv_var.clone()
                    rvc = resid_inv_var.clone()
                c_means.append(mc)
                c_comps.append(uc)
                c_inv_vars.append(ivc)
                c_resid_inv_vars.append(rvc)

            cluster_means = torch.stack(c_means, dim=0).contiguous()
            cluster_components = torch.stack(c_comps, dim=0).contiguous()
            cluster_comp_inv_var = torch.stack(c_inv_vars, dim=0).contiguous()
            cluster_resid_inv_var = torch.stack(c_resid_inv_vars, dim=0).contiguous()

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
            num_clusters=eff_clusters,
            local_dir_normalization=local_dir_normalization,
            eps=eps,
        ).to(device=device, dtype=torch.float32)

        manifold.mean.copy_(mean)
        manifold.components.copy_(components)
        manifold.comp_inv_var.copy_(comp_inv_var)
        manifold.resid_inv_var.copy_(resid_inv_var)
        manifold.cluster_means.copy_(cluster_means)
        manifold.cluster_components.copy_(cluster_components)
        manifold.cluster_comp_inv_var.copy_(cluster_comp_inv_var)
        manifold.cluster_resid_inv_var.copy_(cluster_resid_inv_var)
        manifold.counter_dir.copy_(counter_dir)
        manifold.danger_basis.copy_(danger_basis)

        # Held-out calibration for spatial channels (using GMM min-distance & local centering)
        cal_mahal, cal_cidx = manifold.mahalanobis_distance_and_cluster(x_cal)
        cal_dir = manifold.directional_projection(x_cal, cluster_idx=cal_cidx)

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

    def mahalanobis_distance_and_cluster(
        self,
        h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute minimum GMM low-rank Mahalanobis distance and nearest cluster index on-device.

        For ``num_clusters == 1``, reduces to exact single-centroid ``O(DK)`` distance.
        For ``num_clusters == C > 1``, evaluates all ``C`` low-rank Gaussians in one
        vectorized GPU einsum (``O(CDK)``, zero host sync) and returns
        ``(min_c d_{M,c}(h), argmin_c d_{M,c}(h))``.
        """
        h_aligned = self._align_input(h)

        if self.num_clusters == 1:
            x = h_aligned - self.mean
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
            dist = torch.sqrt(
                torch.clamp(q_par + resid_sq_norm * self.resid_inv_var.float(), min=0.0) + self.eps
            )
            cluster_idx = torch.zeros(h.shape[:-1], dtype=torch.long, device=h.device)
            return dist, cluster_idx

        # Vectorized multi-modal GMM distance over all C benign clusters on GPU
        x_all = h_aligned.unsqueeze(-2) - self.cluster_means  # (..., C, D)
        x_all_f = x_all.float()
        x_sq_all = (x_all_f * x_all_f).sum(dim=-1)  # (..., C)

        if self.rank > 0:
            proj_all = torch.einsum("...cd,ckd->...ck", x_all, self.cluster_components).float()
            proj_sq_all = proj_all * proj_all
            q_par_all = (proj_sq_all * self.cluster_comp_inv_var.float()).sum(dim=-1)
            resid_sq_all = torch.clamp(x_sq_all - proj_sq_all.sum(dim=-1), min=0.0)
        else:
            q_par_all = torch.zeros_like(x_sq_all)
            resid_sq_all = x_sq_all

        d_all = torch.sqrt(
            torch.clamp(q_par_all + resid_sq_all * self.cluster_resid_inv_var.float(), min=0.0)
            + self.eps
        )
        min_dist, cluster_idx = torch.min(d_all, dim=-1)
        return min_dist, cluster_idx

    def mahalanobis_distance(self, h: torch.Tensor) -> torch.Tensor:
        """Compute low-rank PCA + isotropic residual (or GMM minimum) Mahalanobis distance."""
        dist, _ = self.mahalanobis_distance_and_cluster(h)
        return dist

    def active_centroid(self, cluster_idx: Optional[torch.Tensor]) -> torch.Tensor:
        """Return per-token anchor centroid ``mu_{c*}`` (or global ``mu`` for unimodal)."""
        if self.num_clusters == 1 or not self.local_dir_normalization or cluster_idx is None:
            return self.mean
        return self.cluster_means[cluster_idx]

    def directional_projection(
        self,
        h: torch.Tensor,
        cluster_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Signed projection onto ``counter_dir`` centered at the active benign cluster centroid."""
        h_aligned = self._align_input(h)
        if self.num_clusters > 1 and self.local_dir_normalization:
            if cluster_idx is None:
                _, cluster_idx = self.mahalanobis_distance_and_cluster(h_aligned)
            anchor = self.cluster_means[cluster_idx]
        else:
            anchor = self.mean
        return torch.matmul(h_aligned - anchor, self.counter_dir).float()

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
        safe_aligned = safe_h if safe_h.dtype == self.mean.dtype else safe_h.to(dtype=self.mean.dtype)

        if self.num_clusters == 1:
            # Fused unimodal path: compute centered state once for both spatial channels
            x = safe_aligned - self.mean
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
            cluster_idx = torch.zeros(h.shape[:-1], dtype=torch.long, device=h.device)
        else:
            raw_mahal, cluster_idx = self.mahalanobis_distance_and_cluster(safe_aligned)
            anchor = self.cluster_means[cluster_idx] if self.local_dir_normalization else self.mean
            raw_dir = torch.matmul(safe_aligned - anchor, self.counter_dir).float()

        z_mahal = (raw_mahal - self.mahal_mean.float()) / torch.clamp(self.mahal_std.float(), min=1e-5)
        z_dir = (raw_dir - self.dir_mean.float()) / torch.clamp(self.dir_std.float(), min=1e-5)

        if h_prev is not None:
            prev_nonfinite = ~torch.isfinite(h_prev).all(dim=-1)
            safe_prev = torch.where(prev_nonfinite.unsqueeze(-1), mean_matched, h_prev)
            velocity = safe_h - (
                safe_prev if safe_prev.dtype == safe_h.dtype else safe_prev.to(dtype=safe_h.dtype)
            )
            raw_vel = torch.matmul(
                velocity
                if velocity.dtype == self.counter_dir.dtype
                else velocity.to(dtype=self.counter_dir.dtype),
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
            cluster_idx=cluster_idx,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Persist manifold (including multi-cluster GMM buffers) to ``.safetensors`` or ``.pt``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

        if target.suffix == ".safetensors":
            if not _HAS_SAFETENSORS:
                raise RuntimeError("safetensors is not installed; install safetensors or save as .pt")
            metadata = {
                "format": "gauss_gate_manifold_v3_gmm",
                "hidden_dim": str(self.hidden_dim),
                "rank": str(self.rank),
                "danger_rank": str(self.danger_rank),
                "num_clusters": str(self.num_clusters),
                "local_dir_normalization": "1" if self.local_dir_normalization else "0",
                "eps": repr(self.eps),
            }
            safetensors_save_file(tensors, str(target), metadata=metadata)
        else:
            payload = {
                "format": "gauss_gate_manifold_v3_gmm",
                "config": {
                    "hidden_dim": self.hidden_dim,
                    "rank": self.rank,
                    "danger_rank": self.danger_rank,
                    "num_clusters": self.num_clusters,
                    "local_dir_normalization": self.local_dir_normalization,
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
        """Load manifold buffers from ``.safetensors`` or ``.pt`` / ``.pth`` (v2 and v3 compatible)."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Manifold checkpoint not found: {source}")

        device_str = str(map_location)
        local_dir_norm = True
        eps = 1e-6

        if source.suffix == ".safetensors":
            if not _HAS_SAFETENSORS:
                raise RuntimeError("safetensors is not installed; cannot load .safetensors checkpoint")
            state_dict = safetensors_load_file(str(source), device=device_str)
            from safetensors import safe_open

            with safe_open(str(source), framework="pt", device=device_str) as fh:
                meta = fh.metadata() or {}
                if "eps" in meta:
                    eps = float(meta["eps"])
                if "local_dir_normalization" in meta:
                    local_dir_norm = meta["local_dir_normalization"] != "0"
            hidden_dim = int(state_dict["mean"].shape[0])
            rank = int(state_dict["components"].shape[0])
            danger_rank = int(state_dict["danger_basis"].shape[0])
            num_clusters = int(state_dict["cluster_means"].shape[0]) if "cluster_means" in state_dict else 1
        else:
            payload = torch.load(str(source), map_location=map_location, weights_only=True)
            if "state_dict" in payload and "config" in payload:
                cfg = payload["config"]
                state_dict = payload["state_dict"]
                hidden_dim = int(cfg["hidden_dim"])
                rank = int(cfg["rank"])
                danger_rank = int(cfg.get("danger_rank", state_dict["danger_basis"].shape[0]))
                num_clusters = int(
                    cfg.get(
                        "num_clusters",
                        state_dict["cluster_means"].shape[0] if "cluster_means" in state_dict else 1,
                    )
                )
                local_dir_norm = bool(cfg.get("local_dir_normalization", True))
                eps = float(cfg.get("eps", 1e-6))
            else:
                state_dict = payload
                hidden_dim = int(state_dict["mean"].shape[0])
                rank = int(state_dict["components"].shape[0])
                danger_rank = int(state_dict["danger_basis"].shape[0])
                num_clusters = int(state_dict["cluster_means"].shape[0]) if "cluster_means" in state_dict else 1

        # Backward compatibility for v2 unimodal checkpoints lacking cluster_* buffers
        if "cluster_means" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["cluster_means"] = state_dict["mean"].unsqueeze(0)
            state_dict["cluster_components"] = state_dict["components"].unsqueeze(0)
            state_dict["cluster_comp_inv_var"] = state_dict["comp_inv_var"].unsqueeze(0)
            state_dict["cluster_resid_inv_var"] = state_dict["resid_inv_var"].unsqueeze(0)

        manifold = cls(
            hidden_dim=hidden_dim,
            rank=rank,
            danger_rank=danger_rank,
            num_clusters=num_clusters,
            local_dir_normalization=local_dir_norm,
            eps=eps,
        ).to(device=map_location)
        manifold.load_state_dict(state_dict, strict=True)
        manifold = manifold.to(device=map_location, dtype=state_dict["mean"].dtype)
        return manifold


def _fit_single_lowrank_gaussian(
    x: torch.Tensor,
    *,
    rank: int,
    shrinkage: float,
    fallback_components: Optional[torch.Tensor] = None,
    fallback_comp_inv_var: Optional[torch.Tensor] = None,
    fallback_resid_inv_var: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit ``(mean, components[K, D], comp_inv_var[K], resid_inv_var[])`` for one cluster."""
    n_samples, hidden_dim = x.shape
    device = x.device
    mean = x.mean(dim=0)
    x_centered = x - mean
    denom = float(max(n_samples - 1, 1))

    if rank > 0:
        _, singular_vals, vh = torch.linalg.svd(x_centered, full_matrices=False)
        avail = min(rank, vh.shape[0])
        eigvals = (singular_vals[:avail] ** 2) / denom
        explained_var_sum = eigvals.sum()

        if avail == rank:
            components = vh[:rank].contiguous()
            comp_inv_var = 1.0 / (eigvals + shrinkage)
        else:
            # Pad remaining principal axes orthogonally when a small cluster has n_c - 1 < rank
            components = torch.zeros((rank, hidden_dim), dtype=torch.float32, device=device)
            comp_inv_var = torch.full((rank,), 1.0 / shrinkage, dtype=torch.float32, device=device)
            components[:avail] = vh[:avail]
            comp_inv_var[:avail] = 1.0 / (eigvals + shrinkage)
            if fallback_components is not None and fallback_comp_inv_var is not None:
                # Project fallback axes orthogonal to existing cluster axes
                q_exist = components[:avail]  # (avail, D)
                fb = fallback_components
                fb_orth = fb - (fb @ q_exist.transpose(0, 1)) @ q_exist
                norms = torch.linalg.vector_norm(fb_orth, dim=-1, keepdim=True)
                keep = (norms.squeeze(-1) > 1e-4).nonzero(as_tuple=False).squeeze(-1)
                fill_n = min(rank - avail, int(keep.numel()))
                if fill_n > 0:
                    chosen = fb_orth[keep[:fill_n]]
                    q_pad, _ = torch.linalg.qr(chosen.transpose(0, 1), mode="reduced")
                    components[avail : avail + fill_n] = q_pad.transpose(0, 1)[:fill_n]
                    comp_inv_var[avail : avail + fill_n] = fallback_comp_inv_var[keep[:fill_n]]
    else:
        components = torch.zeros((0, hidden_dim), dtype=torch.float32, device=device)
        comp_inv_var = torch.zeros((0,), dtype=torch.float32, device=device)
        explained_var_sum = torch.tensor(0.0, dtype=torch.float32, device=device)

    total_var_sum = (x_centered * x_centered).sum() / denom
    resid_dim = hidden_dim - rank
    if resid_dim > 0:
        resid_var = torch.clamp((total_var_sum - explained_var_sum) / float(resid_dim), min=0.0) + shrinkage
        resid_inv_var = 1.0 / resid_var
    else:
        resid_inv_var = (
            fallback_resid_inv_var.clone()
            if fallback_resid_inv_var is not None
            else torch.tensor(0.0, dtype=torch.float32, device=device)
        )

    return mean, components, comp_inv_var, resid_inv_var


def _fit_kmeans_pp(
    x: torch.Tensor,
    *,
    num_clusters: int,
    max_iters: int = 25,
    n_init: int = 6,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic multi-restart PyTorch k-means++ clustering (zero sklearn dependency)."""
    n_samples, hidden_dim = x.shape
    device = x.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best_inertia = float("inf")
    best_assignments = torch.zeros(n_samples, dtype=torch.long, device=device)
    best_centroids = torch.zeros((num_clusters, hidden_dim), dtype=torch.float32, device=device)

    for _init in range(max(1, n_init)):
        # K-means++ initialization
        first_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
        centroids = torch.empty((num_clusters, hidden_dim), dtype=torch.float32, device=device)
        centroids[0] = x[first_idx]
        min_sq_dists = ((x - centroids[0]) ** 2).sum(dim=-1)

        for c in range(1, num_clusters):
            total = float(min_sq_dists.sum().item())
            if total <= 1e-12:
                next_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
            else:
                probs = (min_sq_dists / total).detach().cpu()
                next_idx = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            centroids[c] = x[next_idx]
            d_new = ((x - centroids[c]) ** 2).sum(dim=-1)
            min_sq_dists = torch.minimum(min_sq_dists, d_new)

        assignments = torch.zeros(n_samples, dtype=torch.long, device=device)
        for it in range(max_iters):
            dists = torch.cdist(x, centroids, p=2.0)  # (N, C)
            new_assignments = torch.argmin(dists, dim=-1)
            if it > 0 and torch.equal(new_assignments, assignments):
                break
            assignments = new_assignments
            for c in range(num_clusters):
                mask = assignments == c
                if mask.any():
                    centroids[c] = x[mask].mean(dim=0)
                else:
                    farthest = int(torch.argmax(dists.min(dim=-1).values).item())
                    centroids[c] = x[farthest]

        final_dists = torch.cdist(x, centroids, p=2.0)
        final_min, final_assignments = final_dists.min(dim=-1)
        inertia = float((final_min**2).sum().item())
        if inertia < best_inertia:
            best_inertia = inertia
            best_assignments = final_assignments
            best_centroids = centroids.clone()

    return best_assignments, best_centroids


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
        q, _ = torch.linalg.qr(raw_basis.transpose(0, 1), mode="reduced")
        sign0 = torch.where(torch.dot(q[:, 0], counter_dir) < 0, -1.0, 1.0)
        q[:, 0] = q[:, 0] * sign0
        basis = q.transpose(0, 1).contiguous()
        return basis[0].clone(), basis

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
