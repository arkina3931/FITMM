# coding: utf-8
"""Consolidated PRISM implementation.

The final model combines a graph-wavelet backbone, positive prototype flows,
multi-slot niche routing, adaptive ranking, flow-speed control, and target
denoising without runtime dependencies on historical model variants.
"""

import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import degree, remove_self_loops


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from common.abstract_recommender import GeneralRecommender


def _scalar(value, default=None):
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) == 1:
            return value[0]
    return value


def _as_float_list(value, default: Sequence[float]):
    if value is None:
        return [float(v) for v in default]
    if isinstance(value, str):
        pieces = value.strip().strip("[]").split(",")
        return [float(piece.strip()) for piece in pieces if piece.strip()]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


def _minmax_normalize(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x
    min_v = torch.min(x)
    max_v = torch.max(x)
    denom = max_v - min_v
    if float(denom.detach().cpu()) <= 1e-12:
        return torch.zeros_like(x)
    return (x - min_v) / (denom + 1e-12)


def prototype_align_loss(z_proto: torch.Tensor, target_proto: torch.Tensor) -> torch.Tensor:
    z_proto = F.normalize(z_proto, dim=-1)
    target_proto = F.normalize(target_proto, dim=-1)
    return (1.0 - torch.sum(z_proto * target_proto, dim=-1)).mean()


def slot_diversity_loss(z_slots: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    if z_slots.dim() != 3:
        raise ValueError(f"z_slots must have shape [B, K, D], got {tuple(z_slots.shape)}")
    num_slots = z_slots.size(1)
    if num_slots <= 1:
        return z_slots.new_zeros(())

    z = F.normalize(z_slots, dim=-1)
    sim = torch.matmul(z, z.transpose(1, 2))
    eye = torch.eye(num_slots, device=z_slots.device, dtype=torch.bool).unsqueeze(0)
    off_diag = sim.masked_select(~eye)
    return F.relu(off_diag - float(margin)).mean()


def slot_offdiag_similarity(z_slots: torch.Tensor) -> torch.Tensor:
    if z_slots.dim() != 3:
        raise ValueError(f"z_slots must have shape [B, K, D], got {tuple(z_slots.shape)}")
    num_slots = z_slots.size(1)
    if num_slots <= 1:
        return z_slots.new_zeros(())

    z = F.normalize(z_slots, dim=-1)
    sim = torch.matmul(z, z.transpose(1, 2))
    eye = torch.eye(num_slots, device=z_slots.device, dtype=torch.bool).unsqueeze(0)
    return sim.masked_select(~eye).mean()


def _as_sparse_coo(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.layout == torch.sparse_coo:
        return tensor.coalesce()
    if getattr(tensor, "is_sparse", False):
        return tensor.coalesce()
    return tensor.to_sparse().coalesce()


def sparse_eye(size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    index = torch.arange(size, device=device, dtype=torch.long)
    indices = torch.stack([index, index], dim=0)
    values = torch.ones(size, device=device, dtype=dtype)
    return torch.sparse_coo_tensor(
        indices, values, (size, size), device=device, dtype=dtype
    ).coalesce()


def build_normalized_laplacian(adj: torch.Tensor) -> torch.Tensor:
    """Build L = I - D^{-1/2} A D^{-1/2} from a sparse square adjacency."""
    adj = _as_sparse_coo(adj)
    if adj.size(0) != adj.size(1):
        raise ValueError(f"Expected a square adjacency, got shape {tuple(adj.shape)}")

    device = adj.device
    dtype = adj.dtype if adj.dtype.is_floating_point else torch.float32
    adj = adj.to(device=device, dtype=dtype).coalesce()
    adj = (0.5 * (adj + adj.transpose(0, 1))).coalesce()
    indices = adj.indices()
    values = adj.values()
    row, col = indices[0], indices[1]

    degree = torch.sparse.sum(adj, dim=1).to_dense().to(dtype=dtype)
    inv_sqrt_degree = degree.clamp_min(1e-12).pow(-0.5)
    inv_sqrt_degree = torch.where(
        degree > 0, inv_sqrt_degree, torch.zeros_like(inv_sqrt_degree)
    )
    norm_values = values * inv_sqrt_degree[row] * inv_sqrt_degree[col]

    eye = sparse_eye(adj.size(0), device=device, dtype=dtype)
    lap_indices = torch.cat([eye.indices(), indices], dim=1)
    lap_values = torch.cat([eye.values(), -norm_values], dim=0)
    return torch.sparse_coo_tensor(
        lap_indices, lap_values, adj.shape, device=device, dtype=dtype
    ).coalesce()


def rescale_laplacian(laplacian: torch.Tensor, lambda_max: float) -> torch.Tensor:
    """Rescale L to L_tilde = 2L / lambda_max - I."""
    if lambda_max <= 0:
        raise ValueError(f"lambda_max must be positive, got {lambda_max}")

    laplacian = _as_sparse_coo(laplacian)
    device = laplacian.device
    dtype = laplacian.dtype
    eye = sparse_eye(laplacian.size(0), device=device, dtype=dtype)
    indices = torch.cat([laplacian.indices(), eye.indices()], dim=1)
    values = torch.cat(
        [laplacian.values() * (2.0 / float(lambda_max)), -eye.values()], dim=0
    )
    return torch.sparse_coo_tensor(
        indices, values, laplacian.shape, device=device, dtype=dtype
    ).coalesce()


def chebyshev_basis(
    rescaled_laplacian: torch.Tensor, x: torch.Tensor, K: int
) -> List[torch.Tensor]:
    """Return [T_0(X), ..., T_K(X)] using sparse Chebyshev recursion."""
    if K < 0:
        raise ValueError(f"K must be non-negative, got {K}")

    rescaled_laplacian = _as_sparse_coo(rescaled_laplacian).to(
        device=x.device, dtype=x.dtype
    ).coalesce()
    basis = [x]
    if K == 0:
        return basis

    t_prev = x
    t_cur = torch.sparse.mm(rescaled_laplacian, x)
    basis.append(t_cur)
    for _ in range(2, K + 1):
        t_next = 2.0 * torch.sparse.mm(rescaled_laplacian, t_cur) - t_prev
        basis.append(t_next)
        t_prev, t_cur = t_cur, t_next
    return basis


def graph_wavelet_filter(x, coeffs: torch.Tensor) -> torch.Tensor:
    """Apply fixed Chebyshev coefficients to a precomputed basis."""
    if isinstance(x, torch.Tensor):
        if x.dim() < 3:
            basis = [x]
        else:
            basis = [x[k] for k in range(x.size(0))]
    else:
        basis = list(x)

    coeffs = torch.as_tensor(
        coeffs, device=basis[0].device, dtype=basis[0].dtype
    ).view(-1)
    if coeffs.numel() > len(basis):
        raise ValueError(f"Need at least {coeffs.numel()} basis tensors, got {len(basis)}")

    out = torch.zeros_like(basis[0])
    for coeff, term in zip(coeffs, basis):
        out = out + coeff * term
    return out


def heat_kernel_chebyshev_coefficients(
    scales: Sequence[float],
    K: int,
    lambda_max: float = 2.0,
    device=None,
    dtype=torch.float32,
    method: str = "numeric",
    num_nodes: int = None,
) -> torch.Tensor:
    """Precompute Chebyshev coefficients for exp(-s * lambda)."""
    if K < 0:
        raise ValueError(f"K must be non-negative, got {K}")

    scales = [float(scale) for scale in scales]
    if method == "scipy":
        try:
            import numpy as np
            from scipy.special import iv

            coeffs = []
            for scale in scales:
                alpha = scale * float(lambda_max) / 2.0
                row = []
                for k in range(K + 1):
                    factor = 1.0 if k == 0 else 2.0
                    row.append(
                        factor
                        * math.exp(-alpha)
                        * ((-1.0) ** k)
                        * float(iv(k, alpha))
                    )
                coeffs.append(row)
            return torch.as_tensor(np.asarray(coeffs), device=device, dtype=dtype)
        except Exception:
            method = "numeric"

    if method != "numeric":
        raise ValueError(f"Unknown coefficient method: {method}")

    n_nodes = int(num_nodes or max(128, 4 * (K + 1)))
    j = torch.arange(n_nodes, device=device, dtype=dtype)
    theta = math.pi * (j + 0.5) / float(n_nodes)
    x = torch.cos(theta)
    lamb = 0.5 * float(lambda_max) * (x + 1.0)

    coeff_rows = []
    for scale in scales:
        values = torch.exp(-float(scale) * lamb)
        row = []
        for k in range(K + 1):
            factor = 1.0 if k == 0 else 2.0
            coeff = factor * torch.sum(values * torch.cos(float(k) * theta)) / float(n_nodes)
            row.append(coeff)
        coeff_rows.append(torch.stack(row, dim=0))
    return torch.stack(coeff_rows, dim=0)


def heat_kernel_responses(
    rescaled_laplacian: torch.Tensor,
    x: torch.Tensor,
    coeffs_by_scale: torch.Tensor,
) -> List[torch.Tensor]:
    coeffs_by_scale = coeffs_by_scale.to(device=x.device, dtype=x.dtype)
    basis = chebyshev_basis(rescaled_laplacian, x, coeffs_by_scale.size(1) - 1)
    return [
        graph_wavelet_filter(basis, coeffs_by_scale[i])
        for i in range(coeffs_by_scale.size(0))
    ]


def three_band_decomposition(
    rescaled_laplacian: torch.Tensor,
    x: torch.Tensor,
    scales: Sequence[float],
    coeffs_by_scale: torch.Tensor,
) -> List[torch.Tensor]:
    responses = heat_kernel_responses(rescaled_laplacian, x, coeffs_by_scale)

    def find_scale(target: float) -> int:
        for idx, scale in enumerate(scales):
            if abs(float(scale) - target) < 1e-6:
                return idx
        raise ValueError(f"Required heat-kernel scale {target} is missing from {list(scales)}")

    h_1 = responses[find_scale(1.0)]
    h_2 = responses[find_scale(2.0)]
    low_band = h_2
    mid_band = h_1 - h_2
    high_band = x - h_1
    return [low_band, mid_band, high_band]


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TimeEmbedding(nn.Module):
    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.proj = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.proj.apply(_init_linear)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        half_dim = max(1, self.time_dim // 2)
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=t.device, dtype=t.dtype)
            / max(half_dim - 1, 1)
        )
        args = t * freqs.view(1, -1)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.time_dim:
            emb = F.pad(emb, (0, self.time_dim - emb.size(-1)))
        elif emb.size(-1) > self.time_dim:
            emb = emb[:, : self.time_dim]
        return self.proj(emb)


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        use_activity_cond: bool = True,
        use_history_popularity_cond: bool = True,
        detach_condition: bool = True,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_activity_cond = use_activity_cond
        self.use_history_popularity_cond = use_history_popularity_cond
        self.detach_condition = detach_condition

        input_dim = 2 * embedding_dim
        if use_activity_cond:
            input_dim += 1
        if use_history_popularity_cond:
            input_dim += 1

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.encoder.apply(_init_linear)

    def forward(
        self,
        user_base: torch.Tensor,
        history_context: torch.Tensor,
        user_activity: Optional[torch.Tensor] = None,
        user_history_popularity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.detach_condition:
            user_base = user_base.detach()
            history_context = history_context.detach()
            if user_activity is not None:
                user_activity = user_activity.detach()
            if user_history_popularity is not None:
                user_history_popularity = user_history_popularity.detach()

        pieces = [user_base, history_context]
        if self.use_activity_cond:
            if user_activity is None:
                user_activity = torch.zeros(
                    user_base.size(0), 1, device=user_base.device, dtype=user_base.dtype
                )
            pieces.append(user_activity.to(device=user_base.device, dtype=user_base.dtype))
        if self.use_history_popularity_cond:
            if user_history_popularity is None:
                user_history_popularity = torch.zeros(
                    user_base.size(0), 1, device=user_base.device, dtype=user_base.dtype
                )
            pieces.append(
                user_history_popularity.to(device=user_base.device, dtype=user_base.dtype)
            )
        return self.encoder(torch.cat(pieces, dim=-1))


class VelocityField(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        time_dim: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        input_dim = embedding_dim + hidden_dim + time_dim
        depth = max(1, int(num_layers))
        for layer_idx in range(depth):
            layers.append(
                nn.Linear(input_dim if layer_idx == 0 else hidden_dim, hidden_dim)
            )
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, embedding_dim))
        self.net = nn.Sequential(*layers)
        self.net.apply(_init_linear)

    def forward(
        self, state: torch.Tensor, time_emb: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([state, time_emb, cond], dim=-1))


class PositivePrototypeFlow(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 128,
        time_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_activity_cond: bool = True,
        use_history_popularity_cond: bool = True,
        normalize_output: bool = True,
        detach_condition: bool = True,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.normalize_output = normalize_output
        self.condition_encoder = ConditionEncoder(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_activity_cond=use_activity_cond,
            use_history_popularity_cond=use_history_popularity_cond,
            detach_condition=detach_condition,
        )
        self.time_embedding = TimeEmbedding(time_dim)
        self.velocity_field = VelocityField(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def _resolve_context(
        self,
        history_context: Optional[torch.Tensor],
        target_proto: Optional[torch.Tensor],
        stream_user: torch.Tensor,
        slot_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if history_context is not None:
            context = history_context
        elif target_proto is not None:
            context = target_proto
        else:
            context = torch.zeros_like(stream_user)

        if slot_embedding is not None:
            slot_embedding = slot_embedding.to(device=context.device, dtype=context.dtype)
            if context.dim() == 3:
                batch_size, num_slots, _ = context.shape
                if slot_embedding.dim() == 2:
                    slot_embedding = slot_embedding.unsqueeze(0).expand(
                        batch_size, num_slots, -1
                    )
                elif slot_embedding.dim() != 3:
                    raise ValueError(
                        f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_embedding.shape)}"
                    )
            elif context.dim() == 2:
                if slot_embedding.dim() != 2 or slot_embedding.shape != context.shape:
                    raise ValueError(
                        "2D flow expects slot_embedding to have the same shape as context when provided"
                    )
            else:
                raise ValueError(f"context must be 2D or 3D, got {tuple(context.shape)}")
            context = context + slot_embedding
        return context

    def _flatten_inputs(
        self,
        stream_user: torch.Tensor,
        t: torch.Tensor,
        user_base: torch.Tensor,
        context: torch.Tensor,
        user_activity: Optional[torch.Tensor],
        user_history_popularity: Optional[torch.Tensor],
    ):
        if stream_user.dim() == 2:
            if t.dim() == 1:
                t = t.unsqueeze(-1)
            return (
                stream_user,
                t,
                user_base,
                context,
                user_activity,
                user_history_popularity,
                stream_user.shape,
            )
        if stream_user.dim() != 3:
            raise ValueError(
                f"stream_user must be [B,D] or [B,K,D], got {tuple(stream_user.shape)}"
            )

        batch_size, num_slots, dim = stream_user.shape
        stream_flat = stream_user.reshape(batch_size * num_slots, dim)

        if user_base.dim() == 2:
            user_base_flat = (
                user_base.unsqueeze(1)
                .expand(batch_size, num_slots, dim)
                .reshape(batch_size * num_slots, dim)
            )
        elif user_base.dim() == 3:
            user_base_flat = user_base.reshape(batch_size * num_slots, dim)
        else:
            raise ValueError(
                f"user_base must be [B,D] or [B,K,D], got {tuple(user_base.shape)}"
            )

        if context.dim() == 2:
            context_flat = (
                context.unsqueeze(1)
                .expand(batch_size, num_slots, dim)
                .reshape(batch_size * num_slots, dim)
            )
        elif context.dim() == 3:
            context_flat = context.reshape(batch_size * num_slots, dim)
        else:
            raise ValueError(
                f"context must be [B,D] or [B,K,D], got {tuple(context.shape)}"
            )

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.dim() == 2 and t.size(0) == batch_size:
            t_flat = (
                t.unsqueeze(1)
                .expand(batch_size, num_slots, t.size(-1))
                .reshape(batch_size * num_slots, -1)
            )
        elif t.dim() == 2 and t.size(0) == batch_size * num_slots:
            t_flat = t
        elif t.dim() == 3:
            t_flat = t.reshape(batch_size * num_slots, -1)
        else:
            raise ValueError(
                f"Cannot flatten time tensor with shape {tuple(t.shape)} for {tuple(stream_user.shape)}"
            )

        activity_flat = None
        if user_activity is not None:
            if user_activity.dim() == 2:
                activity_flat = (
                    user_activity.unsqueeze(1)
                    .expand(batch_size, num_slots, user_activity.size(-1))
                    .reshape(batch_size * num_slots, -1)
                )
            elif user_activity.dim() == 3:
                activity_flat = user_activity.reshape(batch_size * num_slots, -1)
            else:
                raise ValueError(
                    f"user_activity must be 2D or 3D, got {tuple(user_activity.shape)}"
                )

        history_pop_flat = None
        if user_history_popularity is not None:
            if user_history_popularity.dim() == 2:
                history_pop_flat = (
                    user_history_popularity.unsqueeze(1)
                    .expand(batch_size, num_slots, user_history_popularity.size(-1))
                    .reshape(batch_size * num_slots, -1)
                )
            elif user_history_popularity.dim() == 3:
                history_pop_flat = user_history_popularity.reshape(
                    batch_size * num_slots, -1
                )
            else:
                raise ValueError(
                    "user_history_popularity must be 2D or 3D, "
                    f"got {tuple(user_history_popularity.shape)}"
                )

        return (
            stream_flat,
            t_flat,
            user_base_flat,
            context_flat,
            activity_flat,
            history_pop_flat,
            stream_user.shape,
        )

    @staticmethod
    def _restore_shape(x: torch.Tensor, original_shape: torch.Size) -> torch.Tensor:
        if len(original_shape) == 2:
            return x
        return x.reshape(original_shape)

    @staticmethod
    def _restore_speed_shape(
        speed: torch.Tensor, original_shape: torch.Size
    ) -> torch.Tensor:
        if len(original_shape) == 2:
            return speed.reshape(original_shape[0], 1)
        return speed.reshape(original_shape[0], original_shape[1], 1)

    @staticmethod
    def _flatten_speed(
        speed: Optional[torch.Tensor],
        stream_user: torch.Tensor,
        stream_flat: torch.Tensor,
    ) -> torch.Tensor:
        if speed is None:
            return torch.ones(
                stream_flat.size(0),
                1,
                device=stream_flat.device,
                dtype=stream_flat.dtype,
            )

        speed = speed.to(device=stream_user.device, dtype=stream_user.dtype)
        if stream_user.dim() == 2:
            if speed.dim() == 1:
                speed = speed.unsqueeze(-1)
            if speed.dim() != 2 or speed.size(0) != stream_user.size(0):
                raise ValueError(
                    f"2D speed must be [B] or [B,1], got {tuple(speed.shape)}"
                )
            return speed.reshape(stream_flat.size(0), -1)[:, :1]

        if stream_user.dim() != 3:
            raise ValueError(
                f"stream_user must be [B,D] or [B,K,D], got {tuple(stream_user.shape)}"
            )
        batch_size, num_slots, _ = stream_user.shape
        if speed.dim() == 2:
            if speed.shape == (batch_size, num_slots):
                speed = speed.unsqueeze(-1)
            elif speed.shape == (batch_size, 1):
                speed = speed.unsqueeze(1).expand(batch_size, num_slots, 1)
            else:
                raise ValueError(
                    f"3D speed must be [B,K], [B,1], or [B,K,1], got {tuple(speed.shape)}"
                )
        elif speed.dim() == 3:
            if speed.size(0) != batch_size or speed.size(1) != num_slots:
                raise ValueError(
                    f"3D speed must match [B,K,*], got {tuple(speed.shape)}"
                )
        else:
            raise ValueError(
                f"speed must be 1D, 2D, or 3D, got {tuple(speed.shape)}"
            )
        return speed.reshape(stream_flat.size(0), -1)[:, :1]

    def forward(
        self,
        stream_user: torch.Tensor,
        t: torch.Tensor,
        user_base: torch.Tensor,
        history_context: Optional[torch.Tensor] = None,
        target_proto: Optional[torch.Tensor] = None,
        user_activity: Optional[torch.Tensor] = None,
        user_history_popularity: Optional[torch.Tensor] = None,
        slot_embedding: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        context = self._resolve_context(
            history_context, target_proto, stream_user, slot_embedding=slot_embedding
        )
        (
            stream_flat,
            t_flat,
            base_flat,
            context_flat,
            activity_flat,
            hist_pop_flat,
            original_shape,
        ) = self._flatten_inputs(
            stream_user,
            t.to(device=stream_user.device, dtype=stream_user.dtype),
            user_base,
            context,
            user_activity,
            user_history_popularity,
        )
        cond = self.condition_encoder(
            base_flat, context_flat, activity_flat, hist_pop_flat
        )
        time_emb = self.time_embedding(
            t_flat.to(device=stream_flat.device, dtype=stream_flat.dtype)
        )
        pred_velocity_flat = self.velocity_field(stream_flat, time_emb, cond)
        generated_flat = stream_flat + (1.0 - t_flat) * pred_velocity_flat
        if self.normalize_output:
            generated_flat = F.normalize(generated_flat, dim=-1)
        pred_velocity = self._restore_shape(pred_velocity_flat, original_shape)
        generated_proto = self._restore_shape(generated_flat, original_shape)
        return pred_velocity, generated_proto

    def generate(
        self,
        stream_user: torch.Tensor,
        user_base: torch.Tensor,
        history_context: Optional[torch.Tensor] = None,
        target_proto: Optional[torch.Tensor] = None,
        user_activity: Optional[torch.Tensor] = None,
        user_history_popularity: Optional[torch.Tensor] = None,
        slot_embedding: Optional[torch.Tensor] = None,
        speed: Optional[torch.Tensor] = None,
        detach_velocity: bool = False,
        return_speed: bool = False,
    ) -> torch.Tensor:
        if stream_user.dim() == 3:
            t0 = torch.zeros(
                stream_user.size(0),
                stream_user.size(1),
                1,
                device=stream_user.device,
                dtype=stream_user.dtype,
            )
        else:
            t0 = torch.zeros(
                stream_user.size(0),
                1,
                device=stream_user.device,
                dtype=stream_user.dtype,
            )
        context = self._resolve_context(
            history_context, target_proto, stream_user, slot_embedding=slot_embedding
        )
        (
            stream_flat,
            t_flat,
            base_flat,
            context_flat,
            activity_flat,
            hist_pop_flat,
            original_shape,
        ) = self._flatten_inputs(
            stream_user,
            t0,
            user_base,
            context,
            user_activity,
            user_history_popularity,
        )
        cond = self.condition_encoder(
            base_flat, context_flat, activity_flat, hist_pop_flat
        )
        time_emb = self.time_embedding(t_flat)
        v0 = self.velocity_field(stream_flat, time_emb, cond)
        eta_flat = self._flatten_speed(speed, stream_user, stream_flat)
        v_generate = v0.detach() if detach_velocity else v0
        z_pos = stream_flat + eta_flat * v_generate
        if self.normalize_output:
            z_pos = F.normalize(z_pos, dim=-1)
        z_pos = self._restore_shape(z_pos, original_shape)
        if return_speed:
            return z_pos, self._restore_speed_shape(eta_flat, original_shape)
        return z_pos


class NicheSlotRouter(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_slots: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        activation: str = "softmax",
        temperature: float = 0.5,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_slots = int(num_slots)
        self.activation = str(activation).lower()
        self.temperature = max(float(temperature), 1e-6)

        self.slot_embedding = nn.Embedding(self.num_slots, self.embedding_dim)
        nn.init.normal_(self.slot_embedding.weight, mean=0.0, std=0.02)
        self.slot_norm = nn.LayerNorm(self.embedding_dim)

        input_dim = 2 * self.embedding_dim + 2
        hidden_dim = max(1, int(hidden_dim))
        self.router = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, self.num_slots),
        )
        self.router.apply(_init_linear)

    @property
    def slot_embedding_weight(self) -> torch.Tensor:
        return self.slot_embedding.weight

    def _activate_gate(self, slot_logits: torch.Tensor) -> torch.Tensor:
        if self.activation != "softmax":
            raise ValueError(
                f"PRISM niche router supports softmax gating, got {self.activation}"
            )
        return F.softmax(slot_logits / self.temperature, dim=-1)

    def build_niche_slots(self, user_niche: torch.Tensor) -> torch.Tensor:
        slot_emb = self.slot_embedding.weight.to(
            device=user_niche.device, dtype=user_niche.dtype
        )
        slots = user_niche.unsqueeze(1) + slot_emb.unsqueeze(0)
        slots = self.slot_norm(slots)
        return F.normalize(slots, dim=-1)

    def forward(
        self,
        user_base: torch.Tensor,
        user_niche: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if user_activity is None:
            user_activity = user_base.new_zeros(user_base.size(0), 1)
        if user_history_popularity is None:
            user_history_popularity = user_base.new_zeros(user_base.size(0), 1)

        router_input = torch.cat(
            [
                user_base,
                user_niche,
                user_activity.to(device=user_base.device, dtype=user_base.dtype),
                user_history_popularity.to(
                    device=user_base.device, dtype=user_base.dtype
                ),
            ],
            dim=-1,
        )
        slot_logits = self.router(router_input)
        niche_gate = self._activate_gate(slot_logits)
        user_niche_slots = self.build_niche_slots(user_niche)
        return slot_logits, niche_gate, user_niche_slots


class NicheTargetBuilder(nn.Module):
    def __init__(
        self,
        assign_temperature: float = 0.2,
        eps: float = 1e-8,
        detach_target: bool = True,
    ):
        super().__init__()
        self.assign_temperature = max(float(assign_temperature), 1e-6)
        self.eps = float(eps)
        self.detach_target = bool(detach_target)

    def forward(
        self,
        users: torch.Tensor,
        item_niche: torch.Tensor,
        slot_embedding: torch.Tensor,
        target_pos_niche: torch.Tensor,
        hist_pad: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        users = users.to(device=hist_pad.device, dtype=torch.long)
        batch_hist = hist_pad[users]
        batch_mask = hist_mask[users].to(device=item_niche.device)

        batch_hist = batch_hist.to(device=item_niche.device, dtype=torch.long)
        # Cosine assignment avoids slot/item norms biasing the history partition.
        hist_emb = F.normalize(item_niche[batch_hist], dim=-1)
        slot_emb = F.normalize(
            slot_embedding.to(device=item_niche.device, dtype=item_niche.dtype), dim=-1
        )

        assign_logits = torch.matmul(hist_emb, slot_emb.t())
        assign_weights = F.softmax(assign_logits / self.assign_temperature, dim=-1)
        assign_weights = assign_weights * batch_mask.unsqueeze(-1).to(
            dtype=assign_weights.dtype
        )

        slot_mass = assign_weights.sum(dim=1)
        target_slots = torch.matmul(assign_weights.transpose(1, 2), hist_emb)
        target_slots = target_slots / (slot_mass.unsqueeze(-1) + self.eps)

        fallback = target_pos_niche.unsqueeze(1).expand(-1, slot_emb.size(0), -1)
        empty_slot_mask = (slot_mass < self.eps).unsqueeze(-1)
        target_slots = torch.where(empty_slot_mask, fallback, target_slots)
        target_slots = F.normalize(target_slots, dim=-1)
        if self.detach_target:
            target_slots = target_slots.detach()
        empty_slot_ratio = empty_slot_mask.to(dtype=target_slots.dtype).mean()
        return target_slots, slot_mass, empty_slot_ratio


class FlowSpeedController(nn.Module):
    """Stream-aware speed controller for one-step positive rectified flow generation."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        pop_speed_min: float = 0.2,
        pop_speed_max: float = 1.0,
        niche_speed_min: float = 0.05,
        niche_speed_max: float = 1.0,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        hidden_dim = max(1, int(hidden_dim))
        self.pop_speed_min = float(pop_speed_min)
        self.pop_speed_max = min(float(pop_speed_max), 1.0)
        self.niche_speed_min = float(niche_speed_min)
        self.niche_speed_max = min(float(niche_speed_max), 1.0)
        if self.pop_speed_min > self.pop_speed_max:
            raise ValueError(
                f"pop speed min must be <= max, got {self.pop_speed_min} > {self.pop_speed_max}"
            )
        if self.niche_speed_min > self.niche_speed_max:
            raise ValueError(
                f"niche speed min must be <= max, got {self.niche_speed_min} > {self.niche_speed_max}"
            )

        self.pop_mlp = self._build_mlp(
            2 * self.embedding_dim + 3, hidden_dim, dropout
        )
        self.niche_mlp = self._build_mlp(
            3 * self.embedding_dim + 5, hidden_dim, dropout
        )

    @staticmethod
    def _build_mlp(input_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
        net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        net.apply(_init_linear)
        return net

    @staticmethod
    def _distance(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(x0, x1, dim=-1, eps=1e-8).unsqueeze(-1)

    @staticmethod
    def _optional_scalar(
        value: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if value is None:
            return torch.zeros(batch_size, 1, device=device, dtype=dtype)
        return value.to(device=device, dtype=dtype).view(batch_size, -1)[:, :1]

    @staticmethod
    def _expand_user_scalar(value: torch.Tensor, num_slots: int) -> torch.Tensor:
        return value.unsqueeze(1).expand(value.size(0), num_slots, value.size(-1))

    @staticmethod
    def _bounded_eta(
        logit: torch.Tensor, eta_min: float, eta_max: float
    ) -> torch.Tensor:
        return float(eta_min) + (float(eta_max) - float(eta_min)) * torch.sigmoid(logit)

    def popular_speed(
        self,
        user_pop: torch.Tensor,
        target_pos_pop: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = user_pop.size(0)
        activity = self._optional_scalar(
            user_activity, batch_size, user_pop.device, user_pop.dtype
        )
        history_pop = self._optional_scalar(
            user_history_popularity,
            batch_size,
            user_pop.device,
            user_pop.dtype,
        )
        dist = self._distance(user_pop, target_pos_pop)
        features = torch.cat(
            [user_pop, target_pos_pop, dist, activity, history_pop], dim=-1
        )
        eta = self._bounded_eta(
            self.pop_mlp(features), self.pop_speed_min, self.pop_speed_max
        )
        return eta, dist

    def niche_slot_speed(
        self,
        user_niche_slots: torch.Tensor,
        target_pos_niche_slots: torch.Tensor,
        slot_embedding: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_slots, _ = user_niche_slots.shape
        slot_emb = slot_embedding.to(
            device=user_niche_slots.device, dtype=user_niche_slots.dtype
        )
        if slot_emb.dim() == 2:
            slot_emb = slot_emb.unsqueeze(0).expand(batch_size, num_slots, -1)
        elif slot_emb.dim() != 3:
            raise ValueError(
                f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_emb.shape)}"
            )

        activity = self._expand_user_scalar(
            self._optional_scalar(
                user_activity,
                batch_size,
                user_niche_slots.device,
                user_niche_slots.dtype,
            ),
            num_slots,
        )
        history_pop = self._expand_user_scalar(
            self._optional_scalar(
                user_history_popularity,
                batch_size,
                user_niche_slots.device,
                user_niche_slots.dtype,
            ),
            num_slots,
        )
        gate = niche_gate.to(
            device=user_niche_slots.device, dtype=user_niche_slots.dtype
        ).unsqueeze(-1)
        mass = slot_mass.to(
            device=user_niche_slots.device, dtype=user_niche_slots.dtype
        ).unsqueeze(-1)
        dist = self._distance(user_niche_slots, target_pos_niche_slots)
        features = torch.cat(
            [
                user_niche_slots,
                target_pos_niche_slots,
                slot_emb,
                dist,
                gate,
                mass,
                activity,
                history_pop,
            ],
            dim=-1,
        )
        eta = self._bounded_eta(
            self.niche_mlp(features), self.niche_speed_min, self.niche_speed_max
        )
        return eta, dist


class Base_gcn(MessagePassing):
    def __init__(
        self,
        in_channels,
        out_channels,
        normalize=True,
        bias=True,
        aggr="add",
        **kwargs,
    ):
        super(Base_gcn, self).__init__(aggr=aggr, **kwargs)
        self.aggr = aggr

    def forward(self, x, edge_index, size=None):
        if size is None:
            edge_index, _ = remove_self_loops(edge_index)
        x = x.unsqueeze(-1) if x.dim() == 1 else x
        return self.propagate(edge_index, size=(x.size(0), x.size(0)), x=x)

    def message(self, x_j, edge_index, size):
        if self.aggr == "add":
            row, col = edge_index
            deg = degree(row, size[0], dtype=x_j.dtype)
            deg_inv_sqrt = deg.pow(-0.5)
            norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
            return norm.view(-1, 1) * x_j
        return x_j

    def update(self, aggr_out):
        return aggr_out

class GCN(nn.Module):
    def __init__(
        self,
        datasets,
        batch_size,
        num_user,
        num_item,
        dim_id,
        aggr_mode,
        num_layer,
        has_id,
        dropout,
        dim_latent=None,
        device=None,
        features=None,
    ):
        super(GCN, self).__init__()
        self.dim_feat = features.size(1)
        self.dim_latent = dim_latent
        self.aggr_mode = aggr_mode
        self.num_layer = num_layer
        self.device = device

        if self.dim_latent:
            self.preference = nn.Parameter(
                nn.init.xavier_normal_(
                    torch.tensor(
                        np.random.randn(num_user, self.dim_latent),
                        dtype=torch.float32,
                        requires_grad=True,
                    ),
                    gain=1,
                ).to(self.device)
            )
            self.MLP = nn.Linear(self.dim_feat, 4 * self.dim_latent)
            self.MLP_1 = nn.Linear(4 * self.dim_latent, self.dim_latent)
            self.conv_embed_layer = Base_gcn(
                self.dim_latent, self.dim_latent, aggr=self.aggr_mode
            )
        else:
            self.preference = nn.Parameter(
                nn.init.xavier_normal_(
                    torch.tensor(
                        np.random.randn(num_user, self.dim_feat),
                        dtype=torch.float32,
                        requires_grad=True,
                    ),
                    gain=1,
                ).to(self.device)
            )
            self.conv_embed_layer = Base_gcn(
                self.dim_latent, self.dim_latent, aggr=self.aggr_mode
            )

    def forward(self, edge_index_drop, edge_index, features):
        temp_features = (
            self.MLP_1(F.leaky_relu(self.MLP(features)))
            if self.dim_latent
            else features
        )
        x = torch.cat((self.preference, temp_features), dim=0).to(self.device)
        x = F.normalize(x).to(self.device)
        outs = [x]
        h = x
        for _ in range(self.num_layer):
            h = self.conv_embed_layer(h, edge_index)
            outs.append(h)
        x_hat = sum(outs)
        return x_hat, self.preference


class IB_Layer(nn.Module):
    def __init__(self, embed_dim, bottleneck_dim):
        super().__init__()
        self.encoder = nn.Linear(embed_dim, bottleneck_dim)
        self.decoder = nn.Linear(bottleneck_dim, embed_dim)

    def forward(self, x):
        compressed = self.encoder(x)
        reconstructed = self.decoder(compressed)
        return compressed, reconstructed


class TaskAwareFrequencyFusion(nn.Module):
    def __init__(
        self,
        M,
        embed_dim,
        ib_direction="Pos",
        ib_alpha=1.0,
        ib_mu=1.0,
        ib_phi_plus=0.0,
    ):
        super().__init__()
        self.M = M
        self.embed_dim = embed_dim
        self.ib_alpha = ib_alpha
        self.ib_mu = ib_mu
        self.ib_phi_plus = ib_phi_plus
        self.num_bands = M
        self.ib_direction = ib_direction
        self.freq_weights = nn.Parameter(torch.ones(M))

        if self.ib_direction == "Dual":
            self.freq_gate = nn.Sequential(nn.Linear(embed_dim, M), nn.Tanh())
        elif self.ib_direction == "Pos":
            self.freq_gate = nn.Sequential(nn.Linear(embed_dim, M), nn.Sigmoid())
        else:
            raise Exception("Invalid Setting")
        self.freq_gate_raw = nn.Linear(embed_dim, M)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.ib_layer = IB_Layer(embed_dim, embed_dim // 4)
        self.gate_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def ib_surrogate_loss_from_gate(
        self,
        gate_values: torch.Tensor,
        alpha: float = 1.0,
        mu: float = 1.0,
        phi_plus: float = 0.0,
        eps: float = 1e-12,
        enforce_nonneg: bool = True,
    ) -> torch.Tensor:
        if gate_values.dim() == 3:
            gate_values = gate_values.squeeze(-1)
        assert gate_values.dim() == 2, f"Expected (N,M), got {gate_values.shape}"

        delta = gate_values - 1.0
        if self.ib_direction == "Pos":
            if enforce_nonneg:
                delta = F.relu(delta)
            delta_for_threshold = delta
        elif self.ib_direction == "Dual":
            delta_for_threshold = delta.abs()
        else:
            raise ValueError(f"Unknown ib_direction: {self.ib_direction}")

        delta_norm_sq = torch.sum(delta * delta, dim=1)
        term1 = alpha * delta_norm_sq.mean()
        delta_norm = torch.sqrt(delta_norm_sq + eps)
        exceed = F.relu(delta_for_threshold - phi_plus)
        exceed_sum = torch.sum(exceed, dim=1)
        term2 = mu * (delta_norm * exceed_sum).mean()
        return term1 + term2

    def forward(
        self,
        band_components,
        task_emb: torch.Tensor,
        enforce_nonneg: bool = True,
    ):
        band_tensor = torch.stack(band_components, dim=1)
        band_gates = 1.0 + self.gate_scale * self.freq_gate(task_emb)
        ib_loss = self.ib_surrogate_loss_from_gate(
            band_gates,
            alpha=self.ib_alpha,
            mu=self.ib_mu,
            phi_plus=self.ib_phi_plus,
            enforce_nonneg=enforce_nonneg,
        )
        band_gates = band_gates.unsqueeze(-1)
        band_weights = torch.sigmoid(self.freq_weights).view(
            1, self.num_bands, 1
        )
        gated_bands = band_gates * band_tensor
        fused_emb = torch.sum(band_weights * gated_bands, dim=1)
        return fused_emb, ib_loss


class FrequencyDecompositionModule(nn.Module):
    def __init__(
        self,
        dim_latent,
        id_dim,
        v_dim,
        t_dim,
        M,
        ib_direction,
        ib_alpha,
        ib_mu,
        ib_phi_plus,
        hidden_dim=128,
    ):
        super(FrequencyDecompositionModule, self).__init__()
        all_dim = id_dim + v_dim + t_dim
        self.freq_weights = nn.Parameter(torch.ones(M) / M)
        self.fusion_layer_user = TaskAwareFrequencyFusion(
            M,
            all_dim,
            ib_direction,
            ib_alpha,
            ib_mu,
            ib_phi_plus,
        )
        self.fusion_layer_item = TaskAwareFrequencyFusion(
            M,
            all_dim,
            ib_direction,
            ib_alpha,
            ib_mu,
            ib_phi_plus,
        )


class GraphWaveletFrequencyDecompositionModule(nn.Module):
    """Task-aware frequency fusion with graph-wavelet bands instead of SVD bands."""

    def __init__(
        self,
        dim_latent: int,
        num_bands: int,
        ib_direction: str,
        ib_alpha: float,
        ib_mu: float,
        ib_phi_plus: float,
        user_rescaled_laplacian: torch.Tensor,
        item_rescaled_laplacian: torch.Tensor,
        wavelet_scales: Sequence[float],
        cheb_order: int,
        lambda_max: float,
        device: torch.device,
    ):
        super().__init__()
        if int(num_bands) != 3:
            raise ValueError(f"PRISM graph wavelet backbone supports exactly 3 bands, got {num_bands}")
        for required_scale in (1.0, 2.0):
            if all(abs(float(scale) - required_scale) >= 1e-6 for scale in wavelet_scales):
                raise ValueError(f"prism_wavelet_scales must include {required_scale}, got {wavelet_scales}")

        self.M = int(num_bands)
        self.dim_latent = int(dim_latent)
        self.all_dim = 3 * self.dim_latent
        self.wavelet_scales = [float(scale) for scale in wavelet_scales]
        self.cheb_order = int(cheb_order)
        self.lambda_max = float(lambda_max)

        self.user_fusion = TaskAwareFrequencyFusion(
            self.M, self.all_dim, ib_direction, ib_alpha, ib_mu, ib_phi_plus
        )
        self.item_fusion = TaskAwareFrequencyFusion(
            self.M, self.all_dim, ib_direction, ib_alpha, ib_mu, ib_phi_plus
        )

        self.register_buffer("user_rescaled_laplacian", user_rescaled_laplacian.coalesce())
        self.register_buffer("item_rescaled_laplacian", item_rescaled_laplacian.coalesce())
        coeffs = heat_kernel_chebyshev_coefficients(
            scales=self.wavelet_scales,
            K=self.cheb_order,
            lambda_max=self.lambda_max,
            device=device,
            dtype=torch.float32,
            method="numeric",
        )
        self.register_buffer("wavelet_coeffs", coeffs)

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        return three_band_decomposition(
            rescaled_laplacian.to(device=rep.device, dtype=rep.dtype).coalesce(),
            rep,
            self.wavelet_scales,
            self.wavelet_coeffs.to(device=rep.device, dtype=rep.dtype),
        )

    def graph_wavelet_decompose_separate(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        id_rep, vis_rep, txt_rep = torch.split(
            rep, [self.dim_latent, self.dim_latent, self.dim_latent], dim=-1
        )
        id_bands = self._decompose_one(id_rep, rescaled_laplacian)
        vis_bands = self._decompose_one(vis_rep, rescaled_laplacian)
        txt_bands = self._decompose_one(txt_rep, rescaled_laplacian)
        return [torch.cat([id_bands[i], vis_bands[i], txt_bands[i]], dim=-1) for i in range(self.M)]

    def forward_with_bands(self, user_rep: torch.Tensor, item_rep: torch.Tensor, item_graph_rep: torch.Tensor):
        user_bands = self.graph_wavelet_decompose_separate(user_rep, self.user_rescaled_laplacian)
        item_bands = self.graph_wavelet_decompose_separate(item_rep, self.item_rescaled_laplacian)
        item_graph_bands = self.graph_wavelet_decompose_separate(item_graph_rep, self.item_rescaled_laplacian)

        fused_item_bands = [item_band + graph_band for item_band, graph_band in zip(item_bands, item_graph_bands)]
        user_out, user_ib = self.user_fusion(user_bands, user_rep)
        item_out, item_ib = self.item_fusion(fused_item_bands, item_rep)
        return user_out, item_out, user_ib + item_ib, user_bands, fused_item_bands

class PRISM(GeneralRecommender):
    """Final PRISM model with all experimental components consolidated."""

    frequency_module_class = GraphWaveletFrequencyDecompositionModule

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_config", config)
        super().__init__(config, dataset)
        self._initialize_multimodal_backbone(config, dataset)

        # Replace the SVD frequency bands with graph wavelets.
        self._build_fusion()

        # Positive prototype flow and history conditions.
        self.flow_hidden_dim = 128
        self.flow_time_dim = 32
        self.flow_num_layers = 2
        self.flow_dropout = 0.0
        self.flow_match_weight = 0.005
        self.flow_align_start_epoch = 5
        self.proto_align_weight = 0.005
        self.proto_score_weight = 0.02
        self.detach_positive_target = True
        self.detach_flow_condition = True
        self.use_activity_cond = True
        self.use_history_popularity_cond = True
        self.proto_normalize = True
        self.eval_item_chunk_size = 4096

        self.current_epoch = 0
        self._eval_target_cache = None

        self._build_history_buffers()
        flow_kwargs = dict(
            embedding_dim=3 * self.dim_latent,
            hidden_dim=self.flow_hidden_dim,
            time_dim=self.flow_time_dim,
            num_layers=self.flow_num_layers,
            dropout=self.flow_dropout,
            use_activity_cond=self.use_activity_cond,
            use_history_popularity_cond=self.use_history_popularity_cond,
            normalize_output=self.proto_normalize,
            detach_condition=self.detach_flow_condition,
        )
        self.flow_pop = PositivePrototypeFlow(**flow_kwargs)
        self.flow_niche = PositivePrototypeFlow(**flow_kwargs)

        self.last_flow_match = None
        self.last_proto_align = None
        self.last_z_pos_pop_norm = None
        self.last_z_pos_niche_norm = None
        self.last_target_pos_pop_norm = None
        self.last_target_pos_niche_norm = None
        self.last_proto_score_mean = None

        # Multi-slot niche prototypes.
        self.niche_num_slots = int(_scalar(config["prism_niche_num_slots"], 6))
        self.niche_gate_hidden_dim = 128
        self.niche_gate_dropout = 0.0
        self.niche_gate_activation = "softmax"
        self.niche_gate_temperature = float(_scalar(config["prism_niche_gate_temperature"], 1.0))
        self.slot_assign_temperature = 0.2
        self.slot_target_eps = 1.0e-8
        self.detach_slot_target = True
        self.slot_flow_weight = 0.005
        self.slot_align_weight = 0.005
        self.slot_div_weight = 0.001
        self.slot_train_uniform_mix = 0.1
        self.niche_gate_balance_weight = 0.001
        self.slot_div_margin = 0.3
        self.slot_target_max_history_len = 100
        if self.niche_num_slots < 1:
            raise ValueError(f"prism_niche_num_slots must be positive, got {self.niche_num_slots}")

        flow_dim = 3 * self.dim_latent
        self.niche_slot_router = NicheSlotRouter(
            embedding_dim=flow_dim,
            num_slots=self.niche_num_slots,
            hidden_dim=self.niche_gate_hidden_dim,
            dropout=self.niche_gate_dropout,
            activation=self.niche_gate_activation,
            temperature=self.niche_gate_temperature,
        )
        self.niche_target_builder = NicheTargetBuilder(
            assign_temperature=self.slot_assign_temperature,
            eps=self.slot_target_eps,
            detach_target=self.detach_slot_target,
        )
        self._build_slot_history_buffers()

        self.last_niche_gate_entropy = None
        self.last_niche_gate_max = None
        self.last_avg_active_slots = None
        self.last_slot_flow_loss = None
        self.last_slot_align_loss = None
        self.last_slot_div_loss = None
        self.last_niche_gate_balance_loss = None
        self.last_slot_sim_offdiag = None
        self.last_empty_slot_ratio = None

        # Prototype-supported adaptive pairwise loss.
        self.enable_adaptive_rank_loss = True
        self.prism_loss_type = str(_scalar(config["fitmm_loss_type"], "pairwise_bce")).lower()
        if self.prism_loss_type not in {"pairwise_bce", "bpr"}:
            raise ValueError(f"Unknown prism_loss_type: {self.prism_loss_type}")

        self.adaptive_rank_mode = "proto_scope_margin"
        self.adaptive_rank_start_epoch = 10
        self.adaptive_rank_metric_only_epochs = 5
        self.prototype_support_threshold = float(
            _scalar(config["prism_stage4_support_threshold"], 0.2)
        )
        self.prototype_support_temperature = 0.1
        self.hard_negative_temperature = 0.1
        self.hard_negative_margin = 0.0
        self.enable_adaptive_pair_weight = True
        self.enable_adaptive_margin = True
        self.adaptive_margin_max = 0.08
        self.adaptive_weight_alpha = 0.2
        self.adaptive_weight_max = 1.5
        self.popularity_risk_alpha = 0.2
        self.detach_prototype_support = True
        self.detach_adaptive_risk = True
        self.use_soft_negative_label = False
        self.soft_negative_label_max = 0.1

        self.last_positive_support_mean = None
        self.last_negative_support_mean = None
        self.last_support_gap = None
        self.last_adaptive_risk_mean = None
        self.last_adaptive_risk_max = None
        self.last_adaptive_margin_mean = None
        self.last_adaptive_weight_mean = None
        self.last_hard_negative_ratio = None
        self.last_protected_negative_ratio = None

        # Speed-controlled positive rectified flow.
        self.enable_speed_control = True
        self.speed_learnable = True
        self.learn_pop_speed = True
        self.learn_niche_speed = True
        self.pop_speed_min = 0.2
        self.pop_speed_max = 1.0
        self.niche_speed_min = 0.05
        self.niche_speed_max = 1.0

        self.pop_speed_prior = self._clamp_speed(
            0.9, self.pop_speed_min, self.pop_speed_max
        )
        self.niche_speed_prior = self._clamp_speed(
            0.7, self.niche_speed_min, self.niche_speed_max
        )
        self.pop_fixed_speed = self._clamp_speed(
            1.0, self.pop_speed_min, self.pop_speed_max
        )
        self.niche_fixed_speed = self._clamp_speed(
            1.0, self.niche_speed_min, self.niche_speed_max
        )
        self.speed_hidden_dim = 64
        self.speed_dropout = 0.0
        self.speed_anchor_weight = 0.0005
        self.niche_low_conf_speed_weight = 0.0005
        self.speed_start_epoch = 10
        self.niche_speed_start_epoch = 15
        self.speed_detach_velocity = True
        self.speed_joint_start_epoch = 999999

        self.speed_controller = FlowSpeedController(
            embedding_dim=3 * self.dim_latent,
            hidden_dim=self.speed_hidden_dim,
            dropout=self.speed_dropout,
            pop_speed_min=self.pop_speed_min,
            pop_speed_max=self.pop_speed_max,
            niche_speed_min=self.niche_speed_min,
            niche_speed_max=self.niche_speed_max,
        )
        self.pop_speed_frozen = False
        self._last_speed_anchor_loss_tensor = None
        self._last_low_conf_speed_loss_tensor = None
        self._init_speed_diagnostics()

        # Norm-controlled RF and noisy-target denoising.
        self.rf_norm_control = True
        self.flow_loss_type = "cosine"
        self.velocity_clamp = 5.0
        self.enable_target_denoising = True
        self.target_noise_std = 0.03
        self.target_denoise_weight = 0.001
        self.target_noise_start_epoch = 5

        self.loss_log_names = [
            "rank",
            "ib",
            "flow_match",
            "proto_align",
            "slot_div",
            "speed_anchor",
            "low_conf_speed",
            "target_denoise",
        ]
        self._last_target_denoise_loss_tensor = None
        self._init_norm_denoise_diagnostics()

    def _initialize_multimodal_backbone(self, config, dataset) -> None:
        """Initialize the multimodal graph backbone in its original registration order."""
        num_user = self.n_users
        num_item = self.n_items
        batch_size = config["train_batch_size"]
        dim_x = config["embedding_size"]
        self.feat_embed_dim = config["feat_embed_dim"]
        self.n_layers = config["n_mm_layers"]
        self.knn_k = config["knn_k"]
        self.mm_image_weight = config["mm_image_weight"]
        has_id = True
        self.num_freq_bands = config["num_freq_bands"]
        self.ib_direction = config["ib_direction"]
        self.ib_alpha = config["ib_alpha"]
        self.ib_mu = config["ib_mu"]
        self.ib_phi_plus = config["ib_phi_plus"]
        self.batch_size = batch_size
        self.num_user = num_user
        self.num_item = num_item
        self.aggr_mode = config["aggr_mode"]
        self.num_layer = config["num_layers"]
        self.dataset = dataset
        self.reg_weight = config["reg_weight"]
        self.ib_weight = config["ib_weight"]
        self.drop_rate = 0.1
        self.dim_latent = dim_x
        self.MLP_v = nn.Linear(self.dim_latent, self.dim_latent, bias=False, device=self.device, dtype=torch.float32)
        self.MLP_t = nn.Linear(self.dim_latent, self.dim_latent, bias=False, device=self.device, dtype=torch.float32)
        self.mm_adj = None

        self.user_id_embedding = nn.Embedding(self.n_users, self.dim_latent)
        self.item_id_embedding = nn.Embedding(self.n_items, self.dim_latent)
        nn.init.xavier_uniform_(self.user_id_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        dataset_path = os.path.abspath(config["data_path"] + config["dataset"])

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(
                self.v_feat, freeze=False
            )
            self.image_trs = nn.Linear(
                int(self.v_feat.shape[1]),
                int(self.feat_embed_dim),
                device=self.device,
                dtype=torch.float32,
            )
        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(
                self.t_feat, freeze=False
            )
            self.text_trs = nn.Linear(
                int(self.t_feat.shape[1]),
                int(self.feat_embed_dim),
                device=self.device,
                dtype=torch.float32,
            )

        mm_adj_mode = self._prism_mm_adj_mode()
        if mm_adj_mode not in {"both", "image", "text"}:
            raise ValueError(
                "PRISM multimodal adjacency mode must be one of 'both', 'image', or 'text', "
                "got {}".format(mm_adj_mode)
            )
        image_adj = None
        text_adj = None
        if mm_adj_mode == "both":
            if self.v_feat is not None:
                _, image_adj = self.get_knn_adj_mat(self.image_embedding.weight.detach())
            if self.t_feat is not None:
                _, text_adj = self.get_knn_adj_mat(self.text_embedding.weight.detach())
        elif mm_adj_mode == "image":
            if self.v_feat is None:
                raise ValueError("PRISM adjacency mode 'image' requires visual features")
            _, image_adj = self.get_knn_adj_mat(self.image_embedding.weight.detach())
        elif mm_adj_mode == "text":
            if self.t_feat is None:
                raise ValueError("PRISM adjacency mode 'text' requires text features")
            _, text_adj = self.get_knn_adj_mat(self.text_embedding.weight.detach())
        if mm_adj_mode == "image":
            self.mm_adj = image_adj
        elif mm_adj_mode == "text":
            self.mm_adj = text_adj
        elif image_adj is not None and text_adj is not None:
            self.mm_adj = (
                self.mm_image_weight * image_adj
                + (1.0 - self.mm_image_weight) * text_adj
            )
        else:
            self.mm_adj = image_adj if image_adj is not None else text_adj
        torch.save(self.mm_adj, self._prism_mm_adj_cache_path(dataset_path))
        self.use_item_graph = True

        train_interactions = dataset.inter_matrix(form="coo").astype(np.float32)
        edge_index = self.pack_edge_index(train_interactions)
        self.edge_index = (
            torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(self.device)
        )
        self.edge_index = torch.cat(
            (self.edge_index, self.edge_index[[1, 0]]), dim=1
        )

        self.weight_u = nn.Parameter(
            nn.init.xavier_normal_(
                torch.tensor(
                    np.random.randn(self.num_user, 3, 1),
                    dtype=torch.float32,
                    requires_grad=True,
                )
            )
        )
        self.weight_u.data = F.softmax(self.weight_u, dim=1)

        self.weight_i = nn.Parameter(
            nn.init.xavier_normal_(
                torch.tensor(
                    np.random.randn(self.num_item, 2, 1),
                    dtype=torch.float32,
                    requires_grad=True,
                )
            )
        )
        self.weight_i.data = F.softmax(self.weight_i, dim=1)

        self.item_index = torch.zeros([self.num_item], dtype=torch.long)
        index = []
        for i in range(self.num_item):
            self.item_index[i] = i
            index.append(i)
        self.drop_percent = self.drop_rate

        drop_item = torch.tensor(
            np.random.choice(
                self.item_index,
                int(self.num_item * self.drop_percent),
                replace=False,
            )
        )
        drop_item_single = drop_item

        self.dropv_node_idx_single = drop_item_single[
            : int(len(drop_item_single) * 1 / 3)
        ]
        self.dropt_node_idx_single = drop_item_single[
            int(len(drop_item_single) * 2 / 3) :
        ]
        self.dropv_node_idx = self.dropv_node_idx_single
        self.dropt_node_idx = self.dropt_node_idx_single

        mask_cnt = torch.zeros(self.num_item, dtype=int).tolist()
        for edge in edge_index:
            mask_cnt[edge[1] - self.num_user] += 1
        mask_dropv = []
        mask_dropt = []
        for idx, num in enumerate(mask_cnt):
            temp_false = [False] * num
            temp_true = [True] * num
            mask_dropv.extend(temp_false) if idx in self.dropv_node_idx else mask_dropv.extend(
                temp_true
            )
            mask_dropt.extend(temp_false) if idx in self.dropt_node_idx else mask_dropt.extend(
                temp_true
            )

        edge_index = edge_index[np.lexsort(edge_index.T[1, None])]
        edge_index_dropv = edge_index[mask_dropv]
        edge_index_dropt = edge_index[mask_dropt]

        self.edge_index_dropv = (
            torch.tensor(edge_index_dropv).t().contiguous().to(self.device)
        )
        self.edge_index_dropt = (
            torch.tensor(edge_index_dropt).t().contiguous().to(self.device)
        )
        self.edge_index_dropv = torch.cat(
            (self.edge_index_dropv, self.edge_index_dropv[[1, 0]]), dim=1
        )
        self.edge_index_dropt = torch.cat(
            (self.edge_index_dropt, self.edge_index_dropt[[1, 0]]), dim=1
        )

        self.MLP_user = nn.Linear(self.dim_latent * 2, self.dim_latent, device=self.device, dtype=torch.float32)

        if self.v_feat is not None:
            self.v_gcn = GCN(
                self.dataset,
                batch_size,
                num_user,
                num_item,
                dim_x,
                self.aggr_mode,
                num_layer=self.num_layer,
                has_id=has_id,
                dropout=self.drop_rate,
                dim_latent=self.dim_latent,
                device=self.device,
                features=self.v_feat,
            )
        if self.t_feat is not None:
            self.t_gcn = GCN(
                self.dataset,
                batch_size,
                num_user,
                num_item,
                dim_x,
                self.aggr_mode,
                num_layer=self.num_layer,
                has_id=has_id,
                dropout=self.drop_rate,
                dim_latent=self.dim_latent,
                device=self.device,
                features=self.t_feat,
            )

        self.id_gcn = GCN(
            self.dataset,
            batch_size,
            num_user,
            num_item,
            dim_x,
            self.aggr_mode,
            num_layer=self.num_layer,
            has_id=has_id,
            dropout=self.drop_rate,
            dim_latent=None,
            device=self.device,
            features=self.item_id_embedding.weight,
        )

        self.result_embed = nn.Parameter(
            nn.init.xavier_normal_(
                torch.tensor(
                    np.random.randn(num_user + num_item, self.dim_latent)
                )
            )
        ).to(self.device)

        self.FeqDecomposeOperator = FrequencyDecompositionModule(
            self.dim_latent,
            self.dim_latent,
            self.dim_latent,
            self.dim_latent,
            self.num_freq_bands,
            self.ib_direction,
            self.ib_alpha,
            self.ib_mu,
            self.ib_phi_plus,
            hidden_dim=16,
        )

    def get_knn_adj_mat(self, mm_embeddings):
        context_norm = mm_embeddings.div(
            torch.norm(mm_embeddings, p=2, dim=-1, keepdim=True)
        )
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        _, knn_ind = torch.topk(sim, self.knn_k, dim=-1)
        adj_size = sim.size()
        del sim
        indices0 = torch.arange(knn_ind.shape[0]).to(self.device)
        indices0 = torch.unsqueeze(indices0, 1)
        indices0 = indices0.expand(-1, self.knn_k)
        indices = torch.stack((torch.flatten(indices0), torch.flatten(knn_ind)), 0)
        return indices, self.compute_normalized_laplacian(indices, adj_size)

    def compute_normalized_laplacian(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        cols_inv_sqrt = r_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return torch.sparse.FloatTensor(indices, values, adj_size)

    def pack_edge_index(self, inter_mat):
        rows = inter_mat.row
        cols = inter_mat.col + self.n_users
        return np.column_stack((rows, cols))

    @staticmethod
    def _first_tensor(output):
        return output[0] if isinstance(output, (tuple, list)) else output

    def _prism_mm_adj_mode(self):
        """Return the feature graph sources used by the PRISM item backbone."""
        return "both"

    def _prism_mm_adj_cache_path(self, dataset_path):
        """Return the cache path for this model's item feature graph."""
        return os.path.join(dataset_path, "mm_adj_{}.pt".format(self.knn_k))

    def _call_prism_gcn(self, gcn, primary_edge_index: torch.Tensor, features: torch.Tensor):
        try:
            return self._first_tensor(gcn(primary_edge_index, features))
        except TypeError:
            full_edge_index = getattr(self, "edge_index", primary_edge_index)
            return self._first_tensor(gcn(primary_edge_index, full_edge_index, features))

    def _zero_modality_rep(self, ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(ref)

    def _encode_modalities(self):
        edge_index = getattr(self, "edge_index", None)
        if edge_index is None:
            raise AttributeError("PRISM requires edge_index from backbone initialization")
        id_edge_index = getattr(self, "edge_index_dropv", edge_index)
        text_edge_index = getattr(self, "edge_index_dropt", edge_index)
        id_rep = self._call_prism_gcn(self.id_gcn, id_edge_index, self.item_id_embedding.weight)

        if getattr(self, "v_gcn", None) is not None and getattr(self, "image_embedding", None) is not None:
            v_rep = self._call_prism_gcn(self.v_gcn, id_edge_index, self.image_embedding.weight)
        else:
            v_rep = self._zero_modality_rep(id_rep)
        if getattr(self, "t_gcn", None) is not None and getattr(self, "text_embedding", None) is not None:
            t_rep = self._call_prism_gcn(self.t_gcn, text_edge_index, self.text_embedding.weight)
        else:
            t_rep = self._zero_modality_rep(id_rep)
        return id_rep, v_rep, t_rep

    def _prism_item_graph_propagate(self, item_rep: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "use_item_graph", False) or getattr(self, "mm_adj", None) is None:
            return item_rep
        if hasattr(self, "_propagate_sparse"):
            return self._propagate_sparse(self.mm_adj, item_rep, self._prism_num_mm_layers())
        out = item_rep
        adj = self.mm_adj
        for _ in range(self._prism_num_mm_layers()):
            out = torch.sparse.mm(adj, out) if getattr(adj, "is_sparse", False) else torch.mm(adj, out)
        return out

    def _prism_num_mm_layers(self) -> int:
        return int(getattr(self, "num_mm_layers", getattr(self, "n_layers", 0)))

    def _build_fusion(self):
        config = self._prism_config
        wavelet_num_bands = int(_scalar(config["prism_wavelet_num_bands"], self.num_freq_bands))
        self.num_freq_bands = int(_scalar(self.num_freq_bands, wavelet_num_bands))
        if wavelet_num_bands != self.num_freq_bands:
            raise ValueError(
                f"prism_wavelet_num_bands ({wavelet_num_bands}) must equal num_freq_bands ({self.num_freq_bands})"
            )
        self.prism_wavelet_scales = _as_float_list(config["prism_wavelet_scales"], [0.5, 1.0, 2.0])
        self.prism_wavelet_cheb_order = int(_scalar(config["prism_wavelet_cheb_order"], 5))
        self.prism_wavelet_lambda_max = float(_scalar(config["prism_wavelet_lambda_max"], 2.0))

        user_adj = self._build_user_wavelet_adj()
        item_adj = self._build_item_wavelet_adj()
        user_laplacian = build_normalized_laplacian(user_adj)
        item_laplacian = build_normalized_laplacian(item_adj)
        user_rescaled_laplacian = rescale_laplacian(user_laplacian, self.prism_wavelet_lambda_max)
        item_rescaled_laplacian = rescale_laplacian(item_laplacian, self.prism_wavelet_lambda_max)

        self.prism_user_graph_nnz = int(user_adj._nnz())
        self.prism_item_graph_nnz = int(item_adj._nnz())
        self.freq_module = self.frequency_module_class(
            dim_latent=self.dim_latent,
            num_bands=self.num_freq_bands,
            ib_direction=self.ib_direction,
            ib_alpha=self.ib_alpha,
            ib_mu=self.ib_mu,
            ib_phi_plus=self.ib_phi_plus,
            user_rescaled_laplacian=user_rescaled_laplacian,
            item_rescaled_laplacian=item_rescaled_laplacian,
            wavelet_scales=self.prism_wavelet_scales,
            cheb_order=self.prism_wavelet_cheb_order,
            lambda_max=self.prism_wavelet_lambda_max,
            device=self.device,
        )

    def _scipy_to_sparse_tensor(self, adj, shape):
        adj = adj.tocoo().astype(np.float32)
        if adj.nnz == 0:
            return sparse_eye(shape[0], device=self.device, dtype=torch.float32)
        indices = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64)).to(self.device)
        values = torch.from_numpy(adj.data.astype(np.float32)).to(self.device)
        return torch.sparse_coo_tensor(indices, values, shape, device=self.device, dtype=torch.float32).coalesce()

    def _build_user_wavelet_adj(self):
        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32).tocsr()
        user_adj = (inter_mat @ inter_mat.T).tolil()
        user_adj.setdiag(0)
        user_adj = user_adj.tocoo()
        user_adj.eliminate_zeros()
        return self._scipy_to_sparse_tensor(user_adj, (self.num_user, self.num_user))

    def _build_item_wavelet_adj(self):
        if self.use_item_graph and self.mm_adj is not None:
            return self.mm_adj.to(device=self.device, dtype=torch.float32).coalesce()
        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32).tocsr()
        item_adj = (inter_mat.T @ inter_mat).tolil()
        item_adj.setdiag(0)
        item_adj = item_adj.tocoo()
        item_adj.eliminate_zeros()
        return self._scipy_to_sparse_tensor(item_adj, (self.num_item, self.num_item))

    def set_epoch(self, epoch_idx: int) -> None:
        self.current_epoch = int(epoch_idx)

    def clear_eval_target_cache(self) -> None:
        self._eval_target_cache = None

    def _build_history_buffers(self) -> None:
        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32)
        rows = torch.from_numpy(inter_mat.row.astype(np.int64)).to(self.device)
        cols = torch.from_numpy(inter_mat.col.astype(np.int64)).to(self.device)
        user_degree = torch.bincount(rows, minlength=self.num_user).to(dtype=torch.float32, device=self.device)
        item_degree = torch.bincount(cols, minlength=self.num_item).to(dtype=torch.float32, device=self.device)
        user_activity = _minmax_normalize(torch.log1p(user_degree)).view(self.num_user, 1)
        item_popularity_prior = _minmax_normalize(torch.log1p(item_degree)).view(self.num_item, 1)

        history_adj, crow, col, val = self._build_history_graph(inter_mat)
        user_history_popularity_all = torch.sparse.mm(history_adj, item_popularity_prior)
        self.register_buffer("user_activity", user_activity)
        self.register_buffer("item_popularity_prior", item_popularity_prior)
        self.register_buffer("user_history_adj", history_adj)
        self.register_buffer("history_crow_indices", crow)
        self.register_buffer("history_col_indices", col)
        self.register_buffer("history_values", val)
        self.register_buffer("user_history_popularity_all", user_history_popularity_all)

    def _build_history_graph(self, inter_mat):
        csr = inter_mat.tocsr().astype(np.float32)
        row_counts = np.diff(csr.indptr).astype(np.float32)
        row_ids = np.repeat(np.arange(self.num_user, dtype=np.int64), np.diff(csr.indptr))
        if csr.data.size > 0:
            csr.data = np.ones_like(csr.data, dtype=np.float32)
            csr.data = csr.data / np.maximum(row_counts[row_ids], 1.0)

        crow = torch.from_numpy(csr.indptr.astype(np.int64)).to(self.device)
        col = torch.from_numpy(csr.indices.astype(np.int64)).to(self.device)
        val = torch.from_numpy(csr.data.astype(np.float32)).to(self.device)
        row = torch.from_numpy(row_ids).to(self.device)
        if row.numel() > 0:
            indices = torch.stack([row, col], dim=0)
        else:
            indices = torch.empty(2, 0, device=self.device, dtype=torch.long)
        history_adj = torch.sparse_coo_tensor(
            indices, val, (self.num_user, self.num_item), device=self.device, dtype=torch.float32
        ).coalesce()
        return history_adj, crow, col, val

    def _build_user_history_adj_batch(self, users: torch.Tensor) -> torch.Tensor:
        users = users.to(self.device, dtype=torch.long)
        starts = self.history_crow_indices[users]
        ends = self.history_crow_indices[users + 1]
        counts = (ends - starts).to(dtype=torch.long)
        if int(counts.sum().detach().cpu()) == 0:
            empty_indices = torch.empty(2, 0, device=self.device, dtype=torch.long)
            empty_values = torch.empty(0, device=self.device, dtype=torch.float32)
            return torch.sparse_coo_tensor(
                empty_indices,
                empty_values,
                (users.numel(), self.num_item),
                device=self.device,
                dtype=torch.float32,
            ).coalesce()

        slices = []
        for start, end in zip(starts.detach().cpu().tolist(), ends.detach().cpu().tolist()):
            if end > start:
                slices.append(torch.arange(start, end, device=self.device, dtype=torch.long))
        positions = torch.cat(slices, dim=0)
        row = torch.repeat_interleave(torch.arange(users.numel(), device=self.device), counts)
        col = self.history_col_indices[positions]
        val = self.history_values[positions]
        return torch.sparse_coo_tensor(
            torch.stack([row, col], dim=0),
            val,
            (users.numel(), self.num_item),
            device=self.device,
            dtype=torch.float32,
        ).coalesce()

    def _build_slot_history_buffers(self) -> None:
        max_len = self.slot_target_max_history_len
        hist_pad_np = np.zeros((self.num_user, max_len), dtype=np.int64)
        hist_mask_np = np.zeros((self.num_user, max_len), dtype=np.bool_)
        crow = self.history_crow_indices.detach().cpu().numpy()
        cols = self.history_col_indices.detach().cpu().numpy()
        for user_idx in range(self.num_user):
            start = int(crow[user_idx])
            end = int(crow[user_idx + 1])
            user_items = cols[start : min(end, start + max_len)]
            length = int(user_items.shape[0])
            if length > 0:
                hist_pad_np[user_idx, :length] = user_items
                hist_mask_np[user_idx, :length] = True
        self.register_buffer("hist_pad", torch.from_numpy(hist_pad_np).to(self.device))
        self.register_buffer("hist_mask", torch.from_numpy(hist_mask_np).to(self.device))

    def _forward_bundle(self) -> Dict[str, torch.Tensor]:
        id_rep, v_rep, t_rep = self._encode_modalities()
        all_rep = torch.cat([id_rep, v_rep, t_rep], dim=1)
        user_rep = all_rep[: self.num_user]
        item_rep = all_rep[self.num_user :]
        item_graph_rep = self._prism_item_graph_propagate(item_rep)

        user_final, item_final, ib_loss, user_bands, fused_item_bands = self.freq_module.forward_with_bands(
            user_rep, item_rep, item_graph_rep
        )
        user_low, user_mid, user_high = user_bands
        item_low, item_mid, item_high = fused_item_bands
        activity = self.user_activity.to(device=user_final.device, dtype=user_final.dtype)
        rho = self.item_popularity_prior.to(device=item_final.device, dtype=item_final.dtype)
        user_pop = F.normalize(activity * user_low + (1.0 - activity) * user_mid, dim=-1)
        user_niche = F.normalize((1.0 - activity) * user_high + activity * user_mid, dim=-1)
        item_pop = F.normalize(rho * item_low + (1.0 - rho) * item_mid, dim=-1)
        item_niche = F.normalize((1.0 - rho) * item_high + rho * item_mid, dim=-1)
        return {
            "user_final": user_final,
            "item_final": item_final,
            "ib_loss": ib_loss,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "item_pop": item_pop,
            "item_niche": item_niche,
        }

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bundle = self._forward_bundle()
        return bundle["user_final"], bundle["item_final"], bundle["ib_loss"]

    @staticmethod
    def _normalize_target(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)

    def _get_eval_target_cache(self, bundle: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self._eval_target_cache is None:
            with torch.no_grad():
                target_pop_all = self._normalize_target(
                    torch.sparse.mm(self.user_history_adj, bundle["item_pop"].detach())
                )
                target_niche_all = self._normalize_target(
                    torch.sparse.mm(self.user_history_adj, bundle["item_niche"].detach())
                )
                self._eval_target_cache = {
                    "target_pop_all": target_pop_all.detach(),
                    "target_niche_all": target_niche_all.detach(),
                }
        return self._eval_target_cache

    def _get_positive_targets(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        users = users.to(self.device, dtype=torch.long)
        if use_eval_cache:
            cache = self._get_eval_target_cache(bundle)
            target_pop = cache["target_pop_all"][users]
            target_niche = cache["target_niche_all"][users]
        else:
            history_adj_batch = self._build_user_history_adj_batch(users)
            target_pop = self._normalize_target(torch.sparse.mm(history_adj_batch, bundle["item_pop"]))
            target_niche = self._normalize_target(torch.sparse.mm(history_adj_batch, bundle["item_niche"]))

        if self.detach_positive_target or use_eval_cache:
            target_pop = target_pop.detach()
            target_niche = target_niche.detach()
        dtype = bundle["user_final"].dtype
        user_activity = self.user_activity[users].to(device=self.device, dtype=dtype)
        user_history_popularity = self.user_history_popularity_all[users].to(device=self.device, dtype=dtype)
        return target_pop, target_niche, user_activity, user_history_popularity

    def _score_pair_values(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        base_score = torch.sum(bundle["user_final"][users] * bundle["item_final"][items], dim=-1)
        if proto_bundle is None:
            return base_score
        proto_score = torch.sum(proto_bundle["z_pop"] * bundle["item_pop"][items], dim=-1)
        proto_score = proto_score + torch.sum(
            proto_bundle["z_niche"] * bundle["item_niche"][items], dim=-1
        )
        return base_score + self.proto_score_weight * proto_score

    def predict(self, interaction):
        users = interaction[0]
        items = interaction[1]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=not self.training)
        return self._score_pair_values(users, items, bundle, proto_bundle)

    def _score_all_items(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        users = users.to(self.device, dtype=torch.long)
        user_final = bundle["user_final"][users]
        chunk_size = self.eval_item_chunk_size if self.eval_item_chunk_size > 0 else self.num_item
        if self.num_item <= chunk_size:
            base_scores = user_final @ bundle["item_final"].t()
            proto_scores = proto_bundle["z_pop"] @ bundle["item_pop"].t()
            proto_scores = proto_scores + proto_bundle["z_niche"] @ bundle["item_niche"].t()
            with torch.no_grad():
                self.last_proto_score_mean = float(proto_scores.mean().detach().cpu())
            return base_scores + self.proto_score_weight * proto_scores

        scores = torch.empty(user_final.size(0), self.num_item, device=self.device, dtype=user_final.dtype)
        proto_sum = user_final.new_zeros(())
        proto_count = 0
        for start in range(0, self.num_item, chunk_size):
            end = min(start + chunk_size, self.num_item)
            proto_chunk = proto_bundle["z_pop"] @ bundle["item_pop"][start:end].t()
            proto_chunk = proto_chunk + proto_bundle["z_niche"] @ bundle["item_niche"][start:end].t()
            scores[:, start:end] = (
                user_final @ bundle["item_final"][start:end].t() + self.proto_score_weight * proto_chunk
            )
            with torch.no_grad():
                proto_sum = proto_sum + proto_chunk.detach().sum()
                proto_count += proto_chunk.numel()
        with torch.no_grad():
            self.last_proto_score_mean = float((proto_sum / max(proto_count, 1)).detach().cpu())
        return scores

    def full_sort_predict(self, interaction):
        users = interaction[0]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=not self.training)
        return self._score_all_items(users, bundle, proto_bundle)

    def _base_rank_loss_from_scores(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
        if self.prism_loss_type == "bpr":
            return F.softplus(neg_scores - pos_scores).mean()
        logits = torch.cat([pos_scores, neg_scores], dim=0)
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)], dim=0)
        return F.binary_cross_entropy_with_logits(logits, labels)

    def _prototype_support(
        self,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        support_pop = F.cosine_similarity(proto_bundle["z_pop"], bundle["item_pop"][items], dim=-1)
        support_niche = F.cosine_similarity(proto_bundle["z_niche"], bundle["item_niche"][items], dim=-1)
        support = 0.5 * support_pop + 0.5 * support_niche
        if self.detach_prototype_support:
            support = support.detach()
        return support

    def _adaptive_rank_risk_terms(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        support_neg: torch.Tensor,
        neg_items: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_for_risk = pos_scores.detach() if self.detach_adaptive_risk else pos_scores
        neg_for_risk = neg_scores.detach() if self.detach_adaptive_risk else neg_scores
        support_for_risk = support_neg.detach() if self.detach_prototype_support else support_neg

        hardness = torch.sigmoid(
            (neg_for_risk - pos_for_risk + self.hard_negative_margin)
            / self.hard_negative_temperature
        )
        out_scope = torch.sigmoid(
            (self.prototype_support_threshold - support_for_risk)
            / self.prototype_support_temperature
        )
        if hasattr(self, "item_popularity_prior"):
            rho_neg = self.item_popularity_prior[neg_items].to(
                device=neg_scores.device, dtype=neg_scores.dtype
            ).view(-1)
            pop_factor = 1.0 + self.popularity_risk_alpha * rho_neg.detach()
        else:
            pop_factor = neg_scores.new_ones(neg_scores.shape)
        risk = torch.clamp(hardness * out_scope * pop_factor, min=0.0, max=1.0)
        if self.detach_adaptive_risk:
            risk = risk.detach()

        adaptive_margin = (
            self.adaptive_margin_max * risk
            if self.enable_adaptive_margin
            else torch.zeros_like(risk)
        )
        pair_weight = (
            1.0 + self.adaptive_weight_alpha * risk
            if self.enable_adaptive_pair_weight
            else torch.ones_like(risk)
        )
        pair_weight = torch.clamp(pair_weight, max=self.adaptive_weight_max)
        return risk, adaptive_margin, pair_weight

    def _adaptive_rank_loss_is_active(self) -> bool:
        if not self.enable_adaptive_rank_loss:
            return False
        return (
            self.current_epoch
            >= self.adaptive_rank_start_epoch + self.adaptive_rank_metric_only_epochs
        )

    def _adaptive_rank_loss(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        base_loss = self._base_rank_loss_from_scores(pos_scores, neg_scores)
        support_pos = self._prototype_support(pos_items, bundle, proto_bundle)
        support_neg = self._prototype_support(neg_items, bundle, proto_bundle)
        risk, adaptive_margin, pair_weight = self._adaptive_rank_risk_terms(
            pos_scores, neg_scores, support_neg, neg_items
        )

        with torch.no_grad():
            support_pos_mean = support_pos.detach().mean()
            support_neg_mean = support_neg.detach().mean()
            self.last_positive_support_mean = float(support_pos_mean.cpu())
            self.last_negative_support_mean = float(support_neg_mean.cpu())
            self.last_support_gap = float((support_pos_mean - support_neg_mean).cpu())
            self.last_adaptive_risk_mean = float(risk.detach().mean().cpu())
            self.last_adaptive_risk_max = float(risk.detach().max().cpu())
            self.last_adaptive_margin_mean = float(adaptive_margin.detach().mean().cpu())
            self.last_adaptive_weight_mean = float(pair_weight.detach().mean().cpu())
            self.last_hard_negative_ratio = float(
                (neg_scores.detach() > pos_scores.detach() - self.hard_negative_margin)
                .to(dtype=torch.float32)
                .mean()
                .cpu()
            )
            self.last_protected_negative_ratio = float(
                (support_neg.detach() > self.prototype_support_threshold)
                .to(dtype=torch.float32)
                .mean()
                .cpu()
            )

        if not self._adaptive_rank_loss_is_active():
            return base_loss
        if self.prism_loss_type == "bpr":
            return (pair_weight * F.softplus(neg_scores - pos_scores + adaptive_margin)).mean()

        pos_loss = F.binary_cross_entropy_with_logits(
            pos_scores, torch.ones_like(pos_scores), reduction="none"
        )
        if self.use_soft_negative_label:
            neg_label = self.soft_negative_label_max * support_neg.detach().clamp(0.0, 1.0)
        else:
            neg_label = torch.zeros_like(neg_scores)
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_scores + adaptive_margin, neg_label, reduction="none"
        )
        return (pos_loss + pair_weight * neg_loss).mean()

    @staticmethod
    def _clamp_speed(value: float, speed_min: float, speed_max: float) -> float:
        return min(max(float(value), float(speed_min)), min(float(speed_max), 1.0))

    def _init_speed_diagnostics(self) -> None:
        self.last_pop_eta_mean = None
        self.last_pop_eta_std = None
        self.last_pop_eta_min = None
        self.last_pop_eta_max = None
        self.last_niche_eta_mean = None
        self.last_niche_eta_std = None
        self.last_niche_eta_min = None
        self.last_niche_eta_max = None
        self.last_niche_eta_high_conf_mean = None
        self.last_niche_eta_low_conf_mean = None
        self.last_speed_anchor_loss = None
        self.last_low_conf_speed_loss = None
        self.last_eta_high_dist_mean = None
        self.last_eta_low_dist_mean = None
        self.last_eta_dist_gap = None
        self.last_eta_high_mass_mean = None
        self.last_eta_low_mass_mean = None
        self.last_eta_mass_gap = None
        self.last_eta_high_gate_mean = None
        self.last_eta_low_gate_mean = None
        self.last_eta_gate_gap = None

    def pre_epoch_processing(self):
        return None

    def _detach_generate_velocity(self) -> bool:
        return self.speed_detach_velocity and self.current_epoch < self.speed_joint_start_epoch

    def _pop_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_pop_speed
            and not self.pop_speed_frozen
            and self.current_epoch >= self.speed_start_epoch
        )

    def _niche_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_niche_speed
            and self.current_epoch >= self.niche_speed_start_epoch
        )

    @staticmethod
    def _distance(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(x0, x1, dim=-1, eps=1e-8).unsqueeze(-1)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if bool(mask.any().detach().cpu()):
            return values[mask].mean()
        return values.mean()

    def _fixed_eta(self, ref: torch.Tensor, shape: Tuple[int, ...], value: float) -> torch.Tensor:
        return ref.new_full(shape, float(value))

    def _compute_pop_speed(
        self,
        user_pop: torch.Tensor,
        target_pop: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        dist_pop = self._distance(user_pop, target_pop)
        if not self.enable_speed_control:
            return self._fixed_eta(user_pop, (user_pop.size(0), 1), 1.0), dist_pop, False
        if self.pop_speed_frozen:
            return self._fixed_eta(user_pop, (user_pop.size(0), 1), self.pop_speed_prior), dist_pop, False
        if self._pop_speed_active():
            eta_pop, dist_pop = self.speed_controller.popular_speed(
                user_pop, target_pop, user_activity, user_history_popularity
            )
            return eta_pop, dist_pop, True
        return self._fixed_eta(user_pop, (user_pop.size(0), 1), self.pop_fixed_speed), dist_pop, False

    def _compute_niche_speed(
        self,
        user_niche_slots: torch.Tensor,
        target_niche_slots: torch.Tensor,
        slot_embedding: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        dist_niche = self._distance(user_niche_slots, target_niche_slots)
        shape = (user_niche_slots.size(0), user_niche_slots.size(1), 1)
        if not self.enable_speed_control:
            return self._fixed_eta(user_niche_slots, shape, 1.0), dist_niche, False
        if self._niche_speed_active():
            eta_niche, dist_niche = self.speed_controller.niche_slot_speed(
                user_niche_slots,
                target_niche_slots,
                slot_embedding,
                niche_gate,
                slot_mass,
                user_activity,
                user_history_popularity,
            )
            return eta_niche, dist_niche, True
        return self._fixed_eta(user_niche_slots, shape, self.niche_fixed_speed), dist_niche, False

    def _speed_losses(
        self,
        eta_pop: torch.Tensor,
        eta_niche_slots: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: Optional[torch.Tensor],
        pop_active: bool,
        niche_active: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        zero = eta_pop.new_zeros(())
        pop_anchor = (eta_pop - self.pop_speed_prior).pow(2).mean() if pop_active else zero
        if niche_active:
            niche_anchor = (
                niche_gate.detach() * (eta_niche_slots.squeeze(-1) - self.niche_speed_prior).pow(2)
            ).mean()
        else:
            niche_anchor = zero
        speed_anchor = pop_anchor + niche_anchor

        if not niche_active or slot_mass is None:
            return speed_anchor, zero, None
        mass = slot_mass.to(device=eta_niche_slots.device, dtype=eta_niche_slots.dtype)
        denom = mass.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        normalized_slot_mass = (mass / denom).clamp(0.0, 1.0)
        confidence = normalized_slot_mass.detach() * niche_gate.detach()
        low_conf_speed = (
            (1.0 - confidence) * (eta_niche_slots.squeeze(-1) - self.niche_speed_min).pow(2)
        ).mean()
        return speed_anchor, low_conf_speed, confidence

    def _update_speed_diagnostics(
        self,
        eta_pop: torch.Tensor,
        eta_niche_slots: torch.Tensor,
        dist_niche: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        confidence: Optional[torch.Tensor],
        speed_anchor_loss: torch.Tensor,
        low_conf_speed_loss: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            pop_eta = eta_pop.detach()
            niche_eta = eta_niche_slots.detach()
            niche_eta_2d = niche_eta.squeeze(-1)
            self.last_pop_eta_mean = float(pop_eta.mean().cpu())
            self.last_pop_eta_std = float(pop_eta.std(unbiased=False).cpu())
            self.last_pop_eta_min = float(pop_eta.min().cpu())
            self.last_pop_eta_max = float(pop_eta.max().cpu())
            self.last_niche_eta_mean = float(niche_eta.mean().cpu())
            self.last_niche_eta_std = float(niche_eta.std(unbiased=False).cpu())
            self.last_niche_eta_min = float(niche_eta.min().cpu())
            self.last_niche_eta_max = float(niche_eta.max().cpu())
            self.last_speed_anchor_loss = float(speed_anchor_loss.detach().cpu())
            self.last_low_conf_speed_loss = float(low_conf_speed_loss.detach().cpu())

            if confidence is None:
                confidence = torch.ones_like(niche_eta_2d)
            conf = confidence.to(device=niche_eta_2d.device, dtype=niche_eta_2d.dtype)
            conf_threshold = conf.mean()
            high_conf_mask = conf >= conf_threshold
            low_conf_mask = ~high_conf_mask
            self.last_niche_eta_high_conf_mean = float(self._masked_mean(niche_eta_2d, high_conf_mask).cpu())
            self.last_niche_eta_low_conf_mean = float(self._masked_mean(niche_eta_2d, low_conf_mask).cpu())

            eta_flat = niche_eta_2d.reshape(-1)
            dist_flat = dist_niche.detach().squeeze(-1).reshape(-1)
            mass_flat = slot_mass.detach().to(device=eta_flat.device, dtype=eta_flat.dtype).reshape(-1)
            gate_flat = niche_gate.detach().to(device=eta_flat.device, dtype=eta_flat.dtype).reshape(-1)
            high_eta_mask = eta_flat > eta_flat.mean()
            low_eta_mask = ~high_eta_mask
            high_dist = self._masked_mean(dist_flat, high_eta_mask)
            low_dist = self._masked_mean(dist_flat, low_eta_mask)
            high_mass = self._masked_mean(mass_flat, high_eta_mask)
            low_mass = self._masked_mean(mass_flat, low_eta_mask)
            high_gate = self._masked_mean(gate_flat, high_eta_mask)
            low_gate = self._masked_mean(gate_flat, low_eta_mask)
            self.last_eta_high_dist_mean = float(high_dist.cpu())
            self.last_eta_low_dist_mean = float(low_dist.cpu())
            self.last_eta_dist_gap = float((high_dist - low_dist).cpu())
            self.last_eta_high_mass_mean = float(high_mass.cpu())
            self.last_eta_low_mass_mean = float(low_mass.cpu())
            self.last_eta_mass_gap = float((high_mass - low_mass).cpu())
            self.last_eta_high_gate_mean = float(high_gate.cpu())
            self.last_eta_low_gate_mean = float(low_gate.cpu())
            self.last_eta_gate_gap = float((high_gate - low_gate).cpu())

    def _init_norm_denoise_diagnostics(self) -> None:
        self.last_rf_x0_norm_mean = None
        self.last_rf_x1_norm_mean = None
        self.last_rf_z_norm_mean = None
        self.last_flow_cosine_loss = None
        self.last_target_noise_std = None
        self.last_target_denoise_loss = None
        self.last_cos_z_target_clean = None

    def _rf_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) if self.rf_norm_control else x

    def _target_noise_active(self, use_eval_cache: bool) -> bool:
        return (
            self.training
            and not use_eval_cache
            and self.enable_target_denoising
            and self.current_epoch >= self.target_noise_start_epoch
            and self.target_noise_std > 0.0
        )

    def _target_condition(self, target_clean: torch.Tensor, active: bool) -> torch.Tensor:
        if not active:
            return target_clean
        noise = self.target_noise_std * torch.randn_like(target_clean)
        return F.normalize(target_clean + noise, dim=-1)

    def _flow_loss_each(
        self, pred_velocity: torch.Tensor, target_velocity: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.velocity_clamp > 0:
            pred_velocity = torch.clamp(pred_velocity, min=-self.velocity_clamp, max=self.velocity_clamp)
        pred_dir = F.normalize(pred_velocity, dim=-1)
        target_dir = F.normalize(target_velocity, dim=-1)
        cosine_loss = 1.0 - F.cosine_similarity(pred_dir, target_dir, dim=-1)
        mse_loss = F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)
        if self.flow_loss_type == "cosine":
            return cosine_loss, cosine_loss
        if self.flow_loss_type == "mse":
            return mse_loss, cosine_loss
        return mse_loss + cosine_loss, cosine_loss

    @staticmethod
    def _mean2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (a + b)

    def _denoise_metrics(
        self,
        z_pop: torch.Tensor,
        target_pop_clean: torch.Tensor,
        z_niche_slots: torch.Tensor,
        target_niche_slots_clean: torch.Tensor,
        niche_gate: torch.Tensor,
        denoise_active: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pop_cos = F.cosine_similarity(z_pop, target_pop_clean, dim=-1)
        slot_cos = F.cosine_similarity(z_niche_slots, target_niche_slots_clean, dim=-1)
        pop_loss = (1.0 - pop_cos).mean()
        niche_loss = (niche_gate.detach() * (1.0 - slot_cos)).sum(dim=-1).mean()
        denoise_metric = pop_loss + niche_loss
        cos_metric = self._mean2(
            pop_cos.mean(), (niche_gate.detach() * slot_cos).sum(dim=-1).mean()
        )
        if not denoise_active:
            return z_pop.new_zeros(()), cos_metric
        return denoise_metric, cos_metric

    def _generate_positive_prototypes(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Dict[str, torch.Tensor]:
        target_pop, target_niche, user_activity, user_history_popularity = self._get_positive_targets(
            users, bundle, use_eval_cache=use_eval_cache
        )
        users = users.to(self.device, dtype=torch.long)
        user_base = bundle["user_final"][users]
        user_pop = self._rf_normalize(bundle["user_pop"][users])
        user_niche = bundle["user_niche"][users]
        target_pop_clean = self._rf_normalize(target_pop.detach())
        target_niche_clean = self._rf_normalize(target_niche.detach())
        denoise_active = self._target_noise_active(use_eval_cache)
        target_pop_condition = self._target_condition(target_pop_clean, denoise_active)

        eta_pop, dist_pop, pop_active = self._compute_pop_speed(
            user_pop, target_pop_clean, user_activity, user_history_popularity
        )
        detach_velocity = self._detach_generate_velocity()
        z_pop, eta_pop = self.flow_pop.generate(
            stream_user=user_pop,
            user_base=user_base,
            history_context=target_pop_condition,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            speed=eta_pop,
            detach_velocity=detach_velocity,
            return_speed=True,
        )
        z_pop = self._rf_normalize(z_pop)

        slot_logits, niche_gate, user_niche_slots = self.niche_slot_router(
            user_base=user_base,
            user_niche=user_niche,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        user_niche_slots = self._rf_normalize(user_niche_slots)
        slot_embedding = self.niche_slot_router.slot_embedding_weight
        target_niche_slots, slot_mass, empty_slot_ratio = self.niche_target_builder(
            users=users,
            item_niche=bundle["item_niche"],
            slot_embedding=slot_embedding,
            target_pos_niche=target_niche_clean,
            hist_pad=self.hist_pad,
            hist_mask=self.hist_mask,
        )
        target_niche_slots_clean = self._rf_normalize(target_niche_slots.detach())
        target_niche_slots_condition = self._target_condition(target_niche_slots_clean, denoise_active)
        eta_niche_slots, dist_niche, niche_active = self._compute_niche_speed(
            user_niche_slots,
            target_niche_slots_clean,
            slot_embedding,
            niche_gate,
            slot_mass,
            user_activity,
            user_history_popularity,
        )
        z_niche_slots, eta_niche_slots = self.flow_niche.generate(
            stream_user=user_niche_slots,
            user_base=user_base,
            history_context=target_niche_slots_condition,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            slot_embedding=slot_embedding,
            speed=eta_niche_slots,
            detach_velocity=detach_velocity,
            return_speed=True,
        )
        z_niche_slots = self._rf_normalize(z_niche_slots)
        z_niche_mix = (niche_gate.unsqueeze(-1) * z_niche_slots).sum(dim=1)

        speed_anchor_loss, low_conf_speed_loss, confidence = self._speed_losses(
            eta_pop, eta_niche_slots, niche_gate, slot_mass, pop_active, niche_active
        )
        self._last_speed_anchor_loss_tensor = speed_anchor_loss
        self._last_low_conf_speed_loss_tensor = low_conf_speed_loss
        self._update_speed_diagnostics(
            eta_pop,
            eta_niche_slots,
            dist_niche,
            niche_gate,
            slot_mass,
            confidence,
            speed_anchor_loss,
            low_conf_speed_loss,
        )

        denoise_loss, cos_z_clean = self._denoise_metrics(
            z_pop,
            target_pop_clean,
            z_niche_slots,
            target_niche_slots_clean,
            niche_gate,
            denoise_active,
        )
        self._last_target_denoise_loss_tensor = denoise_loss

        with torch.no_grad():
            gate = niche_gate.detach()
            entropy = -(gate * gate.clamp_min(1e-12).log()).sum(dim=-1).mean()
            self.last_z_pos_pop_norm = float(z_pop.norm(dim=-1).mean().detach().cpu())
            self.last_z_pos_niche_norm = float(z_niche_mix.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_pop_norm = float(target_pop_clean.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_niche_norm = float(target_niche_clean.norm(dim=-1).mean().detach().cpu())
            self.last_niche_gate_entropy = float(entropy.cpu())
            self.last_niche_gate_max = float(gate.max(dim=-1).values.mean().cpu())
            self.last_avg_active_slots = float(
                (gate > 0.1).to(dtype=torch.float32).sum(dim=-1).mean().cpu()
            )
            self.last_slot_sim_offdiag = float(slot_offdiag_similarity(z_niche_slots).detach().cpu())
            self.last_empty_slot_ratio = float(empty_slot_ratio.detach().cpu())
            self.last_rf_x0_norm_mean = float(
                self._mean2(
                    user_pop.norm(dim=-1).mean(), user_niche_slots.norm(dim=-1).mean()
                ).detach().cpu()
            )
            self.last_rf_x1_norm_mean = float(
                self._mean2(
                    target_pop_clean.norm(dim=-1).mean(),
                    target_niche_slots_clean.norm(dim=-1).mean(),
                ).detach().cpu()
            )
            self.last_rf_z_norm_mean = float(
                self._mean2(
                    z_pop.norm(dim=-1).mean(), z_niche_slots.norm(dim=-1).mean()
                ).detach().cpu()
            )
            self.last_target_noise_std = float(self.target_noise_std if denoise_active else 0.0)
            self.last_target_denoise_loss = float(denoise_loss.detach().cpu())
            self.last_cos_z_target_clean = float(cos_z_clean.detach().cpu())

        return {
            "z_pop": z_pop,
            "z_niche": z_niche_mix,
            "z_niche_mix": z_niche_mix,
            "z_niche_slots": z_niche_slots,
            "target_pop": target_pop_clean,
            "target_niche": target_niche_clean,
            "target_niche_slots": target_niche_slots_clean,
            "target_pop_condition": target_pop_condition,
            "target_niche_slots_condition": target_niche_slots_condition,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "user_niche_slots": user_niche_slots,
            "user_base": user_base,
            "user_activity": user_activity,
            "user_history_popularity": user_history_popularity,
            "slot_logits": slot_logits,
            "niche_gate": niche_gate,
            "slot_embedding": slot_embedding,
            "slot_mass": slot_mass,
            "empty_slot_ratio": empty_slot_ratio,
            "eta_pop": eta_pop,
            "eta_niche_slots": eta_niche_slots,
            "dist_pop": dist_pop,
            "dist_niche": dist_niche,
            "speed_confidence": confidence,
            "speed_pop_active": pop_active,
            "speed_niche_active": niche_active,
        }

    def _compute_flow_losses(self, users: torch.Tensor, proto_bundle: Dict[str, torch.Tensor]):
        x0_pop = self._rf_normalize(proto_bundle["user_pop"]).detach()
        x1_pop = self._rf_normalize(proto_bundle["target_pop"]).detach()
        t_pop = torch.rand(users.numel(), 1, device=self.device, dtype=x0_pop.dtype)
        zt_pop = (1.0 - t_pop) * x0_pop + t_pop * x1_pop
        v_target_pop = F.normalize(x1_pop - x0_pop, dim=-1)
        v_pred_pop, _ = self.flow_pop(
            stream_user=zt_pop,
            t=t_pop,
            user_base=proto_bundle["user_base"],
            history_context=x1_pop,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
        )
        flow_pop_each, cosine_pop_each = self._flow_loss_each(v_pred_pop, v_target_pop)
        flow_pop = flow_pop_each.mean()
        align_pop = prototype_align_loss(proto_bundle["z_pop"], proto_bundle["target_pop"].detach())

        x0_niche = self._rf_normalize(proto_bundle["user_niche_slots"]).detach()
        x1_niche = self._rf_normalize(proto_bundle["target_niche_slots"]).detach()
        batch_size, num_slots, dim = x0_niche.shape
        t_niche = torch.rand(batch_size, num_slots, 1, device=self.device, dtype=x0_niche.dtype)
        zt_niche = (1.0 - t_niche) * x0_niche + t_niche * x1_niche
        v_target_niche = F.normalize(x1_niche - x0_niche, dim=-1)
        v_pred_niche, _ = self.flow_niche(
            stream_user=zt_niche,
            t=t_niche,
            user_base=proto_bundle["user_base"],
            history_context=x1_niche,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
            slot_embedding=proto_bundle["slot_embedding"],
        )
        slot_flow_flat, slot_cosine_flat = self._flow_loss_each(
            v_pred_niche.reshape(batch_size * num_slots, dim),
            v_target_niche.reshape(batch_size * num_slots, dim),
        )
        slot_flow_raw = slot_flow_flat.view(batch_size, num_slots)
        slot_cosine_raw = slot_cosine_flat.view(batch_size, num_slots)
        gate = proto_bundle["niche_gate"].detach()
        # Preserve training signal for every slot even under near-one-hot routing.
        gate = (1.0 - self.slot_train_uniform_mix) * gate + self.slot_train_uniform_mix / num_slots
        slot_flow = (gate * slot_flow_raw).sum(dim=-1).mean()
        slot_align_raw = 1.0 - F.cosine_similarity(
            proto_bundle["z_niche_slots"], proto_bundle["target_niche_slots"].detach(), dim=-1
        )
        slot_align = (gate * slot_align_raw).sum(dim=-1).mean()
        slot_div = slot_diversity_loss(proto_bundle["z_niche_slots"], margin=self.slot_div_margin)

        with torch.no_grad():
            flow_cosine = cosine_pop_each.mean() + (gate * slot_cosine_raw).sum(dim=-1).mean()
            self.last_flow_cosine_loss = float(flow_cosine.detach().cpu())
        return flow_pop, slot_flow, align_pop, slot_align, slot_div

    def calculate_loss(self, interaction):
        """Compute the final scalar loss without the historical inheritance chain."""
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=False)
        pos_scores = self._score_pair_values(users, pos_items, bundle, proto_bundle)
        neg_scores = self._score_pair_values(users, neg_items, bundle, proto_bundle)

        rank_loss = self._adaptive_rank_loss(
            pos_scores, neg_scores, pos_items, neg_items, bundle, proto_bundle
        )
        ib_loss_weighted = self.ib_weight * bundle["ib_loss"]
        flow_pop, slot_flow, align_pop, slot_align, slot_div = self._compute_flow_losses(
            users, proto_bundle
        )
        flow_match = flow_pop + slot_flow
        proto_align = align_pop + slot_align
        flow_match_weighted = self.flow_match_weight * flow_pop + self.slot_flow_weight * slot_flow
        proto_align_weighted = (
            self.proto_align_weight * align_pop + self.slot_align_weight * slot_align
            if self.current_epoch >= self.flow_align_start_epoch
            else proto_align * 0.0
        )
        slot_div_weighted = self.slot_div_weight * slot_div
        # Balance the batch, allowing individual users to retain sparse routing.
        niche_gate = proto_bundle.get("niche_gate")
        if niche_gate is None:  # Prototype-free ablations do not have a router.
            gate_balance = rank_loss.new_zeros(())
        else:
            mean_gate = niche_gate.mean(dim=0)
            gate_balance = (mean_gate - 1.0 / mean_gate.numel()).square().sum()
        gate_balance_weighted = self.niche_gate_balance_weight * gate_balance
        with torch.no_grad():
            proto_pos_score = pos_scores - torch.sum(
                bundle["user_final"][users] * bundle["item_final"][pos_items], dim=-1
            )
            proto_neg_score = neg_scores - torch.sum(
                bundle["user_final"][users] * bundle["item_final"][neg_items], dim=-1
            )
            self.last_proto_score_mean = float(
                torch.cat([proto_pos_score, proto_neg_score], dim=0).mean().detach().cpu()
            )
            self.last_flow_match = float(flow_match.detach().cpu())
            self.last_proto_align = float(proto_align.detach().cpu())
            self.last_slot_flow_loss = float(slot_flow.detach().cpu())
            self.last_slot_align_loss = float(slot_align.detach().cpu())
            self.last_slot_div_loss = float(slot_div.detach().cpu())
            self.last_niche_gate_balance_loss = float(gate_balance.detach().cpu())

        core_losses = (
            rank_loss,
            ib_loss_weighted,
            flow_match_weighted,
            proto_align_weighted,
            slot_div_weighted,
            gate_balance_weighted,
        )
        if self._last_speed_anchor_loss_tensor is None:
            ref_loss = core_losses[0]
            speed_anchor = ref_loss.new_zeros(())
            low_conf_speed = ref_loss.new_zeros(())
        else:
            speed_anchor = self.speed_anchor_weight * self._last_speed_anchor_loss_tensor
            low_conf_speed = self.niche_low_conf_speed_weight * self._last_low_conf_speed_loss_tensor
        speed_augmented_losses = core_losses + (speed_anchor, low_conf_speed)

        ref_loss = speed_augmented_losses[0]
        total_loss = sum(speed_augmented_losses)
        if self._last_target_denoise_loss_tensor is None:
            target_denoise = ref_loss.new_zeros(())
        else:
            target_denoise = self.target_denoise_weight * self._last_target_denoise_loss_tensor
        return total_loss + target_denoise

# Compatibility for code that imported the old mixed-case class name directly.
Prism = PRISM
