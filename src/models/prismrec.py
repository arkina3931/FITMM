# coding: utf-8
"""PRISMRec: WaveRec_alpha-Backbone Multimodal Recommender with Positive Prototype Flows.

Refactored PRISMRec using WaveRec_alpha as the core representation backbone and
Top-K candidate behavior calibration engine, integrated with Positive Prototype
Rectified Flows, Multi-Slot Niche Routing, Flow Speed Control, and Adaptive Ranking.
"""

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from pytorch_wavelets import DWT1DForward
from models.MMWA import MMWaveletAlignModule
from models.MMWI import MultiModalWaveletInterestAttention

try:
    from utils.utils import build_sim, build_knn_normalized_graph
except ImportError:
    def build_sim(context: torch.Tensor) -> torch.Tensor:
        context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True).clamp_min(1e-12))
        return torch.mm(context_norm, context_norm.transpose(1, 0))

    def build_knn_normalized_graph(
        adj: torch.Tensor, topk: int, is_sparse: bool = True, norm_type: str = "sym"
    ) -> torch.Tensor:
        device = adj.device
        knn_val, knn_ind = torch.topk(adj, topk, dim=-1)
        n_items = adj.size(0)
        row = torch.arange(n_items, device=device).unsqueeze(1).expand_as(knn_ind).reshape(-1)
        col = knn_ind.reshape(-1)
        indices = torch.stack([row, col], dim=0)
        values = torch.ones(indices.size(1), device=device, dtype=adj.dtype)
        sparse_adj = torch.sparse_coo_tensor(indices, values, (n_items, n_items), device=device).coalesce()
        indices = sparse_adj.indices()
        values = sparse_adj.values()
        deg = torch.zeros(n_items, device=device, dtype=values.dtype).scatter_add_(0, indices[0], values)
        if norm_type == "sym":
            deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
            norm_values = values * deg_inv_sqrt[indices[0]] * deg_inv_sqrt[indices[1]]
        else:
            deg_inv = deg.clamp_min(1e-12).pow(-1.0)
            norm_values = values * deg_inv[indices[0]]
        out = torch.sparse_coo_tensor(indices, norm_values, (n_items, n_items), device=device).coalesce()
        return out if is_sparse else out.to_dense()


# ============================================================================
# Helper Functions & Losses
# ============================================================================

def _scalar(value, default=None):
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) == 1:
            return value[0]
    return value


def _as_bool(value, default=False) -> bool:
    value = _scalar(value, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _cfg(config, key, default=None):
    try:
        value = config[key]
    except KeyError:
        value = None
    return _scalar(value, default)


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


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ============================================================================
# PRISMRec Modules: Prototype Flows, Slot Routers, Speed Control & IB Fusion
# ============================================================================

class TimeEmbedding(nn.Module):
    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.proj = nn.Sequential(
            nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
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
            layers.append(nn.Linear(input_dim if layer_idx == 0 else hidden_dim, hidden_dim))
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
                    slot_embedding = slot_embedding.unsqueeze(0).expand(batch_size, num_slots, -1)
                elif slot_embedding.dim() != 3:
                    raise ValueError(
                        f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_embedding.shape)}"
                    )
            elif context.dim() == 2:
                if slot_embedding.dim() != 2 or slot_embedding.shape != context.shape:
                    raise ValueError(
                        "2D flow expects slot_embedding to have the same shape as context"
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
            raise ValueError(f"user_base must be [B,D] or [B,K,D], got {tuple(user_base.shape)}")
        if context.dim() == 2:
            context_flat = (
                context.unsqueeze(1)
                .expand(batch_size, num_slots, dim)
                .reshape(batch_size * num_slots, dim)
            )
        elif context.dim() == 3:
            context_flat = context.reshape(batch_size * num_slots, dim)
        else:
            raise ValueError(f"context must be [B,D] or [B,K,D], got {tuple(context.shape)}")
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
                history_pop_flat = user_history_popularity.reshape(batch_size * num_slots, -1)
            else:
                raise ValueError(
                    f"user_history_popularity must be 2D or 3D, got {tuple(user_history_popularity.shape)}"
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
    def _restore_speed_shape(speed: torch.Tensor, original_shape: torch.Size) -> torch.Tensor:
        if len(original_shape) == 2:
            return speed.reshape(original_shape[0], 1)
        return speed.reshape(original_shape[0], original_shape[1], 1)

    @staticmethod
    def _flatten_speed(
        speed: Optional[torch.Tensor], stream_user: torch.Tensor, stream_flat: torch.Tensor
    ) -> torch.Tensor:
        if speed is None:
            return torch.ones(
                stream_flat.size(0), 1, device=stream_flat.device, dtype=stream_flat.dtype
            )
        speed = speed.to(device=stream_user.device, dtype=stream_user.dtype)
        if stream_user.dim() == 2:
            if speed.dim() == 1:
                speed = speed.unsqueeze(-1)
            if speed.dim() != 2 or speed.size(0) != stream_user.size(0):
                raise ValueError(f"2D speed must be [B] or [B,1], got {tuple(speed.shape)}")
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
                raise ValueError(f"3D speed must match [B,K,*], got {tuple(speed.shape)}")
        else:
            raise ValueError(f"speed must be 1D, 2D, or 3D, got {tuple(speed.shape)}")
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
        cond = self.condition_encoder(base_flat, context_flat, activity_flat, hist_pop_flat)
        time_emb = self.time_embedding(
            t_flat.to(device=stream_flat.device, dtype=stream_flat.dtype)
        )
        pred_velocity_flat = self.velocity_field(stream_flat, time_emb, cond)
        generated_flat = stream_flat + (1.0 - t_flat) * pred_velocity_flat
        if self.normalize_output:
            generated_flat = F.normalize(generated_flat, dim=-1)
        pred_velocity = self._restore_shape(pred_velocity_flat, original_shape)
        generated_proto = self._restore_shape(generated_flat, original_shape)
        return (pred_velocity, generated_proto)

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
                stream_user.size(0), 1, device=stream_user.device, dtype=stream_user.dtype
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
            stream_user, t0, user_base, context, user_activity, user_history_popularity
        )
        cond = self.condition_encoder(base_flat, context_flat, activity_flat, hist_pop_flat)
        time_emb = self.time_embedding(t_flat)
        v0 = self.velocity_field(stream_flat, time_emb, cond)
        eta_flat = self._flatten_speed(speed, stream_user, stream_flat)
        v_generate = v0.detach() if detach_velocity else v0
        z_pos = stream_flat + eta_flat * v_generate
        if self.normalize_output:
            z_pos = F.normalize(z_pos, dim=-1)
        z_pos = self._restore_shape(z_pos, original_shape)
        if return_speed:
            return (z_pos, self._restore_speed_shape(eta_flat, original_shape))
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
        self.temperature = max(float(temperature), 1e-06)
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
                f"PRISMRec currently supports softmax niche gate, got {self.activation}"
            )
        return F.softmax(slot_logits / self.temperature, dim=-1)

    def build_niche_slots(self, user_niche: torch.Tensor) -> torch.Tensor:
        slot_emb = self.slot_embedding.weight.to(device=user_niche.device, dtype=user_niche.dtype)
        slots = user_niche.unsqueeze(1) + slot_emb.unsqueeze(0)
        slots = self.slot_norm(slots)
        return F.normalize(slots, dim=-1)

    def forward(
        self,
        user_base: torch.Tensor,
        user_niche: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if user_activity is None:
            user_activity = user_base.new_zeros(user_base.size(0), 1)
        if user_history_popularity is None:
            user_history_popularity = user_base.new_zeros(user_base.size(0), 1)
        router_input = torch.cat(
            [
                user_base,
                user_niche,
                user_activity.to(device=user_base.device, dtype=user_base.dtype),
                user_history_popularity.to(device=user_base.device, dtype=user_base.dtype),
            ],
            dim=-1,
        )
        slot_logits = self.router(router_input)
        niche_gate = self._activate_gate(slot_logits)
        user_niche_slots = self.build_niche_slots(user_niche)
        return (niche_gate, user_niche_slots)


class NicheTargetBuilder(nn.Module):
    def __init__(
        self, assign_temperature: float = 0.2, eps: float = 1e-08, detach_target: bool = True
    ):
        super().__init__()
        self.assign_temperature = max(float(assign_temperature), 1e-06)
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        users = users.to(device=hist_pad.device, dtype=torch.long)
        batch_hist = hist_pad[users]
        batch_mask = hist_mask[users].to(device=item_niche.device)
        batch_hist = batch_hist.to(device=item_niche.device, dtype=torch.long)
        hist_emb = item_niche[batch_hist]
        slot_emb = slot_embedding.to(device=item_niche.device, dtype=item_niche.dtype)
        assign_logits = torch.matmul(hist_emb, slot_emb.t())
        assign_weights = F.softmax(assign_logits / self.assign_temperature, dim=-1)
        assign_weights = assign_weights * batch_mask.unsqueeze(-1).to(dtype=assign_weights.dtype)
        slot_mass = assign_weights.sum(dim=1)
        target_slots = torch.matmul(assign_weights.transpose(1, 2), hist_emb)
        target_slots = target_slots / (slot_mass.unsqueeze(-1) + self.eps)
        fallback = target_pos_niche.unsqueeze(1).expand(-1, slot_emb.size(0), -1)
        empty_slot_mask = (slot_mass < self.eps).unsqueeze(-1)
        target_slots = torch.where(empty_slot_mask, fallback, target_slots)
        target_slots = F.normalize(target_slots, dim=-1)
        if self.detach_target:
            target_slots = target_slots.detach()
        return (target_slots, slot_mass)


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
        self.pop_mlp = self._build_mlp(2 * self.embedding_dim + 3, hidden_dim, dropout)
        self.niche_mlp = self._build_mlp(3 * self.embedding_dim + 5, hidden_dim, dropout)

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
        return 1.0 - F.cosine_similarity(x0, x1, dim=-1, eps=1e-08).unsqueeze(-1)

    @staticmethod
    def _optional_scalar(
        value: Optional[torch.Tensor], batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if value is None:
            return torch.zeros(batch_size, 1, device=device, dtype=dtype)
        return value.to(device=device, dtype=dtype).view(batch_size, -1)[:, :1]

    @staticmethod
    def _expand_user_scalar(value: torch.Tensor, num_slots: int) -> torch.Tensor:
        return value.unsqueeze(1).expand(value.size(0), num_slots, value.size(-1))

    @staticmethod
    def _bounded_eta(logit: torch.Tensor, eta_min: float, eta_max: float) -> torch.Tensor:
        return float(eta_min) + (float(eta_max) - float(eta_min)) * torch.sigmoid(logit)

    def popular_speed(
        self,
        user_pop: torch.Tensor,
        target_pos_pop: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = user_pop.size(0)
        activity = self._optional_scalar(user_activity, batch_size, user_pop.device, user_pop.dtype)
        history_pop = self._optional_scalar(
            user_history_popularity, batch_size, user_pop.device, user_pop.dtype
        )
        dist = self._distance(user_pop, target_pos_pop)
        features = torch.cat([user_pop, target_pos_pop, dist, activity, history_pop], dim=-1)
        eta = self._bounded_eta(self.pop_mlp(features), self.pop_speed_min, self.pop_speed_max)
        return (eta, dist)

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
        slot_emb = slot_embedding.to(device=user_niche_slots.device, dtype=user_niche_slots.dtype)
        if slot_emb.dim() == 2:
            slot_emb = slot_emb.unsqueeze(0).expand(batch_size, num_slots, -1)
        elif slot_emb.dim() != 3:
            raise ValueError(
                f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_emb.shape)}"
            )
        activity = self._expand_user_scalar(
            self._optional_scalar(
                user_activity, batch_size, user_niche_slots.device, user_niche_slots.dtype
            ),
            num_slots,
        )
        history_pop = self._expand_user_scalar(
            self._optional_scalar(
                user_history_popularity, batch_size, user_niche_slots.device, user_niche_slots.dtype
            ),
            num_slots,
        )
        gate = niche_gate.to(
            device=user_niche_slots.device, dtype=user_niche_slots.dtype
        ).unsqueeze(-1)
        mass = slot_mass.to(device=user_niche_slots.device, dtype=user_niche_slots.dtype).unsqueeze(
            -1
        )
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
        return (eta, dist)


class TaskAwareFrequencyFusion(nn.Module):
    def __init__(self, M: int, embed_dim: int, ib_direction: str = "Pos", ib_alpha: float = 1.0, ib_mu: float = 1.0, ib_phi_plus: float = 0.0):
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
            raise ValueError(f"Unknown ib_direction: {self.ib_direction}")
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

    def forward(self, band_components: List[torch.Tensor], task_emb: torch.Tensor, enforce_nonneg: bool = True):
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
        band_weights = torch.sigmoid(self.freq_weights).view(1, self.num_bands, 1)
        gated_bands = band_gates * band_tensor
        fused_emb = torch.sum(band_weights * gated_bands, dim=1)
        return (fused_emb, ib_loss)


# ============================================================================
# Refactored PRISMRec with WaveRec_alpha Backbone & Top-K Ranking Calibration
# ============================================================================

class PRISMRec(GeneralRecommender):
    """PRISMRec powered by the WaveRec_alpha backbone and Top-K behavior calibration."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.dataset = dataset
        self.num_user, self.num_item = (self.n_users, self.n_items)

        # 1. Initialize WaveRec_alpha Backbone & Top-K Behavior Calibration
        self._initialize_waverec_backbone(config, dataset)

        # 2. Initialize Wavelet-Band Task-Aware Fusion Bridge
        self._build_fusion(config)

        # 3. Initialize PRISM Positive Prototype Flows, Niche Slots, Speed & Ranking
        self._initialize_prism_modules(config)

    # ------------------------------------------------------------------------
    # WaveRec_alpha Backbone Initialization & Graph Construction
    # ------------------------------------------------------------------------

    def _initialize_waverec_backbone(self, config, dataset) -> None:
        self.sparse = True
        self.embedding_dim = int(_cfg(config, "embedding_size", 64))
        self.dim_latent = self.embedding_dim

        self.cl_loss1 = float(_cfg(config, "cl_loss1", 0.01))
        self.cl_loss2 = float(_cfg(config, "cl_loss2", 0.01))
        self.cl_loss3 = _cfg(config, "cl_loss3", None)
        self.n_ui_layers = int(_cfg(config, "n_ui_layers", _cfg(config, "num_layers", 2)))
        self.n_layers = int(_cfg(config, "n_layers", _cfg(config, "n_mm_layers", 1)))
        self.reg_weight = float(_cfg(config, "reg_weight", 1e-4))

        default_knn = int(_cfg(config, "knn_k", 10))
        self.image_knn_k = int(_cfg(config, "image_knn_k", default_knn))
        self.text_knn_k = int(_cfg(config, "text_knn_k", default_knn))
        self.fusion_knn_k = int(_cfg(config, "fusion_knn_k", default_knn))

        self.dropout_rate = float(_cfg(config, "dropout_rate", 0.0))
        self.dropout = nn.Dropout(p=self.dropout_rate)

        self.MMWA = _as_bool(_cfg(config, "MMWA", True), True)
        self.MMWI = _as_bool(_cfg(config, "MMWI", True), True)
        self.MMCL = _as_bool(_cfg(config, "MMCL", True), True)
        self.temperature = float(_cfg(config, "temperature", 0.2))

        self.freq_loss_dwt = DWT1DForward(J=1, mode="zero", wave="db1").to(self.device)
        self.lambda_low = float(_cfg(config, "lambda_low", 1.0))
        self.lambda_high = float(_cfg(config, "lambda_high", 0.1))

        self.use_lora = _as_bool(_cfg(config, "use_lora", False), False)
        if self.use_lora:
            try:
                self.multimodal_multiscale_wavelet_align = MMWaveletAlignModule(
                    wavelet="db4", level=3, lora=True
                ).to(self.device)
            except TypeError:
                self.multimodal_multiscale_wavelet_align = MMWaveletAlignModule(
                    wavelet="db4", level=3
                ).to(self.device)
        else:
            self.multimodal_multiscale_wavelet_align = MMWaveletAlignModule(
                wavelet="db4", level=3
            ).to(self.device)

        self.mm_wavelet_interest_aware = MultiModalWaveletInterestAttention(
            embed_dim=self.embedding_dim, wavelet_name="db1", decomp_level=1
        ).to(self.device)

        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        data_path = str(_cfg(config, "data_path", "./data/"))
        dataset_name = str(_cfg(config, "dataset", ""))
        dataset_path = os.path.abspath(os.path.join(data_path, dataset_name))
        os.makedirs(dataset_path, exist_ok=True)
        image_adj_file = os.path.join(
            dataset_path, f"image_adj_{self.image_knn_k}_{self.sparse}.pt"
        )
        text_adj_file = os.path.join(
            dataset_path, f"text_adj_{self.text_knn_k}_{self.sparse}.pt"
        )
        self.fusion_adj_file = os.path.join(
            dataset_path, f"fusion_adj_{self.fusion_knn_k}_{self.sparse}.pt"
        )

        self.norm_adj = self.get_adj_mat()
        self.R_sprse_mat = self.R
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(
            self.device
        )

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(
                    image_adj_file, map_location=self.device, weights_only=True
                )
            else:
                image_adj = build_sim(self.image_embedding.weight.detach())
                image_adj = build_knn_normalized_graph(
                    image_adj, topk=self.image_knn_k, is_sparse=self.sparse, norm_type="sym"
                )
                try:
                    torch.save(image_adj, image_adj_file)
                except OSError:
                    pass
            self.image_original_adj = image_adj.to(self.device)
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(
                    text_adj_file, map_location=self.device, weights_only=True
                )
            else:
                text_adj = build_sim(self.text_embedding.weight.detach())
                text_adj = build_knn_normalized_graph(
                    text_adj, topk=self.text_knn_k, is_sparse=self.sparse, norm_type="sym"
                )
                try:
                    torch.save(text_adj, text_adj_file)
                except OSError:
                    pass
            self.text_original_adj = text_adj.to(self.device)
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.query_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )
        self.query_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )
        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_f = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_fusion_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )

        self.add_self_loop = _as_bool(_cfg(config, "add_self_loop", False), False)
        self.side_scale = float(_cfg(config, "side_scale", 1.0))
        self.fusion_mode = str(_cfg(config, "fusion_mode", "orig")).lower()
        if self.fusion_mode not in ("avg", "orig"):
            raise ValueError("fusion_mode must be 'avg' or 'orig'")

        self.freq_align_weight = float(_cfg(config, "freq_align_weight", 0.05))
        self.mmwa_scale = float(_cfg(config, "mmwa_scale", 1.0))
        self.mmwi_scale = float(_cfg(config, "mmwi_scale", 1.0))
        self.mmwa_required = _as_bool(_cfg(config, "mmwa_required", False), False)
        self.mmwi_required = _as_bool(_cfg(config, "mmwi_required", False), False)
        self.mcl_scale = float(_cfg(config, "mcl_scale", 0.0))
        self.use_image_view = _as_bool(_cfg(config, "use_image_view", True), True)
        self.use_text_view = _as_bool(_cfg(config, "use_text_view", True), True)
        self.use_fusion_view = _as_bool(_cfg(config, "use_fusion_view", True), True)
        self.behavior_pop_weight = _as_bool(_cfg(config, "behavior_pop_weight", True), True)

        # Top-K Behavior Calibration Options from WaveRec_alpha
        self.candidate_topk = int(_cfg(config, "candidate_topk", 200))
        self.behavior_weight = float(_cfg(config, "behavior_weight", 0.5))
        self.behavior_topk = int(_cfg(config, "behavior_topk", 1000))
        self.behavior_min_cooccurrence = int(_cfg(config, "behavior_min_cooccurrence", 2))
        self.behavior_popularity_alpha = float(_cfg(config, "behavior_popularity_alpha", 0.25))
        self.behavior_shrinkage = float(_cfg(config, "behavior_shrinkage", 0.0))
        self.behavior_clip = float(_cfg(config, "behavior_clip", 3.0))
        self.calibration_scale = str(_cfg(config, "calibration_scale", "raw")).lower()
        self.exclude_history_candidates = _as_bool(
            _cfg(config, "exclude_history_candidates", True), True
        )
        self.preserve_candidate_set = _as_bool(
            _cfg(config, "preserve_candidate_set", True), True
        )

        if self.candidate_topk < 1 or self.behavior_topk < 1:
            raise ValueError("candidate_topk and behavior_topk must be positive")
        if self.behavior_weight < 0 or self.behavior_min_cooccurrence < 1:
            raise ValueError("Invalid behavior calibration options")
        if not 0 <= self.behavior_popularity_alpha <= 1:
            raise ValueError("behavior_popularity_alpha must be in [0, 1]")
        if not (self.use_image_view or self.use_text_view or self.use_fusion_view):
            raise ValueError("At least one modality view must be enabled")
        if self.freq_align_weight < 0:
            raise ValueError("freq_align_weight must be nonnegative")

        if hasattr(self, "image_original_adj") and hasattr(self, "text_original_adj"):
            image_adj = self.image_original_adj
            text_adj = self.text_original_adj
            if self.add_self_loop:
                image_adj = self._add_self_loops(image_adj)
                text_adj = self._add_self_loops(text_adj)
            self.image_adj_v9 = image_adj
            self.text_adj_v9 = text_adj
            fusion = (self.image_adj_v9 + self.text_adj_v9).coalesce() * 0.5
            self.fusion_adj_v9 = self._sym_normalize(fusion)
        else:
            self.image_adj_v9 = getattr(self, "image_original_adj", None)
            self.text_adj_v9 = getattr(self, "text_original_adj", None)
            self.fusion_adj_v9 = None

        train = self.interaction_matrix.tocsr().astype(np.float32)
        train.sum_duplicates()
        train.data[:] = 1.0
        train.eliminate_zeros()
        self.train_history = train
        self.behavior_similarity = self._build_behavior_similarity(
            train,
            self.behavior_topk,
            self.behavior_min_cooccurrence,
            self.behavior_popularity_alpha,
            self.behavior_shrinkage,
            self.behavior_pop_weight,
        )

    def _build_fusion(self, config) -> None:
        self.num_freq_bands = int(_cfg(config, "num_freq_bands", 3))
        self.ib_direction = str(_cfg(config, "ib_direction", "Pos"))
        self.ib_alpha = float(_cfg(config, "ib_alpha", 1.0))
        self.ib_mu = float(_cfg(config, "ib_mu", 1.0))
        self.ib_phi_plus = float(_cfg(config, "ib_phi_plus", 0.0))
        self.ib_weight = float(_cfg(config, "ib_weight", 0.001))
        self.ib_fusion_scale = float(_cfg(config, "prism_ib_fusion_scale", 0.1))

        self.user_freq_fusion = TaskAwareFrequencyFusion(
            self.num_freq_bands,
            self.embedding_dim,
            self.ib_direction,
            self.ib_alpha,
            self.ib_mu,
            self.ib_phi_plus,
        )
        self.item_freq_fusion = TaskAwareFrequencyFusion(
            self.num_freq_bands,
            self.embedding_dim,
            self.ib_direction,
            self.ib_alpha,
            self.ib_mu,
            self.ib_phi_plus,
        )

    def _initialize_prism_modules(self, config) -> None:
        # Positive prototype flows and history-derived conditions
        self.flow_hidden_dim = int(_cfg(config, "prism_flow_hidden_dim", 128))
        self.flow_time_dim = int(_cfg(config, "prism_flow_time_dim", 32))
        self.flow_num_layers = int(_cfg(config, "prism_flow_num_layers", 2))
        self.flow_dropout = float(_cfg(config, "prism_flow_dropout", 0.0))
        self.flow_match_weight = float(_cfg(config, "prism_flow_match_weight", 0.005))
        self.flow_align_start_epoch = int(_cfg(config, "prism_flow_align_start_epoch", 5))
        self.proto_align_weight = float(_cfg(config, "prism_proto_align_weight", 0.005))
        self.proto_score_weight = float(_cfg(config, "prism_proto_score_weight", 0.02))
        self.detach_positive_target = _as_bool(_cfg(config, "prism_detach_positive_target"), True)
        self.detach_flow_condition = _as_bool(_cfg(config, "prism_detach_flow_condition"), True)
        self.use_activity_cond = _as_bool(_cfg(config, "prism_use_activity_cond"), True)
        self.use_history_popularity_cond = _as_bool(
            _cfg(config, "prism_use_history_popularity_cond"), True
        )
        self.proto_normalize = _as_bool(_cfg(config, "prism_proto_normalize"), True)
        self.eval_item_chunk_size = int(_cfg(config, "prism_eval_item_chunk_size", 4096))
        self.current_epoch = 0
        self._eval_target_cache = None

        self._build_history_buffers()

        flow_kwargs = dict(
            embedding_dim=self.embedding_dim,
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

        # Multi-slot niche interest router & target builder
        self.niche_num_slots = int(_cfg(config, "prism_niche_num_slots", 4))
        self.niche_gate_hidden_dim = int(_cfg(config, "prism_niche_gate_hidden_dim", 128))
        self.niche_gate_dropout = float(_cfg(config, "prism_niche_gate_dropout", 0.0))
        self.niche_gate_activation = str(
            _cfg(config, "prism_niche_gate_activation", "softmax")
        ).lower()
        self.niche_gate_temperature = float(_cfg(config, "prism_niche_gate_temperature", 0.5))
        self.slot_assign_temperature = float(_cfg(config, "prism_slot_assign_temperature", 0.2))
        self.slot_target_eps = float(_cfg(config, "prism_slot_target_eps", 1e-08))
        self.detach_slot_target = _as_bool(_cfg(config, "prism_detach_slot_target"), True)
        self.slot_flow_weight = float(_cfg(config, "prism_slot_flow_weight", 0.005))
        self.slot_align_weight = float(_cfg(config, "prism_slot_align_weight", 0.005))
        self.slot_div_weight = float(_cfg(config, "prism_slot_div_weight", 0.001))
        self.slot_div_margin = float(_cfg(config, "prism_slot_div_margin", 0.3))
        self.slot_target_max_history_len = max(
            1, int(_cfg(config, "prism_slot_target_max_history_len", 100))
        )
        if self.niche_num_slots < 1:
            raise ValueError(f"prism_niche_num_slots must be positive, got {self.niche_num_slots}")

        self.niche_slot_router = NicheSlotRouter(
            embedding_dim=self.embedding_dim,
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

        # Prototype-supported adaptive hard-negative ranking (defaulting to WaveRec's BPR)
        self.enable_adaptive_rank_loss = _as_bool(
            _cfg(config, "prism_enable_stage4_loss", True), True
        )
        loss_type = _cfg(config, "prism_loss_type", "bpr")
        self.prism_loss_type = str(loss_type or "bpr").lower()
        if self.prism_loss_type not in {"pairwise_bce", "bpr"}:
            raise ValueError(f"Unknown prism_loss_type: {self.prism_loss_type}")
        self.adaptive_rank_mode = str(
            _cfg(config, "prism_stage4_mode", "proto_scope_margin")
        ).lower()
        if self.adaptive_rank_mode != "proto_scope_margin":
            raise ValueError(
                f"PRISMRec only supports proto_scope_margin, got {self.adaptive_rank_mode}"
            )
        self.adaptive_rank_start_epoch = int(_cfg(config, "prism_stage4_start_epoch", 10))
        self.adaptive_rank_metric_only_epochs = int(
            _cfg(config, "prism_stage4_metric_only_epochs", 5)
        )
        self.prototype_support_threshold = float(
            _cfg(config, "prism_stage4_support_threshold", 0.3)
        )
        self.prototype_support_temperature = max(
            1e-06, float(_cfg(config, "prism_stage4_tau_support", 0.1))
        )
        self.hard_negative_temperature = max(
            1e-06, float(_cfg(config, "prism_stage4_tau_hard", 0.1))
        )
        self.hard_negative_margin = float(_cfg(config, "prism_stage4_hard_margin", 0.0))
        self.enable_adaptive_pair_weight = _as_bool(
            _cfg(config, "prism_stage4_enable_weight", True), True
        )
        self.enable_adaptive_margin = _as_bool(
            _cfg(config, "prism_stage4_enable_margin", True), True
        )
        self.adaptive_margin_max = float(_cfg(config, "prism_stage4_margin_max", 0.08))
        self.adaptive_weight_alpha = float(_cfg(config, "prism_stage4_weight_alpha", 0.2))
        self.adaptive_weight_max = float(_cfg(config, "prism_stage4_weight_max", 1.5))
        self.popularity_risk_alpha = float(_cfg(config, "prism_stage4_pop_alpha", 0.2))
        self.detach_prototype_support = _as_bool(
            _cfg(config, "prism_stage4_detach_support", True), True
        )
        self.detach_adaptive_risk = _as_bool(_cfg(config, "prism_stage4_detach_risk", True), True)
        self.use_soft_negative_label = _as_bool(
            _cfg(config, "prism_stage4_use_soft_negative_label", False), False
        )
        self.soft_negative_label_max = float(_cfg(config, "prism_stage4_soft_negative_max", 0.1))

        # Popular & Niche Flow Speed Controllers
        self.enable_speed_control = _as_bool(_cfg(config, "prism_enable_speed_control", True), True)
        self.speed_learnable = _as_bool(_cfg(config, "prism_speed_learnable", True), True)
        self.learn_pop_speed = _as_bool(_cfg(config, "prism_learn_pop_speed", True), True)
        self.learn_niche_speed = _as_bool(_cfg(config, "prism_learn_niche_speed", True), True)
        self.pop_speed_min = float(_cfg(config, "prism_pop_speed_min", 0.2))
        self.pop_speed_max = min(float(_cfg(config, "prism_pop_speed_max", 1.0)), 1.0)
        self.niche_speed_min = float(_cfg(config, "prism_niche_speed_min", 0.05))
        self.niche_speed_max = min(float(_cfg(config, "prism_niche_speed_max", 1.0)), 1.0)
        if self.pop_speed_min > self.pop_speed_max:
            raise ValueError(
                f"prism_pop_speed_min must be <= max, got {self.pop_speed_min} > {self.pop_speed_max}"
            )
        if self.niche_speed_min > self.niche_speed_max:
            raise ValueError(
                f"prism_niche_speed_min must be <= max, got {self.niche_speed_min} > {self.niche_speed_max}"
            )
        self.pop_speed_prior = self._clamp_speed(
            float(_cfg(config, "prism_pop_speed_prior", 0.9)),
            self.pop_speed_min,
            self.pop_speed_max,
        )
        self.niche_speed_prior = self._clamp_speed(
            float(_cfg(config, "prism_niche_speed_prior", 0.7)),
            self.niche_speed_min,
            self.niche_speed_max,
        )
        self.pop_fixed_speed = self._clamp_speed(
            float(_cfg(config, "prism_pop_fixed_speed", 1.0)),
            self.pop_speed_min,
            self.pop_speed_max,
        )
        self.niche_fixed_speed = self._clamp_speed(
            float(_cfg(config, "prism_niche_fixed_speed", 1.0)),
            self.niche_speed_min,
            self.niche_speed_max,
        )
        self.speed_hidden_dim = int(_cfg(config, "prism_speed_hidden_dim", 64))
        self.speed_dropout = float(_cfg(config, "prism_speed_dropout", 0.0))
        self.speed_anchor_weight = float(_cfg(config, "prism_speed_anchor_weight", 0.0005))
        self.niche_low_conf_speed_weight = float(
            _cfg(config, "prism_niche_low_conf_speed_weight", 0.0005)
        )
        self.speed_start_epoch = int(_cfg(config, "prism_speed_start_epoch", 10))
        self.niche_speed_start_epoch = int(_cfg(config, "prism_niche_speed_start_epoch", 15))
        self.speed_detach_velocity = _as_bool(
            _cfg(config, "prism_speed_detach_velocity", True), True
        )
        self.speed_joint_start_epoch = int(_cfg(config, "prism_speed_joint_start_epoch", 999999))
        self.speed_controller = FlowSpeedController(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.speed_hidden_dim,
            dropout=self.speed_dropout,
            pop_speed_min=self.pop_speed_min,
            pop_speed_max=self.pop_speed_max,
            niche_speed_min=self.niche_speed_min,
            niche_speed_max=self.niche_speed_max,
        )

        # Flow Normalization & Target Denoising
        self.rf_norm_control = _as_bool(_cfg(config, "prism_rf_norm_control", True), True)
        self.flow_loss_type = str(_cfg(config, "prism_flow_loss_type", "cosine")).lower()
        if self.flow_loss_type not in {"cosine", "mse", "mse_cosine"}:
            raise ValueError(f"Unknown prism_flow_loss_type: {self.flow_loss_type}")
        self.velocity_clamp = float(_cfg(config, "prism_velocity_clamp", 5.0))
        self.enable_target_denoising = _as_bool(
            _cfg(config, "prism_enable_target_denoising", True), True
        )
        self.target_noise_std = float(_cfg(config, "prism_target_noise_std", 0.03))
        self.target_denoise_weight = float(_cfg(config, "prism_target_denoise_weight", 0.001))
        self.target_noise_start_epoch = int(_cfg(config, "prism_target_noise_start_epoch", 5))

    # ------------------------------------------------------------------------
    # WaveRec_alpha Graph & Behavior Similarity Utilities
    # ------------------------------------------------------------------------

    def get_adj_mat(self):
        adj_mat = sp.dok_matrix(
            (self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32
        )
        adj_mat = adj_mat.tolil()
        interaction = self.interaction_matrix.tolil()
        adj_mat[: self.n_users, self.n_users :] = interaction
        adj_mat[self.n_users :, : self.n_users] = interaction.T
        adj_mat = adj_mat.todok()

        rowsum = np.array(adj_mat.sum(1))
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.0
        d_mat_inv = sp.diags(d_inv)
        norm_adj = d_mat_inv.dot(adj_mat).dot(d_mat_inv).tocoo()
        norm_adj = norm_adj.tolil()
        self.R = norm_adj[: self.n_users, self.n_users :]
        return norm_adj.tocsr()

    @staticmethod
    def sparse_mx_to_torch_sparse_tensor(sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape).coalesce()

    @staticmethod
    def _add_self_loops(adj: torch.Tensor) -> torch.Tensor:
        adj = adj.coalesce()
        n_items = adj.size(0)
        diagonal = torch.arange(n_items, device=adj.device)
        eye = torch.sparse_coo_tensor(
            torch.stack([diagonal, diagonal]),
            torch.ones(n_items, device=adj.device),
            (n_items, n_items),
        ).coalesce()
        return (adj + eye).coalesce()

    @staticmethod
    def _sym_normalize(adj: torch.Tensor) -> torch.Tensor:
        adj = adj.coalesce()
        rows, columns = adj.indices()
        values = adj.values()
        degree = values.new_zeros(adj.size(0)).scatter_add_(0, rows, values)
        inverse = degree.clamp_min(1e-12).rsqrt()
        normalized = values * inverse[rows] * inverse[columns]
        return torch.sparse_coo_tensor(
            adj.indices(), normalized, adj.shape, device=values.device
        ).coalesce()

    @staticmethod
    def _prune_topk(matrix, topk: int):
        matrix = matrix.tocsr()
        if topk >= matrix.shape[1]:
            return matrix
        indptr, indices, values = [0], [], []
        for row in range(matrix.shape[0]):
            start, stop = matrix.indptr[row], matrix.indptr[row + 1]
            row_values = matrix.data[start:stop]
            row_indices = matrix.indices[start:stop]
            if row_values.size > topk:
                keep = np.argpartition(row_values, -topk)[-topk:]
                keep = keep[np.argsort(row_indices[keep])]
                row_values, row_indices = row_values[keep], row_indices[keep]
            values.append(row_values)
            indices.append(row_indices)
            indptr.append(indptr[-1] + row_values.size)
        data = np.concatenate(values) if values else np.empty(0, dtype=np.float32)
        columns = np.concatenate(indices) if indices else np.empty(0, dtype=np.int32)
        return sp.csr_matrix(
            (data, columns, np.asarray(indptr)), shape=matrix.shape, dtype=np.float32
        )

    @classmethod
    def _build_behavior_similarity(
        cls,
        train,
        topk: int,
        min_cooccurrence: int = 2,
        popularity_alpha: float = 0.25,
        shrinkage: float = 0.0,
        pop_weight: bool = True,
    ):
        popularity = np.asarray(train.sum(axis=0)).reshape(-1).astype(np.float32)
        cooccurrence = (train.T @ train).astype(np.float32).tocsr()
        cooccurrence.setdiag(0.0)
        cooccurrence.eliminate_zeros()
        cooccurrence.data[cooccurrence.data < min_cooccurrence] = 0.0
        cooccurrence.eliminate_zeros()
        if shrinkage:
            counts = cooccurrence.data.copy()
            cooccurrence.data *= counts / (counts + shrinkage)
        if pop_weight:
            candidate_norm = np.zeros_like(popularity)
            history_norm = np.zeros_like(popularity)
            np.divide(
                1.0,
                np.power(popularity, popularity_alpha),
                out=candidate_norm,
                where=popularity > 0,
            )
            np.divide(
                1.0,
                np.power(popularity, 1.0 - popularity_alpha),
                out=history_norm,
                where=popularity > 0,
            )
            similarity = (
                cooccurrence.multiply(candidate_norm[:, None])
                .multiply(history_norm[None, :])
                .tocsr()
            )
        else:
            similarity = cooccurrence
        similarity = cls._prune_topk(similarity, min(topk, train.shape[1]))
        similarity.sort_indices()
        return similarity

    @staticmethod
    def _gather_csr_rows(matrix, columns):
        matrix = matrix.tocsr()
        matrix.sort_indices()
        output = np.zeros(columns.shape, dtype=np.float32)
        for row in range(columns.shape[0]):
            start, stop = matrix.indptr[row], matrix.indptr[row + 1]
            if start == stop:
                continue
            present, values = matrix.indices[start:stop], matrix.data[start:stop]
            positions = np.searchsorted(present, columns[row])
            clipped = positions.clip(max=present.size - 1)
            valid = (positions < present.size) & (present[clipped] == columns[row])
            output[row, valid] = values[positions[valid]]
        return output

    def _mask_history(self, scores: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        if not self.exclude_history_candidates:
            return scores
        masked = scores.clone()
        users_np = users.detach().cpu().numpy().astype(np.int64, copy=False)
        for row, user in enumerate(users_np):
            start, stop = self.train_history.indptr[user : user + 2]
            items = self.train_history.indices[start:stop]
            if items.size:
                index = torch.as_tensor(items, device=scores.device, dtype=torch.long)
                masked[row, index] = -torch.inf
        return masked

    def _candidate_behavior(self, users: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        users_np = users.detach().cpu().numpy().astype(np.int64, copy=False)
        candidates_np = candidates.detach().cpu().numpy().astype(np.int64, copy=False)
        histories = self.train_history[users_np]
        evidence_rows = histories.dot(self.behavior_similarity.T).tocsr()
        evidence = self._gather_csr_rows(evidence_rows, candidates_np)
        history_size = np.maximum(np.diff(histories.indptr).astype(np.float32), 1.0)
        evidence = evidence / np.sqrt(history_size[:, None])
        evidence = torch.from_numpy(evidence).to(candidates.device, dtype=torch.float32)
        scale = evidence.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        evidence = ((evidence - evidence.mean(dim=1, keepdim=True)) / scale).clamp(
            -self.behavior_clip, self.behavior_clip
        )
        return evidence

    # ------------------------------------------------------------------------
    # History Buffers & Epoch Management
    # ------------------------------------------------------------------------

    def set_epoch(self, epoch_idx: int) -> None:
        self.current_epoch = int(epoch_idx)
        self.clear_eval_target_cache()

    def clear_eval_target_cache(self) -> None:
        self._eval_target_cache = None

    def _build_history_buffers(self) -> None:
        inter_mat = self.interaction_matrix
        rows = torch.from_numpy(inter_mat.row.astype(np.int64)).to(self.device)
        cols = torch.from_numpy(inter_mat.col.astype(np.int64)).to(self.device)
        user_degree = torch.bincount(rows, minlength=self.num_user).to(
            dtype=torch.float32, device=self.device
        )
        item_degree = torch.bincount(cols, minlength=self.num_item).to(
            dtype=torch.float32, device=self.device
        )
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
        return (history_adj, crow, col, val)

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

    # ------------------------------------------------------------------------
    # WaveRec_alpha Backbone Forward & Wavelet-PRISM Bundle Generation
    # ------------------------------------------------------------------------

    def _waverec_forward(self, adj: Optional[torch.Tensor] = None):
        if adj is None:
            adj = self.norm_adj

        image_feats = (
            self.image_trs(self.image_embedding.weight)
            if self.v_feat is not None
            else torch.zeros_like(self.item_id_embedding.weight)
        )
        text_feats = (
            self.text_trs(self.text_embedding.weight)
            if self.t_feat is not None
            else torch.zeros_like(self.item_id_embedding.weight)
        )

        if self.MMWA and self.v_feat is not None and self.t_feat is not None:
            image_embedding, text_embedding, fusion_embedding = (
                self.multimodal_multiscale_wavelet_align(image_feats, text_feats)
            )
            image_embedding = image_embedding * self.mmwa_scale
            text_embedding = text_embedding * self.mmwa_scale
            fusion_embedding = fusion_embedding * self.mmwa_scale
        else:
            image_embedding = image_feats
            text_embedding = text_feats
            fusion_embedding = torch.zeros_like(image_feats)

        image_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_v(image_embedding)
        )
        text_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_t(text_embedding)
        )
        fusion_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_f(fusion_embedding)
        )

        # User-Item Collaborative Graph Propagation (Content View)
        ego_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_id_embedding.weight], dim=0
        )
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        content_embeds = torch.stack(all_embeddings, dim=1).mean(dim=1)

        zero_all = content_embeds.new_zeros((self.n_users + self.n_items, self.embedding_dim))

        # Modality Side Views
        if self.use_image_view and self.image_adj_v9 is not None:
            if self.sparse:
                for _ in range(self.n_layers):
                    image_item_embeds = torch.sparse.mm(self.image_adj_v9, image_item_embeds)
            else:
                for _ in range(self.n_layers):
                    image_item_embeds = torch.mm(self.image_adj_v9, image_item_embeds)
            image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
            image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)
        else:
            image_item_embeds = torch.zeros_like(image_item_embeds)
            image_embeds = zero_all

        if self.use_text_view and self.text_adj_v9 is not None:
            if self.sparse:
                for _ in range(self.n_layers):
                    text_item_embeds = torch.sparse.mm(self.text_adj_v9, text_item_embeds)
            else:
                for _ in range(self.n_layers):
                    text_item_embeds = torch.mm(self.text_adj_v9, text_item_embeds)
            text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
            text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)
        else:
            text_item_embeds = torch.zeros_like(text_item_embeds)
            text_embeds = zero_all

        fusion_view_enabled = (
            self.use_fusion_view
            and (self.MMWA or not self.mmwa_required)
            and self.image_adj_v9 is not None
            and self.text_adj_v9 is not None
        )
        if fusion_view_enabled:
            if self.fusion_mode == "orig":
                fusion_adj = (
                    torch.sqrt(
                        self.text_adj_v9 * self.text_adj_v9
                        + self.image_adj_v9 * self.image_adj_v9
                    )
                    / 2
                )
            else:
                fusion_adj = self.fusion_adj_v9
            if self.sparse:
                for _ in range(self.n_layers):
                    fusion_item_embeds = torch.sparse.mm(fusion_adj, fusion_item_embeds)
            else:
                for _ in range(self.n_layers):
                    fusion_item_embeds = torch.mm(fusion_adj, fusion_item_embeds)
            fusion_user_embeds = torch.sparse.mm(self.R, fusion_item_embeds)
            mmia, low_freq_interest, high_freq_interest = self.mm_wavelet_interest_aware(
                image_item_embeds, text_item_embeds, fusion_item_embeds
            )
            mmia = torch.zeros_like(mmia) if not self.MMWI else mmia * self.mmwi_scale
            fusion_embeds = torch.cat([fusion_user_embeds, fusion_item_embeds + mmia], dim=0)
        else:
            fusion_item_embeds = torch.zeros_like(fusion_item_embeds)
            mmia, low_freq_interest, high_freq_interest = self.mm_wavelet_interest_aware(
                image_item_embeds, text_item_embeds, fusion_item_embeds
            )
            mmia = torch.zeros_like(mmia) if not self.MMWI else mmia * self.mmwi_scale
            fusion_embeds = zero_all

        fusion_att_v = self.query_v(fusion_embeds)
        agg_image_embeds = self.softmax(fusion_att_v) * image_embeds
        fusion_att_t = self.query_t(fusion_embeds)
        agg_text_embeds = self.softmax(fusion_att_t) * text_embeds

        image_prefer = self.dropout(self.gate_image_prefer(content_embeds))
        text_prefer = self.dropout(self.gate_text_prefer(content_embeds))
        fusion_prefer = self.dropout(self.gate_fusion_prefer(content_embeds))
        agg_image_embeds = torch.multiply(image_prefer, agg_image_embeds)
        agg_text_embeds = torch.multiply(text_prefer, agg_text_embeds)
        fusion_embeds = torch.multiply(fusion_prefer, fusion_embeds)

        if self.mmwi_required and not self.MMWI:
            side_embeds = zero_all
        elif self.MMWI:
            side_views = []
            if self.use_image_view:
                side_views.append(agg_image_embeds)
            if self.use_text_view:
                side_views.append(agg_text_embeds)
            if fusion_view_enabled:
                side_views.append(fusion_embeds)
            side_embeds = torch.mean(torch.stack(side_views), dim=0)
        else:
            side_views = []
            if self.use_image_view:
                side_views.append(image_embeds)
            if self.use_text_view:
                side_views.append(text_embeds)
            side_embeds = torch.mean(torch.stack(side_views), dim=0)

        if self.MMCL and self.mcl_scale != 0.0:
            interest_residual = self.mcl_scale * (low_freq_interest - high_freq_interest)
            side_embeds = torch.cat(
                [side_embeds[: self.n_users], side_embeds[self.n_users :] + interest_residual],
                dim=0,
            )

        all_embeds = content_embeds + self.side_scale * side_embeds
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)
        return (
            all_users,
            all_items,
            side_embeds,
            content_embeds,
            low_freq_interest,
            high_freq_interest,
        )

    def _forward_bundle(self, adj: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        (
            ua_embeddings,
            ia_embeddings,
            side_embeds,
            content_embeds,
            low_freq_interest,
            high_freq_interest,
        ) = self._waverec_forward(adj)

        side_users, side_items = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
        content_users, content_items = torch.split(
            content_embeds, [self.n_users, self.n_items], dim=0
        )

        # Bridge WaveRec_alpha wavelet frequencies into Low / Mid / High bands
        user_low_freq = torch.sparse.mm(self.R, low_freq_interest)
        user_high_freq = torch.sparse.mm(self.R, high_freq_interest)

        user_low = content_users + user_low_freq
        user_mid = ua_embeddings
        user_high = side_users + user_high_freq

        item_low = content_items + low_freq_interest
        item_mid = ia_embeddings
        item_high = side_items + high_freq_interest

        user_fused, user_ib = self.user_freq_fusion(
            [user_low, user_mid, user_high], ua_embeddings
        )
        item_fused, item_ib = self.item_freq_fusion(
            [item_low, item_mid, item_high], ia_embeddings
        )
        ib_loss = user_ib + item_ib

        # Keep WaveRec_alpha's strong representation as anchor while adding IB-gated residual
        user_final = ua_embeddings + self.ib_fusion_scale * user_fused
        item_final = ia_embeddings + self.ib_fusion_scale * item_fused

        activity = self.user_activity.to(device=user_final.device, dtype=user_final.dtype)
        rho = self.item_popularity_prior.to(device=item_final.device, dtype=item_final.dtype)

        user_pop = F.normalize(activity * user_low + (1.0 - activity) * user_mid, dim=-1)
        user_niche = F.normalize((1.0 - activity) * user_high + activity * user_mid, dim=-1)
        item_pop = F.normalize(rho * item_low + (1.0 - rho) * item_mid, dim=-1)
        item_niche = F.normalize((1.0 - rho) * item_high + rho * item_mid, dim=-1)

        return {
            "user_final": user_final,
            "item_final": item_final,
            "ua_embeddings": ua_embeddings,
            "ia_embeddings": ia_embeddings,
            "side_embeds": side_embeds,
            "content_embeds": content_embeds,
            "low_freq_interest": low_freq_interest,
            "high_freq_interest": high_freq_interest,
            "ib_loss": ib_loss,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "item_pop": item_pop,
            "item_niche": item_niche,
        }

    def forward(self, adj: Optional[torch.Tensor] = None, train: bool = False):
        bundle = self._forward_bundle(adj)
        if train:
            return (
                bundle["user_final"],
                bundle["item_final"],
                bundle["side_embeds"],
                bundle["content_embeds"],
                bundle["low_freq_interest"],
                bundle["high_freq_interest"],
            )
        return (bundle["user_final"], bundle["item_final"], bundle["ib_loss"])

    # ------------------------------------------------------------------------
    # WaveRec_alpha Frequency Consistency & InfoNCE Contrastive Losses
    # ------------------------------------------------------------------------

    def calculate_frequency_consistency(
        self, image_emb: torch.Tensor, text_emb: torch.Tensor
    ) -> torch.Tensor:
        if self.MMWA:
            image_emb, text_emb, _ = self.multimodal_multiscale_wavelet_align(
                image_emb, text_emb
            )
        image_reshaped = image_emb.unsqueeze(1)
        text_reshaped = text_emb.unsqueeze(1)
        img_low, img_high = self.freq_loss_dwt(image_reshaped)
        txt_low, txt_high = self.freq_loss_dwt(text_reshaped)
        loss_low = F.mse_loss(img_low, txt_low)
        loss_high = F.mse_loss(img_high[0], txt_high[0])
        return self.lambda_low * loss_low + self.lambda_high * loss_high

    @staticmethod
    def InfoNCE(view1: torch.Tensor, view2: torch.Tensor, temperature: float) -> torch.Tensor:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = torch.exp((view1 * view2).sum(dim=-1) / temperature)
        ttl_score = torch.matmul(view1, view2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = -torch.log(pos_score / ttl_score)
        return torch.mean(cl_loss)

    # ------------------------------------------------------------------------
    # Positive Prototype Generation & Flow Losses
    # ------------------------------------------------------------------------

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
        self, users: torch.Tensor, bundle: Dict[str, torch.Tensor], use_eval_cache: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        users = users.to(self.device, dtype=torch.long)
        if use_eval_cache:
            cache = self._get_eval_target_cache(bundle)
            target_pop = cache["target_pop_all"][users]
            target_niche = cache["target_niche_all"][users]
        else:
            history_adj_batch = self._build_user_history_adj_batch(users)
            target_pop = self._normalize_target(
                torch.sparse.mm(history_adj_batch, bundle["item_pop"])
            )
            target_niche = self._normalize_target(
                torch.sparse.mm(history_adj_batch, bundle["item_niche"])
            )
        if self.detach_positive_target or use_eval_cache:
            target_pop = target_pop.detach()
            target_niche = target_niche.detach()
        dtype = bundle["user_final"].dtype
        user_activity = self.user_activity[users].to(device=self.device, dtype=dtype)
        user_history_popularity = self.user_history_popularity_all[users].to(
            device=self.device, dtype=dtype
        )
        return (target_pop, target_niche, user_activity, user_history_popularity)

    @staticmethod
    def _clamp_speed(value: float, speed_min: float, speed_max: float) -> float:
        return min(max(float(value), float(speed_min)), min(float(speed_max), 1.0))

    def _detach_generate_velocity(self) -> bool:
        return self.speed_detach_velocity and self.current_epoch < self.speed_joint_start_epoch

    def _pop_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_pop_speed
            and (self.current_epoch >= self.speed_start_epoch)
        )

    def _niche_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_niche_speed
            and (self.current_epoch >= self.niche_speed_start_epoch)
        )

    def _fixed_eta(self, ref: torch.Tensor, shape: Tuple[int, ...], value: float) -> torch.Tensor:
        return ref.new_full(shape, float(value))

    def _compute_pop_speed(
        self,
        user_pop: torch.Tensor,
        target_pop: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool]:
        if not self.enable_speed_control:
            return (self._fixed_eta(user_pop, (user_pop.size(0), 1), 1.0), False)
        if self._pop_speed_active():
            eta_pop, _ = self.speed_controller.popular_speed(
                user_pop, target_pop, user_activity, user_history_popularity
            )
            return (eta_pop, True)
        return (self._fixed_eta(user_pop, (user_pop.size(0), 1), self.pop_fixed_speed), False)

    def _compute_niche_speed(
        self,
        user_niche_slots: torch.Tensor,
        target_niche_slots: torch.Tensor,
        slot_embedding: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool]:
        shape = (user_niche_slots.size(0), user_niche_slots.size(1), 1)
        if not self.enable_speed_control:
            return (self._fixed_eta(user_niche_slots, shape, 1.0), False)
        if self._niche_speed_active():
            eta_niche, _ = self.speed_controller.niche_slot_speed(
                user_niche_slots,
                target_niche_slots,
                slot_embedding,
                niche_gate,
                slot_mass,
                user_activity,
                user_history_popularity,
            )
            return (eta_niche, True)
        return (self._fixed_eta(user_niche_slots, shape, self.niche_fixed_speed), False)

    def _speed_losses(
        self,
        eta_pop: torch.Tensor,
        eta_niche_slots: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: Optional[torch.Tensor],
        pop_active: bool,
        niche_active: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
            return (speed_anchor, zero)
        mass = slot_mass.to(device=eta_niche_slots.device, dtype=eta_niche_slots.dtype)
        denom = mass.max(dim=1, keepdim=True).values.clamp_min(1e-08)
        normalized_slot_mass = (mass / denom).clamp(0.0, 1.0)
        confidence = normalized_slot_mass.detach() * niche_gate.detach()
        low_conf_speed = (
            (1.0 - confidence) * (eta_niche_slots.squeeze(-1) - self.niche_speed_min).pow(2)
        ).mean()
        return (speed_anchor, low_conf_speed)

    def _rf_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) if self.rf_norm_control else x

    def _target_noise_active(self, use_eval_cache: bool) -> bool:
        return (
            self.training
            and (not use_eval_cache)
            and self.enable_target_denoising
            and (self.current_epoch >= self.target_noise_start_epoch)
            and (self.target_noise_std > 0.0)
        )

    def _target_condition(self, target_clean: torch.Tensor, active: bool) -> torch.Tensor:
        if not active:
            return target_clean
        noise = self.target_noise_std * torch.randn_like(target_clean)
        return F.normalize(target_clean + noise, dim=-1)

    def _flow_loss_each(
        self, pred_velocity: torch.Tensor, target_velocity: torch.Tensor
    ) -> torch.Tensor:
        if self.velocity_clamp > 0:
            pred_velocity = torch.clamp(
                pred_velocity, min=-self.velocity_clamp, max=self.velocity_clamp
            )
        if self.flow_loss_type == "mse":
            return F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)
        pred_dir = F.normalize(pred_velocity, dim=-1)
        target_dir = F.normalize(target_velocity, dim=-1)
        cosine_loss = 1.0 - F.cosine_similarity(pred_dir, target_dir, dim=-1)
        if self.flow_loss_type == "cosine":
            return cosine_loss
        return (
            F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1) + cosine_loss
        )

    def _denoise_loss(self, z_pop, target_pop, z_slots, target_slots, gate, active):
        if not active:
            return z_pop.new_zeros(())
        pop_loss = (1.0 - F.cosine_similarity(z_pop, target_pop, dim=-1)).mean()
        slot_loss = 1.0 - F.cosine_similarity(z_slots, target_slots, dim=-1)
        return pop_loss + (gate.detach() * slot_loss).sum(dim=-1).mean()

    def _generate_positive_prototypes(
        self, users: torch.Tensor, bundle: Dict[str, torch.Tensor], use_eval_cache: bool = False
    ) -> Dict[str, torch.Tensor]:
        target_pop, target_niche, user_activity, user_history_popularity = (
            self._get_positive_targets(users, bundle, use_eval_cache=use_eval_cache)
        )
        users = users.to(self.device, dtype=torch.long)
        user_base = bundle["user_final"][users]
        user_pop = self._rf_normalize(bundle["user_pop"][users])
        user_niche = bundle["user_niche"][users]
        target_pop_clean = self._rf_normalize(target_pop.detach())
        target_niche_clean = self._rf_normalize(target_niche.detach())
        denoise_active = self._target_noise_active(use_eval_cache)
        target_pop_condition = self._target_condition(target_pop_clean, denoise_active)
        eta_pop, pop_active = self._compute_pop_speed(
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
        niche_gate, user_niche_slots = self.niche_slot_router(
            user_base=user_base,
            user_niche=user_niche,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        user_niche_slots = self._rf_normalize(user_niche_slots)
        slot_embedding = self.niche_slot_router.slot_embedding_weight
        target_niche_slots, slot_mass = self.niche_target_builder(
            users=users,
            item_niche=bundle["item_niche"],
            slot_embedding=slot_embedding,
            target_pos_niche=target_niche_clean,
            hist_pad=self.hist_pad,
            hist_mask=self.hist_mask,
        )
        target_niche_slots_clean = self._rf_normalize(target_niche_slots.detach())
        target_niche_slots_condition = self._target_condition(
            target_niche_slots_clean, denoise_active
        )
        eta_niche_slots, niche_active = self._compute_niche_speed(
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
        speed_anchor_loss, low_conf_speed_loss = self._speed_losses(
            eta_pop, eta_niche_slots, niche_gate, slot_mass, pop_active, niche_active
        )
        denoise_loss = self._denoise_loss(
            z_pop,
            target_pop_clean,
            z_niche_slots,
            target_niche_slots_clean,
            niche_gate,
            denoise_active,
        )
        return {
            "z_pop": z_pop,
            "z_niche": z_niche_mix,
            "z_niche_slots": z_niche_slots,
            "target_pop": target_pop_clean,
            "target_niche_slots": target_niche_slots_clean,
            "user_pop": user_pop,
            "user_niche_slots": user_niche_slots,
            "user_base": user_base,
            "user_activity": user_activity,
            "user_history_popularity": user_history_popularity,
            "niche_gate": niche_gate,
            "slot_embedding": slot_embedding,
            "speed_anchor_loss": speed_anchor_loss,
            "low_conf_speed_loss": low_conf_speed_loss,
            "denoise_loss": denoise_loss,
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
        flow_pop_each = self._flow_loss_each(v_pred_pop, v_target_pop)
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
        slot_flow_flat = self._flow_loss_each(
            v_pred_niche.reshape(batch_size * num_slots, dim),
            v_target_niche.reshape(batch_size * num_slots, dim),
        )
        slot_flow_raw = slot_flow_flat.view(batch_size, num_slots)
        gate = proto_bundle["niche_gate"].detach()
        slot_flow = (gate * slot_flow_raw).sum(dim=-1).mean()
        slot_align_raw = 1.0 - F.cosine_similarity(
            proto_bundle["z_niche_slots"], proto_bundle["target_niche_slots"].detach(), dim=-1
        )
        slot_align = (gate * slot_align_raw).sum(dim=-1).mean()
        slot_div = slot_diversity_loss(proto_bundle["z_niche_slots"], margin=self.slot_div_margin)
        return (flow_pop, slot_flow, align_pop, slot_align, slot_div)

    # ------------------------------------------------------------------------
    # Scoring, Adaptive BPR Ranking & WaveRec_alpha Top-K Calibration
    # ------------------------------------------------------------------------

    def _score_pair_values(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        base_score = torch.sum(bundle["user_final"][users] * bundle["item_final"][items], dim=-1)
        if proto_bundle is None or self.proto_score_weight == 0.0:
            return base_score
        proto_score = torch.sum(proto_bundle["z_pop"] * bundle["item_pop"][items], dim=-1)
        proto_score = proto_score + torch.sum(
            proto_bundle["z_niche"] * bundle["item_niche"][items], dim=-1
        )
        return base_score + self.proto_score_weight * proto_score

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
            if self.proto_score_weight == 0.0:
                return base_scores
            proto_scores = proto_bundle["z_pop"] @ bundle["item_pop"].t()
            proto_scores = proto_scores + proto_bundle["z_niche"] @ bundle["item_niche"].t()
            return base_scores + self.proto_score_weight * proto_scores
        scores = torch.empty(
            user_final.size(0), self.num_item, device=self.device, dtype=user_final.dtype
        )
        for start in range(0, self.num_item, chunk_size):
            end = min(start + chunk_size, self.num_item)
            base_chunk = user_final @ bundle["item_final"][start:end].t()
            if self.proto_score_weight != 0.0:
                proto_chunk = proto_bundle["z_pop"] @ bundle["item_pop"][start:end].t()
                proto_chunk = (
                    proto_chunk + proto_bundle["z_niche"] @ bundle["item_niche"][start:end].t()
                )
                base_chunk = base_chunk + self.proto_score_weight * proto_chunk
            scores[:, start:end] = base_chunk
        return scores

    def _calibrate_topk_scores(
        self, base_scores: torch.Tensor, users: torch.Tensor
    ) -> torch.Tensor:
        """Apply WaveRec_alpha's Top-K behavior co-occurrence calibration."""
        if self.behavior_weight == 0 or self.candidate_topk >= self.n_items:
            return base_scores
        retrieval_scores = self._mask_history(base_scores, users)
        candidate_k = min(self.candidate_topk, self.n_items)
        candidate_base, candidates = torch.topk(retrieval_scores, candidate_k, dim=1)
        evidence = self._candidate_behavior(users, candidates).to(dtype=candidate_base.dtype)
        if self.calibration_scale == "candidate_std":
            scale = candidate_base.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        else:
            scale = 1.0
        calibrated = candidate_base + self.behavior_weight * scale * evidence
        if self.preserve_candidate_set and candidate_k < self.n_items:
            boundary = candidate_base[:, -1:].detach()
            calibrated = torch.maximum(
                calibrated, boundary + torch.finfo(calibrated.dtype).eps
            )
        scores = base_scores.clone()
        scores.scatter_(1, candidates, calibrated)
        return scores

    def predict(self, interaction):
        users = interaction[0]
        items = interaction[1]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(
            users, bundle, use_eval_cache=not self.training
        )
        return self._score_pair_values(users, items, bundle, proto_bundle)

    def full_sort_predict(self, interaction):
        users = interaction[0]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(
            users, bundle, use_eval_cache=not self.training
        )
        base_scores = self._score_all_items(users, bundle, proto_bundle)
        return self._calibrate_topk_scores(base_scores, users)

    def _embedding_reg_loss(
        self, users: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor, bundle: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        u_g = bundle["user_final"][users]
        pos_i_g = bundle["item_final"][pos_items]
        neg_i_g = bundle["item_final"][neg_items]
        batch_size = max(1, int(users.size(0)))
        regularizer = (
            0.5 * (u_g ** 2).sum()
            + 0.5 * (pos_i_g ** 2).sum()
            + 0.5 * (neg_i_g ** 2).sum()
        ) / batch_size
        return self.reg_weight * regularizer

    def _base_rank_loss_from_scores(
        self, pos_scores: torch.Tensor, neg_scores: torch.Tensor
    ) -> torch.Tensor:
        if self.prism_loss_type == "bpr":
            return -torch.mean(F.logsigmoid(pos_scores - neg_scores))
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
        support_niche = F.cosine_similarity(
            proto_bundle["z_niche"], bundle["item_niche"][items], dim=-1
        )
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
            rho_neg = (
                self.item_popularity_prior[neg_items]
                .to(device=neg_scores.device, dtype=neg_scores.dtype)
                .view(-1)
            )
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
        return (adaptive_margin, pair_weight)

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
        if not self._adaptive_rank_loss_is_active():
            return self._base_rank_loss_from_scores(pos_scores, neg_scores)
        support_neg = self._prototype_support(neg_items, bundle, proto_bundle)
        adaptive_margin, pair_weight = self._adaptive_rank_risk_terms(
            pos_scores, neg_scores, support_neg, neg_items
        )
        if self.prism_loss_type == "bpr":
            return -torch.mean(
                pair_weight * F.logsigmoid(pos_scores - neg_scores - adaptive_margin)
            )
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

    # ------------------------------------------------------------------------
    # Unified Training Objective (WaveRec_alpha + PRISMRec)
    # ------------------------------------------------------------------------

    def calculate_loss(self, interaction):
        """Jointly optimize WaveRec_alpha backbone objectives and PRISM prototype flow objectives."""
        self.clear_eval_target_cache()
        users, pos_items, neg_items = interaction[:3]

        bundle = self._forward_bundle(self.norm_adj)
        prototypes = self._generate_positive_prototypes(users, bundle, use_eval_cache=False)

        # 1. Ranking & L2 Regularization Loss
        pos_scores = self._score_pair_values(users, pos_items, bundle, prototypes)
        neg_scores = self._score_pair_values(users, neg_items, bundle, prototypes)
        rank_loss = self._adaptive_rank_loss(
            pos_scores, neg_scores, pos_items, neg_items, bundle, prototypes
        )
        emb_loss = self._embedding_reg_loss(users, pos_items, neg_items, bundle)

        # 2. WaveRec_alpha Frequency Consistency & Contrastive Learning Losses
        if self.v_feat is not None and self.t_feat is not None and self.freq_align_weight > 0:
            batch_image_feats = self.image_trs(self.image_embedding(pos_items))
            batch_text_feats = self.text_trs(self.text_embedding(pos_items))
            freq_consistency_loss = self.calculate_frequency_consistency(
                batch_image_feats, batch_text_feats
            )
        else:
            freq_consistency_loss = rank_loss.new_zeros(())

        side_embeds_users, side_embeds_items = torch.split(
            bundle["side_embeds"], [self.n_users, self.n_items], dim=0
        )
        content_embeds_user, content_embeds_items = torch.split(
            bundle["content_embeds"], [self.n_users, self.n_items], dim=0
        )
        cl_loss1 = self.InfoNCE(
            side_embeds_items[pos_items], content_embeds_items[pos_items], self.temperature
        ) + self.InfoNCE(
            side_embeds_users[users], content_embeds_user[users], self.temperature
        )
        cl_loss2 = (
            self.InfoNCE(
                bundle["low_freq_interest"], bundle["high_freq_interest"], self.temperature
            )
            if self.MMCL
            else rank_loss.new_zeros(())
        )
        waverec_aux_loss = (
            self.cl_loss1 * cl_loss1
            + self.cl_loss2 * 0.1 * cl_loss2
            + self.freq_align_weight * freq_consistency_loss
        )

        # 3. PRISMRec Prototype Flow, Slot Diversity, Speed Control & Denoising Losses
        pop_flow, slot_flow, pop_align, slot_align, diversity = self._compute_flow_losses(
            users, prototypes
        )
        alignment = (
            self.proto_align_weight * pop_align + self.slot_align_weight * slot_align
            if self.current_epoch >= self.flow_align_start_epoch
            else (pop_align + slot_align) * 0.0
        )

        return sum(
            (
                rank_loss,
                emb_loss,
                waverec_aux_loss,
                self.ib_weight * bundle["ib_loss"],
                self.flow_match_weight * pop_flow + self.slot_flow_weight * slot_flow,
                alignment,
                self.slot_div_weight * diversity,
                self.speed_anchor_weight * prototypes["speed_anchor_loss"],
                self.niche_low_conf_speed_weight * prototypes["low_conf_speed_loss"],
                self.target_denoise_weight * prototypes["denoise_loss"],
            )
        )