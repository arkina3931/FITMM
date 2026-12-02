# coding: utf-8
import math
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)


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
                user_activity = torch.zeros(user_base.size(0), 1, device=user_base.device, dtype=user_base.dtype)
            pieces.append(user_activity.to(device=user_base.device, dtype=user_base.dtype))
        if self.use_history_popularity_cond:
            if user_history_popularity is None:
                user_history_popularity = torch.zeros(
                    user_base.size(0), 1, device=user_base.device, dtype=user_base.dtype
                )
            pieces.append(user_history_popularity.to(device=user_base.device, dtype=user_base.dtype))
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

    def forward(self, state: torch.Tensor, time_emb: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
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
                    raise ValueError(f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_embedding.shape)}")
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
            return stream_user, t, user_base, context, user_activity, user_history_popularity, stream_user.shape
        if stream_user.dim() != 3:
            raise ValueError(f"stream_user must be [B,D] or [B,K,D], got {tuple(stream_user.shape)}")

        batch_size, num_slots, dim = stream_user.shape
        stream_flat = stream_user.reshape(batch_size * num_slots, dim)

        if user_base.dim() == 2:
            user_base_flat = user_base.unsqueeze(1).expand(batch_size, num_slots, dim).reshape(batch_size * num_slots, dim)
        elif user_base.dim() == 3:
            user_base_flat = user_base.reshape(batch_size * num_slots, dim)
        else:
            raise ValueError(f"user_base must be [B,D] or [B,K,D], got {tuple(user_base.shape)}")

        if context.dim() == 2:
            context_flat = context.unsqueeze(1).expand(batch_size, num_slots, dim).reshape(batch_size * num_slots, dim)
        elif context.dim() == 3:
            context_flat = context.reshape(batch_size * num_slots, dim)
        else:
            raise ValueError(f"context must be [B,D] or [B,K,D], got {tuple(context.shape)}")

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.dim() == 2 and t.size(0) == batch_size:
            t_flat = t.unsqueeze(1).expand(batch_size, num_slots, t.size(-1)).reshape(batch_size * num_slots, -1)
        elif t.dim() == 2 and t.size(0) == batch_size * num_slots:
            t_flat = t
        elif t.dim() == 3:
            t_flat = t.reshape(batch_size * num_slots, -1)
        else:
            raise ValueError(f"Cannot flatten time tensor with shape {tuple(t.shape)} for {tuple(stream_user.shape)}")

        activity_flat = None
        if user_activity is not None:
            if user_activity.dim() == 2:
                activity_flat = user_activity.unsqueeze(1).expand(
                    batch_size, num_slots, user_activity.size(-1)
                ).reshape(batch_size * num_slots, -1)
            elif user_activity.dim() == 3:
                activity_flat = user_activity.reshape(batch_size * num_slots, -1)
            else:
                raise ValueError(f"user_activity must be 2D or 3D, got {tuple(user_activity.shape)}")

        history_pop_flat = None
        if user_history_popularity is not None:
            if user_history_popularity.dim() == 2:
                history_pop_flat = user_history_popularity.unsqueeze(1).expand(
                    batch_size, num_slots, user_history_popularity.size(-1)
                ).reshape(batch_size * num_slots, -1)
            elif user_history_popularity.dim() == 3:
                history_pop_flat = user_history_popularity.reshape(batch_size * num_slots, -1)
            else:
                raise ValueError(
                    f"user_history_popularity must be 2D or 3D, got {tuple(user_history_popularity.shape)}"
                )

        return stream_flat, t_flat, user_base_flat, context_flat, activity_flat, history_pop_flat, stream_user.shape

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
    def _flatten_speed(speed: Optional[torch.Tensor], stream_user: torch.Tensor, stream_flat: torch.Tensor) -> torch.Tensor:
        if speed is None:
            return torch.ones(stream_flat.size(0), 1, device=stream_flat.device, dtype=stream_flat.dtype)

        speed = speed.to(device=stream_user.device, dtype=stream_user.dtype)
        if stream_user.dim() == 2:
            if speed.dim() == 1:
                speed = speed.unsqueeze(-1)
            if speed.dim() != 2 or speed.size(0) != stream_user.size(0):
                raise ValueError(f"2D speed must be [B] or [B,1], got {tuple(speed.shape)}")
            return speed.reshape(stream_flat.size(0), -1)[:, :1]

        if stream_user.dim() != 3:
            raise ValueError(f"stream_user must be [B,D] or [B,K,D], got {tuple(stream_user.shape)}")
        batch_size, num_slots, _ = stream_user.shape
        if speed.dim() == 2:
            if speed.shape == (batch_size, num_slots):
                speed = speed.unsqueeze(-1)
            elif speed.shape == (batch_size, 1):
                speed = speed.unsqueeze(1).expand(batch_size, num_slots, 1)
            else:
                raise ValueError(f"3D speed must be [B,K], [B,1], or [B,K,1], got {tuple(speed.shape)}")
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
        context = self._resolve_context(history_context, target_proto, stream_user, slot_embedding=slot_embedding)
        stream_flat, t_flat, base_flat, context_flat, activity_flat, hist_pop_flat, original_shape = self._flatten_inputs(
            stream_user,
            t.to(device=stream_user.device, dtype=stream_user.dtype),
            user_base,
            context,
            user_activity,
            user_history_popularity,
        )
        cond = self.condition_encoder(base_flat, context_flat, activity_flat, hist_pop_flat)
        time_emb = self.time_embedding(t_flat.to(device=stream_flat.device, dtype=stream_flat.dtype))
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
            t0 = torch.zeros(stream_user.size(0), stream_user.size(1), 1, device=stream_user.device, dtype=stream_user.dtype)
        else:
            t0 = torch.zeros(stream_user.size(0), 1, device=stream_user.device, dtype=stream_user.dtype)
        context = self._resolve_context(history_context, target_proto, stream_user, slot_embedding=slot_embedding)
        stream_flat, t_flat, base_flat, context_flat, activity_flat, hist_pop_flat, original_shape = self._flatten_inputs(
            stream_user,
            t0,
            user_base,
            context,
            user_activity,
            user_history_popularity,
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
            return z_pos, self._restore_speed_shape(eta_flat, original_shape)
        return z_pos


def _smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow = PositivePrototypeFlow(embedding_dim=8, hidden_dim=16, time_dim=8).to(device)
    stream = torch.randn(4, 8, device=device)
    base = torch.randn(4, 8, device=device)
    target = torch.randn(4, 8, device=device)
    activity = torch.rand(4, 1, device=device)
    hist_pop = torch.rand(4, 1, device=device)
    t = torch.rand(4, 1, device=device)
    pred_v, generated = flow(stream, t, base, history_context=target, user_activity=activity, user_history_popularity=hist_pop)
    generated_one_step = flow.generate(
        stream_user=stream,
        user_base=base,
        history_context=target,
        user_activity=activity,
        user_history_popularity=hist_pop,
    )
    assert pred_v.shape == stream.shape
    assert generated.shape == stream.shape
    assert generated_one_step.shape == stream.shape
    assert torch.isfinite(pred_v).all()
    assert torch.isfinite(generated_one_step).all()
    slot_stream = torch.randn(4, 3, 8, device=device)
    slot_target = torch.randn(4, 3, 8, device=device)
    slot_emb = torch.randn(3, 8, device=device)
    slot_t = torch.rand(4, 3, 1, device=device)
    pred_slot, generated_slot = flow(
        slot_stream,
        slot_t,
        base,
        history_context=slot_target,
        user_activity=activity,
        user_history_popularity=hist_pop,
        slot_embedding=slot_emb,
    )
    generated_slot_one_step = flow.generate(
        stream_user=slot_stream,
        user_base=base,
        history_context=slot_target,
        user_activity=activity,
        user_history_popularity=hist_pop,
        slot_embedding=slot_emb,
    )
    generated_fast, eta = flow.generate(
        stream_user=stream,
        user_base=base,
        history_context=target,
        user_activity=activity,
        user_history_popularity=hist_pop,
        speed=torch.full((4, 1), 0.5, device=device),
        detach_velocity=True,
        return_speed=True,
    )
    assert pred_slot.shape == slot_stream.shape
    assert generated_slot.shape == slot_stream.shape
    assert generated_slot_one_step.shape == slot_stream.shape
    assert generated_fast.shape == stream.shape
    assert eta.shape == (4, 1)
    assert torch.allclose(eta, torch.full_like(eta, 0.5))
    assert torch.isfinite(generated_slot_one_step).all()
    assert torch.isfinite(generated_fast).all()
    print("prototype_flow smoke test passed")


if __name__ == "__main__":
    _smoke_test()
