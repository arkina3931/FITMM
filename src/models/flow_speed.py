# coding: utf-8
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
            user_history_popularity,
            batch_size,
            user_pop.device,
            user_pop.dtype,
        )
        dist = self._distance(user_pop, target_pos_pop)
        features = torch.cat([user_pop, target_pos_pop, dist, activity, history_pop], dim=-1)
        eta = self._bounded_eta(self.pop_mlp(features), self.pop_speed_min, self.pop_speed_max)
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
        slot_emb = slot_embedding.to(device=user_niche_slots.device, dtype=user_niche_slots.dtype)
        if slot_emb.dim() == 2:
            slot_emb = slot_emb.unsqueeze(0).expand(batch_size, num_slots, -1)
        elif slot_emb.dim() != 3:
            raise ValueError(f"slot_embedding must be [K,D] or [B,K,D], got {tuple(slot_emb.shape)}")

        activity = self._expand_user_scalar(
            self._optional_scalar(user_activity, batch_size, user_niche_slots.device, user_niche_slots.dtype),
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
        gate = niche_gate.to(device=user_niche_slots.device, dtype=user_niche_slots.dtype).unsqueeze(-1)
        mass = slot_mass.to(device=user_niche_slots.device, dtype=user_niche_slots.dtype).unsqueeze(-1)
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
        eta = self._bounded_eta(self.niche_mlp(features), self.niche_speed_min, self.niche_speed_max)
        return eta, dist


def _smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controller = FlowSpeedController(embedding_dim=8, hidden_dim=16).to(device)
    user_pop = torch.randn(4, 8, device=device)
    target_pop = torch.randn(4, 8, device=device)
    activity = torch.rand(4, 1, device=device)
    history_pop = torch.rand(4, 1, device=device)
    eta_pop, dist_pop = controller.popular_speed(user_pop, target_pop, activity, history_pop)

    slots = torch.randn(4, 3, 8, device=device)
    targets = torch.randn(4, 3, 8, device=device)
    slot_emb = torch.randn(3, 8, device=device)
    gate = F.softmax(torch.randn(4, 3, device=device), dim=-1)
    mass = torch.rand(4, 3, device=device)
    eta_niche, dist_niche = controller.niche_slot_speed(
        slots,
        targets,
        slot_emb,
        gate,
        mass,
        activity,
        history_pop,
    )

    assert eta_pop.shape == (4, 1)
    assert dist_pop.shape == (4, 1)
    assert eta_niche.shape == (4, 3, 1)
    assert dist_niche.shape == (4, 3, 1)
    assert torch.isfinite(eta_pop).all() and torch.isfinite(eta_niche).all()
    assert float(eta_pop.min().detach().cpu()) >= controller.pop_speed_min - 1e-6
    assert float(eta_pop.max().detach().cpu()) <= controller.pop_speed_max + 1e-6
    assert float(eta_niche.min().detach().cpu()) >= controller.niche_speed_min - 1e-6
    assert float(eta_niche.max().detach().cpu()) <= controller.niche_speed_max + 1e-6
    print("flow_speed smoke test passed")


if __name__ == "__main__":
    _smoke_test()
