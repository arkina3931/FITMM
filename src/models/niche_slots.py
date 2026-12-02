# coding: utf-8
import os
import sys
from typing import Tuple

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
            raise ValueError(f"Prism Stage 3 currently supports softmax niche gate, got {self.activation}")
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
                user_history_popularity.to(device=user_base.device, dtype=user_base.dtype),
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
        empty_slot_ratio = empty_slot_mask.to(dtype=target_slots.dtype).mean()
        return target_slots, slot_mass, empty_slot_ratio


def _smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    router = NicheSlotRouter(embedding_dim=8, num_slots=4, hidden_dim=16).to(device)
    target_builder = NicheTargetBuilder().to(device)

    user_base = torch.randn(3, 8, device=device)
    user_niche = torch.randn(3, 8, device=device)
    activity = torch.rand(3, 1, device=device)
    hist_pop = torch.rand(3, 1, device=device)
    logits, gate, slots = router(user_base, user_niche, activity, hist_pop)

    item_niche = F.normalize(torch.randn(6, 8, device=device), dim=-1)
    target_single = F.normalize(torch.randn(3, 8, device=device), dim=-1)
    hist_pad = torch.tensor([[1, 2, 0], [3, 0, 0], [4, 5, 0]], device=device, dtype=torch.long)
    hist_mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 0]], device=device, dtype=torch.bool)
    targets, slot_mass, empty_ratio = target_builder(
        torch.tensor([0, 1, 2], device=device),
        item_niche,
        router.slot_embedding_weight,
        target_single,
        hist_pad,
        hist_mask,
    )

    assert logits.shape == (3, 4)
    assert gate.shape == (3, 4)
    assert slots.shape == (3, 4, 8)
    assert torch.allclose(gate.sum(dim=-1), torch.ones(3, device=device), atol=1e-5)
    assert targets.shape == (3, 4, 8)
    assert slot_mass.shape == (3, 4)
    assert empty_ratio.dim() == 0
    assert torch.isfinite(targets).all()
    print("niche_slots smoke test passed")


if __name__ == "__main__":
    _smoke_test()
