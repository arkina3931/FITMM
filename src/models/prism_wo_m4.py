"""PRISM ablation without interest-boundary-aware score recovery (module 4)."""

from typing import Dict, Optional

import torch

from models.prism import PRISM


class PRISM_WO_M4(PRISM):
    """Train and evaluate with the base representation score only."""

    def _score_pair_values(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        del proto_bundle
        return torch.sum(
            bundle["user_final"][users] * bundle["item_final"][items], dim=-1
        )

    def _score_all_items(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        del proto_bundle
        users = users.to(self.device, dtype=torch.long)
        user_final = bundle["user_final"][users]
        chunk_size = self.eval_item_chunk_size if self.eval_item_chunk_size > 0 else self.num_item
        if self.num_item <= chunk_size:
            return user_final @ bundle["item_final"].t()

        scores = torch.empty(
            user_final.size(0), self.num_item, device=self.device, dtype=user_final.dtype
        )
        for start in range(0, self.num_item, chunk_size):
            end = min(start + chunk_size, self.num_item)
            scores[:, start:end] = user_final @ bundle["item_final"][start:end].t()
        return scores

    def _adaptive_rank_loss(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        del pos_items, neg_items, bundle, proto_bundle
        return self._base_rank_loss_from_scores(pos_scores, neg_scores)
