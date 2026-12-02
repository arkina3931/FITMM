"""PRISM ablation without mainstream/niche prototype generation (module 3)."""

from typing import Dict

import torch
import torch.nn.functional as F

from models.prism import PRISM


class PRISM_WO_M3(PRISM):
    """Feed raw mainstream/niche interests to scoring and disable prototype losses."""

    def _generate_positive_prototypes(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del use_eval_cache
        users = users.to(self.device, dtype=torch.long)
        return {
            "z_pop": F.normalize(bundle["user_pop"][users], dim=-1),
            "z_niche": F.normalize(bundle["user_niche"][users], dim=-1),
        }

    def _compute_flow_losses(
        self,
        users: torch.Tensor,
        proto_bundle: Dict[str, torch.Tensor],
    ):
        del users
        zero = proto_bundle["z_pop"].new_zeros(())
        return zero, zero, zero, zero, zero
