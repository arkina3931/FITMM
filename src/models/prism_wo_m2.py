"""PRISM ablation without popularity-aware spectral decomposition (module 2)."""

from typing import Dict

import torch
import torch.nn.functional as F

from models.prism import PRISM


class PRISM_WO_M2(PRISM):
    """Use encoded representations directly instead of frequency-band fusion."""

    def _forward_bundle(self) -> Dict[str, torch.Tensor]:
        id_rep, v_rep, t_rep = self._encode_modalities()
        all_rep = torch.cat([id_rep, v_rep, t_rep], dim=1)
        user_final = all_rep[: self.num_user]
        item_final = all_rep[self.num_user :]
        user_interest = F.normalize(user_final, dim=-1)
        item_interest = F.normalize(item_final, dim=-1)
        return {
            "user_final": user_final,
            "item_final": item_final,
            "ib_loss": user_final.new_zeros(()),
            "user_pop": user_interest,
            "user_niche": user_interest,
            "item_pop": item_interest,
            "item_niche": item_interest,
        }
