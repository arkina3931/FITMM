"""PRISM ablation with fixed, non-adaptive frequency-to-interest mixing."""

import torch
import torch.nn.functional as F

from models.prism import PRISM


class PRISM_FIXED_FREQ_MIX(PRISM):
    def _fixed_frequency_interest_mix(self, user_bands, fused_item_bands):
        user_low, user_mid, user_high = user_bands
        item_low, item_mid, item_high = fused_item_bands
        user_pop = F.normalize(0.5 * user_low + 0.5 * user_mid, dim=-1)
        user_niche = F.normalize(0.5 * user_high + 0.5 * user_mid, dim=-1)
        item_pop = F.normalize(0.5 * item_low + 0.5 * item_mid, dim=-1)
        item_niche = F.normalize(0.5 * item_high + 0.5 * item_mid, dim=-1)
        return user_pop, user_niche, item_pop, item_niche

    def _forward_bundle(self):
        id_rep, v_rep, t_rep = self._encode_modalities()
        all_rep = torch.cat([id_rep, v_rep, t_rep], dim=1)
        user_rep = all_rep[: self.num_user]
        item_rep = all_rep[self.num_user :]
        item_graph_rep = self._prism_item_graph_propagate(item_rep)

        user_final, item_final, ib_loss, user_bands, fused_item_bands = self.freq_module.forward_with_bands(
            user_rep, item_rep, item_graph_rep
        )
        user_pop, user_niche, item_pop, item_niche = self._fixed_frequency_interest_mix(
            user_bands, fused_item_bands
        )
        return {
            "user_final": user_final,
            "item_final": item_final,
            "ib_loss": ib_loss,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "item_pop": item_pop,
            "item_niche": item_niche,
        }
