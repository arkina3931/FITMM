"""PRISM ablation without multimodal graph signal encoding (module 1)."""

import torch

from models.prism import PRISM


class PRISM_WO_M1(PRISM):
    """Keep collaborative ID propagation while removing multimodal graph signals."""

    def _encode_modalities(self):
        edge_index = getattr(self, "edge_index", None)
        if edge_index is None:
            raise AttributeError("PRISM requires edge_index from backbone initialization")
        id_edge_index = getattr(self, "edge_index_dropv", edge_index)
        id_rep = self._call_prism_gcn(
            self.id_gcn, id_edge_index, self.item_id_embedding.weight
        )
        zero_rep = torch.zeros_like(id_rep)
        return id_rep, zero_rep, zero_rep
    
    def _prism_item_graph_propagate(self, item_rep: torch.Tensor) -> torch.Tensor:
        return item_rep
