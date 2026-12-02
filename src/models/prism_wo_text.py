"""PRISM ablation without text modality (T)."""

import os

from models.prism import PRISM


class PRISM_WO_TEXT(PRISM):
    """Remove text features from encoding and item graph construction."""

    def _prism_mm_adj_mode(self):
        return "image"

    def _prism_mm_adj_cache_path(self, dataset_path):
        return os.path.join(dataset_path, "prism_wo_text_mm_adj_{}.pt".format(self.knn_k))

    def _encode_modalities(self):
        edge_index = getattr(self, "edge_index", None)
        if edge_index is None:
            raise AttributeError("PRISM requires edge_index from backbone initialization")
        id_edge_index = getattr(self, "edge_index_dropv", edge_index)
        id_rep = self._call_prism_gcn(
            self.id_gcn, id_edge_index, self.item_id_embedding.weight
        )
        if (
            getattr(self, "v_gcn", None) is not None
            and getattr(self, "image_embedding", None) is not None
        ):
            v_rep = self._call_prism_gcn(
                self.v_gcn, id_edge_index, self.image_embedding.weight
            )
        else:
            v_rep = self._zero_modality_rep(id_rep)
        # Ablate text modality
        t_rep = self._zero_modality_rep(id_rep)
        return id_rep, v_rep, t_rep


PRISM_WO_text = PRISM_WO_TEXT
