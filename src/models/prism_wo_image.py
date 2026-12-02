"""PRISM ablation without image/visual modality (V)."""

import os

from models.prism import PRISM


class PRISM_WO_IMAGE(PRISM):
    """Remove image features from encoding and item graph construction."""

    def _prism_mm_adj_mode(self):
        return "text"

    def _prism_mm_adj_cache_path(self, dataset_path):
        return os.path.join(dataset_path, "prism_wo_image_mm_adj_{}.pt".format(self.knn_k))

    def _encode_modalities(self):
        edge_index = getattr(self, "edge_index", None)
        if edge_index is None:
            raise AttributeError("PRISM requires edge_index from backbone initialization")
        id_edge_index = getattr(self, "edge_index_dropv", edge_index)
        text_edge_index = getattr(self, "edge_index_dropt", edge_index)
        id_rep = self._call_prism_gcn(
            self.id_gcn, id_edge_index, self.item_id_embedding.weight
        )
        # Ablate visual modality
        v_rep = self._zero_modality_rep(id_rep)
        if (
            getattr(self, "t_gcn", None) is not None
            and getattr(self, "text_embedding", None) is not None
        ):
            t_rep = self._call_prism_gcn(
                self.t_gcn, text_edge_index, self.text_embedding.weight
            )
        else:
            t_rep = self._zero_modality_rep(id_rep)
        return id_rep, v_rep, t_rep


PRISM_WO_image = PRISM_WO_IMAGE
