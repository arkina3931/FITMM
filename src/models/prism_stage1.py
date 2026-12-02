# coding: utf-8
import os
import sys
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from models.fitmm import FITMM, TaskAwareFrequencyFusion
from models.modules.graph_wavelet import (
    build_normalized_laplacian,
    heat_kernel_chebyshev_coefficients,
    rescale_laplacian,
    sparse_eye,
    three_band_decomposition,
)


def _scalar(value, default=None):
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) == 1:
            return value[0]
    return value


def _as_float_list(value, default: Sequence[float]):
    if value is None:
        return [float(v) for v in default]
    if isinstance(value, str):
        pieces = value.strip().strip("[]").split(",")
        return [float(piece.strip()) for piece in pieces if piece.strip()]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


class GraphWaveletFrequencyDecompositionModule(nn.Module):
    """FITMM frequency fusion with graph-wavelet bands instead of SVD bands."""

    def __init__(
        self,
        dim_latent: int,
        num_bands: int,
        ib_direction: str,
        ib_alpha: float,
        ib_mu: float,
        ib_phi_plus: float,
        user_rescaled_laplacian: torch.Tensor,
        item_rescaled_laplacian: torch.Tensor,
        wavelet_scales: Sequence[float],
        cheb_order: int,
        lambda_max: float,
        device: torch.device,
    ):
        super().__init__()
        if int(num_bands) != 3:
            raise ValueError(f"PRISM_STAGE1 graph wavelet backbone supports exactly 3 bands, got {num_bands}")
        for required_scale in (1.0, 2.0):
            if all(abs(float(scale) - required_scale) >= 1e-6 for scale in wavelet_scales):
                raise ValueError(f"prism_wavelet_scales must include {required_scale}, got {wavelet_scales}")

        self.M = int(num_bands)
        self.dim_latent = int(dim_latent)
        self.all_dim = 3 * self.dim_latent
        self.wavelet_scales = [float(scale) for scale in wavelet_scales]
        self.cheb_order = int(cheb_order)
        self.lambda_max = float(lambda_max)

        self.user_fusion = TaskAwareFrequencyFusion(
            self.M, self.all_dim, ib_direction, ib_alpha, ib_mu, ib_phi_plus
        )
        self.item_fusion = TaskAwareFrequencyFusion(
            self.M, self.all_dim, ib_direction, ib_alpha, ib_mu, ib_phi_plus
        )

        self.register_buffer("user_rescaled_laplacian", user_rescaled_laplacian.coalesce())
        self.register_buffer("item_rescaled_laplacian", item_rescaled_laplacian.coalesce())
        coeffs = heat_kernel_chebyshev_coefficients(
            scales=self.wavelet_scales,
            K=self.cheb_order,
            lambda_max=self.lambda_max,
            device=device,
            dtype=torch.float32,
            method="numeric",
        )
        self.register_buffer("wavelet_coeffs", coeffs)

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        return three_band_decomposition(
            rescaled_laplacian.to(device=rep.device, dtype=rep.dtype).coalesce(),
            rep,
            self.wavelet_scales,
            self.wavelet_coeffs.to(device=rep.device, dtype=rep.dtype),
        )

    def graph_wavelet_decompose_separate(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        id_rep, vis_rep, txt_rep = torch.split(
            rep, [self.dim_latent, self.dim_latent, self.dim_latent], dim=-1
        )
        id_bands = self._decompose_one(id_rep, rescaled_laplacian)
        vis_bands = self._decompose_one(vis_rep, rescaled_laplacian)
        txt_bands = self._decompose_one(txt_rep, rescaled_laplacian)
        return [torch.cat([id_bands[i], vis_bands[i], txt_bands[i]], dim=-1) for i in range(self.M)]

    def forward_with_bands(self, user_rep: torch.Tensor, item_rep: torch.Tensor, item_graph_rep: torch.Tensor):
        user_bands = self.graph_wavelet_decompose_separate(user_rep, self.user_rescaled_laplacian)
        item_bands = self.graph_wavelet_decompose_separate(item_rep, self.item_rescaled_laplacian)
        item_graph_bands = self.graph_wavelet_decompose_separate(item_graph_rep, self.item_rescaled_laplacian)

        fused_item_bands = [item_band + graph_band for item_band, graph_band in zip(item_bands, item_graph_bands)]
        user_out, user_ib = self.user_fusion(user_bands, user_rep)
        item_out, item_ib = self.item_fusion(fused_item_bands, item_rep)
        return user_out, item_out, user_ib + item_ib, user_bands, fused_item_bands

    def forward(self, user_rep: torch.Tensor, item_rep: torch.Tensor, item_graph_rep: torch.Tensor):
        user_out, item_out, ib_loss, _, _ = self.forward_with_bands(user_rep, item_rep, item_graph_rep)
        return user_out, item_out, ib_loss


class PrismStage1(FITMM):
    """PRISM Stage 1 aligned to FITMM, replacing only SVD bands with graph wavelets."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage1_config", config)
        super().__init__(config, dataset)
        if not hasattr(self, "freq_module"):
            self._build_fusion()

    @staticmethod
    def _first_tensor(output):
        return output[0] if isinstance(output, (tuple, list)) else output

    def _call_prism_gcn(self, gcn, primary_edge_index: torch.Tensor, features: torch.Tensor):
        try:
            return self._first_tensor(gcn(primary_edge_index, features))
        except TypeError:
            full_edge_index = getattr(self, "edge_index", primary_edge_index)
            return self._first_tensor(gcn(primary_edge_index, full_edge_index, features))

    def _zero_modality_rep(self, ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(ref)

    def _encode_modalities(self):
        edge_index = getattr(self, "edge_index", None)
        if edge_index is None:
            raise AttributeError("PRISM requires edge_index from FITMM initialization")

        id_edge_index = getattr(self, "edge_index_dropv", edge_index)
        text_edge_index = getattr(self, "edge_index_dropt", edge_index)

        id_rep = self._call_prism_gcn(self.id_gcn, id_edge_index, self.item_id_embedding.weight)

        if getattr(self, "v_gcn", None) is not None and getattr(self, "image_embedding", None) is not None:
            v_rep = self._call_prism_gcn(self.v_gcn, id_edge_index, self.image_embedding.weight)
        else:
            v_rep = self._zero_modality_rep(id_rep)

        if getattr(self, "t_gcn", None) is not None and getattr(self, "text_embedding", None) is not None:
            t_rep = self._call_prism_gcn(self.t_gcn, text_edge_index, self.text_embedding.weight)
        else:
            t_rep = self._zero_modality_rep(id_rep)

        return id_rep, v_rep, t_rep

    def _prism_item_graph_propagate(self, item_rep: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "use_item_graph", False) or getattr(self, "mm_adj", None) is None:
            return item_rep
        if hasattr(self, "_propagate_sparse"):
            return self._propagate_sparse(self.mm_adj, item_rep, self._prism_num_mm_layers())
        out = item_rep
        adj = self.mm_adj
        for _ in range(self._prism_num_mm_layers()):
            out = torch.sparse.mm(adj, out) if getattr(adj, "is_sparse", False) else torch.mm(adj, out)
        return out

    def _prism_num_mm_layers(self) -> int:
        return int(getattr(self, "num_mm_layers", getattr(self, "n_layers", 0)))

    def _build_fusion(self):
        config = self._prism_stage1_config
        wavelet_num_bands = int(_scalar(config["prism_wavelet_num_bands"], self.num_freq_bands))
        self.num_freq_bands = int(_scalar(self.num_freq_bands, wavelet_num_bands))
        if wavelet_num_bands != self.num_freq_bands:
            raise ValueError(
                f"prism_wavelet_num_bands ({wavelet_num_bands}) must equal num_freq_bands ({self.num_freq_bands})"
            )

        self.prism_wavelet_scales = _as_float_list(config["prism_wavelet_scales"], [0.5, 1.0, 2.0])
        self.prism_wavelet_cheb_order = int(_scalar(config["prism_wavelet_cheb_order"], 5))
        self.prism_wavelet_lambda_max = float(_scalar(config["prism_wavelet_lambda_max"], 2.0))

        user_adj = self._build_user_wavelet_adj()
        item_adj = self._build_item_wavelet_adj()
        user_laplacian = build_normalized_laplacian(user_adj)
        item_laplacian = build_normalized_laplacian(item_adj)
        user_rescaled_laplacian = rescale_laplacian(user_laplacian, self.prism_wavelet_lambda_max)
        item_rescaled_laplacian = rescale_laplacian(item_laplacian, self.prism_wavelet_lambda_max)

        self.prism_user_graph_nnz = int(user_adj._nnz())
        self.prism_item_graph_nnz = int(item_adj._nnz())
        self.freq_module = GraphWaveletFrequencyDecompositionModule(
            dim_latent=self.dim_latent,
            num_bands=self.num_freq_bands,
            ib_direction=self.ib_direction,
            ib_alpha=self.ib_alpha,
            ib_mu=self.ib_mu,
            ib_phi_plus=self.ib_phi_plus,
            user_rescaled_laplacian=user_rescaled_laplacian,
            item_rescaled_laplacian=item_rescaled_laplacian,
            wavelet_scales=self.prism_wavelet_scales,
            cheb_order=self.prism_wavelet_cheb_order,
            lambda_max=self.prism_wavelet_lambda_max,
            device=self.device,
        )
        self._log_prism_stage1_startup()

    def _scipy_to_sparse_tensor(self, adj, shape):
        adj = adj.tocoo().astype(np.float32)
        if adj.nnz == 0:
            return sparse_eye(shape[0], device=self.device, dtype=torch.float32)
        indices = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64)).to(self.device)
        values = torch.from_numpy(adj.data.astype(np.float32)).to(self.device)
        return torch.sparse_coo_tensor(indices, values, shape, device=self.device, dtype=torch.float32).coalesce()

    def _build_user_wavelet_adj(self):
        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32).tocsr()
        user_adj = (inter_mat @ inter_mat.T).tolil()
        user_adj.setdiag(0)
        user_adj = user_adj.tocoo()
        user_adj.eliminate_zeros()
        return self._scipy_to_sparse_tensor(user_adj, (self.num_user, self.num_user))

    def _build_item_wavelet_adj(self):
        if self.use_item_graph and self.mm_adj is not None:
            return self.mm_adj.to(device=self.device, dtype=torch.float32).coalesce()

        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32).tocsr()
        item_adj = (inter_mat.T @ inter_mat).tolil()
        item_adj.setdiag(0)
        item_adj = item_adj.tocoo()
        item_adj.eliminate_zeros()
        return self._scipy_to_sparse_tensor(item_adj, (self.num_item, self.num_item))

    def _log_prism_stage1_startup(self):
        print("[PRISM_STAGE1] FITMM-aligned graph wavelet frequency backbone enabled")
        print(
            "[PRISM_STAGE1] "
            f"num_bands={self.num_freq_bands}, "
            f"scales={self.prism_wavelet_scales}, "
            f"cheb_order={self.prism_wavelet_cheb_order}, "
            f"lambda_max={self.prism_wavelet_lambda_max}, "
            f"user_graph_nnz={self.prism_user_graph_nnz}, "
            f"item_graph_nnz={self.prism_item_graph_nnz}"
        )


PRISM_STAGE1 = PrismStage1


def _smoke_test():
    from scipy.sparse import coo_matrix

    class FakeConfig(dict):
        def __getitem__(self, key):
            return self.get(key)

    class FakeDataset:
        def __init__(self):
            self.user_num = 4
            self.item_num = 5

        def get_user_num(self):
            return self.user_num

        def get_item_num(self):
            return self.item_num

    class FakeTrainData:
        def __init__(self):
            self.dataset = FakeDataset()

        def inter_matrix(self, form="coo", value_field=None):
            rows = np.array([0, 0, 1, 2, 2, 3], dtype=np.int64)
            cols = np.array([0, 1, 1, 2, 3, 4], dtype=np.int64)
            data = np.ones_like(rows, dtype=np.float32)
            mat = coo_matrix((data, (rows, cols)), shape=(4, 5))
            return mat if form == "coo" else mat.tocsr()

    config = FakeConfig(
        {
            "USER_ID_FIELD": "userID",
            "ITEM_ID_FIELD": "itemID",
            "NEG_PREFIX": "neg_",
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            "train_batch_size": 4,
            "embedding_size": 64,
            "feat_embed_dim": 64,
            "num_layers": 1,
            "n_mm_layers": 1,
            "knn_k": 2,
            "mm_image_weight": 0.1,
            "aggr_mode": "add",
            "reg_weight": 1e-4,
            "ib_weight": 1.0,
            "ablation_variant": "full",
            "fitmm_loss_type": "pairwise_bce",
            "num_freq_bands": 3,
            "ib_direction": "Pos",
            "ib_alpha": 1.0,
            "ib_mu": 1.0,
            "ib_phi_plus": 0.0,
            "end2end": True,
            "is_multimodal_model": False,
            "data_path": "",
            "dataset": "fake",
            "prism_wavelet_scales": [0.5, 1.0, 2.0],
            "prism_wavelet_cheb_order": 3,
            "prism_wavelet_lambda_max": 2.0,
            "prism_wavelet_num_bands": 3,
        }
    )
    model = PrismStage1(config, FakeTrainData()).to(config["device"])
    user_out, item_out, ib_loss = model.forward()
    interaction = [
        torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long),
        torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long),
        torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long),
    ]
    loss = model.calculate_loss(interaction)
    scores = model.full_sort_predict([interaction[0]])

    assert user_out.shape == (4, 192)
    assert item_out.shape == (5, 192)
    assert ib_loss.dim() == 0 and torch.isfinite(ib_loss)
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert scores.shape == (3, 5) and torch.isfinite(scores).all()
    print("prism_stage1 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
