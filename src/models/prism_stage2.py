# coding: utf-8
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from losses.flow_matching import flow_matching_loss
from losses.prototype_align import prototype_align_loss
from models.prism_stage1 import PrismStage1, _scalar
from models.prototype_flow import PositivePrototypeFlow


def _as_bool(value, default=False) -> bool:
    value = _scalar(value, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _minmax_normalize(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x
    min_v = torch.min(x)
    max_v = torch.max(x)
    denom = max_v - min_v
    if float(denom.detach().cpu()) <= 1e-12:
        return torch.zeros_like(x)
    return (x - min_v) / (denom + 1e-12)


class PrismStage2(PrismStage1):
    """Clean PRISM Stage 2: positive prototype flow on FITMM-aligned Stage 1."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage2_config", config)
        super().__init__(config, dataset)

        self.flow_hidden_dim = int(_scalar(config["prism_flow_hidden_dim"], 128))
        self.flow_time_dim = int(_scalar(config["prism_flow_time_dim"], 32))
        self.flow_num_layers = int(_scalar(config["prism_flow_num_layers"], 2))
        self.flow_dropout = float(_scalar(config["prism_flow_dropout"], 0.0))
        self.flow_match_weight = float(_scalar(config["prism_flow_match_weight"], 0.005))
        self.flow_align_start_epoch = int(_scalar(config["prism_flow_align_start_epoch"], 5))
        self.proto_align_weight = float(_scalar(config["prism_proto_align_weight"], 0.005))
        self.proto_score_weight = float(_scalar(config["prism_proto_score_weight"], 0.01))
        self.detach_positive_target = _as_bool(config["prism_detach_positive_target"], True)
        self.detach_flow_condition = _as_bool(config["prism_detach_flow_condition"], True)
        self.use_activity_cond = _as_bool(config["prism_use_activity_cond"], True)
        self.use_history_popularity_cond = _as_bool(config["prism_use_history_popularity_cond"], True)
        self.proto_normalize = _as_bool(config["prism_proto_normalize"], True)
        self.eval_item_chunk_size = int(_scalar(config["prism_eval_item_chunk_size"], 4096))

        self.current_epoch = 0
        self.loss_log_names = ["rank", "ib", "flow_match", "proto_align"]
        self._eval_target_cache = None

        self._build_history_buffers()
        flow_kwargs = dict(
            embedding_dim=3 * self.dim_latent,
            hidden_dim=self.flow_hidden_dim,
            time_dim=self.flow_time_dim,
            num_layers=self.flow_num_layers,
            dropout=self.flow_dropout,
            use_activity_cond=self.use_activity_cond,
            use_history_popularity_cond=self.use_history_popularity_cond,
            normalize_output=self.proto_normalize,
            detach_condition=self.detach_flow_condition,
        )
        self.flow_pop = PositivePrototypeFlow(**flow_kwargs)
        self.flow_niche = PositivePrototypeFlow(**flow_kwargs)

        self.last_flow_match = None
        self.last_proto_align = None
        self.last_z_pos_pop_norm = None
        self.last_z_pos_niche_norm = None
        self.last_target_pos_pop_norm = None
        self.last_target_pos_niche_norm = None
        self.last_proto_score_mean = None

    def set_epoch(self, epoch_idx: int) -> None:
        self.current_epoch = int(epoch_idx)

    def clear_eval_target_cache(self) -> None:
        self._eval_target_cache = None

    def _build_history_buffers(self) -> None:
        inter_mat = self.dataset.inter_matrix(form="coo").astype(np.float32)
        rows = torch.from_numpy(inter_mat.row.astype(np.int64)).to(self.device)
        cols = torch.from_numpy(inter_mat.col.astype(np.int64)).to(self.device)
        user_degree = torch.bincount(rows, minlength=self.num_user).to(dtype=torch.float32, device=self.device)
        item_degree = torch.bincount(cols, minlength=self.num_item).to(dtype=torch.float32, device=self.device)
        user_activity = _minmax_normalize(torch.log1p(user_degree)).view(self.num_user, 1)
        item_popularity_prior = _minmax_normalize(torch.log1p(item_degree)).view(self.num_item, 1)

        history_adj, crow, col, val = self._build_history_graph(inter_mat)
        user_history_popularity_all = torch.sparse.mm(history_adj, item_popularity_prior)
        self.register_buffer("user_activity", user_activity)
        self.register_buffer("item_popularity_prior", item_popularity_prior)
        self.register_buffer("user_history_adj", history_adj)
        self.register_buffer("history_crow_indices", crow)
        self.register_buffer("history_col_indices", col)
        self.register_buffer("history_values", val)
        self.register_buffer("user_history_popularity_all", user_history_popularity_all)

    def _build_history_graph(self, inter_mat):
        csr = inter_mat.tocsr().astype(np.float32)
        row_counts = np.diff(csr.indptr).astype(np.float32)
        row_ids = np.repeat(np.arange(self.num_user, dtype=np.int64), np.diff(csr.indptr))
        if csr.data.size > 0:
            csr.data = np.ones_like(csr.data, dtype=np.float32)
            csr.data = csr.data / np.maximum(row_counts[row_ids], 1.0)

        crow = torch.from_numpy(csr.indptr.astype(np.int64)).to(self.device)
        col = torch.from_numpy(csr.indices.astype(np.int64)).to(self.device)
        val = torch.from_numpy(csr.data.astype(np.float32)).to(self.device)
        row = torch.from_numpy(row_ids).to(self.device)
        if row.numel() > 0:
            indices = torch.stack([row, col], dim=0)
        else:
            indices = torch.empty(2, 0, device=self.device, dtype=torch.long)
        history_adj = torch.sparse_coo_tensor(
            indices,
            val,
            (self.num_user, self.num_item),
            device=self.device,
            dtype=torch.float32,
        ).coalesce()
        return history_adj, crow, col, val

    def _build_user_history_adj_batch(self, users: torch.Tensor) -> torch.Tensor:
        users = users.to(self.device, dtype=torch.long)
        starts = self.history_crow_indices[users]
        ends = self.history_crow_indices[users + 1]
        counts = (ends - starts).to(dtype=torch.long)
        if int(counts.sum().detach().cpu()) == 0:
            empty_indices = torch.empty(2, 0, device=self.device, dtype=torch.long)
            empty_values = torch.empty(0, device=self.device, dtype=torch.float32)
            return torch.sparse_coo_tensor(
                empty_indices,
                empty_values,
                (users.numel(), self.num_item),
                device=self.device,
                dtype=torch.float32,
            ).coalesce()

        slices = []
        for start, end in zip(starts.detach().cpu().tolist(), ends.detach().cpu().tolist()):
            if end > start:
                slices.append(torch.arange(start, end, device=self.device, dtype=torch.long))
        positions = torch.cat(slices, dim=0)
        row = torch.repeat_interleave(torch.arange(users.numel(), device=self.device), counts)
        col = self.history_col_indices[positions]
        val = self.history_values[positions]
        return torch.sparse_coo_tensor(
            torch.stack([row, col], dim=0),
            val,
            (users.numel(), self.num_item),
            device=self.device,
            dtype=torch.float32,
        ).coalesce()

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

    def _forward_bundle(self) -> Dict[str, torch.Tensor]:
        id_rep, v_rep, t_rep = self._encode_modalities()
        all_rep = torch.cat([id_rep, v_rep, t_rep], dim=1)
        user_rep = all_rep[: self.num_user]
        item_rep = all_rep[self.num_user :]

        item_graph_rep = self._prism_item_graph_propagate(item_rep)

        user_final, item_final, ib_loss, user_bands, fused_item_bands = self.freq_module.forward_with_bands(
            user_rep,
            item_rep,
            item_graph_rep,
        )
        user_low, user_mid, user_high = user_bands
        item_low, item_mid, item_high = fused_item_bands
        activity = self.user_activity.to(device=user_final.device, dtype=user_final.dtype)
        rho = self.item_popularity_prior.to(device=item_final.device, dtype=item_final.dtype)
        user_pop = F.normalize(activity * user_low + (1.0 - activity) * user_mid, dim=-1)
        user_niche = F.normalize((1.0 - activity) * user_high + activity * user_mid, dim=-1)
        item_pop = F.normalize(rho * item_low + (1.0 - rho) * item_mid, dim=-1)
        item_niche = F.normalize((1.0 - rho) * item_high + rho * item_mid, dim=-1)
        return {
            "user_final": user_final,
            "item_final": item_final,
            "ib_loss": ib_loss,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "item_pop": item_pop,
            "item_niche": item_niche,
        }

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bundle = self._forward_bundle()
        return bundle["user_final"], bundle["item_final"], bundle["ib_loss"]

    @staticmethod
    def _normalize_target(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)

    def _get_eval_target_cache(self, bundle: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self._eval_target_cache is None:
            with torch.no_grad():
                target_pop_all = self._normalize_target(
                    torch.sparse.mm(self.user_history_adj, bundle["item_pop"].detach())
                )
                target_niche_all = self._normalize_target(
                    torch.sparse.mm(self.user_history_adj, bundle["item_niche"].detach())
                )
                self._eval_target_cache = {
                    "target_pop_all": target_pop_all.detach(),
                    "target_niche_all": target_niche_all.detach(),
                }
        return self._eval_target_cache

    def _get_positive_targets(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        users = users.to(self.device, dtype=torch.long)
        if use_eval_cache:
            cache = self._get_eval_target_cache(bundle)
            target_pop = cache["target_pop_all"][users]
            target_niche = cache["target_niche_all"][users]
        else:
            history_adj_batch = self._build_user_history_adj_batch(users)
            target_pop = self._normalize_target(torch.sparse.mm(history_adj_batch, bundle["item_pop"]))
            target_niche = self._normalize_target(torch.sparse.mm(history_adj_batch, bundle["item_niche"]))

        if self.detach_positive_target or use_eval_cache:
            target_pop = target_pop.detach()
            target_niche = target_niche.detach()

        dtype = bundle["user_final"].dtype
        user_activity = self.user_activity[users].to(device=self.device, dtype=dtype)
        user_history_popularity = self.user_history_popularity_all[users].to(device=self.device, dtype=dtype)
        return target_pop, target_niche, user_activity, user_history_popularity

    def _generate_positive_prototypes(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Dict[str, torch.Tensor]:
        target_pop, target_niche, user_activity, user_history_popularity = self._get_positive_targets(
            users,
            bundle,
            use_eval_cache=use_eval_cache,
        )
        users = users.to(self.device, dtype=torch.long)
        user_base = bundle["user_final"][users]
        user_pop = bundle["user_pop"][users]
        user_niche = bundle["user_niche"][users]
        z_pop = self.flow_pop.generate(
            stream_user=user_pop,
            user_base=user_base,
            history_context=target_pop,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        z_niche = self.flow_niche.generate(
            stream_user=user_niche,
            user_base=user_base,
            history_context=target_niche,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        with torch.no_grad():
            self.last_z_pos_pop_norm = float(z_pop.norm(dim=-1).mean().detach().cpu())
            self.last_z_pos_niche_norm = float(z_niche.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_pop_norm = float(target_pop.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_niche_norm = float(target_niche.norm(dim=-1).mean().detach().cpu())
        return {
            "z_pop": z_pop,
            "z_niche": z_niche,
            "target_pop": target_pop,
            "target_niche": target_niche,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "user_base": user_base,
            "user_activity": user_activity,
            "user_history_popularity": user_history_popularity,
        }

    def _compute_flow_losses(self, users: torch.Tensor, proto_bundle: Dict[str, torch.Tensor]):
        x0_pop = proto_bundle["user_pop"].detach()
        x1_pop = proto_bundle["target_pop"].detach()
        x0_niche = proto_bundle["user_niche"].detach()
        x1_niche = proto_bundle["target_niche"].detach()

        t_pop = torch.rand(users.numel(), 1, device=self.device, dtype=x0_pop.dtype)
        zt_pop = (1.0 - t_pop) * x0_pop + t_pop * x1_pop
        v_target_pop = x1_pop - x0_pop
        v_pred_pop, _ = self.flow_pop(
            stream_user=zt_pop,
            t=t_pop,
            user_base=proto_bundle["user_base"],
            history_context=x1_pop,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
        )

        t_niche = torch.rand(users.numel(), 1, device=self.device, dtype=x0_niche.dtype)
        zt_niche = (1.0 - t_niche) * x0_niche + t_niche * x1_niche
        v_target_niche = x1_niche - x0_niche
        v_pred_niche, _ = self.flow_niche(
            stream_user=zt_niche,
            t=t_niche,
            user_base=proto_bundle["user_base"],
            history_context=x1_niche,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
        )

        flow_match = flow_matching_loss(v_pred_pop, v_target_pop) + flow_matching_loss(v_pred_niche, v_target_niche)
        proto_align = prototype_align_loss(
            proto_bundle["z_pop"],
            proto_bundle["target_pop"].detach(),
        ) + prototype_align_loss(
            proto_bundle["z_niche"],
            proto_bundle["target_niche"].detach(),
        )
        return flow_match, proto_align

    def _rank_loss_from_scores(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
        if self.fitmm_loss_type == "bpr":
            return -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        logits = torch.cat([pos_scores, neg_scores], dim=0)
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)], dim=0)
        return F.binary_cross_entropy_with_logits(logits, labels)

    def _score_pair_values(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        base_score = torch.sum(bundle["user_final"][users] * bundle["item_final"][items], dim=-1)
        if proto_bundle is None:
            return base_score
        proto_score = torch.sum(proto_bundle["z_pop"] * bundle["item_pop"][items], dim=-1)
        proto_score = proto_score + torch.sum(proto_bundle["z_niche"] * bundle["item_niche"][items], dim=-1)
        return base_score + self.proto_score_weight * proto_score

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=False)
        pos_scores = self._score_pair_values(users, pos_items, bundle, proto_bundle)
        neg_scores = self._score_pair_values(users, neg_items, bundle, proto_bundle)

        rank_loss = self._rank_loss_from_scores(pos_scores, neg_scores)
        ib_loss_weighted = self.ib_weight * bundle["ib_loss"]
        flow_match, proto_align = self._compute_flow_losses(users, proto_bundle)
        flow_match_weighted = self.flow_match_weight * flow_match
        proto_align_weighted = (
            self.proto_align_weight * proto_align
            if self.current_epoch >= self.flow_align_start_epoch
            else proto_align * 0.0
        )
        with torch.no_grad():
            proto_pos_score = pos_scores - torch.sum(bundle["user_final"][users] * bundle["item_final"][pos_items], dim=-1)
            proto_neg_score = neg_scores - torch.sum(bundle["user_final"][users] * bundle["item_final"][neg_items], dim=-1)
            self.last_proto_score_mean = float(
                torch.cat([proto_pos_score, proto_neg_score], dim=0).mean().detach().cpu()
            )
            self.last_flow_match = float(flow_match.detach().cpu())
            self.last_proto_align = float(proto_align.detach().cpu())
        return rank_loss, ib_loss_weighted, flow_match_weighted, proto_align_weighted

    def predict(self, interaction):
        users = interaction[0]
        items = interaction[1]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=not self.training)
        return self._score_pair_values(users, items, bundle, proto_bundle)

    def _score_all_items(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        users = users.to(self.device, dtype=torch.long)
        user_final = bundle["user_final"][users]
        chunk_size = self.eval_item_chunk_size if self.eval_item_chunk_size > 0 else self.num_item
        if self.num_item <= chunk_size:
            base_scores = user_final @ bundle["item_final"].t()
            proto_scores = proto_bundle["z_pop"] @ bundle["item_pop"].t()
            proto_scores = proto_scores + proto_bundle["z_niche"] @ bundle["item_niche"].t()
            with torch.no_grad():
                self.last_proto_score_mean = float(proto_scores.mean().detach().cpu())
            return base_scores + self.proto_score_weight * proto_scores

        scores = torch.empty(user_final.size(0), self.num_item, device=self.device, dtype=user_final.dtype)
        proto_sum = user_final.new_zeros(())
        proto_count = 0
        for start in range(0, self.num_item, chunk_size):
            end = min(start + chunk_size, self.num_item)
            proto_chunk = proto_bundle["z_pop"] @ bundle["item_pop"][start:end].t()
            proto_chunk = proto_chunk + proto_bundle["z_niche"] @ bundle["item_niche"][start:end].t()
            scores[:, start:end] = (
                user_final @ bundle["item_final"][start:end].t()
                + self.proto_score_weight * proto_chunk
            )
            with torch.no_grad():
                proto_sum = proto_sum + proto_chunk.detach().sum()
                proto_count += proto_chunk.numel()
        with torch.no_grad():
            self.last_proto_score_mean = float((proto_sum / max(proto_count, 1)).detach().cpu())
        return scores

    def full_sort_predict(self, interaction):
        users = interaction[0]
        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=not self.training)
        return self._score_all_items(users, bundle, proto_bundle)


PRISM_STAGE2 = PrismStage2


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
            "prism_flow_hidden_dim": 16,
            "prism_flow_time_dim": 8,
            "prism_flow_num_layers": 2,
            "prism_flow_dropout": 0.0,
            "prism_flow_match_weight": 0.005,
            "prism_flow_align_start_epoch": 1,
            "prism_proto_align_weight": 0.005,
            "prism_proto_score_weight": 0.01,
            "prism_detach_positive_target": True,
            "prism_detach_flow_condition": True,
            "prism_use_activity_cond": True,
            "prism_use_history_popularity_cond": True,
            "prism_proto_normalize": True,
            "prism_eval_item_chunk_size": 2,
        }
    )
    model = PrismStage2(config, FakeTrainData()).to(config["device"])
    model.set_epoch(1)
    users = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    neg_items = torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long)
    interaction = [users, pos_items, neg_items]
    bundle = model._forward_bundle()
    losses = model.calculate_loss(interaction)
    point_scores = model.predict([users, pos_items])
    full_scores = model.full_sort_predict([users])

    assert bundle["user_final"].shape == (4, 192)
    assert bundle["item_final"].shape == (5, 192)
    assert bundle["user_pop"].shape == (4, 192)
    assert bundle["item_pop"].shape == (5, 192)
    assert len(losses) == 4 and all(loss.dim() == 0 and torch.isfinite(loss) for loss in losses)
    assert point_scores.shape == (3,) and torch.isfinite(point_scores).all()
    assert full_scores.shape == (3, 5) and torch.isfinite(full_scores).all()
    assert model.user_history_adj.layout == torch.sparse_coo
    model.eval()
    _ = model.full_sort_predict([users])
    assert model._eval_target_cache is not None
    model.clear_eval_target_cache()
    assert model._eval_target_cache is None
    print("prism_stage2 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
