# coding: utf-8
import os
import sys
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from losses.flow_matching import flow_matching_loss
from losses.prototype_align import prototype_align_loss
from losses.prototype_diversity import slot_diversity_loss, slot_offdiag_similarity
from models.niche_slots import NicheSlotRouter, NicheTargetBuilder
from models.prism_stage1 import _scalar
from models.prism_stage2 import PrismStage2, _as_bool


class PrismStage3(PrismStage2):
    """Clean PRISM Stage 3: multi-slot niche positive prototype flow."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage3_config", config)
        super().__init__(config, dataset)

        self.niche_num_slots = int(_scalar(config["prism_niche_num_slots"], 4))
        self.niche_gate_hidden_dim = int(_scalar(config["prism_niche_gate_hidden_dim"], 128))
        self.niche_gate_dropout = float(_scalar(config["prism_niche_gate_dropout"], 0.0))
        self.niche_gate_activation = str(_scalar(config["prism_niche_gate_activation"], "softmax")).lower()
        self.niche_gate_temperature = float(_scalar(config["prism_niche_gate_temperature"], 0.5))
        self.slot_assign_temperature = float(_scalar(config["prism_slot_assign_temperature"], 0.2))
        self.slot_target_eps = float(_scalar(config["prism_slot_target_eps"], 1.0e-8))
        self.detach_slot_target = _as_bool(config["prism_detach_slot_target"], True)
        self.slot_flow_weight = float(_scalar(config["prism_slot_flow_weight"], 0.005))
        self.slot_align_weight = float(_scalar(config["prism_slot_align_weight"], 0.005))
        self.slot_div_weight = float(_scalar(config["prism_slot_div_weight"], 0.001))
        self.slot_div_margin = float(_scalar(config["prism_slot_div_margin"], 0.3))
        self.slot_target_max_history_len = max(1, int(_scalar(config["prism_slot_target_max_history_len"], 100)))

        if self.niche_num_slots < 1:
            raise ValueError(f"prism_niche_num_slots must be positive, got {self.niche_num_slots}")

        flow_dim = 3 * self.dim_latent
        self.loss_log_names = ["rank", "ib", "flow_match", "proto_align", "slot_div"]
        self.niche_slot_router = NicheSlotRouter(
            embedding_dim=flow_dim,
            num_slots=self.niche_num_slots,
            hidden_dim=self.niche_gate_hidden_dim,
            dropout=self.niche_gate_dropout,
            activation=self.niche_gate_activation,
            temperature=self.niche_gate_temperature,
        )
        self.niche_target_builder = NicheTargetBuilder(
            assign_temperature=self.slot_assign_temperature,
            eps=self.slot_target_eps,
            detach_target=self.detach_slot_target,
        )
        self._build_slot_history_buffers()

        self.last_niche_gate_entropy = None
        self.last_niche_gate_max = None
        self.last_avg_active_slots = None
        self.last_slot_flow_loss = None
        self.last_slot_align_loss = None
        self.last_slot_div_loss = None
        self.last_slot_sim_offdiag = None
        self.last_empty_slot_ratio = None
        self._log_prism_stage3_startup()

    def _build_slot_history_buffers(self) -> None:
        max_len = self.slot_target_max_history_len
        hist_pad_np = np.zeros((self.num_user, max_len), dtype=np.int64)
        hist_mask_np = np.zeros((self.num_user, max_len), dtype=np.bool_)
        crow = self.history_crow_indices.detach().cpu().numpy()
        cols = self.history_col_indices.detach().cpu().numpy()
        for user_idx in range(self.num_user):
            start = int(crow[user_idx])
            end = int(crow[user_idx + 1])
            user_items = cols[start : min(end, start + max_len)]
            length = int(user_items.shape[0])
            if length > 0:
                hist_pad_np[user_idx, :length] = user_items
                hist_mask_np[user_idx, :length] = True

        self.register_buffer("hist_pad", torch.from_numpy(hist_pad_np).to(self.device))
        self.register_buffer("hist_mask", torch.from_numpy(hist_mask_np).to(self.device))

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
        slot_logits, niche_gate, user_niche_slots = self.niche_slot_router(
            user_base=user_base,
            user_niche=user_niche,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        slot_embedding = self.niche_slot_router.slot_embedding_weight
        target_niche_slots, slot_mass, empty_slot_ratio = self.niche_target_builder(
            users=users,
            item_niche=bundle["item_niche"],
            slot_embedding=slot_embedding,
            target_pos_niche=target_niche,
            hist_pad=self.hist_pad,
            hist_mask=self.hist_mask,
        )
        z_niche_slots = self.flow_niche.generate(
            stream_user=user_niche_slots,
            user_base=user_base,
            history_context=target_niche_slots,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            slot_embedding=slot_embedding,
        )
        z_niche_mix = (niche_gate.unsqueeze(-1) * z_niche_slots).sum(dim=1)

        with torch.no_grad():
            gate = niche_gate.detach()
            entropy = -(gate * gate.clamp_min(1e-12).log()).sum(dim=-1).mean()
            self.last_z_pos_pop_norm = float(z_pop.norm(dim=-1).mean().detach().cpu())
            self.last_z_pos_niche_norm = float(z_niche_mix.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_pop_norm = float(target_pop.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_niche_norm = float(target_niche.norm(dim=-1).mean().detach().cpu())
            self.last_niche_gate_entropy = float(entropy.cpu())
            self.last_niche_gate_max = float(gate.max(dim=-1).values.mean().cpu())
            self.last_avg_active_slots = float((gate > 0.1).to(dtype=torch.float32).sum(dim=-1).mean().cpu())
            self.last_slot_sim_offdiag = float(slot_offdiag_similarity(z_niche_slots).detach().cpu())
            self.last_empty_slot_ratio = float(empty_slot_ratio.detach().cpu())

        return {
            "z_pop": z_pop,
            "z_niche": z_niche_mix,
            "z_niche_mix": z_niche_mix,
            "z_niche_slots": z_niche_slots,
            "target_pop": target_pop,
            "target_niche": target_niche,
            "target_niche_slots": target_niche_slots,
            "user_pop": user_pop,
            "user_niche": user_niche,
            "user_niche_slots": user_niche_slots,
            "user_base": user_base,
            "user_activity": user_activity,
            "user_history_popularity": user_history_popularity,
            "slot_logits": slot_logits,
            "niche_gate": niche_gate,
            "slot_embedding": slot_embedding,
            "slot_mass": slot_mass,
            "empty_slot_ratio": empty_slot_ratio,
        }

    def _compute_flow_losses(self, users: torch.Tensor, proto_bundle: Dict[str, torch.Tensor]):
        x0_pop = proto_bundle["user_pop"].detach()
        x1_pop = proto_bundle["target_pop"].detach()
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
        flow_pop = flow_matching_loss(v_pred_pop, v_target_pop)
        align_pop = prototype_align_loss(proto_bundle["z_pop"], proto_bundle["target_pop"].detach())

        x0_niche = proto_bundle["user_niche_slots"].detach()
        x1_niche = proto_bundle["target_niche_slots"].detach()
        batch_size, num_slots, dim = x0_niche.shape
        t_niche = torch.rand(batch_size, num_slots, 1, device=self.device, dtype=x0_niche.dtype)
        zt_niche = (1.0 - t_niche) * x0_niche + t_niche * x1_niche
        v_target_niche = x1_niche - x0_niche
        v_pred_niche, _ = self.flow_niche(
            stream_user=zt_niche,
            t=t_niche,
            user_base=proto_bundle["user_base"],
            history_context=x1_niche,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
            slot_embedding=proto_bundle["slot_embedding"],
        )
        slot_flow_raw = flow_matching_loss(
            v_pred_niche.reshape(batch_size * num_slots, dim),
            v_target_niche.reshape(batch_size * num_slots, dim),
            reduction="none",
        ).view(batch_size, num_slots)
        slot_flow = (proto_bundle["niche_gate"].detach() * slot_flow_raw).sum(dim=-1).mean()

        slot_align_raw = 1.0 - F.cosine_similarity(
            proto_bundle["z_niche_slots"],
            proto_bundle["target_niche_slots"].detach(),
            dim=-1,
        )
        slot_align = (proto_bundle["niche_gate"].detach() * slot_align_raw).sum(dim=-1).mean()
        slot_div = slot_diversity_loss(proto_bundle["z_niche_slots"], margin=self.slot_div_margin)
        return flow_pop, slot_flow, align_pop, slot_align, slot_div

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
        flow_pop, slot_flow, align_pop, slot_align, slot_div = self._compute_flow_losses(users, proto_bundle)
        flow_match = flow_pop + slot_flow
        proto_align = align_pop + slot_align
        flow_match_weighted = self.flow_match_weight * flow_pop + self.slot_flow_weight * slot_flow
        proto_align_weighted = (
            self.proto_align_weight * align_pop + self.slot_align_weight * slot_align
            if self.current_epoch >= self.flow_align_start_epoch
            else proto_align * 0.0
        )
        slot_div_weighted = self.slot_div_weight * slot_div
        with torch.no_grad():
            proto_pos_score = pos_scores - torch.sum(bundle["user_final"][users] * bundle["item_final"][pos_items], dim=-1)
            proto_neg_score = neg_scores - torch.sum(bundle["user_final"][users] * bundle["item_final"][neg_items], dim=-1)
            self.last_proto_score_mean = float(
                torch.cat([proto_pos_score, proto_neg_score], dim=0).mean().detach().cpu()
            )
            self.last_flow_match = float(flow_match.detach().cpu())
            self.last_proto_align = float(proto_align.detach().cpu())
            self.last_slot_flow_loss = float(slot_flow.detach().cpu())
            self.last_slot_align_loss = float(slot_align.detach().cpu())
            self.last_slot_div_loss = float(slot_div.detach().cpu())
        return rank_loss, ib_loss_weighted, flow_match_weighted, proto_align_weighted, slot_div_weighted

    # def post_epoch_processing(self):
    #     if self.last_flow_match is None:
    #         return None
    #     return (
    #         "[PRISM_STAGE3] "
    #         f"flow_match={self.last_flow_match:.6f}, "
    #         f"proto_align={self.last_proto_align:.6f}, "
    #         f"z_pos_pop_norm={self.last_z_pos_pop_norm:.6f}, "
    #         f"z_pos_niche_norm={self.last_z_pos_niche_norm:.6f}, "
    #         f"target_pos_pop_norm={self.last_target_pos_pop_norm:.6f}, "
    #         f"target_pos_niche_norm={self.last_target_pos_niche_norm:.6f}, "
    #         f"proto_score_mean={self.last_proto_score_mean:.6f}, "
    #         f"niche_gate_entropy={self.last_niche_gate_entropy:.6f}, "
    #         f"niche_gate_max={self.last_niche_gate_max:.6f}, "
    #         f"avg_active_slots={self.last_avg_active_slots:.6f}, "
    #         f"slot_flow_loss={self.last_slot_flow_loss:.6f}, "
    #         f"slot_align_loss={self.last_slot_align_loss:.6f}, "
    #         f"slot_div_loss={self.last_slot_div_loss:.6f}, "
    #         f"slot_sim_offdiag={self.last_slot_sim_offdiag:.6f}, "
    #         f"empty_slot_ratio={self.last_empty_slot_ratio:.6f}"
    #     )

    def _log_prism_stage3_startup(self):
        print("[PRISM_STAGE3] Stage 3 multi-slot niche prototype enabled")
        print(
            "[PRISM_STAGE3] "
            f"niche_num_slots={self.niche_num_slots}, "
            f"niche_gate_activation={self.niche_gate_activation}, "
            f"niche_gate_temperature={self.niche_gate_temperature}, "
            f"slot_assign_temperature={self.slot_assign_temperature}, "
            f"slot_div_weight={self.slot_div_weight}, "
            f"slot_div_margin={self.slot_div_margin}, "
            f"slot_target_max_history_len={self.slot_target_max_history_len}, "
            f"eval_item_chunk_size={self.eval_item_chunk_size}"
        )


PRISM_STAGE3 = PrismStage3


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
            "prism_niche_num_slots": 4,
            "prism_niche_gate_hidden_dim": 16,
            "prism_niche_gate_dropout": 0.0,
            "prism_niche_gate_activation": "softmax",
            "prism_niche_gate_temperature": 0.5,
            "prism_slot_assign_temperature": 0.2,
            "prism_slot_target_eps": 1.0e-8,
            "prism_detach_slot_target": True,
            "prism_slot_flow_weight": 0.005,
            "prism_slot_align_weight": 0.005,
            "prism_slot_div_weight": 0.001,
            "prism_slot_div_margin": 0.3,
            "prism_slot_target_max_history_len": 3,
        }
    )
    model = PrismStage3(config, FakeTrainData()).to(config["device"])
    model.set_epoch(1)
    users = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    neg_items = torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long)
    interaction = [users, pos_items, neg_items]
    bundle = model._forward_bundle()
    proto_bundle = model._generate_positive_prototypes(users, bundle, use_eval_cache=False)
    losses = model.calculate_loss(interaction)
    point_scores = model.predict([users, pos_items])
    full_scores = model.full_sort_predict([users])

    assert bundle["user_final"].shape == (4, 192)
    assert bundle["item_final"].shape == (5, 192)
    assert bundle["user_pop"].shape == (4, 192)
    assert bundle["item_pop"].shape == (5, 192)
    assert proto_bundle["z_niche_slots"].shape == (3, 4, 192)
    assert proto_bundle["niche_gate"].shape == (3, 4)
    assert torch.allclose(
        proto_bundle["niche_gate"].sum(dim=-1),
        torch.ones(3, device=config["device"]),
        atol=1e-5,
    )
    assert proto_bundle["target_niche_slots"].shape == (3, 4, 192)
    fallback = proto_bundle["target_niche"].unsqueeze(1).expand_as(proto_bundle["target_niche_slots"])
    assert not torch.allclose(proto_bundle["target_niche_slots"], fallback)
    assert len(losses) == 5 and all(loss.dim() == 0 and torch.isfinite(loss) for loss in losses)
    assert point_scores.shape == (3,) and torch.isfinite(point_scores).all()
    assert full_scores.shape == (3, 5) and torch.isfinite(full_scores).all()
    assert model.hist_pad.shape == (4, 3)
    assert model.hist_mask.shape == (4, 3)
    assert model.user_history_adj.layout == torch.sparse_coo
    model.eval()
    _ = model.full_sort_predict([users])
    assert model._eval_target_cache is not None
    model.clear_eval_target_cache()
    assert model._eval_target_cache is None
    print("prism_stage3 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
