# coding: utf-8
import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from models.prism_stage1 import _scalar
from models.prism_stage2 import _as_bool
from models.prism_stage3 import PrismStage3


def _cfg_alias(config, stage4_key: str, default=None):
    try:
        value = config[stage4_key]
    except KeyError:
        value = None
    if value is None and "stage4" in stage4_key:
        try:
            value = config[stage4_key.replace("stage4", "stage5")]
        except KeyError:
            value = None
    return _scalar(value, default)


class PrismStage4(PrismStage3):
    """Clean PRISM Stage 4: prototype-supported adaptive pairwise loss."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage4_config", config)
        super().__init__(config, dataset)

        self.enable_stage4_loss = _as_bool(
            _cfg_alias(config, "prism_enable_stage4_loss", True),
            True,
        )
        loss_type = _scalar(config["prism_loss_type"], None)
        if loss_type is None:
            loss_type = _scalar(config["fitmm_loss_type"], "pairwise_bce")
        self.prism_loss_type = str(loss_type or "pairwise_bce").lower()
        if self.prism_loss_type not in {"pairwise_bce", "bpr"}:
            raise ValueError(f"Unknown prism_loss_type: {self.prism_loss_type}")

        self.stage4_mode = str(_cfg_alias(config, "prism_stage4_mode", "proto_scope_margin")).lower()
        if self.stage4_mode != "proto_scope_margin":
            raise ValueError(f"PRISM_STAGE4 only supports proto_scope_margin, got {self.stage4_mode}")

        self.stage4_start_epoch = int(_cfg_alias(config, "prism_stage4_start_epoch", 10))
        self.stage4_metric_only_epochs = int(_cfg_alias(config, "prism_stage4_metric_only_epochs", 5))
        self.stage4_support_threshold = float(_cfg_alias(config, "prism_stage4_support_threshold", 0.3))
        self.stage4_tau_support = max(1e-6, float(_cfg_alias(config, "prism_stage4_tau_support", 0.1)))
        self.stage4_tau_hard = max(1e-6, float(_cfg_alias(config, "prism_stage4_tau_hard", 0.1)))
        self.stage4_hard_margin = float(_cfg_alias(config, "prism_stage4_hard_margin", 0.0))
        self.stage4_enable_weight = _as_bool(_cfg_alias(config, "prism_stage4_enable_weight", True), True)
        self.stage4_enable_margin = _as_bool(_cfg_alias(config, "prism_stage4_enable_margin", True), True)
        self.stage4_margin_max = float(_cfg_alias(config, "prism_stage4_margin_max", 0.05))
        self.stage4_weight_alpha = float(_cfg_alias(config, "prism_stage4_weight_alpha", 0.2))
        self.stage4_weight_max = float(_cfg_alias(config, "prism_stage4_weight_max", 1.5))
        self.stage4_pop_alpha = float(_cfg_alias(config, "prism_stage4_pop_alpha", 0.2))
        self.stage4_detach_support = _as_bool(_cfg_alias(config, "prism_stage4_detach_support", True), True)
        self.stage4_detach_risk = _as_bool(_cfg_alias(config, "prism_stage4_detach_risk", True), True)
        self.stage4_use_soft_negative_label = _as_bool(
            _cfg_alias(config, "prism_stage4_use_soft_negative_label", False),
            False,
        )
        self.stage4_soft_negative_max = float(_cfg_alias(config, "prism_stage4_soft_negative_max", 0.1))

        self.last_stage4_support_pos_mean = None
        self.last_stage4_support_neg_mean = None
        self.last_stage4_support_gap = None
        self.last_stage4_risk_mean = None
        self.last_stage4_risk_max = None
        self.last_stage4_margin_mean = None
        self.last_stage4_weight_mean = None
        self.last_stage4_hard_negative_ratio = None
        self.last_stage4_protected_negative_ratio = None
        self._log_prism_stage4_startup()

    def _log_prism_stage4_startup(self) -> None:
        print("[PRISM_STAGE4] prototype-supported adaptive pairwise loss enabled")
        print(
            "[PRISM_STAGE4] "
            f"loss_type={self.prism_loss_type}, "
            f"mode={self.stage4_mode}, "
            f"start_epoch={self.stage4_start_epoch}, "
            f"metric_only_epochs={self.stage4_metric_only_epochs}, "
            f"support_threshold={self.stage4_support_threshold}, "
            f"margin_max={self.stage4_margin_max}, "
            f"weight_alpha={self.stage4_weight_alpha}, "
            f"weight_max={self.stage4_weight_max}, "
            f"pop_alpha={self.stage4_pop_alpha}"
        )

    def _base_rank_loss_from_scores(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
        if self.prism_loss_type == "bpr":
            return F.softplus(neg_scores - pos_scores).mean()
        logits = torch.cat([pos_scores, neg_scores], dim=0)
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)], dim=0)
        return F.binary_cross_entropy_with_logits(logits, labels)

    def _stage4_support(
        self,
        items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        support_pop = F.cosine_similarity(proto_bundle["z_pop"], bundle["item_pop"][items], dim=-1)
        support_niche = F.cosine_similarity(proto_bundle["z_niche"], bundle["item_niche"][items], dim=-1)
        support = 0.5 * support_pop + 0.5 * support_niche
        if self.stage4_detach_support:
            support = support.detach()
        return support

    def _stage4_risk_terms(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        support_neg: torch.Tensor,
        neg_items: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_for_risk = pos_scores.detach() if self.stage4_detach_risk else pos_scores
        neg_for_risk = neg_scores.detach() if self.stage4_detach_risk else neg_scores
        support_for_risk = support_neg.detach() if self.stage4_detach_support else support_neg

        hardness = torch.sigmoid((neg_for_risk - pos_for_risk + self.stage4_hard_margin) / self.stage4_tau_hard)
        out_scope = torch.sigmoid((self.stage4_support_threshold - support_for_risk) / self.stage4_tau_support)
        if hasattr(self, "item_popularity_prior"):
            rho_neg = self.item_popularity_prior[neg_items].to(device=neg_scores.device, dtype=neg_scores.dtype).view(-1)
            pop_factor = 1.0 + self.stage4_pop_alpha * rho_neg.detach()
        else:
            pop_factor = neg_scores.new_ones(neg_scores.shape)
        risk = torch.clamp(hardness * out_scope * pop_factor, min=0.0, max=1.0)
        if self.stage4_detach_risk:
            risk = risk.detach()

        adaptive_margin = self.stage4_margin_max * risk if self.stage4_enable_margin else torch.zeros_like(risk)
        pair_weight = 1.0 + self.stage4_weight_alpha * risk if self.stage4_enable_weight else torch.ones_like(risk)
        pair_weight = torch.clamp(pair_weight, max=self.stage4_weight_max)
        return risk, adaptive_margin, pair_weight

    def _stage4_is_active(self) -> bool:
        if not self.enable_stage4_loss:
            return False
        return self.current_epoch >= self.stage4_start_epoch + self.stage4_metric_only_epochs

    def _stage4_rank_loss(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        proto_bundle: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        base_loss = self._base_rank_loss_from_scores(pos_scores, neg_scores)
        support_pos = self._stage4_support(pos_items, bundle, proto_bundle)
        support_neg = self._stage4_support(neg_items, bundle, proto_bundle)
        risk, adaptive_margin, pair_weight = self._stage4_risk_terms(pos_scores, neg_scores, support_neg, neg_items)

        with torch.no_grad():
            support_pos_mean = support_pos.detach().mean()
            support_neg_mean = support_neg.detach().mean()
            self.last_stage4_support_pos_mean = float(support_pos_mean.cpu())
            self.last_stage4_support_neg_mean = float(support_neg_mean.cpu())
            self.last_stage4_support_gap = float((support_pos_mean - support_neg_mean).cpu())
            self.last_stage4_risk_mean = float(risk.detach().mean().cpu())
            self.last_stage4_risk_max = float(risk.detach().max().cpu())
            self.last_stage4_margin_mean = float(adaptive_margin.detach().mean().cpu())
            self.last_stage4_weight_mean = float(pair_weight.detach().mean().cpu())
            self.last_stage4_hard_negative_ratio = float(
                (neg_scores.detach() > pos_scores.detach() - self.stage4_hard_margin)
                .to(dtype=torch.float32)
                .mean()
                .cpu()
            )
            self.last_stage4_protected_negative_ratio = float(
                (support_neg.detach() > self.stage4_support_threshold).to(dtype=torch.float32).mean().cpu()
            )

        if not self._stage4_is_active():
            return base_loss

        if self.prism_loss_type == "bpr":
            return (pair_weight * F.softplus(neg_scores - pos_scores + adaptive_margin)).mean()

        pos_loss = F.binary_cross_entropy_with_logits(
            pos_scores,
            torch.ones_like(pos_scores),
            reduction="none",
        )
        if self.stage4_use_soft_negative_label:
            neg_label = self.stage4_soft_negative_max * support_neg.detach().clamp(0.0, 1.0)
        else:
            neg_label = torch.zeros_like(neg_scores)
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_scores + adaptive_margin,
            neg_label,
            reduction="none",
        )
        return (pos_loss + pair_weight * neg_loss).mean()

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        bundle = self._forward_bundle()
        proto_bundle = self._generate_positive_prototypes(users, bundle, use_eval_cache=False)
        pos_scores = self._score_pair_values(users, pos_items, bundle, proto_bundle)
        neg_scores = self._score_pair_values(users, neg_items, bundle, proto_bundle)

        rank_loss = self._stage4_rank_loss(pos_scores, neg_scores, pos_items, neg_items, bundle, proto_bundle)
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
    #     base_info = super().post_epoch_processing()
    #     if self.last_stage4_support_pos_mean is None:
    #         return base_info
    #     stage4_info = (
    #         "[PRISM_STAGE4] "
    #         f"stage4_support_pos_mean={self.last_stage4_support_pos_mean:.6f}, "
    #         f"stage4_support_neg_mean={self.last_stage4_support_neg_mean:.6f}, "
    #         f"stage4_support_gap={self.last_stage4_support_gap:.6f}, "
    #         f"stage4_risk_mean={self.last_stage4_risk_mean:.6f}, "
    #         f"stage4_risk_max={self.last_stage4_risk_max:.6f}, "
    #         f"stage4_margin_mean={self.last_stage4_margin_mean:.6f}, "
    #         f"stage4_weight_mean={self.last_stage4_weight_mean:.6f}, "
    #         f"stage4_hard_negative_ratio={self.last_stage4_hard_negative_ratio:.6f}, "
    #         f"stage4_protected_negative_ratio={self.last_stage4_protected_negative_ratio:.6f}"
    #     )
    #     if self.last_stage4_support_gap <= 0.0:
    #         stage4_info = (
    #             stage4_info
    #             + "\n[PRISM_STAGE4] support does not separate positives from negatives; "
    #             "disabling Stage4 margin is recommended"
    #         )
    #     return stage4_info if base_info is None else base_info + "\n" + stage4_info


PRISM_STAGE4 = PrismStage4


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
            "prism_loss_type": "pairwise_bce",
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
            "prism_enable_stage4_loss": True,
            "prism_stage4_mode": "proto_scope_margin",
            "prism_stage4_start_epoch": 2,
            "prism_stage4_metric_only_epochs": 1,
            "prism_stage4_support_threshold": 0.3,
            "prism_stage4_tau_support": 0.1,
            "prism_stage4_tau_hard": 0.1,
            "prism_stage4_hard_margin": 0.0,
            "prism_stage4_enable_weight": True,
            "prism_stage4_enable_margin": True,
            "prism_stage4_margin_max": 0.05,
            "prism_stage4_weight_alpha": 0.2,
            "prism_stage4_weight_max": 1.5,
            "prism_stage4_pop_alpha": 0.2,
            "prism_stage4_detach_support": True,
            "prism_stage4_detach_risk": True,
            "prism_stage4_use_soft_negative_label": False,
            "prism_stage4_soft_negative_max": 0.1,
        }
    )
    model = PrismStage4(config, FakeTrainData()).to(config["device"])
    users = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    neg_items = torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long)
    interaction = [users, pos_items, neg_items]

    bundle = model._forward_bundle()
    proto_bundle = model._generate_positive_prototypes(users, bundle, use_eval_cache=False)
    pos_scores = model._score_pair_values(users, pos_items, bundle, proto_bundle)
    neg_scores = model._score_pair_values(users, neg_items, bundle, proto_bundle)
    base_rank = model._base_rank_loss_from_scores(pos_scores, neg_scores)

    model.set_epoch(0)
    warmup_rank = model._stage4_rank_loss(pos_scores, neg_scores, pos_items, neg_items, bundle, proto_bundle)
    model.set_epoch(2)
    metric_only_rank = model._stage4_rank_loss(pos_scores, neg_scores, pos_items, neg_items, bundle, proto_bundle)
    assert torch.allclose(warmup_rank, base_rank, atol=1e-6)
    assert torch.allclose(metric_only_rank, base_rank, atol=1e-6)

    risk, margin, weight = model._stage4_risk_terms(
        torch.tensor([1.0, 1.0], device=config["device"]),
        torch.tensor([1.2, 1.2], device=config["device"]),
        torch.tensor([0.0, 0.9], device=config["device"]),
        torch.tensor([3, 4], device=config["device"], dtype=torch.long),
    )
    assert risk[0] > risk[1]
    assert margin[0] >= margin[1]
    assert weight[0] >= weight[1]

    model.set_epoch(3)
    losses = model.calculate_loss(interaction)
    point_scores = model.predict([users, pos_items])
    full_scores = model.full_sort_predict([users])
    assert len(losses) == 5 and all(loss.dim() == 0 and torch.isfinite(loss) for loss in losses)
    assert point_scores.shape == (3,) and torch.isfinite(point_scores).all()
    assert full_scores.shape == (3, 5) and torch.isfinite(full_scores).all()
    print("prism_stage4 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
