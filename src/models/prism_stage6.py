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

from losses.prototype_align import prototype_align_loss
from losses.prototype_diversity import slot_diversity_loss, slot_offdiag_similarity
from models.prism_stage1 import _scalar
from models.prism_stage2 import _as_bool
from models.prism_stage5 import PrismStage5


def _cfg(config, key: str, default=None):
    try:
        value = config[key]
    except KeyError:
        value = None
    return _scalar(value, default)


class PrismStage6(PrismStage5):
    """Clean PRISM Stage 6: norm-control RF and noisy target denoising."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage6_config", config)
        super().__init__(config, dataset)

        self.rf_norm_control = _as_bool(_cfg(config, "prism_rf_norm_control", True), True)
        self.flow_loss_type = str(_cfg(config, "prism_flow_loss_type", "cosine")).lower()
        if self.flow_loss_type not in {"cosine", "mse", "mse_cosine"}:
            raise ValueError(f"Unknown prism_flow_loss_type: {self.flow_loss_type}")
        self.velocity_clamp = float(_cfg(config, "prism_velocity_clamp", 5.0))
        self.enable_target_denoising = _as_bool(_cfg(config, "prism_enable_target_denoising", True), True)
        self.target_noise_std = float(_cfg(config, "prism_target_noise_std", 0.03))
        self.target_denoise_weight = float(_cfg(config, "prism_target_denoise_weight", 0.001))
        self.target_noise_start_epoch = int(_cfg(config, "prism_target_noise_start_epoch", 5))

        self.loss_log_names = list(self.loss_log_names) + ["target_denoise"]
        self._last_target_denoise_loss_tensor = None
        self._init_stage6_diagnostics()
        self._log_prism_stage6_startup()

    def _init_stage6_diagnostics(self) -> None:
        self.last_rf_x0_norm_mean = None
        self.last_rf_x1_norm_mean = None
        self.last_rf_z_norm_mean = None
        self.last_flow_cosine_loss = None
        self.last_target_noise_std = None
        self.last_target_denoise_loss = None
        self.last_cos_z_target_clean = None

    def _log_prism_stage6_startup(self) -> None:
        print("[PRISM_STAGE6] norm-control RF and noisy target denoising enabled")
        print(
            "[PRISM_STAGE6] "
            f"rf_norm_control={self.rf_norm_control}, "
            f"flow_loss_type={self.flow_loss_type}, "
            f"velocity_clamp={self.velocity_clamp}, "
            f"target_denoising={self.enable_target_denoising}, "
            f"target_noise_std={self.target_noise_std}, "
            f"target_denoise_weight={self.target_denoise_weight}, "
            f"target_noise_start_epoch={self.target_noise_start_epoch}"
        )

    def _rf_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) if self.rf_norm_control else x

    def _target_noise_active(self, use_eval_cache: bool) -> bool:
        return (
            self.training
            and not use_eval_cache
            and self.enable_target_denoising
            and self.current_epoch >= self.target_noise_start_epoch
            and self.target_noise_std > 0.0
        )

    def _target_condition(self, target_clean: torch.Tensor, active: bool) -> torch.Tensor:
        if not active:
            return target_clean
        noise = self.target_noise_std * torch.randn_like(target_clean)
        return F.normalize(target_clean + noise, dim=-1)

    def _flow_loss_each(self, pred_velocity: torch.Tensor, target_velocity: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.velocity_clamp > 0:
            pred_velocity = torch.clamp(pred_velocity, min=-self.velocity_clamp, max=self.velocity_clamp)
        pred_dir = F.normalize(pred_velocity, dim=-1)
        target_dir = F.normalize(target_velocity, dim=-1)
        cosine_loss = 1.0 - F.cosine_similarity(pred_dir, target_dir, dim=-1)
        mse_loss = F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)
        if self.flow_loss_type == "cosine":
            return cosine_loss, cosine_loss
        if self.flow_loss_type == "mse":
            return mse_loss, cosine_loss
        return mse_loss + cosine_loss, cosine_loss

    @staticmethod
    def _mean2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (a + b)

    def _denoise_metrics(
        self,
        z_pop: torch.Tensor,
        target_pop_clean: torch.Tensor,
        z_niche_slots: torch.Tensor,
        target_niche_slots_clean: torch.Tensor,
        niche_gate: torch.Tensor,
        denoise_active: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pop_cos = F.cosine_similarity(z_pop, target_pop_clean, dim=-1)
        slot_cos = F.cosine_similarity(z_niche_slots, target_niche_slots_clean, dim=-1)
        pop_loss = (1.0 - pop_cos).mean()
        niche_loss = (niche_gate.detach() * (1.0 - slot_cos)).sum(dim=-1).mean()
        denoise_metric = pop_loss + niche_loss
        cos_metric = self._mean2(pop_cos.mean(), (niche_gate.detach() * slot_cos).sum(dim=-1).mean())
        if not denoise_active:
            return z_pop.new_zeros(()), cos_metric
        return denoise_metric, cos_metric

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
        user_pop = self._rf_normalize(bundle["user_pop"][users])
        user_niche = bundle["user_niche"][users]
        target_pop_clean = self._rf_normalize(target_pop.detach())
        target_niche_clean = self._rf_normalize(target_niche.detach())
        denoise_active = self._target_noise_active(use_eval_cache)
        target_pop_condition = self._target_condition(target_pop_clean, denoise_active)

        eta_pop, dist_pop, pop_active = self._compute_pop_speed(
            user_pop,
            target_pop_clean,
            user_activity,
            user_history_popularity,
        )
        detach_velocity = self._detach_generate_velocity()
        z_pop, eta_pop = self.flow_pop.generate(
            stream_user=user_pop,
            user_base=user_base,
            history_context=target_pop_condition,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            speed=eta_pop,
            detach_velocity=detach_velocity,
            return_speed=True,
        )
        z_pop = self._rf_normalize(z_pop)

        slot_logits, niche_gate, user_niche_slots = self.niche_slot_router(
            user_base=user_base,
            user_niche=user_niche,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
        )
        user_niche_slots = self._rf_normalize(user_niche_slots)
        slot_embedding = self.niche_slot_router.slot_embedding_weight
        target_niche_slots, slot_mass, empty_slot_ratio = self.niche_target_builder(
            users=users,
            item_niche=bundle["item_niche"],
            slot_embedding=slot_embedding,
            target_pos_niche=target_niche_clean,
            hist_pad=self.hist_pad,
            hist_mask=self.hist_mask,
        )
        target_niche_slots_clean = self._rf_normalize(target_niche_slots.detach())
        target_niche_slots_condition = self._target_condition(target_niche_slots_clean, denoise_active)
        eta_niche_slots, dist_niche, niche_active = self._compute_niche_speed(
            user_niche_slots,
            target_niche_slots_clean,
            slot_embedding,
            niche_gate,
            slot_mass,
            user_activity,
            user_history_popularity,
        )
        z_niche_slots, eta_niche_slots = self.flow_niche.generate(
            stream_user=user_niche_slots,
            user_base=user_base,
            history_context=target_niche_slots_condition,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            slot_embedding=slot_embedding,
            speed=eta_niche_slots,
            detach_velocity=detach_velocity,
            return_speed=True,
        )
        z_niche_slots = self._rf_normalize(z_niche_slots)
        z_niche_mix = (niche_gate.unsqueeze(-1) * z_niche_slots).sum(dim=1)

        speed_anchor_loss, low_conf_speed_loss, confidence = self._speed_losses(
            eta_pop,
            eta_niche_slots,
            niche_gate,
            slot_mass,
            pop_active,
            niche_active,
        )
        self._last_speed_anchor_loss_tensor = speed_anchor_loss
        self._last_low_conf_speed_loss_tensor = low_conf_speed_loss
        self._update_speed_diagnostics(
            eta_pop,
            eta_niche_slots,
            dist_niche,
            niche_gate,
            slot_mass,
            confidence,
            speed_anchor_loss,
            low_conf_speed_loss,
        )

        denoise_loss, cos_z_clean = self._denoise_metrics(
            z_pop,
            target_pop_clean,
            z_niche_slots,
            target_niche_slots_clean,
            niche_gate,
            denoise_active,
        )
        self._last_target_denoise_loss_tensor = denoise_loss

        with torch.no_grad():
            gate = niche_gate.detach()
            entropy = -(gate * gate.clamp_min(1e-12).log()).sum(dim=-1).mean()
            self.last_z_pos_pop_norm = float(z_pop.norm(dim=-1).mean().detach().cpu())
            self.last_z_pos_niche_norm = float(z_niche_mix.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_pop_norm = float(target_pop_clean.norm(dim=-1).mean().detach().cpu())
            self.last_target_pos_niche_norm = float(target_niche_clean.norm(dim=-1).mean().detach().cpu())
            self.last_niche_gate_entropy = float(entropy.cpu())
            self.last_niche_gate_max = float(gate.max(dim=-1).values.mean().cpu())
            self.last_avg_active_slots = float((gate > 0.1).to(dtype=torch.float32).sum(dim=-1).mean().cpu())
            self.last_slot_sim_offdiag = float(slot_offdiag_similarity(z_niche_slots).detach().cpu())
            self.last_empty_slot_ratio = float(empty_slot_ratio.detach().cpu())
            self.last_rf_x0_norm_mean = float(
                self._mean2(user_pop.norm(dim=-1).mean(), user_niche_slots.norm(dim=-1).mean()).detach().cpu()
            )
            self.last_rf_x1_norm_mean = float(
                self._mean2(
                    target_pop_clean.norm(dim=-1).mean(),
                    target_niche_slots_clean.norm(dim=-1).mean(),
                ).detach().cpu()
            )
            self.last_rf_z_norm_mean = float(
                self._mean2(z_pop.norm(dim=-1).mean(), z_niche_slots.norm(dim=-1).mean()).detach().cpu()
            )
            self.last_target_noise_std = float(self.target_noise_std if denoise_active else 0.0)
            self.last_target_denoise_loss = float(denoise_loss.detach().cpu())
            self.last_cos_z_target_clean = float(cos_z_clean.detach().cpu())

        return {
            "z_pop": z_pop,
            "z_niche": z_niche_mix,
            "z_niche_mix": z_niche_mix,
            "z_niche_slots": z_niche_slots,
            "target_pop": target_pop_clean,
            "target_niche": target_niche_clean,
            "target_niche_slots": target_niche_slots_clean,
            "target_pop_condition": target_pop_condition,
            "target_niche_slots_condition": target_niche_slots_condition,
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
            "eta_pop": eta_pop,
            "eta_niche_slots": eta_niche_slots,
            "dist_pop": dist_pop,
            "dist_niche": dist_niche,
            "speed_confidence": confidence,
            "speed_pop_active": pop_active,
            "speed_niche_active": niche_active,
        }

    def _compute_flow_losses(self, users: torch.Tensor, proto_bundle: Dict[str, torch.Tensor]):
        x0_pop = self._rf_normalize(proto_bundle["user_pop"]).detach()
        x1_pop = self._rf_normalize(proto_bundle["target_pop"]).detach()
        t_pop = torch.rand(users.numel(), 1, device=self.device, dtype=x0_pop.dtype)
        zt_pop = (1.0 - t_pop) * x0_pop + t_pop * x1_pop
        v_target_pop = F.normalize(x1_pop - x0_pop, dim=-1)
        v_pred_pop, _ = self.flow_pop(
            stream_user=zt_pop,
            t=t_pop,
            user_base=proto_bundle["user_base"],
            history_context=x1_pop,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
        )
        flow_pop_each, cosine_pop_each = self._flow_loss_each(v_pred_pop, v_target_pop)
        flow_pop = flow_pop_each.mean()
        align_pop = prototype_align_loss(proto_bundle["z_pop"], proto_bundle["target_pop"].detach())

        x0_niche = self._rf_normalize(proto_bundle["user_niche_slots"]).detach()
        x1_niche = self._rf_normalize(proto_bundle["target_niche_slots"]).detach()
        batch_size, num_slots, dim = x0_niche.shape
        t_niche = torch.rand(batch_size, num_slots, 1, device=self.device, dtype=x0_niche.dtype)
        zt_niche = (1.0 - t_niche) * x0_niche + t_niche * x1_niche
        v_target_niche = F.normalize(x1_niche - x0_niche, dim=-1)
        v_pred_niche, _ = self.flow_niche(
            stream_user=zt_niche,
            t=t_niche,
            user_base=proto_bundle["user_base"],
            history_context=x1_niche,
            user_activity=proto_bundle["user_activity"],
            user_history_popularity=proto_bundle["user_history_popularity"],
            slot_embedding=proto_bundle["slot_embedding"],
        )
        slot_flow_flat, slot_cosine_flat = self._flow_loss_each(
            v_pred_niche.reshape(batch_size * num_slots, dim),
            v_target_niche.reshape(batch_size * num_slots, dim),
        )
        slot_flow_raw = slot_flow_flat.view(batch_size, num_slots)
        slot_cosine_raw = slot_cosine_flat.view(batch_size, num_slots)
        gate = proto_bundle["niche_gate"].detach()
        slot_flow = (gate * slot_flow_raw).sum(dim=-1).mean()

        slot_align_raw = 1.0 - F.cosine_similarity(
            proto_bundle["z_niche_slots"],
            proto_bundle["target_niche_slots"].detach(),
            dim=-1,
        )
        slot_align = (gate * slot_align_raw).sum(dim=-1).mean()
        slot_div = slot_diversity_loss(proto_bundle["z_niche_slots"], margin=self.slot_div_margin)

        with torch.no_grad():
            flow_cosine = cosine_pop_each.mean() + (gate * slot_cosine_raw).sum(dim=-1).mean()
            self.last_flow_cosine_loss = float(flow_cosine.detach().cpu())
        return flow_pop, slot_flow, align_pop, slot_align, slot_div

    def calculate_loss(self, interaction):
        base_losses = super().calculate_loss(interaction)
        if isinstance(base_losses, tuple):
            ref_loss = base_losses[0]
            total_loss = sum(base_losses)
        else:
            ref_loss = base_losses
            total_loss = base_losses

        if self._last_target_denoise_loss_tensor is None:
            target_denoise = ref_loss.new_zeros(())
        else:
            target_denoise = self.target_denoise_weight * self._last_target_denoise_loss_tensor
        return total_loss + target_denoise

    # def post_epoch_processing(self):
    #     base_info = super().post_epoch_processing()
    #     if self.last_rf_x0_norm_mean is None:
    #         return base_info
    #     stage6_info = (
    #         "[PRISM_STAGE6] "
    #         f"rf_x0_norm_mean={self.last_rf_x0_norm_mean:.6f}, "
    #         f"rf_x1_norm_mean={self.last_rf_x1_norm_mean:.6f}, "
    #         f"rf_z_norm_mean={self.last_rf_z_norm_mean:.6f}, "
    #         f"flow_cosine_loss={self.last_flow_cosine_loss:.6f}, "
    #         f"target_noise_std={self.last_target_noise_std:.6f}, "
    #         f"target_denoise_loss={self.last_target_denoise_loss:.6f}, "
    #         f"cos_z_target_clean={self.last_cos_z_target_clean:.6f}"
    #     )
    #     return stage6_info if base_info is None else base_info + "\n" + stage6_info


PRISM_STAGE6 = PrismStage6


def _base_fake_config(flow_loss_type: str = "cosine"):
    return {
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
        "prism_enable_speed_control": True,
        "prism_speed_learnable": True,
        "prism_learn_pop_speed": True,
        "prism_learn_niche_speed": True,
        "prism_pop_speed_min": 0.2,
        "prism_pop_speed_max": 1.0,
        "prism_niche_speed_min": 0.05,
        "prism_niche_speed_max": 1.0,
        "prism_pop_speed_prior": 0.9,
        "prism_niche_speed_prior": 0.7,
        "prism_pop_fixed_speed": 1.0,
        "prism_niche_fixed_speed": 1.0,
        "prism_speed_hidden_dim": 16,
        "prism_speed_dropout": 0.0,
        "prism_speed_anchor_weight": 0.0005,
        "prism_niche_low_conf_speed_weight": 0.0005,
        "prism_speed_start_epoch": 2,
        "prism_niche_speed_start_epoch": 3,
        "prism_speed_detach_velocity": True,
        "prism_speed_joint_start_epoch": 999999,
        "prism_pop_speed_freeze_if_stable": True,
        "prism_pop_speed_stability_threshold": 0.02,
        "prism_pop_speed_stability_patience": 3,
        "prism_rf_norm_control": True,
        "prism_flow_loss_type": flow_loss_type,
        "prism_velocity_clamp": 5.0,
        "prism_enable_target_denoising": True,
        "prism_target_noise_std": 0.03,
        "prism_target_denoise_weight": 0.001,
        "prism_target_noise_start_epoch": 2,
    }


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

    for flow_loss_type in ("cosine", "mse", "mse_cosine"):
        config = FakeConfig(_base_fake_config(flow_loss_type))
        model = PrismStage6(config, FakeTrainData()).to(config["device"])
        users = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
        pos_items = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
        neg_items = torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long)
        interaction = [users, pos_items, neg_items]

        model.set_epoch(0)
        loss = model.calculate_loss(interaction)
        assert loss.dim() == 0 and torch.isfinite(loss)
        assert model._last_target_denoise_loss_tensor is not None
        assert torch.allclose(
            model._last_target_denoise_loss_tensor,
            torch.zeros_like(model._last_target_denoise_loss_tensor),
        )

        model.set_epoch(2)
        loss = model.calculate_loss(interaction)
        point_scores = model.predict([users, pos_items])
        full_scores = model.full_sort_predict([users])
        assert loss.dim() == 0 and torch.isfinite(loss)
        assert torch.isfinite(point_scores).all() and point_scores.shape == (3,)
        assert torch.isfinite(full_scores).all() and full_scores.shape == (3, 5)
        assert abs(model.last_rf_x0_norm_mean - 1.0) < 1e-4
        assert abs(model.last_rf_x1_norm_mean - 1.0) < 1e-4
        assert abs(model.last_rf_z_norm_mean - 1.0) < 1e-4
        assert model.last_target_denoise_loss >= 0.0
        assert model.last_flow_cosine_loss >= 0.0
    print("prism_stage6 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
