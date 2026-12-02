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

from losses.prototype_diversity import slot_offdiag_similarity
from models.flow_speed import FlowSpeedController
from models.prism_stage1 import _scalar
from models.prism_stage2 import _as_bool
from models.prism_stage4 import PrismStage4


def _cfg(config, key: str, default=None):
    try:
        value = config[key]
    except KeyError:
        value = None
    return _scalar(value, default)


class PrismStage5(PrismStage4):
    """Clean PRISM Stage 5: speed-controlled positive rectified flow generation."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage5_config", config)
        super().__init__(config, dataset)

        self.enable_speed_control = _as_bool(_cfg(config, "prism_enable_speed_control", True), True)
        self.speed_learnable = _as_bool(_cfg(config, "prism_speed_learnable", True), True)
        self.learn_pop_speed = _as_bool(_cfg(config, "prism_learn_pop_speed", True), True)
        self.learn_niche_speed = _as_bool(_cfg(config, "prism_learn_niche_speed", True), True)
        self.pop_speed_min = float(_cfg(config, "prism_pop_speed_min", 0.2))
        self.pop_speed_max = min(float(_cfg(config, "prism_pop_speed_max", 1.0)), 1.0)
        self.niche_speed_min = float(_cfg(config, "prism_niche_speed_min", 0.05))
        self.niche_speed_max = min(float(_cfg(config, "prism_niche_speed_max", 1.0)), 1.0)
        if self.pop_speed_min > self.pop_speed_max:
            raise ValueError(f"prism_pop_speed_min must be <= max, got {self.pop_speed_min} > {self.pop_speed_max}")
        if self.niche_speed_min > self.niche_speed_max:
            raise ValueError(
                f"prism_niche_speed_min must be <= max, got {self.niche_speed_min} > {self.niche_speed_max}"
            )

        self.pop_speed_prior = self._clamp_speed(
            float(_cfg(config, "prism_pop_speed_prior", 0.9)),
            self.pop_speed_min,
            self.pop_speed_max,
        )
        self.niche_speed_prior = self._clamp_speed(
            float(_cfg(config, "prism_niche_speed_prior", 0.7)),
            self.niche_speed_min,
            self.niche_speed_max,
        )
        self.pop_fixed_speed = self._clamp_speed(
            float(_cfg(config, "prism_pop_fixed_speed", 1.0)),
            self.pop_speed_min,
            self.pop_speed_max,
        )
        self.niche_fixed_speed = self._clamp_speed(
            float(_cfg(config, "prism_niche_fixed_speed", 1.0)),
            self.niche_speed_min,
            self.niche_speed_max,
        )
        self.speed_hidden_dim = int(_cfg(config, "prism_speed_hidden_dim", 64))
        self.speed_dropout = float(_cfg(config, "prism_speed_dropout", 0.0))
        self.speed_anchor_weight = float(_cfg(config, "prism_speed_anchor_weight", 0.0005))
        self.niche_low_conf_speed_weight = float(_cfg(config, "prism_niche_low_conf_speed_weight", 0.0005))
        self.speed_start_epoch = int(_cfg(config, "prism_speed_start_epoch", 10))
        self.niche_speed_start_epoch = int(_cfg(config, "prism_niche_speed_start_epoch", 15))
        self.speed_detach_velocity = _as_bool(_cfg(config, "prism_speed_detach_velocity", True), True)
        self.speed_joint_start_epoch = int(_cfg(config, "prism_speed_joint_start_epoch", 999999))
        self.pop_speed_freeze_if_stable = _as_bool(
            _cfg(config, "prism_pop_speed_freeze_if_stable", True),
            True,
        )
        self.pop_speed_stability_threshold = float(_cfg(config, "prism_pop_speed_stability_threshold", 0.02))
        self.pop_speed_stability_patience = int(_cfg(config, "prism_pop_speed_stability_patience", 3))

        self.speed_controller = FlowSpeedController(
            embedding_dim=3 * self.dim_latent,
            hidden_dim=self.speed_hidden_dim,
            dropout=self.speed_dropout,
            pop_speed_min=self.pop_speed_min,
            pop_speed_max=self.pop_speed_max,
            niche_speed_min=self.niche_speed_min,
            niche_speed_max=self.niche_speed_max,
        )
        self.loss_log_names = [
            "rank",
            "ib",
            "flow_match",
            "proto_align",
            "slot_div",
            "speed_anchor",
            "low_conf_speed",
        ]

        self.pop_speed_frozen = False
        self._pop_speed_stable_epochs = 0
        self._pop_eta_std_epoch_sum = 0.0
        self._pop_eta_std_epoch_count = 0
        self._last_speed_anchor_loss_tensor = None
        self._last_low_conf_speed_loss_tensor = None
        self._init_speed_diagnostics()
        self._log_prism_stage5_startup()

    @staticmethod
    def _clamp_speed(value: float, speed_min: float, speed_max: float) -> float:
        return min(max(float(value), float(speed_min)), min(float(speed_max), 1.0))

    def _init_speed_diagnostics(self) -> None:
        self.last_pop_eta_mean = None
        self.last_pop_eta_std = None
        self.last_pop_eta_min = None
        self.last_pop_eta_max = None
        self.last_niche_eta_mean = None
        self.last_niche_eta_std = None
        self.last_niche_eta_min = None
        self.last_niche_eta_max = None
        self.last_niche_eta_high_conf_mean = None
        self.last_niche_eta_low_conf_mean = None
        self.last_speed_anchor_loss = None
        self.last_low_conf_speed_loss = None
        self.last_eta_high_dist_mean = None
        self.last_eta_low_dist_mean = None
        self.last_eta_dist_gap = None
        self.last_eta_high_mass_mean = None
        self.last_eta_low_mass_mean = None
        self.last_eta_mass_gap = None
        self.last_eta_high_gate_mean = None
        self.last_eta_low_gate_mean = None
        self.last_eta_gate_gap = None

    def _log_prism_stage5_startup(self) -> None:
        print("[PRISM_STAGE5] speed-controlled positive rectified flow generation enabled")
        print(
            "[PRISM_STAGE5] "
            f"enable_speed_control={self.enable_speed_control}, "
            f"pop_speed_range=({self.pop_speed_min}, {self.pop_speed_max}), "
            f"niche_speed_range=({self.niche_speed_min}, {self.niche_speed_max}), "
            f"pop_prior={self.pop_speed_prior}, "
            f"niche_prior={self.niche_speed_prior}, "
            f"speed_start_epoch={self.speed_start_epoch}, "
            f"niche_speed_start_epoch={self.niche_speed_start_epoch}, "
            f"detach_velocity={self.speed_detach_velocity}, "
            f"joint_start_epoch={self.speed_joint_start_epoch}"
        )

    def pre_epoch_processing(self):
        ret = super().pre_epoch_processing()
        self._pop_eta_std_epoch_sum = 0.0
        self._pop_eta_std_epoch_count = 0
        return ret

    def _detach_generate_velocity(self) -> bool:
        return self.speed_detach_velocity and self.current_epoch < self.speed_joint_start_epoch

    def _pop_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_pop_speed
            and not self.pop_speed_frozen
            and self.current_epoch >= self.speed_start_epoch
        )

    def _niche_speed_active(self) -> bool:
        return (
            self.enable_speed_control
            and self.speed_learnable
            and self.learn_niche_speed
            and self.current_epoch >= self.niche_speed_start_epoch
        )

    @staticmethod
    def _distance(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(x0, x1, dim=-1, eps=1e-8).unsqueeze(-1)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if bool(mask.any().detach().cpu()):
            return values[mask].mean()
        return values.mean()

    def _fixed_eta(self, ref: torch.Tensor, shape: Tuple[int, ...], value: float) -> torch.Tensor:
        return ref.new_full(shape, float(value))

    def _compute_pop_speed(
        self,
        user_pop: torch.Tensor,
        target_pop: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        dist_pop = self._distance(user_pop, target_pop)
        if not self.enable_speed_control:
            return self._fixed_eta(user_pop, (user_pop.size(0), 1), 1.0), dist_pop, False
        if self.pop_speed_frozen:
            return self._fixed_eta(user_pop, (user_pop.size(0), 1), self.pop_speed_prior), dist_pop, False
        if self._pop_speed_active():
            eta_pop, dist_pop = self.speed_controller.popular_speed(
                user_pop,
                target_pop,
                user_activity,
                user_history_popularity,
            )
            return eta_pop, dist_pop, True
        return self._fixed_eta(user_pop, (user_pop.size(0), 1), self.pop_fixed_speed), dist_pop, False

    def _compute_niche_speed(
        self,
        user_niche_slots: torch.Tensor,
        target_niche_slots: torch.Tensor,
        slot_embedding: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        user_activity: torch.Tensor,
        user_history_popularity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        dist_niche = self._distance(user_niche_slots, target_niche_slots)
        shape = (user_niche_slots.size(0), user_niche_slots.size(1), 1)
        if not self.enable_speed_control:
            return self._fixed_eta(user_niche_slots, shape, 1.0), dist_niche, False
        if self._niche_speed_active():
            eta_niche, dist_niche = self.speed_controller.niche_slot_speed(
                user_niche_slots,
                target_niche_slots,
                slot_embedding,
                niche_gate,
                slot_mass,
                user_activity,
                user_history_popularity,
            )
            return eta_niche, dist_niche, True
        return self._fixed_eta(user_niche_slots, shape, self.niche_fixed_speed), dist_niche, False

    def _speed_losses(
        self,
        eta_pop: torch.Tensor,
        eta_niche_slots: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: Optional[torch.Tensor],
        pop_active: bool,
        niche_active: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        zero = eta_pop.new_zeros(())
        pop_anchor = (eta_pop - self.pop_speed_prior).pow(2).mean() if pop_active else zero
        if niche_active:
            niche_anchor = (
                niche_gate.detach() * (eta_niche_slots.squeeze(-1) - self.niche_speed_prior).pow(2)
            ).mean()
        else:
            niche_anchor = zero
        speed_anchor = pop_anchor + niche_anchor

        if not niche_active or slot_mass is None:
            return speed_anchor, zero, None

        mass = slot_mass.to(device=eta_niche_slots.device, dtype=eta_niche_slots.dtype)
        denom = mass.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        normalized_slot_mass = (mass / denom).clamp(0.0, 1.0)
        confidence = normalized_slot_mass.detach() * niche_gate.detach()
        low_conf_speed = (
            (1.0 - confidence) * (eta_niche_slots.squeeze(-1) - self.niche_speed_min).pow(2)
        ).mean()
        return speed_anchor, low_conf_speed, confidence

    def _update_speed_diagnostics(
        self,
        eta_pop: torch.Tensor,
        eta_niche_slots: torch.Tensor,
        dist_niche: torch.Tensor,
        niche_gate: torch.Tensor,
        slot_mass: torch.Tensor,
        confidence: Optional[torch.Tensor],
        speed_anchor_loss: torch.Tensor,
        low_conf_speed_loss: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            pop_eta = eta_pop.detach()
            niche_eta = eta_niche_slots.detach()
            niche_eta_2d = niche_eta.squeeze(-1)
            self.last_pop_eta_mean = float(pop_eta.mean().cpu())
            self.last_pop_eta_std = float(pop_eta.std(unbiased=False).cpu())
            self.last_pop_eta_min = float(pop_eta.min().cpu())
            self.last_pop_eta_max = float(pop_eta.max().cpu())
            self.last_niche_eta_mean = float(niche_eta.mean().cpu())
            self.last_niche_eta_std = float(niche_eta.std(unbiased=False).cpu())
            self.last_niche_eta_min = float(niche_eta.min().cpu())
            self.last_niche_eta_max = float(niche_eta.max().cpu())
            self.last_speed_anchor_loss = float(speed_anchor_loss.detach().cpu())
            self.last_low_conf_speed_loss = float(low_conf_speed_loss.detach().cpu())

            self._pop_eta_std_epoch_sum += self.last_pop_eta_std
            self._pop_eta_std_epoch_count += 1

            if confidence is None:
                confidence = torch.ones_like(niche_eta_2d)
            conf = confidence.to(device=niche_eta_2d.device, dtype=niche_eta_2d.dtype)
            conf_threshold = conf.mean()
            high_conf_mask = conf >= conf_threshold
            low_conf_mask = ~high_conf_mask
            self.last_niche_eta_high_conf_mean = float(self._masked_mean(niche_eta_2d, high_conf_mask).cpu())
            self.last_niche_eta_low_conf_mean = float(self._masked_mean(niche_eta_2d, low_conf_mask).cpu())

            eta_flat = niche_eta_2d.reshape(-1)
            dist_flat = dist_niche.detach().squeeze(-1).reshape(-1)
            mass_flat = slot_mass.detach().to(device=eta_flat.device, dtype=eta_flat.dtype).reshape(-1)
            gate_flat = niche_gate.detach().to(device=eta_flat.device, dtype=eta_flat.dtype).reshape(-1)
            high_eta_mask = eta_flat > eta_flat.mean()
            low_eta_mask = ~high_eta_mask

            high_dist = self._masked_mean(dist_flat, high_eta_mask)
            low_dist = self._masked_mean(dist_flat, low_eta_mask)
            high_mass = self._masked_mean(mass_flat, high_eta_mask)
            low_mass = self._masked_mean(mass_flat, low_eta_mask)
            high_gate = self._masked_mean(gate_flat, high_eta_mask)
            low_gate = self._masked_mean(gate_flat, low_eta_mask)
            self.last_eta_high_dist_mean = float(high_dist.cpu())
            self.last_eta_low_dist_mean = float(low_dist.cpu())
            self.last_eta_dist_gap = float((high_dist - low_dist).cpu())
            self.last_eta_high_mass_mean = float(high_mass.cpu())
            self.last_eta_low_mass_mean = float(low_mass.cpu())
            self.last_eta_mass_gap = float((high_mass - low_mass).cpu())
            self.last_eta_high_gate_mean = float(high_gate.cpu())
            self.last_eta_low_gate_mean = float(low_gate.cpu())
            self.last_eta_gate_gap = float((high_gate - low_gate).cpu())

    def _generate_positive_prototypes(
        self,
        users: torch.Tensor,
        bundle: Dict[str, torch.Tensor],
        use_eval_cache: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if not self.enable_speed_control:
            proto_bundle = super()._generate_positive_prototypes(users, bundle, use_eval_cache=use_eval_cache)
            zero = proto_bundle["z_pop"].new_zeros(())
            self._last_speed_anchor_loss_tensor = zero
            self._last_low_conf_speed_loss_tensor = zero
            return proto_bundle

        target_pop, target_niche, user_activity, user_history_popularity = self._get_positive_targets(
            users,
            bundle,
            use_eval_cache=use_eval_cache,
        )
        users = users.to(self.device, dtype=torch.long)
        user_base = bundle["user_final"][users]
        user_pop = bundle["user_pop"][users]
        user_niche = bundle["user_niche"][users]

        eta_pop, dist_pop, pop_active = self._compute_pop_speed(
            user_pop,
            target_pop,
            user_activity,
            user_history_popularity,
        )
        detach_velocity = self._detach_generate_velocity()
        z_pop, eta_pop = self.flow_pop.generate(
            stream_user=user_pop,
            user_base=user_base,
            history_context=target_pop,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            speed=eta_pop,
            detach_velocity=detach_velocity,
            return_speed=True,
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
        eta_niche_slots, dist_niche, niche_active = self._compute_niche_speed(
            user_niche_slots,
            target_niche_slots,
            slot_embedding,
            niche_gate,
            slot_mass,
            user_activity,
            user_history_popularity,
        )
        z_niche_slots, eta_niche_slots = self.flow_niche.generate(
            stream_user=user_niche_slots,
            user_base=user_base,
            history_context=target_niche_slots,
            user_activity=user_activity,
            user_history_popularity=user_history_popularity,
            slot_embedding=slot_embedding,
            speed=eta_niche_slots,
            detach_velocity=detach_velocity,
            return_speed=True,
        )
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
            "eta_pop": eta_pop,
            "eta_niche_slots": eta_niche_slots,
            "dist_pop": dist_pop,
            "dist_niche": dist_niche,
            "speed_confidence": confidence,
            "speed_pop_active": pop_active,
            "speed_niche_active": niche_active,
        }

    def calculate_loss(self, interaction):
        losses = super().calculate_loss(interaction)
        if self._last_speed_anchor_loss_tensor is None:
            ref = losses[0]
            speed_anchor = ref.new_zeros(())
            low_conf_speed = ref.new_zeros(())
        else:
            speed_anchor = self.speed_anchor_weight * self._last_speed_anchor_loss_tensor
            low_conf_speed = self.niche_low_conf_speed_weight * self._last_low_conf_speed_loss_tensor
        return losses + (speed_anchor, low_conf_speed)

    # def post_epoch_processing(self):
    #     base_info = super().post_epoch_processing()
    #     if (
    #         self.pop_speed_freeze_if_stable
    #         and not self.pop_speed_frozen
    #         and self.current_epoch >= self.speed_start_epoch
    #         and self._pop_eta_std_epoch_count > 0
    #     ):
    #         epoch_std = self._pop_eta_std_epoch_sum / max(self._pop_eta_std_epoch_count, 1)
    #         if epoch_std < self.pop_speed_stability_threshold:
    #             self._pop_speed_stable_epochs += 1
    #         else:
    #             self._pop_speed_stable_epochs = 0
    #         if self._pop_speed_stable_epochs >= self.pop_speed_stability_patience:
    #             self.pop_speed_frozen = True

    #     if self.last_pop_eta_mean is None:
    #         return base_info
    #     speed_info = (
    #         "[PRISM_STAGE5] "
    #         f"pop_eta_mean={self.last_pop_eta_mean:.6f}, "
    #         f"pop_eta_std={self.last_pop_eta_std:.6f}, "
    #         f"pop_eta_min={self.last_pop_eta_min:.6f}, "
    #         f"pop_eta_max={self.last_pop_eta_max:.6f}, "
    #         f"niche_eta_mean={self.last_niche_eta_mean:.6f}, "
    #         f"niche_eta_std={self.last_niche_eta_std:.6f}, "
    #         f"niche_eta_min={self.last_niche_eta_min:.6f}, "
    #         f"niche_eta_max={self.last_niche_eta_max:.6f}, "
    #         f"niche_eta_high_conf_mean={self.last_niche_eta_high_conf_mean:.6f}, "
    #         f"niche_eta_low_conf_mean={self.last_niche_eta_low_conf_mean:.6f}, "
    #         f"speed_anchor_loss={self.last_speed_anchor_loss:.6f}, "
    #         f"low_conf_speed_loss={self.last_low_conf_speed_loss:.6f}, "
    #         f"eta_dist_gap={self.last_eta_dist_gap:.6f}, "
    #         f"eta_mass_gap={self.last_eta_mass_gap:.6f}, "
    #         f"eta_gate_gap={self.last_eta_gate_gap:.6f}, "
    #         f"pop_speed_frozen={self.pop_speed_frozen}"
    #     )
    #     return speed_info if base_info is None else base_info + "\n" + speed_info


PRISM_STAGE5 = PrismStage5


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
        }
    )
    model = PrismStage5(config, FakeTrainData()).to(config["device"])
    users = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], device=config["device"], dtype=torch.long)
    neg_items = torch.tensor([3, 4, 0], device=config["device"], dtype=torch.long)
    interaction = [users, pos_items, neg_items]

    model.set_epoch(0)
    bundle = model._forward_bundle()
    proto_bundle = model._generate_positive_prototypes(users, bundle, use_eval_cache=False)
    assert torch.allclose(proto_bundle["eta_pop"], torch.full_like(proto_bundle["eta_pop"], 1.0))
    assert torch.allclose(proto_bundle["eta_niche_slots"], torch.full_like(proto_bundle["eta_niche_slots"], 1.0))

    model.set_epoch(3)
    proto_bundle = model._generate_positive_prototypes(users, bundle, use_eval_cache=False)
    assert proto_bundle["eta_pop"].shape == (3, 1)
    assert proto_bundle["eta_niche_slots"].shape == (3, 4, 1)
    assert float(proto_bundle["eta_pop"].max().detach().cpu()) <= 1.0 + 1e-6
    assert float(proto_bundle["eta_niche_slots"].max().detach().cpu()) <= 1.0 + 1e-6
    assert model._last_low_conf_speed_loss_tensor.dim() == 0

    losses = model.calculate_loss(interaction)
    point_scores = model.predict([users, pos_items])
    full_scores = model.full_sort_predict([users])
    assert len(losses) == 7 and all(loss.dim() == 0 and torch.isfinite(loss) for loss in losses)
    assert point_scores.shape == (3,) and torch.isfinite(point_scores).all()
    assert full_scores.shape == (3, 5) and torch.isfinite(full_scores).all()
    print("prism_stage5 smoke test passed")


if __name__ == "__main__":
    _smoke_test()
