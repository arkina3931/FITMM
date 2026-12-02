# coding: utf-8
import math
import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from models.modules.graph_wavelet import (
    build_normalized_laplacian,
    heat_kernel_chebyshev_coefficients,
    rescale_laplacian,
    three_band_decomposition,
)
from models.prism_stage1 import _as_float_list, _scalar
from models.prism_stage6 import PrismStage6


class PrismFrequencyIBFusion(nn.Module):
    """PRISM frequency bottleneck over graph-wavelet bands."""

    def __init__(
        self,
        num_bands: int,
        embedding_dim: int,
        temperature: float,
        prior_mix: float,
        sparsity_weight: float,
        balance_weight: float,
        residual_scale_init: float,
        eps: float = 1.0e-8,
    ):
        super().__init__()
        self.num_bands = int(num_bands)
        self.embedding_dim = int(embedding_dim)
        self.temperature = max(float(temperature), 1.0e-6)
        self.prior_mix = min(max(float(prior_mix), 0.0), 1.0)
        self.sparsity_weight = float(sparsity_weight)
        self.balance_weight = float(balance_weight)
        self.eps = float(eps)

        self.gate = nn.Linear(self.embedding_dim, self.num_bands)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        residual_scale_init = min(max(float(residual_scale_init), 1.0e-4), 1.0 - 1.0e-4)
        init_logit = math.log(residual_scale_init / (1.0 - residual_scale_init))
        self.residual_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

    def _semantic_prior(
        self,
        scalar_prior: Optional[torch.Tensor],
        band_tensor: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if scalar_prior is None or self.num_bands != 3:
            return None

        p = scalar_prior.to(device=band_tensor.device, dtype=band_tensor.dtype)
        if p.dim() == 1:
            p = p.unsqueeze(-1)
        p = p.clamp(0.0, 1.0)

        low = p
        mid = torch.ones_like(p)
        high = 1.0 - p
        prior = torch.cat([low, mid, high], dim=-1).clamp_min(self.eps)
        return prior / prior.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _energy_prior(self, band_tensor: torch.Tensor) -> torch.Tensor:
        energy = band_tensor.detach().pow(2).mean(dim=-1).clamp_min(self.eps)
        return energy / energy.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _make_prior(
        self,
        band_tensor: torch.Tensor,
        scalar_prior: Optional[torch.Tensor],
    ) -> torch.Tensor:
        energy_prior = self._energy_prior(band_tensor)
        semantic_prior = self._semantic_prior(scalar_prior, band_tensor)
        if semantic_prior is None:
            prior = energy_prior
        else:
            prior = (1.0 - self.prior_mix) * energy_prior + self.prior_mix * semantic_prior
        prior = prior.clamp_min(self.eps)
        return (prior / prior.sum(dim=-1, keepdim=True).clamp_min(self.eps)).detach()

    def _ib_loss(self, gate_prob: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        gate_prob = gate_prob.clamp_min(self.eps)
        prior = prior.clamp_min(self.eps)

        kl_loss = torch.sum(gate_prob * (torch.log(gate_prob) - torch.log(prior)), dim=-1).mean()
        entropy = -torch.sum(gate_prob * torch.log(gate_prob), dim=-1)
        entropy = entropy / math.log(float(self.num_bands))
        mean_gate = gate_prob.mean(dim=0)
        mean_prior = prior.mean(dim=0)
        balance_loss = torch.sum((mean_gate - mean_prior) ** 2)
        return kl_loss + self.sparsity_weight * entropy.mean() + self.balance_weight * balance_loss

    def forward(
        self,
        band_components: Sequence[torch.Tensor],
        task_embedding: torch.Tensor,
        scalar_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        band_tensor = torch.stack(list(band_components), dim=1)
        base = torch.sum(band_tensor, dim=1)

        logits = self.gate(F.normalize(task_embedding, dim=-1))
        gate_prob = F.softmax(logits / self.temperature, dim=-1)
        selected = torch.sum(gate_prob.unsqueeze(-1) * band_tensor, dim=1) * float(self.num_bands)
        residual_scale = torch.sigmoid(self.residual_logit).to(dtype=base.dtype, device=base.device)
        fused = base + residual_scale * (selected - base)

        prior = self._make_prior(band_tensor, scalar_prior)
        ib_loss = self._ib_loss(gate_prob, prior)
        return fused, ib_loss


class PrismStage7FrequencyModule(nn.Module):
    """Graph-wavelet decomposition with PRISM-specific frequency bottleneck."""

    def __init__(
        self,
        dim_latent: int,
        num_bands: int,
        user_rescaled_laplacian: torch.Tensor,
        item_rescaled_laplacian: torch.Tensor,
        wavelet_scales: Sequence[float],
        cheb_order: int,
        lambda_max: float,
        device: torch.device,
        ib_temperature: float,
        ib_prior_mix: float,
        ib_sparsity_weight: float,
        ib_balance_weight: float,
        ib_residual_scale_init: float,
    ):
        super().__init__()
        if int(num_bands) != 3:
            raise ValueError(f"PRISM_STAGE7 graph wavelet backbone supports exactly 3 bands, got {num_bands}")
        for required_scale in (1.0, 2.0):
            if all(abs(float(scale) - required_scale) >= 1e-6 for scale in wavelet_scales):
                raise ValueError(f"prism_wavelet_scales must include {required_scale}, got {wavelet_scales}")

        self.M = int(num_bands)
        self.dim_latent = int(dim_latent)
        self.all_dim = 3 * self.dim_latent
        self.wavelet_scales = [float(scale) for scale in wavelet_scales]
        self.cheb_order = int(cheb_order)
        self.lambda_max = float(lambda_max)

        fusion_kwargs = dict(
            num_bands=self.M,
            embedding_dim=self.all_dim,
            temperature=ib_temperature,
            prior_mix=ib_prior_mix,
            sparsity_weight=ib_sparsity_weight,
            balance_weight=ib_balance_weight,
            residual_scale_init=ib_residual_scale_init,
        )
        self.user_fusion = PrismFrequencyIBFusion(**fusion_kwargs)
        self.item_fusion = PrismFrequencyIBFusion(**fusion_kwargs)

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
            rep,
            [self.dim_latent, self.dim_latent, self.dim_latent],
            dim=-1,
        )
        id_bands = self._decompose_one(id_rep, rescaled_laplacian)
        vis_bands = self._decompose_one(vis_rep, rescaled_laplacian)
        txt_bands = self._decompose_one(txt_rep, rescaled_laplacian)
        return [torch.cat([id_bands[i], vis_bands[i], txt_bands[i]], dim=-1) for i in range(self.M)]

    def forward_with_bands(
        self,
        user_rep: torch.Tensor,
        item_rep: torch.Tensor,
        item_graph_rep: torch.Tensor,
        user_scalar_prior: Optional[torch.Tensor] = None,
        item_scalar_prior: Optional[torch.Tensor] = None,
    ):
        user_bands = self.graph_wavelet_decompose_separate(user_rep, self.user_rescaled_laplacian)
        item_bands = self.graph_wavelet_decompose_separate(item_rep, self.item_rescaled_laplacian)
        item_graph_bands = self.graph_wavelet_decompose_separate(item_graph_rep, self.item_rescaled_laplacian)
        fused_item_bands = [item_band + graph_band for item_band, graph_band in zip(item_bands, item_graph_bands)]

        user_out, user_ib = self.user_fusion(user_bands, user_rep, scalar_prior=user_scalar_prior)
        item_out, item_ib = self.item_fusion(fused_item_bands, item_rep, scalar_prior=item_scalar_prior)
        return user_out, item_out, user_ib + item_ib, user_bands, fused_item_bands

    def forward(self, user_rep: torch.Tensor, item_rep: torch.Tensor, item_graph_rep: torch.Tensor):
        user_out, item_out, ib_loss, _, _ = self.forward_with_bands(user_rep, item_rep, item_graph_rep)
        return user_out, item_out, ib_loss


class PrismStage7(PrismStage6):
    """Stage 7: PRISM-specific frequency-band selection bottleneck."""

    def __init__(self, config, dataset):
        object.__setattr__(self, "_prism_stage7_config", config)
        super().__init__(config, dataset)
        self._log_prism_stage7_startup()

    def _build_fusion(self):
        config = self._prism_stage7_config
        wavelet_num_bands = int(_scalar(config["prism_wavelet_num_bands"], self.num_freq_bands))
        self.num_freq_bands = int(_scalar(self.num_freq_bands, wavelet_num_bands))
        if wavelet_num_bands != self.num_freq_bands:
            raise ValueError(
                f"prism_wavelet_num_bands ({wavelet_num_bands}) must equal num_freq_bands ({self.num_freq_bands})"
            )

        self.prism_wavelet_scales = _as_float_list(config["prism_wavelet_scales"], [0.5, 1.0, 2.0])
        self.prism_wavelet_cheb_order = int(_scalar(config["prism_wavelet_cheb_order"], 5))
        self.prism_wavelet_lambda_max = float(_scalar(config["prism_wavelet_lambda_max"], 2.0))
        self.prism_ib_temperature = float(_scalar(config["prism_ib_temperature"]))
        self.prism_ib_prior_mix = float(_scalar(config["prism_ib_prior_mix"]))
        self.prism_ib_sparsity_weight = float(_scalar(config["prism_ib_sparsity_weight"]))
        self.prism_ib_balance_weight = float(_scalar(config["prism_ib_balance_weight"]))
        self.prism_ib_residual_scale_init = float(_scalar(config["prism_ib_residual_scale_init"]))

        user_adj = self._build_user_wavelet_adj()
        item_adj = self._build_item_wavelet_adj()
        user_laplacian = build_normalized_laplacian(user_adj)
        item_laplacian = build_normalized_laplacian(item_adj)
        user_rescaled_laplacian = rescale_laplacian(user_laplacian, self.prism_wavelet_lambda_max)
        item_rescaled_laplacian = rescale_laplacian(item_laplacian, self.prism_wavelet_lambda_max)

        self.prism_user_graph_nnz = int(user_adj._nnz())
        self.prism_item_graph_nnz = int(item_adj._nnz())
        self.freq_module = PrismStage7FrequencyModule(
            dim_latent=self.dim_latent,
            num_bands=self.num_freq_bands,
            user_rescaled_laplacian=user_rescaled_laplacian,
            item_rescaled_laplacian=item_rescaled_laplacian,
            wavelet_scales=self.prism_wavelet_scales,
            cheb_order=self.prism_wavelet_cheb_order,
            lambda_max=self.prism_wavelet_lambda_max,
            device=self.device,
            ib_temperature=self.prism_ib_temperature,
            ib_prior_mix=self.prism_ib_prior_mix,
            ib_sparsity_weight=self.prism_ib_sparsity_weight,
            ib_balance_weight=self.prism_ib_balance_weight,
            ib_residual_scale_init=self.prism_ib_residual_scale_init,
        )

    def _log_prism_stage7_startup(self) -> None:
        print("[PRISM_STAGE7] PRISM frequency-band selection bottleneck enabled")
        print(
            "[PRISM_STAGE7] "
            f"ib_weight={self.ib_weight}, "
            f"temperature={self.prism_ib_temperature}, "
            f"prior_mix={self.prism_ib_prior_mix}, "
            f"sparsity_weight={self.prism_ib_sparsity_weight}, "
            f"balance_weight={self.prism_ib_balance_weight}, "
            f"residual_scale_init={self.prism_ib_residual_scale_init}"
        )

    def _forward_bundle(self) -> Dict[str, torch.Tensor]:
        id_rep, v_rep, t_rep = self._encode_modalities()
        all_rep = torch.cat([id_rep, v_rep, t_rep], dim=1)
        user_rep = all_rep[: self.num_user]
        item_rep = all_rep[self.num_user :]

        item_graph_rep = self._prism_item_graph_propagate(item_rep)
        activity = self.user_activity.to(device=user_rep.device, dtype=user_rep.dtype)
        rho = self.item_popularity_prior.to(device=item_rep.device, dtype=item_rep.dtype)

        user_final, item_final, ib_loss, user_bands, fused_item_bands = self.freq_module.forward_with_bands(
            user_rep,
            item_rep,
            item_graph_rep,
            user_scalar_prior=activity,
            item_scalar_prior=rho,
        )
        user_low, user_mid, user_high = user_bands
        item_low, item_mid, item_high = fused_item_bands
        activity = activity.to(device=user_final.device, dtype=user_final.dtype)
        rho = rho.to(device=item_final.device, dtype=item_final.dtype)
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


PRISM_STAGE7 = PrismStage7
