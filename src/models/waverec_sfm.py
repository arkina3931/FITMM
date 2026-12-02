# coding: utf-8
"""
Idea 2: WaveRec_SFM
Cross-Modal Spectral Functional Maps & Tri-Band Asymmetric Information Bottleneck.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_ops import DWT1DForward, DWT1DInverse, WaveRecBase


class OrthogonalFunctionalMap(nn.Module):
    """
    Parameterizes a strictly orthogonal Stiefel functional map matrix C in O(d)
    via the Cayley transform of a learnable skew-symmetric matrix A = M - M^T:
      C = (I + A)^{-1} (I - A),  satisfying C^T C = I identically.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.skew_param = nn.Parameter(torch.zeros(dim, dim))
        nn.init.normal_(self.skew_param, mean=0.0, std=0.02)

    def get_matrix(self):
        a = self.skew_param - self.skew_param.transpose(0, 1)
        eye = torch.eye(self.dim, device=a.device, dtype=a.dtype)
        return torch.linalg.solve(eye + a, eye - a)

    def forward(self, x):
        return torch.matmul(x, self.get_matrix())


class WaveRec_SFM(WaveRecBase):
    """
    Extends WaveRec with:
    1) 2-level orthogonal DWT decomposing ID, Visual, and Textual node embeddings into
       3 explicit frequency bands: Low (modality priors), Mid (shared semantics), High (details/noise).
    2) Stiefel Orthogonal Functional Maps (Cayley-parameterized) aligning Visual and Textual
       spectral bases to the behavioral ID spectral coordinate system per band.
    3) Tri-Band Asymmetric Information Bottleneck (TBA-IB):
       - Low band: HSIC/cross-covariance orthogonality preserving unique modality priors.
       - Mid band: cross-modal functional-mapped cosine alignment.
       - High band: variance-preserving variational Wiener gate with closed-form Gaussian IB capacity loss.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.sfm_wave = str(config["sfm_wave"]) if config["sfm_wave"] is not None else "db2"
        self.sfm_scale = float(config["sfm_scale"]) if config["sfm_scale"] is not None else 0.15
        self.sfm_low_weight = (
            float(config["sfm_low_weight"]) if config["sfm_low_weight"] is not None else 0.01
        )
        self.sfm_mid_weight = (
            float(config["sfm_mid_weight"]) if config["sfm_mid_weight"] is not None else 0.02
        )
        self.sfm_ib_weight = (
            float(config["sfm_ib_weight"]) if config["sfm_ib_weight"] is not None else 0.01
        )
        self.ib_noise_std = (
            float(config["ib_noise_std"]) if config["ib_noise_std"] is not None else 0.01
        )

        self.sfm_dwt = DWT1DForward(J=2, wave=self.sfm_wave, mode="symmetric").to(self.device)
        self.sfm_idwt = DWT1DInverse(wave=self.sfm_wave, mode="symmetric").to(self.device)

        # Probe exact band dimensions dynamically for any embedding_dim / wavelet family
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.embedding_dim, device=self.device)
            c_a2, c_d_list = self.sfm_dwt(dummy)
            self.d_low = c_a2.shape[-1]
            self.d_mid = c_d_list[1].shape[-1]
            self.d_high = c_d_list[0].shape[-1]

        # Stiefel Functional Maps aligning Visual/Textual spectra to ID spectrum in each band
        self.fmap_v_low = OrthogonalFunctionalMap(self.d_low)
        self.fmap_t_low = OrthogonalFunctionalMap(self.d_low)
        self.fmap_v_mid = OrthogonalFunctionalMap(self.d_mid)
        self.fmap_t_mid = OrthogonalFunctionalMap(self.d_mid)
        self.fmap_v_high = OrthogonalFunctionalMap(self.d_high)
        self.fmap_t_high = OrthogonalFunctionalMap(self.d_high)

        # Low-band prior projectors (preserving complementary modality-specific priors)
        self.low_proj = nn.Linear(self.d_low * 3, self.d_low)
        # Mid-band synergy fuser
        self.mid_proj = nn.Linear(self.d_mid * 3, self.d_mid)
        # High-band variational Wiener SNR gates
        self.high_gate_v = nn.Sequential(nn.Linear(self.d_high * 2, self.d_high), nn.Sigmoid())
        self.high_gate_t = nn.Sequential(nn.Linear(self.d_high * 2, self.d_high), nn.Sigmoid())
        self.high_proj = nn.Linear(self.d_high * 3, self.d_high)

    def _decompose_3band(self, x):
        c_a2, c_d_list = self.sfm_dwt(x.unsqueeze(1))
        b_low = c_a2.squeeze(1)
        b_high = c_d_list[0].squeeze(1)
        b_mid = c_d_list[1].squeeze(1)
        return b_low, b_mid, b_high

    def _reconstruct_3band(self, b_low, b_mid, b_high):
        coeffs = (b_low.unsqueeze(1), [b_high.unsqueeze(1), b_mid.unsqueeze(1)])
        try:
            rec = self.sfm_idwt(coeffs, target_len=self.embedding_dim).squeeze(1)
        except TypeError:
            rec = self.sfm_idwt(coeffs).squeeze(1)[..., : self.embedding_dim]
        return rec

    def _compute_sfm_representation(self, backbone, train):
        h_id = backbone["content_embeds"]
        h_v = backbone["image_embeds"]
        h_t = backbone["text_embeds"]

        id_low, id_mid, id_high = self._decompose_3band(h_id)
        v_low, v_mid, v_high = self._decompose_3band(h_v)
        t_low, t_mid, t_high = self._decompose_3band(h_t)

        # Functional mapping into shared behavioral spectral coordinate system
        v_low_map = self.fmap_v_low(v_low)
        t_low_map = self.fmap_t_low(t_low)
        v_mid_map = self.fmap_v_mid(v_mid)
        t_mid_map = self.fmap_t_mid(t_mid)
        v_high_map = self.fmap_v_high(v_high)
        t_high_map = self.fmap_t_high(t_high)

        # Band-specific asymmetric fusion
        fused_low = self.low_proj(torch.cat([id_low, v_low_map, t_low_map], dim=-1))
        fused_mid = self.mid_proj(torch.cat([id_mid, v_mid_map, t_mid_map], dim=-1))

        # High-band variance-preserving variational Wiener gating
        g_v = 0.99 * self.high_gate_v(torch.cat([id_high, v_high_map], dim=-1))
        g_t = 0.99 * self.high_gate_t(torch.cat([id_high, t_high_map], dim=-1))
        if train:
            noise_v = torch.randn_like(v_high_map) * self.ib_noise_std
            noise_t = torch.randn_like(t_high_map) * self.ib_noise_std
            v_high_ib = g_v * v_high_map + torch.sqrt(1.0 - g_v * g_v + 1e-6) * noise_v
            t_high_ib = g_t * t_high_map + torch.sqrt(1.0 - g_t * g_t + 1e-6) * noise_t
        else:
            v_high_ib = g_v * v_high_map
            t_high_ib = g_t * t_high_map
        fused_high = self.high_proj(torch.cat([id_high, v_high_ib, t_high_ib], dim=-1))

        sfm_embeds = self._reconstruct_3band(fused_low, fused_mid, fused_high)
        return sfm_embeds, {
            "id_low": id_low,
            "v_low_map": v_low_map,
            "t_low_map": t_low_map,
            "id_mid": id_mid,
            "v_mid_map": v_mid_map,
            "t_mid_map": t_mid_map,
            "g_v": g_v,
            "g_t": g_t,
        }

    def forward(self, adj, train=False):
        backbone = self.forward_waverec_backbone(adj)
        sfm_embeds, sfm_aux = self._compute_sfm_representation(backbone, train=train)

        all_embeds = backbone["all_embeds"] + self.sfm_scale * sfm_embeds
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (
                all_users,
                all_items,
                backbone["side_embeds"],
                backbone["content_embeds"],
                backbone["low_freq_interest"],
                backbone["high_freq_interest"],
                sfm_aux,
            )
        return all_users, all_items

    @staticmethod
    def _linear_hsic_loss(x, y):
        """Normalized cross-covariance Frobenius penalty encouraging complementary independence."""
        x_c = F.normalize(x - x.mean(dim=0, keepdim=True), dim=-1)
        y_c = F.normalize(y - y.mean(dim=0, keepdim=True), dim=-1)
        cross_cov = torch.matmul(x_c.transpose(0, 1), y_c) / max(x.shape[0], 1)
        return torch.mean(cross_cov * cross_cov)

    def calculate_loss(self, interaction):
        (
            ua_embeddings,
            ia_embeddings,
            side_embeds,
            content_embeds,
            low_freq_interest,
            high_freq_interest,
            sfm_aux,
        ) = self.forward(self.norm_adj, train=True)

        base_loss = self.compute_base_losses(
            interaction,
            ua_embeddings,
            ia_embeddings,
            side_embeds,
            content_embeds,
            low_freq_interest,
            high_freq_interest,
        )

        pos_items = interaction[1] + self.n_users
        # 1) Low-band prior independence (prevents over-alignment collapse of modality priors)
        low_indep_loss = self._linear_hsic_loss(
            sfm_aux["id_low"][pos_items], sfm_aux["v_low_map"][pos_items]
        ) + self._linear_hsic_loss(sfm_aux["id_low"][pos_items], sfm_aux["t_low_map"][pos_items])

        # 2) Mid-band functional-mapped cross-modal semantic alignment
        mid_v = sfm_aux["v_mid_map"][pos_items]
        mid_t = sfm_aux["t_mid_map"][pos_items]
        mid_id = sfm_aux["id_mid"][pos_items]
        mid_align_loss = (
            (1.0 - F.cosine_similarity(mid_v, mid_t, dim=-1)).mean()
            + 0.5 * (1.0 - F.cosine_similarity(mid_v, mid_id, dim=-1)).mean()
            + 0.5 * (1.0 - F.cosine_similarity(mid_t, mid_id, dim=-1)).mean()
        )

        # 3) High-band closed-form Gaussian IB capacity regularization (-1/2 * sum log(1 - g^2))
        g_v_b = sfm_aux["g_v"][pos_items]
        g_t_b = sfm_aux["g_t"][pos_items]
        high_ib_loss = -0.5 * (
            torch.log(1.0 - g_v_b * g_v_b + 1e-6).mean()
            + torch.log(1.0 - g_t_b * g_t_b + 1e-6).mean()
        )

        return (
            base_loss
            + self.sfm_low_weight * low_indep_loss
            + self.sfm_mid_weight * mid_align_loss
            + self.sfm_ib_weight * high_ib_loss
        )


waverec_sfm = WaveRec_SFM
