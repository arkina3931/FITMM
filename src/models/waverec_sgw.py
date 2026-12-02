# coding: utf-8
"""
Idea 1: WaveRec_SGW
Bi-Spectral Graph Wavelet Frame for Joint Topology-Feature Co-Denoising in Multimodal Recommendation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_ops import WaveRecBase, chebyshev_wavelet_bands


class WaveRec_SGW(WaveRecBase):
    """
    Extends WaveRec with:
    1) Permutation-invariant Chebyshev Spectral Graph Wavelet Tight Frame over both
       the behavioral U-I graph and modality I-I semantic graphs.
    2) Wavelet Dirichlet Energy cross-domain coherence gating to co-denoise node features
       and attenuate false-positive high-frequency neighbor propagation.
    3) Multi-scale wavelet energy alignment regularization.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.sgw_order = int(config["sgw_order"]) if config["sgw_order"] is not None else 3
        self.sgw_scale = float(config["sgw_scale"]) if config["sgw_scale"] is not None else 0.15
        self.sgw_loss_weight = (
            float(config["sgw_loss_weight"]) if config["sgw_loss_weight"] is not None else 0.02
        )
        self.n_bands = 3  # [low_pass, mid_band, high_band]

        # Cross-domain (UI <-> II) coherence gates per scale and modality
        self.coh_gate_v = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
                for _ in range(self.n_bands)
            ]
        )
        self.coh_gate_t = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
                for _ in range(self.n_bands)
            ]
        )

        # Scale-aware attention router across the 3 graph wavelet scales
        self.scale_router = nn.Sequential(
            nn.Linear(self.embedding_dim * self.n_bands, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.n_bands),
        )
        self.sgw_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        nn.init.xavier_uniform_(self.sgw_proj.weight)
        nn.init.zeros_(self.sgw_proj.bias)

    def _compute_sgw_features(self, adj, backbone):
        # 1. Permutation-invariant Chebyshev spectral graph wavelets on U-I behavioral graph
        ego_ui = torch.cat([self.user_embedding.weight, self.item_id_embedding.weight], dim=0)
        ui_bands = chebyshev_wavelet_bands(adj, ego_ui, order=self.sgw_order)
        ui_item_bands = [b[self.n_users :] for b in ui_bands]

        # 2. Permutation-invariant Chebyshev spectral graph wavelets on modality I-I graphs
        v_item_init = backbone["image_item_init"]
        t_item_init = backbone["text_item_init"]
        v_bands = chebyshev_wavelet_bands(self.image_adj_v9, v_item_init, order=self.sgw_order)
        t_bands = chebyshev_wavelet_bands(self.text_adj_v9, t_item_init, order=self.sgw_order)

        # 3. Cross-domain coherence gating per wavelet scale (co-denoising topology & features)
        denoised_item_bands = []
        v_band_energies = []
        t_band_energies = []
        ui_band_energies = []

        for j in range(self.n_bands):
            ui_j = ui_item_bands[j]
            v_j = v_bands[j]
            t_j = t_bands[j]

            gate_v = self.coh_gate_v[j](ui_j * v_j)
            gate_t = self.coh_gate_t[j](ui_j * t_j)
            denoised_v = gate_v * v_j
            denoised_t = gate_t * t_j

            denoised_item_bands.append(0.5 * (denoised_v + denoised_t) + 0.5 * ui_j)
            v_band_energies.append((v_j * v_j).sum(dim=-1))
            t_band_energies.append((t_j * t_j).sum(dim=-1))
            ui_band_energies.append((ui_j * ui_j).sum(dim=-1))

        # 4. Scale-aware routing over multi-scale denoised item graph wavelets
        stacked_item = torch.stack(denoised_item_bands, dim=1)  # [n_items, 3, d]
        router_logits = self.scale_router(torch.cat(denoised_item_bands, dim=-1))  # [n_items, 3]
        router_weights = torch.softmax(router_logits, dim=-1).unsqueeze(-1)  # [n_items, 3, 1]
        sgw_item_embeds = self.sgw_proj((stacked_item * router_weights).sum(dim=1))

        # Propagate denoised multi-scale item graph wavelets to user side via normalized R
        sgw_user_embeds = torch.sparse.mm(self.R, sgw_item_embeds)
        sgw_all_embeds = torch.cat([sgw_user_embeds, sgw_item_embeds], dim=0)

        # Normalized scale energy distributions for Dirichlet energy alignment
        eps = 1e-8
        e_v = torch.stack(v_band_energies, dim=-1)
        e_t = torch.stack(t_band_energies, dim=-1)
        e_ui = torch.stack(ui_band_energies, dim=-1)
        p_v = e_v / (e_v.sum(dim=-1, keepdim=True) + eps)
        p_t = e_t / (e_t.sum(dim=-1, keepdim=True) + eps)
        p_ui = e_ui / (e_ui.sum(dim=-1, keepdim=True) + eps)

        return sgw_all_embeds, p_v, p_t, p_ui

    def forward(self, adj, train=False):
        backbone = self.forward_waverec_backbone(adj)
        sgw_all_embeds, p_v, p_t, p_ui = self._compute_sgw_features(adj, backbone)

        all_embeds = backbone["all_embeds"] + self.sgw_scale * sgw_all_embeds
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (
                all_users,
                all_items,
                backbone["side_embeds"],
                backbone["content_embeds"],
                backbone["low_freq_interest"],
                backbone["high_freq_interest"],
                p_v,
                p_t,
                p_ui,
            )
        return all_users, all_items

    def calculate_loss(self, interaction):
        (
            ua_embeddings,
            ia_embeddings,
            side_embeds,
            content_embeds,
            low_freq_interest,
            high_freq_interest,
            p_v,
            p_t,
            p_ui,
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

        pos_items = interaction[1]
        # Wavelet Dirichlet Energy Consistency across visual, textual, and behavioral scales
        energy_align_loss = (
            F.mse_loss(p_v[pos_items], p_t[pos_items])
            + 0.5 * F.mse_loss(p_v[pos_items], p_ui[pos_items])
            + 0.5 * F.mse_loss(p_t[pos_items], p_ui[pos_items])
        )

        return base_loss + self.sgw_loss_weight * energy_align_loss


waverec_sgw = WaveRec_SGW
