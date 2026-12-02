# coding: utf-8
"""
Idea 4: WaveRec_Bridge
Inductive Content-to-Collaborative Spectral Neural Transport for Cold-Start Generalization.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_ops import WaveRecBase


class WaveRec_Bridge(WaveRecBase):
    """
    Extends WaveRec with:
    1) Native Stage-1 Content Spectral Extractor applying real FFT directly on raw visual
       and textual features split into M=3 frequency bands (Low, Mid, High).
    2) Low-rank Hyper-Spectral Neural Transport Operator T_theta predicting collaborative
       U-I graph spectral bands purely from content spectra (enabling inductive generalization).
    3) Degree-uncertainty cold-start gate + Sliced Wasserstein Spectral Optimal Transport loss.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.bridge_bands = 3
        self.bridge_rank = int(config["bridge_rank"]) if config["bridge_rank"] is not None else 16
        self.bridge_scale = float(config["bridge_scale"]) if config["bridge_scale"] is not None else 0.15
        self.sot_weight = float(config["sot_weight"]) if config["sot_weight"] is not None else 0.05
        self.sot_projections = (
            int(config["sot_projections"]) if config["sot_projections"] is not None else 32
        )
        self.cold_d0 = float(config["cold_d0"]) if config["cold_d0"] is not None else 10.0

        # Compute degree-based cold-start uncertainty prior tau_cold = 1 / (1 + deg / d0)
        inter_csr = self.interaction_matrix.tocsr()
        user_deg = np.asarray(inter_csr.sum(axis=1)).reshape(-1).astype(np.float32)
        item_deg = np.asarray(inter_csr.sum(axis=0)).reshape(-1).astype(np.float32)
        user_tau = 1.0 / (1.0 + torch.from_numpy(user_deg).to(self.device) / self.cold_d0)
        item_tau = 1.0 / (1.0 + torch.from_numpy(item_deg).to(self.device) / self.cold_d0)
        self.register_buffer("user_cold_tau", user_tau.unsqueeze(-1))
        self.register_buffer("item_cold_tau", item_tau.unsqueeze(-1))

        # Native raw-feature real FFT band extractors (preserving raw spectral structure)
        self.v_spec_projs = nn.ModuleList()
        if self.v_feat is not None:
            v_bins = self.v_feat.shape[1] // 2 + 1
            self.v_splits = self._compute_3_splits(v_bins)
            for s, e in self.v_splits:
                self.v_spec_projs.append(nn.Linear((e - s) * 2, self.embedding_dim))

        self.t_spec_projs = nn.ModuleList()
        if self.t_feat is not None:
            t_bins = self.t_feat.shape[1] // 2 + 1
            self.t_splits = self._compute_3_splits(t_bins)
            for s, e in self.t_splits:
                self.t_spec_projs.append(nn.Linear((e - s) * 2, self.embedding_dim))

        # Modality mixing logits per band
        self.band_mod_logits = nn.Parameter(torch.zeros(self.bridge_bands, 2))

        # Low-rank Hyper-Spectral Neural Transport Kernel K_{mn} across M=3 bands
        self.transport_attn_q = nn.Parameter(torch.randn(self.bridge_bands, self.bridge_rank) * 0.1)
        self.transport_attn_k = nn.Parameter(torch.randn(self.bridge_bands, self.bridge_rank) * 0.1)
        self.rank_bases = nn.Parameter(torch.randn(self.bridge_rank, self.embedding_dim) * 0.05 + 1.0)
        self.rank_weights = nn.Parameter(torch.ones(self.bridge_rank) / self.bridge_rank)
        self.transport_mlp = nn.Linear(self.embedding_dim, self.embedding_dim)

        # Learnable modulation on degree cold-start gate
        self.cold_gate_net = nn.Sequential(
            nn.Linear(self.embedding_dim * 2 + 1, self.embedding_dim),
            nn.Sigmoid(),
        )

    @staticmethod
    def _compute_3_splits(total_bins):
        b1 = max(1, total_bins // 3)
        b2 = max(b1 + 1, (2 * total_bins) // 3)
        return [(0, b1), (b1, b2), (b2, total_bins)]

    def _extract_native_content_bands(self):
        v_bands = None
        if self.v_feat is not None:
            v_fft = torch.fft.rfft(self.image_embedding.weight, dim=-1, norm="ortho")
            v_bands = []
            for idx, (s, e) in enumerate(self.v_splits):
                sl = v_fft[:, s:e]
                feat = torch.cat([sl.real, sl.imag], dim=-1)
                v_bands.append(F.gelu(self.v_spec_projs[idx](feat)))

        t_bands = None
        if self.t_feat is not None:
            t_fft = torch.fft.rfft(self.text_embedding.weight, dim=-1, norm="ortho")
            t_bands = []
            for idx, (s, e) in enumerate(self.t_splits):
                sl = t_fft[:, s:e]
                feat = torch.cat([sl.real, sl.imag], dim=-1)
                t_bands.append(F.gelu(self.t_spec_projs[idx](feat)))

        content_bands = []
        for m in range(self.bridge_bands):
            if v_bands is not None and t_bands is not None:
                w = torch.softmax(self.band_mod_logits[m], dim=0)
                content_bands.append(w[0] * v_bands[m] + w[1] * t_bands[m])
            elif v_bands is not None:
                content_bands.append(v_bands[m])
            else:
                content_bands.append(t_bands[m])
        return content_bands  # List of 3 [n_items, d]

    @staticmethod
    def _extract_collaborative_bands(ui_layers):
        # Extract 3 collaborative graph spectral bands from propagation trajectory
        e0 = ui_layers[0]
        e1 = ui_layers[1] if len(ui_layers) > 1 else e0
        e_last = ui_layers[-1]
        c_low = torch.stack(ui_layers[1:], dim=1).mean(dim=1) if len(ui_layers) > 1 else e0
        c_mid = e1 - e_last
        c_high = e0 - e1
        return [c_low, c_mid, c_high]

    def _transport_operator(self, content_bands):
        # Low-rank cross-band spectral transport kernel K_{mn}
        scores = torch.matmul(self.transport_attn_q, self.transport_attn_k.transpose(0, 1)) / (
            self.bridge_rank ** 0.5
        )
        attn_mn = torch.softmax(scores, dim=-1)  # [M, M]
        diag_filter = torch.matmul(torch.softmax(self.rank_weights, dim=0), self.rank_bases)  # [d]

        transported = []
        for m in range(self.bridge_bands):
            mixed = sum(attn_mn[m, n] * content_bands[n] for n in range(self.bridge_bands))
            transported.append(self.transport_mlp(mixed * diag_filter))
        return transported

    def _sliced_wasserstein_loss(self, source, target):
        # Project onto P random unit directions on S^{d-1} and compute 1D W2 distance
        dirs = torch.randn(source.shape[-1], self.sot_projections, device=source.device)
        dirs = F.normalize(dirs, dim=0)
        proj_s, _ = torch.sort(torch.matmul(source, dirs), dim=0)
        proj_t, _ = torch.sort(torch.matmul(target, dirs), dim=0)
        sw_dist = F.mse_loss(proj_s, proj_t)
        cos_align = (1.0 - F.cosine_similarity(source, target, dim=-1)).mean()
        return sw_dist + 0.25 * cos_align

    def forward(self, adj, train=False):
        backbone = self.forward_waverec_backbone(adj)
        content_bands = self._extract_native_content_bands()
        transported_item_bands = self._transport_operator(content_bands)
        collab_all_bands = self._extract_collaborative_bands(backbone["ui_layers"])
        collab_item_bands = [b[self.n_users :] for b in collab_all_bands]

        # Inductive transported item representation and propagated user representation
        trans_item = sum(transported_item_bands) / float(self.bridge_bands)
        trans_user = torch.sparse.mm(self.R, trans_item)
        trans_all = torch.cat([trans_user, trans_item], dim=0)

        tau_all = torch.cat([self.user_cold_tau, self.item_cold_tau], dim=0)
        gate_cold = self.cold_gate_net(torch.cat([backbone["all_embeds"], trans_all, tau_all], dim=-1))
        bridge_embeds = (0.5 + 0.5 * tau_all) * gate_cold * trans_all

        all_embeds = backbone["all_embeds"] + self.bridge_scale * bridge_embeds
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (
                all_users,
                all_items,
                backbone["side_embeds"],
                backbone["content_embeds"],
                backbone["low_freq_interest"],
                backbone["high_freq_interest"],
                transported_item_bands,
                collab_item_bands,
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
            transported_item_bands,
            collab_item_bands,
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
        sot_loss = sum(
            self._sliced_wasserstein_loss(
                transported_item_bands[m][pos_items], collab_item_bands[m][pos_items].detach()
            )
            for m in range(self.bridge_bands)
        ) / float(self.bridge_bands)

        return base_loss + self.sot_weight * sot_loss


waverec_bridge = WaveRec_Bridge
