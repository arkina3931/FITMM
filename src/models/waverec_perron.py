# coding: utf-8
"""
Idea 3: WaveRec_Perron
Perron-Frobenius Subspace Spectral Deflation & Spectral-Entropy Calibrated Top-K Ranking.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_ops import WaveRecBase


class WaveRec_Perron(WaveRecBase):
    """
    Extends WaveRec with:
    1) Closed-form O(|E|) Perron-Frobenius popularity eigenvector deflation
       P_def(X) = A_hat X - u1 (u1^T A_hat X), removing the lambda_1=1 popularity subspace
       that causes popular items to overshadow niche items in GCN propagation.
    2) K-order Jacobi orthogonal polynomial filter bank over the deflated operator to
       extract multi-scale niche interest subspaces.
    3) Per-node Spectral Entropy preference routing + popularity-calibrated niche ranking loss.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.jacobi_order = int(config["jacobi_order"]) if config["jacobi_order"] is not None else 3
        self.jacobi_alpha = float(config["jacobi_alpha"]) if config["jacobi_alpha"] is not None else 0.5
        self.jacobi_beta = float(config["jacobi_beta"]) if config["jacobi_beta"] is not None else 0.5
        self.perron_scale = float(config["perron_scale"]) if config["perron_scale"] is not None else 0.15
        self.perron_rank_weight = (
            float(config["perron_rank_weight"]) if config["perron_rank_weight"] is not None else 0.05
        )
        self.pop_gamma = float(config["pop_gamma"]) if config["pop_gamma"] is not None else 1.0

        # Exact closed-form Perron eigenvector u1 proportional to sqrt(degree)
        inter_csr = self.interaction_matrix.tocsr()
        user_deg = np.asarray(inter_csr.sum(axis=1)).reshape(-1).astype(np.float32)
        item_deg = np.asarray(inter_csr.sum(axis=0)).reshape(-1).astype(np.float32)
        all_deg = np.concatenate([user_deg, item_deg], axis=0)
        sqrt_deg = torch.from_numpy(np.sqrt(all_deg + 1e-6)).to(self.device)
        u1 = sqrt_deg / (torch.norm(sqrt_deg, p=2) + 1e-12)
        self.register_buffer("u1", u1.unsqueeze(-1))  # [N_users + N_items, 1]

        item_u1 = u1[self.n_users :]
        self.register_buffer("item_pop_ratio", item_u1 / (item_u1.max() + 1e-12))

        # Learnable Jacobi polynomial combination weights and subspace projections
        self.jacobi_weights = nn.Parameter(torch.ones(self.jacobi_order + 1) / (self.jacobi_order + 1))
        self.pop_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.niche_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.entropy_router = nn.Sequential(
            nn.Linear(self.embedding_dim * 2 + 1, self.embedding_dim),
            nn.Sigmoid(),
        )
        nn.init.xavier_uniform_(self.pop_proj.weight)
        nn.init.xavier_uniform_(self.niche_proj.weight)
        nn.init.zeros_(self.pop_proj.bias)
        nn.init.zeros_(self.niche_proj.bias)

    def _perron_deflated_mm(self, adj, x):
        ax = torch.sparse.mm(adj, x)
        return ax - self.u1 * torch.matmul(self.u1.transpose(0, 1), ax)

    def _jacobi_niche_filter(self, adj, x0):
        # Project initial signal onto orthogonal complement of Perron popularity subspace
        j0 = x0 - self.u1 * torch.matmul(self.u1.transpose(0, 1), x0)
        bases = [j0]

        if self.jacobi_order >= 1:
            a, b = self.jacobi_alpha, self.jacobi_beta
            px0 = self._perron_deflated_mm(adj, j0)
            j1 = 0.5 * (a - b) * j0 + 0.5 * (a + b + 2.0) * px0
            bases.append(j1)

        for k in range(2, self.jacobi_order + 1):
            a, b = self.jacobi_alpha, self.jacobi_beta
            denom = 2.0 * k * (k + a + b) * (2.0 * k + a + b - 2.0)
            c1 = (2.0 * k + a + b - 1.0) * (2.0 * k + a + b) * (2.0 * k + a + b - 2.0) / denom
            c0 = (2.0 * k + a + b - 1.0) * (a * a - b * b) / denom
            c2 = 2.0 * (k + a - 1.0) * (k + b - 1.0) * (2.0 * k + a + b) / denom
            px_prev = self._perron_deflated_mm(adj, bases[-1])
            jk = c1 * px_prev + c0 * bases[-1] - c2 * bases[-2]
            bases.append(jk)

        return bases

    def _compute_perron_subspaces(self, adj, backbone):
        content_embeds = backbone["content_embeds"]
        side_embeds = backbone["side_embeds"]

        # Mainstream Perron component: projection onto u1 + low-order collaborative component
        perron_proj = self.u1 * torch.matmul(self.u1.transpose(0, 1), content_embeds)
        z_pop = self.pop_proj(perron_proj)

        # Deflated Jacobi multi-band niche component
        x0 = backbone["ui_layers"][0] + side_embeds
        jacobi_bases = self._jacobi_niche_filter(adj, x0)
        band_w = torch.softmax(self.jacobi_weights, dim=0)
        z_niche_raw = sum(w * b for w, b in zip(band_w, jacobi_bases))
        z_niche = self.niche_proj(z_niche_raw)

        # Normalized spectral entropy over Perron + Jacobi bands per node
        eps = 1e-8
        energies = [(perron_proj * perron_proj).sum(dim=-1)] + [
            (b * b).sum(dim=-1) for b in jacobi_bases
        ]
        e_stack = torch.stack(energies, dim=-1)  # [N, K+2]
        probs = e_stack / (e_stack.sum(dim=-1, keepdim=True) + eps)
        entropy = -(probs * torch.log(probs + eps)).sum(dim=-1, keepdim=True)
        norm_entropy = entropy / max(float(np.log(len(energies))), 1.0)

        # Spectral-entropy conditioned router mixing mainstream and niche representations
        gate = self.entropy_router(torch.cat([z_pop, z_niche, norm_entropy], dim=-1))
        perron_embeds = gate * z_niche + (1.0 - gate) * z_pop
        return perron_embeds, z_niche

    def forward(self, adj, train=False):
        backbone = self.forward_waverec_backbone(adj)
        perron_embeds, z_niche = self._compute_perron_subspaces(adj, backbone)

        all_embeds = backbone["all_embeds"] + self.perron_scale * perron_embeds
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (
                all_users,
                all_items,
                backbone["side_embeds"],
                backbone["content_embeds"],
                backbone["low_freq_interest"],
                backbone["high_freq_interest"],
                z_niche,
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
            z_niche,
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

        # Frequency-calibrated niche margin ranking loss (amplifies long-tail positive gradients)
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]
        z_niche_u, z_niche_i = torch.split(z_niche, [self.n_users, self.n_items], dim=0)
        pos_niche_score = (z_niche_u[users] * z_niche_i[pos_items]).sum(dim=-1)
        neg_niche_score = (z_niche_u[users] * z_niche_i[neg_items]).sum(dim=-1)

        inv_pop_weight = torch.pow(
            (1.0 - self.item_pop_ratio[pos_items]).clamp(min=0.1, max=1.0), self.pop_gamma
        )
        perron_rank_loss = -torch.mean(inv_pop_weight * F.logsigmoid(pos_niche_score - neg_niche_score))

        return base_loss + self.perron_rank_weight * perron_rank_loss


waverec_perron = WaveRec_Perron
