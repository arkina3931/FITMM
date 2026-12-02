# coding: utf-8
"""
Idea 5: WaveRec_Polar
Hermitian Polar Amplitude-Phase Disentanglement & Counterfactual Spectral Intervention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_ops import WaveRecBase


class WaveRec_Polar(WaveRecBase):
    """
    Extends WaveRec with:
    1) Hermitian-preserving Polar Amplitude-Phase Disentangler on rfft spectra:
       separates Amplitude (style/environment intensity) from Unit Phase Phasor (causal semantics),
       guaranteeing strictly real-valued irfft reconstruction without discarding imaginary info.
    2) Cross-Modal Phase-Locking Attention modulating amplitude by frequency-wise phase coherence.
    3) Counterfactual Amplitude-Spectrum Mixup & Phase-Corrupted Hard Negative ranking invariance loss.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.polar_scale = float(config["polar_scale"]) if config["polar_scale"] is not None else 0.15
        self.cf_weight = float(config["cf_weight"]) if config["cf_weight"] is not None else 0.02
        self.freq_bins = self.embedding_dim // 2 + 1
        self.f_cut = max(1, self.freq_bins // 2)

        # Coherence-guided real amplitude modulation filter (preserves Hermitian conjugate symmetry)
        self.amp_modulator = nn.Sequential(
            nn.Linear(self.freq_bins * 3, self.freq_bins),
            nn.GELU(),
            nn.Linear(self.freq_bins, self.freq_bins),
            nn.Sigmoid(),
        )
        self.polar_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        nn.init.xavier_uniform_(self.polar_proj.weight)
        nn.init.zeros_(self.polar_proj.bias)

    @staticmethod
    def _polar_decompose(x, eps=1e-8):
        spec = torch.fft.rfft(x, dim=-1, norm="ortho")
        amp = torch.sqrt(spec.real * spec.real + spec.imag * spec.imag + eps)
        phasor_re = spec.real / amp
        phasor_im = spec.imag / amp
        return amp, phasor_re, phasor_im

    def _polar_reconstruct(self, amp, phasor_re, phasor_im):
        complex_spec = torch.complex(amp * phasor_re, amp * phasor_im)
        return torch.fft.irfft(complex_spec, n=self.embedding_dim, dim=-1, norm="ortho")

    def _compute_polar_features(self, backbone):
        v_emb = backbone["image_embedding"]
        t_emb = backbone["text_embedding"]

        amp_v, re_v, im_v = self._polar_decompose(v_emb)
        amp_t, re_t, im_t = self._polar_decompose(t_emb)

        # Frequency-wise phase coherence: cos(Phi_v - Phi_t) in [-1, 1]
        phase_coh = re_v * re_t + im_v * im_t

        # Cross-modal phase-locked causal unit phasor
        sum_re = re_v + re_t
        sum_im = im_v + im_t
        sum_norm = torch.sqrt(sum_re * sum_re + sum_im * sum_im + 1e-8)
        fused_re = sum_re / sum_norm
        fused_im = sum_im / sum_norm

        # Phase-coherence-guided amplitude modulation (strictly real & nonnegative)
        amp_gate = self.amp_modulator(torch.cat([amp_v, amp_t, phase_coh], dim=-1))
        fused_amp = amp_gate * 0.5 * (amp_v + amp_t)

        item_polar_raw = self._polar_reconstruct(fused_amp, fused_re, fused_im)
        item_polar = self.polar_proj(item_polar_raw)
        user_polar = torch.sparse.mm(self.R, item_polar)
        polar_all = torch.cat([user_polar, item_polar], dim=0)

        return polar_all, item_polar, fused_amp, fused_re, fused_im

    def forward(self, adj, train=False):
        backbone = self.forward_waverec_backbone(adj)
        polar_all, item_polar, fused_amp, fused_re, fused_im = self._compute_polar_features(backbone)

        all_embeds = backbone["all_embeds"] + self.polar_scale * polar_all
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (
                all_users,
                all_items,
                backbone["side_embeds"],
                backbone["content_embeds"],
                backbone["low_freq_interest"],
                backbone["high_freq_interest"],
                item_polar,
                fused_amp,
                fused_re,
                fused_im,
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
            item_polar,
            fused_amp,
            fused_re,
            fused_im,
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

        users, pos_items = interaction[0], interaction[1]
        batch_size = pos_items.shape[0]
        perm = torch.randperm(batch_size, device=pos_items.device)
        donor_items = pos_items[perm]

        amp_i = fused_amp[pos_items]
        amp_j = fused_amp[donor_items]
        re_i, im_i = fused_re[pos_items], fused_im[pos_items]
        re_j, im_j = fused_re[donor_items], fused_im[donor_items]

        # Counterfactual Positive: preserve causal phase + low-freq amplitude, swap high-freq env amplitude
        amp_cf_pos = torch.cat([amp_i[:, : self.f_cut], amp_j[:, self.f_cut :]], dim=-1)
        h_cf_pos = self.polar_proj(self._polar_reconstruct(amp_cf_pos, re_i, im_i))

        # Phase-Corrupted Hard Negative: preserve amplitude, corrupt semantic phase with donor phase
        h_cf_neg = self.polar_proj(self._polar_reconstruct(amp_i, re_j, im_j))

        # Causal counterfactual invariance + semantic phase ranking margin
        inv_loss = F.mse_loss(item_polar[pos_items], h_cf_pos)
        u_emb = ua_embeddings[users]
        pos_cf_score = (u_emb * h_cf_pos).sum(dim=-1)
        neg_cf_score = (u_emb * h_cf_neg).sum(dim=-1)
        cf_rank_loss = -torch.mean(F.logsigmoid(pos_cf_score - neg_cf_score))

        return base_loss + self.cf_weight * (inv_loss + 0.5 * cf_rank_loss)


waverec_polar = WaveRec_Polar
