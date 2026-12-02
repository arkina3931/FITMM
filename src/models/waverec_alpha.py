# coding: utf-8

"""
WaveRec: An Enhanced Multimodal Recommendation Model.
Implements the core model architecture with multi-scale wavelet representation learning and adaptive user interest modeling.

Author: Orange
Created: 2025-05-25
Update: 2026-10-25
"""


import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from pytorch_wavelets import DWT1DForward
from models.MMWA import MMWaveletAlignModule
from models.MMWI import MultiModalWaveletInterestAttention
from utils.utils import build_sim, build_knn_normalized_graph


class WaveRec_alpha(GeneralRecommender):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.sparse = True
        self.cl_loss1 = config['cl_loss1']
        self.cl_loss2 = config['cl_loss2']
        self.cl_loss3 = config['cl_loss3'] if 'cl_loss3' in config else None
        self.n_ui_layers = config['n_ui_layers']
        self.embedding_dim = config['embedding_size']
        self.n_layers = config['n_layers']
        self.reg_weight = config['reg_weight']
        self.image_knn_k = config['image_knn_k']
        self.text_knn_k = config['text_knn_k']
        self.fusion_knn_k = config['fusion_knn_k']
        self.dropout_rate = config['dropout_rate']
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.MMWA = config['MMWA']
        self.MMWI = config['MMWI']
        self.MMCL = config['MMCL']
        self.temperature = config['temperature']

        self.freq_loss_dwt = DWT1DForward(
            J=1, mode='zero', wave='db1').to(self.device)
        self.lambda_low = 1.0
        self.lambda_high = 0.1

        self.multimodal_multiscale_wavelet_align = MMWaveletAlignModule(
            wavelet='db4', level=3)
        self.mm_wavelet_interest_aware = MultiModalWaveletInterestAttention(
            embed_dim=self.embedding_dim, wavelet_name='db1', decomp_level=1)

        self.interaction_matrix = dataset.inter_matrix(
            form='coo').astype(np.float32)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        image_adj_file = os.path.join(
            dataset_path, 'image_adj_{}_{}.pt'.format(self.image_knn_k, self.sparse))
        text_adj_file = os.path.join(
            dataset_path, 'text_adj_{}_{}.pt'.format(self.text_knn_k, self.sparse))
        self.fusion_adj_file = os.path.join(
            dataset_path, 'fusion_adj_{}_{}.pt'.format(self.fusion_knn_k, self.sparse))

        self.norm_adj = self.get_adj_mat()
        self.R_sprse_mat = self.R
        self.R = self.sparse_mx_to_torch_sparse_tensor(
            self.R).float().to(self.device)
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(
            self.norm_adj).float().to(self.device)

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(
                self.v_feat, freeze=False)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(
                    image_adj_file, map_location=self.device, weights_only=True)
            else:
                image_adj = build_sim(self.image_embedding.weight.detach())
                image_adj = build_knn_normalized_graph(
                    image_adj, topk=self.image_knn_k, is_sparse=self.sparse,
                    norm_type='sym')
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.to(self.device)

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(
                self.t_feat, freeze=False)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(
                    text_adj_file, map_location=self.device, weights_only=True)
            else:
                text_adj = build_sim(self.text_embedding.weight.detach())
                text_adj = build_knn_normalized_graph(
                    text_adj, topk=self.text_knn_k, is_sparse=self.sparse,
                    norm_type='sym')
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.to(self.device)

        if self.v_feat is not None:
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        if self.t_feat is not None:
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.query_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False))
        self.query_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False))
        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_f = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_fusion_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())

        def option(name, default):
            value = config[name] if name in config else None
            return default if value is None else value

        self.add_self_loop = bool(option('add_self_loop', False))
        self.side_scale = float(option('side_scale', 1.0))
        self.fusion_mode = str(option('fusion_mode', 'orig')).lower()
        if self.fusion_mode not in ('avg', 'orig'):
            raise ValueError("fusion_mode must be 'avg' or 'orig'")

        self.use_lora = bool(option('use_lora', False))
        self.freq_align_weight = float(option('freq_align_weight', 0.05))
        self.mmwa_scale = float(option('mmwa_scale', 1.0))
        self.mmwi_scale = float(option('mmwi_scale', 1.0))
        self.mmwa_required = bool(option('mmwa_required', False))
        self.mmwi_required = bool(option('mmwi_required', False))
        self.mcl_scale = float(option('mcl_scale', 0.0))
        self.use_image_view = bool(option('use_image_view', True))
        self.use_text_view = bool(option('use_text_view', True))
        self.use_fusion_view = bool(option('use_fusion_view', True))
        self.behavior_pop_weight = bool(option('behavior_pop_weight', True))

        if self.use_lora:
            try:
                self.multimodal_multiscale_wavelet_align = \
                    MMWaveletAlignModule(
                        wavelet='db4', level=3, lora=True).to(self.device)
            except TypeError:
                self.multimodal_multiscale_wavelet_align = \
                    MMWaveletAlignModule(
                        wavelet='db4', level=3).to(self.device)

        self.candidate_topk = int(option('candidate_topk', 200))
        self.behavior_weight = float(option('behavior_weight', 0.5))
        self.behavior_topk = int(option('behavior_topk', 1000))
        self.behavior_min_cooccurrence = int(
            option('behavior_min_cooccurrence', 2))
        self.behavior_popularity_alpha = float(
            option('behavior_popularity_alpha', 0.25))
        self.behavior_shrinkage = float(option('behavior_shrinkage', 0.0))
        self.behavior_clip = float(option('behavior_clip', 3.0))
        self.calibration_scale = str(
            option('calibration_scale', 'raw')).lower()
        self.exclude_history_candidates = bool(
            option('exclude_history_candidates', True))
        self.preserve_candidate_set = bool(
            option('preserve_candidate_set', True))

        if self.candidate_topk < 1 or self.behavior_topk < 1:
            raise ValueError('candidate_topk and behavior_topk must be positive')
        if self.behavior_weight < 0 or self.behavior_min_cooccurrence < 1:
            raise ValueError('Invalid behavior calibration options')
        if not 0 <= self.behavior_popularity_alpha <= 1:
            raise ValueError('behavior_popularity_alpha must be in [0, 1]')
        if not (self.use_image_view or self.use_text_view or self.use_fusion_view):
            raise ValueError('At least one modality view must be enabled')
        if self.freq_align_weight < 0:
            raise ValueError('freq_align_weight must be nonnegative')

        if hasattr(self, 'image_original_adj') and hasattr(
                self, 'text_original_adj'):
            image_adj = self.image_original_adj
            text_adj = self.text_original_adj
            if self.add_self_loop:
                image_adj = self._add_self_loops(image_adj)
                text_adj = self._add_self_loops(text_adj)
            self.image_adj_v9 = image_adj
            self.text_adj_v9 = text_adj
            fusion = (self.image_adj_v9 + self.text_adj_v9).coalesce() * 0.5
            self.fusion_adj_v9 = self._sym_normalize(fusion)
        else:
            self.image_adj_v9 = getattr(self, 'image_original_adj', None)
            self.text_adj_v9 = getattr(self, 'text_original_adj', None)
            self.fusion_adj_v9 = None

        train = self.interaction_matrix.tocsr().astype(np.float32)
        train.sum_duplicates()
        train.data[:] = 1.0
        train.eliminate_zeros()
        self.train_history = train
        self.behavior_similarity = self._build_behavior_similarity(
            train, self.behavior_topk, self.behavior_min_cooccurrence,
            self.behavior_popularity_alpha, self.behavior_shrinkage,
            self.behavior_pop_weight)

    def get_adj_mat(self):
        adj_mat = sp.dok_matrix(
            (self.n_users + self.n_items, self.n_users + self.n_items),
            dtype=np.float32)
        adj_mat = adj_mat.tolil()
        interaction = self.interaction_matrix.tolil()
        adj_mat[:self.n_users, self.n_users:] = interaction
        adj_mat[self.n_users:, :self.n_users] = interaction.T
        adj_mat = adj_mat.todok()

        rowsum = np.array(adj_mat.sum(1))
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.0
        d_mat_inv = sp.diags(d_inv)
        norm_adj = d_mat_inv.dot(adj_mat).dot(d_mat_inv).tocoo()
        norm_adj = norm_adj.tolil()
        self.R = norm_adj[:self.n_users, self.n_users:]
        return norm_adj.tocsr()

    @staticmethod
    def sparse_mx_to_torch_sparse_tensor(sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape).coalesce()

    @staticmethod
    def _add_self_loops(adj):
        adj = adj.coalesce()
        n_items = adj.size(0)
        diagonal = torch.arange(n_items, device=adj.device)
        eye = torch.sparse_coo_tensor(
            torch.stack([diagonal, diagonal]),
            torch.ones(n_items, device=adj.device),
            (n_items, n_items)).coalesce()
        return (adj + eye).coalesce()

    @staticmethod
    def _sym_normalize(adj):
        adj = adj.coalesce()
        rows, columns = adj.indices()
        values = adj.values()
        degree = values.new_zeros(adj.size(0)).scatter_add_(0, rows, values)
        inverse = degree.clamp_min(1e-12).rsqrt()
        normalized = values * inverse[rows] * inverse[columns]
        return torch.sparse_coo_tensor(
            adj.indices(), normalized, adj.shape,
            device=values.device).coalesce()

    @staticmethod
    def _prune_topk(matrix, topk):
        matrix = matrix.tocsr()
        if topk >= matrix.shape[1]:
            return matrix
        indptr, indices, values = [0], [], []
        for row in range(matrix.shape[0]):
            start, stop = matrix.indptr[row], matrix.indptr[row + 1]
            row_values = matrix.data[start:stop]
            row_indices = matrix.indices[start:stop]
            if row_values.size > topk:
                keep = np.argpartition(row_values, -topk)[-topk:]
                keep = keep[np.argsort(row_indices[keep])]
                row_values, row_indices = row_values[keep], row_indices[keep]
            values.append(row_values)
            indices.append(row_indices)
            indptr.append(indptr[-1] + row_values.size)
        data = np.concatenate(values) if values else np.empty(0, dtype=np.float32)
        columns = np.concatenate(indices) if indices else np.empty(0, dtype=np.int32)
        return sp.csr_matrix(
            (data, columns, np.asarray(indptr)),
            shape=matrix.shape, dtype=np.float32)

    @classmethod
    def _build_behavior_similarity(cls, train, topk, min_cooccurrence=2,
                                   popularity_alpha=0.25, shrinkage=0.0,
                                   pop_weight=True):
        popularity = np.asarray(train.sum(axis=0)).reshape(-1).astype(np.float32)
        cooccurrence = (train.T @ train).astype(np.float32).tocsr()
        cooccurrence.setdiag(0.0)
        cooccurrence.eliminate_zeros()
        cooccurrence.data[cooccurrence.data < min_cooccurrence] = 0.0
        cooccurrence.eliminate_zeros()
        if shrinkage:
            counts = cooccurrence.data.copy()
            cooccurrence.data *= counts / (counts + shrinkage)
        if pop_weight:
            candidate_norm = np.zeros_like(popularity)
            history_norm = np.zeros_like(popularity)
            np.divide(1.0, np.power(popularity, popularity_alpha),
                      out=candidate_norm, where=popularity > 0)
            np.divide(1.0, np.power(popularity, 1.0 - popularity_alpha),
                      out=history_norm, where=popularity > 0)
            similarity = cooccurrence.multiply(
                candidate_norm[:, None]).multiply(history_norm[None, :]).tocsr()
        else:
            similarity = cooccurrence
        similarity = cls._prune_topk(similarity, min(topk, train.shape[1]))
        similarity.sort_indices()
        return similarity

    @staticmethod
    def _gather_csr_rows(matrix, columns):
        matrix = matrix.tocsr()
        matrix.sort_indices()
        output = np.zeros(columns.shape, dtype=np.float32)
        for row in range(columns.shape[0]):
            start, stop = matrix.indptr[row], matrix.indptr[row + 1]
            if start == stop:
                continue
            present, values = matrix.indices[start:stop], matrix.data[start:stop]
            positions = np.searchsorted(present, columns[row])
            clipped = positions.clip(max=present.size - 1)
            valid = (positions < present.size) & (present[clipped] == columns[row])
            output[row, valid] = values[positions[valid]]
        return output

    def _mask_history(self, scores, users):
        if not self.exclude_history_candidates:
            return scores
        masked = scores.clone()
        users_np = users.detach().cpu().numpy().astype(np.int64, copy=False)
        for row, user in enumerate(users_np):
            start, stop = self.train_history.indptr[user:user + 2]
            items = self.train_history.indices[start:stop]
            if items.size:
                index = torch.as_tensor(
                    items, device=scores.device, dtype=torch.long)
                masked[row, index] = -torch.inf
        return masked

    def _candidate_behavior(self, users, candidates):
        users_np = users.detach().cpu().numpy().astype(np.int64, copy=False)
        candidates_np = candidates.detach().cpu().numpy().astype(
            np.int64, copy=False)
        histories = self.train_history[users_np]
        evidence_rows = histories.dot(self.behavior_similarity.T).tocsr()
        evidence = self._gather_csr_rows(evidence_rows, candidates_np)
        history_size = np.maximum(
            np.diff(histories.indptr).astype(np.float32), 1.0)
        evidence = evidence / np.sqrt(history_size[:, None])
        evidence = torch.from_numpy(evidence).to(candidates.device)
        scale = evidence.std(
            dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        evidence = ((evidence - evidence.mean(dim=1, keepdim=True)) / scale).clamp(
            -self.behavior_clip, self.behavior_clip)
        return evidence

    def forward(self, adj, train=False):
        if self.v_feat is not None:
            image_feats = self.image_trs(self.image_embedding.weight)
        if self.t_feat is not None:
            text_feats = self.text_trs(self.text_embedding.weight)

        if self.MMWA:
            image_embedding, text_embedding, fusion_embedding = \
                self.multimodal_multiscale_wavelet_align(image_feats, text_feats)
            image_embedding = image_embedding * self.mmwa_scale
            text_embedding = text_embedding * self.mmwa_scale
            fusion_embedding = fusion_embedding * self.mmwa_scale
        else:
            image_embedding = image_feats
            text_embedding = text_feats
            fusion_embedding = torch.zeros_like(image_feats)

        image_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_v(image_embedding))
        text_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_t(text_embedding))
        fusion_item_embeds = torch.multiply(
            self.item_id_embedding.weight, self.gate_f(fusion_embedding))

        ego_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_id_embedding.weight], dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        content_embeds = torch.stack(all_embeddings, dim=1).mean(dim=1)

        zero_all = content_embeds.new_zeros(
            (self.n_users + self.n_items, self.embedding_dim))

        if self.use_image_view:
            if self.sparse:
                for _ in range(self.n_layers):
                    image_item_embeds = torch.sparse.mm(
                        self.image_adj_v9, image_item_embeds)
            else:
                for _ in range(self.n_layers):
                    image_item_embeds = torch.mm(
                        self.image_adj_v9, image_item_embeds)
            image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
            image_embeds = torch.cat(
                [image_user_embeds, image_item_embeds], dim=0)
        else:
            image_item_embeds = torch.zeros_like(image_item_embeds)
            image_embeds = zero_all

        if self.use_text_view:
            if self.sparse:
                for _ in range(self.n_layers):
                    text_item_embeds = torch.sparse.mm(
                        self.text_adj_v9, text_item_embeds)
            else:
                for _ in range(self.n_layers):
                    text_item_embeds = torch.mm(
                        self.text_adj_v9, text_item_embeds)
            text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
            text_embeds = torch.cat(
                [text_user_embeds, text_item_embeds], dim=0)
        else:
            text_item_embeds = torch.zeros_like(text_item_embeds)
            text_embeds = zero_all

        fusion_view_enabled = self.use_fusion_view and (
            self.MMWA or not self.mmwa_required)
        if fusion_view_enabled:
            if self.fusion_mode == 'orig':
                fusion_adj = (torch.sqrt(
                    self.text_adj_v9 * self.text_adj_v9
                    + self.image_adj_v9 * self.image_adj_v9) / 2)
            else:
                fusion_adj = self.fusion_adj_v9
            if self.sparse:
                for _ in range(self.n_layers):
                    fusion_item_embeds = torch.sparse.mm(
                        fusion_adj, fusion_item_embeds)
            else:
                for _ in range(self.n_layers):
                    fusion_item_embeds = torch.mm(
                        fusion_adj, fusion_item_embeds)
            fusion_user_embeds = torch.sparse.mm(self.R, fusion_item_embeds)
            mmia, low_freq_interest, high_freq_interest = \
                self.mm_wavelet_interest_aware(
                    image_item_embeds, text_item_embeds, fusion_item_embeds)
            mmia = torch.zeros_like(mmia) if not self.MMWI \
                else mmia * self.mmwi_scale
            fusion_embeds = torch.cat(
                [fusion_user_embeds, fusion_item_embeds + mmia], dim=0)
        else:
            fusion_item_embeds = torch.zeros_like(fusion_item_embeds)
            mmia, low_freq_interest, high_freq_interest = \
                self.mm_wavelet_interest_aware(
                    image_item_embeds, text_item_embeds, fusion_item_embeds)
            mmia = torch.zeros_like(mmia) if not self.MMWI \
                else mmia * self.mmwi_scale
            fusion_embeds = zero_all

        fusion_att_v = self.query_v(fusion_embeds)
        agg_image_embeds = self.softmax(fusion_att_v) * image_embeds
        fusion_att_t = self.query_t(fusion_embeds)
        agg_text_embeds = self.softmax(fusion_att_t) * text_embeds

        image_prefer = self.dropout(self.gate_image_prefer(content_embeds))
        text_prefer = self.dropout(self.gate_text_prefer(content_embeds))
        fusion_prefer = self.dropout(self.gate_fusion_prefer(content_embeds))
        agg_image_embeds = torch.multiply(image_prefer, agg_image_embeds)
        agg_text_embeds = torch.multiply(text_prefer, agg_text_embeds)
        fusion_embeds = torch.multiply(fusion_prefer, fusion_embeds)

        if self.mmwi_required and not self.MMWI:
            side_embeds = zero_all
        elif self.MMWI:
            side_views = []
            if self.use_image_view:
                side_views.append(agg_image_embeds)
            if self.use_text_view:
                side_views.append(agg_text_embeds)
            if fusion_view_enabled:
                side_views.append(fusion_embeds)
            side_embeds = torch.mean(torch.stack(side_views), dim=0)
        else:
            side_views = []
            if self.use_image_view:
                side_views.append(image_embeds)
            if self.use_text_view:
                side_views.append(text_embeds)
            side_embeds = torch.mean(torch.stack(side_views), dim=0)

        if self.MMCL and self.mcl_scale != 0.0:
            interest_residual = self.mcl_scale * (
                low_freq_interest - high_freq_interest)
            side_embeds = torch.cat(
                [side_embeds[:self.n_users],
                 side_embeds[self.n_users:] + interest_residual], dim=0)

        all_embeds = content_embeds + self.side_scale * side_embeds
        all_users, all_items = torch.split(
            all_embeds, [self.n_users, self.n_items], dim=0)
        if train:
            return (all_users, all_items, side_embeds, content_embeds,
                    low_freq_interest, high_freq_interest)
        return all_users, all_items

    def calculate_frequency_consistency(self, image_emb, text_emb):
        if self.MMWA:
            image_emb, text_emb, _ = self.multimodal_multiscale_wavelet_align(
                image_emb, text_emb)
        image_reshaped = image_emb.unsqueeze(1)
        text_reshaped = text_emb.unsqueeze(1)
        img_low, img_high = self.freq_loss_dwt(image_reshaped)
        txt_low, txt_high = self.freq_loss_dwt(text_reshaped)
        loss_low = F.mse_loss(img_low, txt_low)
        loss_high = F.mse_loss(img_high[0], txt_high[0])
        return self.lambda_low * loss_low + self.lambda_high * loss_high

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        regularizer = (0.5 * (users ** 2).sum()
                       + 0.5 * (pos_items ** 2).sum()
                       + 0.5 * (neg_items ** 2).sum()) / self.batch_size
        mf_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        emb_loss = self.reg_weight * regularizer
        return mf_loss, emb_loss, 0.0

    @staticmethod
    def InfoNCE(view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = torch.exp((view1 * view2).sum(dim=-1) / temperature)
        ttl_score = torch.matmul(view1, view2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = -torch.log(pos_score / ttl_score)
        return torch.mean(cl_loss)

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[:3]
        ua_embeddings, ia_embeddings, side_embeds, content_embeds, \
            low_freq_interest, high_freq_interest = self.forward(
                self.norm_adj, train=True)

        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        mf_loss, emb_loss, _ = self.bpr_loss(
            u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings)

        if self.v_feat is not None and self.t_feat is not None:
            batch_image_feats = self.image_trs(
                self.image_embedding(pos_items))
            batch_text_feats = self.text_trs(self.text_embedding(pos_items))
            freq_consistency_loss = self.calculate_frequency_consistency(
                batch_image_feats, batch_text_feats)
        else:
            freq_consistency_loss = 0.0

        side_embeds_users, side_embeds_items = torch.split(
            side_embeds, [self.n_users, self.n_items], dim=0)
        content_embeds_user, content_embeds_items = torch.split(
            content_embeds, [self.n_users, self.n_items], dim=0)

        cl_loss1 = (self.InfoNCE(
            side_embeds_items[pos_items], content_embeds_items[pos_items],
            self.temperature)
            + self.InfoNCE(
                side_embeds_users[users], content_embeds_user[users],
                self.temperature))
        cl_loss2 = self.InfoNCE(
            low_freq_interest, high_freq_interest,
            self.temperature) if self.MMCL else 0

        return (mf_loss + emb_loss
                + self.cl_loss1 * cl_loss1
                + self.cl_loss2 * 0.1 * cl_loss2
                + self.freq_align_weight * freq_consistency_loss)

    def full_sort_predict(self, interaction):
        users = interaction[0]
        user_embeds, item_embeds = self.forward(self.norm_adj)
        base_scores = torch.matmul(
            user_embeds[users], item_embeds.transpose(0, 1))
        if self.behavior_weight == 0 or self.candidate_topk >= self.n_items:
            return base_scores
        retrieval_scores = self._mask_history(base_scores, users)
        candidate_k = min(self.candidate_topk, self.n_items)
        candidate_base, candidates = torch.topk(
            retrieval_scores, candidate_k, dim=1)
        evidence = self._candidate_behavior(users, candidates)
        if self.calibration_scale == 'candidate_std':
            scale = candidate_base.std(
                dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        else:
            scale = 1.0
        calibrated = candidate_base + self.behavior_weight * scale * evidence
        if self.preserve_candidate_set and candidate_k < self.n_items:
            boundary = candidate_base[:, -1:].detach()
            calibrated = torch.maximum(
                calibrated, boundary + torch.finfo(calibrated.dtype).eps)
        scores = base_scores.clone()
        scores.scatter_(1, candidates, calibrated)
        return scores
