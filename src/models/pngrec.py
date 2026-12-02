"""
Author: orange
Paper:
	SIGIR 2026: Same Frequency Begets Shared Interests: Popular-Niche Wavelet Graph Learning for Multimodal Recommendation
"""



import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import math
from common.abstract_recommender import GeneralRecommender
from utils.utils import build_sim, compute_normalized_laplacian, build_knn_neighbourhood, build_knn_normalized_graph
from models.png import PNG
from scipy.stats import dirichlet, pearsonr
import matplotlib.pyplot as plt



class PNGRec(GeneralRecommender):
	def __init__(self, config, dataset):
		super(PNGRec, self).__init__(config, dataset)
		self.sparse = True
		self.cl_loss = config['cl_loss']
		self.n_ui_layers = config['n_ui_layers']
		self.embedding_dim = config['embedding_size']
		self.n_layers = config['n_layers']
		self.reg_weight = config['reg_weight']
		self.image_knn_k = config['image_knn_k']
		self.text_knn_k = config['text_knn_k']
		self.dropout_rate = config['dropout_rate']
		self.dropout = nn.Dropout(p=self.dropout_rate)
		self.temperature = config['temperature']

		# USE_PNG: True  USE_PNQ : True USE_PNL: True 
		self.USE_PNG = config['USE_PNG']
		self.USE_PNQ = config['USE_PNQ']
		self.USE_PNL = config['USE_PNL']
		self.WAVELET = config['self.WAVELET']
		self.WAVELET_LEVEL = config['WAVELET_LEVEL']

		self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
		self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
		self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
		nn.init.xavier_uniform_(self.user_embedding.weight)
		nn.init.xavier_uniform_(self.item_id_embedding.weight)


		# self.bilinear_fusion = BilinearFusion(self.embedding_dim) 
		# self.masker = LocalFeatureMasker().to(config['device'])  # 确保masker在目标设备上

		dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
		image_adj_file = os.path.join(dataset_path, 'image_adj_{}_{}.pt'.format(self.image_knn_k, self.sparse))
		text_adj_file = os.path.join(dataset_path, 'text_adj_{}_{}.pt'.format(self.text_knn_k, self.sparse))

		self.norm_adj = self.get_adj_mat()
		self.R_sprse_mat = self.R
		self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
		self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(self.device)
		
		# 初始化模型
		# model = UIG(self.R)
		# # 前向传播
		# self.UIPG, self.UING = model.forward()
		model = PNG(self.R, wavelet=self.WAVELET, level=self.WAVELET_LEVEL, device=self.device)
		self.UIPG, self.UING, self.quads = model.forward()

	
		# 初始化跨模态注意力
		self.cross_mm_attentoin = CrossModalAttention(self.embedding_dim)

		# self.png_model = WaveletInterestNet().cuda()

		# self.masker.set_features(self.v_feat.to(config['device']), self.t_feat.to(config['device']))
		# masked_image, img_mask = self.masker.mask_image_occlusion(p_miss=0.6, block_size=32)
		# masked_text, text_mask = self.masker.mask_text_corruption(p_miss=0.6, corrupt_mode="noise")
		# self.v_feat = masked_image
		# self.t_feat = masked_text

		if self.v_feat is not None:
			self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
			if os.path.exists(image_adj_file):
				image_adj = torch.load(image_adj_file)
			else:
				image_adj = build_sim(self.image_embedding.weight.detach())
				image_adj = build_knn_normalized_graph(image_adj, topk=self.image_knn_k, is_sparse=self.sparse,
													   norm_type='sym')
				torch.save(image_adj, image_adj_file)
			self.image_original_adj = image_adj.to(self.device)

		if self.t_feat is not None:
			self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
			if os.path.exists(text_adj_file):
				text_adj = torch.load(text_adj_file)
			else:
				text_adj = build_sim(self.text_embedding.weight.detach())
				text_adj = build_knn_normalized_graph(text_adj, topk=self.text_knn_k, is_sparse=self.sparse, norm_type='sym')
				torch.save(text_adj, text_adj_file)
			self.text_original_adj = text_adj.to(self.device) 

		# self.fusion_adj = self.max_pool_fusion()
		self.fusion_adj = self.attention_fusion()

		if self.v_feat is not None:
			self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
		if self.t_feat is not None:
			self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

		self.softmax = nn.Softmax(dim=-1)

		self.query_v = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Tanh(),
			nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
		)
		self.query_t = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Tanh(),
			nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
		)
		self.query_p = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Tanh(),
			nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
		)
		self.query_n = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Tanh(),
			nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
		)
		self.gate_v = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)

		self.gate_t = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)

		self.gate_f = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)

		self.gate_image_prefer = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)

		self.gate_text_prefer = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)
		self.gate_fusion_prefer = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)

		# 大众/小众兴趣注意力权重
		self.interest_attn = nn.Sequential(
			nn.Linear(self.embedding_dim * 2, self.embedding_dim ),
			nn.Tanh(),
			nn.Linear(self.embedding_dim, 2)  # 输出大众/小众两个权重
		)

		# 多模态共享门控（替代原有3个独立gate）
		self.modal_gate = nn.Sequential(
			nn.Linear(self.embedding_dim, self.embedding_dim),
			nn.Sigmoid()
		)
		self.layer_norm = nn.LayerNorm(self.embedding_dim) 

		self.image_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))
		self.text_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))
		self.fusion_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))
		
	
	def attention_fusion(self):
		image_adj = self.image_original_adj.coalesce()
		text_adj = self.text_original_adj.coalesce()
		
		# 计算度数时先转换为稠密
		image_degree = image_adj.to_dense().sum(dim=1)
		text_degree = text_adj.to_dense().sum(dim=1)
		
		# 归一化权重
		image_weight = image_degree / (image_degree + text_degree + 1e-8)
		text_weight = 1 - image_weight
		
		# 对权重进行维度调整
		image_weight = image_weight.unsqueeze(1)
		text_weight = text_weight.unsqueeze(1)
		
		# 先将权重转为稀疏矩阵，再与邻接矩阵相乘
		# 注意：这里是稠密矩阵 + 稀疏矩阵的顺序
		return image_weight * image_adj + text_weight * text_adj


	def get_adj_mat(self):
		adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
		adj_mat = adj_mat.tolil()
		R = self.interaction_matrix.tolil()

		adj_mat[:self.n_users, self.n_users:] = R
		adj_mat[self.n_users:, :self.n_users] = R.T
		adj_mat = adj_mat.todok()

		def normalized_adj_single(adj):
			rowsum = np.array(adj.sum(1))

			d_inv = np.power(rowsum, -0.5).flatten()
			d_inv[np.isinf(d_inv)] = 0.
			d_mat_inv = sp.diags(d_inv)

			norm_adj = d_mat_inv.dot(adj_mat)
			norm_adj = norm_adj.dot(d_mat_inv)
			return norm_adj.tocoo()

		norm_adj_mat = normalized_adj_single(adj_mat)
		norm_adj_mat = norm_adj_mat.tolil()
		self.R = norm_adj_mat[:self.n_users, self.n_users:]
		return norm_adj_mat.tocsr()

	def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
		"""Convert a scipy sparse matrix to a torch sparse tensor."""
		sparse_mx = sparse_mx.tocoo().astype(np.float32)
		indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
		values = torch.from_numpy(sparse_mx.data)
		shape = torch.Size(sparse_mx.shape)
		return torch.sparse.FloatTensor(indices, values, shape)
	

	def user_item_gcn_layer(self,
							adj: torch.Tensor, 
							n_ui_layers: int) -> torch.Tensor:
		"""
		用户-物品行为视图的嵌入传播函数
		
		参数:
			user_embedding: 用户ID嵌入层 (num_users x embed_dim)
			item_id_embedding: 物品ID嵌入层 (num_items x embed_dim)
			adj: 归一化的用户-物品邻接矩阵 (sparse tensor, (num_users + num_items) x (num_users + num_items))
			n_ui_layers: 图卷积层数
			
		返回:
			content_embeds: 传播后的融合嵌入 (num_users + num_items) x embed_dim)
		"""
		# 获取初始嵌入
		item_embeds = self.item_id_embedding.weight
		user_embeds = self.user_embedding.weight
		
		# 拼接用户和物品嵌入
		ego_embeddings = torch.cat([user_embeds, item_embeds], dim=0)
		all_embeddings = [ego_embeddings]  # 存储各层嵌入
		
		# 多层图传播
		for _ in range(n_ui_layers):
			side_embeddings = torch.sparse.mm(adj, ego_embeddings)
			ego_embeddings = side_embeddings
			all_embeddings.append(ego_embeddings)
		
		# 合并各层嵌入
		all_embeddings = torch.stack(all_embeddings, dim=1)
		all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
		content_embeds = all_embeddings
		
		return content_embeds

	def item_item_gcn_layer(self, original_adj, item_embeds, sparse, n_layers, R):
		if sparse:
			for i in range(n_layers):
				item_embeds = torch.sparse.mm(original_adj, item_embeds)
		else:
			for i in range(n_layers):
				item_embeds = torch.mm(original_adj, item_embeds)
		user_embeds = torch.sparse.mm(R, item_embeds)
		embeds = torch.cat([user_embeds, item_embeds], dim=0)
		return embeds

	def user_popular_niche_gcn_layer(self, R, item_embeds): 
		'''
			R: 用户-物品邻接矩阵 NxM
			item_embeds: 物品嵌入 MxD 
			n_layers: 图卷积层数
			返回: 用户-物品流行兴趣嵌入 NxD
			注意: 该函数用于计算用户对物品的流行兴趣,通过多层图卷积传播物品嵌入到用户最终得到用户对物品的流行兴趣嵌入
			fusion_user_embeds_UIPG = torch.sparse.mm(self.UIPG, fusion_item_embeds) #  torch.Size([19445, 7050]) x torch.Size([7050, 64]) -> torch.Size([19445, 64])
			fusion_embeds_UIPG = torch.cat([fusion_user_embeds_UIPG, fusion_item_embeds], dim=0) # fusion_embeds_uipg.shape: torch.Size([19445, 64]) + torch.Size([7050, 64]) -
		'''

		# for i in range(n_layers):
		# 	item_embeds = torch.sparse.mm(R, item_embeds)
		user_embeds = torch.sparse.mm(R, item_embeds)
		embeds = torch.cat([user_embeds, item_embeds], dim=0)
		return embeds

	def forward(self, adj, train=False):
		if self.v_feat is not None:
			image_feats = self.image_trs(self.image_embedding.weight)
		if self.t_feat is not None:
			text_feats = self.text_trs(self.text_embedding.weight)

		#   Spectrum Modality Fusion
		image_conv, text_conv = image_feats, text_feats 
		# fusion_conv = torch.sqrt(image_conv *image_conv +  text_conv * text_conv) # 融合视图
		fusion_conv = self.cross_mm_attentoin(image_conv, text_conv)
		
		image_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_v(image_conv))
		text_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_t(text_conv))
		fusion_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_f(fusion_conv))

		# User-Item (Behavioral) View
		# User-Item (Behavioral) View
		content_embeds = self.user_item_gcn_layer(adj=adj, n_ui_layers=self.n_ui_layers) # -> torch.Size([26495, 64])
		image_embeds = self.item_item_gcn_layer(self.image_original_adj, image_item_embeds, self.sparse, self.n_layers, self.R) # -> torch.Size([26495, 64])
		text_embeds = self.item_item_gcn_layer(self.text_original_adj, text_item_embeds, self.sparse, self.n_layers, self.R) #-> torch.Size([26495, 64])
		fusion_embeds = self.item_item_gcn_layer(self.fusion_adj, fusion_item_embeds, self.sparse, self.n_layers, self.R) #-> torch.Size([26495, 64])
		
		# content_embeds = self.layer_norm(content_embeds)
		# image_embeds = self.layer_norm(image_embeds)
		# text_embeds = self.layer_norm(text_embeds)
		# fusion_embeds = self.layer_norm(fusion_embeds)

		popular_behavior_embeds = self.user_popular_niche_gcn_layer(self.UIPG, fusion_item_embeds) # -> torch.Size([26495, 64]) # 大众兴趣嵌入
		niche_behavior_embeds = self.user_popular_niche_gcn_layer(self.UING, fusion_item_embeds) # -> torch.Size([26495, 64])   # 小众兴趣嵌入

		# 'pop_user_pop_item'  'pop_user_niche_item'  'niche_user_pop_item' 'niche_user_niche_item'
		pop_user_pop_item_embeds = self.user_popular_niche_gcn_layer(self.quads['pop_user_pop_item'] , fusion_item_embeds)  # torch.Size([19445, 64])
		pop_user_niche_item_embeds = self.user_popular_niche_gcn_layer(self.quads['pop_user_niche_item'] , fusion_item_embeds)  # torch.Size([19445, 64])
		niche_user_pop_item_embeds = self.user_popular_niche_gcn_layer(self.quads['niche_user_pop_item']  , fusion_item_embeds) # torch.Size([19445, 64])
		niche_user_niche_item_embeds = self.user_popular_niche_gcn_layer(self.quads['niche_user_niche_item'] , fusion_item_embeds) # torch.Size([19445, 64])
		
		# # USE_PNG: True  USE_PNQ : True USE_PNL: True 
		if self.USE_PNQ:
				popular_behavior_embeds = (popular_behavior_embeds - niche_user_pop_item_embeds - niche_user_niche_item_embeds) 
				niche_behavior_embeds = (niche_behavior_embeds - pop_user_pop_item_embeds - pop_user_niche_item_embeds) 

		#   Popular-Niche aware Interest Preference Module
		# 大众/小众兴趣注意力机制（替代query_p/query_n和softmax）
		# 输入: 大众行为嵌入和小众行为嵌入的拼接
		interest_input = torch.cat([popular_behavior_embeds, niche_behavior_embeds], dim=1)
		# 输出: [N, 2] 形状的注意力权重，自动区分大众/小众重要性
		attn_weights = F.softmax(self.interest_attn(interest_input), dim=1)  # [N, 2]
		pop_weight, niche_weight = attn_weights[:, 0].unsqueeze(1), attn_weights[:, 1].unsqueeze(1)

		# 多模态门控（共享参数，通过输入区分模态）
		# 用内容嵌入控制图像/文本/融合模态的权重
		image_gate = self.modal_gate(content_embeds)
		text_gate = self.modal_gate(content_embeds)
		fusion_gate = self.modal_gate(content_embeds)

		# 用大众/小众行为嵌入控制对应子图的权重
		popular_gate = self.modal_gate(popular_behavior_embeds)
		niche_gate = self.modal_gate(niche_behavior_embeds)

		# # 模态特征加权
		weighted_image = image_embeds * image_gate * (pop_weight + niche_weight)  # 基础图像特征
		weighted_text = text_embeds * text_gate * (pop_weight + niche_weight)    # 基础文本特征
		# 大众/小众融合特征（直接与权重交互，避免冗余乘法）
		weighted_popular = fusion_embeds * fusion_gate * popular_gate * pop_weight
		weighted_niche = fusion_embeds * fusion_gate * niche_gate * niche_weight

		weighted_image, weighted_text, weighted_popular, weighted_niche = self.dropout(weighted_image), self.dropout(weighted_text), self.dropout(weighted_popular), self.dropout(weighted_niche)
		

		# 动态融合（根据USE_PNG开关自动调整融合项）
		if self.USE_PNG:
			# 对四种特征进行加权平均，权重通过注意力动态学习
			#side_embeds = torch.stack([image_embeds, text_embeds], dim=0).mean(dim=0) 
			# original_side_embeds_path = os.path.join(SAVE_DIR, f"original_side_embeds.npy")
			#save_embeddings(side_embeds, original_side_embeds_path)
			# print("original_side_embeds save!")
			side_embeds = torch.stack([
				weighted_image, weighted_text, weighted_popular, weighted_niche], dim=0).mean(dim=0)

		else:
			side_embeds = torch.stack([image_embeds, text_embeds], dim=0).mean(dim=0) 

		popular_fusion_prefer = self.gate_fusion_prefer(popular_behavior_embeds)
		niche_fusion_prefer = self.gate_fusion_prefer(niche_behavior_embeds)

		popular_fusion_embeds = torch.multiply(popular_fusion_prefer, fusion_embeds)
		niche_fusion_embeds = torch.multiply(niche_fusion_prefer, fusion_embeds)

		all_embeds = content_embeds + side_embeds

		all_embeddings_users, all_embeddings_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

		if train:
			return all_embeddings_users, all_embeddings_items, side_embeds, content_embeds, popular_fusion_embeds, niche_fusion_embeds

		return all_embeddings_users, all_embeddings_items

	def bpr_loss(self, users, pos_items, neg_items):
		pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
		neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

		regularizer = 1. / 2 * (users ** 2).sum() + 1. / 2 * (pos_items ** 2).sum() + 1. / 2 * (neg_items ** 2).sum()
		regularizer = regularizer / self.batch_size

		maxi = F.logsigmoid(pos_scores - neg_scores)
		mf_loss = -torch.mean(maxi)

		emb_loss = self.reg_weight * regularizer
		reg_loss = 0.0
		return mf_loss, emb_loss, reg_loss

	def InfoNCE(self, view1, view2, temperature):
		view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
		pos_score = (view1 * view2).sum(dim=-1)
		pos_score = torch.exp(pos_score / temperature)
		ttl_score = torch.matmul(view1, view2.transpose(0, 1))
		ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
		cl_loss = -torch.log(pos_score / ttl_score)
		return torch.mean(cl_loss)

	def calculate_loss(self, interaction):
		users = interaction[0]
		pos_items = interaction[1]
		neg_items = interaction[2]

		ua_embeddings, ia_embeddings, side_embeds, content_embeds, popular_fusion_embeds, niche_fusion_embeds = self.forward(
			self.norm_adj, train=True)

		u_g_embeddings = ua_embeddings[users]
		pos_i_g_embeddings = ia_embeddings[pos_items]
		neg_i_g_embeddings = ia_embeddings[neg_items]

		batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings,
																	  neg_i_g_embeddings)

		side_embeds_users, side_embeds_items = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
		content_embeds_user, content_embeds_items = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)
		cl_loss = self.InfoNCE(side_embeds_items[pos_items], content_embeds_items[pos_items], self.temperature) + self.InfoNCE(
			side_embeds_users[users], content_embeds_user[users], self.temperature)

 
		# 计算物品流行度（基于训练集交互次数） 推荐系统常存在 “马太效应”（热门物品过度推荐），可在损失中加入流行度惩罚项，抑制热门物品的过度拟合。 加入流行度感知的正则化（解决热门物品过度曝光）
		item_popularity = torch.log(1 + torch.bincount(pos_items, minlength=self.n_items))  # 平滑对数流行度
		item_popularity = item_popularity / item_popularity.max()  # 归一化到[0,1]
		
		# 流行度惩罚：热门物品的嵌入正则权重更高
		pos_pop = item_popularity[pos_items].unsqueeze(1)  # [B, 1]
		neg_pop = item_popularity[neg_items].unsqueeze(1)  # [B, 1]
		
		# 带流行度权重的BPR正则项
		pop_reg = 0.01 * (
			torch.mean(pos_pop * pos_i_g_embeddings ** 2) +
			torch.mean(neg_pop * neg_i_g_embeddings ** 2)
		)

		# 2. 大众兴趣融合表征对比（popular_fusion_embeds）
		popular_users, popular_items = torch.split(
			popular_fusion_embeds, [self.n_users, self.n_items], dim=0
		)
		# 大众兴趣：结构融合表征 vs 内容模态表征（强化通用特征一致性）
		cl_popular_item = self.InfoNCE(popular_items[pos_items], content_embeds_items[pos_items], temperature=self.temperature)
		cl_popular_user = self.InfoNCE(popular_users[users], content_embeds_user[users], temperature=self.temperature)
		cl_popular_loss = cl_popular_item + cl_popular_user

		# 3. 小众兴趣融合表征对比（niche_fusion_embeds）
		niche_users, niche_items = torch.split(
			niche_fusion_embeds, [self.n_users, self.n_items], dim=0
		)
		# 小众兴趣：结构融合表征 vs 内容模态表征（强化独特特征一致性，用更低温度）
		cl_niche_item = self.InfoNCE(niche_items[pos_items], content_embeds_items[pos_items], temperature=self.temperature)
		cl_niche_user = self.InfoNCE(niche_users[users], content_embeds_user[users], temperature=self.temperature)
		cl_niche_loss = cl_niche_item + cl_niche_user

		# 4. 跨层次兴趣对比（大众 vs 小众，强化差异）
		# 同一物品的大众表征与小众表征应保持差异
		cl_cross_item = self.InfoNCE(popular_items[pos_items], niche_items[pos_items], temperature=self.temperature)
		# 同一用户的大众表征与小众表征应保持差异
		cl_cross_user = self.InfoNCE(popular_users[users], niche_users[users], temperature=self.temperature)
		cl_cross_loss = cl_cross_item + cl_cross_user

		# 总损失：基础损失 + 各类对比损失（权重可调整）
		total_bpr_loss = (batch_mf_loss + batch_emb_loss + batch_reg_loss + pop_reg) 
		# png_loss = (0.0001 * cl_popular_loss +  # 大众兴趣对比
		# 	0.0005 * cl_niche_loss +    # 小众兴趣对比
		# 	0.0001 * cl_cross_loss     # 跨层次差异对比
		# 	)
		png_loss = 0.0001 * cl_cross_loss     # 跨层次差异对比

		if self.USE_PNL:
			return total_bpr_loss + self.cl_loss * cl_loss 
		else:
			return total_bpr_loss
			
	
 
	def full_sort_predict(self, interaction):
		user = interaction[0]

		restore_user_e, restore_item_e = self.forward(self.norm_adj)
		u_embeddings = restore_user_e[user]

		# dot with all item embedding to accelerate
		scores = torch.matmul(u_embeddings, restore_item_e.transpose(0, 1))
		return scores

class CrossModalAttention(nn.Module):
	def __init__(self, dim):
		super().__init__()
		self.query = nn.Linear(dim, dim)  # 以文本为查询
		self.key = nn.Linear(dim, dim)    # 图像作为键
		self.value = nn.Linear(dim, dim)  # 图像作为值
	
	def forward(self, text_feat, image_feat):
		q = self.query(text_feat)  # [N, D]
		k = self.key(image_feat).transpose(0, 1)  # [D, N]
		attn = F.softmax(torch.matmul(q, k) / math.sqrt(q.shape[1]), dim=1)  # [N, N]
		# 用文本查询聚焦图像特征，再与文本融合
		image_focused = torch.matmul(attn, self.value(image_feat))  # [N, D]
		return (text_feat + image_focused) / 2  # 融合结果



class BilinearFusion(nn.Module):
    def __init__(self, dim, lambda_residual=0.1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, dim))  # 双线性交互矩阵
        self.lambda_ = lambda_residual  # 残差权重

    def forward(self, a, b):
        # 确保b是二维特征向量 (batch_size, dim) 而不是一维权重
        # 如果b是权重向量，先扩展为对角矩阵再与特征交互
        if b.dim() == 2 and b.shape[1] == 1:
            # 将一维权重转换为对角矩阵，形状变为 (batch_size, dim, dim)
            b_diag = torch.diag_embed(b.squeeze(1).repeat(1, a.shape[1]))
            # 用对角矩阵与a交互：a ⊙ (b_diag · I)，等价于元素级乘法但保持维度一致
            term1 = a * torch.matmul(b_diag, a.unsqueeze(-1)).squeeze(-1)
            term2 = a * torch.matmul(b_diag.transpose(1, 2), a.unsqueeze(-1)).squeeze(-1)
        else:
            # 正常双线性交互（当b是特征向量时）
            term1 = a * (torch.matmul(b, self.W.t()))  # a ⊙ (W^T b)
            term2 = b * (torch.matmul(a, self.W))      # b ⊙ (W a)
        
        # 残差项：保留原始特征信息
        residual = self.lambda_ * (a + b) if b.dim() == 2 and b.shape[1] == a.shape[1] else self.lambda_ * a
        return term1 + term2 + residual 
	