"""Independent counterfactual environment-invariant spectral recommender.

Time windows are observed environment proxies. The interventions operate on
learned latent directions; they do not identify an unobserved exposure policy.
Run from src: python main.py -m CESIRec -d baby
"""
import hashlib
import itertools
import json
import math
import os
from logging import getLogger
from pathlib import Path
import uuid

import torch
from torch import nn
from torch.nn import functional as F

from common.abstract_recommender import GeneralRecommender
from models.modules.cesi_environment import EnvironmentSampler, cfg, load_environment_bundle
from models.modules.cesi_intervention import SpectralIntervention
from models.modules.cesi_objectives import (environment_head, gradient_reverse, hsic,
                                            normalized_distance, robust_risk, variance_loss)
from models.modules.cesi_spectral import SpectralDisentangler, content_knn, normalize_adjacency
from models.modules.graph_wavelet import build_normalized_laplacian, rescale_laplacian


class CESIRec(GeneralRecommender):
    loss_names = ("dro", "spectral", "adversarial_env", "sensitive_env", "dependence", "variance", "regularization")

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if not self._boolean(config, "cesi_environment_mode", True):
            raise ValueError("CESIRec requires cesi_environment_mode=true")
        if (self._boolean(config, "use_full_sampling", False)
                or not self._boolean(config, "use_neg_sampling", True)
                or self._boolean(config, "use_neighborhood_loss", False)):
            raise ValueError("CESIRec requires the standard pairwise negative-sampling dataloader")
        if cfg(config, "end2end", False):
            raise ValueError("CESIRec uses pre-extracted features; end2end is unsupported")
        self.bundle = load_environment_bundle(config, dataset)
        self._environment_sampler = EnvironmentSampler(self.bundle, dataset)
        self.num_environments = self.bundle.num_environments
        getLogger().info("CESIRec model-local environments: sizes=%s boundaries=%s common_users=%s common_items=%s",
                         self.bundle.sizes, self.bundle.boundaries,
                         self.bundle.common_users.numel(), self.bundle.common_items.numel())
        self.dimension = self._integer(config, "embedding_size", 64, minimum=1)
        self.knn_k = self._integer(config, "cesi_knn_k", 10, minimum=1)
        self.knn_chunk = self._integer(config, "cesi_knn_chunk_size", 512, minimum=1)
        self.content_weight = self._number(config, "cesi_content_graph_weight", .1)
        self.scales = tuple(float(x) for x in cfg(config, "cesi_heat_scales", [1., 2.]))
        self.order = self._integer(config, "cesi_cheb_order", 5, minimum=1)
        temperature = self._number(config, "cesi_mask_temperature", 1., positive=True)
        if float(cfg(config, "cesi_lambda_max", 2.)) != 2.:
            raise ValueError("CESIRec normalized Laplacian uses cesi_lambda_max=2.0")
        self.radius = self._number(config, "cesi_attack_radius", .3)
        self.cf_weight = self._number(config, "cesi_cf_weight", .5)
        self.dro_temperature = self._number(config, "cesi_dro_temperature", .2, positive=True)
        self.warmup = self._integer(config, "cesi_warmup_epochs", 5)
        self.ramp_epochs = self._integer(config, "cesi_ramp_epochs", 10, minimum=1)
        self.anchor_max = self._integer(config, "cesi_anchor_max_per_type", 128, minimum=2)
        self.anchor_min = self._integer(config, "cesi_anchor_min_per_type", 32, minimum=1)
        if self.anchor_min > self.anchor_max:
            raise ValueError("cesi_anchor_min_per_type cannot exceed anchor_max_per_type")
        self.var_target = self._number(config, "cesi_var_target", .1, positive=True)
        self.weights = {name: self._number(config, "cesi_" + key + "_weight", default)
                        for name, key, default in (("spectral", "spec", .1), ("adversarial_env", "adv", .01),
                            ("sensitive_env", "env", .05), ("dependence", "dep", .001),
                            ("variance", "var", .001), ("regularization", "reg", .0001))}
        self.rank_loss = cfg(config, "cesi_loss_type", "bpr")
        self.train_catalog_only = self._boolean(config, "cesi_train_catalog_only", False)
        train_items = torch.as_tensor(self.bundle.events[self.ITEM_ID].to_numpy(copy=True),
                                     dtype=torch.long, device=self.device).unique(sorted=True)
        train_users = torch.as_tensor(self.bundle.events[self.USER_ID].to_numpy(copy=True),
                                     dtype=torch.long, device=self.device).unique(sorted=True)
        catalog = torch.zeros(self.n_items, dtype=torch.bool, device=self.device)
        catalog[train_items] = True
        user_mask = torch.zeros(self.n_users, dtype=torch.bool, device=self.device)
        user_mask[train_users] = True
        self.register_buffer("train_catalog_mask", catalog, persistent=False)
        self.register_buffer("train_user_mask", user_mask, persistent=False)
        if self.rank_loss not in ("bpr", "pairwise_bce"):
            raise ValueError("cesi_loss_type must be bpr or pairwise_bce")
        self.attack = SpectralIntervention(self._integer(config, "cesi_attack_steps", 2, minimum=1),
                                           self._number(config, "cesi_attack_step_size", .1, positive=True))
        self.modalities = tuple(["id"] + (["vision"] if self.v_feat is not None else [])
                                + (["text"] if self.t_feat is not None else []))
        self.user_embeddings = nn.ModuleDict({m: nn.Embedding(self.n_users, self.dimension) for m in self.modalities})
        self.item_embedding = nn.Embedding(self.n_items, self.dimension)
        self.projections = nn.ModuleDict()
        for m, feat in (("vision", self.v_feat), ("text", self.t_feat)):
            if feat is not None:
                if feat.ndim != 2 or feat.size(0) < self.n_items:
                    raise ValueError("CESIRec malformed " + m + " features")
                used = feat[train_items] if self.train_catalog_only else feat[:self.n_items]
                if not torch.isfinite(used).all():
                    raise ValueError("CESIRec malformed " + m + " features")
                if self.train_catalog_only:
                    # Unobserved item rows may describe a later snapshot. They
                    # cannot participate in training, graph construction or hashing.
                    feature_input = torch.zeros_like(feat[:self.n_items])
                    feature_input[train_items] = used
                else:
                    feature_input = used
                self.register_buffer("features_" + m, F.normalize(feature_input, dim=-1), persistent=False)
                self.projections[m] = nn.Linear(feat.size(1), self.dimension)
        for emb in list(self.user_embeddings.values()) + [self.item_embedding]:
            nn.init.xavier_uniform_(emb.weight)
        self.stem_split = nn.ModuleDict({m: SpectralDisentangler(self.dimension, self.scales, self.order, temperature)
                                        for m in self.modalities})
        self.out_split = nn.ModuleDict({m: SpectralDisentangler(self.dimension, self.scales, self.order, temperature)
                                       for m in self.modalities})
        self.self_mix = nn.ModuleDict({m: nn.Linear(self.dimension, self.dimension, bias=False) for m in self.modalities})
        self.neighbor_mix = nn.ModuleDict({m: nn.Linear(self.dimension, self.dimension, bias=False) for m in self.modalities})
        self.fusion_logits = nn.Parameter(torch.zeros(len(self.modalities), 3))
        self.register_buffer("current_epoch", torch.tensor(0, dtype=torch.long))

        self.graphs = nn.Module()
        self.graph_fingerprint, graph_payload = self._graphs(config)
        for name, graph in graph_payload.items():
            self.graphs.register_buffer(name, graph.to(self.device), persistent=False)
        self.register_buffer("common_users", self.bundle.common_users.to(self.device), persistent=False)
        self.register_buffer("common_items", (self.bundle.common_items + self.n_users).to(self.device), persistent=False)
        self.env_heads, self.sensitive_heads = nn.ModuleDict(), nn.ModuleDict()
        for kind, anchors in (("user", self.common_users), ("item", self.common_items)):
            if anchors.numel() >= self.anchor_min:
                self.env_heads[kind] = environment_head(self.dimension, self.num_environments)
                self.sensitive_heads[kind] = environment_head(len(self.modalities) * 3 * self.dimension, self.num_environments)
        strict = self._boolean(config, "cesi_strict_anchors", True)
        if strict and not self.env_heads and any(self.weights[k] > 0 for k in ("adversarial_env", "sensitive_env", "dependence")):
            raise ValueError("CESIRec no common anchor cohort meets cesi_anchor_min_per_type; adjust time windows/minimum")
        self._eval_cache = None
        self.last_diagnostics = {}
        self._epoch_totals, self._epoch_steps = {}, 0

    @staticmethod
    def _number(config, key, default, positive=False):
        value = cfg(config, key, default)
        if isinstance(value, (list, tuple)):
            raise ValueError(key + " must be a scalar, not a search/structure list")
        value = float(value)
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(key + " must be finite and " + ("positive" if positive else "nonnegative"))
        return value

    @classmethod
    def _integer(cls, config, key, default, minimum=0):
        value = cls._number(config, key, default)
        if value != int(value) or value < minimum:
            raise ValueError(key + " must be an integer >= " + str(minimum))
        return int(value)

    @staticmethod
    def _boolean(config, key, default):
        value = cfg(config, key, default)
        if isinstance(value, str):
            if value.lower() not in ("true", "false"):
                raise ValueError(key + " must be true or false")
            return value.lower() == "true"
        return bool(value)

    def _graphs(self, config):
        directory = Path(os.path.abspath(config['data_path'] + config['dataset']))
        metadata = dict(version=2, events=self.bundle.fingerprint, knn=self.knn_k,
                        content_weight=self.content_weight, scales=self.scales, order=self.order,
                        modalities=self.modalities, train_catalog_only=self.train_catalog_only,
                        normalization="symmetric_nonnegative_binary_ui_v1")
        for m, key in (("vision", "vision_feature_file"), ("text", "text_feature_file")):
            if m in self.modalities:
                digest = hashlib.sha256()
                if self.train_catalog_only:
                    used = getattr(self, "features_" + m)[self.train_catalog_mask].detach().cpu().contiguous()
                    digest.update(str((tuple(used.shape), used.dtype)).encode())
                    digest.update(used.numpy().tobytes())
                else:
                    with (directory / config[key]).open("rb") as feature_file:
                        for chunk in iter(lambda: feature_file.read(1024 * 1024), b""):
                            digest.update(chunk)
                metadata[m] = digest.hexdigest()
        fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        cache = directory / ".cesirec_cache" / (fingerprint + ".pt")
        use_cache = self._boolean(config, "cesi_cache_graphs", True)
        if use_cache and cache.exists():
            payload = torch.load(cache, map_location="cpu", weights_only=True)
            if payload["metadata"] != metadata:
                raise ValueError("CESIRec graph cache metadata mismatch")
            return fingerprint, payload["graphs"]
        item_ids = self.train_catalog_mask.nonzero(as_tuple=True)[0] if self.train_catalog_only else None
        contents = {m: content_knn(getattr(self, "features_" + m), self.knn_k,
                                   self.n_users, self.knn_chunk, item_ids=item_ids).cpu()
                    for m in self.modalities if m != "id"}
        graphs = {}
        reference = self.bundle.full_graph
        for content in contents.values():
            reference = (reference + self.content_weight / max(1, len(contents)) * content).coalesce()
        graphs["reference_laplacian"] = rescale_laplacian(build_normalized_laplacian(reference), 2.)
        for m in self.modalities:
            for e, ui in list(enumerate(self.bundle.interaction_graphs)) + [(None, self.bundle.full_graph)]:
                raw = ui if m == "id" else (ui + self.content_weight * contents[m]).coalesce()
                graphs[self._graph_name(m, e)] = normalize_adjacency(raw)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_name(cache.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                torch.save(dict(metadata=metadata, graphs=graphs), temporary)
                os.replace(temporary, cache)
            finally:
                temporary.unlink(missing_ok=True)
        return fingerprint, graphs

    @staticmethod
    def _graph_name(modality, environment):
        return modality + ("_full" if environment is None else "_env_" + str(environment))

    def _graph(self, modality, environment):
        return getattr(self.graphs, self._graph_name(modality, environment))

    def _stem(self, environment):
        hidden, sensitive = [], []
        for m in self.modalities:
            item = self.item_embedding.weight if m == "id" else self.projections[m](getattr(self, "features_" + m))
            user = self.user_embeddings[m].weight
            if self.train_catalog_only:
                item = item * self.train_catalog_mask.unsqueeze(-1)
                user = user * self.train_user_mask.unsqueeze(-1)
            x = torch.cat((user, item))
            h = .5 * (x + torch.sparse.mm(self._graph(m, environment), x))
            hidden.append(h)
            sensitive.append(self.stem_split[m](h, self.graphs.reference_laplacian)[2])
        return torch.stack(hidden), torch.stack(sensitive)

    def _tail(self, hidden, environment):
        invariant, sensitive = [], []
        for index, m in enumerate(self.modalities):
            h = hidden[index]
            neighbors = torch.sparse.mm(self._graph(m, environment), h)
            q = (self.self_mix[m](h) + F.gelu(self.neighbor_mix[m](neighbors))) / math.sqrt(2)
            _, c, s = self.out_split[m](q, self.graphs.reference_laplacian)
            invariant.append(c)
            sensitive.append(s)
        invariant, sensitive = torch.stack(invariant), torch.stack(sensitive)
        weights = self.fusion_logits.flatten().softmax(0).view(len(self.modalities), 3, 1, 1)
        z = (invariant * weights).sum((0, 1))
        return {"z": z, "invariant": invariant, "sensitive": sensitive}

    def _scores(self, z, batch):
        users, positive, negative = batch[:3]
        u = z[users]
        return (u * z[self.n_users + positive]).sum(-1), (u * z[self.n_users + negative]).sum(-1)

    def _risk(self, z, batch):
        positive, negative = self._scores(z, batch)
        if self.rank_loss == "bpr":
            return F.softplus(negative - positive).mean()
        return .5 * (F.softplus(-positive).mean() + F.softplus(negative).mean())

    @property
    def progress(self):
        return min(1., max(0., (int(self.current_epoch) - self.warmup + 1) / self.ramp_epochs))

    def set_epoch(self, epoch):
        self.current_epoch.fill_(int(epoch))

    def _anchors(self):
        result = {}
        for kind in self.env_heads:
            pool = getattr(self, "common_" + kind + "s")
            result[kind] = pool[torch.randperm(pool.numel(), device=pool.device)[:self.anchor_max]]
        return result

    @staticmethod
    def _sensitive_vectors(components, nodes):
        return components[:, :, nodes].permute(2, 0, 1, 3).flatten(1)

    def calculate_loss(self, interaction):
        if (interaction.ndim != 2 or interaction.size(0) != 3 or interaction.size(1) == 0
                or interaction.dtype != torch.long):
            raise ValueError("CESIRec requires the standard [3,B] LongTensor user/positive/negative batch")
        # The unchanged loader determines the epoch's update count and batch
        # size. Resampling inside the model retains event timestamps even for
        # duplicate pairs and gives every environment a risk estimate per update.
        interaction = self._environment_sampler.sample(interaction.size(1), self.item_embedding.weight.device)
        labels = interaction[3]
        self.clear_eval_target_cache()
        progress = self.progress
        anchors = self._anchors()
        anchor_nodes = torch.cat(list(anchors.values())) if anchors else interaction.new_empty(0)
        factual, stems, risks, consistency, diagnostics = [], [], [], [], []
        for e in range(self.num_environments):
            batch = interaction[:, labels == e]
            hidden, stem_sensitive = self._stem(e)
            fact = self._tail(hidden, e)
            radius = self.radius * progress if self.cf_weight > 0 else 0.
            delta, attack_info = self.attack.maximize(
                hidden, stem_sensitive, radius,
                lambda perturbation: self._risk(self._tail(hidden.detach() + perturbation, e)["z"], batch))
            counter = self._tail(hidden + delta, e) if radius > 0 else fact
            risk = self._risk(fact["z"], batch) + self.cf_weight * progress * self._risk(counter["z"], batch)
            risks.append(risk)
            nodes = torch.unique(torch.cat((batch[0], self.n_users + batch[1], self.n_users + batch[2])))
            consistency.append(normalized_distance(fact["invariant"][:, :, nodes], counter["invariant"][:, :, nodes]))
            fact_scores = torch.stack(self._scores(fact["z"], batch))
            counter_scores = torch.stack(self._scores(counter["z"], batch))
            consistency.append((fact_scores - counter_scores).square().mean())
            factual.append(fact)
            stems.append(stem_sensitive)
            diagnostics.append(attack_info)
        if anchor_nodes.numel():
            for a, b in itertools.combinations(range(self.num_environments), 2):
                consistency.append(normalized_distance(factual[a]["invariant"][:, :, anchor_nodes],
                                                        factual[b]["invariant"][:, :, anchor_nodes]))
        dro, q = robust_risk(torch.stack(risks), self.dro_temperature / max(progress, 1e-3))
        zero = dro * 0
        adv_terms, env_terms, dep_terms, var_terms = [], [], [], []
        for kind, nodes in anchors.items():
            env_labels = torch.arange(self.num_environments, device=nodes.device).repeat_interleave(nodes.numel())
            z = torch.cat([view["z"][nodes] for view in factual])
            s = torch.cat([self._sensitive_vectors(view["sensitive"], nodes) for view in factual])
            stem_s = torch.cat([self._sensitive_vectors(value, nodes) for value in stems])
            adv_terms.append(F.cross_entropy(self.env_heads[kind](gradient_reverse(z)), env_labels))
            env_terms.extend((F.cross_entropy(self.sensitive_heads[kind](s), env_labels),
                              F.cross_entropy(self.sensitive_heads[kind](stem_s), env_labels)))
            if self.weights["dependence"] > 0:
                dep_terms.append(hsic(z, s))
            var_terms.append(variance_loss(z, self.var_target))
        if not anchors:
            nodes = torch.unique(torch.cat((interaction[0], self.n_users + interaction[1], self.n_users + interaction[2])))
            var_terms.append(variance_loss(factual[0]["z"][nodes], self.var_target))

        def average(values):
            return torch.stack(values).mean() if values else zero

        regularization = sum(p.square().sum() for p in self.parameters()) / sum(p.numel() for p in self.parameters())
        losses = (dro, self.weights["spectral"] * progress * average(consistency),
                  self.weights["adversarial_env"] * progress * average(adv_terms),
                  self.weights["sensitive_env"] * progress * average(env_terms),
                  self.weights["dependence"] * progress * average(dep_terms),
                  self.weights["variance"] * average(var_terms), self.weights["regularization"] * regularization)
        with torch.no_grad():
            c_energy = sum(view["invariant"].square().sum() for view in factual)
            s_energy = sum(view["sensitive"].square().sum() for view in factual)
            masks = torch.cat([torch.sigmoid(module.mask_logits).flatten()
                               for group in (self.stem_split, self.out_split) for module in group.values()])
            self.last_diagnostics = dict(attack_gain=sum(d["gain"] for d in diagnostics) / len(diagnostics),
                attack_relative_norm=max(d["relative_norm"] for d in diagnostics),
                invariant_energy_fraction=float(c_energy / (c_energy + s_energy).clamp_min(1e-12)),
                mask_saturation=float(((masks < .02) | (masks > .98)).float().mean()),
                score_variance=float(torch.stack([torch.stack(self._scores(view["z"], interaction[:, labels == e]))
                                                  .var(unbiased=False) for e, view in enumerate(factual)]).mean()),
                dro_entropy=float(-(q * q.clamp_min(1e-12).log()).sum()), progress=progress,
                anchor_users=int(anchors.get("user", interaction.new_empty(0)).numel()),
                anchor_items=int(anchors.get("item", interaction.new_empty(0)).numel()))
            values = {name: float(value.detach()) for name, value in zip(self.loss_names, losses)}
            values.update(self.last_diagnostics)
            values.update({"risk_e" + str(e): float(risk.detach()) for e, risk in enumerate(risks)})
            values.update({"q_e" + str(e): float(weight) for e, weight in enumerate(q)})
            for key, value in values.items():
                self._epoch_totals[key] = self._epoch_totals.get(key, 0.) + value
            self._epoch_steps += 1
        return losses

    def pre_epoch_processing(self):
        self.clear_eval_target_cache()
        self._epoch_totals, self._epoch_steps = {}, 0

    def post_epoch_processing(self):
        self.clear_eval_target_cache()
        stats = {key: round(value / max(1, self._epoch_steps), 6) for key, value in self._epoch_totals.items()}
        return "CESIRec " + json.dumps(stats, sort_keys=True)

    def forward(self):
        hidden, _ = self._stem(None)
        z = self._tail(hidden, None)["z"]
        return z[:self.n_users], z[self.n_users:]

    @torch.no_grad()
    def _inference_embeddings(self):
        if self._eval_cache is None or self.training:
            self._eval_cache = tuple(x.detach() for x in self.forward())
        return self._eval_cache

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        users, items = self._inference_embeddings()
        user_ids = interaction[0] if isinstance(interaction, (tuple, list)) or interaction.ndim > 1 else interaction
        scores = users[user_ids] @ items.t()
        if self.train_catalog_only:
            scores[:, ~self.train_catalog_mask] = -torch.inf
        return scores

    @torch.no_grad()
    def predict(self, interaction):
        users, items = self._inference_embeddings()
        return (users[interaction[0]] * items[interaction[1]]).sum(-1)

    def clear_eval_target_cache(self):
        self._eval_cache = None

    def train(self, mode=True):
        self.clear_eval_target_cache()
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self.clear_eval_target_cache()
        state = args[0] if args else kwargs['state_dict']
        if '_extra_state' in state:
            # Reject incompatible data before copying any learned parameters.
            self.set_extra_state(state['_extra_state'])
        return super().load_state_dict(*args, **kwargs)

    def get_extra_state(self):
        return {"version": 1, "graph_fingerprint": self.graph_fingerprint,
                "environment_boundaries": self.bundle.boundaries}

    def set_extra_state(self, state):
        if state["version"] != 1 or state["graph_fingerprint"] != self.graph_fingerprint:
            raise ValueError("CESIRec checkpoint graph/feature/protocol fingerprint mismatch")
        self.clear_eval_target_cache()
