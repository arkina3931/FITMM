# coding: utf-8
"""Popularity-slice recommendation evaluation.

These metrics are computed only from TopK recommendation output, test positives,
training interactions, and a model-agnostic support evaluator.
"""

import numpy as np
import torch
import torch.nn.functional as F

from utils.sis_support_cache import (
    DEFAULT_RATIOS,
    DEFAULT_QUANTILES,
    build_popularity_tensors,
    load_mm_item_features,
    load_or_build_sis_support_cache,
)


_HIST_EVALUATOR_CACHE = {}


def _cfg(config, key, default=None):
    try:
        value = config[key]
    except Exception:
        value = None
    return default if value is None else value


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_list(value, default):
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [piece.strip() for piece in value.split(",") if piece.strip()]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_float_list(value, default):
    return [float(x) for x in _as_list(value, default)]


def _as_int(value, default):
    if value is None:
        return int(default)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Expected scalar integer config, got {}".format(value))
        value = value[0]
    return int(value)


def _as_float(value, default):
    if value is None:
        return float(default)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Expected scalar float config, got {}".format(value))
        value = value[0]
    return float(value)


def _ratio_label(ratio):
    return str(int(round(float(ratio) * 100)))


def _quantile_key(quantile):
    return "q{}".format(int(round(float(quantile) * 100)))


def _quantile_label(quantile):
    return "Q{}".format(int(round(float(quantile) * 100)))


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class SISSupportEvaluator(object):
    def __init__(self, payload, chunk_size=256):
        self.item_mainstream = payload["item_mainstream"].float()
        self.item_niche = payload["item_niche"].float()
        self.user_mainstream = payload["user_mainstream_proto"].float()
        self.user_niche = payload["user_niche_proto"].float()
        self.thresholds = payload.get("support_thresholds", {})
        self.name = "SIS"
        self.chunk_size = int(chunk_size)

    def threshold(self, quantile):
        key = _quantile_key(quantile)
        if key not in self.thresholds:
            raise KeyError("SIS cache does not contain support threshold {}".format(key))
        return float(self.thresholds[key])

    def support_topk(self, users, topk_items):
        users = torch.as_tensor(users, dtype=torch.long)
        topk_items = torch.as_tensor(topk_items, dtype=torch.long)
        num_rows, topk = topk_items.shape
        out = torch.empty(num_rows, topk, dtype=torch.float32)

        for start in range(0, num_rows, self.chunk_size):
            end = min(start + self.chunk_size, num_rows)
            batch_users = users[start:end]
            batch_items = topk_items[start:end]
            flat_items = batch_items.reshape(-1)
            batch_size = end - start

            user_m = self.user_mainstream[batch_users]
            user_n = self.user_niche[batch_users]
            item_m = self.item_mainstream[flat_items].view(batch_size, topk, -1)
            item_n = self.item_niche[flat_items].view(batch_size, topk, -1)

            support_m = (user_m.unsqueeze(1) * item_m).sum(dim=-1)
            support_n = (user_n.unsqueeze(1) * item_n).sum(dim=-1)
            out[start:end] = 0.5 * (support_m + support_n)
        return out.numpy()


class HistoryTopLSupportEvaluator(object):
    def __init__(self, config, train_dataset):
        self.top_l = _as_int(_cfg(config, "pop_slice_hist_top_l", 5), 5)
        self.item_feature = load_mm_item_features(config, train_dataset).float()
        self.history = self._build_history(train_dataset)
        self.num_users = int(train_dataset.user_num)
        self.quantiles = _as_float_list(_cfg(config, "pop_slice_support_quantiles"), DEFAULT_QUANTILES)
        self.sample_size = _as_int(_cfg(config, "pop_slice_threshold_sample_size", 1000000), 1000000)
        self.seed = _as_int(_cfg(config, "pop_slice_threshold_seed", 2026), 2026)
        self.thresholds = self._estimate_thresholds()
        self.name = "HistL{}".format(self.top_l)

    @staticmethod
    def _build_history(train_dataset):
        uid_field = train_dataset.uid_field
        iid_field = train_dataset.iid_field
        history = {}
        for user, group in train_dataset.df.groupby(uid_field):
            history[int(user)] = group[iid_field].values.astype(np.int64)
        return history

    def threshold(self, quantile):
        key = _quantile_key(quantile)
        if key not in self.thresholds:
            raise KeyError("History support threshold {} is missing".format(key))
        return float(self.thresholds[key])

    def _support_pairs(self, users, items):
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        out = torch.zeros(users.shape[0], dtype=torch.float32)
        if users.size == 0:
            return out

        order = np.argsort(users, kind="mergesort")
        sorted_users = users[order]
        sorted_items = items[order]
        cursor = 0
        while cursor < sorted_users.shape[0]:
            user = int(sorted_users[cursor])
            next_cursor = cursor + 1
            while next_cursor < sorted_users.shape[0] and int(sorted_users[next_cursor]) == user:
                next_cursor += 1

            hist_items = self.history.get(user)
            if hist_items is not None and hist_items.size > 0:
                cand_items = torch.as_tensor(sorted_items[cursor:next_cursor], dtype=torch.long)
                hist_items_t = torch.as_tensor(hist_items, dtype=torch.long)
                cand_feature = self.item_feature[cand_items]
                hist_feature = self.item_feature[hist_items_t]
                sim = torch.matmul(cand_feature, hist_feature.t())
                top_l = min(self.top_l, sim.size(1))
                support = torch.topk(sim, top_l, dim=1).values.mean(dim=1)
                out[torch.as_tensor(order[cursor:next_cursor], dtype=torch.long)] = support
            cursor = next_cursor
        return out

    def _estimate_thresholds(self):
        num_users = self.num_users
        num_items = int(self.item_feature.size(0))
        if self.sample_size <= 0 or num_users <= 0 or num_items <= 0:
            return {_quantile_key(q): 0.0 for q in self.quantiles}

        rng = np.random.default_rng(self.seed)
        users = rng.integers(0, num_users, size=self.sample_size, dtype=np.int64)
        items = rng.integers(0, num_items, size=self.sample_size, dtype=np.int64)
        support = self._support_pairs(users, items)
        return {
            _quantile_key(q): float(torch.quantile(support.float(), float(q)).item())
            for q in self.quantiles
        }

    def support_topk(self, users, topk_items):
        users = np.asarray(users, dtype=np.int64)
        topk_items = np.asarray(topk_items, dtype=np.int64)
        out = np.zeros(topk_items.shape, dtype=np.float32)
        for row, user in enumerate(users):
            hist_items = self.history.get(int(user))
            if hist_items is None or hist_items.size == 0:
                continue
            cand_items = torch.as_tensor(topk_items[row], dtype=torch.long)
            hist_items_t = torch.as_tensor(hist_items, dtype=torch.long)
            sim = torch.matmul(self.item_feature[cand_items], self.item_feature[hist_items_t].t())
            top_l = min(self.top_l, sim.size(1))
            out[row] = torch.topk(sim, top_l, dim=1).values.mean(dim=1).numpy()
        return out


class PopularitySliceEvaluator(object):
    def __init__(self, config, eval_data, logger=None):
        self.config = config
        self.eval_data = eval_data
        self.train_dataset = eval_data.additional_dataset
        self.item_num = int(eval_data.dataset.item_num)
        self.ratios = _as_float_list(_cfg(config, "pop_slice_ratios"), DEFAULT_RATIOS)
        self.support_quantile = _as_float(_cfg(config, "pop_slice_support_quantile", 0.3), 0.3)
        self.eval_chunk_size = _as_int(_cfg(config, "pop_slice_eval_chunk_size", 256), 256)
        self.support_modes = [str(mode).lower() for mode in _as_list(
            _cfg(config, "pop_slice_support_modes"),
            ["sis", "hist_topl"],
        )]
        self.support_evaluators = {}

        popularity_rank = None
        if "sis" in self.support_modes:
            _, payload = load_or_build_sis_support_cache(config, self.train_dataset, logger=logger)
            self.support_evaluators["sis"] = SISSupportEvaluator(payload, chunk_size=self.eval_chunk_size)
            popularity_rank = payload["popularity_rank"].long().numpy()

        if popularity_rank is None:
            _, popularity_rank_t = build_popularity_tensors(self.train_dataset)
            popularity_rank = popularity_rank_t.numpy()
        self.popularity_rank = popularity_rank.astype(np.int64)

        if "hist_topl" in self.support_modes:
            hist_key = (
                id(self.train_dataset),
                _as_int(_cfg(config, "pop_slice_hist_top_l", 5), 5),
                tuple(_as_float_list(_cfg(config, "pop_slice_support_quantiles"), DEFAULT_QUANTILES)),
                _as_int(_cfg(config, "pop_slice_threshold_sample_size", 1000000), 1000000),
                _as_int(_cfg(config, "pop_slice_threshold_seed", 2026), 2026),
            )
            if hist_key not in _HIST_EVALUATOR_CACHE:
                _HIST_EVALUATOR_CACHE[hist_key] = HistoryTopLSupportEvaluator(config, self.train_dataset)
            self.support_evaluators["hist_topl"] = _HIST_EVALUATOR_CACHE[hist_key]

    @staticmethod
    def enabled(config):
        return _as_bool(_cfg(config, "pop_slice_eval", False), False)

    def _popular_mask(self, ratio):
        count = max(1, int(float(ratio) * self.item_num))
        return self.popularity_rank < count

    def add_metrics(self, metric_dict, topk_index, pos_items, eval_users, topk_list):
        topk_index = np.asarray(topk_index, dtype=np.int64)
        eval_users = _to_numpy(eval_users).astype(np.int64)
        max_k = max(topk_list)
        topk_index = topk_index[:, :max_k]

        for ratio in self.ratios:
            ratio_name = _ratio_label(ratio)
            popular_mask = self._popular_mask(ratio)
            tail_mask = ~popular_mask
            for k in topk_list:
                recommended = topk_index[:, :k]
                is_pop = popular_mask[recommended]
                metric_dict["PopExposure_P{}@{}".format(ratio_name, k)] = round(float(is_pop.mean()), 4)
                metric_dict["TailRecall_P{}@{}".format(ratio_name, k)] = round(
                    self._tail_recall(recommended, pos_items, tail_mask),
                    4,
                )

        q_label = _quantile_label(self.support_quantile)
        for mode, evaluator in self.support_evaluators.items():
            support = evaluator.support_topk(eval_users, topk_index)
            threshold = evaluator.threshold(self.support_quantile)
            mode_name = evaluator.name
            for ratio in self.ratios:
                ratio_name = _ratio_label(ratio)
                popular_mask = self._popular_mask(ratio)
                for k in topk_list:
                    recommended = topk_index[:, :k]
                    unsupported = support[:, :k] < threshold
                    pfh = np.logical_and(popular_mask[recommended], unsupported).mean()
                    metric_dict["PFH_{}_P{}_{}@{}".format(mode_name, ratio_name, q_label, k)] = round(float(pfh), 4)

    @staticmethod
    def _tail_recall(recommended, pos_items, tail_mask):
        hit_count = 0
        target_count = 0
        for gt_items, rec_items in zip(pos_items, recommended):
            tail_gt = {int(item) for item in gt_items if tail_mask[int(item)]}
            target_count += len(tail_gt)
            if tail_gt:
                hit_count += sum(1 for item in rec_items if int(item) in tail_gt)
        if target_count == 0:
            return 0.0
        return hit_count / target_count
