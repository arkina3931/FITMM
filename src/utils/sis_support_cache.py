# coding: utf-8
"""Dataset-level Spectral Interest Support cache utilities.

The cache stores item/user support representations, not the full user-item
support matrix. It is shared by all models evaluated on the same dataset split.
"""

import hashlib
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from models.modules.graph_wavelet import (
    build_normalized_laplacian,
    heat_kernel_chebyshev_coefficients,
    rescale_laplacian,
    three_band_decomposition,
)


DEFAULT_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5]
DEFAULT_QUANTILES = [0.2, 0.3, 0.4]
DEFAULT_SCALES = [0.5, 1.0, 2.0]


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


def _as_float_list(value, default):
    if value is None:
        return [float(x) for x in default]
    if isinstance(value, str):
        value = [piece.strip() for piece in value.split(",") if piece.strip()]
    if not isinstance(value, (list, tuple)):
        value = [value]
    return [float(x) for x in value]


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


def _path_meta(path):
    if not path or not os.path.isfile(path):
        return {"exists": False, "path": path}
    stat = os.stat(path)
    return {
        "exists": True,
        "path": os.path.abspath(path),
        "size": int(stat.st_size),
        "mtime": int(stat.st_mtime),
    }


def _stable_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash_meta(meta):
    return hashlib.md5(_stable_json(meta).encode("utf-8")).hexdigest()[:10]


def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _torch_save(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path)


def _minmax_normalize(x):
    x_min = torch.min(x)
    x_max = torch.max(x)
    denom = x_max - x_min
    if float(denom.detach().cpu()) <= 1e-12:
        return torch.zeros_like(x)
    return (x - x_min) / denom.clamp_min(1e-12)


def get_dataset_path(config, train_dataset=None):
    if train_dataset is not None and hasattr(train_dataset, "dataset_path"):
        return os.path.abspath(train_dataset.dataset_path)
    data_path = _cfg(config, "data_path", "../data/")
    dataset = _cfg(config, "dataset")
    return os.path.abspath(os.path.join(str(data_path), str(dataset)))


def get_cache_dir(config, train_dataset=None):
    cache_dir = _cfg(config, "pop_slice_cache_dir")
    if cache_dir:
        return os.path.abspath(cache_dir)
    return os.path.join(get_dataset_path(config, train_dataset), "sis_cache")


def get_sis_parameters(config):
    return {
        "knn_k": _as_int(_cfg(config, "pop_slice_mm_knn_k", 10), 10),
        "wavelet_scales": _as_float_list(_cfg(config, "pop_slice_wavelet_scales"), DEFAULT_SCALES),
        "cheb_order": _as_int(_cfg(config, "pop_slice_cheb_order", 5), 5),
        "lambda_max": _as_float(_cfg(config, "pop_slice_lambda_max", 2.0), 2.0),
        "support_quantiles": _as_float_list(
            _cfg(config, "pop_slice_support_quantiles"),
            DEFAULT_QUANTILES,
        ),
        "threshold_sample_size": _as_int(
            _cfg(config, "pop_slice_threshold_sample_size", 1000000),
            1000000,
        ),
        "threshold_seed": _as_int(_cfg(config, "pop_slice_threshold_seed", 2026), 2026),
        "threshold_chunk_size": _as_int(_cfg(config, "pop_slice_threshold_chunk_size", 4096), 4096),
    }


def _feature_paths(config, dataset_path):
    v_file = _cfg(config, "vision_feature_file", "image_feat.npy")
    t_file = _cfg(config, "text_feature_file", "text_feat.npy")
    return os.path.join(dataset_path, v_file), os.path.join(dataset_path, t_file)


def build_sis_meta(config, train_dataset):
    params = get_sis_parameters(config)
    dataset_path = get_dataset_path(config, train_dataset)
    v_path, t_path = _feature_paths(config, dataset_path)
    mm_adj_path = os.path.join(dataset_path, "mm_adj_{}.pt".format(params["knn_k"]))
    train_df = train_dataset.df

    meta = {
        "dataset": str(_cfg(config, "dataset", getattr(train_dataset, "dataset_name", ""))),
        "num_users": int(train_dataset.user_num),
        "num_items": int(train_dataset.item_num),
        "train_interactions": int(len(train_df)),
        "vision_feature": _path_meta(v_path),
        "text_feature": _path_meta(t_path),
        "mm_adj": _path_meta(mm_adj_path),
        "knn_k": params["knn_k"],
        "wavelet_scales": params["wavelet_scales"],
        "cheb_order": params["cheb_order"],
        "lambda_max": params["lambda_max"],
        "feature_fusion": "l2_concat",
        "popularity_type": "log_degree",
        "support_type": "SIS",
        "split": "train_only",
        "threshold_quantiles": params["support_quantiles"],
        "threshold_sample_size": params["threshold_sample_size"],
        "threshold_seed": params["threshold_seed"],
    }
    meta["hash"] = _hash_meta(meta)
    return meta


def get_sis_cache_path(config, train_dataset):
    meta = build_sis_meta(config, train_dataset)
    cache_dir = get_cache_dir(config, train_dataset)
    path = os.path.join(
        cache_dir,
        "sis_support_cache_knn{}_cheb{}_{}.pt".format(
            meta["knn_k"],
            meta["cheb_order"],
            meta["hash"],
        ),
    )
    return path, meta


def load_mm_item_features(config, train_dataset):
    dataset_path = get_dataset_path(config, train_dataset)
    v_path, t_path = _feature_paths(config, dataset_path)
    num_items = int(train_dataset.item_num)
    features = []

    for path, name in ((v_path, "vision"), (t_path, "text")):
        if not os.path.isfile(path):
            continue
        arr = np.load(path, allow_pickle=True)
        tensor = torch.from_numpy(np.asarray(arr)).float()
        if tensor.dim() != 2:
            raise ValueError("{} feature must be 2-D, got shape {}".format(name, tuple(tensor.shape)))
        if tensor.size(0) != num_items:
            raise ValueError(
                "{} feature row count must match item_num: {} vs {}".format(
                    name,
                    tensor.size(0),
                    num_items,
                )
            )
        features.append(F.normalize(tensor, dim=-1, eps=1e-12))

    if not features:
        raise FileNotFoundError(
            "No multimodal item features found under {}. Expected {} and/or {}.".format(
                dataset_path,
                os.path.basename(v_path),
                os.path.basename(t_path),
            )
        )

    return F.normalize(torch.cat(features, dim=-1), dim=-1, eps=1e-12)


def build_popularity_tensors(train_dataset):
    iid_field = train_dataset.iid_field
    item_ids = train_dataset.df[iid_field].values.astype(np.int64)
    num_items = int(train_dataset.item_num)
    degree_np = np.bincount(item_ids, minlength=num_items).astype(np.float32)
    item_ids_np = np.arange(num_items, dtype=np.int64)
    order = np.lexsort((item_ids_np, -degree_np))
    rank_np = np.empty(num_items, dtype=np.int64)
    rank_np[order] = np.arange(num_items, dtype=np.int64)

    degree = torch.from_numpy(degree_np)
    item_popularity_prior = _minmax_normalize(torch.log1p(degree))
    popularity_rank = torch.from_numpy(rank_np).long()
    return item_popularity_prior, popularity_rank


def _build_user_history_proto(train_dataset, item_rep):
    uid_field = train_dataset.uid_field
    iid_field = train_dataset.iid_field
    num_users = int(train_dataset.user_num)
    num_items = int(train_dataset.item_num)
    rows_np = train_dataset.df[uid_field].values.astype(np.int64)
    cols_np = train_dataset.df[iid_field].values.astype(np.int64)

    if rows_np.size == 0:
        return torch.zeros(num_users, item_rep.size(1), dtype=item_rep.dtype)

    counts_np = np.bincount(rows_np, minlength=num_users).astype(np.float32)
    values_np = 1.0 / np.maximum(counts_np[rows_np], 1.0)
    indices = torch.from_numpy(np.vstack([rows_np, cols_np])).long()
    values = torch.from_numpy(values_np).float()
    history_adj = torch.sparse_coo_tensor(
        indices,
        values,
        (num_users, num_items),
        dtype=torch.float32,
    ).coalesce()
    proto = torch.sparse.mm(history_adj, item_rep.float())
    return F.normalize(proto, dim=-1, eps=1e-12)


def _support_for_pairs(payload, users, items, chunk_size=4096):
    item_mainstream = payload["item_mainstream"].float()
    item_niche = payload["item_niche"].float()
    user_mainstream = payload["user_mainstream_proto"].float()
    user_niche = payload["user_niche_proto"].float()
    users = torch.as_tensor(users, dtype=torch.long)
    items = torch.as_tensor(items, dtype=torch.long)

    outputs = []
    for start in range(0, users.numel(), int(chunk_size)):
        end = min(start + int(chunk_size), users.numel())
        u = users[start:end]
        i = items[start:end]
        support_m = (user_mainstream[u] * item_mainstream[i]).sum(dim=-1)
        support_n = (user_niche[u] * item_niche[i]).sum(dim=-1)
        outputs.append(0.5 * (support_m + support_n))
    return torch.cat(outputs, dim=0) if outputs else torch.empty(0)


def estimate_sis_thresholds(payload, quantiles, sample_size, seed, chunk_size=4096):
    num_users = int(payload["meta"]["num_users"])
    num_items = int(payload["meta"]["num_items"])
    sample_size = int(sample_size)
    if sample_size <= 0 or num_users <= 0 or num_items <= 0:
        return {"q{}".format(int(round(float(q) * 100))): 0.0 for q in quantiles}

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    users = torch.randint(0, num_users, (sample_size,), generator=generator)
    items = torch.randint(0, num_items, (sample_size,), generator=generator)
    supports = _support_for_pairs(payload, users, items, chunk_size=chunk_size)

    thresholds = {}
    for q in quantiles:
        key = "q{}".format(int(round(float(q) * 100)))
        thresholds[key] = float(torch.quantile(supports.float(), float(q)).item())
    return thresholds


def build_sis_support_cache(config, train_dataset, force=False, topk_files=None, logger=None):
    cache_path, meta = get_sis_cache_path(config, train_dataset)
    params = get_sis_parameters(config)
    if os.path.isfile(cache_path) and not force:
        payload = load_sis_support_cache(cache_path)
        if topk_files:
            payload["support_thresholds"] = estimate_sis_thresholds_from_topk_files(
                payload,
                topk_files,
                params["support_quantiles"],
                params["threshold_chunk_size"],
            )
            payload["meta"]["threshold_source"] = "topk_files"
            payload["meta"]["threshold_topk_files"] = [_path_meta(path) for path in topk_files]
            _torch_save(payload, cache_path)
            _write_latest_json(cache_path, payload, config, train_dataset)
        return cache_path, payload

    dataset_path = get_dataset_path(config, train_dataset)
    mm_adj_path = os.path.join(dataset_path, "mm_adj_{}.pt".format(params["knn_k"]))
    if not os.path.isfile(mm_adj_path):
        raise FileNotFoundError(
            "SIS cache requires {}, but it does not exist. Build the multimodal graph cache first.".format(
                mm_adj_path
            )
        )

    if logger is not None:
        logger.info("[SIS] building support cache at %s", cache_path)
    item_feature = load_mm_item_features(config, train_dataset)
    mm_adj = _torch_load(mm_adj_path, map_location="cpu")
    if not getattr(mm_adj, "is_sparse", False):
        mm_adj = mm_adj.to_sparse()
    mm_adj = mm_adj.float().coalesce()

    laplacian = build_normalized_laplacian(mm_adj)
    rescaled_laplacian = rescale_laplacian(laplacian, params["lambda_max"])
    coeffs = heat_kernel_chebyshev_coefficients(
        params["wavelet_scales"],
        params["cheb_order"],
        params["lambda_max"],
        device=item_feature.device,
        dtype=item_feature.dtype,
    )
    low_band, mid_band, high_band = three_band_decomposition(
        rescaled_laplacian,
        item_feature,
        params["wavelet_scales"],
        coeffs,
    )

    item_popularity_prior, popularity_rank = build_popularity_tensors(train_dataset)
    rho = item_popularity_prior.view(-1, 1).to(dtype=item_feature.dtype)
    item_mainstream = F.normalize(rho * low_band + (1.0 - rho) * mid_band, dim=-1, eps=1e-12)
    item_niche = F.normalize((1.0 - rho) * high_band + rho * mid_band, dim=-1, eps=1e-12)
    user_mainstream_proto = _build_user_history_proto(train_dataset, item_mainstream)
    user_niche_proto = _build_user_history_proto(train_dataset, item_niche)

    payload = {
        "meta": meta,
        "item_mainstream": item_mainstream.cpu().half(),
        "item_niche": item_niche.cpu().half(),
        "user_mainstream_proto": user_mainstream_proto.cpu().half(),
        "user_niche_proto": user_niche_proto.cpu().half(),
        "item_popularity_prior": item_popularity_prior.cpu().float(),
        "popularity_rank": popularity_rank.cpu().long(),
        "support_thresholds": {},
    }
    payload["support_thresholds"] = estimate_sis_thresholds(
        payload,
        params["support_quantiles"],
        params["threshold_sample_size"],
        params["threshold_seed"],
        params["threshold_chunk_size"],
    )

    if topk_files:
        payload["support_thresholds"] = estimate_sis_thresholds_from_topk_files(
            payload,
            topk_files,
            params["support_quantiles"],
            params["threshold_chunk_size"],
        )
        payload["meta"]["threshold_source"] = "topk_files"
        payload["meta"]["threshold_topk_files"] = [_path_meta(path) for path in topk_files]
    else:
        payload["meta"]["threshold_source"] = "sampled_pairs"

    _torch_save(payload, cache_path)
    _write_latest_json(cache_path, payload, config, train_dataset)
    return cache_path, payload


def _write_latest_json(cache_path, payload, config, train_dataset):
    cache_dir = get_cache_dir(config, train_dataset)
    latest_path = os.path.join(cache_dir, "sis_support_cache_latest.json")
    latest = {
        "cache_file": os.path.basename(cache_path),
        "cache_path": os.path.abspath(cache_path),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "support_type": "SIS",
        "support_thresholds": payload.get("support_thresholds", {}),
        "meta_hash": payload.get("meta", {}).get("hash"),
    }
    os.makedirs(cache_dir, exist_ok=True)
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(latest, f, indent=2, sort_keys=True)


def load_sis_support_cache(cache_path):
    payload = _torch_load(cache_path, map_location="cpu")
    required = [
        "meta",
        "item_mainstream",
        "item_niche",
        "user_mainstream_proto",
        "user_niche_proto",
        "item_popularity_prior",
        "popularity_rank",
        "support_thresholds",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError("SIS cache {} missing keys: {}".format(cache_path, missing))
    return payload


def load_or_build_sis_support_cache(config, train_dataset, logger=None):
    policy = str(_cfg(config, "pop_slice_cache_policy", "auto")).lower()
    cache_path, _ = get_sis_cache_path(config, train_dataset)

    if policy in {"off", "none", "false"}:
        raise RuntimeError("pop_slice_cache_policy is off; SIS support is unavailable")
    if os.path.isfile(cache_path) and policy != "rebuild":
        return cache_path, load_sis_support_cache(cache_path)
    if policy == "require":
        raise FileNotFoundError("Required SIS cache is missing: {}".format(cache_path))
    return build_sis_support_cache(config, train_dataset, force=(policy == "rebuild"), logger=logger)


def estimate_sis_thresholds_from_topk_files(payload, topk_files, quantiles, chunk_size=4096):
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to read saved TopK files") from exc

    users_list = []
    items_list = []
    for path in topk_files:
        df = pd.read_csv(path, sep="\t")
        if "id" not in df.columns:
            raise ValueError("TopK file {} must contain an id column".format(path))
        top_cols = [col for col in df.columns if col.startswith("top_")]
        if not top_cols:
            raise ValueError("TopK file {} has no top_* columns".format(path))
        users = df["id"].values.astype(np.int64)
        items = df[top_cols].values.astype(np.int64)
        users_list.append(np.repeat(users, items.shape[1]))
        items_list.append(items.reshape(-1))

    if not users_list:
        return {"q{}".format(int(round(float(q) * 100))): 0.0 for q in quantiles}

    users = np.concatenate(users_list, axis=0)
    items = np.concatenate(items_list, axis=0)
    supports = _support_for_pairs(payload, users, items, chunk_size=chunk_size)
    thresholds = {}
    for q in quantiles:
        key = "q{}".format(int(round(float(q) * 100)))
        thresholds[key] = float(torch.quantile(supports.float(), float(q)).item())
    return thresholds
