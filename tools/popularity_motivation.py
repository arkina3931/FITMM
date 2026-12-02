#!/usr/bin/env python
"""Popularity/support motivation experiment: PNGRec vs PRISM, full shared candidates.

Run from the repository root. Heavy dependencies are imported only when needed.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("PNGRec", "PRISM")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str,
                                    allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def enter_src():
    sys.path.insert(0, str(ROOT / "src"))
    os.chdir(ROOT / "src")


def train(args):
    """Optional independent full training using the existing Trainer/model selection."""
    output = Path(args.output).resolve()
    fixed = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    if output.exists() and any(output.iterdir()):
        raise ValueError("Training output must be empty; preserve existing checkpoints")
    enter_src()
    from utils.configurator import Config
    from utils.quick_start import _load_split_data
    from utils.utils import get_model, get_trainer, init_seed
    from utils.logger import init_logger
    from popularity_motivation_metrics import checked_epoch_result
    fixed.update(seed=args.seed, gpu_id=args.gpu_id, save_trained_model=True,
                 checkpoint_dir=str(output), log_suffix="motivation_{}_{}".format(args.model, args.seed))
    if args.cpu:
        fixed["use_gpu"] = False
    config = Config(args.model, args.dataset, fixed)
    for key in config["hyper_parameters"]:
        value = config[key]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("Fix search parameter {} to one value in --config".format(key))
            config[key] = value[0]
    config["hyper_parameters"] = ["seed"]
    if config["epochs"] < 2 or not config["req_training"]:
        raise ValueError("Use full training, not an epoch-0/initialization-only run")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_config.json", config.final_config_dict)
    init_seed(config["seed"])
    init_logger(config)
    loaders = _load_split_data(config, logging.getLogger(__name__))
    original_split = split_signature(loaders, config)
    original_features = feature_fingerprints(loaders[0].dataset, config)
    loaders[0].pretrain_setup()
    model = get_model(args.model)(config, loaders[0]).to(config["device"])

    class FiniteLossTrainer(get_trainer()):
        def _train_epoch(self, *epoch_args, **epoch_kwargs):
            result = super()._train_epoch(*epoch_args, **epoch_kwargs)
            return checked_epoch_result(result)

    trainer = FiniteLossTrainer(config, model)
    trainer.fit(loaders[0], valid_data=loaders[1], test_data=loaders[2], saved=True)
    checkpoint = output / (args.model + "-" + args.dataset + "-best.pt")
    if not checkpoint.is_file():
        raise RuntimeError("Training did not produce a best checkpoint")
    write_json(output / "training_complete.json", {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
        "status": "completed_without_nonfinite_loss", "split_sha256": original_split, "feature_sha256": original_features})
    print("Completed training: " + str(checkpoint))


def load_model(path, expected_model, args):
    import numpy as np
    import torch
    from infer import _torch_load, _clean_state_dict, RUNTIME_CONFIG_KEYS
    from utils.configurator import Config
    from utils.quick_start import _load_split_data
    from utils.utils import get_model, init_seed
    checkpoint = _torch_load(path)
    required = {"model", "dataset", "config", "epoch", "state_dict", "valid_score", "valid_metric"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint) or not isinstance(checkpoint["config"], dict):
        raise ValueError("Need a validation-selected Trainer checkpoint with config/epoch; naked weights are unsupported")
    if checkpoint["model"] != expected_model or checkpoint["dataset"] != args.dataset:
        raise ValueError("Checkpoint model/dataset differs from requested experiment: " + str(path))
    cfg = {key: value for key, value in checkpoint["config"].items() if key not in RUNTIME_CONFIG_KEYS}
    if cfg.get("model") != expected_model or cfg.get("dataset") != args.dataset:
        raise ValueError("Checkpoint config and metadata disagree")
    if not np.isfinite(checkpoint["valid_score"]):
        raise ValueError("Checkpoint validation score must be finite")
    cfg.update(gpu_id=args.gpu_id, data_path=args.data_root + os.sep, eval_batch_size=args.batch_size)
    if args.cpu:
        cfg["use_gpu"] = False
    config = Config(expected_model, args.dataset, cfg)
    init_seed(int(config["seed"]))
    loaders = _load_split_data(config, logging.getLogger(__name__))
    train_data = loaders[0]
    train_data.pretrain_setup()
    model = get_model(expected_model)(config, train_data).to(config["device"])
    state = _clean_state_dict(checkpoint["state_dict"])
    history_verified = False
    for key in ("history_crow_indices", "history_col_indices"):
        if key in state and not torch.equal(getattr(model, key).cpu(), state[key].cpu()):
            raise ValueError("Checkpoint training history differs from current split: " + key)
        if key in state:
            history_verified = True
    model.load_state_dict(state, strict=True)
    if hasattr(model, "set_epoch"):
        model.set_epoch(int(checkpoint["epoch"]))
    model.eval()
    if hasattr(model, "clear_eval_target_cache"):
        model.clear_eval_target_cache()
    metadata = {key: checkpoint[key] for key in ("model", "dataset", "epoch", "valid_metric", "valid_score")}
    metadata.update(checkpoint=str(path), checkpoint_sha256=sha256(path), training_seed=config["seed"],
                    training_completion="Check training log; best epoch alone does not certify run completion",
                    history_buffer_check="verified" if history_verified else "unavailable")
    marker = Path(path).parent / "training_complete.json"
    if marker.is_file():
        finished = json.loads(marker.read_text(encoding="utf-8"))
        if finished.get("sha256") != metadata["checkpoint_sha256"]:
            raise ValueError("Training manifest checkpoint hash differs from supplied weights")
        metadata["training_data_manifest"] = finished
        if finished.get("status") == "completed_without_nonfinite_loss":
            metadata["training_completion"] = "Completed by this experiment's train command; checkpoint hash verified"
    return model, config, loaders, metadata


def split_signature(loaders, config):
    import numpy as np
    digest = hashlib.sha256()
    for loader in loaders:
        frame = loader.dataset.df
        pairs = frame[[config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]]].to_numpy(dtype=np.int64)
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        digest.update(np.asarray(pairs.shape, dtype="<i8").tobytes())
        digest.update(pairs.astype("<i8").tobytes())
    return digest.hexdigest()


def feature_fingerprints(dataset, config):
    return {kind: sha256(Path(dataset.dataset_path) / config[key])
            for kind, key in (("image", "vision_feature_file"), ("text", "text_feature_file"))}


def verify_training_data(manifest, current_split, current_features):
    if "split_sha256" not in manifest or "feature_sha256" not in manifest:
        return "unverified: original training split/features not fingerprinted; verify original data independently"
    if manifest["split_sha256"] != current_split:
        raise ValueError("Current data differs from the original training split")
    if manifest["feature_sha256"] != current_features:
        raise ValueError("Current data differs from the original training features")
    return "verified: original training split and features match saved fingerprints"


def pack(ragged):
    import numpy as np
    return np.r_[0, np.cumsum([len(row) for row in ragged])], np.concatenate(ragged)


def unpack(offsets, values):
    return [values[start:end] for start, end in zip(offsets[:-1], offsets[1:])]


def export_support(output, modes, config, train_dataset, users, histories, item_chunk):
    """Exact supports for every eligible pair, computed once and shared by models."""
    import numpy as np
    import torch
    from utils.sis_support_cache import load_mm_item_features
    device = config["device"]
    features = load_mm_item_features(config, train_dataset).to(device)
    n_items = features.shape[0]
    files = []
    if "histl5" in modes:
        path = output / "support_HistL5.npy"
        support = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(users), n_items))
        with torch.no_grad():
            for row, history in enumerate(histories):
                hist = features[torch.as_tensor(history, device=device)].T
                length = min(5, len(history))
                for start in range(0, n_items, item_chunk):
                    sims = features[start:start + item_chunk] @ hist
                    support[row, start:start + item_chunk] = sims.topk(length, dim=1).values.mean(dim=1).cpu().numpy()
                support[row, history] = np.nan
                if (row + 1) % 500 == 0:
                    support.flush()
                    print("HistL5 support: {}/{} users".format(row + 1, len(users)), flush=True)
        support.flush()
        del support
        files.append("HistL5")
    if "sis" in modes:
        from types import SimpleNamespace
        from utils.sis_support_cache import build_sis_support_cache
        # Own fixed graph from equal-weight raw feature fusion, never a model's mm_adj cache.
        source = output / "sis_source"
        source.mkdir()
        row_ids, col_ids, values = [], [], []
        with torch.no_grad():
            for start in range(0, n_items, item_chunk):
                cosine = features[start:start + item_chunk] @ features.T
                indices = torch.argsort(cosine, dim=1, descending=True, stable=True)[:, :10]
                weights = cosine.gather(1, indices).clamp_min(0)
                row_ids.append(torch.arange(start, start + len(indices), device=device).repeat_interleave(10))
                col_ids.append(indices.flatten())
                values.append(weights.flatten())
            rows, cols, weights = torch.cat(row_ids), torch.cat(col_ids), torch.cat(values)
            degree = torch.zeros(n_items, device=device).scatter_add_(0, rows, weights)
            inv = degree.clamp_min(1e-12).rsqrt()
            graph = torch.sparse_coo_tensor(torch.stack([rows, cols]), weights * inv[rows] * inv[cols],
                                            (n_items, n_items)).coalesce().cpu()
        torch.save(graph, source / "mm_adj_10.pt")
        fixed = dict(dataset=config["dataset"], vision_feature_file=str(Path(train_dataset.dataset_path) / config["vision_feature_file"]),
                     text_feature_file=str(Path(train_dataset.dataset_path) / config["text_feature_file"]),
                     pop_slice_cache_dir=str(source), pop_slice_mm_knn_k=10,
                     pop_slice_wavelet_scales=[.5, 1., 2.], pop_slice_cheb_order=5,
                     pop_slice_lambda_max=2., pop_slice_threshold_sample_size=0)
        proxy = SimpleNamespace(dataset_path=str(source), df=train_dataset.df, uid_field=train_dataset.uid_field,
                                iid_field=train_dataset.iid_field, user_num=train_dataset.user_num, item_num=n_items)
        _, payload = build_sis_support_cache(fixed, proxy)
        item_m = payload["item_mainstream"].float().to(device)
        item_n = payload["item_niche"].float().to(device)
        user_m = payload["user_mainstream_proto"].float().to(device)
        user_n = payload["user_niche_proto"].float().to(device)
        support = np.lib.format.open_memmap(output / "support_SIS.npy", mode="w+", dtype=np.float32,
                                            shape=(len(users), n_items))
        with torch.no_grad():
            for start in range(0, len(users), 64):
                u = torch.as_tensor(users[start:start + 64], device=device)
                support[start:start + len(u)] = (.5 * (user_m[u] @ item_m.T + user_n[u] @ item_n.T)).cpu().numpy()
            for row, history in enumerate(histories):
                support[row, history] = np.nan
        support.flush()
        del support
        files.append("SIS")
    return files


def analyze(args):
    import numpy as np
    import torch
    from popularity_motivation_metrics import masked_topk
    output = Path(args.output).resolve()
    checkpoint_paths = {"PNGRec": Path(args.pngrec_checkpoint).resolve(strict=True),
                        "PRISM": Path(args.prism_checkpoint).resolve(strict=True)}
    args.data_root = str(Path(args.data_root).resolve(strict=True))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Analysis output must be empty; use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    enter_src()
    archive, metadata = {}, {"dataset": args.dataset, "checkpoints": {}, "protocol": {
        "cohort": "All test users with nonempty training history; sorted by user ID",
        "candidates": "Entire catalog minus this user's distinct training items; validation items remain eligible",
        "head": "Top floor(0.2 * catalog size) by train interaction count, item ID ascending for ties",
        "support_bins": "Exact pooled eligible-candidate quintiles; shared across models; ties kept together",
        "low_support": "Strictly below exact eligible-candidate Q30",
        "lift": "Selected fraction / eligible-candidate fraction, pooled over user-item pairs",
        "hits": "Held-out test interaction, not a dislike label for unobserved items",
        "inference": "Strict saved-config weights; saved epoch restored; tied scores ordered by item ID",
        "causality": "Observational concentration/misalignment only; no causal popularity claim",
        "sis_graph": "Separate deterministic k=10 graph from equal-weight normalized raw modality fusion",
    }}
    signature = None
    for name in MODELS:
        model, config, loaders, checkpoint_meta = load_model(checkpoint_paths[name], name, args)
        current_signature = split_signature(loaders, config)
        if signature is not None and current_signature != signature:
            raise ValueError("Models do not use the same train/validation/test split")
        signature = current_signature
        train_ds, test_ds = loaders[0].dataset, loaders[2].dataset
        uid, iid = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
        history_map = {int(user): np.unique(group[iid].to_numpy(dtype=int)) for user, group in train_ds.df.groupby(uid)}
        test_map = {int(user): np.unique(group[iid].to_numpy(dtype=int)) for user, group in test_ds.df.groupby(uid)}
        cohort = np.array(sorted(set(history_map) & set(test_map)), dtype=np.int64)
        if not len(cohort):
            raise ValueError("No test users with training history")
        histories, positives = [history_map[u] for u in cohort], [test_map[u] for u in cohort]
        if any(np.intersect1d(h, t).size for h, t in zip(histories, positives)):
            raise ValueError("Train/test item overlap is incompatible with masked ranking")
        feature_hashes = feature_fingerprints(train_ds, config)
        checkpoint_meta["training_data_verification"] = verify_training_data(
            checkpoint_meta.get("training_data_manifest", {}), current_signature, feature_hashes)
        if checkpoint_meta["training_data_verification"].startswith("unverified"):
            print(name + ": " + checkpoint_meta["training_data_verification"], flush=True)
        if name == MODELS[0]:
            archive.update(users=cohort, counts=np.bincount(train_ds.df[iid], minlength=train_ds.item_num))
            archive["history_offsets"], archive["history_items"] = pack(histories)
            archive["test_offsets"], archive["test_items"] = pack(positives)
            shared_config, shared_train_ds = config, train_ds
            metadata.update(interactions_sha256=sha256(Path(train_ds.dataset_path) / config["inter_file_name"]),
                            split_sha256=signature, n_users=len(cohort), n_items=train_ds.item_num)
            metadata["feature_sha256"] = feature_hashes
        elif not np.array_equal(cohort, archive["users"]) or train_ds.item_num != len(archive["counts"]):
            raise ValueError("Models do not use the same user/item universe")
        elif feature_hashes != metadata["feature_sha256"]:
            raise ValueError("Models do not use the same raw multimodal features")
        predictions = []
        with torch.no_grad():
            for start in range(0, len(cohort), args.batch_size):
                users = torch.as_tensor(cohort[start:start + args.batch_size], device=config["device"])
                scores = model.full_sort_predict([users]).detach().cpu().numpy()
                if scores.shape != (len(users), train_ds.item_num):
                    raise ValueError("Model full-sort output has unexpected dimensions")
                predictions.extend(masked_topk(score, history_map[int(user)], args.topk)
                                   for user, score in zip(cohort[start:start + args.batch_size], scores))
                if start % (args.batch_size * 20) == 0:
                    print("{} ranking: {}/{} users".format(name, start + len(users), len(cohort)), flush=True)
        archive[name] = np.asarray(predictions, dtype=np.int64)
        metadata["checkpoints"][name] = checkpoint_meta
        write_json(output / (name + "_resolved_config.json"), config.final_config_dict)
        if hasattr(model, "clear_eval_target_cache"):
            model.clear_eval_target_cache()
        del model, scores, loaders
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    np.savez_compressed(output / "rankings.npz", **archive)
    modes = ["histl5", "sis"] if args.support == "both" else [args.support]
    metadata["supports"] = export_support(output, modes, shared_config, shared_train_ds, archive["users"],
                                         unpack(archive["history_offsets"], archive["history_items"]), args.item_chunk)
    metadata["export_complete"] = True
    write_json(output / "metadata.json", metadata)
    report(argparse.Namespace(input=str(output), bootstrap=args.bootstrap, seed=args.seed, no_plots=args.no_plots))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    import numpy as np
    from popularity_motivation_metrics import evaluate, divide
    directory = Path(args.input).resolve()
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    with np.load(directory / "rankings.npz", allow_pickle=False) as data:
        users, counts = data["users"], data["counts"]
        histories = unpack(data["history_offsets"], data["history_items"])
        tests = unpack(data["test_offsets"], data["test_items"])
        recommendations = {name: data[name] for name in MODELS}
    for mode in metadata["supports"]:
        support = np.load(directory / ("support_" + mode + ".npy"), mmap_mode="r", allow_pickle=False)
        result, arrays = evaluate(users, histories, tests, counts, support, recommendations, args.bootstrap, args.seed)
        result.update(support=mode, provenance=metadata)
        output = directory / mode
        output.mkdir(exist_ok=True)
        write_json(output / "summary.json", result)
        np.savez_compressed(output / "statistics.npz", **arrays)
        cells = []
        for name in MODELS:
            candidates = arrays["candidate_cells"].sum(axis=0)
            positives = arrays["positive_cells"].sum(axis=0)
            selected = arrays[name + "_selected_cells"].sum(axis=0)
            hits = arrays[name + "_hit_cells"].sum(axis=0)
            for cell in range(25):
                cells.append(dict(model=name, popularity_bin=cell % 5 + 1, support_bin=cell // 5 + 1,
                    candidates=int(candidates[cell]), test_positives=int(positives[cell]), selected=int(selected[cell]),
                    hits=int(hits[cell]), selection_lift=_csv_value(arrays[name + "_lift"][cell]),
                    hit_rate=_csv_value(divide(hits[cell], selected[cell]).item()),
                    candidate_positive_rate=_csv_value(divide(positives[cell], candidates[cell]).item())))
        write_csv(output / "cells.csv", cells)
        columns = ["candidate_count", "head_candidates", "risk_candidates", "head_selected", "risk_selected",
                   "risk_hits", "supported_head_selected", "supported_head_hits", "hits", "recall", "ndcg"]
        per_user = [dict(user_id=int(user), model=name, **dict(zip(columns, arrays[name + "_rows"][row])))
                    for name in MODELS for row, user in enumerate(users)]
        write_csv(output / "per_user.csv", per_user)
        write_csv(output / "by_rank.csv", [dict(model=name, **row) for name in MODELS for row in result["models"][name]["by_rank"]])
        write_csv(output / "metrics.csv", [dict(model=name, **{key: value for key, value in result["models"][name].items()
                                                              if key not in ("uncertainty", "by_rank")}) for name in MODELS])
        if not args.no_plots:
            plot(output, result, arrays)
        print("{} report: {}".format(mode, output), flush=True)


def _csv_value(value):
    import math
    return float(value) if math.isfinite(value) else ""


def plot(output, result, arrays):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import FancyBboxPatch, Rectangle
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    lifts = [arrays[name + "_lift"].reshape(5, 5) for name in MODELS]
    finite = np.concatenate([v[np.isfinite(v)] for v in lifts])
    upper = max(2., float(finite.max()) if finite.size else 2.)
    norm = TwoSlopeNorm(vmin=0., vcenter=1., vmax=upper)
    fig = plt.figure(figsize=(7.8, 3.9), facecolor="white")
    axes = []
    cmap = LinearSegmentedColormap.from_list(
        "support_lift", ["#cbeaf7", "#8ded9b", "#f1dc4d"]
    ).with_extremes(bad="#e6e6e6")
    edges = np.linspace(0., 100., 6)
    risk_support_percentile = 100. * result["low_support_quantile"]
    for left in (.012, .508):
        # Figure coordinates keep the card border independent of the data axes.
        fig.add_artist(FancyBboxPatch(
            (left, .205), .48, .765, boxstyle="round,pad=0.008,rounding_size=0.02",
            transform=fig.transFigure, facecolor="#fcfcfc", edgecolor="#e0e4e8",
            linewidth=.6, zorder=0
        ))
        axes.append(fig.add_axes([left + .062, .34, .394, .50]))
    for idx, (ax, name, values) in enumerate(zip(axes, MODELS, lifts)):
        image = ax.pcolormesh(edges, edges, np.ma.masked_invalid(values),
                             cmap=cmap, norm=norm, shading="flat",
                             edgecolors="white", linewidth=.55)
        ax.add_patch(Rectangle(
            (80., 0.), 20., risk_support_percentile, fill=False,
            edgecolor="#ff6945", linewidth=1.4, linestyle=(0, (2, 2)),
            clip_on=False, zorder=3
        ))
        ax.text(90., risk_support_percentile + 3., "Risk zone", color="#d94b2d",
                ha="center", va="bottom", fontsize=7)
        ax.set_xlim(0., 100.)
        ax.set_ylim(0., 100.)
        ax.set_xticks(edges)
        ax.set_yticks(edges)
        ax.tick_params(axis="both", length=0, pad=4, labelsize=6, colors="#647080")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Item popularity percentile →", fontsize=8, labelpad=7)
        ax.set_ylabel(result["support"] + " support percentile →", fontsize=8, labelpad=5)
        title = "(a) Baseline (PNGRec)" if idx == 0 else "(b) PRISM"
        fig.text(.252 + idx * .496, .925, title, ha="center", fontsize=10)
    colorbar_ax = fig.add_axes([.24, .11, .52, .025])
    colorbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal")
    ticks = sorted(set([0., 1.] + [v for v in (2., 5., 10.) if v < upper] + [upper]))
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(["{:.2f}".format(v) if v == upper else "{:g}".format(v) for v in ticks])
    colorbar.ax.tick_params(length=2, labelsize=6)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Top-{} selection lift (1 = candidate share; shared scale)".format(result["topk"]), fontsize=8)
    # The dashed box marks the exact risk definition; cells remain quintile summaries.
    fig.text(.5, .012, "{} · {} · Risk zone: popularity top 20%, support < Q{:g}".format(
        result["provenance"]["dataset"], result["support"], risk_support_percentile
    ), ha="center", fontsize=7, color="#647080")
    for ext in ("pdf", "png"):
        fig.savefig(output / ("figure1_selection_lift." + ext), dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2), layout="constrained")
    annotations, hit_upper = [], .04
    for idx, name in enumerate(MODELS):
        values = result["models"][name]
        axes[0].bar(np.arange(2) + (idx - .5) * .32,
                    [values["head_exposure"], values["head_candidate_share"]], width=.32, label=name)
        heights = [values["risk_hit_rate"], values["supported_head_hit_rate"]]
        positions = np.arange(2) + (idx - .5) * .32
        bars = axes[1].bar(positions,
                           [np.nan if v is None else v for v in heights], width=.32, label=name)
        for position, key, height in zip(positions, ("risk_hit_rate", "supported_head_hit_rate"), heights):
            ci = values["uncertainty"][key]["ci95"]
            if height is not None and ci is not None:
                # Draw the actual percentile interval even when a skewed bootstrap
                # interval does not bracket its point estimate.
                axes[1].vlines(position, ci[0], ci[1], color="black", linewidth=.8)
                axes[1].hlines(ci, position - .035, position + .035, color="black", linewidth=.8)
        for bar, key, height, count in zip(bars, ("risk_hit_rate", "supported_head_hit_rate"), heights,
                                          [values["risk_selected_count"], values["supported_head_selected_count"]]):
            ci = values["uncertainty"][key]["ci95"]
            top = max(0 if height is None else height, ci[1] if ci is not None else 0)
            hit_upper = max(hit_upper, top)
            annotations.append((bar.get_x() + bar.get_width() / 2, top, count))
    axes[0].set_xticks([0, 1], ["Head exposure", "Head candidate share"])
    axes[0].set_ylabel("Fraction of positions / candidate pairs")
    axes[1].set_xticks([0, 1], ["Head + low support", "Head + other support"])
    axes[1].set_ylabel("Held-out hit rate among selected items")
    axes[0].set_ylim(0, 1.08)
    axes[1].set_ylim(0, min(1.12, hit_upper * 1.3))
    for x, top, count in annotations:
        axes[1].text(x, top + hit_upper * .04, "n={}".format(count), ha="center", va="bottom", fontsize=7)
    fig.suptitle("Exposure and held-out hits · " + result["provenance"]["dataset"], fontsize=11)
    for ax in axes:
        ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(output / ("exposure_and_hit_rate." + ext), dpi=300)
    plt.close(fig)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Optional full training of one model/seed with its own best-checkpoint directory")
    t.add_argument("--model", choices=MODELS, required=True)
    t.add_argument("--dataset", default="baby")
    t.add_argument("--config", help="Fixed JSON overrides, using the model's validated settings")
    t.add_argument("--output", required=True)
    t.add_argument("--seed", type=int, default=999)
    t.add_argument("--gpu-id", default="0")
    t.add_argument("--cpu", action="store_true")
    t.set_defaults(func=train)
    a = sub.add_parser("analyze", help="Export shared rankings/supports and generate reports for two best checkpoints")
    a.add_argument("--pngrec-checkpoint", required=True)
    a.add_argument("--prism-checkpoint", required=True)
    a.add_argument("--dataset", default="baby")
    a.add_argument("--data-root", default=str(ROOT / "data"))
    a.add_argument("--output", required=True)
    a.add_argument("--support", choices=("histl5", "sis", "both"), default="histl5")
    a.add_argument("--topk", type=positive_int, default=20)
    a.add_argument("--batch-size", type=positive_int, default=64)
    a.add_argument("--item-chunk", type=positive_int, default=1024)
    a.add_argument("--gpu-id", default="0")
    a.add_argument("--cpu", action="store_true")
    r = sub.add_parser("report", help="Repeat statistics/plots from exported data; no torch or original data needed")
    r.add_argument("--input", required=True)
    for command in (a, r):
        command.add_argument("--bootstrap", type=int, default=500)
        command.add_argument("--seed", type=int, default=2026, help="Paired user bootstrap seed")
        command.add_argument("--no-plots", action="store_true")
    a.set_defaults(func=analyze)
    r.set_defaults(func=report)
    args = parser.parse_args()
    if hasattr(args, "bootstrap") and args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()
