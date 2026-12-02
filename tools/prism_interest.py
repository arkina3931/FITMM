#!/usr/bin/env python
"""Train, analyze and plot the PRISM interest-representation experiment.

All CLI paths are resolved from the caller's directory before switching to src.
Heavy training/plotting dependencies are imported only by the relevant command.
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
MODELS = {"full": "PRISM", "single": "PRISM", "wo_m3": "PRISM_WO_M3"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=str, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_fingerprint(config):
    ignored = {"seed", "device", "gpu_id", "gpu_id_list", "checkpoint_dir", "data_path",
               "log_suffix", "log_file", "pop_items", "warm_users", "hyper_parameters",
               "save_trained_model", "save_recommended_topk", "recommend_topk"}
    fixed = {k: v for k, v in config.items() if k not in ignored}
    encoded = json.dumps(fixed, sort_keys=True, default=str, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def enter_src():
    sys.path.insert(0, str(ROOT / "src"))
    os.chdir(ROOT / "src")


def train(args):
    output = Path(args.output).resolve()
    overrides = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    checkpoint = output / (MODELS[args.variant] + "-" + args.dataset + "-best.pt")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Training output must be empty; use a new directory to preserve previous checkpoints.")
    enter_src()
    from utils.configurator import Config
    from utils.quick_start import quick_start
    overrides.update(seed=args.seed, gpu_id=args.gpu_id, save_trained_model=True,
                     checkpoint_dir=str(output), log_suffix="interest_{}_{}".format(args.variant, args.seed))
    if args.cpu:
        overrides["use_gpu"] = False
    if args.variant == "single":
        overrides["prism_niche_num_slots"] = 1
    config = Config(MODELS[args.variant], args.dataset, overrides)
    # No implicit sweep: each output must represent exactly one model and seed.
    for key in config["hyper_parameters"]:
        value = config[key]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("Fix hyperparameter {} to one value in --config before training.".format(key))
            config[key] = value[0]
    config["hyper_parameters"] = ["seed"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_config.json", config.final_config_dict)
    quick_start(MODELS[args.variant], args.dataset, config.final_config_dict, save_model=True)
    if not checkpoint.is_file():
        raise RuntimeError("Training produced no checkpoint; inspect the training log.")
    print("Checkpoint: {}".format(checkpoint))


def load_analysis_model(args):
    import torch
    from infer import _torch_load, _clean_state_dict, _extract_state_dict, RUNTIME_CONFIG_KEYS
    from utils.configurator import Config
    from utils.quick_start import _load_split_data
    from utils.utils import init_seed, get_model
    checkpoint = _torch_load(args.checkpoint)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("Analysis requires a Trainer checkpoint with saved config and epoch, not a bare state_dict.")
    if "epoch" not in checkpoint:
        raise ValueError("Checkpoint epoch is required to restore PRISM's flow-speed schedule.")
    cfg = {k: v for k, v in checkpoint["config"].items() if k not in RUNTIME_CONFIG_KEYS}
    model_name, dataset = checkpoint.get("model"), checkpoint.get("dataset")
    if model_name not in ("PRISM", "PRISM_WO_M3") or not dataset:
        raise ValueError("Supported checkpoint models are PRISM (including K=1) and PRISM_WO_M3.")
    if cfg.get("model") != model_name or cfg.get("dataset") != dataset:
        raise ValueError("Checkpoint config and metadata disagree.")
    cfg.update(gpu_id=args.gpu_id)
    if args.cpu:
        cfg["use_gpu"] = False
    if args.data_root:
        cfg["data_path"] = str(Path(args.data_root)) + os.sep
    config = Config(model_name, dataset, cfg)
    init_seed(int(config["seed"]))
    train_data, valid_data, test_data = _load_split_data(config, logging.getLogger(__name__))
    train_data.pretrain_setup()
    model = get_model(model_name)(config, train_data).to(config["device"])
    state = _clean_state_dict(_extract_state_dict(checkpoint))
    for key in ("history_crow_indices", "history_col_indices"):
        if key in state and not torch.equal(getattr(model, key).cpu(), state[key].cpu()):
            raise ValueError("Checkpoint training history differs from current data: " + key)
    model.load_state_dict(state, strict=True)
    model.set_epoch(int(checkpoint["epoch"]))
    model.eval()
    model.clear_eval_target_cache()
    return model, config, (train_data, valid_data, test_data), checkpoint


def interaction_maps(loaders, config):
    import numpy as np
    maps = []
    for loader in loaders:
        frame = loader.dataset.df
        maps.append({int(u): np.unique(group[config["ITEM_ID_FIELD"]].to_numpy(dtype=int))
                     for u, group in frame.groupby(config["USER_ID_FIELD"], sort=True)})
    return maps


def analyze(args):
    import numpy as np
    import torch
    from prism_interest_metrics import (affinity_margins, matched_controls, normalize,
                                        popularity_bins, ranking_metrics, select_cases, summarize_rows)
    output = Path(args.output).resolve()
    args.checkpoint = str(Path(args.checkpoint).resolve(strict=True))
    args.data_root = str(Path(args.data_root).resolve()) if args.data_root else None
    if output.exists() and any(output.iterdir()):
        raise ValueError("Analysis output must be empty; use a new directory.")
    enter_src()
    model, config, loaders, checkpoint = load_analysis_model(args)
    histories, validation, testing = interaction_maps(loaders, config)
    counts = np.bincount(loaders[0].dataset.df[config["ITEM_ID_FIELD"]].to_numpy(dtype=int),
                         minlength=model.num_item)
    # Exactly the repository's train-only Head split, including its tie handling.
    head = np.zeros(model.num_item, dtype=bool)
    head[list(config["pop_items"])] = True
    bins = popularity_bins(counts)
    profiles = [{"user_id": u, "train_count": len(items), "test_count": len(testing.get(u, [])),
                 "tail_ratio": float((~head[items]).mean())}
                for u, items in histories.items()
                if len(items) >= args.min_train and len(testing.get(u, [])) >= args.min_test]
    if not profiles:
        raise ValueError("No eligible users; lower --min-train/--min-test explicitly.")
    profiles.sort(key=lambda p: (p["tail_ratio"], p["user_id"]))
    for cohort, group in enumerate(np.array_split(np.arange(len(profiles)), 3)):
        for index in group:
            profiles[index]["cohort"] = cohort
    cases = select_cases(profiles, args.sample_seed)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", {"cases": cases, "eligible_users": profiles,
               "selection": "Train tail-ratio tertiles, ties by user ID; seeded random case per tertile."})
    np.savez_compressed(output / "popularity.npz", train_counts=counts, head=head, bins=bins)
    rows = []
    with torch.inference_mode():
        bundle = model._forward_bundle()
        item_main = bundle["item_pop"].cpu().numpy()
        item_niche = bundle["item_niche"].cpu().numpy()
        unit_main, unit_niche = normalize(item_main), normalize(item_niche)
        for start in range(0, len(profiles), args.batch_size):
            batch = profiles[start:start + args.batch_size]
            users = torch.tensor([p["user_id"] for p in batch], device=config["device"])
            proto = model._generate_positive_prototypes(users, bundle, use_eval_cache=True)
            base = (bundle["user_final"][users] @ bundle["item_final"].T).cpu().numpy()
            full = model._score_all_items(users, bundle, proto).cpu().numpy()
            arrays = {k: v.cpu().numpy() for k, v in proto.items() if isinstance(v, torch.Tensor)}
            for pos, profile in enumerate(batch):
                u = profile["user_id"]
                train_items, test_items = histories[u], testing[u]
                known = set(train_items) | set(validation.get(u, [])) | set(test_items)
                rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, u]))
                controls = matched_controls(test_items, known, bins, args.controls, rng)
                sample_ids = np.unique(np.concatenate([test_items] + controls))
                test_positions = np.searchsorted(sample_ids, test_items)
                control_positions = [np.searchsorted(sample_ids, c) for c in controls]
                main_before = bundle["user_pop"][u].cpu().numpy()[None]
                main_after = arrays["z_pop"][pos][None]
                if "z_niche_slots" in arrays:
                    niche_before, niche_after = arrays["user_niche_slots"][pos], arrays["z_niche_slots"][pos]
                    gates = arrays["niche_gate"][pos]
                else:
                    niche_before = bundle["user_niche"][u].cpu().numpy()[None]
                    niche_after = arrays["z_niche"][pos][None]
                    gates = np.ones(1)
                row = dict(profile)
                row.update(ranking_metrics(base[pos], full[pos], train_items, test_items, head, args.topk))
                for name, before, after, items, weights in (
                    ("main", main_before, main_after, unit_main, np.ones(1)),
                    ("niche", niche_before, niche_after, unit_niche, gates)):
                    # Same gates before/after isolate prototype generation; cosine per slot.
                    before_scores = (weights @ normalize(before)) @ items[sample_ids].T
                    after_scores = (weights @ normalize(after)) @ items[sample_ids].T
                    a, b, n = affinity_margins(before_scores, after_scores, test_positions, control_positions)
                    row[name + "_margin_before"], row[name + "_margin_after"] = a, b
                    row[name + "_margin_gain"] = b - a if a is not None else None
                    row[name + "_matched_count"] = n
                rows.append(row)
                if u in cases:
                    export_case(output, u, train_items, test_items, known, counts, head,
                                item_main, item_niche, main_before, main_after,
                                niche_before, niche_after, gates, controls, args)
            print("Analyzed {}/{} users".format(min(start + args.batch_size, len(profiles)), len(profiles)), flush=True)
    with (output / "per_user.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    inter_path = Path(config["data_path"]) / config["dataset"] / config["inter_file_name"]
    summary = {"model": config["model"], "dataset": config["dataset"], "training_seed": config["seed"],
               "epoch": checkpoint["epoch"], "slots": model.niche_num_slots if config["model"] == "PRISM" else 0,
               "checkpoint": args.checkpoint, "checkpoint_sha256": fingerprint(args.checkpoint),
               "training_config_sha256": training_fingerprint(checkpoint["config"]),
               "interactions_sha256": fingerprint(inter_path), "n_users": len(rows),
               "eligible_users_sha256": hashlib.sha256(np.sort([r["user_id"] for r in rows]).astype("<i8").tobytes()).hexdigest(),
               "head_sha256": hashlib.sha256(head.tobytes()).hexdigest(),
               "analysis_args": vars(args), "metrics": summarize_rows(rows),
               "protocol": {"head": "Repository pop_items: top 20% of train-observed items by interaction count",
                            "ranking": "All items; train items masked; ties by ascending item ID",
                            "controls": "Train-count deciles; exclude train, valid and test; skip empty pools",
                            "aggregation": "Within user first, then equally weighted users",
                            "ranking_comparison": "Base vs actual full score from the same checkpoint"}}
    # argparse's function object is not useful provenance.
    summary["analysis_args"] = {k: v for k, v in vars(args).items() if k != "func"}
    write_json(output / "summary.json", summary)
    write_json(output / "resolved_config.json", config.final_config_dict)
    model.clear_eval_target_cache()
    if not args.no_plots:
        plot_directory(output, args.projection, args.sample_seed, args.perplexity)
    print("Results: {}".format(output))


def export_case(output, user, train_items, test_items, known, counts, head,
                item_main, item_niche, main_before, main_after,
                niche_before, niche_after, gates, controls, args):
    import numpy as np
    rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, user, 1]))
    available = np.ones(len(counts), dtype=bool)
    available[list(known)] = False
    background = []
    for mask, size in ((head, args.background // 2), (~head, args.background - args.background // 2)):
        pool = np.flatnonzero(available & mask)
        background.extend(rng.choice(pool, min(size, len(pool)), replace=False))
    ids = np.concatenate((train_items, test_items, np.asarray(background, dtype=int)))
    roles = np.repeat(["train", "test", "background"], [len(train_items), len(test_items), len(background)])
    heat_ids = np.asarray(sorted(test_items, key=lambda i: (-counts[i], i))[:40])
    from prism_interest_metrics import normalize
    affinity = np.concatenate((normalize(main_after) @ normalize(item_main[heat_ids]).T,
                               normalize(niche_after) @ normalize(item_niche[heat_ids]).T))
    niche_scores = (gates @ niche_after) @ item_niche[heat_ids].T
    offsets = np.cumsum([0] + [len(c) for c in controls])
    np.savez_compressed(output / "case_{}.npz".format(user), user_id=user, item_ids=ids,
                        roles=roles, head=head[ids], train_counts=counts[ids],
                        item_main=item_main[ids], item_niche=item_niche[ids],
                        main_before=main_before, main_after=main_after,
                        niche_before=niche_before, niche_after=niche_after, gates=gates,
                        heat_ids=heat_ids, heat_head=head[heat_ids], affinity=affinity,
                        niche_scores=niche_scores, test_ids=test_items,
                        control_ids=np.concatenate(controls), control_offsets=offsets)


def plot_directory(directory, method, seed, perplexity):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prism_interest_metrics import project_joint
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with (directory / "per_user.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    files = sorted(p for p in directory.glob("case_*.npz") if p.stem[5:].isdigit())
    if not files:
        raise ValueError("No case archives in " + str(directory))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
            coordinates = {}
            for ax, stream, title in zip(axes[0], ("main", "niche"),
                                         ("(a) Mainstream interest", "(b) Niche interests")):
                items, before, after = (data[stream_key] for stream_key in
                                         ("item_" + stream, stream + "_before", stream + "_after"))
                projected_after = after
                if stream == "niche":
                    projected_after = np.concatenate((after, (data["gates"] @ after)[None]))
                xy = project_joint(items, before, projected_after, method, seed, perplexity)
                coordinates[stream] = xy
                n, k = len(items), len(before)
                for role, marker in (("background", "."), ("train", "o"), ("test", "D")):
                    for is_head, color in ((True, "#D58532"), (False, "#327EA7")):
                        mask = (data["roles"] == role) & (data["head"] == is_head)
                        ax.scatter(xy[:n][mask, 0], xy[:n][mask, 1], marker=marker,
                                   c=color, s=12 if role == "background" else 30,
                                   alpha=.16 if role == "background" else .8,
                                   label=role + (" Head" if is_head else " Tail"))
                for j in range(k):
                    a, b = xy[n + j], xy[n + k + j]
                    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#555555"})
                    ax.scatter(*a, marker="*", s=135, facecolors="none", edgecolors="black")
                    ax.scatter(*b, marker="*", s=135, color="black")
                    label = "Main" if stream == "main" else "{} (w={:.2f})".format(j + 1, data["gates"][j])
                    ax.annotate(label, b, xytext=(5, 5), textcoords="offset points", fontsize=8)
                if stream == "niche":
                    ax.scatter(*xy[-1], marker="P", s=90, color="#8A398B", label="Gate mixture")
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel(method.upper() + "; hollow: before, filled: after")
                ax.legend(fontsize=6, loc="best", ncol=2)
            # Panel (c) uses cosine in original dimensions, with a shared [-1,1] scale.
            ax = axes[1, 0]
            im = ax.imshow(data["affinity"], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
            labels = ["Main"] + ["N{} w={:.2f}".format(i + 1, w) for i, w in enumerate(data["gates"])]
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xticks(range(len(data["heat_ids"])),
                          [str(i) + (" H" if h else " T") for i, h in zip(data["heat_ids"], data["heat_head"])],
                          rotation=90, fontsize=6)
            ax.set_title("(c) Held-out prototype affinity")
            ax.set_xlabel("Test item ID (first 40 by train popularity); H=Head, T=Tail")
            fig.colorbar(im, ax=ax, fraction=.045, label="Cosine similarity")
            ax = axes[1, 1]
            gains, names = [], []
            for group in ("head", "tail"):
                values = [float(r[group + "_rank_gain"]) for r in rows if r[group + "_rank_gain"] != ""]
                if values:
                    gains.append(values)
                    names.append(group.title() + " (n={})".format(len(values)))
            ax.boxplot(gains, showfliers=False)
            ax.set_xticks(range(1, len(names) + 1), names)
            ax.axhline(0, color="gray", linewidth=.8)
            ax.set_ylabel("Base rank - full rank (positive = improvement)")
            ax.set_title("(d) Ranking gain across eligible users")
            ax.text(.02, .98, "Mean Recall@{}: {:.4f} -> {:.4f}".format(
                summary["analysis_args"]["topk"], summary["metrics"]["all_recall_base"]["mean"],
                summary["metrics"]["all_recall_full"]["mean"]), transform=ax.transAxes, va="top", fontsize=8)
            fig.suptitle("{} | {} | user {} | {}".format(summary["dataset"], summary["model"],
                         int(data["user_id"]), method.upper()))
            fig.savefig(directory / (path.stem + "_" + method + ".pdf"))
            fig.savefig(directory / (path.stem + "_" + method + ".png"), dpi=300)
            plt.close(fig)
            np.savez_compressed(directory / (path.stem + "_" + method + "_coordinates.npz"), **coordinates)
    write_json(directory / ("plot_" + method + ".json"),
               {"projection": method, "seed": seed, "perplexity": perplexity, "cases": [p.name for p in files]})


def summarize(args):
    import numpy as np
    summaries = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.summaries]
    groups = {}
    references = {}
    for summary in summaries:
        reference = references.setdefault(summary["dataset"], summary)
        for key in ("interactions_sha256", "eligible_users_sha256", "head_sha256", "n_users", "protocol"):
            if summary[key] != reference[key]:
                raise ValueError("Incompatible run metadata: " + key)
        for key in ("min_train", "min_test", "topk", "controls", "sample_seed"):
            if summary["analysis_args"][key] != reference["analysis_args"][key]:
                raise ValueError("Incompatible analysis settings: " + key)
        key = (summary["dataset"], summary["model"], summary["slots"])
        groups.setdefault(key, []).append(summary)
    rows = []
    for (dataset, model, slots), runs in groups.items():
        if len({r["training_seed"] for r in runs}) != len(runs):
            raise ValueError("Duplicate training seeds in a comparison group.")
        if len({r["training_config_sha256"] for r in runs}) != 1:
            raise ValueError("Different fixed training configurations cannot be summarized as seed variation.")
        reference = runs[0]
        for metric in reference["metrics"]:
            values = [r["metrics"][metric]["mean"] for r in runs if r["metrics"][metric]["mean"] is not None]
            rows.append({"dataset": dataset, "model": model, "slots": slots, "metric": metric,
                         "n_seeds": len(values), "mean": float(np.mean(values)) if values else None,
                         "std": float(np.std(values, ddof=1)) if len(values) > 1 else None})
    with Path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Seed summary: " + args.output)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train one variant/seed and explicitly save its best checkpoint")
    t.add_argument("--dataset", required=True)
    t.add_argument("--variant", choices=MODELS, default="full")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--config", help="JSON object with fixed dataset-specific training overrides")
    t.add_argument("--output", required=True, help="Empty checkpoint directory")
    t.set_defaults(func=train)
    a = sub.add_parser("analyze", help="Analyze a saved PRISM/PRISM_WO_M3 checkpoint")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--output", required=True, help="Empty result directory")
    a.add_argument("--data-root", help="Optional root containing dataset folders")
    a.add_argument("--min-train", type=positive, default=20)
    a.add_argument("--min-test", type=positive, default=5)
    a.add_argument("--topk", type=positive, default=20)
    a.add_argument("--batch-size", type=positive, default=32)
    a.add_argument("--controls", type=positive, default=50)
    a.add_argument("--background", type=positive, default=300)
    a.add_argument("--no-plots", action="store_true", help="Export data/metrics only; plot later on another machine")
    a.set_defaults(func=analyze)
    p = sub.add_parser("plot", help="Redraw exported cases without PyTorch or original features")
    p.add_argument("--input", required=True)
    p.set_defaults(func=lambda args: plot_directory(Path(args.input).resolve(), args.projection,
                                                  args.sample_seed, args.perplexity))
    for command in (a, p):
        command.add_argument("--projection", choices=("pca", "tsne"), default="pca")
        command.add_argument("--sample-seed", type=int, default=2026)
        command.add_argument("--perplexity", type=float, default=30.)
    for command in (t, a):
        command.add_argument("--gpu-id", "--gpu_id", default="0")
        command.add_argument("--cpu", action="store_true")
    s = sub.add_parser("summarize", help="Aggregate user means across independent training seeds")
    s.add_argument("--summaries", nargs="+", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(func=summarize)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
