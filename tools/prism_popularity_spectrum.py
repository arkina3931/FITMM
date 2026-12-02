#!/usr/bin/env python
"""Popularity-wise spectral characteristics: checkpoint export, input diagnostic, plot.

Run from the repository root. All paths are resolved before entering src.
"""
import argparse
import csv
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from prism_interest import ROOT, enter_src, fingerprint, training_fingerprint, write_json

FILTER = {"low": "H_2 X", "mid": "(H_1-H_2) X", "high": "(I-H_1) X",
          "H_s": "exp(-s L), sparse Chebyshev approximation",
          "energy": "squared row norm; normalize by sum of the three response energies",
          "orthogonal": False}
COLORS = ("#80B1C2", "#F3C6A0", "#4B6EAF")


def train_counts(path, n_items, item_field="itemID", split_field="x_label", delimiter="\t"):
    import numpy as np
    counts = np.zeros(n_items, dtype=np.int64)
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            if int(row[split_field]) == 0:
                counts[int(row[item_field])] += 1
    return counts


def reserve_output(path):
    output = Path(path).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve previous experiments: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_run(output, counts, energy, channels, metadata, n_groups):
    import numpy as np
    from prism_spectrum_metrics import group_statistics, popularity_groups
    groups = popularity_groups(counts, n_groups)
    stats = group_statistics(energy, groups, n_groups)
    if not np.isfinite(stats["composition"]).all():
        raise ValueError("An entire group/channel has zero energy; inspect this model or feature source")
    metadata.update(n_groups=n_groups, channels=channels, grouping="Equal item count, ascending train interaction count; ties by item ID",
                    cold_items_excluded=int((counts == 0).sum()))
    stem = metadata["dataset"] + "_" + ("input" if metadata["kind"] == "input" else "seed_" + str(metadata["seed"]))
    target = output / (stem + ".npz")
    if target.exists():
        raise ValueError("Duplicate dataset/seed output: " + str(target))
    np.savez_compressed(target, counts=counts, groups=groups, energy=energy,
                        channels=np.asarray(channels), metadata=json.dumps(metadata, default=str), **stats)
    write_json(output / (stem + ".json"), metadata)
    return target


def export_checkpoints(args):
    import numpy as np
    import torch
    from prism_interest import load_analysis_model
    paths = [Path(p).resolve(strict=True) for p in args.checkpoints] if args.checkpoints else sorted(
        Path(args.checkpoint_dir).resolve(strict=True).rglob("PRISM-*-best.pt"))
    if not paths:
        raise ValueError("No PRISM-*-best.pt checkpoints in the supplied directory")
    output = reserve_output(args.output)
    data_root = str(Path(args.data_root).resolve()) if args.data_root else None
    enter_src()
    archives = []
    for path in paths:
        model, config, loaders, checkpoint = load_analysis_model(SimpleNamespace(
            checkpoint=str(path), gpu_id=args.gpu_id, cpu=args.cpu, data_root=data_root))
        if config["model"] != "PRISM" or "valid_score" not in checkpoint or not np.isfinite(checkpoint["valid_score"]):
            raise ValueError("Use a validation-selected full PRISM checkpoint")
        module = model.freq_module
        with torch.inference_mode():
            id_rep, visual, text = model._encode_modalities()
            item_rep = torch.cat((id_rep, visual, text), dim=1)[model.num_user:]
            graph_rep = model._prism_item_graph_propagate(item_rep)
            item_bands = module.graph_wavelet_decompose_separate(item_rep, module.item_rescaled_laplacian)
            graph_bands = module.graph_wavelet_decompose_separate(graph_rep, module.item_rescaled_laplacian)
            bands = [a + b for a, b in zip(item_bands, graph_bands)]
            source = item_rep + graph_rep
            reconstruction_error = float((sum(bands) - source).norm() / source.norm().clamp_min(1e-12))
            if reconstruction_error > 1e-5:
                raise ValueError("Bands fail the linear reconstruction check")
            dim = model.dim_latent
            energies = []
            for part in (slice(None), slice(0, dim), slice(dim, 2*dim), slice(2*dim, 3*dim)):
                energies.append(np.stack([b[:, part].double().square().sum(dim=-1).cpu().numpy() for b in bands], axis=-1))
            energy = np.stack(energies, axis=1)
        counts = np.bincount(loaders[0].dataset.df[config["ITEM_ID_FIELD"]].to_numpy(dtype=int), minlength=model.num_item)
        inter = Path(config["data_path"]) / config["dataset"] / config["inter_file_name"]
        metadata = {"dataset": config["dataset"], "kind": "checkpoint", "seed": int(config["seed"]),
                    "checkpoint": str(path), "checkpoint_sha256": fingerprint(path), "epoch": checkpoint["epoch"],
                    "valid_metric": checkpoint.get("valid_metric"), "valid_score": checkpoint["valid_score"],
                    "training_config_sha256": training_fingerprint(checkpoint["config"]),
                    "interactions_sha256": fingerprint(inter), "model_source_sha256": fingerprint(ROOT / "src/models/prism.py"),
                    "filter_definition": dict(FILTER, order=module.cheb_order, lambda_max=module.lambda_max),
                    "signal_normalization": "Native learned pre-fusion fused item bands; no post-band normalization",
                    "signal": "X=item_rep+item_graph_rep; before task-aware fusion and popularity-aware mixing",
                    "reconstruction_relative_error": reconstruction_error}
        archives.append(save_run(output, counts, energy, ["Combined", "ID", "Visual", "Text"], metadata, args.groups))
        print("Exported {} seed {}".format(config["dataset"], config["seed"]), flush=True)
        del model, module, loaders, checkpoint, config, bands, item_rep, graph_rep, item_bands, graph_bands, id_rep, visual, text, source
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finish(args, archives, output)


def input_diagnostic(args):
    import numpy as np
    import torch
    from scipy.sparse import coo_matrix
    from prism_spectrum_metrics import response_energy
    output = reserve_output(args.output)
    data_root = Path(args.data_root or ROOT / "data").resolve()
    archives = []
    for dataset in args.datasets:
        folder = data_root / dataset
        graph_path = folder / "mm_adj_10.pt"
        graph = torch.load(graph_path, map_location="cpu", weights_only=True).to_sparse_coo().coalesce()
        indices = graph.indices().numpy()
        adjacency = coo_matrix((graph.values().numpy(), indices), shape=tuple(graph.shape)).tocsr()
        modalities = []
        source_files = {}
        for name, feature_file in (("Visual", "image_feat.npy"), ("Text", "text_feat.npy")):
            features = np.load(folder / feature_file, mmap_mode="r", allow_pickle=False)
            print("{} {}: {} -> sparse response energies".format(dataset, name, features.shape), flush=True)
            modalities.append(response_energy(adjacency, features, args.order, args.block_size))
            source_files[feature_file] = fingerprint(folder / feature_file)
        energy = np.stack([modalities[0] + modalities[1]] + modalities, axis=1)
        inter = folder / (dataset + ".inter")
        counts = train_counts(inter, graph.shape[0])
        metadata = {"dataset": dataset, "kind": "input", "seed": None,
                    "training_config_sha256": None, "interactions_sha256": fingerprint(inter),
                    "graph": str(graph_path), "graph_sha256": fingerprint(graph_path), "features_sha256": source_files,
                    "filter_definition": dict(FILTER, order=args.order, lambda_max=2.),
                    "signal_normalization": "L2-normalize each raw feature row separately per modality before filtering",
                    "signal": "Raw visual/text inputs on the cached multimodal item graph; no learned PRISM weights",
                    "caveat": "Input-feature diagnostic only; not a trained-checkpoint or across-training-seed result"}
        archives.append(save_run(output, counts, energy, ["Combined", "Visual", "Text"], metadata, args.groups))
    finish(args, archives, output)


def finish(args, archives, output):
    write_json(output / "run_manifest.json", {"archives": [str(p) for p in archives], "arguments": {k: v for k, v in vars(args).items() if k != "func"}})
    if not args.no_plots:
        plot_archives(archives, output / "figures")
    print("Output: " + str(output))


def load_archives(paths):
    import numpy as np
    from prism_spectrum_metrics import validate_runs
    datasets = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        meta = json.loads(str(data.pop("metadata")))
        datasets.setdefault(meta["dataset"], []).append((data, meta))
    if not datasets:
        raise ValueError("No spectral archives found")
    for group in datasets.values():
        validate_runs([d for d, _ in group], [m for _, m in group])
    if len({group[0][1]["kind"] for group in datasets.values()}) != 1:
        raise ValueError("Do not mix input diagnostics with learned checkpoint results")
    return datasets


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_archives(paths, output):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    from prism_spectrum_metrics import BANDS, seed_interval
    datasets = load_archives(paths)
    order = [name for name in ("baby", "sports", "clothing") if name in datasets]
    order += sorted(set(datasets) - set(order))
    input_only = next(iter(datasets.values()))[0][1]["kind"] == "input"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    channels = list(next(iter(datasets.values()))[0][0]["channels"])
    if any(list(group[0][0]["channels"]) != channels for group in datasets.values()):
        raise ValueError("Use consistent signal channels across dataset panels")
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 11,
                         "axes.titlesize": 12, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    rows, contrasts, panel_info = [], [], []
    for channel_index, channel in enumerate(channels):
        fig, axes = plt.subplots(1, len(order), figsize=(4.2 * len(order), 3.8), squeeze=False)
        diag, diag_axes = plt.subplots(2, len(order), figsize=(4.2 * len(order), 6.5), squeeze=False)
        for panel, dataset in enumerate(order):
            group = datasets[dataset]
            first, meta = group[0]
            ng = int(first["groups"].max()) + 1
            composition = np.stack([d["composition"][:, channel_index] for d, _ in group])
            absolute = np.stack([d["absolute_energy"][:, channel_index] for d, _ in group])
            entropy = np.stack([d["entropy"][:, channel_index] for d, _ in group])
            mean, lower, upper = seed_interval(composition)
            amean, alow, ahigh = seed_interval(absolute)
            hmean, hlow, hhigh = seed_interval(entropy)
            x, bottom = np.arange(ng), np.zeros(ng)
            ax = axes[0, panel]
            for b in range(3):
                ax.bar(x, mean[:, b], bottom=bottom, color=COLORS[b], width=.68, edgecolor="white", linewidth=.6)
                bottom += mean[:, b]
            if len(group) > 1:
                # Error bars belong to cumulative boundaries, including covariance.
                for b in (0, 1):
                    cm, cl, cu = seed_interval(composition[:, :, :b+1].sum(axis=-1))
                    ax.errorbar(x, cm, yerr=np.maximum(0, np.stack((cm-cl, cu-cm))), fmt="none", ecolor="#263238", capsize=2.5, lw=.8)
            labels = ["Q{}".format(g+1) for g in x]
            ax.set_xticks(x, labels)
            ax.set_xlabel("Item popularity (Tail → Head)")
            ax.set_ylim(0, 1.02)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.15, lw=.6)
            title = dataset.title() + (" · input" if input_only else " · {} seed{}".format(len(group), "s" if len(group) > 1 else ""))
            ax.set_title("({}) {}".format(chr(97 + panel), title))
            if panel == 0:
                ax.set_ylabel("Normalized band-response energy")
            for b, band in enumerate(BANDS):
                da = diag_axes[0, panel]
                da.plot(x, amean[:, b], "o-", color=COLORS[b], label=band, lw=1.5, ms=4)
                if len(group) > 1:
                    da.fill_between(x, alow[:, b], ahigh[:, b], color=COLORS[b], alpha=.18)
                for g in x:
                    ids = first["groups"] == g
                    rows.append({"dataset": dataset, "kind": meta["kind"], "channel": str(channel), "group": int(g+1), "band": band,
                                 "n_items": int(ids.sum()), "train_count_min": int(first["counts"][ids].min()),
                                 "train_count_max": int(first["counts"][ids].max()), "n_runs": len(group),
                                 "valid_items_min": min(int(d["valid_items"][g, channel_index]) for d, _ in group),
                                 "relative_energy": float(mean[g, b]), "relative_ci_low": clean(lower[g, b]),
                                 "relative_ci_high": clean(upper[g, b]), "absolute_energy": float(amean[g, b]),
                                 "absolute_ci_low": clean(alow[g, b]), "absolute_ci_high": clean(ahigh[g, b]),
                                 "entropy": float(hmean[g]), "entropy_ci_low": clean(hlow[g]), "entropy_ci_high": clean(hhigh[g])})
                delta = composition[:, -1, b] - composition[:, 0, b]
                dm, dl, du = seed_interval(delta)
                contrasts.append({"dataset": dataset, "kind": meta["kind"], "channel": str(channel), "band": band,
                                  "head_minus_tail": float(dm), "ci_low": clean(dl), "ci_high": clean(du), "n_runs": len(group)})
            diag_axes[0, panel].set_title(dataset.title())
            diag_axes[0, panel].set_ylabel("Mean squared response norm")
            diag_axes[0, panel].set_yscale("log")
            diag_axes[1, panel].plot(x, hmean, "o-", color="#534B62", lw=1.5, ms=4)
            if len(group) > 1:
                diag_axes[1, panel].fill_between(x, hlow, hhigh, color="#534B62", alpha=.18)
            diag_axes[1, panel].set_ylim(0, 1)
            diag_axes[1, panel].set_ylabel("Mean per-item band entropy")
            for da in diag_axes[:, panel]:
                da.set_xticks(x, labels)
                da.set_xlabel("Item popularity (Tail → Head)")
                da.grid(axis="y", alpha=.15)
            if channel_index == 0:
                panel_info.append({"dataset": dataset, "kind": meta["kind"], "n_runs": len(group), "seeds": [m["seed"] for _, m in group],
                                   "confidence": "95% Student-t across independent training seeds" if len(group) > 1 else "Unavailable: single run; no CI drawn"})
        suffix = "" if channel == "Combined" else "_" + str(channel).lower()
        note = "INPUT FEATURE DIAGNOSTIC · no trained model or training-seed CI" if input_only else (
            "Whiskers: 95% CI across training seeds where available; a single seed has no CI")
        fig.suptitle("Popularity-wise Spectral Characteristics · " + str(channel), fontsize=14, y=.985)
        fig.legend(handles=[Patch(facecolor=c, label=b) for c, b in zip(COLORS, BANDS)], ncol=3,
                   frameon=False, loc="lower center", bbox_to_anchor=(.5, .045))
        fig.text(.5, .018, note, ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .15, 1, .91), w_pad=2.)
        diag.suptitle("Spectral diagnostics · " + str(channel) + (" · input features" if input_only else " · learned representations"), y=.99)
        diag.legend(handles=[Patch(facecolor=c, label=b) for c, b in zip(COLORS, BANDS)], ncol=3,
                    frameon=False, loc="lower center", bbox_to_anchor=(.5, .035))
        diag.text(.5, .012, note, ha="center", fontsize=8, color="#555555")
        diag.tight_layout(rect=(0, .09, 1, .95))
        for figure, stem in ((fig, "spectral_composition"), (diag, "spectral_diagnostics")):
            figure.savefig(output / (stem + suffix + ".pdf"), bbox_inches="tight")
            figure.savefig(output / (stem + suffix + ".png"), dpi=300, bbox_inches="tight")
            plt.close(figure)
    write_rows(output / "group_statistics.csv", rows)
    write_rows(output / "head_tail_contrasts.csv", contrasts)
    write_json(output / "figure_manifest.json", {"panels": panel_info, "archives": [str(p) for p in paths], "filter_definition": FILTER,
               "caveat": "Non-orthogonal responses; normalized response energies do not imply Parseval energy conservation. Popularity differences alone do not prove causal recommendation gains."})
    print("Figures: " + str(output))


def clean(value):
    import math
    return float(value) if math.isfinite(float(value)) else None


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Extract native pre-fusion bands from validation-selected PRISM checkpoints")
    source = export.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-dir", help="Recursively find PRISM-*-best.pt, including per-seed folders")
    source.add_argument("--checkpoints", nargs="+", help="Explicit full PRISM checkpoints")
    export.add_argument("--data-root", help="Optional relocated data root containing dataset folders")
    export.add_argument("--gpu-id", "--gpu_id", default="0")
    export.add_argument("--cpu", action="store_true")
    export.set_defaults(func=export_checkpoints)
    inp = commands.add_parser("input", help="Explicitly labeled real-input diagnostic; never a learned-model result")
    inp.add_argument("--datasets", nargs="+", default=["baby", "sports", "clothing"])
    inp.add_argument("--data-root")
    inp.add_argument("--order", type=positive, default=5)
    inp.add_argument("--block-size", type=positive, default=128)
    inp.set_defaults(func=input_diagnostic)
    for command in (export, inp):
        command.add_argument("--output", required=True, help="Empty output directory")
        command.add_argument("--groups", type=positive, default=5)
        command.add_argument("--no-plots", action="store_true")
    plot = commands.add_parser("plot", help="Redraw exported NPZ archives without torch or original datasets")
    plot.add_argument("--inputs", nargs="+", required=True)
    plot.add_argument("--output", required=True)
    plot.set_defaults(func=lambda a: plot_archives([Path(p).resolve(strict=True) for p in a.inputs], Path(a.output).resolve()))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    args.func(args)


if __name__ == "__main__":
    main()
