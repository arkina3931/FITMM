#!/usr/bin/env python
"""Export and render an evidence-based PNGRec/PRISM product-level case study."""
import argparse
import csv
import json
from pathlib import Path
import textwrap

from prism_interest import ROOT, enter_src, write_json


def select_triplet(baseline, prism, topk):
    """An illustrative conditional sample, never a population-level effectiveness test."""
    bad = [i for i in baseline if i["rank"] <= min(5, topk) and i.get("head") and i["support_percentile"] < .3]
    main = [i for i in prism if i["rank"] <= topk and i.get("head") and i["support_percentile"] >= .7
            and i["main_contribution"] > 0 and i["main_contribution"] > sum(i["slot_contributions"])]
    niche = [i for i in prism if i["rank"] <= topk and i.get("tail") and i["support_percentile"] >= .7
             and max(i["slot_contributions"], default=0) > 0
             and sum(i["slot_contributions"]) > 0
             and sum(i["slot_contributions"]) > i["main_contribution"]]
    if not bad or not main or not niche:
        return None
    first = lambda values: dict(min(values, key=lambda i: (i["rank"], i["item_id"])))
    result = {"baseline": first(bad), "mainstream": first(main), "niche": first(niche)}
    result["niche"]["active_slot"] = max(range(len(result["niche"]["slot_contributions"])),
                                          key=lambda k: result["niche"]["slot_contributions"][k]) + 1
    return result


def support_percentiles(scores, history):
    import numpy as np
    values = np.asarray(scores)
    mask = np.ones(len(values), dtype=bool)
    mask[list(history)] = False
    eligible = np.sort(values[mask])
    if not len(eligible) or not np.isfinite(eligible).all():
        raise ValueError("Need finite HistL5 scores for eligible candidates")
    percentiles = np.full(len(values), np.nan)
    percentiles[mask] = np.searchsorted(eligible, values[mask], side="left") / len(eligible)
    return percentiles


def read_table(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        return list(csv.DictReader(handle, dialect=dialect))


def read_mapping(path):
    return {int(row["itemID"]): row["asin"] for row in read_table(path)}


def attach_catalog(item, mapping, catalog):
    result = dict(item)
    result["asin"] = mapping[item["item_id"]]
    result.update(catalog.get(result["asin"], {}))
    return result


def load_catalog(path):
    if not path:
        return {}
    path = Path(path).resolve(strict=True)
    result = {}
    for row in read_table(path):
        if not row.get("asin"):
            raise ValueError("Catalog CSV requires asin, with optional title,image_path")
        entry = {"title": row["title"]} if row.get("title") else {}
        if row.get("image_path"):
            image = Path(row["image_path"])
            entry["image_path"] = str(image if image.is_absolute() else path.parent / image)
        result[row["asin"]] = entry
    return result


def hist_support_all(features, history, chunk):
    import torch
    import numpy as np
    h = features[torch.as_tensor(history, device=features.device)]
    scores = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), chunk):
        similarity = features[start:start + chunk] @ h.T
        scores[start:start + len(similarity)] = similarity.topk(min(5, len(history)), dim=1).values.mean(dim=1).cpu().numpy()
    return scores


def export(args):
    import numpy as np
    import torch
    from popularity_motivation import (load_model, split_signature, feature_fingerprints,
                                        verify_training_data, write_csv)
    from popularity_motivation_metrics import masked_topk, popularity_groups
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    paths = {"PNGRec": Path(args.pngrec_checkpoint).resolve(strict=True),
             "PRISM": Path(args.prism_checkpoint).resolve(strict=True)}
    args.data_root = str(Path(args.data_root).resolve(strict=True))
    mapping = read_mapping(Path(args.data_root) / args.dataset / "i_id_mapping.csv")
    output.mkdir(parents=True, exist_ok=True)
    enter_src()
    baseline_model, config, loaders, base_meta = load_model(paths["PNGRec"], "PNGRec", args)
    signature = split_signature(loaders, config)
    feature_hashes = feature_fingerprints(loaders[0].dataset, config)
    base_meta["training_data_verification"] = verify_training_data(base_meta.get("training_data_manifest", {}), signature, feature_hashes)
    uid, iid = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    histories = {int(u): np.unique(df[iid].to_numpy(dtype=int)) for u, df in loaders[0].dataset.df.groupby(uid)}
    testing = {int(u): np.unique(df[iid].to_numpy(dtype=int)) for u, df in loaders[2].dataset.df.groupby(uid)}
    population = sorted(u for u in set(histories) & set(testing) if len(histories[u]) >= args.min_history)
    if args.user_ids:
        if not set(args.user_ids).issubset(population):
            raise ValueError("Requested users must have eligible training history and test interactions")
        users = sorted(set(args.user_ids))
    else:
        users = sorted(np.random.default_rng(args.seed).choice(population, min(args.sample_size, len(population)), replace=False).tolist())
    if not users:
        raise ValueError("No eligible users")
    if any(np.intersect1d(histories[u], testing[u]).size for u in users):
        raise ValueError("Train/test item overlap")
    counts = np.bincount(loaders[0].dataset.df[iid].to_numpy(dtype=int), minlength=loaders[0].dataset.item_num)
    groups, head = popularity_groups(counts)
    if set(range(len(counts))) - set(mapping):
        raise ValueError("ASIN mapping does not cover the model's item universe")
    predictions = {}
    with torch.inference_mode():
        for start in range(0, len(users), args.batch_size):
            ids = torch.tensor(users[start:start + args.batch_size], device=config["device"])
            scores = baseline_model.full_sort_predict([ids]).cpu().numpy()
            for u, row in zip(users[start:start + args.batch_size], scores):
                predictions[u] = masked_topk(row, histories[u], args.topk)
    del baseline_model, loaders, scores
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model, config, loaders, prism_meta = load_model(paths["PRISM"], "PRISM", args)
    if split_signature(loaders, config) != signature or feature_fingerprints(loaders[0].dataset, config) != feature_hashes:
        raise ValueError("PNGRec/PRISM must use the same split and raw features")
    prism_meta["training_data_verification"] = verify_training_data(prism_meta.get("training_data_manifest", {}), signature, feature_hashes)
    from utils.sis_support_cache import load_mm_item_features
    features = load_mm_item_features(config, loaders[0].dataset).to(config["device"])
    records, candidates = [], []
    with torch.inference_mode():
        bundle = model._forward_bundle()
        for start in range(0, len(users), args.batch_size):
            batch = users[start:start + args.batch_size]
            ids = torch.tensor(batch, device=config["device"])
            proto = model._generate_positive_prototypes(ids, bundle, use_eval_cache=True)
            scores = model._score_all_items(ids, bundle, proto).cpu().numpy()
            for pos, u in enumerate(batch):
                support = hist_support_all(features, histories[u], args.item_chunk)
                percentiles = support_percentiles(support, histories[u])
                recommendations = {"PNGRec": predictions[u], "PRISM": masked_topk(scores[pos], histories[u], args.topk)}
                details = {}
                for name, recommended in recommendations.items():
                    rows = []
                    for rank, item in enumerate(recommended, 1):
                        item = int(item)
                        row = dict(item_id=item, rank=rank, head=bool(head[item]), tail=bool(groups[item] == 0),
                                   train_count=int(counts[item]), popularity_quintile=int(groups[item] + 1),
                                   histl5=float(support[item]), support_percentile=float(percentiles[item]),
                                   test_hit=bool(item in testing[u]))
                        if name == "PRISM":
                            z = proto["z_niche_slots"][pos]
                            gates = proto["niche_gate"][pos]
                            row["main_contribution"] = float(model.proto_score_weight * (proto["z_pop"][pos] @ bundle["item_pop"][item]))
                            row["slot_contributions"] = (model.proto_score_weight * gates * (z @ bundle["item_niche"][item])).cpu().tolist()
                            row["slot_gates"] = gates.cpu().tolist()
                        rows.append(attach_catalog(row, mapping, {}))
                    details[name] = rows
                h = features[torch.as_tensor(histories[u], device=features.device)]
                typical = (h @ h.mean(dim=0)).cpu().numpy()
                display_ids = histories[u][np.lexsort((histories[u], -typical))[:args.history_images]]
                record = {"dataset": args.dataset, "user_id": int(u), "status": "checkpoint_export",
                          "history_count": len(histories[u]), "all_history_ids": histories[u].tolist(),
                          "full_history": [attach_catalog(dict(item_id=int(i), train_count=int(counts[i])), mapping, {}) for i in histories[u]],
                          "history": [attach_catalog(dict(item_id=int(i), train_count=int(counts[i])), mapping, {}) for i in display_ids],
                          "history_selection": "Most representative by similarity to the mean raw multimodal training-history feature",
                          "recommendations": details, "selected": select_triplet(details["PNGRec"], details["PRISM"], args.topk)}
                records.append(record)
                if record["selected"]:
                    candidates.append(record)
            print("Case screening: {}/{} users".format(min(start + args.batch_size, len(users)), len(users)), flush=True)
    metadata = {"dataset": args.dataset, "checkpoints": {"PNGRec": base_meta, "PRISM": prism_meta},
                "split_sha256": signature, "feature_sha256": feature_hashes, "sample_seed": args.seed,
                "sampled_users": users, "n_eligible_population": len(population), "n_matching_users": len(candidates),
                "selection": {"baseline": "Head top20%, rank<=5, per-user HistL5 percentile<30%",
                              "mainstream": "PRISM topK, Head, support>=P70; positive mainstream contribution exceeds sum of niche contributions",
                              "niche": "PRISM topK, bottom20% popularity, support>=P70; positive slot, positive niche sum, and niche sum exceeds mainstream",
                              "case": "Lowest user ID among matches; no test-hit criterion; report all matches",
                              "thresholds": "Per-user eligible-candidate percentiles, shared between models; differs from pooled thresholds in the population experiment"},
                "interpretation": "Conditional illustrative case; low support is not dislike. Prototype association is not causal attribution."}
    write_json(output / "screening.json", metadata)
    write_json(output / "all_sampled_users.json", records)
    for record in candidates:
        write_json(output / ("case_" + str(record["user_id"]) + ".json"), record)
    needed = {}
    for record in candidates:
        for item in record["full_history"] + list(record["selected"].values()):
            needed[item["item_id"]] = {"itemID": item["item_id"], "asin": item["asin"], "title": "", "image_path": ""}
    if needed:
        write_csv(output / "needed_images.csv", [needed[i] for i in sorted(needed)])
        write_json(output / "selected_case.json", candidates[0])
        print("Selected user {} from {} matches; fill needed_images.csv to attach real images".format(candidates[0]["user_id"], len(candidates)))
    else:
        print("No case satisfies the declared criteria. No substitute case was created; inspect screening.json.")


def find_image(item, catalog, image_root):
    supplied = catalog.get(item.get("asin"), {}).get("image_path") or item.get("image_path")
    if supplied and Path(supplied).is_file():
        return Path(supplied)
    if image_root:
        for key in (item.get("asin"), item.get("item_id")):
            if key is not None:
                for suffix in (".jpg", ".jpeg", ".png", ".webp"):
                    path = Path(image_root) / (str(key) + suffix)
                    if path.is_file():
                        return path
    return None


def render_case(data, output, catalog, image_root, allow_missing=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image
    output = Path(output)
    layout = data["status"] == "layout_only"
    roles = ("baseline", "mainstream", "niche")
    if not layout and (not data.get("selected") or set(roles) - set(data["selected"])):
        raise ValueError("No qualifying three-way case; do not substitute unrelated products")
    items = data["history"] + list(data.get("selected", {}).values())
    missing = [i.get("asin", str(i.get("item_id"))) for i in items if not find_image(i, catalog, image_root)]
    if missing and not allow_missing:
        raise ValueError("Missing real product images: {}. Supply --catalog or --image-root; --allow-missing-images is draft-only.".format(missing))
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    fig.text(.5, .965, "Case Study: Multimodal Prototype-associated Recommendations", ha="center", fontsize=15, weight="bold")
    fig.text(.07, .90, "Training history" + (" · user {} · showing {} of {} items".format(data["user_id"], len(data["history"]), data["history_count"]) if not layout else " · representative items"), fontsize=11, weight="bold")
    if not layout:
        fig.text(.07, .873, "Displayed examples are closest to the full training-history feature mean.", fontsize=8, color="#596579")

    def product(rect, item, history=False):
        ax = fig.add_axes(rect)
        ax.set_axis_off()
        image = find_image(item, catalog, image_root)
        if image:
            with Image.open(image) as photo:
                ax.imshow(photo.convert("RGB"))
        else:
            ax.add_patch(FancyBboxPatch((.04, .05), .92, .90, boxstyle="round,pad=.02", transform=ax.transAxes,
                                       facecolor="#F3F4F6", edgecolor="#C8CED6", linestyle="--"))
            ax.text(.5, .5, "Real product image\nawaiting source", ha="center", va="center", fontsize=9, color="#6B7280", transform=ax.transAxes)
        label = item.get("asin", "")
        if label:
            ax.text(.5, -.06, "ASIN " + label, ha="center", fontsize=8, transform=ax.transAxes)

    for index, item in enumerate(data["history"]):
        product((.08 + index * .175, .68, .13, .18), item, True)
    fig.text(.5, .60, "Same user · same eligible catalog · training items masked", ha="center", color="#596579", fontsize=10)
    titles = ("PNGRec · baseline", "PRISM · Mainstream Prototype", "PRISM · Niche Slot")
    colors = ("#B55A53", "#3E6C91", "#77609B")
    for index, (role, title, color) in enumerate(zip(roles, titles, colors)):
        x = .045 + index * .32
        fig.text(x + .145, .55, title, ha="center", fontsize=11, weight="bold", color=color)
        item = data.get("selected", {}).get(role, {})
        product((x + .045, .29, .20, .23), item)
        title_text = catalog.get(item.get("asin"), {}).get("title") or item.get("title", "")
        if title_text:
            fig.text(x + .145, .247, textwrap.fill(title_text[:80], 38), ha="center", va="top", fontsize=8)
        if layout:
            text = "Actual Top-K item: awaiting export\nPopularity / HistL5: awaiting measurement"
            if role != "baseline":
                text += "\nPrototype contribution: awaiting measurement"
        else:
            text = "Rank #{} · {} training interactions\nHistL5 {:.3f} · per-user P{:.0f}\n{} · test {}".format(
                item["rank"], item["train_count"], item["histl5"], 100 * item["support_percentile"],
                "Head (top 20%)" if item["head"] else "Tail (bottom 20%)", "hit" if item["test_hit"] else "unobserved")
            if role == "mainstream":
                text += "\nMain contribution {:+.4f}\nNiche sum {:+.4f}".format(item["main_contribution"], sum(item["slot_contributions"]))
            elif role == "niche":
                k = item["active_slot"] - 1
                text += "\nSlot {} · gate {:.3f} · contribution {:+.4f}".format(k + 1, item["slot_gates"][k], item["slot_contributions"][k])
                text += "\nNiche sum {:+.4f} · main {:+.4f}".format(sum(item["slot_contributions"]), item["main_contribution"])
        fig.text(x + .025, .18, text, fontsize=8.7, va="top", linespacing=1.5)
    note = "LAYOUT ONLY · no model inference or product imagery" if layout else (
        "DRAFT · product images missing" if missing else "Illustrative conditional case · prototype-associated items")
    fig.text(.5, .045, note, ha="center", fontsize=10, color="#A75D33" if layout or missing else "#596579", weight="bold")
    fig.text(.5, .018, "HistL5 measures training-history support; unobserved items are not dislike labels. Latent prototypes are represented by associated catalog items.", ha="center", fontsize=7, color="#596579")
    stem = "entity_case_layout" if layout else "entity_case_user_" + str(data["user_id"])
    fig.savefig(output / (stem + ".pdf"), bbox_inches="tight")
    fig.savefig(output / (stem + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    write_json(output / (stem + "_render.json"), {"status": data["status"], "user_id": data["user_id"], "missing_images": missing, "image_root": str(image_root) if image_root else None})
    print("Figure: " + str(output / (stem + ".pdf")))


def render(args):
    data = json.loads(Path(args.case).read_text(encoding="utf-8"))
    render_case(data, Path(args.output).resolve(), load_catalog(args.catalog),
                Path(args.image_root).resolve() if args.image_root else None, args.allow_missing_images)


def preview(args):
    render_case({"dataset": "clothing", "user_id": None, "status": "layout_only",
                 "history": [{"item_id": None} for _ in range(5)], "selected": {}},
                Path(args.output).resolve(), {}, None, allow_missing=True)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    e = commands.add_parser("export", help="Screen real users/items using both trained checkpoints")
    e.add_argument("--dataset", default="clothing")
    e.add_argument("--pngrec-checkpoint", required=True)
    e.add_argument("--prism-checkpoint", required=True)
    e.add_argument("--data-root", default=str(ROOT / "data"))
    e.add_argument("--gpu-id", default="0")
    e.add_argument("--cpu", action="store_true")
    e.add_argument("--batch-size", type=positive, default=16)
    e.add_argument("--item-chunk", type=positive, default=512)
    e.add_argument("--topk", type=positive, default=20)
    e.add_argument("--min-history", type=positive, default=5)
    e.add_argument("--sample-size", type=positive, default=200)
    e.add_argument("--seed", type=int, default=2026)
    e.add_argument("--user-ids", nargs="+", type=int)
    e.add_argument("--history-images", type=positive, choices=range(1, 6), default=5)
    e.add_argument("--output", required=True)
    e.set_defaults(func=export)
    r = commands.add_parser("render", help="Render one qualifying case with ASIN-linked real product images")
    r.add_argument("--case", required=True)
    r.add_argument("--catalog", help="CSV/TSV with asin,title,image_path; relative paths resolve from the CSV")
    r.add_argument("--image-root", help="Directory containing <ASIN>.jpg/png or <itemID>.jpg/png")
    r.add_argument("--allow-missing-images", action="store_true", help="Explicitly marked draft; not a completed product case")
    r.add_argument("--output", required=True)
    r.set_defaults(func=render)
    p = commands.add_parser("preview", help="Draw a labeled layout-only preview without inventing model results")
    p.add_argument("--output", required=True)
    p.set_defaults(func=preview)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
