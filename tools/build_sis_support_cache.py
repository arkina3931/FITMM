# coding: utf-8
"""Build the dataset-level Spectral Interest Support cache.

Example:
    python tools/build_sis_support_cache.py --dataset baby --knn-k 10
"""

import argparse
import os
import sys

import pandas as pd
import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils.sis_support_cache import build_sis_support_cache  # noqa: E402


class CacheDataset(object):
    def __init__(self, config, data_root):
        self.config = config
        self.dataset_name = config["dataset"]
        self.dataset_path = os.path.abspath(data_root)
        self.uid_field = config["USER_ID_FIELD"]
        self.iid_field = config["ITEM_ID_FIELD"]
        self.splitting_label = config["inter_splitting_label"]

        inter_path = os.path.join(self.dataset_path, config["inter_file_name"])
        cols = [self.uid_field, self.iid_field, self.splitting_label]
        full_df = pd.read_csv(inter_path, usecols=cols, sep=config["field_separator"])
        self.user_num = int(full_df[self.uid_field].max()) + 1
        self.item_num = int(full_df[self.iid_field].max()) + 1

        train_df = full_df[full_df[self.splitting_label] == 0].copy()
        train_df.drop(self.splitting_label, axis=1, inplace=True)
        self.df = train_df


def _load_yaml(path):
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _parse_float_list(value):
    return [float(piece.strip()) for piece in str(value).split(",") if piece.strip()]


def _build_config(args):
    config = {}
    config.update(_load_yaml(os.path.join(SRC_DIR, "configs", "overall.yaml")))
    config.update(_load_yaml(os.path.join(SRC_DIR, "configs", "dataset", "{}.yaml".format(args.dataset))))
    config["dataset"] = args.dataset
    config["pop_slice_mm_knn_k"] = args.knn_k
    config["pop_slice_cheb_order"] = args.cheb_order
    config["pop_slice_lambda_max"] = args.lambda_max
    config["pop_slice_wavelet_scales"] = _parse_float_list(args.scales)
    config["pop_slice_support_quantiles"] = _parse_float_list(args.support_quantiles)
    config["pop_slice_threshold_sample_size"] = args.threshold_sample_size
    config["pop_slice_threshold_seed"] = args.threshold_seed
    config["pop_slice_cache_policy"] = "rebuild" if args.force else "auto"
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. baby")
    parser.add_argument(
        "--data-root",
        default=None,
        help="Dataset directory. Defaults to <repo>/data/<dataset>.",
    )
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--cheb-order", type=int, default=5)
    parser.add_argument("--lambda-max", type=float, default=2.0)
    parser.add_argument("--scales", type=str, default="0.5,1.0,2.0")
    parser.add_argument("--support-quantiles", type=str, default="0.2,0.3,0.4")
    parser.add_argument("--threshold-sample-size", type=int, default=1000000)
    parser.add_argument("--threshold-seed", type=int, default=2026)
    parser.add_argument(
        "--topk-files",
        nargs="*",
        default=None,
        help="Optional saved recommendation TopK TSV files for threshold estimation.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if the matching cache exists.")
    args = parser.parse_args()

    data_root = args.data_root or os.path.join(REPO_ROOT, "data", args.dataset)
    config = _build_config(args)
    dataset = CacheDataset(config, data_root)
    cache_path, payload = build_sis_support_cache(
        config,
        dataset,
        force=args.force,
        topk_files=args.topk_files,
    )
    print("SIS cache:", cache_path)
    print("Thresholds:", payload.get("support_thresholds", {}))


if __name__ == "__main__":
    main()

