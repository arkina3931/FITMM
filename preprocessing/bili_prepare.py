"""准备 NineRec Bili 多模态数据集并运行 BM3、MGCN 训练。"""
import argparse
import csv
import json
import logging
import os
import random
import re
import shutil
import time
import sys
from collections import Counter
from itertools import groupby, islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"bili": "Bili_2M", "bili500k": "Bili_500K"}
DATASET = "bili"
REFERENCE = ROOT / "raw_extract/Source_Bili_2M_data"
RAW = REFERENCE
OUT = ROOT / "data/bili"
WORK = ROOT / "work/bili"
N_RAW = 144146
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
TRAIN_MODELS = ("BM3", "MGCN")
HEADER = ["userID", "itemID", "rating", "timestamp", "x_label"]


def select_dataset(name):
    global DATASET, RAW, OUT, WORK
    DATASET = name
    RAW = ROOT / "raw_extract" / f"Source_{DATASETS[name]}_data"
    OUT = ROOT / "data" / name
    WORK = ROOT / "work" / name


def item_metadata(path):
    items = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for raw, chinese, english in csv.reader(stream, quotechar='"'):
            item = int(raw)
            assert item not in items
            items[item] = (chinese, english)
    return items


def counts(rows):
    return dict(rows=len(rows), users=len({r[0] for r in rows}), items=len({r[1] for r in rows}))


def write_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def split_labels(n):
    holdout = 2 if n < 10 else int(n * 0.2)
    valid = holdout // 2
    return [0] * (n - holdout) + [1] * valid + [2] * (holdout - valid)


def write_mapping(filename, header, mapping):
    path = OUT / filename
    tmp = path.with_suffix(".tmp.csv")
    write_table(tmp, header, mapping.items())
    if path.exists():
        assert tmp.read_bytes() == path.read_bytes(), f"{filename} 与既有映射不一致"
        tmp.unlink()
    else:
        tmp.replace(path)


def readback(path):
    users, items = set(), set()
    split_items = [set() for _ in range(3)]
    totals = [0, 0, 0]
    with path.open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        assert next(reader) == HEADER
        for user, group in groupby(reader, key=lambda row: int(row[0])):
            assert user == len(users)
            users.add(user)
            rows = list(group)
            assert len(rows) >= 5
            assert [int(r[4]) for r in rows] == split_labels(len(rows))
            times = [int(r[3]) for r in rows]
            assert times == sorted(times)
            for _, item, rating, _, label in rows:
                assert rating == "1.0"
                items.add(int(item))
                split_items[int(label)].add(int(item))
                totals[int(label)] += 1
    assert items == set(range(len(items))) and users
    assert all(n > 0 for n in totals)
    splits = {name: dict(rows=n, users=len(users), items=len(ids))
              for name, n, ids in zip(("train", "valid", "test"), totals, split_items)}
    return splits, len(items - split_items[0])


def interactions():
    raw_users, raw_items = set(), set()
    seen = set()
    rows = []
    empty = excluded = duplicates = 0
    source = DATASETS[DATASET]
    allowed = set(item_metadata(RAW / f"{source}_item.csv"))
    with (RAW / f"{source}_pair.csv").open(newline="") as stream:
        for line, fields in enumerate(csv.reader(stream), 1):
            if not fields or any(not f.strip() for f in fields):
                empty += 1
                continue
            user, item, stamp = map(int, fields)
            raw_users.add(user)
            raw_items.add(item)
            if item not in allowed:
                excluded += 1
                continue
            key = (user, item, stamp)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append((*key, line))
    del seen
    clean = counts(rows)
    stats = dict(metadata_items=len(allowed), raw=dict(rows=line, users=len(raw_users), items=len(raw_items)),
                 empty=empty, excluded=excluded, duplicates=duplicates, cleaned=clean,
                 metadata=dict(clean, rows=clean["rows"] + duplicates), core_rounds=[])
    while True:
        uc = Counter(r[0] for r in rows)
        ic = Counter(r[1] for r in rows)
        kept = [r for r in rows if uc[r[0]] >= 5 and ic[r[1]] >= 5]
        dropped = len(rows) - len(kept)
        rows = kept
        stats["core_rounds"].append(dict(counts(rows), dropped=dropped))
        if not dropped:
            break
    users = dict.fromkeys(r[0] for r in rows)
    items = dict.fromkeys(r[1] for r in rows)
    users = {raw: i for i, raw in enumerate(users)}
    items = {raw: i for i, raw in enumerate(items)}
    write_mapping("u_id_mapping.csv", ["user_id", "userID"], users)
    write_mapping("i_id_mapping.csv", ["asin", "itemID"], items)
    rows.sort(key=lambda r: (users[r[0]], r[2], r[3]))
    stats["cold_user_rows_dropped"] = 0

    def labeled():
        for user, group in groupby(rows, key=lambda r: r[0]):
            history = list(group)
            if len(history) <= 2:
                stats["cold_user_rows_dropped"] += len(history)
                continue
            for (_, item, stamp, _), label in zip(history, split_labels(len(history))):
                yield users[user], items[item], "1.0", stamp, label

    tmp = OUT / f"{DATASET}.inter.tmp"
    write_table(tmp, HEADER, labeled())
    stats["splits"], stats["cold_items"] = readback(tmp)
    assert not stats["cold_user_rows_dropped"]
    stats["split_rule"] = "MMR_8_1_1_chronological"
    tmp.replace(OUT / f"{DATASET}.inter")
    with (OUT / f"{DATASET}.inter").open() as stream:
        print("".join(islice(stream, 6)), end="")
    print(json.dumps(stats), flush=True)
    return stats


def save_stats(stage, result, start):
    path = OUT / f"{DATASET}_stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {"seed": 42}
    entry = dict(result, seconds=round(time.monotonic() - start, 2))
    if stage == "train":
        stats["training"][entry["model"]] = entry
    else:
        if stage == "interactions" and "interactions" in stats:
            previous = stats["interactions"]
            if previous.get("split_rule") != entry["split_rule"]:
                stats.pop("training", None)
                entry["previous_cold_items"] = previous["cold_items"]
            elif "previous_cold_items" in previous:
                entry["previous_cold_items"] = previous["previous_cold_items"]
        stats[stage] = entry
    write_reports(stats)


def write_reports(stats):
    path = OUT / f"{DATASET}_stats.json"
    stats.setdefault("training", {name: {"status": "pending"} for name in TRAIN_MODELS})
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    inter = stats["interactions"]
    lines = [f"# {DATASETS[DATASET]} 划分记录", "", f"仅保留 {DATASETS[DATASET]}_item.csv 中有元数据的物品。清除空值和重复三元组，逐轮同时移除交互不足 5 次的用户与物品。按原始行序首次出现编号，按用户、时间戳、原始行号排序。",
             "逐用户按 MMR notebook 的 8:1:1 公式顺序划分。交互数 n < 10 时末两条分别进入验证和测试。n ≥ 10 时取 h = int(n × 0.2)，前 n − h 条进训练，接下来 h // 2 条进验证，其余进测试。", "",
             "| 阶段 | 交互 | 用户 | 物品 |", "|---|---:|---:|---:|"]
    stages = [("原始", inter["raw"]), ("有元数据且非空", inter["metadata"]), ("去重", inter["cleaned"])]
    stages += [(f"5-core 第 {i} 轮", r) for i, r in enumerate(inter["core_rounds"], 1)]
    stages += list(inter["splits"].items())
    lines.extend(f"| {k} | {v['rows']} | {v['users']} | {v['items']} |" for k, v in stages)
    lines += ["", f"冷启动用户过滤 {inter['cold_user_rows_dropped']} 行，训练集未见物品 {inter['cold_items']} 个。划分无随机步骤，编码种子为 42。"]
    if "previous_cold_items" in inter:
        lines.append(f"旧末两条划分的训练集未见物品为 {inter['previous_cold_items']} 个。")
    for key in ("text", "image"):
        if key in stats:
            lines += ["", f"{stats[key]['encoder']}：形状 {stats[key]['shape']}，float32，L2 归一化。"]
            if "verified_rows" in stats[key]:
                lines.append(f"逐行对照原始缓存的 {stats[key]['verified_rows']} 行全部相等，"
                             f"L2 范数最大偏差为 {stats[key]['max_norm_error']:.3g}。")
            if "cache_fallback" in stats[key]:
                lines.append(stats[key]["cache_fallback"])
            if "reused_cache" in stats[key]:
                entry = stats[key]
                lines.append(f"复用缓存 `{entry['reused_cache']}`，按原始 ID 校验 {entry['metadata_items']} 件物品，抽检行最大绝对误差 0。")
                if key == "text":
                    lines.append("逐个对照两个数据源的中英文原文，UTF-8 字节完全相同。")
    if "image" in stats:
        lines.append(f"缺失或损坏封面 {stats['image']['missing_raw']} 张，其中保留物品 {stats['image']['missing_new']} 张。")
    grid = any("grid" in run for run in stats["training"].values())
    training = ("使用框架默认超参网格，按验证集 Recall@20 选配置和轮次。各模型只在选出最佳权重后评一次 test。"
                if grid else "每个模型只运行首组超参数，按验证集 Recall@20 选轮。")
    lines += ["", "## 完整训练", "", training + "每组最多 300 轮，采用框架默认早停。"]
    for name, run in stats["training"].items():
        if run["status"] == "pending":
            lines.append(f"- {name}：待运行。")
            continue
        lines += ["", f"### {name}", "",
                  f"停止原因 {run['stop_reason']}，共 {run['epochs_run']} 轮，训练与评估共 {run['fit_seconds']:.1f} 秒。"
                  f"峰值显存分配 {run['peak_allocated_mib']:.0f} MiB，日志 `{run['log']}`。",
                  f"批大小 train={run['train_batch_size']}、eval={run['eval_batch_size']}，NaN={run['nan']}。",
                  f"Python {run['python']}（`{run['interpreter']}`），SciPy {run['scipy']}（`{run['scipy_path']}`）。"]
        if "grid" in run:
            lines.append(f"完整网格共 {len(run['grid'])} 组，合计 {run['total_epochs']} 轮。上述轮数对应胜出配置，耗时和峰值显存覆盖整个网格。")
            lines.extend(["", "| 配置 | 超参数 | 轮数 | 最佳轮（从 0 开始） | valid Recall@20 |",
                          "|---:|---|---:|---:|---:|"])
            for idx, trial in enumerate(run["grid"], 1):
                params = ", ".join(f"{k}={v}" for k, v in trial["hyper_parameters"].items())
                lines.append(f"| {idx} | {params} | {trial['epochs_run']} | {trial['best_epoch']} | {trial['valid_score']:.4f} |")
        if run["status"] == "completed":
            best_epoch = run["best_epoch"] - run.get("best_epoch_base", 1)
            lines.extend(["", f"最佳验证轮次 {best_epoch}（从 0 开始，与训练日志一致）。"])
            lines += ["", "| 划分 | 指标 | @5 | @10 | @20 | @50 |", "|---|---|---:|---:|---:|---:|"]
            for split in ("valid", "test"):
                for metric in ("recall", "ndcg", "precision", "map"):
                    values = [f"{run[split][f'{metric}@{k}']:.4f}" for k in (5, 10, 20, 50)]
                    lines.append("| " + " | ".join([split, metric, *values]) + " |")
    cli = f".venv/bin/python preprocessing/bili_prepare.py --dataset {DATASET}"
    train_commands = [f"CUDA_VISIBLE_DEVICES=0 {cli} train --model {name}" for name in TRAIN_MODELS]
    if grid:
        train_commands = [f".venv/bin/python work/{DATASET}/measure_main.py {name}" for name in TRAIN_MODELS]
    lines += ["", "## 复现命令", "", "在仓库根目录按顺序运行。输出特征按映射中的新物品 ID 重排。文本按英文、空格、中文拼接。", "",
              "```sh", f"{cli} interactions",
              f"CUDA_VISIBLE_DEVICES=0 {cli} text",
              f"CUDA_VISIBLE_DEVICES=0 {cli} image --covers raw_extract/Source_Bili_2M_cover",
              *train_commands, "```",
              "", "BM3 使用 SciPy 公开稀疏矩阵接口。"
              "MGCN 的用户物品图用 SciPy 稀疏分块拼接，两个模态分别按行计算精确余弦 top-k，保留边权并对称归一化。"]
    (OUT / "split_manifest.md").write_text("\n".join(lines) + "\n")


def text_inputs():
    texts = [None] * N_RAW
    with (REFERENCE / "Bili_2M_item.csv").open(newline="", encoding="utf-8") as stream:
        for raw, chinese, english in csv.reader(stream, quotechar='"'):
            texts[int(raw)] = f"{english.strip()} {chinese.strip()}".strip()
    assert None not in texts
    return texts


class Covers:
    def __init__(self, root, transform):
        self.paths = [None] * N_RAW
        self.transform = transform
        matched = 0
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            match = re.fullmatch(r"[^0-9]*([0-9]+)", path.stem)
            if not match:
                raise ValueError(f"无法解析封面文件名 {path}")
            raw = int(match[1])
            if raw < N_RAW:
                if self.paths[raw] is not None:
                    raise ValueError(f"原始 ID {raw} 存在多个封面")
                self.paths[raw] = path
                matched += 1
        if not matched:
            raise ValueError(f"目录内没有匹配的封面 {root}")

    def __len__(self):
        return N_RAW

    def __getitem__(self, raw):
        from PIL import Image
        if self.paths[raw] is not None:
            try:
                with Image.open(self.paths[raw]) as image:
                    return raw, self.transform(image.convert("RGB"))
            except (OSError, Image.DecompressionBombError):
                pass
        return raw, None


def image_batch(rows):
    import torch
    valid = [(raw, image) for raw, image in rows if image is not None]
    if not valid:
        return [], None
    ids, images = zip(*valid)
    return list(ids), torch.stack(images)


def features(args):
    import importlib.metadata as metadata
    import numpy as np
    import torch
    import torch.nn.functional as F
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    with (OUT / "i_id_mapping.csv").open() as stream:
        mapping = list(csv.DictReader(stream, delimiter="\t"))
    raw_ids = np.array([int(row["asin"]) for row in mapping])
    assert all(int(row["itemID"]) == j for j, row in enumerate(mapping))
    assert len(np.unique(raw_ids)) == len(raw_ids)
    stage = args.stage
    cache = WORK / f"{stage}_raw.npy"
    check = np.linspace(0, len(raw_ids) - 1, 6, dtype=int)
    info = dict(torch=torch.__version__, cudnn_deterministic=True, cudnn_benchmark=False)
    dim = 384 if stage == "text" else 2048
    reuse = False
    subset_ids = None
    if DATASET == "bili500k":
        shared = ROOT / "work/bili" / cache.name
        subset = item_metadata(RAW / f"{DATASETS[DATASET]}_item.csv")
        subset_ids = np.array(sorted(subset), dtype=np.int64)
        assert set(raw_ids) <= subset.keys()
        assert 0 <= subset_ids[0] and subset_ids[-1] < N_RAW
        if stage == "text":
            original = item_metadata(REFERENCE / "Bili_2M_item.csv")
            for item, texts in subset.items():
                assert all(a.encode("utf-8") == b.encode("utf-8")
                           for a, b in zip(texts, original[item])), f"双语文本不一致：{item}"
            del original
        del subset
        info["metadata_items"] = len(subset_ids)
        try:
            raw = np.load(shared, mmap_mode="r")
            if raw.shape != (N_RAW, dim) or raw.dtype != np.float32:
                raise ValueError(f"缓存形状或类型错误：{raw.shape}, {raw.dtype}")
            assert subset_ids[-1] < raw.shape[0]
            provenance = json.loads((ROOT / "data/bili/bili_stats.json").read_text())[stage]
            expected = ({"encoder": MODEL, "revision": REV} if stage == "text"
                        else {"encoder": "torchvision ResNet-50", "weights": "IMAGENET1K_V2"})
            if any(provenance[k] != value for k, value in expected.items()):
                raise ValueError("编码器或权重版本不符")
        except (OSError, ValueError, EOFError, KeyError) as err:
            info["cache_fallback"] = f"{shared.relative_to(ROOT)} 无法复用，采用本数据集的缓存或重新编码。原因 {err}"
        else:
            for key in ("encoder", "revision", "weights", "torch", "torchvision",
                        "sentence_transformers", "transformers", "batch_size"):
                if key in provenance:
                    info[key] = provenance[key]
            cache = shared
            reuse = True
            info.update(reused_cache=str(shared.relative_to(ROOT)), raw_items=raw.shape[0])
    if reuse:
        direct = raw[raw_ids[check]]
    elif stage == "text":
        from sentence_transformers import SentenceTransformer
        local = ROOT / "work/bili/text-model"
        source = str(args.text_model or local) if args.text_model or (local / "model.safetensors").exists() else MODEL
        model = SentenceTransformer(source, device="cuda", revision=REV, cache_folder=str(WORK / "hf"))
        texts = text_inputs()

        def encode(ids):
            return model.encode([texts[i] for i in ids], batch_size=256, normalize_embeddings=True,
                                show_progress_bar=False).astype(np.float32, copy=False)

        info.update(encoder=MODEL, revision=REV, sentence_transformers=metadata.version("sentence-transformers"),
                    transformers=metadata.version("transformers"), raw_items=N_RAW, batch_size=256)
        if not cache.exists():
            raw = encode(range(N_RAW))
            assert raw.shape == (N_RAW, dim)
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, raw)
            tmp.replace(cache)
        direct = encode(raw_ids[check])
    else:
        from torchvision import models, transforms
        from torch.utils.data import DataLoader
        if args.covers is None:
            raise ValueError("图像阶段需要 --covers 指定已解压的目录")
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        # 已有权重可只读复用，下载时仅写本工作树。
        prior = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not prior.is_file():
            torch.hub.set_dir(str(WORK / "torch"))
        net = models.resnet50(weights=weights)
        net.fc = torch.nn.Identity()
        net = net.eval().cuda()
        covers = Covers(args.covers, transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]))
        info.update(encoder="torchvision ResNet-50", weights=weights.name,
                    torchvision=metadata.version("torchvision"), raw_items=N_RAW)
        with torch.inference_mode():
            tmp = cache.with_suffix(".tmp.npy")
            if cache.exists():
                raw = np.load(cache, mmap_mode="r")
                pending = np.flatnonzero(np.isnan(raw[:, 0]))
            else:
                raw = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(N_RAW, dim))
                raw[:] = np.nan
                pending = range(N_RAW)
            if len(pending):
                for ids, images in DataLoader(covers, sampler=pending, batch_size=128,
                                              num_workers=8, collate_fn=image_batch):
                    if ids:
                        if not raw.flags.writeable:
                            # 首张封面修复成功后才复制旧缓存，整批完成时原子替换。
                            shutil.copyfile(cache, tmp)
                            raw = np.load(tmp, mmap_mode="r+")
                        raw[ids] = net(images.cuda()).cpu().numpy()
            if raw.flags.writeable:
                raw.flush()
                del raw
                tmp.replace(cache)
    raw = np.load(cache, mmap_mode="r")
    assert raw.shape == (N_RAW, dim) and raw.dtype == np.float32
    if stage == "image":
        missing = np.isnan(raw[:, 0])
        scope_missing = missing if subset_ids is None else missing[subset_ids]
        if scope_missing.all():
            raise ValueError("没有可解码的封面")
        missed_new = np.flatnonzero(missing[raw_ids])
        write_table(OUT / "missed_img_itemIDs.csv", ["itemID"], ((i,) for i in missed_new))
        info.update(missing_new=len(missed_new), missing_raw=int(scope_missing.sum()))
        if len(missed_new):
            scope = raw if subset_ids is None else raw[subset_ids]
            mean = np.nanmean(scope, axis=0, dtype=np.float64).astype(np.float32)
        if reuse:
            if len(missed_new):
                direct[missing[raw_ids[check]]] = mean
            direct /= np.linalg.norm(direct, axis=1, keepdims=True)
        else:
            valid = np.flatnonzero(~missing[raw_ids])
            if len(valid):
                check = np.unique(np.r_[check, valid[np.linspace(0, len(valid)-1, 4, dtype=int)]])
            direct = np.zeros((len(check), dim), np.float32)
            if len(missed_new):
                direct[:] = mean
            ids, images = image_batch([covers[int(i)] for i in raw_ids[check]])
            if ids:
                with torch.inference_mode():
                    direct[np.isin(raw_ids[check], ids)] = net(images.cuda()).cpu().numpy()
            direct = F.normalize(torch.from_numpy(direct)).numpy()
    feat = raw[raw_ids]
    if stage == "image":
        if len(missed_new):
            feat[missed_new] = mean
        feat /= np.linalg.norm(feat, axis=1, keepdims=True)
    path = OUT / f"{stage}_feat.npy"
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, feat)
    reread = np.load(tmp, mmap_mode="r")
    with (OUT / f"{DATASET}.inter").open() as stream:
        n_items = 1 + max(int(r["itemID"]) for r in csv.DictReader(stream, delimiter="\t"))
    assert reread.shape == (n_items, dim) and reread.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(reread, axis=1), 1, atol=1e-5, rtol=0)
    if reuse:
        np.testing.assert_array_equal(reread[check], direct)
        info["sample_max_abs_error"] = 0.0
    else:
        np.testing.assert_allclose(reread[check], direct, atol=2e-5, rtol=1e-4)
    tmp.replace(path)
    info.update(shape=list(reread.shape), checked_new_ids=check.tolist())
    print(json.dumps(info), flush=True)
    return info


def train_model(args, log):
    import numpy as np
    import scipy
    import torch
    from common.trainer import Trainer
    from utils.configurator import Config
    from utils.dataloader import TrainDataLoader, EvalDataLoader
    from utils.dataset import RecDataset
    from utils.utils import get_model, init_seed

    runtime = dict(python=sys.version.split()[0], interpreter=sys.executable,
                   scipy=scipy.__version__, scipy_path=str(Path(scipy.__file__).resolve()))
    logging.info("运行环境 %s", json.dumps(runtime, ensure_ascii=False))
    cfg = Config(args.model, DATASET)
    for key in cfg["hyper_parameters"]:
        if isinstance(cfg[key], list):
            cfg[key] = cfg[key][0]
    cfg["seed"] = 42
    for key in ("train_batch_size", "eval_batch_size"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    init_seed(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    data = RecDataset(cfg)
    train, valid, test = data.split()
    logging.info("dataset_path=%s inter=%s%s", data.dataset_path, cfg["inter_file_name"], cfg)
    for name, split in zip(("all", "train", "valid", "test"), (data, train, valid, test)):
        logging.info("%s\n%s", name, split)
    for stage, dim in (("image", 2048), ("text", 384)):
        feat = np.load(OUT / f"{stage}_feat.npy", mmap_mode="r")
        assert feat.shape == (data.item_num, dim) and feat.dtype == np.float32

    loader = TrainDataLoader(cfg, train, batch_size=cfg["train_batch_size"], shuffle=True)
    eval_loaders = [EvalDataLoader(cfg, split, additional_dataset=train, batch_size=cfg["eval_batch_size"])
                    for split in (valid, test)]
    loader.pretrain_setup()
    model = get_model(args.model)(cfg, loader).to(cfg["device"])
    assert model.v_feat.shape == (data.item_num, 2048)
    assert model.t_feat.shape == (data.item_num, 384)
    trainer = Trainer(cfg, model)
    start = time.monotonic()
    score, valid_metrics, test_metrics = trainer.fit(loader, *eval_loaders)
    torch.cuda.synchronize()
    epochs = len(trainer.train_loss_dict)
    early_stop = trainer.cur_step > cfg["stopping_step"]
    nan_exit = epochs < cfg["epochs"] and not early_stop
    result = dict(model=args.model, status="failed" if nan_exit else "completed",
                  stop_reason="NaN" if nan_exit else "early_stopping" if early_stop else "epoch_limit",
                  nan=nan_exit, epochs_run=epochs, fit_seconds=time.monotonic()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  log=str(log.relative_to(ROOT)), seed=cfg["seed"], **runtime,
                  hyper_parameters={key: cfg[key] for key in cfg["hyper_parameters"]},
                  train_batch_size=cfg["train_batch_size"], eval_batch_size=cfg["eval_batch_size"])
    if not nan_exit:
        expected = {f"{metric.lower()}@{k}" for metric in cfg["metrics"] for k in cfg["topk"]}
        for metrics in (valid_metrics, test_metrics):
            assert set(metrics) == expected and np.isfinite(list(metrics.values())).all()
        result.update(best_epoch=trainer.best_epoch, best_epoch_base=0, valid=valid_metrics, test=test_metrics,
                      best_valid_recall20=score)
    logging.info("训练结果 %s", json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["interactions", "text", "image", "train"])
    parser.add_argument("--dataset", choices=DATASETS, default="bili")
    parser.add_argument("--text-model", type=Path, help="指定该版本的本地模型快照")
    parser.add_argument("--covers", type=Path, help="解压出的封面目录")
    parser.add_argument("--model", choices=TRAIN_MODELS, help="完整训练的推荐模型")
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    args = parser.parse_args()
    select_dataset(args.dataset)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    random.seed(42)
    if args.stage == "interactions":
        result = interactions()
    elif args.stage == "train":
        if args.model is None:
            parser.error("train 需要 --model")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(ROOT / "src"))
        os.chdir(ROOT / "src")
        log = WORK / f"{args.model}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(log)])
        logging.captureWarnings(True)
        try:
            result = train_model(args, log)
        except Exception:
            logging.exception("训练中断")
            raise
    else:
        result = features(args)
    save_stats(args.stage, result, start)
    if args.stage == "train" and result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
