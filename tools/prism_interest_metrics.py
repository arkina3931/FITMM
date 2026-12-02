"""NumPy-only statistics shared by PRISM analysis and regression tests."""
import numpy as np


def ranking_metrics(base, full, train_items, test_items, head, topk):
    train_items = np.asarray(train_items, dtype=int)
    test_items = np.unique(np.asarray(test_items, dtype=int))
    if np.intersect1d(train_items, test_items).size:
        raise ValueError("Train/test item overlap: the full-sort protocol cannot rank these positives.")
    ranks = []
    for values in (base, full):
        values = np.asarray(values).copy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite recommendation scores.")
        values[train_items] = -np.inf
        # Stable ties: smaller item ID wins; identical scores have zero gain.
        order = np.argsort(-values, kind="stable")
        rank = np.empty(len(values), dtype=int)
        rank[order] = np.arange(1, len(values) + 1)
        ranks.append(rank[test_items])
    result = {}
    for label, mask in (("all", np.ones(len(test_items), dtype=bool)),
                        ("head", head[test_items]), ("tail", ~head[test_items])):
        n = int(mask.sum())
        result[label + "_count"] = n
        result[label + "_rank_gain"] = float((ranks[0][mask] - ranks[1][mask]).mean()) if n else None
        for name, rank in zip(("base", "full"), ranks):
            result[label + "_recall_" + name] = float((rank[mask] <= topk).mean()) if n else None
    return result


def select_cases(profiles, seed):
    ordered = sorted(profiles, key=lambda p: (p["tail_ratio"], p["user_id"]))
    rng = np.random.default_rng(seed)
    return {int(rng.choice(group)): index for index, group in enumerate(
        np.array_split([p["user_id"] for p in ordered], 3)) if len(group)}


def popularity_bins(counts):
    """Train-count deciles; equal counts always share a bin, zero-count items use -1."""
    counts = np.asarray(counts)
    seen = counts > 0
    bins = np.full(len(counts), -1, dtype=int)
    if seen.any():
        edges = np.quantile(counts[seen], np.arange(.1, 1., .1))
        bins[seen] = np.searchsorted(edges, counts[seen], side="right")
    return bins


def matched_controls(test_items, known_items, bins, count, rng):
    available = np.ones(len(bins), dtype=bool)
    available[list(known_items)] = False
    pools = {b: np.flatnonzero(available & (bins == b)) for b in np.unique(bins[test_items])}
    return [rng.choice(pools[bins[i]], min(count, len(pools[bins[i]])), replace=False)
            for i in test_items]


def affinity_margins(before, after, test_items, controls):
    pairs = [(int(i), c) for i, c in zip(test_items, controls) if len(c)]
    if not pairs:
        return None, None, 0
    values = [float(np.mean([s[i] - s[c].mean() for i, c in pairs])) for s in (before, after)]
    return values[0], values[1], len(pairs)


def summarize_rows(rows):
    if not rows:
        raise ValueError("No eligible users; lower --min-train/--min-test explicitly.")
    excluded = {"user_id", "train_count", "test_count", "tail_ratio", "cohort"}
    result = {}
    for key in rows[0]:
        if key in excluded or key.endswith("_count"):
            continue
        values = [r[key] for r in rows if r.get(key) is not None]
        result[key] = {"mean": float(np.mean(values)) if values else None,
                       "n_users": len(values)}
    return result


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def project_joint(items, before, after, method, seed, perplexity):
    """One fit per stream includes items and both prototype states; no label input."""
    x = normalize(np.concatenate((items, before, after), axis=0)).astype(np.float64)
    x -= x.mean(axis=0)
    if method == "pca":
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        xy = x @ vt[:2].T
        return np.pad(xy, ((0, 0), (0, max(0, 2 - xy.shape[1]))))
    if not 0 < perplexity < len(x):
        raise ValueError("t-SNE perplexity must be positive and smaller than the plotted point count.")
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=perplexity, init="pca",
                learning_rate="auto", random_state=seed).fit_transform(x)
