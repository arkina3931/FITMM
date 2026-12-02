"""Model-independent, full-candidate popularity/support statistics (NumPy only)."""
import numpy as np


def require_finite_epoch_loss(loss):
    """Catch the base Trainer's silent NaN return before recording completion."""
    if hasattr(loss, "detach"):
        loss = loss.detach().cpu().numpy()
    if not np.isfinite(np.asarray(loss, dtype=float)).all():
        raise FloatingPointError("Nonfinite training loss; run did not complete successfully")


def checked_epoch_result(result):
    # Trainer returns (total_loss, detached_batch_losses), not just a loss.
    total_loss, _ = result
    require_finite_epoch_loss(total_loss)
    return result


def hist_support(features, history, candidates, top_l=5):
    """Mean of the largest min(L, |history|) cosines; features must be L2-normalized."""
    if len(history) == 0:
        raise ValueError("Interest support requires nonempty training history")
    if top_l < 1:
        raise ValueError("top_l must be positive")
    sim = np.asarray(features)[candidates] @ np.asarray(features)[history].T
    length = min(top_l, len(history))
    return np.partition(sim, sim.shape[1] - length, axis=1)[:, -length:].mean(axis=1)


def masked_topk(scores, history, k):
    scores = np.asarray(scores, dtype=float).copy()
    if not np.isfinite(scores).all():
        raise ValueError("Model scores must be finite before masking")
    if k < 1 or len(scores) - len(set(history)) < k:
        raise ValueError("Insufficient eligible candidates for top-k")
    scores[np.asarray(history, dtype=int)] = -np.inf
    # Stable sort preserves ascending item ID for equal scores.
    return np.argsort(-scores, kind="stable")[:k]


def popularity_groups(counts):
    counts = np.asarray(counts)
    if counts.ndim != 1 or len(counts) < 5 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Need at least five items with finite nonnegative train counts")
    order = np.lexsort((np.arange(len(counts)), -counts))
    ranks = np.empty(len(counts), dtype=int)
    ranks[order] = np.arange(len(counts))
    cuts = (np.arange(1, 5) * len(counts) // 5).astype(int)
    groups = 4 - np.searchsorted(cuts, ranks, side="right")
    return groups, ranks < len(counts) // 5


def divide(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def _number(value):
    return float(value) if np.isfinite(value) else None


def _aggregate(rows, k):
    totals = rows.sum(axis=0)
    candidates, head_candidates, risk_candidates, head_rec, risk_rec, risk_hits, supported_rec, supported_hits, hits = totals[:9]
    selected = k * len(rows)
    head_share = head_candidates / candidates
    risk_share = risk_candidates / candidates
    return {
        "head_exposure": head_rec / selected,
        "head_candidate_share": head_share,
        "head_selection_lift": divide(head_rec / selected, head_share).item(),
        "risk_exposure": risk_rec / selected,
        "risk_candidate_share": risk_share,
        "risk_selection_lift": divide(risk_rec / selected, risk_share).item(),
        "unsupported_fraction_of_head": divide(risk_rec, head_rec).item(),
        "risk_hit_rate": divide(risk_hits, risk_rec).item(),
        "supported_head_hit_rate": divide(supported_hits, supported_rec).item(),
        "risk_minus_supported_head_hit_rate": (divide(risk_hits, risk_rec) - divide(supported_hits, supported_rec)).item(),
        "precision_at_k": hits / selected,
        "recall_at_k": rows[:, 9].mean(),
        "ndcg_at_k": rows[:, 10].mean(),
    }


def evaluate(users, histories, positives, counts, support, recommendations, bootstrap=500, seed=2026):
    """Exact denominators; global candidate quantiles; paired user bootstrap.

    support[u, i] must be NaN exactly at training items. No recommendation or
    held-out label is used to construct support or its bin thresholds.
    """
    users = np.asarray(users, dtype=int)
    support = np.asarray(support)
    n, items = support.shape
    if n < 1 or len(users) != n or len(set(users)) != n or len(histories) != n or len(positives) != n:
        raise ValueError("User cohort and support/history rows must agree and be unique")
    if items != len(counts) or not recommendations or bootstrap < 0:
        raise ValueError("Invalid item counts, recommendation models, or bootstrap count")
    pop_bins, head = popularity_groups(counts)
    sizes = set()
    for name, rec in recommendations.items():
        rec = np.asarray(rec)
        if rec.ndim != 2 or rec.shape[0] != n or not np.issubdtype(rec.dtype, np.integer):
            raise ValueError("Recommendations must be integer matrices on the common cohort: " + name)
        sizes.add(rec.shape[1])
    if len(sizes) != 1 or min(sizes) < 1:
        raise ValueError("Models must have the same positive top-k")
    k = sizes.pop()
    for row in range(n):
        history = np.asarray(histories[row], dtype=int)
        test = np.asarray(positives[row], dtype=int)
        if len(history) == 0 or len(test) == 0 or (history < 0).any() or (history >= items).any() or (test < 0).any() or (test >= items).any():
            raise ValueError("Each user needs valid training history and held-out positives")
        if np.intersect1d(history, test).size:
            raise ValueError("Train/test overlap makes hits invalid")
        mask = np.zeros(items, dtype=bool)
        mask[history] = True
        if not np.array_equal(np.isnan(support[row]), mask) or not np.isfinite(support[row, ~mask]).all():
            raise ValueError("Support must be finite for candidates and masked (NaN) exactly at training items")
        for name, rec in recommendations.items():
            ids = np.asarray(rec[row])
            if (ids < 0).any() or (ids >= items).any():
                raise ValueError("Recommendation item ID is outside the catalog: " + name)
            if len(set(ids)) != k:
                raise ValueError("Recommendation contains duplicate items: " + name)
            if mask[ids].any():
                raise ValueError("Recommendation contains training items: " + name)
    candidate_values = support[np.isfinite(support)]
    cuts = np.quantile(candidate_values, [.2, .4, .6, .8])
    low_threshold = float(np.quantile(candidate_values, .3))
    del candidate_values
    candidate_cells = np.zeros((n, 25), dtype=np.int64)
    positive_cells = np.zeros((n, 25), dtype=np.int64)
    arrays = {"users": users, "candidate_cells": candidate_cells, "positive_cells": positive_cells}
    rows = {name: np.zeros((n, 11), dtype=float) for name in recommendations}
    rank_rows = {name: np.zeros((k, 4), dtype=np.int64) for name in recommendations}
    for name in recommendations:
        arrays[name + "_selected_cells"] = np.zeros((n, 25), dtype=np.int64)
        arrays[name + "_hit_cells"] = np.zeros((n, 25), dtype=np.int64)
    discount = 1 / np.log2(np.arange(k) + 2)
    for row in range(n):
        valid = np.isfinite(support[row])
        bins = np.searchsorted(cuts, support[row], side="right")
        cells = bins * 5 + pop_bins  # rows: support ascending; columns: popularity ascending
        risk = valid & head & (support[row] < low_threshold)
        supported_head = valid & head & ~risk
        test = np.unique(positives[row])
        candidate_cells[row] = np.bincount(cells[valid], minlength=25)
        positive_cells[row] = np.bincount(cells[test], minlength=25)
        for name, rec in recommendations.items():
            rec = np.asarray(rec[row])
            hit = np.isin(rec, test)
            arrays[name + "_selected_cells"][row] = np.bincount(cells[rec], minlength=25)
            arrays[name + "_hit_cells"][row] = np.bincount(cells[rec[hit]], minlength=25)
            rows[name][row] = [valid.sum(), (valid & head).sum(), risk.sum(), head[rec].sum(),
                               risk[rec].sum(), (risk[rec] & hit).sum(), supported_head[rec].sum(),
                               (supported_head[rec] & hit).sum(), hit.sum(), hit.sum() / len(test),
                               (discount * hit).sum() / discount[:min(k, len(test))].sum()]
            rank_rows[name] += np.column_stack([head[rec], risk[rec], risk[rec] & hit, hit])
    denominator = candidate_cells.sum(axis=0)
    result = {"n_users": n, "n_items": items, "topk": k, "n_candidate_pairs": int(denominator.sum()),
              "support_quintile_thresholds": cuts.tolist(), "low_support_quantile": .3,
              "low_support_threshold": low_threshold, "bootstrap_replicates": bootstrap,
              "bootstrap_seed": seed, "models": {}, "paired_differences": {}}
    estimates = {}
    for name in recommendations:
        selected = arrays[name + "_selected_cells"].sum(axis=0)
        hits = arrays[name + "_hit_cells"].sum(axis=0)
        arrays[name + "_lift"] = divide(selected / (n * k), denominator / denominator.sum())
        arrays[name + "_hit_rate"] = divide(hits, selected)
        arrays[name + "_rows"] = rows[name]
        estimates[name] = _aggregate(rows[name], k)
        result["models"][name] = {key: _number(value) for key, value in estimates[name].items()}
        result["models"][name].update(selected_count=int(n * k), risk_selected_count=int(rows[name][:, 4].sum()),
                                      risk_hit_count=int(rows[name][:, 5].sum()),
                                      supported_head_selected_count=int(rows[name][:, 6].sum()),
                                      supported_head_hit_count=int(rows[name][:, 7].sum()))
        result["models"][name]["by_rank"] = [dict(rank=i + 1, head_exposure=float(v[0] / n),
            risk_exposure=float(v[1] / n), risk_selected_count=int(v[1]), risk_hit_count=int(v[2]),
            risk_hit_rate=_number(divide(v[2], v[1]).item()), hit_rate=float(v[3] / n))
            for i, v in enumerate(rank_rows[name])]
    names = list(recommendations)
    paired_key = names[1] + "_minus_" + names[0] if len(names) == 2 else None
    samples = {name: {key: [] for key in estimates[name]} for name in names}
    paired = {key: [] for key in estimates[names[0]]}
    rng = np.random.default_rng(seed)
    for _ in range(bootstrap):
        indices = rng.integers(0, n, n)
        sampled = {name: _aggregate(rows[name][indices], k) for name in names}
        for name in names:
            for key, value in sampled[name].items():
                samples[name][key].append(value)
        if paired_key:
            for key in paired:
                paired[key].append(sampled[names[1]][key] - sampled[names[0]][key])
    def interval(values):
        finite = np.asarray(values)[np.isfinite(values)]
        return {"ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
                "valid_replicates": len(finite)}
    for name in names:
        result["models"][name]["uncertainty"] = {key: interval(value) for key, value in samples[name].items()}
    if paired_key:
        result["paired_differences"][paired_key] = {key: dict(
            estimate=_number(estimates[names[1]][key] - estimates[names[0]][key]), **interval(value))
            for key, value in paired.items()}
    return result, arrays
