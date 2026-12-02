"""Statistics and sparse heat-kernel diagnostics for PRISM's three filter bands."""
import numpy as np

BANDS = ("Low", "Mid", "High")


def popularity_groups(counts, n_groups=5):
    counts = np.asarray(counts)
    observed = np.flatnonzero(counts > 0)
    if n_groups < 1 or len(observed) < n_groups:
        raise ValueError("Need at least one train-observed item per popularity group")
    ordered = observed[np.lexsort((observed, counts[observed]))]
    groups = np.full(len(counts), -1, dtype=int)
    for group, ids in enumerate(np.array_split(ordered, n_groups)):
        groups[ids] = group
    return groups


def group_statistics(energy, groups, n_groups):
    energy = np.asarray(energy, dtype=np.float64)
    if energy.ndim != 3 or energy.shape[2] != 3 or energy.shape[0] != len(groups):
        raise ValueError("Expected energy [items, channels, 3] and one group per item")
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Response energies must be finite and nonnegative")
    shape = (n_groups, energy.shape[1])
    composition = np.full(shape + (3,), np.nan)
    absolute = np.full_like(composition, np.nan)
    entropy = np.full(shape, np.nan)
    valid_items = np.zeros(shape, dtype=int)
    for g in range(n_groups):
        selected = energy[groups == g]
        if not len(selected):
            raise ValueError("Empty popularity group")
        absolute[g] = selected.mean(axis=0)
        for c in range(energy.shape[1]):
            total = selected[:, c].sum(axis=-1)
            valid = total > 0
            valid_items[g, c] = int(valid.sum())
            if not valid.any():
                continue
            ratio = selected[valid, c] / total[valid, None]
            composition[g, c] = ratio.mean(axis=0)
            entropy[g, c] = (-np.sum(ratio * np.log(np.maximum(ratio, 1e-300)), axis=-1) / np.log(3.)).mean()
    return {"composition": composition, "absolute_energy": absolute,
            "entropy": entropy, "valid_items": valid_items}


def seed_interval(values):
    """A two-sided Student-t interval across training seeds, never across items."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] == 1:
        mean = values[0].copy()
        return mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    from scipy.stats import t
    n = np.isfinite(values).sum(axis=0)
    mean = np.nanmean(values, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        error = t.ppf(.975, n - 1) * np.nanstd(values, axis=0, ddof=1) / np.sqrt(n)
    error = np.where(n >= 2, error, np.nan)
    return mean, mean - error, mean + error


def validate_runs(runs, metadata):
    if not runs or len(runs) != len(metadata):
        raise ValueError("No matching data/metadata runs")
    first, meta = runs[0], metadata[0]
    for run, info in zip(runs, metadata):
        for key in ("counts", "groups", "channels"):
            if not np.array_equal(first[key], run[key]):
                raise ValueError("Changed item population, grouping or channels: " + key)
        for key in ("dataset", "kind", "filter_definition", "interactions_sha256", "signal_normalization", "model_source_sha256"):
            if info.get(key) != meta.get(key):
                raise ValueError("Incompatible run metadata: " + key)
        if info.get("training_config_sha256") != meta.get("training_config_sha256"):
            raise ValueError("Different fixed training configuration")
    if meta["kind"] == "checkpoint":
        seeds = [m["seed"] for m in metadata]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate training seed for the same dataset")
    elif len(runs) != 1:
        raise ValueError("A deterministic input diagnostic has no independent training seeds")


def response_energy(adjacency, features, order=5, block_size=128):
    """Input diagnostic only: PRISM's heat filters, streamed over feature columns.

    Rows are L2-normalized *before* filtering; returned rows are [low,mid,high]
    squared norms. This never substitutes for learned checkpoint representations.
    """
    from scipy import sparse
    if order < 0 or block_size < 1:
        raise ValueError("order >= 0 and block_size >= 1 required")
    a = sparse.csr_matrix(adjacency, dtype=np.float32)
    if a.shape != (features.shape[0], features.shape[0]) or not np.isfinite(a.data).all():
        raise ValueError("Graph and feature rows must match and weights must be finite")
    a = .5 * (a + a.T)
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = np.maximum(degree[positive], 1e-12) ** -.5
    # lambda_max=2 -> L_tilde = L-I = -D^(-1/2) A D^(-1/2).
    scaled_laplacian = -(sparse.diags(inv) @ a @ sparse.diags(inv)).tocsr()
    node_count, dimensions = features.shape
    norms = np.zeros(node_count, dtype=np.float64)
    for start in range(0, dimensions, block_size):
        part = np.asarray(features[:, start:start + block_size], dtype=np.float32)
        if not np.isfinite(part).all():
            raise ValueError("Non-finite input feature")
        norms += np.einsum("ij,ij->i", part, part, dtype=np.float64)
    norms = np.maximum(np.sqrt(norms), 1e-12).astype(np.float32)
    nodes = max(128, 4 * (order + 1))
    theta = np.pi * (np.arange(nodes) + .5) / nodes
    lambdas = np.cos(theta) + 1.
    coeff = np.array([[(1. if k == 0 else 2.) * np.mean(np.exp(-s * lambdas) * np.cos(k * theta))
                       for k in range(order + 1)] for s in (1., 2.)], dtype=np.float32)
    energy = np.zeros((node_count, 3), dtype=np.float64)
    for start in range(0, dimensions, block_size):
        x = np.asarray(features[:, start:start + block_size], dtype=np.float32) / norms[:, None]
        t0 = x
        h1, h2 = coeff[0, 0] * x, coeff[1, 0] * x
        if order:
            t1 = scaled_laplacian @ x
            h1 += coeff[0, 1] * t1
            h2 += coeff[1, 1] * t1
            for k in range(2, order + 1):
                t2 = 2. * (scaled_laplacian @ t1) - t0
                h1 += coeff[0, k] * t2
                h2 += coeff[1, k] * t2
                t0, t1 = t1, t2
        for band, values in enumerate((h2, h1 - h2, x - h1)):
            energy[:, band] += np.einsum("ij,ij->i", values, values, dtype=np.float64)
    return energy
