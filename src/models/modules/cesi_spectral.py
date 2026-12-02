"""Sparse graph heat bands and environment-supervised soft component masks."""
import torch
from torch import nn
from torch.nn import functional as F

from models.modules.graph_wavelet import heat_kernel_chebyshev_coefficients, heat_kernel_responses


class SpectralDisentangler(nn.Module):
    def __init__(self, dimension, scales=(1., 2.), order=5, temperature=1.):
        super().__init__()
        if len(scales) != 2 or not 0 < scales[0] < scales[1]:
            raise ValueError("cesi_heat_scales must be two increasing positive scales")
        if order < 1 or int(order) != order or temperature <= 0:
            raise ValueError("CESIRec requires positive Chebyshev order and mask temperature")
        self.temperature = float(temperature)
        self.mask_logits = nn.Parameter(torch.zeros(3, 1, dimension))
        self.register_buffer("coefficients", heat_kernel_chebyshev_coefficients(scales, int(order), 2.))

    def forward(self, features, rescaled_laplacian):
        h1, h2 = heat_kernel_responses(rescaled_laplacian, features, self.coefficients)
        bands = torch.stack((h2, h1 - h2, features - h1))
        mask = torch.sigmoid(self.mask_logits / self.temperature)
        invariant = bands * mask
        return bands, invariant, bands - invariant


def normalize_adjacency(graph):
    graph = graph.coalesce()
    row, col = graph.indices()
    degree = torch.sparse.sum(graph, dim=1).to_dense()
    scale = degree.clamp_min(1e-12).rsqrt()
    scale = torch.where(degree > 0, scale, torch.zeros_like(scale))
    values = graph.values() * scale[row] * scale[col]
    return torch.sparse_coo_tensor(graph.indices(), values, graph.shape,
                                   device=values.device).coalesce()


@torch.no_grad()
def content_knn(features, neighbors, n_users, chunk_size=512, item_ids=None):
    """Symmetric content graph over permitted item IDs, in the original ID space."""
    n_items = features.size(0)
    if neighbors < 1 or chunk_size < 1:
        raise ValueError("cesi_knn_k and cesi_knn_chunk_size must be positive")
    if item_ids is None:
        item_ids = torch.arange(n_items, device=features.device)
    else:
        item_ids = item_ids.to(device=features.device, dtype=torch.long)
    features = F.normalize(features.detach()[item_ids], dim=-1, eps=1e-12)
    active_items = features.size(0)
    k = min(int(neighbors), max(0, active_items - 1))
    indices, weights = [], []
    for start in range(0, active_items, chunk_size):
        end = min(start + chunk_size, active_items)
        if k == 0:
            break
        similarity = (features[start:end] @ features.t()).clamp_min(0)
        similarity[torch.arange(end - start, device=features.device),
                   torch.arange(start, end, device=features.device)] = -1
        values, cols = similarity.topk(k, dim=1)
        rows = torch.arange(start, end, device=features.device).view(-1, 1).expand_as(cols)
        valid = values > 0
        indices.append(torch.stack((item_ids[rows[valid]] + n_users, item_ids[cols[valid]] + n_users)))
        weights.append(values[valid])
    size = n_users + n_items
    idx = torch.cat(indices, dim=1) if indices else torch.empty(2, 0, dtype=torch.long, device=features.device)
    val = torch.cat(weights) if weights else features.new_empty(0)
    graph = torch.sparse_coo_tensor(idx, val, (size, size)).coalesce()
    return (.5 * (graph + graph.t())).coalesce()
