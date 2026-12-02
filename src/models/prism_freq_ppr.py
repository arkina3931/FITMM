"""PRISM with sparse PPR multi-scale frequency bands."""

import torch

from models.prism import GraphWaveletFrequencyDecompositionModule, PRISM


class PPRFrequencyDecompositionModule(GraphWaveletFrequencyDecompositionModule):
    """Split representations using two fixed personalized PageRank scales."""

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        laplacian = rescaled_laplacian.to(device=rep.device, dtype=rep.dtype).coalesce()

        def diffuse(value):
            return 0.5 * (value - torch.sparse.mm(laplacian, value))

        def ppr(alpha):
            state = rep
            for _ in range(10):
                state = alpha * rep + (1.0 - alpha) * diffuse(state)
            return state

        smooth = ppr(0.1)
        local = ppr(0.3)
        return [smooth, local - smooth, rep - local]


class PRISM_FREQ_PPR(PRISM):
    frequency_module_class = PPRFrequencyDecompositionModule
