"""PRISM with sparse multi-scale diffusion frequency bands."""

import torch

from models.prism import GraphWaveletFrequencyDecompositionModule, PRISM


class DiffusionFrequencyDecompositionModule(GraphWaveletFrequencyDecompositionModule):
    """Split representations with first- and fourth-order lazy diffusion."""

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        laplacian = rescaled_laplacian.to(device=rep.device, dtype=rep.dtype).coalesce()

        def diffuse(value):
            return 0.5 * (value - torch.sparse.mm(laplacian, value))

        p1 = diffuse(rep)
        p2 = diffuse(p1)
        p3 = diffuse(p2)
        p4 = diffuse(p3)
        return [p4, p1 - p4, rep - p1]


class PRISM_FREQ_DIFFUSION(PRISM):
    frequency_module_class = DiffusionFrequencyDecompositionModule
