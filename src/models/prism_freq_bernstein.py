"""PRISM with sparse fifth-order Bernstein frequency bands."""

import torch

from models.prism import GraphWaveletFrequencyDecompositionModule, PRISM


class BernsteinFrequencyDecompositionModule(GraphWaveletFrequencyDecompositionModule):
    """Aggregate fifth-order Bernstein bases into low, mid and high bands."""

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        laplacian = rescaled_laplacian.to(device=rep.device, dtype=rep.dtype).coalesce()

        def laplacian_response(value):
            return 0.5 * (torch.sparse.mm(laplacian, value) + value)

        q1 = laplacian_response(rep)
        q2 = laplacian_response(q1)
        q3 = laplacian_response(q2)
        q4 = laplacian_response(q3)
        q5 = laplacian_response(q4)
        low = rep - 10.0 * q2 + 20.0 * q3 - 15.0 * q4 + 4.0 * q5
        mid = 10.0 * q2 - 20.0 * q3 + 10.0 * q4
        high = 5.0 * q4 - 4.0 * q5
        return [low, mid, high]


class PRISM_FREQ_BERNSTEIN(PRISM):
    frequency_module_class = BernsteinFrequencyDecompositionModule
