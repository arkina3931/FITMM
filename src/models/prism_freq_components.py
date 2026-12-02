"""Shared frequency-domain ablation components for PRISM."""

import torch

from models.prism import (
    GraphWaveletFrequencyDecompositionModule,
    TaskAwareFrequencyFusion,
)


class NoFrequencySeparationModule(GraphWaveletFrequencyDecompositionModule):
    """Keep the three-branch interface while giving every branch the same signal."""

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        del rescaled_laplacian
        band = rep / 3.0
        return [band, band, band]


class _BandDropFrequencyModule(GraphWaveletFrequencyDecompositionModule):
    dropped_band = None

    @classmethod
    def _apply_band_drop(cls, bands):
        bands = list(bands)
        if cls.dropped_band is None:
            raise ValueError("dropped_band must be set on a concrete band ablation")
        bands[cls.dropped_band] = torch.zeros_like(bands[cls.dropped_band])
        return bands

    def _decompose_one(self, rep: torch.Tensor, rescaled_laplacian: torch.Tensor):
        return self._apply_band_drop(super()._decompose_one(rep, rescaled_laplacian))


class DropLowFrequencyModule(_BandDropFrequencyModule):
    dropped_band = 0


class DropMidFrequencyModule(_BandDropFrequencyModule):
    dropped_band = 1


class DropHighFrequencyModule(_BandDropFrequencyModule):
    dropped_band = 2


class GlobalGateFrequencyFusion(TaskAwareFrequencyFusion):
    """Use one gate per frequency band for all nodes on one fusion side."""

    def forward(self, band_components, task_emb, enforce_nonneg=True):
        if task_emb.dim() >= 2:
            task_emb = task_emb.mean(dim=0, keepdim=True).expand_as(task_emb)
        return super().forward(band_components, task_emb, enforce_nonneg=enforce_nonneg)


class NoIBFrequencyFusion(TaskAwareFrequencyFusion):
    """Keep adaptive gates but remove the information-bottleneck penalty."""

    def ib_surrogate_loss_from_gate(
        self,
        gate_values: torch.Tensor,
        alpha: float = 1.0,
        mu: float = 1.0,
        phi_plus: float = 0.0,
        eps: float = 1e-12,
        enforce_nonneg: bool = True,
    ) -> torch.Tensor:
        del alpha, mu, phi_plus, eps, enforce_nonneg
        return gate_values.new_zeros(())


class GlobalGateFrequencyDecompositionModule(GraphWaveletFrequencyDecompositionModule):
    """Reuse the base fusion parameters while sharing each side's gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        def global_gate_input(_module, inputs):
            band_components, task_emb = inputs[:2]
            if task_emb.dim() >= 2:
                task_emb = task_emb.mean(dim=0, keepdim=True).expand_as(task_emb)
            return (band_components, task_emb, *inputs[2:])

        self.user_fusion.register_forward_pre_hook(global_gate_input)
        self.item_fusion.register_forward_pre_hook(global_gate_input)


class NoIBFrequencyDecompositionModule(GraphWaveletFrequencyDecompositionModule):
    """Reuse the base adaptive gate while discarding its IB penalty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        def zero_ib_output(_module, _inputs, output):
            return output[0], output[0].new_zeros(())

        self.user_fusion.register_forward_hook(zero_ib_output)
        self.item_fusion.register_forward_hook(zero_ib_output)
