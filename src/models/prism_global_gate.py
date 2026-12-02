"""PRISM ablation with one task gate per frequency band."""

from models.prism import PRISM
from models.prism_freq_components import GlobalGateFrequencyDecompositionModule


class PRISM_GLOBAL_GATE(PRISM):
    frequency_module_class = GlobalGateFrequencyDecompositionModule
