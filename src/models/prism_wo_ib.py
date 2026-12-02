"""PRISM ablation without the frequency-gate information bottleneck loss."""

from models.prism import PRISM
from models.prism_freq_components import NoIBFrequencyDecompositionModule


class PRISM_WO_IB(PRISM):
    frequency_module_class = NoIBFrequencyDecompositionModule
