"""PRISM ablation without the high-frequency band."""

from models.prism import PRISM
from models.prism_freq_components import DropHighFrequencyModule


class PRISM_WO_HIGH(PRISM):
    frequency_module_class = DropHighFrequencyModule
