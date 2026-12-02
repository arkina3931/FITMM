"""PRISM ablation without the mid-frequency band."""

from models.prism import PRISM
from models.prism_freq_components import DropMidFrequencyModule


class PRISM_WO_MID(PRISM):
    frequency_module_class = DropMidFrequencyModule
