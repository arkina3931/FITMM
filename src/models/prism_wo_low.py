"""PRISM ablation without the low-frequency band."""

from models.prism import PRISM
from models.prism_freq_components import DropLowFrequencyModule


class PRISM_WO_LOW(PRISM):
    frequency_module_class = DropLowFrequencyModule
