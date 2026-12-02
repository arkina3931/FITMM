"""PRISM ablation without frequency separation."""

from models.prism import PRISM
from models.prism_freq_components import NoFrequencySeparationModule


class PRISM_WO_FREQ(PRISM):
    frequency_module_class = NoFrequencySeparationModule
