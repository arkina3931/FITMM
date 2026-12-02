"""PRISMRec ablation using real FFT coefficients in all three transform paths."""

from models.MMWA import MMWaveletAlignModule
from models.MMWI import MultiModalWaveletInterestAttention
from models.modules.fft_frequency import FFT1DForward, FFT1DInverse
from models.prismrec import PRISMRec


class PRISMRec_FFT(PRISMRec):
    """Keep fusion, attention, losses and scoring; replace analysis and synthesis."""

    def _initialize_frequency_transforms(self) -> None:
        self.freq_loss_dwt = FFT1DForward(J=1).to(self.device)
        self.multimodal_multiscale_wavelet_align = MMWaveletAlignModule(
            wavelet="db4", level=3,
            dwt=FFT1DForward(J=3), idwt=FFT1DInverse(),
        ).to(self.device)
        self.mm_wavelet_interest_aware = MultiModalWaveletInterestAttention(
            embed_dim=self.embedding_dim, wavelet_name="db1", decomp_level=1,
            dwt=FFT1DForward(J=1), idwt=FFT1DInverse(),
        ).to(self.device)
