"""
res_ms_cdae.py - the proposed model (M4): Residual Multi-Scale CDAE.

Three changes on top of RED-Net (M2), each measured in the ablation (E2):
  1. Residual output   - the network predicts the noise n_hat and returns
                         x_hat = y - n_hat (as in DnCNN). The noise is a
                         simpler signal to learn than the whole image.
  2. Multi-scale       - the bottleneck is an Inception block (1x1, 3x3,
     bottleneck          5x5-as-two-3x3 and pooling branches), so the latent
                         code mixes several receptive fields (Lecture 9).
  3. Blind training    - one model for all noise levels sigma in [0, 55];
                         this is set in the config (configs/m4_res_ms_cdae_blind.yaml),
                         not in the architecture.
"""
from .cdae import ConvDenoisingAE


def ResMSCDAE(residual=True, multiscale=True, **kwargs):
    return ConvDenoisingAE(skips=True, residual=residual, multiscale=multiscale, **kwargs)
