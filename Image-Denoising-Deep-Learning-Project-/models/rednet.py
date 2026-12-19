"""
rednet.py - RED-Net, light version (M2), after Mao et al. (2016),
"Image Restoration Using Very Deep Convolutional Encoder-Decoder Networks
with Symmetric Skip Connections".

It is the M1 autoencoder plus symmetric skip connections: each encoder
feature map is added to the decoder feature map of the same size
(the "shortcut" idea of ResNet, Lectures 7-8). The original RED-Net is
deeper (20-30 layers); we keep the M1 depth so the only change is the skips
(and, like all our autoencoders, it uses batch norm for stable training).
"""
from .cdae import ConvDenoisingAE


def REDNet(residual=False, multiscale=False, **kwargs):
    """M2. The residual/multiscale switches are used only for the ablation runs."""
    return ConvDenoisingAE(skips=True, residual=residual, multiscale=multiscale, **kwargs)
