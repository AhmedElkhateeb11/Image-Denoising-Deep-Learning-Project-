"""
cdae.py - Convolutional Denoising Autoencoder (M1), based on Gondara (2016)
and the autoencoder of Lecture 14.

The class ConvDenoisingAE is written once with three switches, so that the
RED-Net (M2), the ablation models and the proposed Res-MS-CDAE (M4) are the
SAME network with one idea added at a time:

    skips      : symmetric skip connections encoder -> decoder   (RED-Net, M2)
    residual   : predict the noise n_hat and return y - n_hat     (DnCNN idea)
    multiscale : Inception block instead of a plain bottleneck    (Lecture 9)

    M1 CDAE        = ConvDenoisingAE()                                      (all off)
    M2 RED-Net     = ConvDenoisingAE(skips=True)
    ablation       = ConvDenoisingAE(skips=True, residual=True)
    ablation       = ConvDenoisingAE(skips=True, residual=True, multiscale=True)
    M4 Res-MS-CDAE = same as the line above, but trained blind (sigma 0..55)

Shapes for a 64x64 input patch with channels=(32, 64, 96):

    ENCODER                                  DECODER
    stem   1 -> 32  64x64  --(skip e0)-->   up1 64 -> 32  64x64  -> head 32 -> 1
    down1 32 -> 64  32x32  --(skip e1)-->   up2 96 -> 64  32x32
    down2 64 -> 96  16x16  --(skip e2)-->   up3 96 -> 96  16x16
    down3 96 -> 96   8x8  ->  BOTTLENECK (8x8, 96 ch)  -> up3

Parameters: M1/M2 about 0.56M (same as DnCNN-17), M4 about 0.51M
(the Inception bottleneck is cheaper than a plain 3x3 conv).

Every conv layer is followed by batch norm and ReLU (models/blocks.py).
The original CDAE and RED-Net have no batch norm, but without it this
network diverged in our MNIST sanity check, so all variants use it
(DnCNN uses it too, so the comparison stays fair).

Because the decoder exactly mirrors the encoder (three stride-2 convs down,
three stride-2 transposed convs up), the output has the same size as the input.
Images whose height/width are not a multiple of 8 are padded first (reflection)
and the output is cropped back, so any image size works.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import InceptionBlock, conv_relu, upconv_relu


class ConvDenoisingAE(nn.Module):
    size_multiple = 8  # 3 down-samplings by 2  ->  2**3

    def __init__(self, channels=(32, 64, 96), skips=False, residual=False,
                 multiscale=False):
        super().__init__()
        c1, c2, c3 = channels
        self.skips, self.residual, self.multiscale = skips, residual, multiscale

        # ---------------- Encoder: compress the image ----------------
        self.stem = conv_relu(1, c1)                                  # H
        self.down1 = nn.Sequential(conv_relu(c1, c2, stride=2), conv_relu(c2, c2))  # H/2
        self.down2 = nn.Sequential(conv_relu(c2, c3, stride=2), conv_relu(c3, c3))  # H/4
        self.down3 = conv_relu(c3, c3, stride=2)                      # H/8

        # ---------------- Bottleneck (latent representation) ----------
        self.bottleneck = InceptionBlock(c3) if multiscale else conv_relu(c3, c3)

        # ---------------- Decoder: reconstruct the image --------------
        self.up3 = upconv_relu(c3, c3)          # H/8 -> H/4
        self.dec3 = conv_relu(c3, c3)
        self.up2 = upconv_relu(c3, c2)          # H/4 -> H/2
        self.dec2 = conv_relu(c2, c2)
        self.up1 = upconv_relu(c2, c1)          # H/2 -> H
        self.dec1 = conv_relu(c1, c1)
        self.head = nn.Conv2d(c1, 1, kernel_size=3, padding=1)  # back to 1 channel

        # He (Kaiming) initialisation, designed for ReLU networks
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # The output layer starts near zero: a residual model then starts as the
        # identity (x_hat = y) instead of subtracting a large random "noise".
        nn.init.normal_(self.head.weight, std=1e-3)

    def forward(self, y):
        # pad so that H and W are multiples of 8 (needed only for full test images)
        h, w = y.shape[-2:]
        ph, pw = (-h) % self.size_multiple, (-w) % self.size_multiple
        y_pad = F.pad(y, (0, pw, 0, ph), mode="reflect") if (ph or pw) else y

        # encoder
        e0 = self.stem(y_pad)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        z = self.bottleneck(self.down3(e2))

        # decoder (with optional symmetric skip connections, as in RED-Net:
        # the encoder feature of the same size is ADDED to the decoder feature,
        # which brings back fine details lost in the bottleneck)
        d = self.up3(z)
        d = self.dec3(d + e2 if self.skips else d)
        d = self.up2(d)
        d = self.dec2(d + e1 if self.skips else d)
        d = self.up1(d)
        d = self.dec1(d + e0 if self.skips else d)
        out = self.head(d)[..., :h, :w]  # crop the padding away

        if self.residual:
            # residual learning: `out` is the predicted noise n_hat,
            # clean estimate x_hat = y - n_hat
            return y - out
        # plain autoencoder: `out` is the image itself; sigmoid keeps it in [0, 1]
        return torch.sigmoid(out)


def CDAE(**kwargs):
    """M1: baseline convolutional denoising autoencoder."""
    return ConvDenoisingAE(**kwargs)
