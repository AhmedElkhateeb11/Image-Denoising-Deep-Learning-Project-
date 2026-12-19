"""
dncnn.py - DnCNN (M3), Zhang et al. (2017), "Beyond a Gaussian Denoiser:
Residual Learning of Deep CNN for Image Denoising".

No encoder-decoder and no down-sampling: 17 layers of 3x3 convolutions,
all at full resolution, so the output size always equals the input size.
    layer 1      : Conv(1 -> 64) + ReLU
    layers 2..16 : Conv(64 -> 64) + BatchNorm + ReLU
    layer 17     : Conv(64 -> 1)            -> predicted noise n_hat
Residual learning: the network outputs the NOISE, and the clean estimate is
x_hat = y - n_hat. Batch normalisation (Lecture 6) speeds up training.
"""
import torch.nn as nn


class DnCNN(nn.Module):
    size_multiple = 1  # works for any image size, no padding needed

    def __init__(self, depth=17, channels=64):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),  # BN has its own bias
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(channels, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, y):
        noise_hat = self.net(y)
        return y - noise_hat
