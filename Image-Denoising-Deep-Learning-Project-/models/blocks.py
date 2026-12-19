"""
blocks.py - small building blocks shared by the autoencoder models.
"""
import torch
import torch.nn as nn


def conv_relu(in_ch, out_ch, stride=1):
    """3x3 convolution + batch norm + ReLU. padding=1 keeps the size when
    stride=1; stride=2 halves height and width (the encoder's down-sampling,
    Lec 3-4). Batch norm (Lec 6) keeps the activations in a stable range;
    without it this 13-layer network diverged in our MNIST sanity check."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def upconv_relu(in_ch, out_ch):
    """2x2 transposed convolution with stride 2 + batch norm + ReLU: doubles
    height and width (the decoder's up-sampling, the mirror of a stride-2 conv)."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class InceptionBlock(nn.Module):
    """
    Inception-style multi-scale block (Lecture 9, GoogLeNet), used as the
    bottleneck of the proposed Res-MS-CDAE.

    Four parallel branches look at the same feature map with different
    receptive fields, and their outputs are concatenated along channels:
        branch 1:  1x1 conv                       -> 1x1 view
        branch 2:  1x1 conv -> 3x3 conv           -> 3x3 view
        branch 3:  1x1 conv -> 3x3 -> 3x3 conv    -> 5x5 view (two 3x3 = one 5x5,
                                                    with fewer weights)
        branch 4:  3x3 max-pool -> 1x1 conv       -> pooled context
    The 1x1 convs first reduce the channels (cheap "bottleneck layers"),
    and a final 1x1 conv fuses the concatenated result.
    Input and output have the same shape (B, channels, H, W).
    """

    def __init__(self, channels):
        super().__init__()
        c = channels // 4  # each branch produces a quarter of the channels

        def conv(i, o, k):  # conv + batch norm + ReLU, size kept by padding k//2
            return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.branch1 = conv(channels, c, 1)
        self.branch3 = nn.Sequential(conv(channels, c, 1), conv(c, c, 3))
        self.branch5 = nn.Sequential(conv(channels, c, 1), conv(c, c, 3), conv(c, c, 3))
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1), conv(channels, c, 1)
        )
        self.fuse = conv(4 * c, channels, 1)

    def forward(self, x):
        out = torch.cat(
            [self.branch1(x), self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1
        )
        return self.fuse(out)
