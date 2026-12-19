"""
losses.py - reconstruction losses.

All our runs use the MSE reconstruction loss of Lecture 14:
    L = mean over pixels of (x_hat - x)^2
Minimising MSE is the same as maximising PSNR, the main metric.

L1 is included for completeness. The L1+SSIM loss of Zhao et al. (2017)
was cut for time and is listed as future work.
"""
import torch.nn as nn


def get_loss(name="mse"):
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    raise ValueError(f"unknown loss '{name}' (use 'mse' or 'l1')")
