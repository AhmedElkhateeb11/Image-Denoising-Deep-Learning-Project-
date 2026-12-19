"""
metrics.py - PSNR, SSIM and inference timing.

Both metrics are computed on the 0-255 scale, after clipping the estimate
to the valid range [0, 1] (a real image cannot have negative pixels).

PSNR = 10 * log10( 255^2 / MSE(x, x_hat) )          in dB, higher is better
SSIM : compares local luminance, contrast and structure, in [0, 1], higher is better
"""
import time

import numpy as np
import torch
from skimage.metrics import structural_similarity


def to_uint8_scale(img):
    """tensor or array in [0, 1] -> float64 numpy array in [0, 255] (clipped)."""
    if torch.is_tensor(img):
        img = img.detach().float().cpu().numpy()
    img = np.squeeze(img)
    return np.clip(img, 0.0, 1.0).astype(np.float64) * 255.0


def psnr(clean, estimate):
    x, x_hat = to_uint8_scale(clean), to_uint8_scale(estimate)
    mse = np.mean((x - x_hat) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim(clean, estimate):
    x, x_hat = to_uint8_scale(clean), to_uint8_scale(estimate)
    return float(structural_similarity(x, x_hat, data_range=255.0))


@torch.no_grad()
def denoise_timed(model, noisy):
    """Run a model on one noisy image (1, 1, H, W); return (estimate, milliseconds)."""
    if noisy.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    estimate = model(noisy)
    if noisy.is_cuda:
        torch.cuda.synchronize()  # wait for the GPU to finish before stopping the clock
    return estimate, (time.perf_counter() - start) * 1000.0
