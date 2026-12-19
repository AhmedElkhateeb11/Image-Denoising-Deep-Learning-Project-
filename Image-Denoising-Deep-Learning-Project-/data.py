"""
data.py - datasets, patch sampling, augmentation and noise functions.

Denoising-autoencoder recipe (Lecture 14):
    1. take a CLEAN image x
    2. corrupt it:  y = x + n          (the "noisy input")
    3. train the network to map y back to x (the "clean target")

All images are grayscale and scaled to [0, 1] (pixel / 255).
Noise levels (sigma) are given on the usual 0-255 scale and divided by 255.

Noise is added ON THE FLY inside the training loop (see add_gaussian_noise),
so every epoch sees fresh noise and the network cannot memorise it.
"""
import glob
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# --------------------------------------------------------------------------
# Loading images
# --------------------------------------------------------------------------
def load_gray(path):
    """Read an image file as a float32 numpy array in [0, 1], shape (H, W)."""
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


def list_images(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        raise FileNotFoundError(f"No .png images in {folder}. Run download_data.py first.")
    return files


def split_train_val(train_dir, n_val=32, seed=0):
    """Hold out n_val of the 400 BSD training images for validation (fixed seed)."""
    files = list_images(train_dir)
    rng = random.Random(seed)
    rng.shuffle(files)
    return sorted(files[n_val:]), sorted(files[:n_val])


# --------------------------------------------------------------------------
# Training data: random patches with augmentation
# --------------------------------------------------------------------------
def augment(patch, mode):
    """One of the 8 flips/rotations used by DnCNN (mode 0..7)."""
    if mode >= 4:
        patch = np.flipud(patch)
    return np.rot90(patch, k=mode % 4)


class PatchDataset(Dataset):
    """
    Returns CLEAN random patches of size patch_size x patch_size.

    All training images are kept in memory (368 images of 180x180 are tiny).
    "Length" is the number of patches per epoch: each item is a fresh random
    crop + random flip/rotation, so the network sees ~100k different patches
    per epoch. The noise is added later, on the GPU, in train.py.
    """

    def __init__(self, files, patch_size=64, patches_per_epoch=100_000):
        self.images = [load_gray(f) for f in files]
        self.patch_size = patch_size
        self.length = patches_per_epoch

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img = random.choice(self.images)
        h, w = img.shape
        p = self.patch_size
        top = random.randint(0, h - p)
        left = random.randint(0, w - p)
        patch = img[top:top + p, left:left + p]
        patch = augment(patch, random.randint(0, 7))
        # (1, p, p) tensor: 1 channel because the images are grayscale
        return torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0)


class ImageFolderDataset(Dataset):
    """Full-size clean images (validation / test). Returns (image, file name)."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = load_gray(self.files[idx])
        return torch.from_numpy(img).unsqueeze(0), os.path.basename(self.files[idx])


# --------------------------------------------------------------------------
# Noise models (degradation y = corrupt(x))
# --------------------------------------------------------------------------
def add_gaussian_noise(clean, sigma, generator=None):
    """
    Additive white Gaussian noise:  y = x + n,  n ~ N(0, sigma^2).

    clean : tensor (B, 1, H, W) in [0, 1]
    sigma : a number on the 0-255 scale (e.g. 25), OR a tensor of shape (B,)
            with one sigma per image (used for blind training).
    The result is NOT clipped to [0, 1], as in the DnCNN benchmark.
    """
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(float(sigma), device=clean.device)
    sigma = sigma.to(clean.device).view(-1, 1, 1, 1) / 255.0
    noise = torch.randn(clean.shape, generator=generator, device=clean.device) * sigma
    return clean + noise


def random_sigmas(batch_size, sigma_min, sigma_max, device):
    """Blind training: draw one sigma per image uniformly from [sigma_min, sigma_max]."""
    return torch.empty(batch_size, device=device).uniform_(sigma_min, sigma_max)


def add_salt_pepper_noise(clean, density, generator=None):
    """
    Salt-and-pepper (impulse) noise: a fraction `density` of the pixels is set
    to 0 (pepper) or 1 (salt) with equal probability. Used only for testing
    robustness (experiment E4); no model is trained on it.
    """
    u = torch.rand(clean.shape, generator=generator, device=clean.device)
    noisy = clean.clone()
    noisy[u < density / 2] = 0.0
    noisy[(u >= density / 2) & (u < density)] = 1.0
    return noisy


def corrupt(clean, noise_type, level, seed=None):
    """
    Corrupt a test image reproducibly.
    A fixed seed per image means EVERY model sees exactly the same noisy image.
    noise_type: "gaussian" (level = sigma on 0-255) or "sp" (level = density, 0-1)
    """
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
    clean_cpu = clean.cpu()
    if noise_type == "gaussian":
        noisy = add_gaussian_noise(clean_cpu, level, generator=gen)
    elif noise_type == "sp":
        noisy = add_salt_pepper_noise(clean_cpu, level, generator=gen)
    else:
        raise ValueError(f"unknown noise type {noise_type}")
    return noisy.to(clean.device)
