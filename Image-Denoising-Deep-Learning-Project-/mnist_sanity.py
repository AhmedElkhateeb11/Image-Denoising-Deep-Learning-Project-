"""
mnist_sanity.py - day-one smoke test, the denoising-autoencoder example of Lecture 14.

    python mnist_sanity.py --epochs 3

Recipe from the lecture:
    noisy = clean + noise_factor * N(0, 1),  then clipped to [0, 1]
    train the autoencoder to output the CLEAN digit from the NOISY one (MSE loss)

We use our own M1 CDAE (models/cdae.py) with fewer channels. It pads the
28x28 digits to 32x32 internally (3 down-samplings need a multiple of 8) and
crops the output back to 28x28. If the denoised PSNR is clearly higher than
the noisy PSNR, the model, loss and training loop all work.
Saves figures/mnist_sanity.png (rows: clean, noisy, denoised).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from metrics import psnr
from models import CDAE, count_params
from utils import get_device, set_seed


def add_noise(x, noise_factor):
    return torch.clamp(x + noise_factor * torch.randn_like(x), 0.0, 1.0)


def main(args):
    set_seed(0)
    device = get_device()
    to_tensor = transforms.ToTensor()  # pixels -> [0, 1]
    train_set = datasets.MNIST(args.data_root, train=True, download=True, transform=to_tensor)
    test_set = datasets.MNIST(args.data_root, train=False, download=True, transform=to_tensor)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=256)

    model = CDAE(channels=(16, 32, 64)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    print(f"CDAE with {count_params(model):,} parameters on {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for clean, _ in train_loader:  # labels are not used: unsupervised
            clean = clean.to(device)
            noisy = add_noise(clean, args.noise_factor)
            loss = criterion(model(noisy), clean)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch}: train MSE {total / len(train_loader):.5f}")

    # evaluate on the first test batch
    model.eval()
    torch.manual_seed(123)
    clean, _ = next(iter(test_loader))
    clean = clean.to(device)
    noisy = add_noise(clean, args.noise_factor)
    with torch.no_grad():
        denoised = model(noisy)
    p_noisy = sum(psnr(c, n) for c, n in zip(clean, noisy)) / len(clean)
    p_out = sum(psnr(c, d) for c, d in zip(clean, denoised)) / len(clean)
    print(f"Test PSNR: noisy {p_noisy:.2f} dB  ->  denoised {p_out:.2f} dB")

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(3, 8, figsize=(12, 4.8))
    for j in range(8):
        for i, (img, name) in enumerate([(clean, "clean"), (noisy, "noisy"), (denoised, "denoised")]):
            axes[i, j].imshow(img[j, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_title(name, fontsize=9, loc="left")
    fig.suptitle(f"MNIST sanity check: noisy {p_noisy:.1f} dB -> denoised {p_out:.1f} dB")
    fig.tight_layout()
    fig.savefig("figures/mnist_sanity.png", dpi=120)
    print("Saved figures/mnist_sanity.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--noise_factor", type=float, default=0.5, help="as in Lecture 14")
    parser.add_argument("--data_root", default="data/mnist")
    main(parser.parse_args())
