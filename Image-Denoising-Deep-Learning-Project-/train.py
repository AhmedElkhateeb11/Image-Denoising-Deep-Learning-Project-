"""
train.py - train one denoising model, driven by a YAML config.

    python train.py --config configs/m1_cdae_s25.yaml --data_root data --out runs

What happens (the denoising-autoencoder recipe of Lecture 14):
  for every epoch:
      for every batch of CLEAN 64x64 patches x:
          y     = x + noise                 # noisy input (fresh noise every time)
          x_hat = model(y)                  # reconstruction
          loss  = MSE(x_hat, x)             # compare with the CLEAN target
          back-propagate, Adam step
      validate: PSNR on 32 held-out images at sigma = 25 (fixed noise)
      keep the checkpoint with the best validation PSNR (best.pt)

Outputs in runs/<name>/:
  best.pt      best model weights + config      (used by eval.py)
  last.pt      latest state, to resume if Colab/Kaggle disconnects (--resume)
  history.csv  train loss and validation PSNR for every epoch (training curves)
"""
import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from data import (PatchDataset, add_gaussian_noise, corrupt, load_gray,
                  random_sigmas, split_train_val)
from losses import get_loss
from metrics import psnr
from models import build_model, count_params
from utils import get_device, load_config, set_seed


@torch.no_grad()
def validate(model, val_images, sigma, device):
    """Average PSNR on the validation images, with the SAME noise every epoch."""
    model.eval()
    scores = []
    for i, clean in enumerate(val_images):
        clean = clean.to(device)
        noisy = corrupt(clean, "gaussian", sigma, seed=1000 + i)
        scores.append(psnr(clean, model(noisy)))
    model.train()
    return sum(scores) / len(scores)


def train(cfg, data_root, out_root, resume=False):
    name = cfg["name"]
    t = cfg["train"]
    noise = cfg["noise"]
    run_dir = os.path.join(out_root, name)
    os.makedirs(run_dir, exist_ok=True)
    set_seed(t.get("seed", 0))
    device = get_device()

    # ---------------- data ----------------
    train_files, val_files = split_train_val(os.path.join(data_root, "Train400"), n_val=32)
    train_set = PatchDataset(train_files, t["patch_size"], t["patches_per_epoch"])
    loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True,
                        num_workers=t.get("num_workers", 2), pin_memory=device.type == "cuda",
                        drop_last=True)
    val_images = [torch.from_numpy(load_gray(f))[None, None] for f in val_files]

    # ---------------- model, loss, optimiser ----------------
    model = build_model(cfg["model"], **cfg.get("model_args", {})).to(device)
    criterion = get_loss(t.get("loss", "mse"))
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    # learning rate is halved every `lr_step` epochs
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=t["lr_step"], gamma=0.5)
    # mixed precision (float16) makes training ~2x faster on Colab/Kaggle GPUs
    use_amp = t.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[{name}] model={cfg['model']} {cfg.get('model_args', {})} "
          f"params={count_params(model):,} device={device} noise={noise}")

    start_epoch, best_psnr, history = 1, -1.0, []
    if resume and os.path.exists(os.path.join(run_dir, "last.pt")):
        state = torch.load(os.path.join(run_dir, "last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_psnr, history = state["epoch"] + 1, state["best_psnr"], state["history"]
        print(f"Resuming from epoch {start_epoch}")

    # ---------------- training loop ----------------
    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        t0, running = time.time(), 0.0
        for clean in loader:
            clean = clean.to(device, non_blocking=True)

            # corrupt the clean patches: fixed sigma, or one random sigma per patch (blind)
            if noise["mode"] == "fixed":
                sigma = noise["sigma"]
            else:
                sigma = random_sigmas(clean.size(0), noise["sigma_min"], noise["sigma_max"], device)
            noisy = add_gaussian_noise(clean, sigma)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                estimate = model(noisy)
                loss = criterion(estimate.float(), clean)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        scheduler.step()
        train_loss = running / len(loader)
        val_psnr = validate(model, val_images, t.get("val_sigma", 25), device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_psnr": val_psnr,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"[{name}] epoch {epoch:3d}/{t['epochs']}  loss {train_loss:.6f}  "
              f"val PSNR {val_psnr:.2f} dB  ({time.time() - t0:.0f}s)")

        if val_psnr > best_psnr:  # keep the best checkpoint (early-stopping style)
            best_psnr = val_psnr
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                        "val_psnr": val_psnr, "params": count_params(model)},
                       os.path.join(run_dir, "best.pt"))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch,
                    "best_psnr": best_psnr, "history": history},
                   os.path.join(run_dir, "last.pt"))
        with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    print(f"[{name}] done. best validation PSNR {best_psnr:.2f} dB -> {run_dir}/best.pt")
    return best_psnr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out", default="runs", help="folder for checkpoints (use Drive on Colab)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    # quick overrides, handy for a fast smoke test
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patches_per_epoch", type=int)
    parser.add_argument("--seed", type=int,
                        help="override the config seed; the run is saved as <name>_seed<N>, so the "
                             "original seed-0 run is never overwritten (repeat runs measure variance)")
    parser.add_argument("--num_workers", type=int,
                        help="data-loading processes (default from the config); use more on a big Colab VM")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.num_workers is not None:
        config["train"]["num_workers"] = args.num_workers
    if args.epochs:
        config["train"]["epochs"] = args.epochs
    if args.patches_per_epoch:
        config["train"]["patches_per_epoch"] = args.patches_per_epoch
    if args.seed is not None and args.seed != config["train"].get("seed", 0):
        config["train"]["seed"] = args.seed
        config["name"] = f"{config['name']}_seed{args.seed}"
    train(config, args.data_root, args.out, args.resume)
