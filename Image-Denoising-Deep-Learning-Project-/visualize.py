"""
visualize.py - figures for the slides.

    python visualize.py --runs runs --data_root data --figures figures

Makes:
  figures/training_curves.png        train loss and validation PSNR per epoch, all runs
  figures/grid_<run>.png             per model: clean | noisy | output | error map,
                                     on 3 fixed Set12 images (house, monarch, barbara)
  figures/compare_<image>_s25.png    one image, all methods side by side, PSNR in titles
  figures/robustness.png             PSNR under unseen noise (needs eval.py E4 results)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt
import pandas as pd
import torch

from data import corrupt, load_gray
from eval import classical_denoise
from metrics import psnr, to_uint8_scale
from utils import get_device, load_trained_model

ALL_RUNS = ["m1_cdae_s25", "m2_rednet_s25", "m3_dncnn_s25", "m3_dncnn_blind",
            "abl_rednet_res_s25", "abl_rednet_res_ms_s25", "m4_res_ms_cdae_blind"]
NICE = {"bm3d": "BM3D (M0)", "m1_cdae_s25": "CDAE (M1)", "m2_rednet_s25": "RED-Net (M2)",
        "m3_dncnn_s25": "DnCNN (M3)", "m3_dncnn_blind": "DnCNN blind",
        "abl_rednet_res_s25": "M2 + residual", "abl_rednet_res_ms_s25": "M2 + res + MS",
        "m4_res_ms_cdae_blind": "Res-MS-CDAE (M4)", "median": "Median filter"}


def available(runs_root):
    return [r for r in ALL_RUNS if os.path.exists(os.path.join(runs_root, r, "best.pt"))]


def training_curves(runs_root, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for run in ALL_RUNS:
        path = os.path.join(runs_root, run, "history.csv")
        if not os.path.exists(path):
            continue
        h = pd.read_csv(path)
        ax1.plot(h.epoch, h.train_loss, label=NICE.get(run, run))
        ax2.plot(h.epoch, h.val_psnr, label=NICE.get(run, run))
    ax1.set(xlabel="epoch", ylabel="training MSE loss", yscale="log", title="Training loss")
    ax2.set(xlabel="epoch", ylabel="PSNR (dB)", title="Validation PSNR at sigma = 25")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def denoise(method, model, noisy, sigma):
    if model is None:  # classical method
        est = classical_denoise(method, noisy.squeeze().cpu().numpy(), "gaussian", sigma)
        return torch.from_numpy(est).float()
    with torch.no_grad():
        return model(noisy).cpu()


def visual_grids(runs_root, data_root, images, sigma, out_dir, device, with_bm3d):
    cleans = [torch.from_numpy(load_gray(os.path.join(data_root, "Set12", f)))[None, None].to(device)
              for f in images]
    noisies = [corrupt(c, "gaussian", sigma, seed=i) for i, c in enumerate(cleans)]
    methods = (["bm3d"] if with_bm3d else []) + available(runs_root)
    outputs = {}  # method -> list of estimates

    for method in methods:
        model = None if method == "bm3d" else load_trained_model(
            os.path.join(runs_root, method), device)[0]
        outputs[method] = [denoise(method, model, n, sigma) for n in noisies]

        # grid for this model: rows = images, columns = clean / noisy / output / error
        fig, axes = plt.subplots(len(images), 4, figsize=(12, 3.2 * len(images)))
        for r, (c, n, e) in enumerate(zip(cleans, noisies, outputs[method])):
            error = abs(to_uint8_scale(c) - to_uint8_scale(e))
            panels = [(to_uint8_scale(c), "clean", "gray", 255),
                      (to_uint8_scale(n), f"noisy {psnr(c, n):.2f} dB", "gray", 255),
                      (to_uint8_scale(e), f"output {psnr(c, e):.2f} dB", "gray", 255),
                      (error, "|error|", "inferno", 50)]
            for ax, (img, title, cmap, vmax) in zip(axes[r], panels):
                ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        fig.suptitle(f"{NICE.get(method, method)}, Gaussian sigma = {sigma:g}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"grid_{method}.png"), dpi=120)
        plt.close(fig)

    # side-by-side comparison of all methods, one figure per image
    for i, name in enumerate(images):
        cols = ["clean", "noisy"] + methods
        fig, axes = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 3))
        for ax, col in zip(axes, cols):
            img = cleans[i] if col == "clean" else noisies[i] if col == "noisy" else outputs[col][i]
            title = col if col == "clean" else (
                f"{NICE.get(col, col)}\n{psnr(cleans[i], img):.2f} dB")
            ax.imshow(to_uint8_scale(img), cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"compare_{name[:-4]}_s{sigma:g}.png"), dpi=150)
        plt.close(fig)


def robustness_chart(results_csv, out):
    if not os.path.exists(results_csv):
        return
    df = pd.read_csv(results_csv)
    tests = ["sigma=25", "sigma=60", "sigma=75", "s&p=0.1", "s&p=0.2"]
    df = df[(df.test_set == "BSD68") & df.noise.isin(tests)]
    if df.empty:
        return
    table = df.pivot_table(index="method", columns="noise", values="psnr")
    table = table[[t for t in tests if t in table.columns]]
    table = table.reindex([m for m in ["median"] + ALL_RUNS if m in table.index])
    table.index = [NICE.get(m, m) for m in table.index]
    ax = table.T.plot(kind="bar", figsize=(10, 4.5), rot=0)
    ax.set(ylabel="PSNR (dB) on BSD68", xlabel="test noise (training was Gaussian sigma <= 55)",
           title="Robustness to unseen noise (E4)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--images", nargs="+", default=["02.png", "05.png", "09.png"],
                        help="Set12 images: 02 house, 05 monarch, 09 barbara")
    parser.add_argument("--sigma", type=float, default=25)
    parser.add_argument("--no_bm3d", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.figures, exist_ok=True)
    training_curves(args.runs, os.path.join(args.figures, "training_curves.png"))
    visual_grids(args.runs, args.data_root, args.images, args.sigma, args.figures,
                 get_device(), with_bm3d=not args.no_bm3d)
    robustness_chart(os.path.join(args.results, "all_results.csv"),
                     os.path.join(args.figures, "robustness.png"))
    print(f"Figures saved in {args.figures}/")
