"""
eval.py - evaluate trained models and classical baselines on BSD68 / Set12.

Run one experiment of the plan (E1..E4), or all of them:
    python eval.py --experiment E1 --data_root data --runs runs --results results
    python eval.py --experiment all ...

Every (method, test set, noise) result is stored as one row of
results/all_results.csv (so nothing is computed twice), and each experiment
also writes its own table, e.g. results/E1_table.csv, printed as Markdown.

Test noise uses a FIXED seed per image, so every model sees exactly the
same noisy images and the comparison is fair.

Experiment SEEDS evaluates every repeated run (<run>_seed<N>, made with
train.py --seed N) together with its seed-0 run and writes mean +- std over
seeds to results/SEEDS_table.csv:
    python eval.py --experiment SEEDS --data_root data --runs runs --results results

Methods:
  * a run name, e.g. m3_dncnn_s25   -> loads runs/m3_dncnn_s25/best.pt
  * "bm3d"          (M0) classical block-matching 3D filtering, needs sigma
  * "median"        (M0) 3x3 median filter (the classic fix for salt-and-pepper)
  * "gaussian_blur" (M0) Gaussian low-pass filter
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, median_filter

from data import ImageFolderDataset, corrupt, list_images
from metrics import denoise_timed, psnr, ssim
from models import count_params
from utils import get_device, load_trained_model

CLASSICAL = ["bm3d", "median", "gaussian_blur"]

# ---------------------------------------------------------------------------
# The experiments of the plan. Each test is (noise type, level):
# ("gaussian", sigma on 0-255) or ("sp", density).
# ---------------------------------------------------------------------------
FIXED_25 = ["m1_cdae_s25", "m2_rednet_s25", "m3_dncnn_s25"]
BLIND = ["m3_dncnn_blind", "m4_res_ms_cdae_blind"]
EXPERIMENTS = {
    # E1 main results: everything at sigma 25; blind models + BM3D also at 15 and 50
    "E1": [
        (["bm3d"] + FIXED_25 + BLIND, ["BSD68", "Set12"], [("gaussian", 25)]),
        (["bm3d"] + BLIND, ["BSD68", "Set12"], [("gaussian", 15), ("gaussian", 50)]),
    ],
    # E2 ablation at sigma 25: add one idea at a time
    "E2": [
        (["m2_rednet_s25", "abl_rednet_res_s25", "abl_rednet_res_ms_s25",
          "m4_res_ms_cdae_blind"], ["BSD68", "Set12"], [("gaussian", 25)]),
    ],
    # E3 one blind model vs one model per sigma
    "E3": [
        (["m3_dncnn_s25", "m3_dncnn_blind", "m4_res_ms_cdae_blind"], ["BSD68"],
         [("gaussian", 15), ("gaussian", 25), ("gaussian", 50)]),
    ],
    # E4 robustness to noise never seen in training (evaluation only)
    "E4": [
        (["median"] + FIXED_25 + BLIND, ["BSD68"],
         [("gaussian", 60), ("gaussian", 75), ("sp", 0.1), ("sp", 0.2)]),
    ],
}
SEED_TESTS_BLIND = [("gaussian", 15), ("gaussian", 25), ("gaussian", 50)]
SEED_TESTS_FIXED = [("gaussian", 25)]


def seed_groups(runs_root):
    """{base run: [base, base_seed1, base_seed2, ...]} for every run that has repeats."""
    if not os.path.isdir(runs_root):
        return {}
    names = sorted(d for d in os.listdir(runs_root)
                   if os.path.exists(os.path.join(runs_root, d, "best.pt")))
    groups = {}
    for n in names:
        base, sep, seed = n.rpartition("_seed")
        if sep and seed.isdigit() and base in names:
            groups.setdefault(base, [base]).append(n)
    return groups


def build_seed_experiment(runs_root):
    groups = seed_groups(runs_root)
    EXPERIMENTS["SEEDS"] = [
        (runs, ["BSD68", "Set12"], SEED_TESTS_BLIND if "blind" in base else SEED_TESTS_FIXED)
        for base, runs in groups.items()]
    return groups


def make_seed_table(results, groups, out_dir):
    """Mean +- std of PSNR over the seeds of each run, per test set and noise level."""
    rows = []
    for base, runs in groups.items():
        tests = SEED_TESTS_BLIND if "blind" in base else SEED_TESTS_FIXED
        labels = {f"sigma={lv:g}" if nt == "gaussian" else f"s&p={lv:g}" for nt, lv in tests}
        sub = results[results.method.isin(runs) & results.noise.isin(labels)]
        for (test_set, noise), g in sub.groupby(["test_set", "noise"]):
            rows.append({"model": base, "test_set": test_set, "noise": noise, "n_seeds": len(g),
                         "psnr_mean": round(g.psnr.mean(), 3), "psnr_std": round(g.psnr.std(ddof=1), 3),
                         "ssim_mean": round(g.ssim.mean(), 4), "ssim_std": round(g.ssim.std(ddof=1), 4),
                         "psnr_per_seed": " / ".join(f"{v:.2f}" for v in
                                                     g.set_index("method").loc[[r for r in runs if r in set(g.method)]].psnr)})
    table = pd.DataFrame(rows)
    if table.empty:
        print("No repeated runs found: train some with  train.py --seed N  first.")
        return table
    table.to_csv(os.path.join(out_dir, "SEEDS_table.csv"), index=False)
    print("\nSEEDS (PSNR dB, mean +- std over seeds):\n")
    print(table.to_string(index=False))
    return table


# which rows/columns each experiment's table shows
TABLE_LAYOUT = {
    "E1": ("method", ["test_set", "noise"]),
    "E2": ("method", ["test_set", "noise"]),
    "E3": ("method", ["noise"]),
    "E4": ("method", ["noise"]),
    "SEEDS": ("method", ["test_set", "noise"]),
}


def classical_denoise(method, noisy, noise_type, level):
    """Apply a classical (non-learned) filter to a numpy image in [0, 1]."""
    if method == "median":
        return median_filter(noisy, size=3)
    if method == "gaussian_blur":
        return gaussian_filter(noisy, sigma=1.0)
    if method == "bm3d":
        import bm3d  # imported here because it is only needed for M0
        if noise_type != "gaussian":
            return None  # BM3D assumes Gaussian noise with known sigma
        return bm3d.bm3d(noisy, sigma_psd=level / 255.0)
    raise ValueError(method)


def evaluate(method, test_set, noise_type, level, data_root, runs_root, device):
    """Return one result row (averages over the images of the test set)."""
    files = list_images(os.path.join(data_root, test_set))
    dataset = ImageFolderDataset(files)

    model, params = None, 0
    if method not in CLASSICAL:
        model, _ = load_trained_model(os.path.join(runs_root, method), device)
        params = count_params(model)
        # warm-up run so the first timed image is not slowed down by CUDA start-up
        model(torch.zeros(1, 1, 64, 64, device=device))

    psnrs, ssims, times = [], [], []
    for i in range(len(dataset)):
        clean, _ = dataset[i]
        clean = clean.unsqueeze(0).to(device)               # (1, 1, H, W)
        noisy = corrupt(clean, noise_type, level, seed=i)   # same noise for all methods
        if model is not None:
            estimate, ms = denoise_timed(model, noisy)
        else:
            t0 = time.perf_counter()
            estimate = classical_denoise(method, noisy.squeeze().cpu().numpy(), noise_type, level)
            ms = (time.perf_counter() - t0) * 1000
            if estimate is None:
                return None
        psnrs.append(psnr(clean, estimate))
        ssims.append(ssim(clean, estimate))
        times.append(ms)

    noise_label = f"sigma={level:g}" if noise_type == "gaussian" else f"s&p={level:g}"
    row = {"method": method, "test_set": test_set, "noise": noise_label,
           "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
           "ms_per_image": float(np.mean(times)), "params": params, "device": str(device)}
    print(f"  {method:24s} {test_set:6s} {noise_label:10s} "
          f"PSNR {row['psnr']:.2f} dB  SSIM {row['ssim']:.4f}  {row['ms_per_image']:.1f} ms")
    return row


def run_experiment(exp, args, device, all_path):
    done = pd.read_csv(all_path) if os.path.exists(all_path) else pd.DataFrame()
    print(f"\n=== {exp} ===")
    for methods, test_sets, tests in EXPERIMENTS[exp]:
        for method in methods:
            if method not in CLASSICAL and not os.path.exists(
                    os.path.join(args.runs, method, "best.pt")):
                print(f"  (skipping {method}: no checkpoint in {args.runs}/{method})")
                continue
            if method == "bm3d" and args.skip_bm3d:
                continue
            for test_set in test_sets:
                for noise_type, level in tests:
                    label = f"sigma={level:g}" if noise_type == "gaussian" else f"s&p={level:g}"
                    if not args.force and len(done) and (
                            (done.method == method) & (done.test_set == test_set)
                            & (done.noise == label)).any():
                        continue  # already computed
                    row = evaluate(method, test_set, noise_type, level,
                                   args.data_root, args.runs, device)
                    if row is not None:
                        done = done[~((done.method == method) & (done.test_set == test_set)
                                      & (done.noise == label))] if len(done) else done
                        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                        done.to_csv(all_path, index=False)  # save after every row
    make_table(exp, done, args.results)
    if exp == "SEEDS":
        make_seed_table(done, seed_groups(args.runs), args.results)


def make_table(exp, results, out_dir):
    """Pivot the rows of one experiment into a 'PSNR / SSIM' table."""
    if results.empty:
        return
    keep = []
    for methods, test_sets, tests in EXPERIMENTS[exp]:
        for m in methods:
            for s in test_sets:
                for nt, lv in tests:
                    keep.append((m, s, f"sigma={lv:g}" if nt == "gaussian" else f"s&p={lv:g}"))
    rows = results[[(m, s, n) in keep for m, s, n in
                    zip(results.method, results.test_set, results.noise)]].copy()
    if rows.empty:
        return
    rows["PSNR / SSIM"] = rows.apply(lambda r: f"{r.psnr:.2f} / {r.ssim:.4f}", axis=1)
    index, columns = TABLE_LAYOUT[exp]
    table = rows.pivot_table(index=index, columns=columns, values="PSNR / SSIM",
                             aggfunc="first")
    order = list(dict.fromkeys(m for ms, _, _ in EXPERIMENTS[exp] for m in ms))
    table = table.reindex([m for m in order if m in table.index])
    extra = rows.groupby("method")[["params", "ms_per_image"]].mean()
    table["params"] = extra["params"].astype(int)
    table["ms/image"] = extra["ms_per_image"].round(1)
    table.to_csv(os.path.join(out_dir, f"{exp}_table.csv"))
    print(f"\n{exp} (PSNR dB / SSIM):\n")
    print(table.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all", choices=["E1", "E2", "E3", "E4", "SEEDS", "all"])
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--runs", default="runs", help="folder with the trained runs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--skip_bm3d", action="store_true", help="BM3D is slow on CPU")
    parser.add_argument("--force", action="store_true", help="recompute cached rows")
    args = parser.parse_args()

    os.makedirs(args.results, exist_ok=True)
    device = get_device()
    all_results = os.path.join(args.results, "all_results.csv")
    build_seed_experiment(args.runs)
    for e in (["E1", "E2", "E3", "E4"] if args.experiment == "all" else [args.experiment]):
        run_experiment(e, args, device, all_results)
