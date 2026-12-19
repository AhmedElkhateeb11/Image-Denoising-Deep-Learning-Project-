# Image Denoising and Reconstruction with Convolutional Denoising Autoencoders

**Deep Learning course project, Fall 2026 · Topic DL-18** · PyTorch · grayscale images

[![Open the results summary in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedElkhateeb11/Image-Denoising-Deep-Learning-Project-/blob/main/notebooks/04_results_summary.ipynb)

We restore images corrupted by noise, **y = x + n**, with convolutional denoising autoencoders. We critique four
papers, reproduce three models from them (a convolutional denoising autoencoder, a light RED-Net and DnCNN), compare
with the classical BM3D, and propose **Res-MS-CDAE**: a residual, multi-scale autoencoder trained *blind*, so one model
handles every noise level without being told it.

| Team member | Student ID |
|---|---|
| Ahmed Sherif | 23-101272 |
| Ahmed Elkhateeb | 23-101063 |
| Almoataz Azazy | 23-101326 |

## Main results

* **One blind model beats BM3D at every noise level** (σ = 15, 25, 50 on BSD68), without being told σ, while BM3D is
  given the true σ.
* **It beats our own blind DnCNN on BSD68 over three training seeds** (+0.11, +0.13, +0.16 dB, each more than twice
  the run-to-run spread), and is **on par with the published blind DnCNN-B** (0.11 to 0.15 dB below it).
* **8% fewer parameters (0.51 M) and about 8× faster than DnCNN on CPU** (0.56 s vs 4.4 s per BSD68 image).
* **Ablation:** skip connections give the biggest gain (+0.87 dB), predicting the noise adds +0.15 dB, and the
  Inception bottleneck adds no accuracy (it saves 9% of the parameters).

| BSD68, PSNR dB (mean ± std over 3 seeds) | σ = 15 | σ = 25 | σ = 50 |
|---|---|---|---|
| BM3D (told the true σ) | 31.15 | 28.63 | 25.69 |
| DnCNN trained at σ = 25 only | 29.15 | 29.11 | 17.22 |
| DnCNN blind, ours (17 layers, 20 epochs) | 31.35 ± 0.04 | 28.93 ± 0.03 | 25.94 ± 0.03 |
| *DnCNN-B, published (20 layers, 50 epochs)* | *31.61* | *29.16* | *26.23* |
| **Res-MS-CDAE blind (ours)** | **31.46 ± 0.01** | **29.05 ± 0.00** | **26.10 ± 0.01** |

![Butterfly at σ = 25: clean, noisy, BM3D, DnCNN, ours](figures/compare_05_s25.png)

The full write-up is in [`report/DL18_Results_Report.pdf`](report/DL18_Results_Report.pdf), and the four one-page
paper critiques are in [`docs/critiques/`](docs/critiques).

## Papers

| Paper | Role in this project | Critique |
|---|---|---|
| Vincent et al., *Extracting and composing robust features with denoising autoencoders*, ICML 2008 | the denoising training principle | [PDF](docs/critiques/1_vincent_2008_denoising_autoencoders.pdf) |
| Gondara, *Medical image denoising using convolutional denoising autoencoders*, ICDM Workshops 2016 | M1, baseline autoencoder | [PDF](docs/critiques/2_gondara_2016_convolutional_dae.pdf) |
| Mao et al., *Image restoration using very deep convolutional encoder-decoder networks with symmetric skip connections* (RED-Net), NeurIPS 2016 | M2, skip connections | [PDF](docs/critiques/3_mao_2016_rednet.pdf) |
| Zhang et al., *Beyond a Gaussian denoiser: residual learning of deep CNN for image denoising* (DnCNN), IEEE TIP 2017 | M3, residual learning, benchmark | [PDF](docs/critiques/4_zhang_2017_dncnn.pdf) |
| Dabov et al., *Image denoising by sparse 3-D transform-domain collaborative filtering* (BM3D), IEEE TIP 2007 | M0, classical baseline | – |

## Models

| ID | Model | Based on | File | Idea |
|----|-------|----------|------|------|
| M0 | BM3D, median filter | classical | `eval.py` | no learning |
| M1 | CDAE | Gondara 2016 | `models/cdae.py` | encoder, bottleneck, decoder |
| M2 | RED-Net (light) | Mao et al. 2016 | `models/rednet.py` | M1 + symmetric skip connections |
| M3 | DnCNN-17 | Zhang et al. 2017 | `models/dncnn.py` | 17 conv + BN layers, predicts the noise |
| M4 | **Res-MS-CDAE (ours)** | contribution | `models/res_ms_cdae.py` | M2 + residual output + Inception bottleneck + blind training |

M1, M2, the ablation models and M4 are the **same class** (`ConvDenoisingAE` in `models/cdae.py`) with three switches
(`skips`, `residual`, `multiscale`), so each experiment adds exactly one idea. All autoencoders use batch norm and He
initialisation.

## Run it

### Google Colab (recommended)

Open any notebook from `notebooks/` in Colab (*File → Open notebook → GitHub*, paste this repository's URL), choose a
GPU runtime, and *Run all*. The setup cell clones this repository, downloads the data, and copies the trained
checkpoints to Google Drive (`MyDrive/dl18/`); everything the notebook writes goes there too, so it survives a
disconnect. Re-running is safe: finished runs are skipped and unfinished ones resume.

| Notebook | What it does | GPU time |
|---|---|---|
| `01_setup_and_mnist_sanity.ipynb` | download data, check the models, MNIST sanity check, 2-minute smoke test | minutes |
| `02_train.ipynb` | the 7 training runs (+ optional extra seeds) | 3–5 h on a T4 |
| `03_evaluate_and_figures.ipynb` | experiments E1–E4 and all figures | minutes (saved results are reused) |
| `04_results_summary.ipynb` | every reported number from `results/`, next to the published values; **no GPU or data needed** | seconds |
| `05_colab_seed_runs.ipynb` | checks the checkpoints, repeats the key runs with seeds 1 and 2, reports mean ± std | ~1–2.5 h on an L4/A100 |

### Your own machine

```bash
git clone https://github.com/AhmedElkhateeb11/Image-Denoising-Deep-Learning-Project-.git
cd Image-Denoising-Deep-Learning-Project-
pip install -r requirements.txt
python download_data.py --root data          # Train400, BSD68, Set12 from the official DnCNN repository

# evaluate the trained checkpoints (no training needed)
python eval.py --experiment all   --data_root data --runs runs --results results
python eval.py --experiment SEEDS --data_root data --runs runs --results results   # mean ± std over seeds
python visualize.py --runs runs --data_root data --results results --figures figures

# train from scratch (one run per config; --resume continues after an interruption)
python train.py --config configs/m4_res_ms_cdae_blind.yaml --data_root data --out runs
# repeat a run with another seed (saved as runs/<name>_seed<N>; never overwrites seed 0)
python train.py --config configs/m4_res_ms_cdae_blind.yaml --data_root data --out runs --seed 1 --num_workers 8
```

`eval.py` skips results already in `results/all_results.csv`; add `--force` to recompute, or point `--results` at a
new folder.

## Repository layout

```
download_data.py   downloads Train400, BSD68, Set12
data.py            image loading, 64×64 patches with flips/rotations, Gaussian and salt-and-pepper noise
models/            blocks.py (conv and Inception blocks), cdae.py, rednet.py, dncnn.py, res_ms_cdae.py
losses.py          MSE (used) and L1
metrics.py         PSNR, SSIM, inference time
train.py           training loop, one YAML config per run (configs/)
eval.py            experiments E1–E4 and SEEDS → results/*.csv
visualize.py       training curves, visual comparisons, robustness chart → figures/
mnist_sanity.py    sanity check on MNIST
configs/           the 7 training runs
notebooks/         01–05, see above
results/           E1–E4 tables, SEEDS_table.csv and all_results.csv (every reported number)
runs/<run>/        best.pt (trained weights, ~2 MB) and history.csv for all 15 runs
figures/           every figure in the report
report/            results report (PDF)
docs/critiques/    one-page critique of each paper
```

## Setup

* **Data:** Train400 (400 BSD images, 180×180): 368 for training, 32 held out for validation. Test sets: BSD68 (68
  images) and Set12 (12 images).
* **Training:** random 64×64 patches with the 8 flips/rotations, 100,000 patches per epoch, batch 64, Adam, learning
  rate 1e-3 halved every 7 epochs, 20 epochs, MSE loss, mixed precision. Fresh noise for every batch; the target is
  the clean patch. The checkpoint with the best validation PSNR (σ = 25) is kept.
* **Noise:** Gaussian σ = 25 for the fixed models; σ drawn uniformly from [0, 55] per patch for the blind models. Test
  noise uses a fixed seed per image, so every method sees exactly the same noisy images.
* **Metrics:** PSNR and SSIM on the 0–255 scale, parameter count, milliseconds per image.
* **Runs:** every model with seed 0 (Colab T4). M4, DnCNN blind and the two residual ablation models also with seeds 1
  and 2 (Colab A100) to measure run-to-run variance.

## Deviations from the papers

* **M1 CDAE** follows Gondara (2016) with batch norm added, because the network diverged without it.
* **M2 RED-Net (light)** is M1 plus symmetric additive skips: 13 layers with three stride-2 down-samplings and batch
  norm. The original RED-Net has 20–30 full-resolution layers and no batch norm, and its published numbers use other
  test sets, so they are not compared with ours. The speed of our autoencoders comes from this down-sampling.
* **DnCNN** uses 17 layers and 20 epochs for both the σ = 25 and the blind model; the paper's blind DnCNN-B uses 20
  layers and 50 epochs, and its published BSD68 numbers are the reference for blind denoising.

## All results

Every number below comes from `results/all_results.csv`; `notebooks/04_results_summary.ipynb` recomputes each table.
PSNR (dB) / SSIM, higher is better. Re-evaluating the checkpoints in `runs/` reproduces these numbers exactly.

**Reproduction check (BSD68).** BM3D: 31.15 / 28.63 / 25.69 dB at σ = 15 / 25 / 50 (published 31.07 / 28.57 / 25.62).
DnCNN at σ = 25: 29.11 dB (published 29.23, after 50 instead of 20 epochs).

**E1 · main results, σ = 25**

| Method | BSD68 | Set12 | Params |
|---|---|---|---|
| M0 BM3D (told σ) | 28.63 / 0.809 | 30.00 / 0.853 | 0 |
| M1 CDAE | 28.14 / 0.799 | 29.07 / 0.835 | 0.56 M |
| M2 RED-Net (light) | 29.01 / 0.827 | 30.08 / 0.857 | 0.56 M |
| M3 DnCNN, σ = 25 | 29.11 / 0.828 | 30.31 / 0.859 | 0.56 M |
| DnCNN blind, ours | 28.92 / 0.817 | 30.06 / 0.851 | 0.56 M |
| **M4 Res-MS-CDAE blind** | **29.05 / 0.826** | **30.12 / 0.858** | 0.51 M |

**E2 · ablation, BSD68, σ = 25**

| Model | Added | PSNR / SSIM | Gain |
|---|---|---|---|
| M1 CDAE | baseline | 28.14 / 0.799 | – |
| M2 RED-Net (light) | + skip connections | 29.01 / 0.827 | +0.87 dB |
| M2 + residual | + predict the noise | 29.16 / 0.831 | +0.15 dB |
| M2 + residual + Inception | + multi-scale bottleneck | 29.18 / 0.834 | +0.02 dB |
| M4 Res-MS-CDAE | + blind training | 29.05 / 0.826 | −0.13 dB |

Over 3 seeds, the residual autoencoder scores 29.17 dB with or without the Inception block (std ≤ 0.02): the block
saves parameters but adds no accuracy. Blind training costs 0.13 dB at σ = 25 and pays off at every other σ.

**E3 · one model for every σ, BSD68, seed 0**

| Method | σ = 15 | σ = 25 | σ = 50 |
|---|---|---|---|
| M0 BM3D (told σ) | 31.15 / 0.880 | 28.63 / 0.809 | 25.69 / 0.690 |
| M3 DnCNN, σ = 25 | 29.15 / 0.797 | 29.11 / 0.828 | 17.22 / 0.277 |
| DnCNN blind, ours | 31.35 / 0.883 | 28.92 / 0.817 | 25.94 / 0.696 |
| *DnCNN-B, published* | *31.61* | *29.16* | *26.23* |
| **M4 Res-MS-CDAE blind** | **31.47 / 0.890** | **29.05 / 0.826** | **26.11 / 0.710** |

Blind training alone lifts the same DnCNN by 8.7 dB at σ = 50.

**E3b · repeat runs, 3 seeds, PSNR dB (mean ± std)**

| | σ = 15 | σ = 25 | σ = 50 |
|---|---|---|---|
| DnCNN blind, ours, BSD68 | 31.35 ± 0.04 | 28.93 ± 0.03 | 25.94 ± 0.03 |
| **M4, BSD68** | **31.46 ± 0.01** | **29.05 ± 0.00** | **26.10 ± 0.01** |
| DnCNN blind, ours, Set12 | 32.35 ± 0.06 | 30.02 ± 0.04 | 26.76 ± 0.05 |
| **M4, Set12** | **32.39 ± 0.01** | **30.11 ± 0.01** | **27.00 ± 0.01** |

A gap counts as real if it is more than twice the larger std. On BSD68, M4's lead is real at every σ; on Set12 (12
images) only at σ = 50. M4 is the most stable model (std ≤ 0.01 dB). Full table: `results/SEEDS_table.csv`.

**E4 · noise never seen in training, BSD68, PSNR dB**

| Method | σ = 60 | σ = 75 | salt-and-pepper 10% | salt-and-pepper 20% |
|---|---|---|---|---|
| Median filter 3×3 | 19.68 | 18.10 | **28.26** | **25.81** |
| DnCNN blind, ours | 25.03 | 21.60 | 18.87 | 17.32 |
| **M4 Res-MS-CDAE blind** | **25.36** | **23.61** | 19.14 | 18.89 |

**Speed, same CPU, per BSD68 image:** BM3D about 10.4 s, DnCNN blind 4.4 s, M4 0.56 s. On a T4 GPU: CDAE and RED-Net
(light) 11 ms, DnCNN 38 ms.

## Limitations and future work

M4 loses to BM3D on fine repeated texture (Barbara, about 2 dB), and every network loses to a simple median filter on
salt-and-pepper noise. Next steps: compare with a 50-epoch DnCNN-B, L1 + SSIM loss, mixed noise types in blind
training, and colour images.

![Barbara at σ = 25: BM3D wins on fine repeated stripes](figures/compare_09_s25.png)
