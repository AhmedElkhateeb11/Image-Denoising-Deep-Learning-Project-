"""
download_data.py - fetch the standard DnCNN benchmark images (grayscale PNGs).

  Train400 : 400 BSD images, 180x180  -> training (368) + validation (32)
  BSD68    : 68 BSD images, 481x321   -> main test set
  Set12    : 12 classic images        -> second test set

The files come from the official DnCNN repository (Zhang et al., 2017),
so our numbers are directly comparable with the paper.

Usage:   python download_data.py --root data
"""
import argparse
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://raw.githubusercontent.com/cszn/DnCNN/master/"

# (folder on GitHub, local folder name, list of file names)
DATASETS = [
    ("TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400", "Train400",
     [f"test_{i:03d}.png" for i in range(1, 401)]),
    ("testsets/BSD68", "BSD68", [f"test{i:03d}.png" for i in range(1, 69)]),
    ("testsets/Set12", "Set12", [f"{i:02d}.png" for i in range(1, 13)]),
]


def _download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return  # already downloaded
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, path)
            return
        except Exception as e:  # network hiccup: retry
            if attempt == 2:
                raise RuntimeError(f"Could not download {url}: {e}")


def download_all(root="data"):
    for remote_dir, local_name, files in DATASETS:
        out_dir = os.path.join(root, local_name)
        os.makedirs(out_dir, exist_ok=True)
        jobs = [(BASE + remote_dir + "/" + f, os.path.join(out_dir, f)) for f in files]
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda job: _download(*job), jobs))
        print(f"{local_name:9s}: {len(os.listdir(out_dir))} images in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data", help="where to store the images")
    download_all(parser.parse_args().root)
