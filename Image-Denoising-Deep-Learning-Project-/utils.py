"""utils.py - seeds, device, configs and loading trained models."""
import os
import random

import numpy as np
import torch
import yaml

from models import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_trained_model(run_dir, device):
    """Load best.pt from a run folder (written by train.py) -> (model, config)."""
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], **cfg.get("model_args", {})).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg
