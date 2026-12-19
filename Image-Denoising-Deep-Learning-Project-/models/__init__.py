"""
models - all denoisers take a noisy image y of shape (B, 1, H, W) in [0, 1]
and return the clean estimate x_hat with the SAME shape.
"""
from .cdae import CDAE, ConvDenoisingAE
from .dncnn import DnCNN
from .rednet import REDNet
from .res_ms_cdae import ResMSCDAE

MODELS = {
    "cdae": CDAE,              # M1
    "rednet": REDNet,          # M2 (and the ablation variants via its switches)
    "dncnn": DnCNN,            # M3
    "res_ms_cdae": ResMSCDAE,  # M4
}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', choose from {list(MODELS)}")
    return MODELS[name](**kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
