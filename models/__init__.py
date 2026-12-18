import torch.nn as nn

from models.baselines import POOLING_BASELINES, PoolingBaseline
from models.stepmil import POOLINGS, StepMIL
from models.timemil import TimeMIL

MODELS = ("stepmil",) + POOLING_BASELINES + ("timemil",)


def build_model(name: str, in_channels: int, n_classes: int, embed_dim: int = 128,
                pooling: str = "sparse", topk_ratio: float = 0.125) -> nn.Module:
    """Every model maps [B, T, in_channels] to a dict with ``bag_logits`` [B, C],
    ``inst_logits`` [B, T, C] and ``features`` [B, T, D]."""
    if name == "stepmil":
        return StepMIL(in_channels, n_classes, embed_dim, pooling=pooling, topk_ratio=topk_ratio)
    if name == "timemil":
        return TimeMIL(in_channels, n_classes, embed_dim)
    if name in POOLING_BASELINES:
        return PoolingBaseline(in_channels, n_classes, embed_dim, pooling=name)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
