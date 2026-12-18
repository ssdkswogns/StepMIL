"""MIL baselines for bag classification on the shared InceptionTime encoder.

``minet``     MI-Net (Wang et al., 2018): instance prediction, then averaging.
``abmil``     ABMIL (Ilse et al., 2018): attention-weighted average of embeddings.
``additive``  Additive MIL (Javed et al., 2022): attention-scaled embeddings, then prediction.
``millet``    MILLET (Early et al., 2024): conjunctive pooling of instance predictions.

The pooling heads follow the MILLET reference implementation
(https://github.com/JAEarly/MILTimeSeriesClassification, Apache-2.0). Every model returns the
per-timestep class scores used for instance prediction (Appendix E) as ``inst_logits``.
"""
import math
from typing import Dict

import torch
import torch.nn as nn

from models.inceptiontime import InceptionTimeFeatureExtractor

POOLING_BASELINES = ("minet", "abmil", "additive", "millet")


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to [B, T, D] embeddings."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position = torch.arange(x.shape[1], device=x.device, dtype=x.dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=x.device, dtype=x.dtype)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = x.new_zeros(x.shape[1], self.d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return x + pe


def _attention_head(d_in: int, d_attn: int = 8) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_attn), nn.Tanh(), nn.Linear(d_attn, 1), nn.Sigmoid())


class PoolingBaseline(nn.Module):
    """One MIL pooling head on the shared encoder."""

    def __init__(self, in_channels: int, n_classes: int, embed_dim: int = 128,
                 pooling: str = "millet") -> None:
        super().__init__()
        if pooling not in POOLING_BASELINES:
            raise ValueError(f"unknown baseline {pooling!r}; choose from {POOLING_BASELINES}")
        self.n_classes = n_classes
        self.pooling = pooling

        self.feature_extractor = InceptionTimeFeatureExtractor(
            n_in_channels=in_channels, out_channels=max(1, embed_dim // 4)
        )
        if pooling != "minet":
            self.positional_encoding = PositionalEncoding(embed_dim)
            self.attention_head = _attention_head(embed_dim)
        self.classifier = nn.Linear(embed_dim, n_classes)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """:param x: [B, T, in_channels]."""
        z = self.feature_extractor(x.transpose(1, 2)).transpose(1, 2)

        if self.pooling == "minet":
            inst_logits = self.classifier(z)
            bag_logits = inst_logits.mean(dim=1)
            return {"bag_logits": bag_logits, "inst_logits": inst_logits, "features": z}

        h = self.positional_encoding(z)
        attn = self.attention_head(h)
        if self.pooling == "abmil":
            bag_logits = self.classifier((h * attn).mean(dim=1))
            # the bag logit decomposes over time as mean_t(a_t * w_c^T h_t + b_c)
            inst_logits = attn * (h @ self.classifier.weight.T) + self.classifier.bias
        elif self.pooling == "additive":
            inst_logits = self.classifier(h * attn)
            bag_logits = inst_logits.mean(dim=1)
        else:
            inst_logits = self.classifier(h)
            bag_logits = (inst_logits * attn).mean(dim=1)
        return {"bag_logits": bag_logits, "inst_logits": inst_logits, "features": z}
