"""StepMIL: a shared cosine evidence head with class-wise sparse temporal pooling."""
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.inceptiontime import InceptionTimeFeatureExtractor

#: ``sparse`` is StepMIL (Eq. 2). The other three are the pooling ablations of Table 2.
POOLINGS = ("sparse", "softmax", "conjunctive", "classwise_conjunctive")


class StepMIL(nn.Module):
    """Encoder, cosine evidence head and bag pooling.

    The evidence scores ``s[t, c]`` (Eq. 1) are shared by bag pooling, LSTP target construction
    and instance prediction.

    :param in_channels: number of input channels.
    :param n_classes: number of classes C.
    :param embed_dim: encoder output width D.
    :param pooling: bag pooling operator, one of :data:`POOLINGS`.
    :param topk_ratio: evidence budget as a fraction of the bag length, ``k = ceil(ratio * T)``.
    :param scale_init: initial value of the learnable logit scale ``beta``.
    """

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        embed_dim: int = 128,
        pooling: str = "sparse",
        topk_ratio: float = 0.125,
        scale_init: float = 10.0,
    ) -> None:
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLINGS}")
        self.n_classes = n_classes
        self.pooling = pooling
        self.topk_ratio = topk_ratio

        self.feature_extractor = InceptionTimeFeatureExtractor(
            n_in_channels=in_channels, out_channels=max(1, embed_dim // 4)
        )
        # rows of the weight are the class directions w_c, the bias holds b_c
        self.classifier = nn.Linear(embed_dim, n_classes)
        # softplus keeps beta positive
        self.raw_scale = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(scale_init)))))

        if pooling == "conjunctive":
            # one gate per timestep, shared by all classes (MILLET-style)
            self.gate = nn.Sequential(
                nn.Linear(embed_dim, 8), nn.Tanh(), nn.Linear(8, 1), nn.Sigmoid()
            )
        elif pooling == "classwise_conjunctive":
            # one gate per timestep and class
            self.gate = nn.Sequential(nn.Linear(embed_dim, n_classes), nn.Sigmoid())

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def scale(self) -> torch.Tensor:
        return F.softplus(self.raw_scale) + 1e-4

    def evidence(self, z: torch.Tensor) -> torch.Tensor:
        """Eq. 1: ``s[t, c] = beta * cos(z_t, w_c) + b_c``. [B, T, D] -> [B, T, C]."""
        cos = torch.einsum(
            "btd,cd->btc", F.normalize(z, dim=-1), F.normalize(self.classifier.weight, dim=-1)
        )
        return self.scale * cos + self.classifier.bias

    def pool(self, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Aggregate evidence scores over time into bag logits. [B, T, C] -> [B, C]."""
        if self.pooling == "sparse":
            # Eq. 2: average of the k highest scores of each class
            T = s.shape[1]
            k = max(1, min(T, int(math.ceil(self.topk_ratio * T))))
            return s.topk(k, dim=1).values.mean(dim=1)
        if self.pooling == "softmax":
            return (torch.softmax(s, dim=1) * s).sum(dim=1)
        return (self.gate(z) * s).mean(dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """:param x: [B, T, in_channels]."""
        z = self.feature_extractor(x.transpose(1, 2)).transpose(1, 2)
        s = self.evidence(z)
        return {"bag_logits": self.pool(s, z), "inst_logits": s, "features": z}
