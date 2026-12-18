"""TimeMIL baseline (Chen et al., ICML 2024) on the shared InceptionTime encoder.

The head follows the released implementation (https://github.com/xiwenc1/TimeMIL): a class
token, two wavelet positional encodings each followed by a Nystrom transformer layer, and a
two-layer classification head. The Nystrom attention is adapted from
https://github.com/lucidrains/nystrom-attention (MIT License).
"""
from math import ceil
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from torch import einsum

from models.inceptiontime import InceptionTimeFeatureExtractor


def moore_penrose_iter_pinv(x: torch.Tensor, iters: int = 6) -> torch.Tensor:
    abs_x = torch.abs(x)
    col = abs_x.sum(dim=-1)
    row = abs_x.sum(dim=-2)
    z = rearrange(x, "... i j -> ... j i") / (torch.max(col) * torch.max(row))

    eye = torch.eye(x.shape[-1], device=x.device)
    eye = rearrange(eye, "i j -> () i j")

    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * eye - (xz @ (15 * eye - (xz @ (7 * eye - xz)))))
    return z


class NystromAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_landmarks: int = 256,
        pinv_iterations: int = 6,
        residual: bool = True,
        residual_conv_kernel: int = 33,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = heads * dim_head

        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

        self.residual = residual
        if residual:
            padding = residual_conv_kernel // 2
            self.res_conv = nn.Conv2d(heads, heads, (residual_conv_kernel, 1),
                                      padding=(padding, 0), groups=heads, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, h, m = x.shape[1], self.heads, self.num_landmarks

        # pad at the front so the sequence divides evenly into m landmarks
        if n % m > 0:
            x = F.pad(x, (0, 0, m - (n % m), 0), value=0)

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        q = q * self.scale

        # landmarks are the means of consecutive groups of l tokens
        l = ceil(n / m)
        q_landmarks = reduce(q, "... (n l) d -> ... n d", "sum", l=l) / l
        k_landmarks = reduce(k, "... (n l) d -> ... n d", "sum", l=l) / l

        sim1 = einsum("... i d, ... j d -> ... i j", q, k_landmarks)
        sim2 = einsum("... i d, ... j d -> ... i j", q_landmarks, k_landmarks)
        sim3 = einsum("... i d, ... j d -> ... i j", q_landmarks, k)

        attn1, attn2, attn3 = map(lambda t: t.softmax(dim=-1), (sim1, sim2, sim3))
        attn2_inv = moore_penrose_iter_pinv(attn2, self.pinv_iterations)
        out = (attn1 @ attn2_inv) @ (attn3 @ v)

        if self.residual:
            out = out + self.res_conv(v)

        out = rearrange(out, "b h n d -> b n (h d)", h=h)
        return self.to_out(out)[:, -n:]


class TransLayer(nn.Module):
    def __init__(self, dim: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // 8,
            heads=8,
            num_landmarks=dim // 2,
            pinv_iterations=6,
            residual=True,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm(x))


def mexican_hat_wavelet(size, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Mexican hat wavelet kernels. ``size`` is (D, kernel length); scale and shift are [D, 1]."""
    x = torch.linspace(-(size[1] - 1) // 2, (size[1] - 1) // 2, size[1], device=scale.device)
    x = x.reshape(1, -1).repeat(size[0], 1)
    x = x - shift

    c = 2 / (3 ** 0.5 * torch.pi ** 0.25)
    return c * (1 - (x / scale) ** 2) * torch.exp(-(x / scale) ** 2 / 2) / (torch.abs(scale) ** 0.5)


class WaveletEncoding(nn.Module):
    """Wavelet positional encoding applied to the instance tokens (the class token is skipped)."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, wave1, wave2, wave3):
        cls_token, feat_token = x[:, :1], x[:, 1:]
        x_feat = feat_token.transpose(1, 2)
        D = x_feat.shape[1]

        pos = 0
        for wave in (wave1, wave2, wave3):
            kernel = mexican_hat_wavelet(size=(D, 19), scale=wave[0, :], shift=wave[1, :])
            pos = pos + F.conv1d(x_feat, kernel.unsqueeze(1), groups=D, padding="same")

        feat_token = feat_token + self.proj(pos.transpose(1, 2))
        return torch.cat((cls_token, feat_token), dim=1)


class TimeMIL(nn.Module):
    """TimeMIL head on the shared encoder.

    The bag logit comes from the class token. For instance prediction the same classification
    head is applied to the output instance tokens. ``warmup`` enables the released warm-up, in
    which the class token is mixed with the mean instance token; the training loop sets it.
    """

    def __init__(self, in_channels: int, n_classes: int, embed_dim: int = 128,
                 dropout: float = 0.2) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.warmup = False

        self.feature_extractor = InceptionTimeFeatureExtractor(
            n_in_channels=in_channels, out_channels=max(1, embed_dim // 4)
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        def wave(randn_first: bool) -> nn.Parameter:
            w = torch.randn(2, embed_dim, 1) if randn_first else torch.zeros(2, embed_dim, 1)
            w[0] = torch.ones(embed_dim, 1) + torch.randn(embed_dim, 1)
            return nn.Parameter(w)

        self.wave1, self.wave2, self.wave3 = wave(True), wave(False), wave(False)
        self.wave1_, self.wave2_, self.wave3_ = wave(True), wave(False), wave(False)
        self.pos_layer = WaveletEncoding(embed_dim)
        self.pos_layer2 = WaveletEncoding(embed_dim)
        self.layer1 = TransLayer(dim=embed_dim, dropout=dropout)
        self.layer2 = TransLayer(dim=embed_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, n_classes),
        )

        for m in self.feature_extractor.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """:param x: [B, T, in_channels]."""
        z = self.feature_extractor(x.transpose(1, 2)).transpose(1, 2)
        global_token = z.mean(dim=1)

        h = torch.cat((self.cls_token.expand(z.shape[0], -1, -1), z), dim=1)
        h = self.pos_layer(h, self.wave1, self.wave2, self.wave3)
        h = self.layer1(h)
        h = self.pos_layer2(h, self.wave1_, self.wave2_, self.wave3_)
        h = self.layer2(h)

        x_cls = h[:, 0]
        if self.warmup and self.training:
            x_cls = 0.1 * x_cls + 0.99 * global_token
        return {"bag_logits": self.head(x_cls), "inst_logits": self.head(h[:, 1:]), "features": z}
