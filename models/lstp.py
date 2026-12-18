"""Local Soft-Target Propagation (LSTP), Section 3.5.

LSTP builds a soft target for every timestep from the model's own evidence scores, restricted
to the classes present in the bag, and propagates it between adjacent timesteps. Targets and
weights are detached; gradients reach the model only through the scores in the cross-entropy.
LSTP is used during training only.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-8


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * torch.log(p.clamp_min(EPS))).sum(dim=-1)


def _concentration(p: torch.Tensor, n_present: torch.Tensor) -> torch.Tensor:
    """``1 - H(p) / log m`` over the m bag-present classes; 1 when m = 1. [B, T, C] -> [B, T]."""
    log_m = torch.log(n_present.clamp_min(2).to(p.dtype)).unsqueeze(1)
    conc = 1.0 - _entropy(p) / log_m
    conc = torch.where((n_present > 1).unsqueeze(1), conc, torch.ones_like(conc))
    return conc.clamp(0.0, 1.0)


@torch.no_grad()
def lstp_targets(
    z: torch.Tensor,
    s: torch.Tensor,
    y_bag: torch.Tensor,
    reliability_gate: bool = True,
    affinity_gate: bool = True,
    neighbors: bool = True,
    edge_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Propagated soft targets ``q_bar`` [B, T, C] and their weights ``omega`` [B, T].

    :param z: [B, T, D] instance features.
    :param s: [B, T, C] evidence scores.
    :param y_bag: [B, C] multi-hot bag labels.
    :param reliability_gate: use the source reliability gate ``r`` (Eq. 8); otherwise ``r = 1``.
    :param affinity_gate: use the edge affinity gate ``e`` (Eq. 9); otherwise ``e = 1``.
    :param neighbors: propagate from ``t - 1`` and ``t + 1``; otherwise each timestep keeps its
        own target.
    :param edge_mask: optional [B, T - 1], zero on edges that must stay closed (recording gaps).
    """
    present = y_bag > 0
    n_present = present.sum(dim=1)

    # Eq. 7: initial targets restricted to the bag-present classes
    q = torch.softmax(s.masked_fill(~present.unsqueeze(1), -1e9), dim=-1)
    q = q * present.unsqueeze(1).to(q.dtype)

    # Eq. 8: source reliability
    r = _concentration(q, n_present) if reliability_gate else torch.ones_like(q[..., 0])
    # a bag without any present class has no target to propagate
    r = r * (n_present > 0).to(r.dtype).unsqueeze(1)

    msg = r.unsqueeze(-1) * q
    if neighbors and s.shape[1] > 1:
        # Eq. 9: edge affinity between adjacent timesteps
        e = torch.ones_like(r[:, :-1])
        if affinity_gate:
            z_n = F.normalize(z, dim=-1)
            e = (((z_n[:, :-1] * z_n[:, 1:]).sum(dim=-1) + 1.0) / 2.0).clamp(0.0, 1.0)
        if edge_mask is not None:
            e = e * edge_mask.to(e.dtype)
        # Eq. 10: messages from t - 1 and from t + 1
        msg = (msg
               + F.pad((e * r[:, :-1]).unsqueeze(-1) * q[:, :-1], (0, 0, 1, 0))
               + F.pad((e * r[:, 1:]).unsqueeze(-1) * q[:, 1:], (0, 0, 0, 1)))

    mass = msg.sum(dim=-1)
    target = msg / (mass.unsqueeze(-1) + EPS)
    # Eq. 11: weight by incoming mass and by the concentration of the propagated target
    omega = mass * _concentration(target, n_present)
    return target, omega


def lstp_loss(
    z: torch.Tensor,
    s: torch.Tensor,
    y_bag: torch.Tensor,
    reliability_gate: bool = True,
    affinity_gate: bool = True,
    neighbors: bool = True,
    edge_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Eq. 12: weighted cross-entropy between the propagated targets and ``softmax(s)``."""
    target, omega = lstp_targets(z.detach(), s.detach(), y_bag, reliability_gate, affinity_gate,
                                 neighbors, edge_mask)
    ce = -(target * torch.log_softmax(s, dim=-1)).sum(dim=-1)
    per_bag = (omega * ce).sum(dim=1) / (omega.sum(dim=1) + EPS)
    return per_bag.mean()
