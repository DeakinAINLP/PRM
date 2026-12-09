"""Logit transformation, bag ranking loss, and smooth minimum aggregation."""

import math
import torch

EPS = 1e-6

def safe_logit(p):
    p = max(EPS, min(1.0 - EPS, float(p)))
    return math.log(p) - math.log1p(-p)

def top1_margin_loss(fused, labels, tau=0.5):
    """softplus(smooth_max(wrong) - smooth_max(correct)): penalize only the best-wrong-vs-best-correct margin
    (the exact pair BoN top-1 cares about). smooth_max(x)=tau*logsumexp(x/tau). None if degenerate."""
    lab = torch.as_tensor(labels, device=fused.device)
    cor, wro = fused[lab == 1], fused[lab == 0]
    if cor.numel() == 0 or wro.numel() == 0:
        return None
    smax_c = tau * torch.logsumexp(cor / tau, 0)
    smax_w = tau * torch.logsumexp(wro / tau, 0)
    return torch.nn.functional.softplus(smax_w - smax_c)

def soft_min(s, tau):
    """Softmin-weighted mean over a 1-D tensor: w=softmax(-s/tau); sum(w*s). tau->0 => min(s)=path_min; tau->inf => mean."""
    w = torch.softmax(-s / tau, dim=0)
    return (w * s).sum(dim=0)
