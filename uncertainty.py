"""Monte Carlo dropout inference, confidence map and reliability verdict."""
from dataclasses import dataclass

import numpy as np
import torch

from smartbone.config import Thresholds
from smartbone.model import enable_mc_dropout

GREEN, YELLOW, RED = 0, 1, 2


@torch.no_grad()
def mc_predict(model, ap, lat, passes=20, batch=4, device=None):
    """ap, lat: (S,S) float arrays in [0,1].

    Returns dict of numpy (S,S,S) arrays:
      prob    - mean bone probability over passes
      std     - std of the probability across passes (epistemic uncertainty)
      entropy - predictive entropy of the mean probability (bits)
    """
    device = device or next(model.parameters()).device
    enable_mc_dropout(model)
    a = torch.as_tensor(ap, dtype=torch.float32, device=device)[None, None]
    l = torch.as_tensor(lat, dtype=torch.float32, device=device)[None, None]
    s1 = s2 = None
    done = 0
    use_amp = device.type == "cuda" if isinstance(device, torch.device) else str(device).startswith("cuda")
    while done < passes:
        k = min(batch, passes - done)
        with torch.autocast("cuda", enabled=use_amp):
            p = torch.sigmoid(model(a.expand(k, -1, -1, -1), l.expand(k, -1, -1, -1)).float())[:, 0]
        s1 = p.sum(0) if s1 is None else s1 + p.sum(0)
        s2 = (p * p).sum(0) if s2 is None else s2 + (p * p).sum(0)
        done += k
    mean = s1 / passes
    std = (s2 / passes - mean ** 2).clamp_min(0).sqrt()
    eps = 1e-6
    ent = -(mean * torch.log2(mean + eps) + (1 - mean) * torch.log2(1 - mean + eps))
    return {"prob": mean.cpu().numpy(), "std": std.cpu().numpy(), "entropy": ent.cpu().numpy()}


def classify(unc, th: Thresholds):
    """Map uncertainty values to GREEN / YELLOW / RED codes."""
    out = np.full(np.shape(unc), GREEN, np.uint8)
    out[np.asarray(unc) >= th.yellow] = YELLOW
    out[np.asarray(unc) >= th.red] = RED
    return out


@dataclass
class Verdict:
    score: float          # 0-100 overall confidence
    green: float          # fractions of the bone surface
    yellow: float
    red: float
    sufficient: bool
    message: str


def verdict(surface_unc, th: Thresholds):
    """Reliability verdict from the uncertainty sampled on the bone surface."""
    u = np.asarray(surface_unc, np.float32)
    if u.size == 0:
        return Verdict(0.0, 0, 0, 1, False, "No bone detected - recommend CT scan")
    cls = classify(u, th)
    g, y, r = (float((cls == k).mean()) for k in (GREEN, YELLOW, RED))
    # score: share of surface that is green, with yellow counting half
    score = float(100 * (g + 0.5 * y))
    ok = r <= th.red_area_max
    msg = ("Reconstruction sufficient" if ok else "Low confidence, recommend CT scan") + \
          f" (red area {100 * r:.1f}% vs limit {100 * th.red_area_max:.0f}%)"
    return Verdict(round(score, 1), g, y, r, ok, msg)
