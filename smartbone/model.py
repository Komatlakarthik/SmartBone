"""Bi-planar 2D -> 3D encoder-decoder with Monte Carlo dropout.

Geometry-aware fusion: each view is encoded by its own 2D CNN; feature maps
are "back-projected" (broadcast) along the axis that view integrates over:
    AP features      (C, Z, X) -> repeated along Y -> (C, Z, Y, X)
    lateral features (C, Z, Y) -> repeated along X -> (C, Z, Y, X)
This happens at every scale (U-Net-style skips), so the 3D decoder sees
where each 2D feature could lie in space and resolves depth from the other view.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from smartbone.config import ModelConfig


def conv2d(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.1, True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.1, True),
    )


def conv3d(cin, cout, p_drop=0.0):
    layers = [
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.1, True),
    ]
    if p_drop > 0:
        layers.append(nn.Dropout3d(p_drop))  # the MC-dropout layers
    layers += [nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.1, True)]
    return nn.Sequential(*layers)


class Encoder2D(nn.Module):
    """Returns feature maps at full, 1/2, 1/4, 1/8 resolution."""

    def __init__(self, chans):
        super().__init__()
        self.blocks = nn.ModuleList()
        cin = 1
        for c in chans:
            self.blocks.append(conv2d(cin, c))
            cin = c

    def forward(self, x):
        feats = []
        for i, b in enumerate(self.blocks):
            if i:
                x = F.max_pool2d(x, 2)
            x = b(x)
            feats.append(x)
        return feats


def lift_ap(f, depth):      # (B,C,Z,X) -> (B,C,Z,Y,X)
    return f.unsqueeze(3).expand(-1, -1, -1, depth, -1)


def lift_lat(f, depth):     # (B,C,Z,Y) -> (B,C,Z,Y,X)
    return f.unsqueeze(4).expand(-1, -1, -1, -1, depth)


class BiplanarRecon(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        b = cfg.base
        enc = [b, 2 * b, 4 * b, 8 * b]               # 2D encoder widths per scale
        skip = [b // 2, b, 2 * b, 4 * b]               # 3D channels each lifted view contributes
        dec = [b, 2 * b, 4 * b, 8 * b]                 # 3D decoder widths per scale
        self.enc_ap, self.enc_lat = Encoder2D(enc), Encoder2D(enc)
        # 1x1 squeezes keep 3D memory manageable at fine scales
        self.sq_ap = nn.ModuleList(nn.Conv2d(e, s, 1) for e, s in zip(enc, skip))
        self.sq_lat = nn.ModuleList(nn.Conv2d(e, s, 1) for e, s in zip(enc, skip))
        p = cfg.dropout
        self.bottleneck = conv3d(2 * skip[3], dec[3], p)
        self.up = nn.ModuleList()
        for lvl in (2, 1, 0):
            self.up.append(conv3d(dec[lvl + 1] + 2 * skip[lvl], dec[lvl], p if lvl >= 1 else 0.0))
        self.head = nn.Conv3d(dec[0], 1, 1)

    def forward(self, ap, lat):
        """ap, lat: (B,1,S,S) -> logits (B,1,S,S,S)."""
        if self.cfg.views == "ap":          # ablation: frontal view only
            lat = torch.zeros_like(lat)
        fa, fl = self.enc_ap(ap), self.enc_lat(lat)
        lifted = []
        for i in range(4):
            a, l = self.sq_ap[i](fa[i]), self.sq_lat[i](fl[i])
            d = a.shape[-1]
            x = torch.cat([lift_ap(a, d), lift_lat(l, d)], 1)
            if self.cfg.fusion == "bottleneck" and i < 3:   # ablation: no back-projected skips
                x = torch.zeros_like(x)
            lifted.append(x)
        x = self.bottleneck(lifted[3])
        for j, lvl in enumerate((2, 1, 0)):
            x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = self.up[j](torch.cat([x, lifted[lvl]], 1))
        return self.head(x)


def enable_mc_dropout(model):
    """eval() for norm layers, but keep dropout sampling on."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()
    return model


def save_checkpoint(path, model, extra=None):
    torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    fields = ModelConfig.__dataclass_fields__
    model = BiplanarRecon(ModelConfig(**{k: v for k, v in ck["cfg"].items() if k in fields})).to(device)
    model.load_state_dict(ck["state"])
    return model, ck
