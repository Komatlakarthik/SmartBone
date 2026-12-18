"""Shared defaults. Everything here can be overridden from the command line."""
from dataclasses import dataclass, asdict, field
import json
from pathlib import Path

# Axis convention used everywhere in this project
# -----------------------------------------------
# A volume is a numpy array of shape (Z, Y, X):
#   Z = superior -> inferior (row 0 = head side)
#   Y = anterior -> posterior
#   X = patient right -> patient left
# Frontal (AP) X-ray   = projection along Y -> image of shape (Z, X)
# Lateral X-ray        = projection along X -> image of shape (Z, Y)


@dataclass
class Thresholds:
    """Thresholds on surface positional uncertainty, in voxels
    (MC-dropout std(p) / |grad p| at each mesh vertex, see viz.surface_uncertainty).

    green  : unc <  yellow            (surface located to within ~1 voxel)
    yellow : yellow <= unc < red
    red    : unc >= red               (surface could be off by >= 2 voxels)
    The verdict says "recommend CT" if the share of red surface exceeds red_area_max.
    evaluate.py --calibrate refits these on a validation set (writes thresholds.json).
    """
    yellow: float = 1.0
    red: float = 2.0
    red_area_max: float = 0.15

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return cls()
        return cls(**json.loads(p.read_text()))


@dataclass
class ModelConfig:
    size: int = 128          # input image size and output voxel grid size (size^3)
    base: int = 16           # channel width multiplier
    dropout: float = 0.2     # MC-dropout rate (kept active at inference)
    # ablation switches (defaults = the full model; older checkpoints load with these)
    views: str = "both"      # "both" | "ap": "ap" zeroes the lateral input
    fusion: str = "multiscale"  # "multiscale" | "bottleneck": back-project the views only at the coarsest scale

    def to_dict(self):
        return asdict(self)
