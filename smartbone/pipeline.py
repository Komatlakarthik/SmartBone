"""End-to-end: two X-rays -> 3D bone + confidence map + verdict."""
from dataclasses import dataclass

import numpy as np

from smartbone.config import Thresholds
from smartbone.uncertainty import mc_predict, verdict, Verdict
from smartbone.viz import extract_mesh
from smartbone.xray_io import preprocess_xray


@dataclass
class Result:
    ap: np.ndarray
    lat: np.ndarray
    prob: np.ndarray
    std: np.ndarray
    verts: np.ndarray
    faces: np.ndarray
    vunc: np.ndarray
    verdict: Verdict


def reconstruct(model, ap_img, lat_img, th: Thresholds, passes=20):
    size = model.cfg.size
    ap, lat = preprocess_xray(ap_img, size), preprocess_xray(lat_img, size)
    out = mc_predict(model, ap, lat, passes)
    verts, faces, vunc = extract_mesh(out["prob"], out["std"])
    return Result(ap, lat, out["prob"], out["std"], verts, faces, vunc, verdict(vunc, th))
