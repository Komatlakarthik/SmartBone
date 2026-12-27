"""Cone-beam DRRs with DiffDRR (>= 0.6). Imported lazily by smartbone.drr."""
import numpy as np
import torch
from diffdrr.data import read
from diffdrr.drr import DRR
from torchio import ScalarImage

# Image flips that bring DiffDRR's output into this project's convention
# Verified identity with an asymmetric marker volume vs. the parallel-beam projector (DiffDRR 0.6.1).
_AP_FIX = (False, False, False)   # (transpose, flip rows, flip cols)
_LAT_FIX = (False, False, False)


def _subject(ct_hu, voxel_mm):
    # (Z,Y,X) with Z sup->inf, Y ant->post, X right->left  ->  (X,Y,Z) with an affine into RAS+
    data = torch.from_numpy(np.ascontiguousarray(np.transpose(ct_hu, (2, 1, 0))))[None].float()
    affine = np.diag([-voxel_mm, -voxel_mm, -voxel_mm, 1.0])
    return read(ScalarImage(tensor=data, affine=affine), orientation="AP", bone_attenuation_multiplier=2.0)


def _fix(img, fix):
    t, fr, fc = fix
    if t:
        img = img.T
    if fr:
        img = img[::-1]
    if fc:
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def render_ap_lat(ct_hu, voxel_mm=1.0, sdd=1020.0, device=None, fixes=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = ct_hu.shape[0]
    extent = n * voxel_mm
    sid = sdd * 0.75  # source-to-isocentre distance -> ~1.33x magnification
    delx = extent * (sdd / sid) / n  # detector pixel size so the cube fills the image
    drr = DRR(_subject(ct_hu, voxel_mm), sdd=sdd, height=n, delx=delx).to(device)
    rot = torch.tensor([[0.0, 0.0, 0.0], [torch.pi / 2, 0.0, 0.0]], device=device)
    xyz = torch.tensor([[0.0, sid, 0.0]] * 2, device=device)
    with torch.no_grad():
        img = drr(rot, xyz, parameterization="euler_angles", convention="ZXY")[:, 0].cpu().numpy()
    ap_fix, lat_fix = fixes or (_AP_FIX, _LAT_FIX)
    return _fix(img[0], ap_fix), _fix(img[1], lat_fix)


def check_orientation(ct_hu):
    """Find the flips that best match the parallel-beam projector (prints the result)."""
    from itertools import product
    from smartbone.drr import simple_drr, normalize_xray
    ref_ap, ref_lat = simple_drr(ct_hu)
    raw = render_ap_lat(ct_hu, fixes=((False,) * 3, (False,) * 3))
    best = []
    for img, ref in zip(raw, (ref_ap, ref_lat)):
        img = normalize_xray(img)
        scores = {f: np.corrcoef(_fix(img, f).ravel(), ref.ravel())[0, 1] for f in product([False, True], repeat=3)}
        f = max(scores, key=scores.get)
        best.append((f, round(scores[f], 3)))
    print("AP fix, corr:", best[0], " LAT fix, corr:", best[1])
    return best
