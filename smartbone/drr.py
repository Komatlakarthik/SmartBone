"""Digitally Reconstructed Radiographs (synthetic X-rays) from CT cubes.

Two backends:
  * "simple"  - parallel-beam Beer-Lambert line integrals (numpy, fast, no extra deps)
  * "diffdrr" - cone-beam ray tracing with DiffDRR (more realistic perspective)
Both return AP and lateral images in the axis convention of config.py,
normalized with the same function that is applied to real X-rays.
"""
import numpy as np
from scipy import ndimage

MU_WATER = 0.02  # 1/mm, roughly at diagnostic energies


def hu_to_mu(ct, bone_boost=1.5):
    """HU -> linear attenuation. bone_boost mimics the extra photoelectric
    absorption of calcium at X-ray (vs CT-calibrated) energies."""
    mu = np.clip((ct + 1000.0) / 1000.0, 0, None) * MU_WATER
    dense = np.clip((ct - 200.0) / 800.0, 0, 1)
    return mu * (1.0 + (bone_boost - 1.0) * dense)


def normalize_xray(img, lo_pct=1.0, hi_pct=99.0):
    """Robust min-max to [0, 1]. Used for BOTH synthetic and real X-rays."""
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def simple_drr(ct, voxel_mm=1.0):
    """Parallel-beam projections. Returns (ap[Z,X], lateral[Z,Y]) normalized,
    bone bright (standard radiograph display)."""
    mu = hu_to_mu(ct)
    ap = mu.sum(axis=1) * voxel_mm    # integrate along Y (antero-posterior)
    lat = mu.sum(axis=2) * voxel_mm   # integrate along X (left-right)
    return normalize_xray(ap), normalize_xray(lat)


def diffdrr_drr(ct, voxel_mm=1.0, sdd=1020.0, device=None):
    """Cone-beam DRRs with DiffDRR. Falls back to simple_drr if not installed."""
    try:
        from smartbone._diffdrr_backend import render_ap_lat
    except ImportError:
        return simple_drr(ct, voxel_mm)
    ap, lat = render_ap_lat(hu_to_mu(ct), voxel_mm, sdd=sdd, device=device)
    return normalize_xray(ap), normalize_xray(lat)


def render(ct, backend="simple", voxel_mm=1.0):
    if backend == "simple":
        return simple_drr(ct, voxel_mm)
    if backend == "diffdrr":
        return diffdrr_drr(ct, voxel_mm)
    raise ValueError(backend)


# ----------------------------------------------------------------- augmentation
def random_rotate_pair(ct, mask, max_deg, rng):
    """Small random 3D rotation of CT + label (simulates imperfect positioning)."""
    for axes in [(1, 2), (0, 2), (0, 1)]:
        a = rng.uniform(-max_deg, max_deg)
        ct = ndimage.rotate(ct, a, axes=axes, reshape=False, order=1, cval=-1000.0)
        mask = ndimage.rotate(mask.astype(np.float32), a, axes=axes, reshape=False, order=1) > 0.5
    return ct, mask


def augment_xray(img, rng):
    """Image-level augmentation to narrow the synthetic -> real domain gap."""
    img = img ** rng.uniform(0.7, 1.4)                               # exposure / gamma
    if rng.random() < 0.5:
        img = ndimage.gaussian_filter(img, rng.uniform(0.3, 1.2))   # detector blur
    img = img + rng.normal(0, rng.uniform(0.0, 0.04), img.shape)    # quantum noise
    c = rng.uniform(0.85, 1.15)
    img = (img - 0.5) * c + 0.5 + rng.uniform(-0.05, 0.05)           # contrast / brightness
    return np.clip(img, 0, 1).astype(np.float32)
