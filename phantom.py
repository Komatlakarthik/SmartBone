"""Synthetic knee-like CT phantoms.

They let the whole pipeline (DRR -> training -> MC-dropout -> verdict -> app)
run end-to-end before real CT data is downloaded. They are NOT a substitute
for real data: results on phantoms say nothing about clinical accuracy.
"""
import numpy as np


def _capsule(zz, yy, xx, p0, p1, r):
    """Boolean capsule (cylinder with round ends) from p0 to p1 with radius r."""
    p = np.stack([zz, yy, xx], -1).astype(np.float32)
    a, b = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    d = np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)
    return d <= r


def knee_phantom(size=128, rng=None):
    """Returns (ct in HU [Z,Y,X] float32, bone mask uint8)."""
    rng = np.random.default_rng(rng)
    n = size
    zz, yy, xx = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    c = n / 2
    j = lambda s: rng.uniform(-s, s) * n  # noqa: E731  small random jitter

    # soft tissue: elliptical leg cylinder
    ry, rx = n * rng.uniform(0.30, 0.38), n * rng.uniform(0.32, 0.42)
    tissue = ((yy - c - j(.03)) / ry) ** 2 + ((xx - c - j(.03)) / rx) ** 2 <= 1

    gap = n * rng.uniform(0.03, 0.06)
    jz = c + j(.05)
    # femur shaft + two condyles
    r_shaft = n * rng.uniform(0.07, 0.10)
    femur = _capsule(zz, yy, xx, (0, c + j(.02), c + j(.02)), (jz - n * .10, c, c), r_shaft)
    rc = n * rng.uniform(0.09, 0.12)
    sep = n * rng.uniform(0.08, 0.12)
    for s in (-1, 1):
        femur |= _capsule(zz, yy, xx, (jz - n * .12, c + n * .02, c + s * sep),
                          (jz - rc * 0.6, c + n * .03, c + s * sep), rc)
    # tibia plateau + shaft
    rt = n * rng.uniform(0.15, 0.20)
    tib_top = jz + gap
    tibia = _capsule(zz, yy, xx, (tib_top + rt * 0.3, c, c), (tib_top + rt * 0.35, c, c), rt) & (zz >= tib_top)
    tibia |= _capsule(zz, yy, xx, (tib_top + n * .05, c, c), (n, c + j(.02), c + j(.02)), r_shaft * 0.9)
    # fibula (thin, lateral, partially hidden behind tibia on the lateral view)
    fib = _capsule(zz, yy, xx, (tib_top + n * .08, c + n * .05, c + rt * 0.95),
                   (n, c + n * .06, c + rt * 0.85), n * 0.03)
    # patella (anterior, small; ambiguous on AP because it overlaps the femur)
    pat = _capsule(zz, yy, xx, (jz - n * .08, c - n * .17, c), (jz - n * .02, c - n * .17, c), n * .045)

    bone = femur | tibia | fib | pat
    ct = np.full((n, n, n), -1000.0, np.float32)
    ct[tissue] = rng.uniform(20, 60)
    # fat layer
    ct[tissue & ~(((yy - c) / (ry * .85)) ** 2 + ((xx - c) / (rx * .85)) ** 2 <= 1)] = -90
    # cortical shell + cancellous core
    from scipy import ndimage
    core = ndimage.binary_erosion(bone, iterations=2)
    ct[bone] = rng.uniform(900, 1400)
    ct[core] = rng.uniform(200, 450)
    ct += rng.normal(0, 15, ct.shape).astype(np.float32)
    return ct, bone.astype(np.uint8)
