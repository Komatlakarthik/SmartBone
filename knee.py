"""Turn raw lower-limb / full-body CTs into one cropped CT + bone mask per knee.

1. merge_structures : per-bone segmentation files (e.g. TotalSegmentator output)
                      -> one label map: 1 femur, 2 tibia, 3 fibula, 4 patella
2. find_knees       : locate each knee joint (one per leg) from the femur/tibia labels
3. crop_knee        : cut a fixed physical box around one joint, remove the other leg

All arrays use the project's canonical (Z, Y, X) orientation from smartbone.ct:
Z superior->inferior, Y anterior->posterior, X patient right->left.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from smartbone.ct import bone_mask_from_hu, load_volume

LABELS = {"femur": 1, "tibia": 2, "fibula": 3, "patella": 4}


def _name_of(path):
    n = Path(path).name.lower()
    for ext in (".nii.gz", ".nii"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return n


def structure_files(seg_dirs):
    """{label: [files]} for every knee bone file found in the segmentation folder(s).
    Matches names like femur_left, femur_right, tibia, fibula_left, patella."""
    found = {k: [] for k in LABELS}
    for d in seg_dirs:
        for f in sorted(Path(d).glob("*.nii*")):
            n = _name_of(f)
            for bone in LABELS:
                if n == bone or n.startswith(bone + "_"):
                    found[bone].append(f)
    return found


def merge_structures(seg_dirs, ref_shape=None):
    """Merge per-bone masks into one label map (Z,Y,X uint8). Overlaps: later bones
    (tibia, fibula, patella) never overwrite femur, so labels stay unambiguous."""
    files = structure_files(seg_dirs)
    if not any(files.values()):
        raise FileNotFoundError(f"no femur/tibia/fibula/patella masks in {list(map(str, seg_dirs))}")
    out, spacing = None, None
    for bone, label in LABELS.items():
        for f in files[bone]:
            m, sp = load_volume(f)
            if out is None:
                out, spacing = np.zeros(m.shape, np.uint8), sp
            if m.shape != out.shape:
                raise ValueError(f"{f.name}: shape {m.shape} differs from {out.shape}")
            out[(m > 0.5) & (out == 0)] = label
    if ref_shape is not None and out.shape != tuple(ref_shape):
        raise ValueError(f"masks have shape {out.shape} but the CT has {tuple(ref_shape)}; "
                         "they must come from the same scan")
    return out, spacing, {k: len(v) for k, v in files.items()}


@dataclass
class Knee:
    side: str            # "R" or "L" (patient side)
    joint: tuple         # (z, y, x) voxel index of the joint centre
    has_tibia: bool
    femur_voxels: int


def find_knees(labels, spacing, min_femur_ml=20.0):
    """One Knee per femur found (largest two connected femur components)."""
    sz, sy, sx = spacing
    vox_ml = sz * sy * sx / 1000.0
    femur = labels == 1
    tibia = labels == 2
    lab, n = ndimage.label(femur)
    if n == 0:
        return []
    sizes = ndimage.sum(femur, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1][:2]
    knees = []
    for k in order:
        if sizes[k] * vox_ml < min_femur_ml:
            continue
        comp = lab == (k + 1)
        zs = np.nonzero(comp.any((1, 2)))[0]
        z_bot = int(zs.max())                                   # lowest femur slice (condyles)
        band = comp[max(0, z_bot - int(40 / sz)):z_bot + 1]     # distal 40 mm of the femur
        _, yy, xx = np.nonzero(band)
        cy, cx = float(yy.mean()), float(xx.mean())
        # tibia of the same leg: tibia voxels below the condyles within 50 mm of the femur axis
        zt, yt, xt = np.nonzero(tibia)
        near = (np.hypot((yt - cy) * sy, (xt - cx) * sx) < 50) & (zt >= z_bot - 30 / sz)
        if near.any():
            z_top = int(zt[near].min())
            jz = (z_bot + z_top) / 2 if z_top > z_bot else z_bot
            cy = (cy + yt[near].mean()) / 2
            cx = (cx + xt[near].mean()) / 2
            has_t = True
        else:
            jz, has_t = z_bot + 3.0 / sz, False                # joint gap just below the condyles
        knees.append(Knee("R", (int(round(jz)), int(round(cy)), int(round(cx))), has_t, int(sizes[k])))
    # X index 0 = patient right: the knee with the smaller x is the right knee
    knees.sort(key=lambda k: k.joint[2])
    if len(knees) == 2:
        knees[0].side, knees[1].side = "R", "L"
    elif len(knees) == 1:
        knees[0].side = "R" if knees[0].joint[2] < labels.shape[2] / 2 else "L"
    return knees


def _crop(arr, centre, half, fill):
    lo = [c - h for c, h in zip(centre, half)]
    shape = [2 * h + 1 for h in half]
    out = np.full(shape, fill, arr.dtype)
    s_lo = [max(0, a) for a in lo]
    s_hi = [min(n, a + s) for n, a, s in zip(arr.shape, lo, shape)]
    if any(h <= l for l, h in zip(s_lo, s_hi)):
        return out
    d_lo = [a - b for a, b in zip(s_lo, lo)]
    src = tuple(slice(a, b) for a, b in zip(s_lo, s_hi))
    dst = tuple(slice(a, a + (b - c)) for a, b, c in zip(d_lo, s_hi, s_lo))
    out[dst] = arr[src]
    return out


def crop_knee(ct, labels, spacing, knee, others=(), half_height_mm=100.0, half_width_mm=75.0,
              hu_fill=True):
    """Crop CT + bone mask around one knee.

    * box: +-half_height_mm along Z, +-half_width_mm in Y and X (physical size,
      so every knee is cropped to the same anatomy regardless of scan resolution)
    * the other leg is removed from the CT (set to air) beyond the midline between
      the knees, so it cannot leak into the synthetic X-rays
    * mask = labelled bones; if hu_fill, bone found by HU thresholding near this
      leg is added (covers bones the segmentation missed, e.g. no patella task)
    Returns ct_crop (HU), mask_crop (uint8 labels, 5 = HU-only bone).
    """
    sz, sy, sx = spacing
    ct = ct.copy()
    labels = labels.copy()
    jz, jy, jx = knee.joint
    for o in others:  # blank everything on the far side of the midline to the other knee
        mid = (jx + o.joint[2]) / 2
        cols = np.arange(ct.shape[2])
        far = cols > mid if o.joint[2] > jx else cols < mid
        ct[:, :, far] = -1000.0
        labels[:, :, far] = 0
    half = (int(round(half_height_mm / sz)), int(round(half_width_mm / sy)), int(round(half_width_mm / sx)))
    c = _crop(ct, knee.joint, half, -1000.0)
    m = _crop(labels, knee.joint, half, 0)
    if hu_fill:
        hu = bone_mask_from_hu(c, min_component_voxels=max(50, int(200 / (sz * sy * sx))))
        lab, n = ndimage.label(hu)
        if n:
            # keep HU components close to this leg's axis (removes table / other junk)
            com = ndimage.center_of_mass(hu, lab, range(1, n + 1))
            keep = [i + 1 for i, (_, y, x) in enumerate(com)
                    if np.hypot((y - half[1]) * sy, (x - half[2]) * sx) < 0.8 * half_width_mm]
            extra = np.isin(lab, keep) & (m == 0)
            m[extra] = 5
    return c.astype(np.float32), m.astype(np.uint8)


def qc_image(ct, mask, path, title="", spacing=(1.0, 1.0, 1.0)):
    """Coronal + sagittal maximum-intensity projections with the mask outlined (true proportions)."""
    from PIL import Image, ImageDraw
    def mip(axis):
        img = np.clip((ct.max(axis) + 200) / 1600, 0, 1)
        mm = mask.max(axis)
        rgb = np.repeat(img[..., None], 3, -1)
        col = {1: (0.2, 0.6, 1.0), 2: (0.2, 0.9, 0.4), 3: (1.0, 0.8, 0.2), 4: (1.0, 0.4, 0.8), 5: (0.9, 0.3, 0.3)}
        for k, cval in col.items():
            edge = (mm == k) & ~ndimage.binary_erosion(mm == k)
            rgb[edge] = cval
        return (rgb * 255).astype(np.uint8)
    def scaled(img, row_mm, col_mm):  # resize so 1 pixel = same mm in both directions
        from PIL import Image as _I
        h, w = img.shape[:2]
        px = min(row_mm, col_mm)
        return np.asarray(_I.fromarray(img).resize((round(w * col_mm / px), round(h * row_mm / px)), _I.NEAREST))
    sz, sy, sx = spacing
    a, b = scaled(mip(1), sz, sx), scaled(mip(2), sz, sy)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h + 24, a.shape[1] + b.shape[1] + 10, 3), np.uint8)
    canvas[24:24 + a.shape[0], :a.shape[1]] = a
    canvas[24:24 + b.shape[0], a.shape[1] + 10:] = b
    im = Image.fromarray(canvas)
    ImageDraw.Draw(im).text((4, 4), f"{title}   front | side   blue femur, green tibia, yellow fibula, "
                                     "pink patella, red HU-only", fill=(220, 220, 220))
    im.save(path)
