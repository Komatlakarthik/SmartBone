"""CT loading, canonical orientation, bone labelling, cropping and resampling."""
from pathlib import Path

import numpy as np
from scipy import ndimage

BONE_HU = 250.0  # default threshold when no segmentation mask is provided


def load_volume(path):
    """Load a NIfTI file or a DICOM series folder.

    Returns (array[Z,Y,X] float32, spacing (sz, sy, sx) in mm), in the
    project's canonical orientation (see config.py).
    """
    path = Path(path)
    if path.is_dir():
        return _load_dicom_series(path)
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(path)))  # RAS+ orientation
    # RAS+: index grows toward patient Right, Anterior, Superior (index 0 = left, posterior, inferior)
    data = np.asarray(img.dataobj, dtype=np.float32)        # (X, Y, Z)
    sx, sy, sz = (float(s) for s in img.header.get_zooms()[:3])
    vol = np.transpose(data, (2, 1, 0))  # (Z, Y, X)
    vol = vol[::-1, ::-1, ::-1]          # Z: superior first, Y: anterior first, X: patient right first
    return np.ascontiguousarray(vol), (sz, sy, sx)


def save_volume(path, vol, spacing):
    """Inverse of load_volume for NIfTI: (Z,Y,X) canonical array + (sz, sy, sx) mm -> RAS+ NIfTI.
    load_volume(path) returns exactly `vol` again."""
    import nibabel as nib
    sz, sy, sx = spacing
    data = np.transpose(np.asarray(vol)[::-1, ::-1, ::-1], (2, 1, 0))
    nib.save(nib.Nifti1Image(np.ascontiguousarray(data), np.diag([sx, sy, sz, 1.0])), str(path))


def _load_dicom_series(folder):
    import SimpleITK as sitk
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(folder))
    if not files:
        raise FileNotFoundError(f"No DICOM series in {folder}")
    reader.SetFileNames(files)
    img = sitk.DICOMOrient(reader.Execute(), "LPS")  # index increases toward L, P, S
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X): +z=S, +y=P, +x=L
    sx, sy, sz = img.GetSpacing()
    arr = arr[::-1, :, :]  # superior first; Y already anterior first; X already right first
    return np.ascontiguousarray(arr), (sz, sy, sx)


def load_mask(path):
    """Load a label map in the same orientation as load_volume; any label > 0 is bone."""
    vol, spacing = load_volume(path)
    return (vol > 0.5), spacing


def bone_mask_from_hu(ct, threshold=BONE_HU, min_component_voxels=500):
    """Rough bone segmentation for CTs without masks: threshold, clean, fill marrow."""
    m = ct > threshold
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = np.isin(lab, np.nonzero(sizes >= min_component_voxels)[0] + 1)
        m = keep
    m = ndimage.binary_closing(m, iterations=2)
    # fill the low-density medullary cavity slice-by-slice
    m = np.stack([ndimage.binary_fill_holes(s) for s in m])
    return m


def to_isotropic(vol, spacing, target_mm=1.0, order=1):
    zoom = [s / target_mm for s in spacing]
    return ndimage.zoom(vol, zoom, order=order)


def crop_cube(ct, mask, margin=10):
    """Crop to a cube around the bone with a margin; pad with air if needed."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        raise ValueError("Empty bone mask")
    lo, hi = idx.min(0) - margin, idx.max(0) + margin + 1
    centre = (lo + hi) // 2
    side = int((hi - lo).max())
    lo = centre - side // 2
    out_ct = np.full((side,) * 3, -1000.0, np.float32)
    out_m = np.zeros((side,) * 3, bool)
    src_lo = np.maximum(lo, 0)
    src_hi = np.minimum(lo + side, ct.shape)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    s = tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
    d = tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))
    out_ct[d] = ct[s]
    out_m[d] = mask[s]
    return out_ct, out_m


def resize_cube(vol, size, order=1):
    z = size / vol.shape[0]
    out = ndimage.zoom(vol.astype(np.float32), z, order=order)
    # zoom rounding can be off by one
    out = out[:size, :size, :size]
    pad = [(0, size - s) for s in out.shape]
    return np.pad(out, pad, mode="edge")


def prepare_case(ct_path, mask_path=None, size=128, hu_threshold=BONE_HU, return_bones=False):
    """CT file -> (ct cube [size^3] in HU, bone label cube [size^3] uint8).

    With return_bones=True also returns the per-bone label map on the same cube
    (0 = background, then the label values of the mask file, e.g. 1 femur,
    2 tibia, 3 fibula, 4 patella), or None when there is no mask file. It is used
    only for per-bone evaluation; the training target stays the union."""
    ct, spacing = load_volume(ct_path)
    labels = None
    if mask_path is not None:
        labels, _ = load_volume(mask_path)
        mask = labels > 0.5
    else:
        mask = None
    ct = to_isotropic(ct, spacing, order=1)
    if mask is not None:
        labels = to_isotropic(np.rint(labels).astype(np.float32), spacing, order=0)
        mask = labels > 0.5
    else:
        mask = bone_mask_from_hu(ct, hu_threshold)
    bones = None
    if labels is not None and return_bones:
        # crop with the same cube as the CT (crop_cube pads its first input with -1000)
        bones, _ = crop_cube(labels - 1000.0, mask)
        bones = np.rint(resize_cube(bones + 1000.0, size, order=0)).astype(np.uint8)
    ct, mask = crop_cube(ct, mask)
    ct = resize_cube(ct, size, order=1)
    mask = resize_cube(mask.astype(np.float32), size, order=1) > 0.5
    if return_bones:
        return ct.astype(np.float32), mask.astype(np.uint8), bones
    return ct.astype(np.float32), mask.astype(np.uint8)
