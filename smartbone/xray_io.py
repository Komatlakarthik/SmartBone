"""Load real X-rays (DICOM / PNG / JPG) into the model's input format."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from smartbone.drr import normalize_xray


def load_xray(path_or_array):
    """Returns a float32 2D array, bone bright."""
    if isinstance(path_or_array, np.ndarray):
        arr = path_or_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(-1)
        return arr
    path = Path(path_or_array)
    if path.suffix.lower() in {".dcm", ".dicom", ""}:
        import pydicom
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr  # MONOCHROME1 shows bone dark; invert to bone bright
        if arr.ndim == 3:
            arr = arr[0]
        return arr
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def trim_borders(img, max_px=3):
    """Remove thin, uniform, bright edge lines (white frames / border lines from
    screenshots and web images). The model reconstructs such a line as a flat bone
    plate with *false confidence*, so it must go before inference. Dark background
    is normal in X-rays and is kept, so the views stay geometrically aligned."""
    lo, hi = np.percentile(img, [1, 99])
    rng = max(hi - lo, 1e-6)
    med = np.median(img)
    bright = lambda line: line.std() < 0.08 * rng and line.mean() > med + 0.3 * rng  # noqa: E731
    t = b = l = r = 0
    while t < max_px and bright(img[t]): t += 1                      # noqa: E701
    while b < max_px and bright(img[-1 - b]): b += 1                 # noqa: E701
    while l < max_px and bright(img[:, l]): l += 1                   # noqa: E701
    while r < max_px and bright(img[:, -1 - r]): r += 1              # noqa: E701
    return img[t:img.shape[0] - b, l:img.shape[1] - r]


def preprocess_xray(img, size=128):
    """Trim border lines, pad to square (anatomy centred), resize, normalize to [0, 1]."""
    img = trim_borders(load_xray(img))
    h, w = img.shape
    side = max(h, w)
    fill = np.percentile(img, 1)
    sq = np.full((side, side), fill, np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = img
    out = ndimage.zoom(sq, size / side, order=1)[:size, :size]
    out = np.pad(out, [(0, size - out.shape[0]), (0, size - out.shape[1])], mode="edge")
    return normalize_xray(out)
