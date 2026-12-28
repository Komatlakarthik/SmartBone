"""Clinical read-out: per-region confidence, input-quality checks, plain-language findings.

Everything here is derived from quantities the pipeline already computes; the text is
deliberately cautious, because the model is a research prototype.
"""
import numpy as np
from scipy import ndimage

from smartbone.uncertainty import GREEN, RED, YELLOW, classify
from smartbone.xray_io import load_xray, trim_borders

# Regions are bands along the long axis of the reconstructed bone (fractions of its height).
REGIONS = [
    ("femur", "Distal femur", 0.0, 0.35),
    ("joint", "Joint (condyles, plateau, patella)", 0.35, 0.65),
    ("tibia", "Proximal tibia / fibula", 0.65, 1.0),
]


def region_stats(verts, vunc, th, zlo, zhi):
    """Zone shares of the surface between two heights (fractions of the bone's height)."""
    if not len(verts):
        return None
    z = verts[:, 0]
    top, bot = z.min(), z.max()
    m = (z >= top + zlo * (bot - top)) & (z <= top + zhi * (bot - top))
    if not m.any():
        return None
    c = classify(vunc[m], th)
    return {"vertices": int(m.sum()), "green": float((c == GREEN).mean()), "yellow": float((c == YELLOW).mean()),
            "red": float((c == RED).mean()), "median_unc_vox": float(np.median(vunc[m]))}


def regions(verts, vunc, th):
    out = []
    for key, label, lo, hi in REGIONS:
        s = region_stats(verts, vunc, th, lo, hi)
        if s:
            s.update(key=key, label=label,
                     status="reliable" if s["red"] <= th.red_area_max else
                            "uncertain" if s["red"] <= 0.3 else "unreliable")
            out.append(s)
    return out


# ----------------------------------------------------------------- input quality
def _bone_mask(img):
    """Brightest structures (bone) in a [0,1] radiograph."""
    t = np.percentile(img, 85)
    return ndimage.binary_opening(img >= t, iterations=1)


def _axis_angle(mask):
    yy, xx = np.nonzero(mask)
    if len(yy) < 30:
        return None
    c = np.cov(np.stack([yy - yy.mean(), xx - xx.mean()]))
    w, v = np.linalg.eigh(c)
    vy, vx = v[:, -1]
    return np.degrees(np.arctan2(vx, vy)) % 180  # 0 deg = vertical


def _angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _symmetry(img):
    """Left-right mirror symmetry of the bone mask about its centre column (0..1).
    A frontal knee view is roughly symmetric; a lateral view is not."""
    img = ndimage.zoom(img, 128 / max(img.shape), order=1)
    m = _bone_mask(img).astype(np.float32)
    if m.sum() == 0:
        return 0.0
    cx = int(round((m * np.arange(m.shape[1])).sum() / m.sum()))
    w = min(cx, m.shape[1] - cx)
    if w < 4:
        return 0.0
    left, right = m[:, cx - w:cx], m[:, cx:cx + w][:, ::-1]
    return float((left * right).sum() / max(((left + right) / 2).sum(), 1.0))


def _row_profile(img):
    m = _bone_mask(img)
    prof = m.mean(1).astype(np.float32)
    return ndimage.gaussian_filter1d(prof, 2)


def input_quality(ap_path, lat_path, ap, lat):
    """Checks on the raw uploads (paths) and the preprocessed model inputs (ap, lat in [0,1]).
    Returns a list of {level: ok|warn|fail, title, detail}."""
    checks = []
    add = lambda level, title, detail: checks.append({"level": level, "title": title, "detail": detail})  # noqa: E731
    raws = {"frontal (AP)": load_xray(ap_path), "lateral": load_xray(lat_path)}
    from smartbone.drr import normalize_xray
    # original framing (border lines removed), normalized - NOT the padded square model input
    framed = {k: normalize_xray(trim_borders(v)) for k, v in raws.items()}

    # 1. resolution
    small = {k: v.shape for k, v in raws.items() if min(v.shape) < 256}
    if small:
        add("warn", "Low image resolution",
            "; ".join(f"{k} view is only {s[1]}x{s[0]} px" for k, s in small.items()) +
            ". Fine cortical detail may be lost; use the original radiograph if available.")
    else:
        add("ok", "Image resolution", "Both views have adequate resolution.")

    # 2. border lines removed by preprocessing
    trimmed = [k for k, v in raws.items() if trim_borders(v).shape != v.shape]
    if trimmed:
        add("warn", "Border line removed",
            f"A bright frame/border line was removed from the {' and '.join(trimmed)} view. "
            "Screenshots and web images often carry these; prefer the original DICOM.")

    # 3. exposure / contrast
    low = [k for k, v in raws.items() if np.ptp(np.percentile(v, [1, 99])) < 0.12 * max(float(v.max()), 1.0)]
    if low:
        add("warn", "Low contrast", f"The {' and '.join(low)} view has a narrow intensity range "
            "(under-/over-exposed or heavily compressed).")

    # 4. anatomy cut off: dense bone touching the left/right border around the joint
    #    (rows 25-85%); shafts leaving through the top/bottom or a corner are normal.
    cut = []
    for k, img in framed.items():
        h, w = img.shape
        band = max(2, w // 40)
        mid = img[int(0.25 * h):int(0.85 * h)] > 0.65
        for side, cols in (("left", mid[:, :band]), ("right", mid[:, -band:])):
            if cols.mean() > 0.04:
                cut.append(f"{side} edge of the {k} view")
    if cut:
        add("warn", "Anatomy may be cut off", "Bone reaches the " + " and ".join(cut) +
            " near the joint. The model needs the whole knee in both views.")
    else:
        add("ok", "Field of view", "The knee appears fully inside both images.")

    # 5. knee flexion in the lateral view (angle between femoral and tibial shaft axes)
    m = _bone_mask(lat)
    h = m.shape[0]
    a_up, a_lo = _axis_angle(m[: int(h * 0.4)]), _axis_angle(m[int(h * 0.6):])
    if a_up is not None and a_lo is not None:
        flex = _angle_diff(a_up, a_lo)
        if flex > 60:
            add("fail", f"Knee strongly flexed (~{flex:.0f}°) in lateral view",
                "The model was trained on extended knees; a strongly bent knee breaks the "
                "correspondence between the two views.")
        elif flex > 20:
            add("warn", f"Knee flexed (~{flex:.0f}°) in lateral view",
                "Flexion reduces reconstruction accuracy; an extended-knee lateral view is preferred.")
        else:
            add("ok", "Knee position", "Lateral view shows an extended knee.")

    # 6. views in the wrong slots (frontal is the more left-right symmetric of the two)
    s_ap, s_lat = _symmetry(framed["frontal (AP)"]), _symmetry(framed["lateral"])
    if s_lat > s_ap + 0.15:
        add("fail", "Views may be swapped",
            f"The image uploaded as lateral looks more like a frontal view (symmetry {s_lat:.2f} vs {s_ap:.2f}). "
            "Check that the frontal (AP) and lateral images are in the right slots.")

    # 7. vertical alignment of the two views (same anatomy at the same image rows)
    pa, pl = _row_profile(ap), _row_profile(lat)
    pa, pl = pa - pa.mean(), pl - pl.mean()
    n = len(pa)
    best, shift = -1.0, 0
    for s in range(-n // 4, n // 4 + 1):
        a = pa[max(0, s):n + min(0, s)]
        b = pl[max(0, -s):n - max(0, s)]
        den = np.linalg.norm(a) * np.linalg.norm(b)
        r = float(a @ b / den) if den > 0 else 0.0
        if r > best:
            best, shift = r, s
    pct = 100 * abs(shift) / n
    if pct > 8 or best < 0.3:
        add("warn", "Views may be misaligned",
            f"The anatomy in the two views appears shifted by ~{pct:.0f}% of the image height "
            f"(profile match {best:.2f}). Both views should be centred on the joint at the same scale.")
    else:
        add("ok", "View alignment", "Frontal and lateral views are vertically consistent.")
    return checks


# ----------------------------------------------------------------- findings text
def findings(v, regs, checks, th):
    """Plain-language summary, reasons and recommendation."""
    fails = [c for c in checks if c["level"] == "fail"]
    warns = [c for c in checks if c["level"] == "warn"]
    worst = max(regs, key=lambda r: r["red"]) if regs else None
    reasons = []
    if v.sufficient:
        headline = "Reconstruction sufficient for assessment"
        summary = (f"{100 * v.green:.0f}% of the reconstructed bone surface is high-confidence and only "
                   f"{100 * v.red:.1f}% is low-confidence (limit {100 * th.red_area_max:.0f}%).")
        recommendation = ("The 3D reconstruction may be used for initial assessment. Request a CT if the clinical "
                          "question concerns fine detail, or if findings are inconsistent with the radiographs.")
    else:
        headline = "Low confidence: CT recommended"
        summary = (f"{100 * v.red:.1f}% of the reconstructed bone surface is low-confidence, above the "
                   f"{100 * th.red_area_max:.0f}% limit.")
        where = f" Least reliable region: {worst['label'].lower()} ({100 * worst['red']:.0f}% low-confidence)." \
            if worst and worst["red"] > 0 else ""
        recommendation = ("Do not rely on this reconstruction. A CT scan is recommended to assess the 3D anatomy." + where)
    for r in regs:
        if r["status"] != "reliable":
            reasons.append(f"{r['label']}: {100 * r['red']:.0f}% of the surface is low-confidence "
                           f"(typical surface uncertainty ±{r['median_unc_vox']:.1f} voxels).")
    for c in fails + warns:
        reasons.append(f"{c['title']}: {c['detail']}")
    if not v.sufficient and not fails and not warns:
        reasons.append("No input problems were detected; the anatomy itself is ambiguous for the model "
                       "(e.g. overlapping structures).")
    return {"headline": headline, "summary": summary, "recommendation": recommendation, "reasons": reasons,
            "input_ok": not fails}
