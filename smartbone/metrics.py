"""Volumetric metrics (Dice, SSIM, PSNR) and uncertainty calibration."""
import numpy as np
import torch
import torch.nn.functional as F


def dice(pred_bin, gt_bin):
    p, g = np.asarray(pred_bin, bool), np.asarray(gt_bin, bool)
    denom = p.sum() + g.sum()
    return 1.0 if denom == 0 else float(2 * (p & g).sum() / denom)


def psnr(pred, gt, data_range=1.0):
    mse = float(np.mean((np.asarray(pred, np.float32) - np.asarray(gt, np.float32)) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))


def ssim3d(pred, gt, data_range=1.0, win=7, sigma=1.5):
    """Gaussian-window 3D SSIM (Wang et al. 2004 constants)."""
    x = torch.as_tensor(np.asarray(pred, np.float32))[None, None]
    y = torch.as_tensor(np.asarray(gt, np.float32))[None, None]
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None, None] * g[None, :, None] * g[None, None, :])[None, None]
    f = lambda t: F.conv3d(t, k)  # noqa: E731  valid convolution
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def ece(prob, gt, n_bins=10):
    """Expected calibration error of voxel probabilities."""
    p, g = np.asarray(prob).ravel(), np.asarray(gt).ravel().astype(np.float32)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - g[m].mean())
    return float(total)


def auroc(score, label):
    """AUROC via the rank-sum formula (no sklearn needed)."""
    score, label = np.asarray(score).ravel(), np.asarray(label).ravel().astype(bool)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            ranks[order[st:st + c]] = st + (c + 1) / 2
    return float((ranks[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def average_precision(score, label):
    """Area under the precision-recall curve (step-wise average precision), for rare
    positives where AUROC can look good while precision is poor. nan if no positives."""
    score, label = np.asarray(score, np.float64).ravel(), np.asarray(label).ravel().astype(bool)
    npos = label.sum()
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], label[order]
    tp = np.cumsum(y)
    # evaluate only at the last element of each run of tied scores
    last = np.r_[s[1:] != s[:-1], True]
    tp_at, k_at = tp[last], np.flatnonzero(last) + 1
    precision, recall = tp_at / k_at, tp_at / npos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def boundary_distance(pred):
    """Distance (voxels) of every voxel to the boundary of a binary prediction."""
    from scipy import ndimage
    pred = np.asarray(pred, bool)
    return ndimage.distance_transform_edt(pred) + ndimage.distance_transform_edt(~pred)


def per_bone_dice(pred, bones, labels=None):
    """Dice per bone when the prediction is one union label: each predicted voxel is
    assigned to the nearest ground-truth bone, then compared with that bone's label.
    labels: {name: value}; default femur 1, tibia 2, fibula 3, patella 4."""
    from scipy import ndimage
    labels = labels or {"femur": 1, "tibia": 2, "fibula": 3, "patella": 4}
    bones = np.asarray(bones)
    if not (bones > 0).any():
        return {k: float("nan") for k in labels}
    idx = ndimage.distance_transform_edt(bones == 0, return_distances=False, return_indices=True)
    nearest = bones[tuple(idx)]
    pred = np.asarray(pred, bool)
    out = {}
    for name, v in labels.items():
        g = bones == v
        out[name] = dice(pred & (nearest == v), g) if g.any() else float("nan")
    return out


def uncertainty_error_bins(unc, err, edges):
    """Error rate per uncertainty bin -> list of (lo, hi, n, error_rate)."""
    unc, err = np.asarray(unc).ravel(), np.asarray(err).ravel()
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (unc >= lo) & (unc < hi)
        rows.append((float(lo), float(hi), int(m.sum()), float(err[m].mean()) if m.any() else float("nan")))
    return rows


def evaluate_case(prob, std, gt, band=None, entropy=None):
    """All metrics for one case.

    Calibration is measured on the voxels that matter (the region near either
    the prediction or the ground truth, dilated by 3 voxels), so empty air does
    not dominate; ECE and the voxel AUROCs therefore depend on that band.
    Baselines for the MC-dropout std: predictive entropy of the mean probability
    and (negated) distance to the predicted surface, which needs no sampling.
    """
    gt = np.asarray(gt).astype(bool)
    pred = prob >= 0.5
    err = pred != gt
    if band is None:
        from scipy import ndimage
        band = ndimage.binary_dilation(pred | gt, iterations=3)
    if entropy is None:
        p = np.clip(prob, 1e-6, 1 - 1e-6)
        entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    near = -boundary_distance(pred)
    e = err[band]
    # SSIM / PSNR are computed on the reconstructed (binary) bone volume, which is
    # the system's output; ECE below covers the probabilities themselves.
    return {
        "dice": dice(pred, gt),
        "ssim": ssim3d(pred.astype(np.float32), gt.astype(np.float32)),
        "psnr": psnr(pred.astype(np.float32), gt.astype(np.float32)),
        "ece": ece(prob[band], gt[band]),
        "unc_err_auroc": auroc(std[band], e),
        "unc_err_spearman": _spearman(std[band], e),
        "voxel_ap_std": average_precision(std[band], e),
        "voxel_auroc_entropy": auroc(entropy[band], e),
        "voxel_ap_entropy": average_precision(entropy[band], e),
        "voxel_auroc_boundary": auroc(near[band], e),
        "voxel_ap_boundary": average_precision(near[band], e),
        "voxel_error_rate": float(e.mean()),
    }


def vertex_surface_error(verts, gt):
    """Distance (voxels) from each predicted mesh vertex to the true bone surface,
    via a signed distance field of the ground truth interpolated at the vertices."""
    from scipy import ndimage
    gt = np.asarray(gt, bool)
    sdf = ndimage.distance_transform_edt(~gt) - ndimage.distance_transform_edt(gt)
    sdf = sdf + np.where(gt, 0.5, -0.5)  # put the zero level halfway between voxels
    return np.abs(ndimage.map_coordinates(sdf.astype(np.float32), np.asarray(verts).T, order=1, mode="nearest"))


def _spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(np.asarray(a).ravel(), np.asarray(b).ravel()).statistic
    return float(r)
