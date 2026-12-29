"""Evaluate a checkpoint: Dice / SSIM / PSNR + uncertainty calibration,
and (optionally) calibrate the green/yellow/red thresholds and the CT-recommendation limit.

  # calibrate thresholds on the validation split (writes runs/default/thresholds.json)
  python evaluate.py --ckpt runs/default/best.pt --split val --calibrate
  # final numbers on the held-out test split, using those thresholds
  python evaluate.py --ckpt runs/default/best.pt --split test

Two levels of calibration are reported:
  voxel level   - does MC-dropout std flag the wrongly classified voxels? (AUROC)
  surface level - does the colour of each mesh vertex match how far that vertex
                  really is from the true bone surface? (error rate per colour zone)
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from smartbone.config import Thresholds
from smartbone.dataset import list_samples
from smartbone.metrics import (auroc, average_precision, evaluate_case, per_bone_dice, uncertainty_error_bins,
                               vertex_surface_error)
from smartbone.model import load_checkpoint
from smartbone.uncertainty import mc_predict, verdict
from smartbone.viz import extract_mesh


# Graded stress test: every case is evaluated clean and under each corruption at each
# severity, so corruption type is not tied to which knee it hits. Training noise SD is
# at most 0.04 (smartbone/drr.py), so 0.05 is just outside it and 0.25 far outside.
GRADES = [("none", 0.0), ("occlude", 0.125), ("occlude", 0.25), ("occlude", 0.375),
          ("noise", 0.05), ("noise", 0.10), ("noise", 0.25)]
DEFAULT_SEVERITY = {"occlude": 0.25, "noise": 0.25}


def corrupt(ap, lat, kind, rng, severity=None):
    """Stress tests: inputs the model was not trained on. A clinically honest
    model should turn red / recommend CT here instead of guessing confidently.
    severity: occlude = fraction of lateral rows blanked; noise = Gaussian SD."""
    sev = DEFAULT_SEVERITY.get(kind) if severity is None else severity
    if kind == "occlude":   # a band of the lateral view is missing (collimation / overlap)
        lat = lat.copy()
        n = lat.shape[0]
        h = max(1, int(round(n * sev)))
        z0 = rng.integers(n // 4, max(n // 4 + 1, min(n // 2, n - h)))
        lat[z0:z0 + h] = lat.mean()
    elif kind == "noise":   # under-exposed films
        ap = np.clip(ap + rng.normal(0, sev, ap.shape), 0, 1).astype(np.float32)
        lat = np.clip(lat + rng.normal(0, sev, lat.shape), 0, 1).astype(np.float32)
    elif kind == "swap":    # views uploaded in the wrong slots
        ap, lat = lat, ap
    return ap, lat


def calibrate_zone_thresholds(unc, err, th, yellow_err=0.2, red_err=0.5, min_n=50):
    """yellow / red = lowest vertex uncertainty at which the observed vertex error
    rate reaches yellow_err / red_err (quantile bins). If the error rate never
    reaches a target on this data, the physically motivated default is kept."""
    edges = np.unique(np.quantile(unc, np.linspace(0, 1, 41)))
    edges[-1] += 1e-6
    rows = [r for r in uncertainty_error_bins(unc, err, edges) if r[2] >= min_n]
    pick = lambda target: next((lo for lo, hi, n, e in rows if e >= target), None)  # noqa: E731
    y, r = pick(yellow_err), pick(red_err)
    notes = []
    if y is not None:
        th.yellow = float(y)
    else:
        notes.append(f"vertex error never reached {yellow_err:.0%}: kept yellow={th.yellow}")
    if r is not None:
        th.red = float(max(r, th.yellow + 1e-3))
    else:
        notes.append(f"vertex error never reached {red_err:.0%}: kept red={th.red}")
    th.red = max(th.red, th.yellow + 1e-3)
    return notes, rows


def calibrate_area_limit(red_fracs, dices, min_dice):
    """Red-area limit that best separates cases with Dice < min_dice (which should
    get "recommend CT") from good cases, by balanced accuracy. None if the split
    has only good or only bad cases."""
    red_fracs, bad = np.asarray(red_fracs), np.asarray(dices) < min_dice
    if bad.all() or (~bad).all():
        return None, float("nan")
    best = (None, -1.0)
    u = np.unique(red_fracs)
    for t in (u[:-1] + u[1:]) / 2:  # midpoints: the limit lands in the gap, not on a case
        flag = red_fracs > t
        bacc = 0.5 * (flag[bad].mean() + (~flag[~bad]).mean())
        if bacc > best[1]:
            best = (float(t), float(bacc))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--thresholds", type=Path, help="default: thresholds.json next to the checkpoint")
    ap.add_argument("--calibrate", action="store_true", help="fit thresholds on this split and save them")
    ap.add_argument("--tol", type=float, default=2.0, help="vertex counts as wrong beyond this distance (voxels)")
    ap.add_argument("--corrupt", choices=["none", "occlude", "noise", "swap", "mixed", "graded"], default="none",
                    help="stress test; 'mixed' corrupts every other case; 'graded' runs every case clean and "
                         "under each corruption at three severities")
    ap.add_argument("--severity", type=float, help="occlude: fraction of rows; noise: SD (default 0.25)")
    ap.add_argument("--seed", type=int, default=0, help="seeds corruptions and MC-dropout sampling")
    ap.add_argument("--min-dice", type=float, default=0.85, help="Dice below which a case 'needs CT'")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.ckpt, device)
    th_path = args.thresholds or args.ckpt.parent / "thresholds.json"
    th = Thresholds() if args.calibrate else Thresholds.load(th_path)

    files = list_samples(args.data, args.split)
    if not files:
        raise SystemExit(f"no samples in {args.data / args.split}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    from scipy import ndimage
    per_case, vuncs, verrs, vstds = [], [], [], []
    n_case = 0
    for f in files:
        d = np.load(f)
        gt = d["label"].astype(bool)
        bones = d["bones"] if "bones" in d.files else None
        a0, l0 = d["ap"].astype(np.float32), d["lat"].astype(np.float32)
        if args.corrupt == "graded":
            runs = GRADES
        elif args.corrupt == "mixed":
            runs = [(["none", "occlude", "none", "noise", "none", "swap"][n_case % 6], None)]
        else:
            runs = [(args.corrupt, args.severity)]
        n_case += 1
        for kind, sev in runs:
            a, l = corrupt(a0, l0, kind, rng, sev)
            out = mc_predict(model, a, l, args.passes)
            m = evaluate_case(out["prob"], out["std"], gt, entropy=out["entropy"])
            verts, _, vunc = extract_mesh(out["prob"], out["std"])
            vdist = vertex_surface_error(verts, gt) if len(verts) else np.zeros(0)
            vstd = (ndimage.map_coordinates(out["std"].astype(np.float32), np.asarray(verts).T, order=1, mode="nearest")
                    if len(verts) else np.zeros(0))
            wrong = vdist > args.tol
            m["surface_err_mean"] = float(vdist.mean()) if len(vdist) else float("nan")
            m["surface_err_p95"] = float(np.percentile(vdist, 95)) if len(vdist) else float("nan")
            m["vertex_unc_err_auroc"] = auroc(vunc, wrong)
            m["vertex_ap_u"] = average_precision(vunc, wrong)
            m["vertex_auroc_std"] = auroc(vstd, wrong)
            m["vertex_ap_std"] = average_precision(vstd, wrong)
            m["vertex_error_rate"] = float(wrong.mean()) if len(wrong) else float("nan")
            m["mean_vertex_unc"] = float(vunc.mean()) if len(vunc) else float("nan")
            if bones is not None:
                m.update({f"dice_{k}": v for k, v in per_bone_dice(out["prob"] >= 0.5, bones).items()})
            vuncs.append(vunc)
            verrs.append(wrong)
            vstds.append(vstd)
            m["case"], m["corruption"] = f.stem, kind
            m["severity"] = (DEFAULT_SEVERITY.get(kind, 0.0) if sev is None else sev) if kind in ("occlude", "noise") else 0.0
            per_case.append(m)
            print(f"{f.stem:20s} {kind:8s} {m['severity']:<6g} dice {m['dice']:.3f}  "
                  f"surf.err {m['surface_err_mean']:.2f}vx  voxel AUROC std/ent/dist {m['unc_err_auroc']:.3f}/"
                  f"{m['voxel_auroc_entropy']:.3f}/{m['voxel_auroc_boundary']:.3f}  vertex AUROC u/std "
                  f"{m['vertex_unc_err_auroc']:.3f}/{m['vertex_auroc_std']:.3f}", flush=True)

    u_cat, e_cat, s_cat = np.concatenate(vuncs), np.concatenate(verrs), np.concatenate(vstds)
    report = {"split": args.split, "corruption": args.corrupt, "n_cases": len(files), "n_runs": len(per_case),
              "passes": args.passes, "tol_voxels": args.tol, "seed": args.seed}

    if args.calibrate:
        notes, _ = calibrate_zone_thresholds(u_cat, e_cat, th)
        reds = [verdict(v, th).red for v in vuncs]
        lim, bacc = calibrate_area_limit(reds, [m["dice"] for m in per_case], args.min_dice)
        if lim is not None:
            th.red_area_max = lim
        else:
            notes.append(f"no mix of good and bad (Dice<{args.min_dice}) cases: kept red_area_max={th.red_area_max}")
        th.save(th_path)
        report["calibration"] = {"thresholds": asdict(th), "area_limit_balanced_acc": bacc,
                                 "notes": notes, "saved_to": str(th_path)}
        print(f"\ncalibrated thresholds -> {th_path}: {th}")
        for n in notes:
            print("  note:", n)

    verdicts = [verdict(v, th) for v in vuncs]
    for m, v in zip(per_case, verdicts):
        m.update(score=v.score, red_area=v.red, sufficient=v.sufficient)

    keys = [k for k, v in per_case[0].items() if isinstance(v, float) and k not in ("severity", "score", "red_area")]
    keys += [k for m in per_case for k in m if k.startswith("dice_") and k not in keys]
    vals = lambda k: np.array([m.get(k, np.nan) for m in per_case], float)  # noqa: E731
    report["mean"] = {k: float(np.nanmean(vals(k))) for k in keys}
    # sample SD (ddof=1) over cases; population SD kept for comparison with older reports
    report["std"] = {k: float(np.nanstd(vals(k), ddof=1)) if np.isfinite(vals(k)).sum() > 1 else float("nan") for k in keys}
    report["std_population"] = {k: float(np.nanstd(vals(k))) for k in keys}
    report["pooled_vertices"] = {"n": int(len(e_cat)), "error_rate": float(e_cat.mean()),
                                 "auroc_u": auroc(u_cat, e_cat), "ap_u": average_precision(u_cat, e_cat),
                                 "auroc_std": auroc(s_cat, e_cat), "ap_std": average_precision(s_cat, e_cat)}
    if len({(m["corruption"], m["severity"]) for m in per_case}) > 1:
        groups = {}
        for m in per_case:
            groups.setdefault(f"{m['corruption']}@{m['severity']:g}", []).append(m)
        report["by_condition"] = {g: {k: float(np.nanmean([m.get(k, np.nan) for m in ms])) for k in
                                      ["dice", "surface_err_p95", "red_area", "score", "unc_err_auroc", "vertex_error_rate"]}
                                  | {"n": len(ms), "n_recommend_ct": int(sum(not m["sufficient"] for m in ms))}
                                  for g, ms in groups.items()}
    edges = np.array([0, th.yellow, th.red, np.inf])
    report["vertex_error_rate_by_zone"] = {
        name: {"vertices": n, f"share_off_by_more_than_{args.tol:g}vx": e}
        for name, (_, _, n, e) in zip(["green", "yellow", "red"], uncertainty_error_bins(u_cat, e_cat, edges))}
    ok = [m["dice"] for m in per_case if m["sufficient"]]
    flagged = [m["dice"] for m in per_case if not m["sufficient"]]
    report["verdict"] = {
        "n_sufficient": len(ok), "n_recommend_ct": len(flagged),
        "mean_dice_sufficient": float(np.mean(ok)) if ok else None,
        "mean_dice_recommend_ct": float(np.mean(flagged)) if flagged else None,
    }
    # does the referral rule catch failed reconstructions (Dice < min_dice)?
    bad = np.array([m["dice"] < args.min_dice for m in per_case])
    flag = np.array([not m["sufficient"] for m in per_case])
    red = np.array([m["red_area"] for m in per_case])
    mu = np.array([m["mean_vertex_unc"] for m in per_case])
    report["referral"] = {
        "min_dice": args.min_dice, "n_failed": int(bad.sum()), "n_ok": int((~bad).sum()),
        "sensitivity": float(flag[bad].mean()) if bad.any() else None,
        "specificity": float((~flag[~bad]).mean()) if (~bad).any() else None,
        "auroc_red_area": auroc(red, bad), "auroc_mean_vertex_unc": auroc(mu, bad),
    }
    report["thresholds"] = asdict(th)
    report["cases"] = per_case

    for v, m in zip(verdicts, per_case):
        print(f"  {m['case']:20s} {m['corruption']:8s} {m['severity']:<6g} dice {m['dice']:.3f}  red {100 * v.red:5.1f}%  "
              f"{'sufficient' if v.sufficient else 'RECOMMEND CT'}")
    suffix = "" if args.corrupt == "none" else f"_{args.corrupt}"
    if args.severity is not None and args.corrupt in ("occlude", "noise"):
        suffix += f"{args.severity:g}"
    out_path = args.ckpt.parent / f"eval_{args.split}{suffix}.json"
    out_path.write_text(json.dumps(report, indent=1))
    print("\nmean:", {k: round(v, 4) for k, v in report["mean"].items()})
    print("vertex error rate by zone:", report["vertex_error_rate_by_zone"])
    print("verdict:", report["verdict"])
    print("referral:", report["referral"])
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
