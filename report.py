"""Detailed report for one X-ray pair: verdict, per-region confidence, MC-dropout
statistics, multi-view renders, slices, and a one-page summary image.

  python report.py --ap data/real/knee_ap.png --lat data/real/knee_lat.png --name knee
-> results/<name>/report.png, report.json, bone.ply, view.html
"""
import argparse
import json
import time 
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from smartbone.config import Thresholds
from smartbone.model import load_checkpoint
from smartbone.uncertainty import GREEN, RED, YELLOW, classify, mc_predict, verdict
from smartbone.analysis import REGIONS, region_stats
from smartbone.viz import COLORS, extract_mesh, plotly_figure, render_views, save_ply, slice_rgb
from smartbone.xray_io import preprocess_xray

def summary_image(name, ap, lat, views, slices, v, regions, stats, th, path):
    W, H = 1600, 1080
    img = Image.new("RGB", (W, H), (14, 14, 15))
    d = ImageDraw.Draw(img)
    try:
        f_b, f_m, f_s = (ImageFont.truetype("segoeuib.ttf", 30), ImageFont.truetype("segoeui.ttf", 18),
                         ImageFont.truetype("segoeui.ttf", 15))
    except OSError:
        f_b = f_m = f_s = ImageFont.load_default()
    col = (46, 160, 67) if v.sufficient else (215, 40, 40)
    d.text((30, 22), f"SMART BONE report: {name}", font=f_b, fill=(236, 236, 238))
    d.text((30, 62), "Research prototype trained on synthetic X-rays. Not a medical device.", font=f_s, fill=(140, 140, 147))
    # inputs
    for k, (lab, im) in enumerate([("AP input (model view)", ap), ("Lateral input (model view)", lat)]):
        x = 30 + k * 250
        img.paste(Image.fromarray((im * 255).astype(np.uint8)).resize((230, 230)).convert("RGB"), (x, 120))
        d.text((x, 356), lab, font=f_s, fill=(160, 160, 166))
    # verdict box
    d.rounded_rectangle((540, 110, 1570, 380), 14, fill=(26, 26, 28), outline=(47, 47, 50))
    d.ellipse((565, 135, 581, 151), fill=col)
    d.text((592, 124), "Reconstruction sufficient" if v.sufficient else "Low confidence: recommend CT scan",
           font=f_b, fill=col)
    d.text((565, 172), f"{v.score:.0f} / 100 confidence", font=f_b, fill=(236, 236, 238))
    x0, bw = 565, 980
    xs = x0
    for frac, c in [(v.green, COLORS[GREEN]), (v.yellow, COLORS[YELLOW]), (v.red, COLORS[RED])]:
        w = int(bw * frac)
        d.rectangle((xs, 222, xs + w, 236), fill=c)
        xs += w
    d.text((565, 244), f"surface: green {100 * v.green:.1f}%   yellow {100 * v.yellow:.1f}%   red {100 * v.red:.1f}%"
           f"   (CT if red > {100 * th.red_area_max:.0f}%)", font=f_m, fill=(200, 200, 205))
    yy = 278
    for rn, rs in regions.items():
        if rs:
            d.text((565, yy), f"{rn:40s}", font=f_s, fill=(160, 160, 166))
            d.text((900, yy), f"green {100 * rs['green']:5.1f}%   yellow {100 * rs['yellow']:5.1f}%   "
                   f"red {100 * rs['red']:5.1f}%   median ±{rs['median_unc_vox']:.2f} vx", font=f_s, fill=(220, 220, 224))
            yy += 24
    d.text((565, yy + 4), f"MC passes {stats['passes']} · {stats['seconds']}s · {stats['vertices']:,} vertices · "
           f"bone {stats['bone_voxels']:,} voxels · mean voxel std {stats['mean_std_bone']:.3f}", font=f_s, fill=(120, 120, 127))
    # renders
    for k, (vn, im) in enumerate(views.items()):
        x = 30 + k * 395
        img.paste(Image.fromarray(im[..., :3]).resize((380, 380)), (x, 410))
        d.text((x + 10, 418), vn, font=f_m, fill=(200, 200, 205))
    # slices
    for k, (sn, im) in enumerate(slices.items()):
        y = 410 + k * 130
        img.paste(Image.fromarray(im).resize((122, 122)), (1215, y))
        d.text((1347, y + 50), sn, font=f_s, fill=(160, 160, 166))
    d.text((30, 1010), "Colours: green = surface located to within ~1 voxel, yellow = moderate, red = could be off by "
           f"≥ {th.red:.2f} voxels. Slices: grey = bone, cyan = surface, yellow→red = MC-dropout disagreement.",
           font=f_s, fill=(120, 120, 127))
    img.save(path)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--ckpt", type=Path, default=Path("runs/phantom/best.pt"))
    ap_.add_argument("--ap", required=True)
    ap_.add_argument("--lat", required=True)
    ap_.add_argument("--name", required=True)
    ap_.add_argument("--passes", type=int, default=30)
    a = ap_.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(a.ckpt, device)
    th = Thresholds.load(a.ckpt.parent / "thresholds.json")
    n = model.cfg.size
    ap, lat = preprocess_xray(a.ap, n), preprocess_xray(a.lat, n)
    t = time.perf_counter()
    out = mc_predict(model, ap, lat, a.passes)
    secs = round(time.perf_counter() - t, 2)
    verts, faces, vunc = extract_mesh(out["prob"], out["std"])
    v = verdict(vunc, th)
    regions = {label: region_stats(verts, vunc, th, lo, hi) for _, label, lo, hi in REGIONS}
    bone = out["prob"] >= 0.5
    from scipy import ndimage
    lab, ncomp = ndimage.label(bone)
    sizes = np.sort(ndimage.sum(bone, lab, range(1, ncomp + 1)))[::-1] if ncomp else np.array([])
    stats = {"passes": a.passes, "seconds": secs, "vertices": int(len(verts)), "bone_voxels": int(bone.sum()),
             "mean_std_bone": float(out["std"][bone].mean()) if bone.any() else 0.0,
             "connected_pieces": int(ncomp), "largest_piece_share": float(sizes[0] / sizes.sum()) if ncomp else 0.0,
             "small_fragments_lt_1pct": int((sizes < 0.01 * sizes.sum()).sum()) if ncomp else 0}
    zc = int(np.median(verts[:, 0])) if len(verts) else n // 2
    slices = {"coronal": slice_rgb(out["prob"], out["std"], "Coronal (front)", n // 2),
              "sagittal": slice_rgb(out["prob"], out["std"], "Sagittal (side)", n // 2),
              f"axial z={zc}": slice_rgb(out["prob"], out["std"], "Axial (top)", zc)}

    od = Path("results") / a.name
    od.mkdir(parents=True, exist_ok=True)
    views = render_views(verts, faces, vunc, th) if len(verts) else {}
    summary_image(a.name, ap, lat, views, slices, v, regions, stats, th, od / "report.png")
    save_ply(od / "bone.ply", verts, faces, vunc, th)
    plotly_figure(verts, faces, vunc, th, v.message).write_html(od / "view.html")
    rep = {"case": a.name, "inputs": {"ap": a.ap, "lat": a.lat}, "verdict": asdict(v), "regions": regions,
           "stats": stats, "thresholds": asdict(th)}
    (od / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
