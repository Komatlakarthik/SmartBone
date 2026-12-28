"""Reconstruct one case from two X-rays (DICOM / PNG / JPG).

  python infer.py --ckpt runs/default/best.pt --ap knee_ap.png --lat knee_lat.png --out results/case1 [--show]

Writes: bone.ply (confidence-coloured mesh), bone_prob.nii.gz, uncertainty.nii.gz
(open both in 3D Slicer), view.html (rotatable), verdict.json.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from smartbone.config import Thresholds
from smartbone.model import load_checkpoint
from smartbone.pipeline import reconstruct
from smartbone.viz import plotly_figure, save_nifti, save_ply, show_pyvista


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--ap", required=True, help="frontal (AP) X-ray")
    ap.add_argument("--lat", required=True, help="lateral X-ray")
    ap.add_argument("--out", type=Path, default=Path("results/case"))
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--thresholds", type=Path)
    ap.add_argument("--show", action="store_true", help="open an interactive PyVista window")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.ckpt, device)
    th = Thresholds.load(args.thresholds or args.ckpt.parent / "thresholds.json")
    r = reconstruct(model, args.ap, args.lat, th, args.passes)

    args.out.mkdir(parents=True, exist_ok=True)
    save_ply(args.out / "bone.ply", r.verts, r.faces, r.vunc, th)
    save_nifti(args.out / "bone_prob.nii.gz", r.prob)
    save_nifti(args.out / "uncertainty.nii.gz", r.std)
    plotly_figure(r.verts, r.faces, r.vunc, th, r.verdict.message).write_html(args.out / "view.html")
    (args.out / "verdict.json").write_text(json.dumps({**asdict(r.verdict), "thresholds": asdict(th)}, indent=1))

    v = r.verdict
    print(f"Confidence score: {v.score:.1f}/100")
    print(f"Surface: green {100 * v.green:.1f}%  yellow {100 * v.yellow:.1f}%  red {100 * v.red:.1f}%")
    print(("OK  " if v.sufficient else "CT  ") + v.message)
    print(f"-> {args.out}")
    if args.show:
        show_pyvista(r.verts, r.faces, r.vunc, th)


if __name__ == "__main__":
    main()
