"""Raw CTs -> one cropped CT + bone mask per knee, ready for prepare_data.py.

For every scan it: (optionally runs TotalSegmentator), merges the bone masks,
finds each knee joint, splits left/right, crops a fixed physical box around each
joint, removes the other leg, and writes a QC picture to check by eye.

Folder layout expected
  data/downloads/ct/case01.nii.gz          (or a DICOM folder data/downloads/ct/case01/)
  data/downloads/seg/case01/femur_left.nii.gz, tibia.nii.gz, ...   (TotalSegmentator output)

  python crop_knees.py --ct-dir data/downloads/ct --seg-dir data/downloads/seg --out data/raw
  python crop_knees.py --ct-dir data/downloads/ct --run-totalseg --out data/raw    # segment automatically

Output
  data/raw/ct/case01_R.nii.gz     data/raw/masks/case01_R.nii.gz     data/raw/qc/case01_R.png
  data/raw/ct/case01_L.nii.gz     data/raw/masks/case01_L.nii.gz     data/raw/qc/case01_L.png
then: python prepare_data.py --source ct --ct-dir data/raw/ct --mask-dir data/raw/masks ...
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


from smartbone.ct import load_volume, save_volume
from smartbone.knee import crop_knee, find_knees, merge_structures, qc_image


def case_name(p):
    n = p.name
    for ext in (".nii.gz", ".nii"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return n


def run_totalseg(ct_path, seg_dir, fast):
    exe = shutil.which("TotalSegmentator") or str(Path(sys.executable).parent / "TotalSegmentator")
    base = [exe, "-i", str(ct_path), "-o", str(seg_dir)] + (["--fast"] if fast else [])
    jobs = [("femurs", base + ["--task", "total", "--roi_subset", "femur_left", "femur_right"]),
            ("tibia/fibula/patella", base + ["--task", "appendicular_bones"])]
    for what, cmd in jobs:
        print(f"    TotalSegmentator: {what}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            print(f"    ! TotalSegmentator ({what}) failed: {' | '.join(tail)}")
            if what != "femurs":
                print("      (appendicular_bones may need a free academic licence; continuing with femur "
                      "labels + HU bone detection)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ct-dir", type=Path, required=True)
    p.add_argument("--seg-dir", type=Path, help="one sub-folder of masks per scan, named like the scan")
    p.add_argument("--run-totalseg", action="store_true", help="segment scans that have no masks yet")
    p.add_argument("--fast", action="store_true", help="TotalSegmentator --fast (3 mm, quicker, rougher)")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--half-height", type=float, default=100.0, help="mm above and below the joint")
    p.add_argument("--half-width", type=float, default=75.0, help="mm around the leg axis")
    p.add_argument("--no-hu-fill", action="store_true", help="mask = segmentation labels only")
    a = p.parse_args()

    seg_root = a.seg_dir or (a.ct_dir.parent / "seg")
    scans = sorted(q for q in a.ct_dir.iterdir() if q.name.endswith((".nii", ".nii.gz")) or q.is_dir())
    if not scans:
        p.error(f"no .nii/.nii.gz files or DICOM folders in {a.ct_dir}")
    for sub in ("ct", "masks", "qc"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, scan in enumerate(scans, 1):
        name = case_name(scan)
        print(f"[{i}/{len(scans)}] {name}")
        seg = seg_root / name
        if not seg.exists() or not any(seg.glob("*.nii*")):
            if a.run_totalseg:
                seg.mkdir(parents=True, exist_ok=True)
                run_totalseg(scan, seg, a.fast)
            else:
                print(f"    ! no masks in {seg} (use --run-totalseg) - skipped")
                rows.append({"scan": name, "status": "no masks"})
                continue
        try:
            ct, spacing = load_volume(scan)
            labels, _, counts = merge_structures([seg], ct.shape)
        except Exception as e:
            print(f"    ! {e} - skipped")
            rows.append({"scan": name, "status": f"error: {e}"})
            continue
        knees = find_knees(labels, spacing)
        if not knees:
            print("    ! no femur found near a knee - skipped (is the knee inside the scan?)")
            rows.append({"scan": name, "status": "no knee"})
            continue
        for k in knees:
            others = [o for o in knees if o is not k]
            c, m = crop_knee(ct, labels, spacing, k, others, a.half_height, a.half_width, not a.no_hu_fill)
            out = f"{name}_{k.side}"
            save_volume(a.out / "ct" / f"{out}.nii.gz", c, spacing)
            save_volume(a.out / "masks" / f"{out}.nii.gz", m, spacing)
            qc_image(c, m, a.out / "qc" / f"{out}.png", out, spacing)
            share = {n: float((m == v).mean() * 100) for n, v in [("femur", 1), ("tibia", 2), ("hu_only", 5)]}
            warn = "" if k.has_tibia else "  (no tibia label: joint estimated just below the femur)"
            print(f"    knee {k.side}: joint at voxel {k.joint}, crop {c.shape}{warn}")
            rows.append({"scan": name, "status": "ok", "knee": out, "joint_zyx": k.joint, "has_tibia": k.has_tibia,
                         "crop_shape": c.shape, "femur_pct": round(share["femur"], 2),
                         "tibia_pct": round(share["tibia"], 2), "hu_only_pct": round(share["hu_only"], 2),
                         "files": counts})
    with open(a.out / "crop_log.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "scan", k != "status", k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{ok} knee(s) written to {a.out}/ct and {a.out}/masks. Check the pictures in {a.out}/qc before training.")
    print(f"next: python prepare_data.py --source ct --ct-dir {a.out}/ct --mask-dir {a.out}/masks --variants 8 --drr diffdrr")


if __name__ == "__main__":
    main()
