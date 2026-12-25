"""Merge per-bone segmentation files into one knee label map.

TotalSegmentator (and similar tools) write one file per structure, e.g.
  seg/femur_left.nii.gz  seg/femur_right.nii.gz  seg/tibia.nii.gz  seg/fibula.nii.gz  seg/patella.nii.gz
This writes a single mask: 1 femur, 2 tibia, 3 fibula, 4 patella (any > 0 = bone for training).

  python merge_masks.py --seg seg_case01 [seg_case01_extra ...] --out data/raw/masks/case01.nii.gz [--ct case01.nii.gz]
"""
import argparse
from pathlib import Path

from smartbone.ct import load_volume, save_volume
from smartbone.knee import merge_structures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg", type=Path, nargs="+", required=True, help="segmentation folder(s) of ONE scan")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ct", type=Path, help="optional: the CT, to check the masks belong to it")
    a = p.parse_args()
    ref = load_volume(a.ct)[0].shape if a.ct else None
    labels, spacing, counts = merge_structures(a.seg, ref)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_volume(a.out, labels, spacing)
    print(f"files used: {counts}")
    print(f"voxels: " + ", ".join(f"{n}={int((labels == v).sum())}" for n, v in
                                  [("femur", 1), ("tibia", 2), ("fibula", 3), ("patella", 4)]))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
