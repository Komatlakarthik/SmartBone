"""VSD label maps -> per-bone mask files in the layout crop_knees.py reads.

The VSD dataset stores all 63 lower-extremity bones in one label map per scan
(labelsTr/001.nii.gz). crop_knees.py expects one folder per scan, named like the CT,
holding one mask per knee bone (TotalSegmentator style). Left and right are merged
per bone; crop_knees.py separates the two knees itself.

  python convert_vsd_labels.py --vsd D:/SmartBoneData/vsd --out D:/SmartBoneData/seg
  -> D:/SmartBoneData/seg/001_0000/femur.nii.gz, tibia.nii.gz, fibula.nii.gz, patella.nii.gz
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

# VSD dataset.json label ids (left, right)
BONES = {"femur": (4, 5), "patella": (6, 7), "tibia": (8, 9), "fibula": (10, 11)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vsd", type=Path, default=Path("D:/SmartBoneData/vsd"))
    p.add_argument("--out", type=Path, default=Path("D:/SmartBoneData/seg"))
    a = p.parse_args()
    labels = sorted((a.vsd / "lower_extremity_ct" / "labelsTr").glob("*.nii.gz"))
    if not labels:
        raise SystemExit(f"no label maps in {a.vsd / 'lower_extremity_ct' / 'labelsTr'}")
    for i, f in enumerate(labels, 1):
        case = f.name[: -len(".nii.gz")]
        dst = a.out / f"{case}_0000"                      # CT file is imagesTr/<case>_0000.nii.gz
        if all((dst / f"{b}.nii.gz").exists() for b in BONES):
            print(f"[{i}/{len(labels)}] {case}: already converted")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        img = nib.load(str(f))
        lab = np.asarray(img.dataobj).astype(np.uint8)
        counts = []
        for bone, ids in BONES.items():
            m = np.isin(lab, ids).astype(np.uint8)
            out = nib.Nifti1Image(m, img.affine, img.header)
            out.set_data_dtype(np.uint8)
            nib.save(out, str(dst / f"{bone}.nii.gz"))
            counts.append(f"{bone} {int(m.sum()):,}")
        print(f"[{i}/{len(labels)}] {case}: " + ", ".join(counts), flush=True)


if __name__ == "__main__":
    main()
