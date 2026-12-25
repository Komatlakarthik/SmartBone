"""Move knee crops that contain a metal implant out of the training data.

Knee replacements show up as large regions above ~2500 HU. The bone labels do not
cover the metal, so such knees would teach the model that bright metal is not bone
(or worse, distort the CT-recommendation calibration). Small bright specks such as
cables outside the leg stay in; real radiographs contain those too.

  python exclude_metal.py --raw D:/SmartBoneData/raw --out D:/SmartBoneData/excluded
"""
import argparse
import shutil
from pathlib import Path

from smartbone.ct import load_volume


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("D:/SmartBoneData/raw"))
    p.add_argument("--out", type=Path, default=Path("D:/SmartBoneData/excluded"))
    p.add_argument("--min-voxels", type=int, default=20000, help="metal voxels (> 2500 HU) that mark an implant")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in sorted((a.raw / "ct").glob("*.nii.gz")):
        vol, _ = load_volume(f)
        metal = int((vol > 2500).sum())
        if metal >= a.min_voxels:
            for sub in ("ct", "masks"):
                src = a.raw / sub / f.name
                if src.exists():
                    shutil.move(str(src), str(a.out / f"{sub}_{f.name}"))
            print(f"excluded {f.name}: metal implant ({metal:,} voxels > 2500 HU)")
    print("metal check done")


if __name__ == "__main__":
    main()
