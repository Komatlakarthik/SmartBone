"""Download the knee CT training data: VSD lower-extremity CTs with bone labels.

Dataset: BoneHub/vsd-lower-extremities-seg on Hugging Face (30 CTs, femur / tibia /
fibula / patella labelled for both legs). License CC BY-NC-SA 4.0: non-commercial
use with attribution. Only the CTs and label maps are fetched (~7.7 GB); meshes are skipped.

  python download_vsd.py --out D:/SmartBoneData/vsd

Safe to re-run: finished files are skipped, interrupted ones resume.
"""
import argparse
import time
from pathlib import Path

from huggingface_hub import snapshot_download


# The 12 smallest scans (24 knees, ~1.7 GB): fetched first so training can start early.
FIRST = ["013", "017", "026", "016", "030", "023", "027", "021", "014", "019", "024", "028"]


def fetch(out, patterns, what):
    for attempt in range(1, 31):  # the connection drops now and then: retry, resuming each time
        try:
            snapshot_download(repo_id="BoneHub/vsd-lower-extremities-seg", repo_type="dataset", local_dir=out,
                              allow_patterns=patterns, max_workers=3)
            print(f"done: {what}", flush=True)
            return
        except Exception as e:
            print(f"{what}: attempt {attempt} failed: {e}; retrying in 20 s", flush=True)
            time.sleep(20)
    raise SystemExit(f"{what}: download failed after 30 attempts")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("D:/SmartBoneData/vsd"))
    p.add_argument("--first-only", action="store_true", help="stop after the 12 smallest scans")
    a = p.parse_args()
    base = ["README.md", "lower_extremity_ct/dataset.json", "lower_extremity_ct/labelsTr/*", "metadata/*"]
    fetch(a.out, base + [f"lower_extremity_ct/imagesTr/{c}_0000.nii.gz" for c in FIRST],
          f"labels + first {len(FIRST)} CT scans")
    if not a.first_only:
        fetch(a.out, base + ["lower_extremity_ct/imagesTr/*"], "remaining CT scans")


if __name__ == "__main__":
    main()
