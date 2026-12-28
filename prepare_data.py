"""Build the training set: CT -> bone label cube + synthetic AP/lateral X-rays (DRRs).

Examples
  # smoke test without any downloads (synthetic knee phantoms)
  python prepare_data.py --source phantom --n-phantoms 60 --size 64

  # real CTs (NIfTI files or DICOM series folders); optional bone masks with the same file names
  python prepare_data.py --source ct --ct-dir data/raw/ct --mask-dir data/raw/masks --variants 8
"""
import argparse
import json
from pathlib import Path

import numpy as np

from smartbone.ct import prepare_case
from smartbone.drr import render, random_rotate_pair
from smartbone.phantom import knee_phantom
from smartbone.viz import save_png


def split_of(i, n, val_frac, test_frac):
    """Patient-level split: variants of one case never cross splits."""
    n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
    n_val = max(1, round(n * val_frac)) if val_frac > 0 else 0
    if i < n_test:
        return "test"
    if i < n_test + n_val:
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["phantom", "ct"], required=True)
    ap.add_argument("--ct-dir", type=Path)
    ap.add_argument("--mask-dir", type=Path, help="bone label maps with the same names as the CTs")
    ap.add_argument("--n-phantoms", type=int, default=60)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--variants", type=int, default=4, help="rotated/flipped copies per case (train only)")
    ap.add_argument("--max-rot", type=float, default=5.0, help="max positioning rotation, degrees")
    ap.add_argument("--drr", choices=["simple", "diffdrr"], default="simple")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.source == "phantom":
        cases = [f"phantom_{i:04d}" for i in range(args.n_phantoms)]
    else:
        if not args.ct_dir:
            ap.error("--ct-dir is required for --source ct")
        cases = sorted([p for p in args.ct_dir.iterdir() if p.name.endswith((".nii", ".nii.gz")) or p.is_dir()])
        if not cases:
            ap.error(f"no .nii/.nii.gz files or DICOM folders in {args.ct_dir}")
    rng.shuffle(cases)
    # Patient-level split: both knees of one scan (e.g. 013_0000_L / 013_0000_R) share a
    # patient id and always land in the same split, so test knees come from unseen people.
    pid = lambda c: c if isinstance(c, str) else c.name.split(".")[0].rsplit("_", 1)[0]  # noqa: E731
    patients = list(dict.fromkeys(pid(c) for c in cases))
    split_of_patient = {p: split_of(i, len(patients), args.val_frac, args.test_frac) for i, p in enumerate(patients)}

    for s in ("train", "val", "test"):
        (args.out / s).mkdir(parents=True, exist_ok=True)
    manifest = {"train": [], "val": [], "test": []}

    for i, case in enumerate(cases):
        split = split_of_patient[pid(case)]
        name = case if isinstance(case, str) else case.name.split(".")[0]
        bones = None
        try:
            if args.source == "phantom":
                ct, label = knee_phantom(args.size, rng)
            else:
                mask = args.mask_dir / case.name if args.mask_dir else None
                if mask is not None and not mask.exists():
                    print(f"  ! no mask for {case.name}, using HU threshold")
                    mask = None
                ct, label, bones = prepare_case(case, mask, args.size, return_bones=True)
        except Exception as e:  # keep going on one bad scan
            print(f"  ! skipped {name}: {e}")
            continue

        n_var = args.variants if split == "train" else 1
        for v in range(n_var):
            c, m = ct, label.astype(bool)
            if v > 0:  # v == 0 is always the un-augmented pose
                c, m = random_rotate_pair(c, m, args.max_rot, rng)
                if rng.random() < 0.5:  # mirror left/right (left vs right knee)
                    c, m = c[:, :, ::-1], m[:, :, ::-1]
            a, l = render(np.ascontiguousarray(c), args.drr)
            out = args.out / split / f"{name}_v{v}.npz"
            extra = {"bones": bones} if (v == 0 and bones is not None) else {}  # per-bone labels, unrotated pose only
            np.savez_compressed(out, ap=a.astype(np.float16), lat=l.astype(np.float16), label=m.astype(np.uint8), **extra)
            manifest[split].append(out.name)
            if i < 3 and v == 0:
                save_png(args.out / "preview" / f"{name}_ap.png", a)
                save_png(args.out / "preview" / f"{name}_lat.png", l)
        print(f"[{i + 1}/{len(cases)}] {name} -> {split} ({n_var} sample(s))")

    (args.out / "manifest.json").write_text(json.dumps(
        {"size": args.size, "drr": args.drr, "source": args.source, **manifest}, indent=1))
    print({k: len(v) for k, v in manifest.items()})


if __name__ == "__main__":
    main()
