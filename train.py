"""Train the bi-planar reconstruction network.

  python train.py --data data/processed --epochs 100 --batch 2
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from smartbone.config import ModelConfig
from smartbone.dataset import BiplanarDataset
from smartbone.model import BiplanarRecon, save_checkpoint


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3, 4))
    return (1 - (2 * inter + eps) / (p.sum(dim=(1, 2, 3, 4)) + y.sum(dim=(1, 2, 3, 4)) + eps)).mean()


def loss_fn(logits, y):
    return F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    dices, losses = [], []
    for a, l, y in loader:
        a, l, y = a.to(device), l.to(device), y.to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(a, l).float()
        losses.append(loss_fn(logits, y).item())
        pred = (logits > 0).float()
        inter = (pred * y).sum(dim=(1, 2, 3, 4))
        d = 2 * inter / (pred.sum(dim=(1, 2, 3, 4)) + y.sum(dim=(1, 2, 3, 4))).clamp_min(1)
        dices += d.tolist()
    return sum(losses) / len(losses), sum(dices) / len(dices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("runs/default"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--seed", type=int, help="seed weights, shuffling and augmentation (repeatable runs)")
    ap.add_argument("--views", choices=["both", "ap"], default="both", help="ablation: 'ap' drops the lateral view")
    ap.add_argument("--fusion", choices=["multiscale", "bottleneck"], default="multiscale",
                    help="ablation: 'bottleneck' back-projects the views only at the coarsest scale")
    args = ap.parse_args()
    gen = None
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        import numpy as np
        np.random.seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)

    size = json.loads((args.data / "manifest.json").read_text())["size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} size={size}^3")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = BiplanarDataset(args.data, "train", augment=True)
    val_ds = BiplanarDataset(args.data, "val")
    tl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0, generator=gen)
    vl = DataLoader(val_ds, args.batch, num_workers=args.workers)

    model = BiplanarRecon(ModelConfig(size=size, base=args.base, dropout=args.dropout,
                                      views=args.views, fusion=args.fusion)).to(device)
    (args.out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck.get("best", -1.0)

    log = open(args.out / "log.csv", "a", newline="")
    w = csv.writer(log)
    if start == 0:
        w.writerow(["epoch", "train_loss", "val_loss", "val_dice", "lr", "seconds"])
    for epoch in range(start, args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for a, l, y in tl:
            a, l, y = a.to(device), l.to(device), y.to(device)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(a, l)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        vloss, vdice = validate(model, vl, device)
        dt = time.time() - t0
        w.writerow([epoch, tot / len(tl), vloss, vdice, sched.get_last_lr()[0], round(dt, 1)])
        log.flush()
        print(f"epoch {epoch:3d}  train {tot / len(tl):.4f}  val {vloss:.4f}  val_dice {vdice:.4f}  ({dt:.0f}s)", flush=True)
        extra = {"opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch, "best": max(best, vdice)}
        save_checkpoint(args.out / "last.pt", model, extra)
        if vdice > best:
            best = vdice
            save_checkpoint(args.out / "best.pt", model, {"epoch": epoch, "val_dice": vdice})
    log.close()
    print(f"best val dice {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
