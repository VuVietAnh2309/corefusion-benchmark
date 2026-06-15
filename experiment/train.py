"""
Training entry point for DetailFusionNet.

Usage:
    python experiment/train.py
    python experiment/train.py --epochs 50 --lr 5e-5 --ckpt path/to/resume.pth
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment.config import TRAIN, CKPT_DIR, LOG_DIR
from experiment.data.dataset import build_train_loader
from experiment.detail.network import build_net
from experiment.detail.loss import build_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=TRAIN["epochs"])
    p.add_argument("--lr",        type=float, default=TRAIN["lr"])
    p.add_argument("--batch",     type=int,   default=TRAIN["batch_size"])
    p.add_argument("--ckpt",      type=str,   default=None, help="Resume from checkpoint")
    p.add_argument("--name",      type=str,   default="detail_full",  help="Run name")
    p.add_argument("--variant",   type=str,   default="full",
                   choices=["full", "c2_sobel", "c3_sobel_mamba"],
                   help="Ablation variant (RQ3) — which detail modules to enable")
    p.add_argument("--device",    type=str,   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def save_ckpt(model, optimizer, epoch, loss, path):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "loss": loss,
    }, path)


def main():
    args  = parse_args()
    dev   = torch.device(args.device)
    cfg   = dict(TRAIN)
    cfg["batch_size"] = args.batch

    # ── Data ──────────────────────────────────────────────────────────────────
    loader = build_train_loader(cfg)
    print(f"Training on {len(loader.dataset)} pairs | batch={args.batch} | device={dev}")

    # ── Model & Loss ──────────────────────────────────────────────────────────
    from experiment.detail.network import VARIANTS
    flags = VARIANTS[args.variant]
    print(f"Variant: {args.variant} | modules: {flags}")
    model = build_net(**flags).to(dev)
    criterion = build_loss().to(dev)

    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    start_epoch = 1
    if args.ckpt and os.path.isfile(args.ckpt):
        state = torch.load(args.ckpt, map_location=dev)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        print(f"Resumed from epoch {state['epoch']} (loss={state['loss']:.4f})")

    # ── Tensorboard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=os.path.join(LOG_DIR, args.name))

    best_loss = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(loader, 1):
            # Real MLGF small-scale components from the dataset (same operator the
            # inference pipeline uses), shifted to [0,1] — the net head clamps to
            # [0,1] and inference unshifts the output back to ~0-centred detail.
            SS_A = (batch["SS_A"].to(dev) * 0.5 + 0.5).clamp(0, 1)
            SS_B = (batch["SS_B"].to(dev) * 0.5 + 0.5).clamp(0, 1)

            optimizer.zero_grad()
            SS_F = model(SS_A, SS_B)
            loss, components = criterion(SS_F, SS_A, SS_B)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

            if step % 20 == 0:
                print(f"  Epoch {epoch}/{args.epochs}  Step {step}/{len(loader)}  "
                      f"loss={loss.item():.4f}  "
                      f"grad={components['grad']:.3f}  ssim={components['ssim']:.3f}  "
                      f"freq={components['freq']:.3f}")

        scheduler.step()
        avg_loss = epoch_loss / len(loader)
        elapsed  = time.time() - t0

        print(f"Epoch {epoch:04d}  avg_loss={avg_loss:.4f}  time={elapsed:.1f}s  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        writer.add_scalar("loss/train", avg_loss, epoch)
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

        # Checkpoint
        if epoch % cfg["save_every"] == 0:
            path = os.path.join(CKPT_DIR, f"{args.name}_ep{epoch:04d}.pth")
            save_ckpt(model, optimizer, epoch, avg_loss, path)
            print(f"  Checkpoint saved → {path}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            path = os.path.join(CKPT_DIR, f"{args.name}_best.pth")
            save_ckpt(model, optimizer, epoch, avg_loss, path)

    writer.close()
    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Best checkpoint: {os.path.join(CKPT_DIR, args.name + '_best.pth')}")


if __name__ == "__main__":
    main()
