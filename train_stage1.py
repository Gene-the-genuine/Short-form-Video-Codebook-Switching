"""Stage 1 training: tex-VQVAE (Encoder + Decoder + Codebook) + Coarse-SR.

Usage:
    python train_stage1.py --config configs/stage1_config.yaml

Progress monitoring (during training):
    python monitor.py --log_dir runs
    tensorboard --logdir runs
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.dataset import (
    VideoSRDataset, VideoAwareSampler, load_frame_records, split_by_video,
)
from models.tex_vqvae import TexVQVAE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_entropy_weight(epoch, total_epochs, cfg):
    t = cfg["training"]
    ratio = epoch / total_epochs
    if ratio < 0.4:
        return t["entropy_loss_weight_init"]
    elif ratio < 0.8:
        return t["entropy_loss_weight_mid"]
    else:
        return t["entropy_loss_weight_final"]


def fmt_seconds(s):
    """Format seconds to human readable string."""
    if s < 60:
        return f"{s:.0f}s"
    elif s < 3600:
        return f"{s/60:.1f}m"
    else:
        return f"{s/3600:.1f}h"


def codebook_health_warning(metrics, codebook_size):
    """Return warning string if codebook health is poor."""
    warnings = []
    if metrics["utilization"] < 0.5:
        warnings.append(f"CRITICAL: utilization={metrics['utilization']:.0%} (<50%)")
    elif metrics["utilization"] < 0.8:
        warnings.append(f"WARNING:  utilization={metrics['utilization']:.0%} (<80%)")
    if metrics["dead_codes"] > codebook_size * 0.2:
        warnings.append(f"WARNING:  dead_codes={metrics['dead_codes']} (>{codebook_size*0.2:.0f})")
    if metrics["top10_dominance"] > 0.2:
        warnings.append(f"WARNING:  top10_dominance={metrics['top10_dominance']:.1%} (>20%)")
    return warnings


class TrainingState:
    """Tracks and persists training progress to a JSON file for external monitoring."""

    def __init__(self, path):
        self.path = path
        self.data = {
            "status": "initializing",
            "start_time": datetime.now().isoformat(),
            "epoch": 0,
            "total_epochs": 0,
            "global_step": 0,
            "total_iters_per_epoch": 0,
            "best_val_psnr": 0,
            "epoch_history": [],
            "current_losses": {},
            "codebook_metrics": {},
            "eta": "",
            "warnings": [],
        }

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2, default=str)
        os.replace(tmp, self.path)

    def update(self, **kwargs):
        self.data.update(kwargs)
        self.save()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(model, val_loader, device):
    model.eval()
    totals = {"recon": 0, "coarse": 0, "psnr": 0, "psnr_coarse": 0, "count": 0}
    sample_out = None

    with torch.no_grad():
        for i, (lr_prev, lr_curr, lr_next, hr_curr) in enumerate(val_loader):
            lr_prev = lr_prev.to(device)
            lr_curr = lr_curr.to(device)
            lr_next = lr_next.to(device)
            hr_curr = hr_curr.to(device)

            out = model(lr_prev, lr_curr, lr_next, hr_curr)
            totals["recon"] += out["recon_loss"].item()
            totals["coarse"] += out["coarse_loss"].item()

            mse_hat = nn.functional.mse_loss(out["x_hat"].clamp(0, 1), hr_curr)
            mse_coarse = nn.functional.mse_loss(out["x_coarse"].clamp(0, 1), hr_curr)
            totals["psnr"] += (-10 * torch.log10(mse_hat + 1e-8)).item()
            totals["psnr_coarse"] += (-10 * torch.log10(mse_coarse + 1e-8)).item()
            totals["count"] += 1

            if i == 0:
                sample_out = {
                    "lr": lr_curr[:4],
                    "coarse": out["x_coarse"][:4].clamp(0, 1),
                    "sr": out["x_hat"][:4].clamp(0, 1),
                    "hr": hr_curr[:4],
                    "metrics": out["metrics"],
                }

    n = totals["count"]
    model.train()
    return {
        "val/recon_loss": totals["recon"] / n,
        "val/coarse_loss": totals["coarse"] / n,
        "val/psnr": totals["psnr"] / n,
        "val/psnr_coarse": totals["psnr_coarse"] / n,
    }, sample_out


# ---------------------------------------------------------------------------
# K-means init
# ---------------------------------------------------------------------------

@torch.no_grad()
def kmeans_init(model, train_dataset, cfg, device):
    n_samples = min(cfg["training"]["kmeans_n_samples"], len(train_dataset))
    subset_indices = torch.randperm(len(train_dataset))[:n_samples]
    loader = DataLoader(
        torch.utils.data.Subset(train_dataset, subset_indices),
        batch_size=32, shuffle=False, num_workers=4, pin_memory=True,
    )

    print(f"K-means init: encoding {n_samples} samples...")
    z_flat_list = []
    model.eval()
    for _, _, _, hr_curr in tqdm(loader, desc="  Encoding", leave=False):
        hr_curr = hr_curr.to(device)
        z = model.encoder(hr_curr)
        z_low = model.quantize.proj_down(z)
        z_flat = z_low.permute(0, 2, 3, 1).reshape(-1, model.quantize.codebook_dim)
        z_flat = model.quantize._l2_normalize(z_flat, dim=-1)
        z_flat_list.append(z_flat.cpu())

    z_flat_all = torch.cat(z_flat_list, dim=0).numpy()
    model.quantize._kmeans_fit(z_flat_all)
    model.train()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_config.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_cfg = cfg["training"]
    codebook_size = cfg["model"]["codebook_size"]

    # --- Data ---
    print("Loading dataset...")
    records = load_frame_records(cfg["data"]["frame_list_csv"])
    train_recs, val_recs, _ = split_by_video(
        records, cfg["data"]["train_ratio"], cfg["data"]["val_ratio"],
    )
    print(f"  Train: {len(train_recs)} frames  Val: {len(val_recs)} frames")

    train_dataset = VideoSRDataset(
        train_recs, cfg["sr"]["hr_crop_size"], cfg["sr"]["scale_factor"], augment=True,
    )
    val_dataset = VideoSRDataset(
        val_recs, cfg["sr"]["hr_crop_size"], cfg["sr"]["scale_factor"], augment=False,
    )

    train_sampler = VideoAwareSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(
        train_dataset, batch_size=t_cfg["batch_size"], sampler=train_sampler,
        num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=t_cfg["batch_size"], shuffle=False,
        num_workers=4, pin_memory=True,
    )
    iters_per_epoch = len(train_loader)

    # --- Model ---
    print("Building model...")
    model = TexVQVAE(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}  Codebook: {codebook_size}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=t_cfg["lr"],
        betas=tuple(t_cfg["betas"]), weight_decay=t_cfg["weight_decay"],
    )
    scaler = GradScaler("cuda", enabled=t_cfg["amp"])

    # --- LR Scheduler ---
    scheduler = None
    if t_cfg.get("lr_scheduler") == "cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        lr_min = t_cfg.get("lr_min", 1e-6)
        scheduler = CosineAnnealingLR(optimizer, T_max=t_cfg["epochs"], eta_min=lr_min)

    # --- Resume ---
    start_epoch, global_step, best_val_psnr = 0, 0, 0.0
    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        if scheduler is not None and "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_val_psnr = ckpt.get("best_val_psnr", 0.0)

    # --- K-means init ---
    if t_cfg["kmeans_init"] and start_epoch == 0:
        kmeans_init(model, train_dataset, cfg, device)

    # --- Logging ---
    os.makedirs(t_cfg["log_dir"], exist_ok=True)
    os.makedirs(t_cfg["ckpt_dir"], exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(t_cfg["log_dir"])

    state_path = os.path.join(t_cfg["log_dir"], "training_state.json")
    state = TrainingState(state_path)
    state.update(
        status="training",
        total_epochs=t_cfg["epochs"],
        total_iters_per_epoch=iters_per_epoch,
        codebook_size=codebook_size,
        params=n_params,
        device=str(device),
    )

    # --- Print header ---
    total_iters = iters_per_epoch * t_cfg["epochs"]
    print(f"\n{'=' * 72}")
    print(f"  Stage 1 Training  |  {t_cfg['epochs']} epochs  |  "
          f"{iters_per_epoch} iter/epoch  |  {total_iters} total iters")
    print(f"  Codebook: K={codebook_size}, dim={cfg['model']['codebook_dim']}, "
          f"factorized L2-norm VQ")
    print(f"  Device: {device}  |  AMP: {t_cfg['amp']}  |  "
          f"Batch: {t_cfg['batch_size']}")
    print(f"  Monitor: {state_path}")
    print(f"  TensorBoard: tensorboard --logdir {t_cfg['log_dir']}")
    print(f"{'=' * 72}\n")

    # --- Training ---
    model.train()
    train_start_time = time.time()
    epoch_times = []

    for epoch in range(start_epoch, t_cfg["epochs"]):
        entropy_weight = get_entropy_weight(epoch, t_cfg["epochs"], cfg)
        epoch_start = time.time()

        # Accumulators
        loss_accum = {"recon": 0, "coarse": 0, "commit": 0, "entropy": 0, "total": 0}
        cb_accum = {"perplexity": 0, "utilization": 0, "top10_dominance": 0,
                    "dead_codes": 0, "entropy": 0}
        n_batches = 0
        n_replaced_total = 0

        pbar = tqdm(
            train_loader,
            desc=f"E{epoch+1:02d}/{t_cfg['epochs']}",
            bar_format="{l_bar}{bar:20}{r_bar}",
            leave=True,
        )

        for lr_prev, lr_curr, lr_next, hr_curr in pbar:
            lr_prev = lr_prev.to(device, non_blocking=True)
            lr_curr = lr_curr.to(device, non_blocking=True)
            lr_next = lr_next.to(device, non_blocking=True)
            hr_curr = hr_curr.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=t_cfg["amp"]):
                out = model(lr_prev, lr_curr, lr_next, hr_curr)
                total_loss = (
                    out["recon_loss"] + out["coarse_loss"]
                    + out["commit_loss"]
                    + entropy_weight * out["entropy_loss"]
                )

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Accumulate
            loss_accum["recon"] += out["recon_loss"].item()
            loss_accum["coarse"] += out["coarse_loss"].item()
            loss_accum["commit"] += out["commit_loss"].item()
            loss_accum["entropy"] += out["entropy_loss"].item()
            loss_accum["total"] += total_loss.item()
            for k in cb_accum:
                cb_accum[k] += out["metrics"][k]
            n_replaced_total += out["n_replaced"]
            n_batches += 1
            global_step += 1

            # Tqdm postfix
            m = out["metrics"]
            pbar.set_postfix_str(
                f"L={total_loss.item():.3f} "
                f"rec={out['recon_loss'].item():.3f} "
                f"crs={out['coarse_loss'].item():.3f} "
                f"pplx={m['perplexity']:.0f}/{codebook_size} "
                f"util={m['utilization']:.0%} "
                f"dead={m['dead_codes']}"
            )

            # TensorBoard periodic logging
            if global_step % t_cfg["log_interval"] == 0:
                writer.add_scalar("train/recon_loss", out["recon_loss"].item(), global_step)
                writer.add_scalar("train/coarse_loss", out["coarse_loss"].item(), global_step)
                writer.add_scalar("train/commit_loss", out["commit_loss"].item(), global_step)
                writer.add_scalar("train/entropy_loss", out["entropy_loss"].item(), global_step)
                writer.add_scalar("train/total_loss", total_loss.item(), global_step)
                writer.add_scalar("train/entropy_weight", entropy_weight, global_step)
                writer.add_scalar("codebook/perplexity", m["perplexity"], global_step)
                writer.add_scalar("codebook/utilization", m["utilization"], global_step)
                writer.add_scalar("codebook/top10_dominance", m["top10_dominance"], global_step)
                writer.add_scalar("codebook/dead_codes", m["dead_codes"], global_step)
                writer.add_scalar("codebook/entropy", m["entropy"], global_step)
                if out["n_replaced"] > 0:
                    writer.add_scalar("codebook/codes_replaced", out["n_replaced"], global_step)

        # Step LR scheduler
        if scheduler is not None:
            scheduler.step()
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        # --- Epoch summary ---
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_loss = {k: v / n_batches for k, v in loss_accum.items()}
        avg_cb = {k: v / n_batches for k, v in cb_accum.items()}

        # ETA
        elapsed = time.time() - train_start_time
        remaining_epochs = t_cfg["epochs"] - (epoch + 1)
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        eta_seconds = remaining_epochs * avg_epoch_time
        eta_str = fmt_seconds(eta_seconds)

        # Warnings
        warnings = codebook_health_warning(avg_cb, codebook_size)

        # Console epoch summary
        print(
            f"\n  {'─' * 68}\n"
            f"  Epoch {epoch+1}/{t_cfg['epochs']}  |  "
            f"time: {fmt_seconds(epoch_time)}  |  "
            f"elapsed: {fmt_seconds(elapsed)}  |  ETA: {eta_str}\n"
            f"  {'─' * 68}\n"
            f"  Loss   │ total={avg_loss['total']:.4f}  recon={avg_loss['recon']:.4f}  "
            f"coarse={avg_loss['coarse']:.4f}  commit={avg_loss['commit']:.4f}\n"
            f"  Codebook│ perplexity={avg_cb['perplexity']:.0f}/{codebook_size}  "
            f"util={avg_cb['utilization']:.1%}  "
            f"dead={avg_cb['dead_codes']:.0f}  "
            f"top10={avg_cb['top10_dominance']:.1%}  "
            f"ent_w={entropy_weight:.3f}"
        )
        if n_replaced_total > 0:
            print(f"  Replace │ {n_replaced_total} dead codes replaced this epoch")
        for w in warnings:
            print(f"  >>> {w}")

        # Validation
        val_metrics, sample_out = {}, None
        if (epoch + 1) % t_cfg["val_interval"] == 0:
            val_metrics, sample_out = validate(model, val_loader, device)
            for k, v in val_metrics.items():
                writer.add_scalar(k, v, global_step)

            is_best = val_metrics["val/psnr"] > best_val_psnr
            if is_best:
                best_val_psnr = val_metrics["val/psnr"]

            print(
                f"  Val    │ PSNR={val_metrics['val/psnr']:.2f}dB  "
                f"coarse_PSNR={val_metrics['val/psnr_coarse']:.2f}dB  "
                f"recon={val_metrics['val/recon_loss']:.4f}  "
                f"{'*** BEST ***' if is_best else ''}"
            )

            # Log sample images
            if sample_out is not None:
                from torchvision.utils import make_grid
                scale = cfg["sr"]["scale_factor"]
                lr_up = nn.functional.interpolate(
                    sample_out["lr"], scale_factor=scale,
                    mode="bicubic", align_corners=False,
                ).clamp(0, 1)
                grid = make_grid(
                    torch.cat([lr_up, sample_out["coarse"],
                               sample_out["sr"], sample_out["hr"]], dim=0),
                    nrow=4, padding=2,
                )
                writer.add_image("val/LR_Coarse_SR_HR", grid, global_step)

            # Codebook usage histogram
            if sample_out and "metrics" in sample_out:
                writer.add_scalar(
                    "val/codebook_utilization",
                    sample_out["metrics"]["utilization"], global_step,
                )

        print(f"  {'─' * 68}")

        # Update persistent state for monitor
        epoch_record = {
            "epoch": epoch + 1,
            "time": epoch_time,
            "losses": avg_loss,
            "codebook": {k: round(v, 4) for k, v in avg_cb.items()},
            "val": {k: round(v, 4) for k, v in val_metrics.items()} if val_metrics else None,
            "warnings": warnings,
        }
        state.data["epoch_history"].append(epoch_record)
        state.update(
            epoch=epoch + 1,
            global_step=global_step,
            best_val_psnr=round(best_val_psnr, 4),
            eta=eta_str,
            current_losses=avg_loss,
            codebook_metrics={k: round(v, 4) for k, v in avg_cb.items()},
            warnings=warnings,
        )

        # Save checkpoint
        if (epoch + 1) % t_cfg["save_interval"] == 0 or epoch + 1 == t_cfg["epochs"]:
            ckpt_path = os.path.join(
                t_cfg["ckpt_dir"], f"stage1_epoch{epoch+1:03d}.pt",
            )
            ckpt_data = {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_psnr": best_val_psnr,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
            }
            if scheduler is not None:
                ckpt_data["scheduler"] = scheduler.state_dict()
            torch.save(ckpt_data, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

        # Save best model
        if val_metrics and val_metrics.get("val/psnr", 0) >= best_val_psnr:
            best_path = os.path.join(t_cfg["ckpt_dir"], "best.pt")
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "best_val_psnr": best_val_psnr,
                "model": model.state_dict(),
                "config": cfg,
            }, best_path)

    # --- Done ---
    total_time = time.time() - train_start_time
    state.update(status="completed", total_time=fmt_seconds(total_time))
    writer.close()

    print(f"\n{'=' * 72}")
    print(f"  Training complete  |  Total: {fmt_seconds(total_time)}  |  "
          f"Best PSNR: {best_val_psnr:.2f}dB")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
