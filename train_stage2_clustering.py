"""Stage 2 training v2: Texture-Aware Image Clustering with anti-collapse losses.

Three-pronged fix for Uniform Assignment Collapse:
  1. IDF code weighting: amplify rare texture codes, suppress common ones
  2. Augmentation consistency: two views of same image → same cluster (KL div)
  3. Video contrastive: same-video frames → similar codebook profiles (InfoNCE)

Loss:
  L_total = L_sharpness + λ_util * L_utilization
          + λ_aug  * L_consistency
          + λ_vid  * L_contrastive

Usage:
    python train_stage2_clustering.py --config configs/stage2_clustering.yaml

Progress monitoring:
    tensorboard --logdir runs_stage2_clustering
"""

import argparse
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.dataset import (
    PreCachedHRDataset, load_frame_records, split_by_video,
)
from models.moe_sr import TextureAwareImageClustering


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_seconds(s):
    if s < 60:
        return f"{s:.0f}s"
    elif s < 3600:
        return f"{s/60:.1f}m"
    else:
        return f"{s/3600:.1f}h"


def get_tau(epoch, total_epochs, tau_max, tau_min, schedule="cosine"):
    """Temperature annealing schedule."""
    if schedule == "cosine":
        ratio = epoch / max(total_epochs - 1, 1)
        return tau_min + 0.5 * (tau_max - tau_min) * (1 + math.cos(math.pi * ratio))
    elif schedule == "linear":
        ratio = epoch / max(total_epochs - 1, 1)
        return tau_max - (tau_max - tau_min) * ratio
    else:
        return tau_max


class TrainingState:
    """Persistent JSON state for external monitoring."""

    def __init__(self, path):
        self.path = path
        self.data = {
            "status": "initializing",
            "start_time": datetime.now().isoformat(),
            "epoch": 0,
            "total_epochs": 0,
            "global_step": 0,
            "best_val_sharpness": float("inf"),
            "epoch_history": [],
            "current_tau": 0,
            "current_losses": {},
            "cluster_metrics": {},
            "eta": "",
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
# Contrastive losses
# ---------------------------------------------------------------------------

def augmentation_consistency_loss(assign1, assign2):
    """Symmetric KL divergence between two views' cluster assignments.

    Two augmented views of the same image should produce the same cluster.
    Uses mean of KL(p1||p2) and KL(p2||p1) for stability.

    Args:
        assign1, assign2: (B, K) cluster assignment probabilities
    Returns:
        scalar loss
    """
    with torch.amp.autocast('cuda', enabled=False):
        p1 = assign1.float()
        p2 = assign2.float()
        log_p1 = torch.log(p1 + 1e-8)
        log_p2 = torch.log(p2 + 1e-8)
        kl_12 = F.kl_div(log_p2, p1, reduction='batchmean')
        kl_21 = F.kl_div(log_p1, p2, reduction='batchmean')
        return (kl_12 + kl_21) * 0.5


def video_contrastive_loss(profiles, video_ids, temperature=0.1):
    """InfoNCE loss on codebook profiles grouped by video ID.

    Frames from the same video should have similar codebook profiles.
    Uses cosine similarity with temperature scaling.

    Args:
        profiles: (B, n_codes, D) codebook profiles
        video_ids: (B,) integer video IDs
        temperature: InfoNCE temperature
    Returns:
        scalar loss (0 if no positive pairs exist in batch)
    """
    B = profiles.size(0)
    if B < 2:
        return profiles.new_tensor(0.0)

    with torch.amp.autocast('cuda', enabled=False):
        img_feat = profiles.float().mean(dim=1)  # (B, D)
        img_feat = F.normalize(img_feat, dim=-1)

        # Cosine similarity matrix
        sim = img_feat @ img_feat.T  # (B, B)
        sim = sim / temperature

        # Positive mask: same video, different sample
        vid_ids = video_ids.unsqueeze(0)  # (1, B)
        pos_mask = (vid_ids == vid_ids.T).float()  # (B, B)
        pos_mask.fill_diagonal_(0)  # exclude self

        # Check if any positive pairs exist
        if pos_mask.sum() == 0:
            return profiles.new_tensor(0.0)

        # InfoNCE: for each anchor, log-softmax over all others, weight by pos_mask
        self_mask = torch.eye(B, device=profiles.device, dtype=torch.bool)
        sim = sim.masked_fill(self_mask, -1e9)

        log_softmax = F.log_softmax(sim, dim=-1)  # (B, B)

        # Average log-prob of positive pairs
        loss = -(log_softmax * pos_mask).sum() / pos_mask.sum()
        return loss


# ---------------------------------------------------------------------------
# Cluster health metrics
# ---------------------------------------------------------------------------

def cluster_metrics(cluster_assign):
    """Compute cluster health statistics from (B, K) soft assignments."""
    avg = cluster_assign.mean(dim=0)
    K = avg.size(0)

    n_active = (avg > 1.0 / K).sum().item()
    balance_std = avg.std().item()

    ent = -(cluster_assign * torch.log(cluster_assign + 1e-8)).sum(-1)
    avg_entropy = ent.mean().item()
    max_prob = cluster_assign.max(dim=-1).values.mean().item()

    dominant_cluster = avg.argmax().item()
    dominant_share = avg.max().item()

    return {
        "n_active": n_active,
        "balance_std": balance_std,
        "avg_entropy": avg_entropy,
        "max_prob": max_prob,
        "dominant_cluster": dominant_cluster,
        "dominant_share": dominant_share,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model, val_loader, codebook, tau, device, code_weights=None):
    model.eval()
    all_assigns = []
    loss_accum = {"sharpness": 0, "utilization": 0, "total": 0}
    n_batches = 0

    for batch in val_loader:
        # Val dataset uses two_views=False → returns single tensor
        hr_curr = batch.to(device)
        out = model(hr_curr, codebook, tau=tau, code_weights=code_weights)
        losses = model.compute_loss(out["cluster_assign"])

        loss_accum["sharpness"] += losses["L_sharpness"].item()
        loss_accum["utilization"] += losses["L_utilization"].item()
        loss_accum["total"] += (losses["L_sharpness"] + losses["L_utilization"]).item()
        all_assigns.append(out["cluster_assign"].cpu())
        n_batches += 1

    avg_loss = {k: v / n_batches for k, v in loss_accum.items()}
    all_assigns = torch.cat(all_assigns, dim=0)
    metrics = cluster_metrics(all_assigns)

    model.train()
    return avg_loss, metrics, all_assigns


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2_clustering.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]["clustering"]
    epochs = t_cfg["epochs"]

    # --- Data ---
    print("Loading dataset...")
    records = load_frame_records(cfg["data"]["frame_list_csv"])
    train_recs, val_recs, _ = split_by_video(
        records, cfg["data"]["train_ratio"], cfg["data"]["val_ratio"],
    )
    print(f"  Train: {len(train_recs)} frames  Val: {len(val_recs)} frames")

    cache_dir = t_cfg.get("cache_dir", t_cfg["ckpt_dir"])
    os.makedirs(cache_dir, exist_ok=True)

    # Train dataset: two_views=True for augmentation consistency
    train_dataset = PreCachedHRDataset(
        train_recs, cfg["sr"]["hr_crop_size"], augment=True,
        cache_path=os.path.join(cache_dir, "hr_cache_train.npy"),
        two_views=True,
    )
    # Val dataset: single view, no augmentation
    val_dataset = PreCachedHRDataset(
        val_recs, cfg["sr"]["hr_crop_size"], augment=False,
        cache_path=os.path.join(cache_dir, "hr_cache_val.npy"),
        two_views=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=t_cfg["batch_size"], shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=t_cfg["batch_size"], shuffle=False,
        num_workers=0, pin_memory=True,
    )
    iters_per_epoch = len(train_loader)

    # --- Frozen codebook ---
    codebook_path = cfg["model"]["codebook_path"]
    codebook_np = np.load(codebook_path)
    codebook = torch.from_numpy(codebook_np).float().to(device)
    print(f"  Frozen codebook: {codebook.shape} from {codebook_path}")

    # --- IDF code weights ---
    code_weights = None
    idf_path = cfg["model"].get("code_idf_weights_path")
    if idf_path and os.path.exists(idf_path):
        idf_np = np.load(idf_path)
        code_weights = torch.from_numpy(idf_np).float().to(device)
        print(f"  IDF code weights: {code_weights.shape} "
              f"range=[{code_weights.min():.3f}, {code_weights.max():.3f}]")
    else:
        print(f"  WARNING: No IDF weights found at {idf_path}, proceeding without")

    # --- Model ---
    print("Building model...")
    model = TextureAwareImageClustering(**m_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t_cfg["lr"],
        betas=tuple(t_cfg["betas"]), weight_decay=t_cfg["weight_decay"],
    )
    scaler = GradScaler("cuda", enabled=t_cfg["amp"])

    scheduler = None
    if t_cfg.get("lr_scheduler") == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=t_cfg.get("lr_min", 1e-6),
        )

    lambda_util = t_cfg["lambda_util"]
    lambda_aug = t_cfg.get("lambda_aug", 1.0)
    lambda_vid = t_cfg.get("lambda_vid", 0.1)
    tau_max = t_cfg["tau_max"]
    tau_min = t_cfg["tau_min"]
    tau_schedule = t_cfg.get("tau_schedule", "cosine")
    vid_temperature = t_cfg.get("vid_temperature", 0.1)

    # --- Resume ---
    start_epoch, global_step = 0, 0
    best_val_sharpness = float("inf")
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
        best_val_sharpness = ckpt.get("best_val_sharpness", float("inf"))

    # --- Logging ---
    os.makedirs(t_cfg["log_dir"], exist_ok=True)
    os.makedirs(t_cfg["ckpt_dir"], exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(t_cfg["log_dir"])

    state_path = os.path.join(t_cfg["log_dir"], "training_state.json")
    state = TrainingState(state_path)
    state.update(
        status="training",
        total_epochs=epochs,
        total_iters_per_epoch=iters_per_epoch,
        n_clusters=m_cfg["n_clusters"],
        params=n_params,
        device=str(device),
    )

    # --- Print header ---
    total_iters = iters_per_epoch * epochs
    print(f"\n{'=' * 72}")
    print(f"  Stage 2 v2: Image Clustering (anti-collapse)")
    print(f"  {epochs} epochs  |  {iters_per_epoch} iter/epoch  |  "
          f"{total_iters} total")
    print(f"  Clusters: K_max={m_cfg['n_clusters']}  |  "
          f"tau: {tau_max}->{tau_min} ({tau_schedule})")
    print(f"  Loss: L_sharp + {lambda_util}*L_util + "
          f"{lambda_aug}*L_aug + {lambda_vid}*L_vid")
    print(f"  IDF weights: {'YES' if code_weights is not None else 'NO'}")
    print(f"  Device: {device}  |  AMP: {t_cfg['amp']}  |  "
          f"Batch: {t_cfg['batch_size']}")
    print(f"  TensorBoard: tensorboard --logdir {t_cfg['log_dir']}")
    print(f"{'=' * 72}\n")

    # --- Training ---
    model.train()
    train_start_time = time.time()
    epoch_times = []

    for epoch in range(start_epoch, epochs):
        tau = get_tau(epoch, epochs, tau_max, tau_min, tau_schedule)
        epoch_start = time.time()

        loss_accum = {
            "sharpness": 0, "utilization": 0,
            "consistency": 0, "contrastive": 0, "total": 0,
        }
        cm_accum = {"n_active": 0, "max_prob": 0, "avg_entropy": 0}
        n_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"E{epoch+1:02d}/{epochs} τ={tau:.3f}",
            bar_format="{l_bar}{bar:20}{r_bar}",
            leave=True,
        )

        for view1, view2, video_ids in pbar:
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            video_ids = video_ids.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=t_cfg["amp"]):
                # Forward both views
                out1 = model(view1, codebook, tau=tau, code_weights=code_weights)
                out2 = model(view2, codebook, tau=tau, code_weights=code_weights)

                # Base losses (from view 1)
                losses = model.compute_loss(out1["cluster_assign"])
                L_sharp = losses["L_sharpness"]
                L_util = losses["L_utilization"]

                # Augmentation consistency: same image → same cluster
                L_aug = augmentation_consistency_loss(
                    out1["cluster_assign"], out2["cluster_assign"],
                )

                # Video contrastive: same video → similar codebook profile
                L_vid = video_contrastive_loss(
                    out1["codebook_profile"], video_ids,
                    temperature=vid_temperature,
                )

                total_loss = (L_sharp
                              + lambda_util * L_util
                              + lambda_aug * L_aug
                              + lambda_vid * L_vid)

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Accumulate
            loss_accum["sharpness"] += L_sharp.item()
            loss_accum["utilization"] += L_util.item()
            loss_accum["consistency"] += L_aug.item()
            loss_accum["contrastive"] += L_vid.item()
            loss_accum["total"] += total_loss.item()

            cm = cluster_metrics(out1["cluster_assign"].detach())
            cm_accum["n_active"] += cm["n_active"]
            cm_accum["max_prob"] += cm["max_prob"]
            cm_accum["avg_entropy"] += cm["avg_entropy"]
            n_batches += 1
            global_step += 1

            # Progress bar
            pbar.set_postfix_str(
                f"L={total_loss.item():.3f} "
                f"aug={L_aug.item():.3f} "
                f"vid={L_vid.item():.3f} "
                f"act={cm['n_active']}/{m_cfg['n_clusters']} "
                f"maxP={cm['max_prob']:.2f}"
            )

            # TensorBoard periodic
            if global_step % t_cfg["log_interval"] == 0:
                writer.add_scalar("train/L_sharpness", L_sharp.item(), global_step)
                writer.add_scalar("train/L_utilization", L_util.item(), global_step)
                writer.add_scalar("train/L_consistency", L_aug.item(), global_step)
                writer.add_scalar("train/L_contrastive", L_vid.item(), global_step)
                writer.add_scalar("train/total_loss", total_loss.item(), global_step)
                writer.add_scalar("train/tau", tau, global_step)
                writer.add_scalar("cluster/n_active", cm["n_active"], global_step)
                writer.add_scalar("cluster/max_prob", cm["max_prob"], global_step)
                writer.add_scalar("cluster/avg_entropy", cm["avg_entropy"], global_step)
                writer.add_scalar("cluster/balance_std", cm["balance_std"], global_step)
                writer.add_scalar("cluster/dominant_share", cm["dominant_share"], global_step)

        # Step LR scheduler
        if scheduler is not None:
            scheduler.step()
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        # --- Epoch summary ---
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_loss = {k: v / n_batches for k, v in loss_accum.items()}
        avg_cm = {k: v / n_batches for k, v in cm_accum.items()}

        elapsed = time.time() - train_start_time
        remaining = (epochs - (epoch + 1)) * (sum(epoch_times) / len(epoch_times))
        eta_str = fmt_seconds(remaining)

        print(
            f"\n  {'─' * 68}\n"
            f"  Epoch {epoch+1}/{epochs}  |  "
            f"τ={tau:.3f}  |  time: {fmt_seconds(epoch_time)}  |  ETA: {eta_str}\n"
            f"  {'─' * 68}\n"
            f"  Loss    │ total={avg_loss['total']:.4f}  "
            f"sharp={avg_loss['sharpness']:.4f}  "
            f"util={avg_loss['utilization']:.4f}\n"
            f"          │ aug={avg_loss['consistency']:.4f}  "
            f"vid={avg_loss['contrastive']:.4f}\n"
            f"  Cluster │ active={avg_cm['n_active']:.0f}/{m_cfg['n_clusters']}  "
            f"maxP={avg_cm['max_prob']:.3f}  "
            f"entropy={avg_cm['avg_entropy']:.3f}"
        )

        # --- Validation ---
        val_loss, val_cm, val_assigns = {}, {}, None
        if (epoch + 1) % t_cfg["val_interval"] == 0:
            val_loss, val_cm, val_assigns = validate(
                model, val_loader, codebook, tau, device,
                code_weights=code_weights,
            )
            for k, v in val_loss.items():
                writer.add_scalar(f"val/{k}", v, global_step)
            for k, v in val_cm.items():
                writer.add_scalar(f"val/cluster_{k}", v, global_step)

            is_best = val_loss["sharpness"] < best_val_sharpness
            if is_best:
                best_val_sharpness = val_loss["sharpness"]

            print(
                f"  Val     │ sharpness={val_loss['sharpness']:.4f}  "
                f"util={val_loss['utilization']:.4f}  "
                f"active={val_cm['n_active']}/{m_cfg['n_clusters']}  "
                f"maxP={val_cm['max_prob']:.3f}  "
                f"{'*** BEST ***' if is_best else ''}"
            )

            # Cluster distribution histogram
            if val_assigns is not None:
                avg_assign = val_assigns.mean(dim=0).numpy()
                fig = _cluster_histogram(avg_assign, epoch + 1, tau)
                if fig is not None:
                    writer.add_figure("val/cluster_distribution", fig, global_step)

        print(f"  {'─' * 68}")

        # Update state
        epoch_record = {
            "epoch": epoch + 1,
            "tau": round(tau, 4),
            "time": epoch_time,
            "losses": avg_loss,
            "cluster": {k: round(v, 4) for k, v in avg_cm.items()},
            "val_losses": val_loss if val_loss else None,
            "val_cluster": {k: round(v, 4) for k, v in val_cm.items()} if val_cm else None,
        }
        state.data["epoch_history"].append(epoch_record)
        state.update(
            epoch=epoch + 1,
            global_step=global_step,
            current_tau=round(tau, 4),
            best_val_sharpness=round(best_val_sharpness, 4),
            eta=eta_str,
            current_losses=avg_loss,
            cluster_metrics={k: round(v, 4) for k, v in avg_cm.items()},
        )

        # --- Checkpoints ---
        if (epoch + 1) % t_cfg["save_interval"] == 0 or epoch + 1 == epochs:
            ckpt_path = os.path.join(
                t_cfg["ckpt_dir"], f"stage2_v2_epoch{epoch+1:03d}.pt",
            )
            ckpt_data = {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_sharpness": best_val_sharpness,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "tau": tau,
            }
            if scheduler is not None:
                ckpt_data["scheduler"] = scheduler.state_dict()
            torch.save(ckpt_data, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

        # Save best
        if val_loss and val_loss.get("sharpness", float("inf")) <= best_val_sharpness:
            best_path = os.path.join(t_cfg["ckpt_dir"], "best_v2.pt")
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "best_val_sharpness": best_val_sharpness,
                "model": model.state_dict(),
                "config": cfg,
                "tau": tau,
            }, best_path)

    # --- Done ---
    total_time = time.time() - train_start_time
    state.update(status="completed", total_time=fmt_seconds(total_time))
    writer.close()

    print(f"\n{'=' * 72}")
    print(f"  Training complete  |  Total: {fmt_seconds(total_time)}  |  "
          f"Best sharpness: {best_val_sharpness:.4f}")
    print(f"{'=' * 72}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _cluster_histogram(avg_assign, epoch, tau):
    """Bar chart of cluster proportions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        K = len(avg_assign)
        fig, ax = plt.subplots(figsize=(8, 3))
        colors = ['#e74c3c' if v > 1.0 / K else '#95a5a6' for v in avg_assign]
        ax.bar(range(K), avg_assign, color=colors)
        ax.axhline(1.0 / K, color='blue', linestyle='--', alpha=0.5, label=f'uniform={1/K:.3f}')
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Proportion")
        ax.set_title(f"Epoch {epoch} | τ={tau:.3f}")
        ax.legend()
        plt.tight_layout()
        return fig
    except ImportError:
        return None


if __name__ == "__main__":
    main()
