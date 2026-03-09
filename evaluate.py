"""Evaluate trained Stage 1 model on test set.

Usage:
    python evaluate.py --config configs/stage1_config.yaml --ckpt checkpoints/stage1_epoch030.pt
"""

import argparse
import os

import lpips
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
import yaml

from data.dataset import VideoSRDataset, load_frame_records, split_by_video
from models.tex_vqvae import TexVQVAE


def compute_psnr(pred, target):
    mse = nn.functional.mse_loss(pred, target)
    return -10 * torch.log10(mse + 1e-8)


def compute_ssim(pred, target):
    """Compute SSIM between two batches of images."""
    from torchvision.transforms.functional import gaussian_blur

    C1, C2 = 0.01 ** 2, 0.03 ** 2

    mu_pred = gaussian_blur(pred, kernel_size=11, sigma=1.5)
    mu_target = gaussian_blur(target, kernel_size=11, sigma=1.5)

    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_cross = mu_pred * mu_target

    sigma_pred_sq = gaussian_blur(pred ** 2, kernel_size=11, sigma=1.5) - mu_pred_sq
    sigma_target_sq = gaussian_blur(target ** 2, kernel_size=11, sigma=1.5) - mu_target_sq
    sigma_cross = gaussian_blur(pred * target, kernel_size=11, sigma=1.5) - mu_cross

    ssim_map = (
        (2 * mu_cross + C1) * (2 * sigma_cross + C2)
    ) / (
        (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
    )
    return ssim_map.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_config.yaml")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--save_images", action="store_true", help="Save visual results")
    parser.add_argument("--output_dir", default="eval_results")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    records = load_frame_records(cfg["data"]["frame_list_csv"])
    _, _, test_recs = split_by_video(
        records, cfg["data"]["train_ratio"], cfg["data"]["val_ratio"],
    )
    print(f"Test set: {len(test_recs)} frames")

    test_dataset = VideoSRDataset(
        test_recs,
        hr_crop_size=cfg["sr"]["hr_crop_size"],
        scale_factor=cfg["sr"]["scale_factor"],
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=4,
    )

    # Model
    model = TexVQVAE(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # LPIPS
    lpips_fn = lpips.LPIPS(net="alex").to(device)

    # Evaluate
    metrics = {"psnr": [], "ssim": [], "lpips": [], "psnr_coarse": []}

    os.makedirs(args.output_dir, exist_ok=True)

    with torch.no_grad():
        for i, (lr_prev, lr_curr, lr_next, hr_curr) in enumerate(tqdm(test_loader)):
            lr_prev = lr_prev.to(device)
            lr_curr = lr_curr.to(device)
            lr_next = lr_next.to(device)
            hr_curr = hr_curr.to(device)

            out = model(lr_prev, lr_curr, lr_next, hr_curr)
            x_hat = out["x_hat"].clamp(0, 1)
            x_coarse = out["x_coarse"].clamp(0, 1)

            # Metrics
            metrics["psnr"].append(compute_psnr(x_hat, hr_curr).item())
            metrics["ssim"].append(compute_ssim(x_hat, hr_curr).item())
            metrics["lpips"].append(lpips_fn(x_hat * 2 - 1, hr_curr * 2 - 1).item())
            metrics["psnr_coarse"].append(compute_psnr(x_coarse, hr_curr).item())

            # Save images
            if args.save_images and i < 50:
                grid = torch.cat([
                    nn.functional.interpolate(lr_curr, scale_factor=cfg["sr"]["scale_factor"],
                                              mode="bicubic", align_corners=False),
                    x_coarse, x_hat, hr_curr,
                ], dim=3)  # side by side
                save_image(grid, os.path.join(args.output_dir, f"result_{i:04d}.png"))

    # Summary
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    for k, v in metrics.items():
        avg = sum(v) / len(v)
        print(f"  {k:>15s}: {avg:.4f}")
    print("=" * 50)

    # Codebook stats from last batch
    print(f"\nCodebook metrics (last batch):")
    m = out["metrics"]
    print(f"  Utilization:     {m['utilization']:.2%}")
    print(f"  Perplexity:      {m['perplexity']:.0f}")
    print(f"  Dead codes:      {m['dead_codes']}")
    print(f"  Top-10 dominance:{m['top10_dominance']:.2%}")


if __name__ == "__main__":
    main()
