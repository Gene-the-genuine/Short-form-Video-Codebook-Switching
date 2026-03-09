"""Inference: run trained Stage 1 model on a video or image directory.

Usage:
    python inference.py --ckpt checkpoints/stage1_epoch030.pt \
        --input /path/to/video.mp4 --output /path/to/output_dir

    python inference.py --ckpt checkpoints/stage1_epoch030.pt \
        --input /path/to/lr_frames/ --output /path/to/sr_frames/
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import yaml

from models.tex_vqvae import TexVQVAE


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TexVQVAE(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def process_video(model, video_path, output_dir, device, scale_factor=4):
    """Process a video file frame by frame."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(output_dir, exist_ok=True)
    to_tensor = transforms.ToTensor()

    # Read all frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(to_tensor(Image.fromarray(frame_rgb)))
    cap.release()

    # Process with temporal context
    sr_frames = []
    with torch.no_grad():
        for t in tqdm(range(len(frames)), desc="Processing"):
            prev_idx = max(0, t - 1)
            next_idx = min(len(frames) - 1, t + 1)

            lr_prev = frames[prev_idx].unsqueeze(0).to(device)
            lr_curr = frames[t].unsqueeze(0).to(device)
            lr_next = frames[next_idx].unsqueeze(0).to(device)

            sr, _ = model.inference(lr_prev, lr_curr, lr_next)
            sr = sr.clamp(0, 1).squeeze(0).cpu()
            sr_frames.append(sr)

    # Save frames
    for i, sr in enumerate(sr_frames):
        img = (sr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_dir, f"sr_{i:06d}.png"), img_bgr)

    # Optionally create output video
    if sr_frames:
        sr_h, sr_w = sr_frames[0].shape[1], sr_frames[0].shape[2]
        out_video = os.path.join(output_dir, "output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_video, fourcc, fps, (sr_w, sr_h))
        for sr in sr_frames:
            img = (sr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"Output video saved: {out_video}")

    print(f"Processed {len(sr_frames)} frames → {output_dir}")


def process_image_dir(model, input_dir, output_dir, device):
    """Process a directory of LR images."""
    input_dir = Path(input_dir)
    os.makedirs(output_dir, exist_ok=True)
    to_tensor = transforms.ToTensor()

    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )

    with torch.no_grad():
        for i, path in enumerate(tqdm(image_files, desc="Processing")):
            img = to_tensor(Image.open(path).convert("RGB"))

            prev_idx = max(0, i - 1)
            next_idx = min(len(image_files) - 1, i + 1)

            lr_prev = to_tensor(
                Image.open(image_files[prev_idx]).convert("RGB")
            ).unsqueeze(0).to(device)
            lr_curr = img.unsqueeze(0).to(device)
            lr_next = to_tensor(
                Image.open(image_files[next_idx]).convert("RGB")
            ).unsqueeze(0).to(device)

            sr, _ = model.inference(lr_prev, lr_curr, lr_next)
            sr = sr.clamp(0, 1).squeeze(0)

            sr_img = transforms.ToPILImage()(sr)
            sr_img.save(os.path.join(output_dir, path.name))

    print(f"Processed {len(image_files)} images → {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--input", required=True, help="Video file or image directory")
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)

    input_path = Path(args.input)
    if input_path.is_file() and input_path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
        process_video(model, input_path, args.output, device, cfg["sr"]["scale_factor"])
    elif input_path.is_dir():
        process_image_dir(model, input_path, args.output, device)
    else:
        print(f"Unsupported input: {args.input}")


if __name__ == "__main__":
    main()
