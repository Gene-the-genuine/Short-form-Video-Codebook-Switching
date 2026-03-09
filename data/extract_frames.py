"""Extract frames from video files for training.

Usage:
    python -m data.extract_frames --config configs/stage1_config.yaml
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def extract_frames_from_video(video_path, output_dir, n_frames=30):
    """Extract n_frames uniformly spaced frames from a video.

    Returns list of (frame_filename, frame_index) tuples, or empty list on failure.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    n = min(n_frames, total_frames)
    indices = np.linspace(0, total_frames - 1, n, dtype=int)

    os.makedirs(output_dir, exist_ok=True)
    results = []

    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()
        if not ret:
            continue
        fname = f"frame_{i:04d}.png"
        cv2.imwrite(os.path.join(output_dir, fname), frame)
        results.append((fname, int(frame_idx)))

    cap.release()
    return results


def _process_one_video(args):
    """Worker function for parallel extraction."""
    video_path, output_dir, source_name, video_name, n_frames = args
    frames = extract_frames_from_video(video_path, output_dir, n_frames)
    rows = []
    for fname, orig_idx in frames:
        rows.append({
            "source": source_name,
            "video_name": video_name,
            "frame_file": fname,
            "frame_path": os.path.join(output_dir, fname),
            "frame_index": orig_idx,
        })
    return rows


def process_directory(video_dir, frame_base_dir, source_name, n_frames,
                      csv_rows, n_workers=8):
    """Process all .mp4 files in a directory using multiprocessing."""
    video_dir = Path(video_dir)
    if not video_dir.exists():
        print(f"  Skipping {video_dir} (not found)")
        return

    videos = sorted(video_dir.glob("*.mp4"))
    print(f"  Found {len(videos)} videos in {video_dir}")

    tasks = []
    for video_path in videos:
        video_name = video_path.stem
        output_dir = os.path.join(frame_base_dir, source_name, video_name)
        tasks.append((str(video_path), output_dir, source_name, video_name, n_frames))

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_one_video, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc=f"  {source_name}"):
            csv_rows.extend(future.result())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/stage1_config.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    frame_dir = data_cfg["frame_dir"]
    n_frames = data_cfg["frames_per_video"]
    csv_path = data_cfg["frame_list_csv"]

    csv_rows = []

    print(f"Extracting frames (workers={args.workers})...")
    process_directory(
        data_cfg["sdr_video_dir"], frame_dir, "sdr", n_frames, csv_rows,
        n_workers=args.workers,
    )
    process_directory(
        data_cfg["hdr2sdr_video_dir"], frame_dir, "hdr2sdr", n_frames, csv_rows,
        n_workers=args.workers,
    )

    # Write CSV
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["source", "video_name", "frame_file", "frame_path", "frame_index"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Done. Extracted {len(csv_rows)} frames. CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
