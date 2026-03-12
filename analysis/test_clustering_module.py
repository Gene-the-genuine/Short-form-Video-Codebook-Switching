"""Test TextureAwareImageClustering v3 at training and FHD resolutions."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from models.moe_sr import TextureAwareImageClustering

model = TextureAwareImageClustering(
    code_dim=16, n_codes=1024,
    d_model=64, n_heads=4, window_size=8,
    n_self_layers=2, n_clusters=16,
)

# Parameter count
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")
for name, mod in model.named_children():
    n = sum(p.numel() for p in mod.parameters())
    print(f"  {name}: {n:,}")

# Frozen codebook (simulating VQ codebook)
codebook = torch.randn(1024, 16)
codebook = torch.nn.functional.normalize(codebook, dim=-1)

# --- Test 1: Training resolution (256×256 HR → stride-8 → 32×32 patches) ---
print("\n=== Training resolution (256×256 HR) ===")
hr_train = torch.randn(4, 3, 256, 256)
out = model(hr_train, codebook, tau=0.1)
print(f"  spatial_size: {out['spatial_size']}")
print(f"  n_patches: {out['n_patches']}")
print(f"  cluster_assign:    {out['cluster_assign'].shape}")
print(f"  image_repr:        {out['image_repr'].shape}")
print(f"  codebook_profile:  {out['codebook_profile'].shape}")
print(f"  cross_attn_map:    {out['cross_attn_map'].shape}")
assign = out['cluster_assign'][0]
print(f"  Sample 0: top-3 clusters = {assign.topk(3).indices.tolist()}, "
      f"max={assign.max():.3f}")
losses = model.compute_loss(out['cluster_assign'])
for k, v in losses.items():
    print(f"  {k}: {v.item():.4f}")

# --- Test 2: FHD resolution (1920×1080 HR → stride-8 → 240×135 patches) ---
print("\n=== FHD resolution (1920×1080 HR) ===")
hr_fhd = torch.randn(1, 3, 1080, 1920)
out_fhd = model(hr_fhd, codebook, tau=0.1)
print(f"  spatial_size: {out_fhd['spatial_size']}")
print(f"  n_patches: {out_fhd['n_patches']}")
print(f"  cluster_assign:   {out_fhd['cluster_assign'].shape}")
print(f"  codebook_profile: {out_fhd['codebook_profile'].shape}")
print(f"  cross_attn_map:   {out_fhd['cross_attn_map'].shape}")
assign_fhd = out_fhd['cluster_assign'][0]
print(f"  top-3 clusters = {assign_fhd.topk(3).indices.tolist()}, "
      f"max={assign_fhd.max():.3f}")

# --- Test 3: Resolution agnosticism ---
print("\n=== Resolution agnosticism ===")
for h, w, label in [(256, 256, "Train 256"),
                     (512, 512, "512×512"),
                     (720, 1280, "720p"),
                     (1080, 1920, "FHD")]:
    x = torch.randn(1, 3, h, w)
    o = model(x, codebook, tau=0.1)
    print(f"  {label:>10} ({h}×{w}): spatial={o['spatial_size']}, "
          f"patches={o['n_patches']:>6}, "
          f"assign shape={o['cluster_assign'].shape}")

print("\nAll tests passed!")
