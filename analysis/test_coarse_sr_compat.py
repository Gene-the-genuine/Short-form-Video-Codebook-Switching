"""Test that the split upsample is backward compatible with existing checkpoint."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from models.coarse_sr import CoarseSRNet

# 1. Check the new model structure
model = CoarseSRNet(in_ch=9, n_feats=64, n_res_blocks=16, scale=4)
print("New model keys (upsample related):")
for k in model.state_dict().keys():
    if 'upsample' in k:
        print(f"  {k}: {model.state_dict()[k].shape}")

# 2. Load checkpoint and check key mapping
ckpt_path = os.path.join(os.path.dirname(__file__), "..", "checkpoints_exp_large", "best.pt")
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

print("\nCheckpoint keys (coarse_sr.upsample related):")
for k, v in ckpt['model'].items():
    if 'coarse_sr.upsample' in k:
        print(f"  {k}: {v.shape}")

# 3. Test loading
from models.tex_vqvae import TexVQVAE
cfg = ckpt['config']
model_full = TexVQVAE(cfg)
try:
    model_full.load_state_dict(ckpt['model'])
    print("\n✓ Checkpoint loads successfully with split upsample")
except Exception as e:
    print(f"\n✗ Load failed: {e}")
    # Try to identify key mismatches
    model_keys = set(model_full.state_dict().keys())
    ckpt_keys = set(ckpt['model'].keys())
    print(f"  Missing in ckpt: {model_keys - ckpt_keys}")
    print(f"  Extra in ckpt: {ckpt_keys - model_keys}")

# 4. If loaded, test forward_with_middle
if 'model_full' in dir():
    model_full.eval()
    x = torch.randn(1, 9, 64, 64)
    with torch.no_grad():
        # Old forward
        out_old = model_full.coarse_sr(x)
        # New forward_with_middle
        x_uped, x_middle = model_full.coarse_sr.forward_with_middle(x)
    print(f"\nold forward:    {out_old.shape}")
    print(f"x_uped:         {x_uped.shape}")
    print(f"x_middle:       {x_middle.shape}")
    print(f"Output match:   {torch.allclose(out_old, x_uped, atol=1e-5)}")
