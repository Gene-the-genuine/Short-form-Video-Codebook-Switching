"""Texture-Aware Image Clustering via Codebook Attention.

Server-side module. Discovers natural image clusters through:
    1. HR feature extraction (stride-8 conv → ~32K patches at FHD)
    2. 2D Positional Encoding (spatial structure awareness)
    3. Window Self-Attention on spatial patches (local texture relations)
    4. Codebook Cross-Attention: Q=1024 codes, KV=patches → codebook profile
    5. Routing Head: codebook profile → VQ-style cluster assignment

Key design decisions:
    - Input is HR (not x_middle): server has access to clean, high-res original
    - Self-attention BEFORE compression: captures real spatial texture relations
    - Q=Codebook, KV=Image: produces standardized codebook activation profile
    - No Perceiver compression: cross-attention naturally compresses 32K→1024
    - 2D sinusoidal PE: generalizes to arbitrary resolutions (train 256 → deploy FHD)

Mobile inference: Coarse-SR + received I_matrix → codebook lookup → Decoder → SR
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. HR Feature Extraction
# ---------------------------------------------------------------------------

class HRFeatureExtractor(nn.Module):
    """Extract spatial features from HR image with stride-8 reduction.

    HR (B, 3, H, W) → features (B, D, H/8, W/8)

    Resolution examples:
        Training 256×256  → 32×32   = 1,024 patches
        720p    1280×720  → 160×90  = 14,400 patches
        FHD     1920×1080 → 240×135 = 32,400 patches
    """

    def __init__(self, in_ch=3, d_model=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, d_model // 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, 3, stride=2, padding=1),  # total stride=8
        )

    def forward(self, hr):
        return self.net(hr)  # (B, D, H/8, W/8)


# ---------------------------------------------------------------------------
# 2. 2D Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------

class SinusoidalPE2D(nn.Module):
    """2D sinusoidal positional encoding. Resolution-agnostic.

    Generates PE on-the-fly for any (H, W).
    Generalizes from training resolution (32×32) to FHD (240×135).
    """

    def __init__(self, d_model=64):
        super().__init__()
        self.d_model = d_model

    def forward(self, h, w, device):
        """Returns PE: (1, D, H, W)"""
        d = self.d_model
        half_d = d // 2

        # Frequency bands
        freq = torch.exp(
            torch.arange(0, half_d, 2, device=device, dtype=torch.float32)
            * -(math.log(10000.0) / half_d)
        )

        # Y positions (height)
        pos_y = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1)
        pe_y = torch.zeros(h, half_d, device=device)
        pe_y[:, 0::2] = torch.sin(pos_y * freq)
        pe_y[:, 1::2] = torch.cos(pos_y * freq)

        # X positions (width)
        pos_x = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(1)
        pe_x = torch.zeros(w, half_d, device=device)
        pe_x[:, 0::2] = torch.sin(pos_x * freq)
        pe_x[:, 1::2] = torch.cos(pos_x * freq)

        # Combine: (D, H, W)
        pe_y = pe_y.unsqueeze(1).expand(-1, w, -1).permute(2, 0, 1)  # (D/2, H, W)
        pe_x = pe_x.unsqueeze(0).expand(h, -1, -1).permute(2, 0, 1)  # (D/2, H, W)
        pe = torch.cat([pe_y, pe_x], dim=0)  # (D, H, W)

        return pe.unsqueeze(0)  # (1, D, H, W)


# ---------------------------------------------------------------------------
# 3. Window Self-Attention (Swin-style)
# ---------------------------------------------------------------------------

class WindowSelfAttention(nn.Module):
    """Swin-style self-attention: alternating W-MSA and SW-MSA layers.

    - W-MSA:  regular non-overlapping window attention
    - SW-MSA: shifted window attention (shift by ws//2) with attention mask

    Alternation enables cross-window information flow while keeping
    O(N × window_size²) complexity.

    Input:  feature map (B, D, H', W') with PE already added
    Output: enriched map (B, D, H', W')
    """

    def __init__(self, d_model=64, n_heads=4, window_size=8, n_layers=2):
        super().__init__()
        self.window_size = window_size
        self.layers = nn.ModuleList([
            WindowAttentionBlock(
                d_model, n_heads, window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
            )
            for i in range(n_layers)
        ])

    def forward(self, x):
        """x: (B, D, H, W) → (B, D, H, W)"""
        for layer in self.layers:
            x = layer(x)
        return x


class WindowAttentionBlock(nn.Module):
    """Single window attention block with relative position bias.

    When shift_size > 0, performs SW-MSA: cyclic-shifts the feature map,
    applies masked attention to prevent cross-region interaction within
    merged windows, then shifts back.
    """

    def __init__(self, d_model, n_heads, window_size, shift_size=0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.ws = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        # Relative position bias (learnable, within window)
        self.rel_pos_bias = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), n_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)

        # Precompute relative position index
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, ws, ws)
        coords_flat = coords.reshape(2, -1)  # (2, ws²)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, ws², ws²)
        rel[0] += window_size - 1
        rel[1] += window_size - 1
        rel[0] *= 2 * window_size - 1
        rel_idx = rel.sum(0)  # (ws², ws²)
        self.register_buffer('rel_pos_index', rel_idx)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def _compute_attn_mask(self, Hp, Wp, device):
        """Build attention mask for shifted windows.

        After cyclic shift, boundary windows contain patches from
        different original regions. The mask prevents attention
        across these regions.
        """
        ws = self.ws
        shift = self.shift_size

        # Region index map: each position gets an ID based on
        # which original region it belongs to after the shift
        img_mask = torch.zeros(1, Hp, Wp, device=device)  # (1, Hp, Wp)
        h_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )
        w_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )
        region_id = 0
        for h_s in h_slices:
            for w_s in w_slices:
                img_mask[:, h_s, w_s] = region_id
                region_id += 1

        # Partition into windows: (nH*nW, ws²)
        nH, nW = Hp // ws, Wp // ws
        mask_win = img_mask.reshape(1, nH, ws, nW, ws)
        mask_win = mask_win.permute(0, 1, 3, 2, 4).reshape(-1, ws * ws)

        # Attention mask: (nH*nW, ws², ws²)
        # 0 where same region, -100 where different
        attn_mask = mask_win.unsqueeze(1) - mask_win.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0)
        attn_mask = attn_mask.masked_fill(attn_mask == 0, 0.0)

        return attn_mask  # (nH*nW, ws², ws²)

    def forward(self, x):
        """x: (B, D, H, W) → (B, D, H, W)"""
        B, D, H, W = x.shape
        ws = self.ws
        shift = self.shift_size

        # Pad to multiple of window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        _, _, Hp, Wp = x.shape
        nH, nW = Hp // ws, Wp // ws

        # Cyclic shift for SW-MSA
        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(2, 3))
            attn_mask = self._compute_attn_mask(Hp, Wp, x.device)  # (nH*nW, ws², ws²)
        else:
            attn_mask = None

        # Reshape to windows: (B, D, nH, ws, nW, ws) → (B*nH*nW, ws², D)
        x_win = x.reshape(B, D, nH, ws, nW, ws)
        x_win = x_win.permute(0, 2, 4, 3, 5, 1)     # (B, nH, nW, ws, ws, D)
        x_win = x_win.reshape(B * nH * nW, ws * ws, D)

        # Self-attention within windows
        shortcut = x_win
        x_norm = self.norm1(x_win)

        qkv = self.qkv(x_norm).reshape(-1, ws * ws, 3, self.n_heads,
                                         D // self.n_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*nH*nW, heads, ws², head_dim)
        q, k, v = qkv.unbind(0)

        scale = (D // self.n_heads) ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale  # (B*nH*nW, heads, ws², ws²)

        # Relative position bias
        bias = self.rel_pos_bias[self.rel_pos_index.view(-1)].view(
            ws * ws, ws * ws, -1
        ).permute(2, 0, 1)  # (heads, ws², ws²)
        attn = attn + bias.unsqueeze(0)

        # Shifted window attention mask
        if attn_mask is not None:
            # attn_mask: (nH*nW, ws², ws²) → broadcast over B and heads
            n_win = nH * nW
            attn = attn.view(B, n_win, self.n_heads, ws * ws, ws * ws)
            attn = attn + attn_mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(B * n_win, self.n_heads, ws * ws, ws * ws)

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, D)
        out = self.proj(out)

        x_win = shortcut + out
        x_win = x_win + self.ffn(self.norm2(x_win))

        # Reshape back: (B*nH*nW, ws², D) → (B, D, Hp, Wp)
        x_win = x_win.reshape(B, nH, nW, ws, ws, D)
        x_win = x_win.permute(0, 5, 1, 3, 2, 4)     # (B, D, nH, ws, nW, ws)
        x_out = x_win.reshape(B, D, Hp, Wp)

        # Reverse cyclic shift
        if shift > 0:
            x_out = torch.roll(x_out, shifts=(shift, shift), dims=(2, 3))

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            x_out = x_out[:, :, :H, :W]

        return x_out


# ---------------------------------------------------------------------------
# 4. Codebook Cross-Attention (Q=Codebook, KV=Image)
# ---------------------------------------------------------------------------

class CodebookCrossAttention(nn.Module):
    """1024 codebook entries query the image to build a codebook profile.

    Q = 1024 codebook entries (projected to d_model)
    KV = N spatial patches (with texture relationships from self-attention)

    Output per image: (1024, D) — each code's response to this image.
    Naturally compresses ~32K patches → 1024 codebook-aligned vectors.

    The attention weights (1024, N_patches) reveal:
    "각 코드가 이 이미지의 어떤 영역에 반응하는가"
    """

    def __init__(self, code_dim=16, d_model=64, n_heads=4):
        super().__init__()
        self.code_proj = nn.Sequential(
            nn.Linear(code_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, image_patches, codebook):
        """
        Args:
            image_patches: (B, N_patches, D) — spatially enriched
            codebook:      (N_codes, code_dim) — frozen
        Returns:
            codebook_profile: (B, 1024, D)
            cross_attn_map:   (B, 1024, N_patches) — code-to-image affinity
        """
        B = image_patches.size(0)

        # Project codebook → d_model
        codes = self.code_proj(codebook)                          # (1024, D)
        codes = codes.unsqueeze(0).expand(B, -1, -1)              # (B, 1024, D)

        # Cross-attention: codes query image patches
        cross_out, cross_attn_map = self.cross_attn(
            codes, image_patches, image_patches,
        )
        profile = self.norm(codes + cross_out)
        profile = self.ffn_norm(profile + self.ffn(profile))

        return profile, cross_attn_map


# ---------------------------------------------------------------------------
# 5. Routing Head
# ---------------------------------------------------------------------------

class RoutingHead(nn.Module):
    """Codebook profile → VQ-style cluster assignment.

    Takes (B, 1024, D) codebook profile, reduces to image-level descriptor,
    then assigns to emergent cluster via VQ codebook.

    Reduction: attention-weighted pool over 1024 code responses → (B, D)
    Assignment: cosine similarity to learned cluster codebook → softmax
    """

    def __init__(self, d_model=64, n_codes=1024, n_clusters=16):
        super().__init__()
        # Attention pooling: aggregate 1024 code responses
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.pool_norm = nn.LayerNorm(d_model)

        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Cluster codebook: learned, emerges from training
        self.cluster_codebook = nn.Parameter(
            torch.randn(n_clusters, d_model) * (1.0 / math.sqrt(d_model))
        )

    def forward(self, codebook_profile, tau=0.1):
        """
        Args:
            codebook_profile: (B, 1024, D)
            tau: temperature (lower → sharper assignment)
        Returns:
            cluster_assign: (B, n_clusters)
            image_repr: (B, D)
        """
        B = codebook_profile.size(0)

        # Attention pool: (B, 1024, D) → (B, D)
        q = self.pool_query.expand(B, -1, -1)
        pooled, _ = self.pool_attn(q, codebook_profile, codebook_profile)
        image_repr = self.pool_norm(q + pooled).squeeze(1)  # (B, D)
        image_repr = self.proj(image_repr)

        # VQ-style cluster assignment
        img_norm = F.normalize(image_repr, dim=-1)
        cls_norm = F.normalize(self.cluster_codebook, dim=-1)
        logits = img_norm @ cls_norm.T  # (B, n_clusters)
        cluster_assign = F.softmax(logits / tau, dim=-1)

        return cluster_assign, image_repr


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

class TextureAwareImageClustering(nn.Module):
    """Complete server-side image clustering pipeline.

    HR image → spatial features + 2D PE → window self-attention
    → codebook cross-attention (Q=codes, KV=patches)
    → codebook profile → routing → cluster assignment

    Args:
        code_dim:       VQ codebook dimension (16)
        n_codes:        VQ codebook size (1024)
        d_model:        attention dimension (64)
        n_heads:        attention heads (4)
        window_size:    self-attention window (8)
        n_self_layers:  self-attention depth (2)
        n_clusters:     over-provisioned cluster count (16)
    """

    def __init__(self, code_dim=16, n_codes=1024,
                 d_model=64, n_heads=4, window_size=8,
                 n_self_layers=2, n_clusters=16):
        super().__init__()

        self.feature_extract = HRFeatureExtractor(in_ch=3, d_model=d_model)
        self.pos_encoding = SinusoidalPE2D(d_model)
        self.spatial_self_attn = WindowSelfAttention(
            d_model=d_model, n_heads=n_heads,
            window_size=window_size, n_layers=n_self_layers,
        )
        self.codebook_cross_attn = CodebookCrossAttention(
            code_dim=code_dim, d_model=d_model, n_heads=n_heads,
        )
        self.routing = RoutingHead(
            d_model=d_model, n_codes=n_codes, n_clusters=n_clusters,
        )

    def forward(self, hr_image, codebook, tau=0.1, code_weights=None):
        """
        Args:
            hr_image:     (B, 3, H, W) — original HR image (server-side)
            codebook:     (N_codes, code_dim) — frozen VQ codebook
            tau:          cluster assignment temperature
            code_weights: (N_codes,) — IDF weights to amplify rare codes
        Returns: dict
        """
        # 1. Feature extraction (stride-8)
        feat = self.feature_extract(hr_image)  # (B, D, H/8, W/8)
        B, D, Hf, Wf = feat.shape

        # 2. Add 2D positional encoding
        pe = self.pos_encoding(Hf, Wf, feat.device)  # (1, D, Hf, Wf)
        feat = feat + pe

        # 3. Window self-attention (spatial texture relations)
        feat = self.spatial_self_attn(feat)  # (B, D, Hf, Wf)

        # 4. Flatten for cross-attention
        patches = feat.flatten(2).permute(0, 2, 1)  # (B, Hf*Wf, D)

        # 5. Codebook cross-attention: Q=codes, KV=patches
        codebook_profile, cross_attn_map = self.codebook_cross_attn(
            patches, codebook,
        )  # (B, 1024, D), (B, 1024, N_patches)

        # 6. IDF weighting: amplify rare texture codes, suppress common ones
        if code_weights is not None:
            codebook_profile = codebook_profile * code_weights.unsqueeze(0).unsqueeze(-1)

        # 7. Routing decision
        cluster_assign, image_repr = self.routing(codebook_profile, tau=tau)

        return {
            'cluster_assign': cluster_assign,      # (B, n_clusters)
            'image_repr': image_repr,              # (B, D)
            'codebook_profile': codebook_profile,  # (B, 1024, D)
            'cross_attn_map': cross_attn_map,      # (B, 1024, N_patches)
            'spatial_size': (Hf, Wf),
            'n_patches': Hf * Wf,
        }

    def compute_loss(self, cluster_assign):
        """Training losses for cluster formation."""
        # Sharpness: each image → one cluster (minimize per-image entropy)
        ent_per_img = -(cluster_assign * torch.log(cluster_assign + 1e-8)).sum(-1)
        L_sharpness = ent_per_img.mean()

        # Utilization: diverse cluster usage (maximize batch-level entropy)
        avg = cluster_assign.mean(dim=0)
        L_utilization = -(avg * torch.log(avg + 1e-8)).sum()
        L_utilization = -L_utilization  # negate → minimize = maximize diversity

        return {
            'L_sharpness': L_sharpness,
            'L_utilization': L_utilization,
        }
