import torch
import torch.nn as nn

from .blocks import ResBlock


class Decoder(nn.Module):
    """tex-VQVAE Decoder: reconstructs HR from quantized texture + coarse SR.

    Inputs:
        z_q:      (B, embed_dim, H/2, W/2)  quantized texture features
        x_coarse: (B, 3, H, W)              coarse SR output
    Output:
        x_hat:    (B, 3, H, W)              reconstructed HR image
    """

    def __init__(self, embed_dim=64, coarse_feat_ch=64, ch=128,
                 n_res_blocks=4, out_ch=3):
        super().__init__()
        # Extract features from coarse SR at encoder resolution (stride 2)
        self.coarse_encoder = nn.Sequential(
            nn.Conv2d(out_ch, coarse_feat_ch, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(coarse_feat_ch, coarse_feat_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Merge quantized + coarse features
        self.head = nn.Conv2d(embed_dim + coarse_feat_ch, ch, 3, padding=1)

        self.res_blocks = nn.Sequential(
            *[ResBlock(ch) for _ in range(n_res_blocks)]
        )

        # Upsample 2x back to HR resolution
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.tail = nn.Conv2d(ch, out_ch, 3, padding=1)

    def forward(self, z_q, x_coarse):
        coarse_feat = self.coarse_encoder(x_coarse)
        h = torch.cat([z_q, coarse_feat], dim=1)
        h = self.head(h)
        h = self.res_blocks(h)
        h = self.upsample(h)
        return self.tail(h)
