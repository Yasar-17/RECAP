"""
Lightweight CNN + GAN-trained Super-Resolution Reconstructor for low-bitrate image compression.

Architecture:
- SRGeneratorCNN: Residual CNN with PixelShuffle (2x sub-pixel super-resolution)
  and a global bicubic residual skip connection for fast detail recovery.
- PatchDiscriminator: Lightweight PatchGAN discriminator for adversarial training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.block(x)


class SRGeneratorCNN(nn.Module):
    """
    2x Super-Resolution & Detail-Recovery CNN Generator.
    Takes a low-bitrate decoded tensor (N, 3, H, W) in [0, 1]
    and reconstructs a sharper full-resolution tensor (N, 3, 2H, 2W) in [0, 1].
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 48, n_res_blocks: int = 4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.PReLU(base_channels),
        )
        self.body = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(n_res_blocks)])
        self.upsample = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(base_channels),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
        )

        # Initialize final layer near zero so the network starts at clean bicubic baseline
        nn.init.zeros_(self.upsample[-1].weight)
        nn.init.zeros_(self.upsample[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        feat = self.head(x)
        feat = feat + self.body(feat)
        residual = self.upsample(feat)
        return torch.clamp(base + residual, 0.0, 1.0)


class PatchDiscriminator(nn.Module):
    """PatchGAN Discriminator used to train SRGeneratorCNN with adversarial texture loss."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
