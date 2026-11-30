import torch
import torch.nn as nn

from .spa_wave import WTConv2d


class WaveletBranch(nn.Module):
    def __init__(self, conv_dim: int, kernel_size: int, wt_levels: int):
        super().__init__()
        self.net = nn.Sequential(
            WTConv2d(conv_dim, conv_dim, kernel_size=kernel_size, wt_levels=wt_levels),
            nn.BatchNorm2d(conv_dim),
            nn.GELU(),
            WTConv2d(conv_dim, conv_dim, kernel_size=kernel_size, wt_levels=wt_levels),
        )
        self.wt_adapter = nn.Sequential(
            nn.Conv2d(conv_dim, conv_dim, 3, 1, 1),
            WTConv2d(conv_dim, conv_dim, kernel_size=kernel_size, wt_levels=wt_levels),
            nn.Conv2d(conv_dim, conv_dim, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaptiveMultiBandWT_3x3(nn.Module):
    def __init__(self, seq_len: int, conv_dim: int, wt_levels: int = 1):
        super().__init__()
        self.in_proj = nn.Conv2d(seq_len, conv_dim, kernel_size=3, padding=1)
        self.wt3_branch = WaveletBranch(conv_dim, kernel_size=3, wt_levels=wt_levels)
        self.out_proj = nn.Conv2d(conv_dim, seq_len, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.in_proj(x)
        feat3 = self.wt3_branch(base)
        return self.out_proj(base + feat3)
