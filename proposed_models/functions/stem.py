import torch
import torch.nn as nn


class ComplexAwareStem(nn.Module):
    def __init__(self, feature_size: int, embed_size: int, hidden_size: int):
        super().__init__()
        if feature_size % 2 != 0:
            raise ValueError(f'feature_size must be even, got {feature_size}')
        stem_channels = max(hidden_size // 2, 16)
        self.num_complex = feature_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(1, stem_channels, kernel_size=(2, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(stem_channels, embed_size, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.reshape(batch_size * seq_len, 1, 2, self.num_complex)
        x = self.net(x).squeeze(2).permute(0, 2, 1).contiguous()
        return x.reshape(batch_size, seq_len, self.num_complex, -1)