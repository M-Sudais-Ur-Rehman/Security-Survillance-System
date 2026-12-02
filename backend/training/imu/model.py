"""HAR-TCN: a small residual dilated temporal CNN for 2.56 s IMU windows.

Pure Conv1d / BatchNorm / GELU / pooling: exports to ONNX opset 17 and runs on every ONNX Runtime
execution provider (CPU, DirectML for the RX 6600 on Windows, ROCm, CUDA). ~150k parameters,
< 1 ms per window on a laptop CPU.
"""
import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, c: int, dilation: int, k: int = 5, p: float = 0.1) -> None:
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(p),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class HarTCN(nn.Module):
    def __init__(self, in_ch: int = 8, n_classes: int = 9, width: int = 64, dilations=(1, 2, 4, 8)) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, width, 7, padding=3), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock(width, d) for d in dilations])
        self.head = nn.Sequential(nn.Linear(2 * width, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):  # x: [B, 8, 128]
        h = self.blocks(self.stem(x))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled)
