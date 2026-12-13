"""Sıfırdan eğitilen CNN (öneri formundaki mimari).

Girdi: (B, 1, 128, 216) normalize edilmiş log-mel spektrogram
4 evrişim bloğu: Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2  (32-64-128-256 filtre)
Global Average Pooling -> Dropout(0,3) -> FC(256 -> 50)
Yaklaşık 0,4 M parametre.
"""
import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    def __init__(self, n_classes=50, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c in channels:
            blocks.append(conv_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)          # Global Average Pooling
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x):
        x = self.features(x)                         # Grad-CAM için son katman: features[-1]
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
