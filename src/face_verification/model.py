"""VGG-style CNN for joint face classification and verification.

The backbone produces a 512-d embedding (used for verification via cosine
similarity), and a small classification head maps that embedding to
identity logits (used for training and for the classification metric).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class FaceNetwork(nn.Module):
    def __init__(self, num_classes: int, embedding_size: int = 512, hidden_size: int = 2048, dropout: float = 0.5):
        super().__init__()
        self.backbone = nn.Sequential(
            # Block 1: 64 channels
            _conv_block(3, 64),
            _conv_block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112 -> 56
            # Block 2: 128 channels
            _conv_block(64, 128),
            _conv_block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28
            # Block 3: 256 channels
            _conv_block(128, 256),
            _conv_block(256, 256),
            _conv_block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 14
            # Block 4: 512 channels
            _conv_block(256, 512),
            _conv_block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14 -> 7
            # Block 5: 512 channels
            _conv_block(512, 512),
            _conv_block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 7 -> 3
            nn.AdaptiveAvgPool2d((1, 1)),  # 3 -> 1
        )
        self.cls_layer = nn.Sequential(
            nn.Linear(embedding_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        feats = feats.flatten(1)
        logits = self.cls_layer(feats)
        return {"feats": feats, "out": logits}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
