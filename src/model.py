"""Dual-stream EfficientNet model for paired radar and optical imagery."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16):
        super().__init__()
        hidden = max(channels // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.shared(self.avg_pool(x)) + self.shared(self.max_pool(x)))


class DualStreamRiceModel(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone_s1 = models.efficientnet_b0(weights=weights)
        self.backbone_s2 = models.efficientnet_b0(weights=weights)
        self.feature_dim = self.backbone_s1.classifier[1].in_features
        self.backbone_s1.classifier = nn.Identity()
        self.backbone_s2.classifier = nn.Identity()

        if freeze_backbone:
            for backbone in (self.backbone_s1, self.backbone_s2):
                for parameter in backbone.parameters():
                    parameter.requires_grad = False

        self.att_s1 = ChannelAttention(self.feature_dim)
        self.att_s2 = ChannelAttention(self.feature_dim)
        self.fusion_fc = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    @staticmethod
    def _attend(features, attention):
        expanded = features.unsqueeze(-1).unsqueeze(-1)
        weights = attention(expanded).flatten(1)
        return features * weights

    def forward(self, s1, s2):
        f1 = self._attend(self.backbone_s1(s1), self.att_s1)
        f2 = self._attend(self.backbone_s2(s2), self.att_s2)
        return self.fusion_fc(torch.cat((f1, f2), dim=1))
