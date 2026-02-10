from __future__ import annotations

import torch
import torch.nn as nn
import timm


class AuxModel(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        f = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(f),
            nn.Linear(f, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)


class MainModel(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        f = self.backbone.num_features
        self.tab = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(f + 64),
            nn.Linear(f + 64, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 5),
        )

    def forward(self, x_img, x_tab):
        feat = self.backbone(x_img)
        t = self.tab(x_tab)
        z = torch.cat([feat, t], dim=1)
        return self.head(z)
