"""RGB + thermal fusion classifier.

Two EfficientNet-B0 branches (started from the trained single-modality classifiers) each give a
feature vector. Either image may be missing: ``has_rgb`` / ``has_thermal`` say which are present.

fusion = "attention": each branch feature is projected to a shared space; a small gate network
                      gives one weight per modality (softmax, a missing modality gets weight 0)
                      and the fused feature is the weighted sum. The weights are returned, so the
                      report can show which image the model relied on.
fusion = "concat"   : baseline; the two projected features are concatenated (a learned
                      placeholder stands in for a missing modality) and passed through an MLP.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class FusionNet(nn.Module):
    def __init__(self, n_classes: int, arch: str = "efficientnet_b0", fusion: str = "attention",
                 dim: int = 512, drop: float = 0.3):
        super().__init__()
        assert fusion in ("attention", "concat")
        self.fusion, self.dim = fusion, dim
        self.rgb = timm.create_model(arch, pretrained=False, num_classes=0)
        self.thermal = timm.create_model(arch, pretrained=False, num_classes=0)
        feat = self.rgb.num_features

        def proj():
            return nn.Sequential(nn.Linear(feat, dim), nn.LayerNorm(dim), nn.GELU())

        self.proj_rgb, self.proj_thermal = proj(), proj()
        if fusion == "attention":
            self.gate = nn.Sequential(nn.Linear(2 * dim, 128), nn.GELU(), nn.Linear(128, 2))
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, n_classes))
        else:
            self.missing = nn.Parameter(torch.zeros(2, dim))
            self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(dim, n_classes))

    def load_branches(self, rgb_state: dict, thermal_state: dict) -> None:
        """Start the two backbones from the single-modality classifiers (their heads are dropped)."""
        for branch, state in ((self.rgb, rgb_state), (self.thermal, thermal_state)):
            branch.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier.")})

    def forward(self, rgb, thermal, has_rgb, has_thermal, return_features: bool = False):
        """rgb, thermal: (B,3,H,W); has_*: (B,) bool, at least one True per sample."""
        m = torch.stack([has_rgb, has_thermal], dim=1)                     # (B, 2)
        p = torch.stack([self.proj_rgb(self.rgb(rgb)), self.proj_thermal(self.thermal(thermal))], dim=1)
        p = p * m.unsqueeze(-1)                                            # zero the missing branch
        if self.fusion == "attention":
            scores = self.gate(p.flatten(1)).float().masked_fill(~m, float("-inf"))
            alpha = scores.softmax(dim=1)                                  # (B, 2) modality weights
            fused = (alpha.unsqueeze(-1) * p.float()).sum(dim=1)
        else:
            alpha = m.float() / m.float().sum(dim=1, keepdim=True)
            p = torch.where(m.unsqueeze(-1), p.float(), self.missing.unsqueeze(0).expand_as(p).float())
            fused = self.head[:2](p.flatten(1))                            # hidden layer = feature
        logits = self.head(fused) if self.fusion == "attention" else self.head[2:](fused)
        return (logits, alpha, fused) if return_features else (logits, alpha)
