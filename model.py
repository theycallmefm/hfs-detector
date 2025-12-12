# model.py
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


def build_backbone(name: str, pretrained: bool = True):
    name = name.lower()

    def _resnet(factory, pretrained: bool):
        try:
            # NEW torchvision API
            weights_enum = getattr(models, factory.__name__.capitalize() + "_Weights")
            weights = weights_enum.IMAGENET1K_V1 if pretrained else None
            model = factory(weights=weights)
        except Exception:
            # OLD torchvision API
            model = factory(pretrained=pretrained)
        feat_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feat_dim

    if name == "resnet18":
        return _resnet(models.resnet18, pretrained)

    if name == "resnet34":
        return _resnet(models.resnet34, pretrained)

    if name == "resnet50":
        return _resnet(models.resnet50, pretrained)

    raise ValueError(f"Unknown backbone: {name}")



class AttentionFusion(nn.Module):
    """
    feats: [B, V, D] -> fused: [B, D], weights: [B, V]
    """
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.pool = nn.Linear(dim, 1)

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, _ = self.attn(feats, feats, feats, need_weights=False)
        x = self.norm(feats + attn_out)
        w = torch.softmax(self.pool(x).squeeze(-1), dim=1)  # [B,V]
        fused = (x * w.unsqueeze(-1)).sum(dim=1)            # [B,D]
        return fused, w


class MultiImageClassifier(nn.Module):
    """
    7 separate backbones (one per view).
    imgs: [B, V(=7), 3, H, W]
    """
    def __init__(self, cfg: Dict, num_classes: int):
        super().__init__()
        mcfg = cfg["model"]

        self.fusion_type = mcfg.get("fusion", "attention")
        backbone_name = mcfg.get("backbone", "resnet18")
        pretrained = bool(mcfg.get("pretrained", True))
        dropout = float(mcfg.get("dropout", 0.5))

        # Build 7 *independent* backbones
        self.num_views = len(cfg["data"]["image_order"])
        backbones = []
        feat_dim = None
        for _ in range(self.num_views):
            bb, d = build_backbone(backbone_name, pretrained=pretrained)
            backbones.append(bb)
            feat_dim = d if feat_dim is None else feat_dim
            if d != feat_dim:
                raise RuntimeError("Backbone feature dims mismatch (unexpected).")
        self.backbones = nn.ModuleList(backbones)
        self.feat_dim = feat_dim

        if self.fusion_type == "mean":
            self.fuser = None
            fused_dim = feat_dim

        elif self.fusion_type == "concat_mlp":
            self.fuser = nn.Sequential(
                nn.Linear(feat_dim * self.num_views, feat_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            )
            fused_dim = feat_dim

        elif self.fusion_type == "attention":
            heads = int(mcfg.get("attention", {}).get("num_heads", 4))
            self.fuser = AttentionFusion(dim=feat_dim, num_heads=heads, dropout=0.0)
            fused_dim = feat_dim

        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, imgs: torch.Tensor) -> Dict[str, torch.Tensor]:
        # imgs: [B,V,3,H,W]
        B, V, C, H, W = imgs.shape
        if V != self.num_views:
            raise ValueError(f"Expected V={self.num_views} views, got V={V}")

        feats = []
        for v in range(self.num_views):
            x = imgs[:, v]                    # [B,3,H,W]
            f = self.backbones[v](x)          # [B,D]
            feats.append(f)
        feats = torch.stack(feats, dim=1)     # [B,V,D]

        view_weights = None
        if self.fusion_type == "mean":
            fused = feats.mean(dim=1)

        elif self.fusion_type == "concat_mlp":
            fused = self.fuser(feats.reshape(B, -1))

        elif self.fusion_type == "attention":
            fused, view_weights = self.fuser(feats)

        logits = self.head(fused)

        out = {"logits": logits}
        if view_weights is not None:
            out["view_weights"] = view_weights
        return out
