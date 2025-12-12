# model.py
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path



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
    Dict-based input:
      imgs_dict: Dict[str, Tensor[B,3,H,W]]  keys like "neutral","smile",...
    """
    def __init__(self, cfg: Dict, num_classes: int):
        super().__init__()
        mcfg = cfg["model"]

        self.fusion_type = mcfg.get("fusion", "attention")
        backbone_name = mcfg.get("backbone", "resnet18")
        pretrained = bool(mcfg.get("pretrained", True))
        dropout = float(mcfg.get("dropout", 0.5))

        self.view_keys = [Path(p).stem for p in cfg["data"]["image_order"]]
        self.num_views = len(self.view_keys)

        # Build independent backbones in a ModuleDict (keyed by view name)
        self.backbones = nn.ModuleDict()
        feat_dim = None
        for k in self.view_keys:
            bb, d = build_backbone(backbone_name, pretrained=pretrained)
            self.backbones[k] = bb
            feat_dim = d if feat_dim is None else feat_dim
            if d != feat_dim:
                raise RuntimeError("Backbone feature dims mismatch (unexpected).")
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

    def forward(self, imgs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        imgs_dict: {key: [B,3,H,W]}
        """
        # ensure keys exist
        missing = [k for k in self.view_keys if k not in imgs_dict]
        if missing:
            raise KeyError(f"Missing views in input dict: {missing}")

        feats = []
        B = None
        for k in self.view_keys:
            x = imgs_dict[k]                 # [B,3,H,W]
            if B is None:
                B = x.shape[0]
            f = self.backbones[k](x)         # [B,D]
            feats.append(f)

        feats = torch.stack(feats, dim=1)    # [B,V,D]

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

