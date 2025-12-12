# losses.py
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LossManager:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.w = cfg["loss"]["loss_weights"]
        self.label_smoothing = float(cfg["loss"].get("label_smoothing", 0.0))
        self.focal_gamma = float(cfg["loss"].get("focal_gamma", 2.0))

        self.ce = nn.CrossEntropyLoss()

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # standard focal on CE prob
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.focal_gamma) * ce
        return loss.mean()

    def label_smoothing_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # simple label smoothing implementation
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.label_smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))

    def __call__(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        targets = batch["labels"]

        losses: Dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=logits.device)

        if self.w.get("ce", 0.0) > 0:
            l = self.ce(logits, targets)
            losses["loss_ce"] = l
            total = total + float(self.w["ce"]) * l

        if self.w.get("label_smoothing_ce", 0.0) > 0:
            l = self.label_smoothing_ce(logits, targets)
            losses["loss_label_smoothing_ce"] = l
            total = total + float(self.w["label_smoothing_ce"]) * l

        if self.w.get("focal", 0.0) > 0:
            l = self.focal_loss(logits, targets)
            losses["loss_focal"] = l
            total = total + float(self.w["focal"]) * l

        losses["loss_total"] = total
        return losses
