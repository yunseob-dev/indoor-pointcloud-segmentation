"""세그멘테이션 태스크: per-point CrossEntropy(ignore_index) + mIoU/accuracy."""
from __future__ import annotations

import torch


class SegmentationTask:
    def __init__(self, num_classes: int, ignore_index: int = 255,
                 class_weights: list[float] | None = None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        # weight는 logits와 같은 device로 옮겨야 하므로 입력값만 보관하고 compute_loss에서 정렬.
        self.weight = (torch.tensor(class_weights, dtype=torch.float32)
                       if class_weights else None)
        self.reset()

    def collate(self, samples: list) -> dict:
        points = torch.stack([s["points"] for s in samples])          # (B,N,3)
        labels = torch.stack([s["labels"] for s in samples]).long()   # (B,N)
        return {"points": points, "labels": labels}

    def compute_loss(self, logits, batch: dict):
        # logits (B,N,C) → (B*N,C), labels (B,N) → (B*N,)
        c = logits.shape[-1]
        w = self.weight.to(logits.device) if self.weight is not None else None
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, c), batch["labels"].reshape(-1),
            weight=w, ignore_index=self.ignore_index)

    def update_metrics(self, logits, batch: dict) -> None:
        pred = logits.argmax(dim=-1).reshape(-1)
        gt = batch["labels"].reshape(-1)
        valid = gt != self.ignore_index
        pred, gt = pred[valid], gt[valid]
        self.correct += (pred == gt).sum().item()
        self.total += gt.numel()
        for cls in range(self.num_classes):
            p, g = pred == cls, gt == cls
            self.inter[cls] += (p & g).sum().item()
            self.union[cls] += (p | g).sum().item()

    def summarize(self) -> dict:
        ious = [self.inter[c] / self.union[c] for c in range(self.num_classes)
                if self.union[c] > 0]
        miou = sum(ious) / len(ious) if ious else 0.0
        return {"mIoU": miou, "acc": self.correct / self.total if self.total else 0.0}

    def reset(self) -> None:
        self.correct = self.total = 0
        self.inter = [0] * self.num_classes
        self.union = [0] * self.num_classes
