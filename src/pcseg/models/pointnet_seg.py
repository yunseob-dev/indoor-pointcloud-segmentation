"""PointNet 세그멘테이션 (Qi et al. 2017의 seg 변형).

trunk: 점별 공유 MLP로 로컬 피처 → 전역 max-pool로 글로벌 피처.
seg 헤드: 로컬(64) + 글로벌(1024) concat → 점별 Conv1d MLP → per-point logits.
글로벌 BN1d를 피해(점별 Conv1d/BN1d만) batch=1에서도 안전하게 설계.
계약: forward (B,N,in_channels) → (B,N,num_classes). 앞 3채널이 항상 좌표다.
"""
from __future__ import annotations

import torch
from torch import nn


class _TNet(nn.Module):
    """입력 정렬용 3×3 행렬 예측 (항등 근처 초기화). input_transform=True일 때만 사용."""
    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k
        self.enc = nn.Sequential(
            nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, k * k))

    def forward(self, x):                         # x: (B,k,N)
        b = x.size(0)
        feat = self.enc(x).max(dim=2).values
        mat = self.head(feat) + torch.eye(self.k, device=x.device).flatten()
        return mat.view(b, self.k, self.k)


class PointNetSeg(nn.Module):
    def __init__(self, num_classes: int, input_transform: bool = False,
                 in_channels: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.input_tnet = _TNet(3) if input_transform else None
        self.local = nn.Sequential(
            nn.Conv1d(in_channels, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU())      # (B,64,N)
        self.glob = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU())  # (B,1024,N)
        self.head = nn.Sequential(
            nn.Conv1d(64 + 1024, 512, 1), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Conv1d(512, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, num_classes, 1))                           # (B,C,N)

    def forward(self, points):                    # (B,N,in_channels)
        if points.size(-1) != self.in_channels:
            raise ValueError(
                f"입력 채널이 {points.size(-1)}인데 "
                f"in_channels={self.in_channels}로 만들어졌다")
        x = points.transpose(1, 2)                # (B,in_channels,N)
        if self.input_tnet is not None:
            # T-Net은 좌표 정렬용이다 — 색상·정규화 좌표에 3×3 행렬을 곱하지 않는다.
            xyz = torch.bmm(self.input_tnet(x[:, :3]), x[:, :3])
            x = xyz if x.size(1) == 3 else torch.cat([xyz, x[:, 3:]], dim=1)
        local = self.local(x)                     # (B,64,N)
        g = self.glob(local).max(dim=2, keepdim=True).values  # (B,1024,1)
        g = g.expand(-1, -1, local.size(2))       # (B,1024,N)
        feat = torch.cat([local, g], dim=1)       # (B,1088,N)
        return self.head(feat).transpose(1, 2)    # (B,N,num_classes)
