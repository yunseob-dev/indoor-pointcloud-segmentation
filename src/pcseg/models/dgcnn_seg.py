"""DGCNN 세그멘테이션 (Wang et al. 2019의 seg 변형).

trunk: knn/EdgeConv. seg 헤드: 멀티스케일 점별 피처 +
전역 max(확장) concat → 점별 Conv1d MLP → per-point logits.
계약: forward (B,N,in_channels) → (B,N,num_classes). 앞 3채널이 항상 좌표다.
"""
from __future__ import annotations

import torch
from torch import nn


def knn(x, k):                                       # x: (B,C,N)
    k = min(k, x.size(2))                             # N<k 방어 (topk out-of-range 방지)
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    dist = -xx - inner - xx.transpose(2, 1)
    return dist.topk(k=k, dim=-1).indices             # (B,N,k)


def get_graph_feature(x, k, knn_src=None):            # x: (B,C,N)
    """이웃을 어디서 구할지 분리한다.

    첫 EdgeConv는 입력에 색상·정규화 좌표가 섞여 있어 그대로 kNN을 걸면 "색이 비슷한
    점"이 이웃이 된다. 좌표만 넘겨 기하학적 이웃을 쓰게 한다. 깊은 층은 특징 공간에서
    이웃을 다시 구하는 것이 DGCNN의 설계이므로 knn_src를 주지 않는다.
    """
    B, C, N = x.shape
    idx = knn(x if knn_src is None else knn_src, k)
    k = idx.size(-1)                                  # knn이 N<k면 줄여서 반환 → 실제 k 사용
    idx_base = torch.arange(0, B, device=x.device).view(-1, 1, 1) * N
    idx = (idx + idx_base).view(-1)
    x_t = x.transpose(2, 1).contiguous()
    neigh = x_t.view(B * N, C)[idx].view(B, N, k, C)
    x_rep = x_t.view(B, N, 1, C).repeat(1, 1, k, 1)
    feat = torch.cat([neigh - x_rep, x_rep], dim=3)
    return feat.permute(0, 3, 1, 2).contiguous()      # (B,2C,N,k)


class EdgeConv(nn.Module):
    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(2 * in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.2))

    def forward(self, x, knn_src=None):
        x = get_graph_feature(x, self.k, knn_src)
        return self.conv(x).max(dim=-1).values        # (B,out,N)


class DGCNNSeg(nn.Module):
    def __init__(self, num_classes: int, k: int = 20, in_channels: int = 3,
                 knn_source: tuple[int, int] = (0, 3)):
        """Args:
            knn_source: 첫 EdgeConv가 이웃을 잡을 때 볼 채널 구간 ``[start, stop)``.
                기본 ``(0, 3)``은 좌표다. S3DIS 공식 semseg 구성은 방 정규화 좌표
                ``(6, 9)``를 쓴다 — 어느 쪽이 나은지는 실측 대상이라 config로 연다.
        """
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        # 길이를 먼저 본다 — 3-튜플을 흘려보내면 뒤 원소가 조용히 버려진다.
        if len(knn_source) != 2:
            raise ValueError(f"knn_source는 [start, stop) 두 원소여야 한다: {knn_source}")
        if not 0 <= knn_source[0] < knn_source[1] <= in_channels:
            raise ValueError(
                f"knn_source {knn_source}가 in_channels={in_channels} 범위를 벗어난다")
        self.knn_source = tuple(knn_source)
        self.edge1 = EdgeConv(in_channels, 64, k)
        self.edge2 = EdgeConv(64, 64, k)
        self.edge3 = EdgeConv(64, 128, k)
        self.emb = nn.Sequential(
            nn.Conv1d(64 + 64 + 128, 1024, 1, bias=False),
            nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))
        self.head = nn.Sequential(
            nn.Conv1d(1024 + 64 + 64 + 128, 512, 1, bias=False),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.5),
            nn.Conv1d(512, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Conv1d(256, num_classes, 1))

    def forward(self, points):                        # (B,N,in_channels)
        if points.size(-1) != self.in_channels:
            raise ValueError(
                f"입력 채널이 {points.size(-1)}인데 "
                f"in_channels={self.in_channels}로 만들어졌다")
        x = points.transpose(1, 2)                    # (B,in_channels,N)
        s0, s1 = self.knn_source
        x1 = self.edge1(x, knn_src=x[:, s0:s1])       # 첫 층만 기하 이웃을 강제한다
        x2 = self.edge2(x1)
        x3 = self.edge3(x2)
        multi = torch.cat([x1, x2, x3], dim=1)        # (B,256,N)
        g = self.emb(multi).max(dim=-1, keepdim=True).values.expand(-1, -1, x.size(2))
        feat = torch.cat([g, multi], dim=1)           # (B,1280,N)
        return self.head(feat).transpose(1, 2)        # (B,N,num_classes)
