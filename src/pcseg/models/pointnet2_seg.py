"""PointNet++ SSG 세그멘테이션 (Qi et al. 2017, arXiv:1706.02413).

Set Abstraction 3단으로 해상도를 줄이며 계층적 로컬 특징을 뽑고, Feature Propagation
3단으로 원 해상도까지 되돌린 뒤 점별 분류 헤드를 붙인다. MSG(multi-scale grouping)는
만들지 않는다 — 백본 간 비교에는 SSG로 충분하다.

계약: forward (B,N,in_channels) → (B,N,num_classes). 앞 3채널이 항상 좌표다.

기하 연산은 `ops.py`의 순수 PyTorch 구현만 쓴다(CUDA 확장 없음). 그룹 텐서 MLP는
`blocks.SharedMLP(dim=2)`, 점별 MLP는 `dim=1` 경로다.
"""
from __future__ import annotations

import torch
from torch import nn

from .blocks import SharedMLP
from .ops import ball_query, farthest_point_sample, index_points, knn


class SetAbstraction(nn.Module):
    """FPS 중심점 + ball query 그룹 + 공유 MLP + 이웃 max pool.

    그룹 특징은 `[이웃 − 중심 상대좌표, 이웃의 기존 특징]`이다. 상대좌표를 쓰므로
    그룹은 중심점 기준 국소 좌표계에서 학습된다.

    Args:
        npoint: 중심점 수.
        radius: ball query 반경.
        nsample: 그룹당 이웃 수.
        mlp: `[in, hidden..., out]` 채널. in은 3(상대좌표) + 입력 특징 채널이다.
    """

    def __init__(self, npoint: int, radius: float, nsample: int, mlp: list[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp = SharedMLP(mlp, dim=2)

    def forward(self, xyz: torch.Tensor,
                feat: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,N,3), (B,N,C) → 중심점 (B,M,3)과 그 특징 (B,M,C')."""
        idx = farthest_point_sample(xyz, self.npoint, anchor="centroid")   # (B,M)
        new_xyz = index_points(xyz, idx)                        # (B,M,3)
        group = ball_query(xyz, new_xyz, self.radius, self.nsample)   # (B,M,K)

        grouped = index_points(xyz, group) - new_xyz.unsqueeze(2)     # (B,M,K,3)
        if feat is not None:
            grouped = torch.cat([grouped, index_points(feat, group)], dim=-1)

        x = grouped.permute(0, 3, 1, 2)                         # (B,C_in,M,K)
        new_feat = self.mlp(x).max(dim=-1).values               # (B,C',M)
        return new_xyz, new_feat.transpose(1, 2)                # (B,M,C')


class FeaturePropagation(nn.Module):
    """역거리 가중 3-최근접 보간으로 상위 해상도 복원 + skip concat + 점별 MLP.

    Args:
        mlp: `[in, hidden..., out]`. in은 보간된 채널 + skip 특징 채널이다.
        k: 보간에 쓸 최근접 이웃 수. 논문 기본값 3.
    """

    def __init__(self, mlp: list[int], k: int = 3):
        super().__init__()
        self.k = k
        self.mlp = SharedMLP(mlp, dim=1)

    def interpolate(self, xyz: torch.Tensor, known_xyz: torch.Tensor,
                    known_feat: torch.Tensor) -> torch.Tensor:
        """역거리 가중 k-최근접 보간 → (B,N,C).

        논문 식 (2)의 지수는 **p=2**다 — 제곱거리의 역수를 쓴다. 1/d로 두면 보간이
        논문보다 뭉개지고, 그 차이는 256점을 4096점으로 되돌리는 마지막 FP에서 가장 크다.
        """
        idx = knn(known_xyz, self.k, query=xyz)                 # (B,N,k)
        neigh = index_points(known_xyz, idx)                    # (B,N,k,3)
        dist = (neigh - xyz.unsqueeze(2)).pow(2).sum(-1)        # (B,N,k) 제곱거리
        weight = 1.0 / dist.clamp_min(1e-8)
        weight = weight / weight.sum(dim=-1, keepdim=True)      # (B,N,k)
        return (index_points(known_feat, idx) * weight.unsqueeze(-1)).sum(dim=2)

    def forward(self, xyz: torch.Tensor, known_xyz: torch.Tensor,
                skip: torch.Tensor | None, known_feat: torch.Tensor) -> torch.Tensor:
        """(B,N,3) 목표점 / (B,M,3) 출처점 / (B,N,C_skip) / (B,M,C) → (B,N,C')."""
        interp = self.interpolate(xyz, known_xyz, known_feat)
        if skip is not None:
            interp = torch.cat([interp, skip], dim=-1)          # (B,N,C+C_skip)
        return self.mlp(interp.transpose(1, 2)).transpose(1, 2)


class PointNet2Seg(nn.Module):
    """PointNet++ SSG 세그멘테이션 백본.

    Args:
        num_classes: 출력 클래스 수.
        npoints: SA 3단의 중심점 수. 순수 PyTorch FPS는 npoint에 비례한 파이썬
            루프라, 테스트나 작은 블록에서는 이 값을 줄여 쓴다.
        radii: SA 3단의 ball query 반경.
        nsamples: SA 3단의 그룹 크기.
        in_channels: 입력 채널. 앞 3개는 좌표, 나머지는 특징으로 들어간다.
    """

    def __init__(self, num_classes: int,
                 npoints: tuple[int, int, int] = (1024, 256, 64),
                 radii: tuple[float, float, float] = (0.1, 0.2, 0.4),
                 nsamples: tuple[int, int, int] = (32, 32, 32),
                 in_channels: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        # mlp[0] = 3(상대좌표) + 입력 특징(in_channels - 3) = in_channels
        self.sa1 = SetAbstraction(npoints[0], radii[0], nsamples[0],
                                  [in_channels, 64, 64, 128])
        self.sa2 = SetAbstraction(npoints[1], radii[1], nsamples[1], [128 + 3, 128, 128, 256])
        self.sa3 = SetAbstraction(npoints[2], radii[2], nsamples[2], [256 + 3, 256, 256, 512])
        self.fp3 = FeaturePropagation([512 + 256, 256, 256])
        self.fp2 = FeaturePropagation([256 + 128, 256, 128])
        # 공식 `pointnet2_sem_seg`의 마지막 FP skip은 `l0_points`(RGB+정규화 좌표)지만
        # 여기서는 좌표 3채널만 쓴다 — 입력 채널 수와 무관하게 디코더 구조를 고정한다.
        self.fp1 = FeaturePropagation([128 + 3, 128, 128])
        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv1d(128, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B,N,in_channels) → (B,N,num_classes). 앞 3채널이 좌표다.

        Raises:
            ValueError: 입력 채널이 `in_channels`와 다를 때.
        """
        if x.size(-1) != self.in_channels:
            raise ValueError(
                f"입력 채널이 {x.size(-1)}인데 in_channels={self.in_channels}로 만들어졌다")
        xyz = x[..., :3]
        feat0 = x[..., 3:] if self.in_channels > 3 else None
        xyz1, feat1 = self.sa1(xyz, feat0)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        xyz3, feat3 = self.sa3(xyz2, feat2)

        up2 = self.fp3(xyz2, xyz3, feat2, feat3)
        up1 = self.fp2(xyz1, xyz2, feat1, up2)
        up0 = self.fp1(xyz, xyz1, xyz, up1)          # skip은 좌표 3채널 (현행 유지)
        return self.head(up0.transpose(1, 2)).transpose(1, 2)
