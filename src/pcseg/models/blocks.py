"""모델 공통 블록. 여러 백본이 나눠 쓰는 최소 단위만 둔다.

`SharedMLP`는 점(또는 그룹) 축을 건드리지 않고 채널만 바꾸는 공유 MLP다. PointNet++의
Set Abstraction 내부 per-group 모듈이 곧 PointNet(shared MLP + max pool)이라
같은 블록을 쓴다.
"""
from __future__ import annotations

from itertools import pairwise

from torch import nn


class SharedMLP(nn.Sequential):
    """채널 목록대로 쌓은 점별 공유 MLP.

    입력 축 수에 따라 Conv1d/BN1d(점별, `(B,C,N)`) 또는 Conv2d/BN2d(그룹별,
    `(B,C,M,K)`)를 쓴다. 그룹 텐서는 커널 1×1이라 이웃끼리 섞이지 않는다 — 섞는 것은
    뒤따르는 max pool의 몫이다.

    Args:
        channels: `[in, hidden..., out]`. 최소 두 개여야 한다.
        dim: 1이면 `(B,C,N)`, 2면 `(B,C,M,K)` 입력을 받는다.
        last_act: False면 마지막 층에 BN·ReLU를 붙이지 않는다 (logits 헤드용).

    Raises:
        ValueError: 채널이 두 개 미만이거나 dim이 1도 2도 아닐 때.
    """

    def __init__(self, channels: list[int], dim: int = 1, last_act: bool = True):
        if len(channels) < 2:
            raise ValueError(f"채널은 [in, out] 이상이어야 한다: {channels}")
        if dim not in (1, 2):
            raise ValueError(f"dim은 1 또는 2다: {dim}")
        conv = nn.Conv1d if dim == 1 else nn.Conv2d
        norm = nn.BatchNorm1d if dim == 1 else nn.BatchNorm2d

        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(pairwise(channels)):
            last = i == len(channels) - 2
            layers.append(conv(a, b, 1))
            if not (last and not last_act):
                layers += [norm(b), nn.ReLU(inplace=True)]
        super().__init__(*layers)
