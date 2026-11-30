"""Point Transformer v1 세그멘테이션 백본 (Zhao et al., arXiv:2012.09164).

논문의 핵심 세 가지를 그대로 옮긴다.

1. **vector self-attention** — attention weight가 스칼라가 아니라 채널마다 하나씩
   있는 `(B,N,k,C)` 텐서다. 값은 원소별 곱으로 가중된다.
2. **subtraction relation** — `γ(φ(x_i) − ψ(x_j) + δ)`. 내적이 아니라 뺄셈으로
   관계를 만들고 MLP `γ`가 채널별 weight를 뱉는다.
3. **3D positional encoding** — 상대좌표 `p_i − p_j`를 MLP로 인코딩한 `δ`를
   attention 항과 value 양쪽에 더한다.

attention은 전역이 아니라 kNN 국소 이웃 위에서 계산하고, softmax는 이웃 축에 건다.
공식 구현의 `pointops` CUDA 커널은 쓰지 않는다 — `ops.py`의 순수 PyTorch
`farthest_point_sample` / `knn` / `index_points`만으로 CPU에서 전부 돈다.

규모는 논문(5단계, 32→512 채널)보다 줄여 4단계 인코더 + 대칭 디코더, `k=16`,
시작 채널 32를 기본값으로 둔다. 단계 수·채널·k는
모두 생성자 인자라 config에서 논문 규모로 키울 수 있다.

계약: `forward (B,N,in_channels) → (B,N,num_classes)`. 앞 3채널이 항상 좌표다.
"""
from __future__ import annotations

import torch
from torch import nn

from .blocks import SharedMLP
from .ops import farthest_point_sample, index_points, knn


class _PointLinear(nn.Module):
    """마지막 축이 채널인 `(B,...,C)` 텐서에 Linear+BN(+ReLU)을 건다.

    BN은 채널을 뺀 모든 축을 배치로 접어서(`(-1, C)`) 적용한다. 점·이웃 축을 대칭으로
    다루므로 점 순서를 바꿔도 통계가 같다 — 순열 등변성을 깨지 않는다.

    Args:
        in_c: 입력 채널.
        out_c: 출력 채널.
        act: False면 ReLU를 붙이지 않는다 (잔차 합 직전 층용).
    """

    def __init__(self, in_c: int, out_c: int, act: bool = True):
        super().__init__()
        self.fc = nn.Linear(in_c, out_c)
        self.bn = nn.BatchNorm1d(out_c)
        self.act = nn.ReLU(inplace=True) if act else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x)
        h = self.bn(h.reshape(-1, h.shape[-1])).reshape(h.shape)
        return h if self.act is None else self.act(h)


def _channel_mlp(in_c: int, hidden: int, out_c: int) -> nn.Sequential:
    """논문의 `δ`(위치 인코딩)와 `γ`(attention 생성)에 쓰는 2층 MLP."""
    return nn.Sequential(_PointLinear(in_c, hidden), nn.Linear(hidden, out_c))


class PointTransformerLayer(nn.Module):
    """논문 식 (2)(3)(4)의 vector self-attention 레이어.

    `y_i = Σ_{j∈N(i)} softmax_j(γ(φ(x_i) − ψ(x_j) + δ_ij) / √C) ⊙ (α(x_j) + δ_ij)`

    Args:
        channels: 입출력 채널 C. 안에서 채널 수를 바꾸지 않는다.
        k: kNN 이웃 수. 점 수보다 크면 `ops.knn`이 알아서 줄인다.
        attn_scale: pre-softmax 로짓을 √C로 나눈다. 논문에 없는 항이라 기본은 끈다.
    """

    def __init__(self, channels: int, k: int = 16, attn_scale: bool = False):
        super().__init__()
        self.k = k
        self.channels = channels
        self.attn_scale = attn_scale
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.delta = _channel_mlp(3, channels, channels)      # 위치 인코딩 δ
        self.gamma = _channel_mlp(channels, channels, channels)  # attention 생성 γ

    def attend(self, feat: torch.Tensor, xyz: torch.Tensor,
               nidx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """집계 결과와 attention weight를 함께 준다.

        테스트가 attention이 채널별(vector)인지 확인해야 해서 따로 뒀다. 공개
        `forward`는 집계 결과만 반환한다.

        Args:
            feat: `(B,N,C)` 점별 피처.
            xyz: `(B,N,3)` 좌표.
            nidx: `(B,N,k)` 미리 구한 이웃 인덱스. None이면 좌표 kNN으로 구한다.

        Returns:
            `(y, w)` — `y`는 `(B,N,C)`, `w`는 이웃 축으로 softmax를 건 `(B,N,k,C)`
            attention weight다. 마지막 축이 C인 것이 vector attention의 정의다.
        """
        if nidx is None:
            nidx = knn(xyz, self.k)
        q = self.to_q(feat).unsqueeze(2)                       # (B,N,1,C)
        key = index_points(self.to_k(feat), nidx)              # (B,N,k,C)
        val = index_points(self.to_v(feat), nidx)              # (B,N,k,C)
        rel = xyz.unsqueeze(2) - index_points(xyz, nidx)       # (B,N,k,3)
        delta = self.delta(rel)                                # (B,N,k,C)

        # 논문 식 (3)에는 스케일 항이 없다. attn_scale=True면 √C로 나눠 초기 softmax가
        # 덜 날카롭게 시작한다 — γ 마지막 층이 순수 Linear라 표현력은 그대로고 실효
        # 학습률만 달라진다. 기본은 끄고, 공개 수치와 벌어질 때 절제 축으로만 쓴다.
        logits = self.gamma(q - key + delta)
        if self.attn_scale:
            logits = logits * self.channels**-0.5
        w = torch.softmax(logits, dim=2)                       # 이웃 축 softmax
        return (w * (val + delta)).sum(dim=2), w

    def forward(self, feat: torch.Tensor, xyz: torch.Tensor,
                nidx: torch.Tensor | None = None) -> torch.Tensor:
        return self.attend(feat, xyz, nidx)[0]


class PointTransformerBlock(nn.Module):
    """논문 Fig.3(b)의 잔차 블록 — Linear → PointTransformerLayer → Linear → +skip."""

    def __init__(self, channels: int, k: int = 16, attn_scale: bool = False):
        super().__init__()
        self.fc_in = _PointLinear(channels, channels)
        self.attn = PointTransformerLayer(channels, k, attn_scale)
        self.fc_out = _PointLinear(channels, channels, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat: torch.Tensor, xyz: torch.Tensor,
                nidx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc_out(self.attn(self.fc_in(feat), xyz, nidx))
        return self.relu(feat + h)


class TransitionDown(nn.Module):
    """FPS 다운샘플 + kNN 국소 max pool (논문 §3.3).

    이웃 피처에 상대좌표를 붙여 MLP를 태우고 이웃 축으로 max를 친다. FPS·kNN·max
    모두 점 순서에 대칭이고 FPS도 `anchor="centroid"`(무게중심에서 가장 먼 점에서
    시작하고 동점은 좌표 사전순으로 깬다)라 다운샘플 뒤에도 순열 등변성이 유지된다.

    Args:
        in_c: 입력 채널.
        out_c: 출력 채널.
        k: 그룹 크기.
        stride: 점 수를 몇 분의 1로 줄일지. 결과가 0이 되지 않게 최소 1점은 남긴다.
    """

    def __init__(self, in_c: int, out_c: int, k: int = 16, stride: int = 4):
        super().__init__()
        self.k = k
        self.stride = stride
        self.mlp = _PointLinear(in_c + 3, out_c)

    def forward(self, feat: torch.Tensor,
                xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = xyz.shape[1]
        m = max(1, -(-n // self.stride))
        idx = farthest_point_sample(xyz, m, anchor="centroid")   # (B,M)
        new_xyz = index_points(xyz, idx)                       # (B,M,3)
        nidx = knn(xyz, self.k, query=new_xyz)                 # (B,M,k)
        rel = index_points(xyz, nidx) - new_xyz.unsqueeze(2)   # (B,M,k,3)
        grouped = torch.cat([index_points(feat, nidx), rel], dim=-1)
        return self.mlp(grouped).max(dim=2).values, new_xyz


class TransitionUp(nn.Module):
    """역거리 가중 kNN 보간 + skip 합 (논문 §3.3).

    거친 단계의 피처를 세밀한 단계 좌표로 보간해 올린 뒤 skip 연결과 더한다.

    Args:
        in_c: 거친 단계 채널.
        skip_c: skip 연결 채널.
        out_c: 출력 채널.
        k: 보간에 쓸 이웃 수.
    """

    def __init__(self, in_c: int, skip_c: int, out_c: int, k: int = 3):
        super().__init__()
        self.k = k
        self.fc_coarse = _PointLinear(in_c, out_c)
        self.fc_skip = _PointLinear(skip_c, out_c)

    def forward(self, feat: torch.Tensor, xyz: torch.Tensor,
                skip_feat: torch.Tensor, skip_xyz: torch.Tensor) -> torch.Tensor:
        nidx = knn(xyz, self.k, query=skip_xyz)                # (B,Nf,k)
        neigh = index_points(xyz, nidx)                        # (B,Nf,k,3)
        dist = (neigh - skip_xyz.unsqueeze(2)).norm(dim=-1).clamp_min(1e-8)
        w = (1.0 / dist)
        w = (w / w.sum(dim=-1, keepdim=True)).unsqueeze(-1)    # (B,Nf,k,1)
        interp = (index_points(self.fc_coarse(feat), nidx) * w).sum(dim=2)
        return interp + self.fc_skip(skip_feat)


class PointTransformerSeg(nn.Module):
    """Point Transformer v1 세그멘테이션 U-Net.

    Args:
        num_classes: 출력 클래스 수.
        channels: 단계별 채널. 길이가 곧 인코더 단계 수이고 디코더는 대칭이다.
            첫 단계는 다운샘플 없이 입력 해상도에서 돈다.
        k: attention·TransitionDown의 kNN 이웃 수.
        stride: 단계마다 점 수를 줄이는 비율.
        interp_k: TransitionUp 보간 이웃 수.
        in_channels: 입력 채널. 앞 3개는 좌표고, 나머지는 stem을 통해 특징으로만 들어간다.

    Raises:
        ValueError: 단계가 두 개 미만일 때 (U-Net이 성립하지 않는다).
    """

    def __init__(self, num_classes: int,
                 channels: tuple[int, ...] = (32, 64, 128, 256, 512),
                 k: int = 16, stride: int = 4, interp_k: int = 3,
                 attn_scale: bool = False, in_channels: int = 3):
        super().__init__()
        if len(channels) < 2:
            raise ValueError(f"단계는 두 개 이상이어야 한다: {channels}")
        self.channels = tuple(channels)
        self.k = k
        self.in_channels = in_channels

        self.stem = _PointLinear(in_channels, channels[0])
        self.enc_blocks = nn.ModuleList(
            PointTransformerBlock(c, k, attn_scale) for c in channels)
        self.downs = nn.ModuleList(
            TransitionDown(channels[i - 1], channels[i], k, stride)
            for i in range(1, len(channels)))
        self.ups = nn.ModuleList(
            TransitionUp(channels[i], channels[i - 1], channels[i - 1], interp_k)
            for i in range(1, len(channels)))
        self.dec_blocks = nn.ModuleList(
            PointTransformerBlock(channels[i - 1], k, attn_scale)
            for i in range(1, len(channels)))
        self.head = SharedMLP([channels[0], channels[0], num_classes], dim=1, last_act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B,N,in_channels) → (B,N,num_classes). 앞 3채널이 좌표다.

        Raises:
            ValueError: 입력 채널이 `in_channels`와 다를 때.
        """
        if x.size(-1) != self.in_channels:
            raise ValueError(
                f"입력 채널이 {x.size(-1)}인데 in_channels={self.in_channels}로 만들어졌다")
        xyz = x[..., :3]
        # 해상도마다 이웃 인덱스를 한 번만 구해 인코더·디코더 블록이 함께 쓴다.
        # 매 블록에서 다시 구하면 최고 해상도에서 (B,N,N) 거리 행렬을 두 번 만든다.
        # 이웃·위치 인코딩은 좌표만 쓴다 — 색상이 섞이면 "색이 비슷한 점"이 이웃이 된다.
        nidx = knn(xyz, self.k)
        feat = self.enc_blocks[0](self.stem(x), xyz, nidx)
        skips: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [(feat, xyz, nidx)]
        for down, block in zip(self.downs, self.enc_blocks[1:], strict=True):
            feat, xyz = down(feat, xyz)
            nidx = knn(xyz, self.k)
            feat = block(feat, xyz, nidx)
            skips.append((feat, xyz, nidx))

        for i in reversed(range(len(self.ups))):
            skip_feat, skip_xyz, skip_nidx = skips[i]
            feat = self.ups[i](feat, xyz, skip_feat, skip_xyz)
            xyz = skip_xyz
            feat = self.dec_blocks[i](feat, xyz, skip_nidx)
        return self.head(feat.transpose(1, 2)).transpose(1, 2)
