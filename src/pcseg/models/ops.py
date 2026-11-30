"""점군 기하 연산 — 순수 PyTorch.

CUDA 확장(torch-cluster, pointops)에 의존하지 않는다. 블록당 4096점 규모에서 cdist +
topk로 속도가 충분하고, CUDA 확장은 wheel이 torch 버전에 묶여 환경 재현을 깨뜨린다.

모든 함수는 `(B, N, C)` 배치 우선 레이아웃을 쓴다 — `dgcnn_seg.py`의 자체 `knn`은
`(B, C, N)`에 음수 거리를 쓰므로 규약이 다르다.
"""
from __future__ import annotations

import torch


def _cdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """유클리드 거리 행렬 → (B,M,N). 행렬곱 경로를 쓰지 않는다.

    `torch.cdist`의 기본 경로는 점이 25개를 넘으면 `x² + y² − 2xy`로 계산하는데,
    float32에서 좌표가 크면 상쇄 오차가 커진다. mm 단위(1e4 규모) 좌표에서
    실측해 보면 **자기 자신과의 거리가 0이 아니게 나오고 kNN 순서가 뒤집혔다**
    (오프셋 1000, 2048점에서 8789개가 자기 자신을 첫 이웃으로 갖지 못했다).
    3차원 입력에서는 직접 계산이 오히려 빠르다.
    """
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B,N,C)에서 idx (B,...)가 가리키는 점을 모은다 → (B,...,C).

    Args:
        points: 모을 대상. 첫 축이 배치, 둘째 축이 점 인덱스다.
        idx: 배치별 점 인덱스. 차원 수는 자유이며 첫 축만 배치와 맞으면 된다.

    Returns:
        idx와 같은 형상 뒤에 채널 축이 붙은 텐서. 인덱싱이므로 points 쪽으로
        기울기가 그대로 흐른다.
    """
    b = points.shape[0]
    view = [b] + [1] * (idx.dim() - 1)
    batch = torch.arange(b, device=points.device).view(view).expand_as(idx)
    return points[batch, idx]


def _lex_rank(xyz: torch.Tensor) -> torch.Tensor:
    """좌표 사전순 순위 → (B,N) int64. 점 순서가 아니라 좌표로만 정해진다.

    FPS의 동점을 깨는 데 쓴다. `argmax`는 동점을 **가장 작은 인덱스**로 깨므로 점 순서를
    섞으면 다른 점이 뽑힌다 — 축 정렬 벽·바닥이 지배적인 실내 점군에서는 등거리 동점이
    드물지 않다. 좌표로 순위를 매기면 그 규칙이 순열에 불변해진다.

    좌표가 완전히 같은 점끼리는 순위가 갈리지 않지만, 그런 점은 서로 교환해도 기하가
    같으므로 문제가 되지 않는다.
    """
    order = torch.arange(xyz.shape[1], device=xyz.device).expand(xyz.shape[:2])
    for axis in (2, 1, 0):                       # z → y → x, 안정 정렬을 겹쳐 사전순을 만든다
        key = torch.gather(xyz[..., axis], 1, order)
        order = torch.gather(order, 1, key.argsort(dim=1, stable=True))
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(xyz.shape[1], device=xyz.device).expand_as(order))
    return rank


def _argmax_lex(score: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """score가 최대인 점 중 좌표 사전순이 가장 앞선 것을 고른다 → (B,)."""
    best = score.max(dim=-1, keepdim=True).values
    tie = score == best
    # 동점 후보 중 rank 최소. 후보가 아닌 곳은 절대 뽑히지 않도록 큰 값으로 밀어낸다.
    masked = torch.where(tie, rank, torch.full_like(rank, torch.iinfo(rank.dtype).max))
    return masked.argmin(dim=-1)


def farthest_point_sample(xyz: torch.Tensor, m: int,
                          anchor: str = "first") -> torch.Tensor:
    """FPS로 대표점 m개의 인덱스를 고른다 → (B,m).

    난수 시작점을 쓰지 않는다 — 같은 config를 두 번 돌린 결과가 달라지면 실험 비교가
    성립하지 않는다. 대신 시작점을 고르는 규약을 anchor로 노출한다.

    이미 뽑힌 점은 거리를 음수로 눌러 다시 뽑히지 않게 한다. 이 가드가 없으면 **중복
    좌표가 있을 때 같은 인덱스가 반복해서 나온다** — 블록 데이터셋은 점 수를 맞추려
    점을 복제하므로 흔한 입력이다.

    Args:
        xyz: (B,N,3) 좌표.
        m: 뽑을 점 수. N보다 크면 N으로 줄인다.
        anchor: 시작점 규약.

            - ``"first"``: 0번 점에서 시작한다. 논문 공식 구현에 가깝지만 **입력 점 순서에
              의존한다** — 점을 섞으면 다른 대표점 집합이 나온다.
            - ``"centroid"``: 무게중심에서 가장 먼 점에서 시작하고, 이후 매 단계의 동점도
              좌표 사전순으로 깬다. 선택이 기하로만 정해지므로 점 순서를 섞어도 같은
              집합이 나온다(순열 불변). 세그멘테이션 백본은 순열 불변이 계약이라
              이쪽을 쓴다. 좌표가 완전히 같은 점끼리만 어느 쪽이 뽑힐지 갈리는데,
              그 둘은 교환해도 기하가 같다.

    Returns:
        (B, min(m,N)) int64 인덱스. 배치마다 서로 다른 점을 가리킨다.

    Raises:
        ValueError: anchor가 "first"도 "centroid"도 아닐 때.
    """
    if anchor not in ("first", "centroid"):
        raise ValueError(f"anchor는 'first' 또는 'centroid'다: {anchor!r}")
    b, n, _ = xyz.shape
    m = min(m, n)
    invariant = anchor == "centroid"
    rank = _lex_rank(xyz) if invariant else None

    if invariant:
        center = xyz.mean(dim=1, keepdim=True)                    # (B,1,3)
        far = _argmax_lex((xyz - center).pow(2).sum(-1), rank)    # (B,)
    else:
        far = torch.zeros(b, dtype=torch.long, device=xyz.device)

    idx = torch.zeros(b, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        centroid = index_points(xyz, far.unsqueeze(1))            # (B,1,3)
        d = (xyz - centroid).pow(2).sum(-1)                       # (B,N)
        dist = torch.minimum(dist, d)
        # 뽑힌 점은 거리 -1로 눌러 재선택을 막는다. 중복 좌표(거리 0)보다 작아야 한다.
        dist.scatter_(1, far.unsqueeze(1), -1.0)
        far = _argmax_lex(dist, rank) if invariant else dist.argmax(dim=-1)
    return idx


def ball_query(xyz: torch.Tensor, centroids: torch.Tensor,
               radius: float, k: int) -> torch.Tensor:
    """centroids (B,M,3) 주변 반경 radius 안의 이웃 k개 인덱스 → (B,M,k).

    반경 안 점이 k개에 못 미치면 첫 번째 이웃으로 채운다 (PointNet++ 원 구현과 같다).
    패딩을 다른 값으로 바꾸면 SA의 max pool 결과가 달라지므로 규약을 지킨다.

    Args:
        xyz: (B,N,3) 이웃 후보 전체.
        centroids: (B,M,3) 질의 중심점.
        radius: 반경. 좌표와 같은 단위다.
        k: 그룹 크기. N보다 크면 N으로 줄인다.

    Returns:
        (B,M,min(k,N)) int64 인덱스. 반경 안 이웃만 거리 오름차순이고, 반경 밖 슬롯은
        최근접 이웃으로 대체되므로 전체가 정렬돼 있지는 않다. **반경 안에 이웃이 하나도
        없으면 전부 최근접 이웃으로 채워진다** — 빈 그룹은 max pool이 정의되지 않기 때문이다.
    """
    k = min(k, xyz.shape[1])
    d = _cdist(centroids, xyz)                                    # (B,M,N)
    near = d.topk(k, dim=-1, largest=False)
    idx = near.indices
    first = idx[..., :1].expand_as(idx)
    return torch.where(near.values <= radius, idx, first)


def knn(points: torch.Tensor, k: int,
        query: torch.Tensor | None = None) -> torch.Tensor:
    """query의 각 점에 대해 points 안에서 가장 가까운 k개 인덱스 → (B,M,k).

    query를 주지 않으면 points 자신을 질의로 쓴다(자기 자신이 첫 이웃이 된다).
    특징 공간에서도 좌표 공간에서도 같은 함수를 쓴다 — 거리는 유클리드다.

    Args:
        points: (B,N,C) 이웃 후보.
        k: 이웃 수. N보다 크면 N으로 줄인다.
        query: (B,M,C) 질의점. None이면 points.

    Returns:
        (B,M,min(k,N)) int64 인덱스. 거리 오름차순이다.
    """
    k = min(k, points.shape[1])
    q = points if query is None else query
    return _cdist(q, points).topk(k, dim=-1, largest=False).indices
