"""블록 단위 세그멘테이션 데이터셋의 공통 골격.

데이터셋들이 실제로 공유하는 것은 증강과 텐서 변환뿐이다. 블록을 어디서 어떻게
얻는지는 데이터셋마다 완전히 다르다 — 장면을 실행 중에 크롭할 수도 있고, S3DIS처럼 이미
4096점으로 잘린 블록을 읽기만 할 수도 있다. 그래서 이 기반 클래스는 얇게 둔다. 공유하지 않는 것을 억지로
끌어올리면 추상화가 두 구현 모두를 왜곡한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data import Dataset


class PointBlockDataset(Dataset, ABC):
    """하위 클래스는 블록 공급(``__len__``/``load_block``)만 구현한다.

    Args:
        num_points: 블록당 고정 점 수.
        augment: z축 회전 + 지터를 적용할지. 검증 세트에는 쓰지 않는다 — 에폭마다
            지표가 흔들린다.
        seed: index별 stateless RNG의 시드. DataLoader 워커(fork) 간 상관을 막는다.
    """

    def __init__(self, num_points: int, augment: bool = False, seed: int = 0):
        self.num_points = num_points
        self.augment = augment
        self.seed = seed

    @property
    def channels(self) -> int:
        """``load_block``이 돌려주는 ``x``의 채널 수.

        기본 3은 임의의 기본값이 아니라 ``load_block``이 이미 요구하는 하한이다 — 앞
        3채널이 좌표라는 계약뿐인 데이터셋은 정확히 3채널이다. 색상이나 정규화 좌표를
        더 싣는 하위 클래스가 덮어쓴다. 호출부(`train_seg.py`가 `model_kwargs.
        in_channels`와 대조)가 타입별 분기나 ``getattr`` 폴백을 쓰지 않게 여기 둔다.
        """
        return 3

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def load_block(self, index: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """블록 하나를 학습 입력 형태로 만든다.

        Returns:
            ``(x, labels)``. ``x``는 ``(num_points, C)`` float32이며 **앞 3채널은 반드시
            좌표**이고 정규화까지 끝난 상태다. ``labels``는 ``(num_points,)`` int64.
        """

    def __getitem__(self, index: int) -> dict:
        # index별 stateless RNG: 워커 간 상관/중복 증강 방지 + 재현성.
        rng = np.random.default_rng((self.seed, index))
        x, labels = self.load_block(index, rng)
        self._check_block(index, x, labels)
        if self.augment:
            x = self._augment(x, rng)
        return {"points": torch.from_numpy(x), "labels": torch.from_numpy(labels)}

    def _check_block(self, index: int, x: np.ndarray, labels: np.ndarray) -> None:
        """``load_block``이 문서화된 계약을 지켰는지 확인만 한다 — 배열은 건드리지 않는다.

        어기면 배치 collate나 첫 Conv1d에서 원인과 한참 떨어진 곳에서 죽는다. 크롭
        비용에 비하면 검사 비용은 보이지도 않으니 여기서 바로 잡는다.
        """
        if x.shape[0] != self.num_points:
            raise ValueError(
                f"load_block(index={index})이 점 {x.shape[0]}개를 돌려줬다 — "
                f"num_points={self.num_points}개여야 한다.")
        if x.dtype != np.float32:
            raise ValueError(
                f"load_block(index={index})의 points dtype이 {x.dtype}다 — "
                "float32여야 한다.")
        if labels.dtype != np.int64:
            raise ValueError(
                f"load_block(index={index})의 labels dtype이 {labels.dtype}다 — "
                "int64여야 한다.")
        if labels.shape != (self.num_points,):
            raise ValueError(
                f"load_block(index={index})의 labels shape이 {labels.shape}다 — "
                f"({self.num_points},)여야 한다.")

    def _augment(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """z축 회전 + 지터. **앞 3채널(좌표)에만** 적용한다.

        나머지 채널은 색상이나 방 기준 정규화 좌표라 회전 대상이 아니다. 정규화 좌표를
        같이 돌리면 좌표 쌍이 서로 어긋난다 — 그래서 S3DIS는 증강을 쓰지 않는다.
        """
        theta = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        xyz = x[:, :3] @ rot.T + rng.normal(0, 0.01, x[:, :3].shape).astype(np.float32)
        if x.shape[1] == 3:
            return xyz
        return np.concatenate([xyz, x[:, 3:]], axis=1)
