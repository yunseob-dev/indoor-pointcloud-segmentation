"""``PointBlockDataset`` ABC 자체의 계약 테스트.

실제 데이터셋 없이 다채널 증강 경로와 입력 검증을 확인하려고, 여기서는 일회용 하위 클래스로 ABC만 직접 몰아본다 — 앞 3채널만 증강되고
나머지 채널(색상·방 기준 정규화 좌표)은 비트 단위로 보존돼야 한다.
"""
import pytest

torch = pytest.importorskip("torch")

import numpy as np

from pcseg.data.base import PointBlockDataset


class _FakeBlockDataset(PointBlockDataset):
    """``load_block``이 주어진 배열을 그대로 돌려주는 최소 구현."""

    def __init__(self, x: np.ndarray, labels: np.ndarray, **kw):
        super().__init__(num_points=len(x), **kw)
        self._x = x
        self._labels = labels

    def __len__(self) -> int:
        return 1

    def load_block(self, index: int, rng: np.random.Generator):
        return self._x, self._labels


def _make_xyc(n=64, c=9):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(n, c)).astype(np.float32)
    labels = rng.integers(0, 9, n).astype(np.int64)
    return x, labels


def test_augment_leaves_extra_channels_bit_identical():
    """C > 3일 때 좌표만 바뀌고 4번째 채널부터는 손대지 않는다."""
    x, labels = _make_xyc(c=9)
    d = _FakeBlockDataset(x.copy(), labels, augment=True, seed=1)
    out = d[0]["points"].numpy()

    assert out.shape == x.shape
    assert out.dtype == np.float32
    # 비좌표 채널은 비트 단위로 동일해야 한다 (증강이 스쳐도 안 된다).
    np.testing.assert_array_equal(out[:, 3:], x[:, 3:])
    # 좌표는 실제로 바뀌어야 한다 — 아니면 _augment가 no-op여도 위 검증이 통과한다.
    assert not np.array_equal(out[:, :3], x[:, :3])


def test_augment_preserves_three_channel_shape():
    """C == 3 경로도 같은 계약(shape·dtype)을 지킨다."""
    x, labels = _make_xyc(c=3)
    out = _FakeBlockDataset(x.copy(), labels, augment=True, seed=1)[0]["points"].numpy()
    assert out.shape == x.shape and out.dtype == np.float32


def test_rejects_wrong_point_count():
    x, labels = _make_xyc(n=64, c=9)
    d = _FakeBlockDataset(x, labels, augment=False)
    d.num_points = 128  # load_block이 짧은 블록을 돌려주는 상황
    with pytest.raises(ValueError, match="128"):
        d[0]


def test_rejects_non_float32_points():
    x, labels = _make_xyc(c=9)
    d = _FakeBlockDataset(x.astype(np.float64), labels, augment=False)
    with pytest.raises(ValueError, match="float32"):
        d[0]


def test_channels_defaults_to_three_on_the_abc():
    """ABC가 `channels`를 제공해야 호출부가 `getattr(ds, "channels", 3)`을 쓰지 않는다."""
    x, labels = _make_xyc(c=3)
    assert _FakeBlockDataset(x, labels).channels == 3


def test_rejects_non_int64_labels():
    x, labels = _make_xyc(c=9)
    d = _FakeBlockDataset(x, labels.astype(np.int32), augment=False)
    with pytest.raises(ValueError, match="int64"):
        d[0]
