"""Point Transformer v1 세그멘테이션 백본 계약.

CPU에서 몇 초 안에 끝나야 하므로 점 수·채널을 최소로 줄여 쓴다 — 규모를 키우는 건
학습 실험의 몫이고, 여기서 볼 것은 형상·순열 등변성·기울기 흐름 같은 계약이다.
"""
import pytest
import torch

from pcseg.models.point_transformer_seg import PointTransformerLayer, PointTransformerSeg

# 테스트용 축소 규모. 논문 규모(32→512, 5단계)는 CPU 단위 테스트에 너무 무겁다.
TINY = {"channels": (8, 16, 32), "k": 8, "stride": 4}


def _model(num_classes: int = 5, **kwargs) -> PointTransformerSeg:
    return PointTransformerSeg(num_classes=num_classes, **(TINY | kwargs))


def test_forward는_점마다_클래스_로짓을_준다():
    out = _model(num_classes=7)(torch.randn(2, 256, 3))
    assert out.shape == (2, 256, 7)


def test_점_순서를_섞으면_출력도_같은_순서로_섞인다():
    """TransitionDown이 centroid 앵커 FPS를 쓰므로 0번 점까지 섞어도 등변이어야 한다.

    FPS 시작점이 무게중심에서 가장 먼 점(기하로만 정해지는 점)이고, kNN·max pool·
    softmax 집계는 전부 이웃 순서에 대칭이다. 깨진다면 grouping 인덱싱이 잘못된 것이다.
    """
    torch.manual_seed(0)
    model = _model().eval()
    xyz = torch.randn(1, 128, 3)
    perm = torch.randperm(128)

    with torch.no_grad():
        out = model(xyz)
        permuted = model(xyz[:, perm])
    torch.testing.assert_close(permuted, out[:, perm], atol=1e-4, rtol=1e-4)


def test_backward가_모든_파라미터에_기울기를_흘린다():
    torch.manual_seed(0)
    model = _model()
    model(torch.randn(2, 128, 3)).sum().backward()

    dead = [n for n, p in model.named_parameters()
            if p.grad is None or not p.grad.abs().sum() > 0]
    assert dead == []


def test_attention은_채널별_벡터다():
    """스칼라 attention이면 마지막 축이 1이거나 아예 없다 — 논문은 채널마다 하나다."""
    layer = PointTransformerLayer(channels=16, k=4)
    feat, xyz = torch.randn(2, 32, 16), torch.randn(2, 32, 3)

    y, w = layer.attend(feat, xyz)
    assert w.shape == (2, 32, 4, 16)
    assert y.shape == (2, 32, 16)
    # 이웃 축으로 softmax를 걸었으므로 채널마다 이웃 합이 1이다.
    torch.testing.assert_close(w.sum(dim=2), torch.ones(2, 32, 16))


def test_attention은_공개_forward에서는_피처만_준다():
    layer = PointTransformerLayer(channels=8, k=4)
    out = layer(torch.randn(1, 16, 8), torch.randn(1, 16, 3))
    assert out.shape == (1, 16, 8)


def test_점이_마지막_다운샘플_단계보다_적어도_돈다():
    """N=32면 32→8→2로 줄어 마지막 단계 점 수가 k보다 작다 — 클램프가 받아내야 한다."""
    out = _model()(torch.randn(2, 32, 3))
    assert out.shape == (2, 32, 5)


def test_batch가_1이어도_돈다():
    out = _model()(torch.randn(1, 128, 3))
    assert out.shape == (1, 128, 5)


def test_단계가_하나면_거부한다():
    with pytest.raises(ValueError):
        PointTransformerSeg(num_classes=3, channels=(8,))
