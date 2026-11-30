"""공유 MLP 블록 계약 — PointNet++의 SA와 Point Transformer가 함께 쓴다."""
import pytest
import torch

from pcseg.models.blocks import SharedMLP


def test_점별_공유_mlp는_채널만_바꾼다():
    x = torch.randn(2, 3, 64)                 # (B,C,N)
    assert SharedMLP([3, 64, 128])(x).shape == (2, 128, 64)


def test_그룹_텐서도_통과한다():
    """SA의 per-group 텐서는 (B,C,M,K) 4차원이다 — dim=2로 Conv2d 경로를 쓴다."""
    x = torch.randn(2, 6, 16, 8)
    assert SharedMLP([6, 32, 64], dim=2)(x).shape == (2, 64, 16, 8)


def test_last_act가_False면_마지막_층에_활성화가_없다():
    """logits를 내는 헤드는 ReLU가 붙으면 음수 로짓을 못 낸다."""
    torch.manual_seed(0)
    head = SharedMLP([8, 16, 4], last_act=False).eval()
    out = head(torch.randn(4, 8, 32) * 5.0)
    assert (out < 0).any()


def test_배치가_1이어도_돈다():
    """BatchNorm1d는 학습 모드에서 원소가 하나뿐이면 터진다 — 점 축이 있어 안전하다."""
    SharedMLP([3, 8]).train()(torch.randn(1, 3, 16))


def test_채널이_둘_미만이면_거부한다():
    with pytest.raises(ValueError):
        SharedMLP([16])


def test_모르는_dim은_거부한다():
    with pytest.raises(ValueError, match="dim"):
        SharedMLP([4, 8], dim=3)
