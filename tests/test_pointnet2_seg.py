"""PointNet++ SSG 세그멘테이션 백본 계약 — 형상 / 순열 등변성 / 기울기 / 경계 입력.

순수 PyTorch FPS는 npoint에 비례한 파이썬 루프라, 테스트는 작은 npoints로 만든다.
"""
import torch

from pcseg.models.ops import farthest_point_sample, index_points
from pcseg.models.pointnet2_seg import FeaturePropagation, PointNet2Seg

NPOINTS = (32, 16, 8)


def _model(num_classes: int = 5) -> PointNet2Seg:
    return PointNet2Seg(num_classes=num_classes, npoints=NPOINTS)


def test_forward는_점별_로짓을_준다():
    out = _model(num_classes=5)(torch.randn(2, 512, 3))
    assert out.shape == (2, 512, 5)


def test_중심점_선택은_점_순서에_흔들리지_않는다():
    """FPS 시작점이 기하로 정해져야 순열을 섞어도 같은 중심점 집합이 나온다.

    출력 비교(아래 등변성 테스트)는 학습 전 로짓 스케일이 작아 허용오차가 후하다 —
    순열 불변성의 실제 급소인 중심점 선택은 여기서 정확히 잡는다.
    """
    xyz = torch.randn(1, 200, 3)
    perm = torch.randperm(200)
    base = index_points(xyz, farthest_point_sample(xyz, 24, anchor="centroid"))
    shuffled = index_points(xyz[:, perm],
                            farthest_point_sample(xyz[:, perm], 24, anchor="centroid"))
    torch.testing.assert_close(shuffled, base)


def test_점_순서를_섞으면_출력도_같은_순서로_섞인다():
    """grouping 인덱싱이 틀리면 여기서 깨진다 — 중심점 선택까지 순열 불변이어야 한다."""
    model = _model().eval()
    xyz = torch.randn(1, 256, 3)
    perm = torch.randperm(256)
    with torch.no_grad():
        base = model(xyz)
        shuffled = model(xyz[:, perm])
    torch.testing.assert_close(shuffled, base[:, perm], atol=1e-4, rtol=1e-4)


def test_모든_파라미터에_기울기가_흐른다():
    model = _model()
    model(torch.randn(2, 256, 3)).pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name}의 기울기가 None이다"
        assert p.grad.abs().sum() > 0, f"{name}의 기울기가 전부 0이다"


def test_N이_첫_SA의_npoint보다_작아도_돈다():
    """FPS·ball query·knn 모두 N으로 잘리므로 희소 블록에서도 죽지 않아야 한다."""
    out = _model(num_classes=3)(torch.randn(2, 64, 3))
    assert out.shape == (2, 64, 3)


def test_batch가_1이어도_돈다():
    out = _model(num_classes=4)(torch.randn(1, 128, 3))
    assert out.shape == (1, 128, 4)


def test_num_classes를_키워드로_받는다():
    """레지스트리의 build_model이 num_classes= 로 넘긴다."""
    model = PointNet2Seg(num_classes=7, npoints=NPOINTS).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 128, 3)).shape == (1, 128, 7)


def test_보간_가중은_제곱거리의_역수다():
    """논문 식 (2)의 p=2. 1/d로 두면 보간이 뭉개지는데 형상 테스트로는 안 잡힌다.

    거리 1과 2인 두 이웃이면 p=2에서 0.8 / 0.2, p=1이면 0.667 / 0.333이다.
    """
    fp = FeaturePropagation([2, 2], k=2)
    known_xyz = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
    known_feat = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    xyz = torch.tensor([[[1.0, 0.0, 0.0]]])                 # 거리 1과 2

    interp = fp.interpolate(xyz, known_xyz, known_feat)     # (1,1,2)
    torch.testing.assert_close(interp[0, 0], torch.tensor([0.8, 0.2]), atol=1e-4, rtol=0)
