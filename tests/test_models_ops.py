"""점군 기하 연산 계약 — 순수 PyTorch fps / ball_query / knn / index_points."""
import torch

from pcseg.models.ops import ball_query, farthest_point_sample, index_points, knn


def test_fps는_요청한_개수만큼_서로_다른_인덱스를_준다():
    xyz = torch.randn(2, 128, 3)
    idx = farthest_point_sample(xyz, 32)
    assert idx.shape == (2, 32)
    for b in range(2):
        assert len(set(idx[b].tolist())) == 32


def test_fps는_결정적이다():
    """첫 점을 0번으로 고정하므로 시드와 무관하게 같은 입력은 같은 결과다."""
    xyz = torch.randn(1, 64, 3)
    assert torch.equal(farthest_point_sample(xyz, 16), farthest_point_sample(xyz, 16))


def test_fps는_m이_N보다_크면_N으로_줄인다():
    idx = farthest_point_sample(torch.randn(1, 8, 3), 32)
    assert idx.shape == (1, 8)


def test_ball_query_이웃은_반경_안에_있다():
    """이웃이 넉넉한 조밀 클러스터라 패딩 면제 없이 전부 반경 안이어야 한다."""
    torch.manual_seed(0)
    xyz = torch.randn(1, 256, 3) * 0.05                 # 반경 0.5 안에 전부 들어온다
    idx = ball_query(xyz, xyz[:, :16], radius=0.5, k=8)
    d = (index_points(xyz, idx) - xyz[:, :16].unsqueeze(2)).norm(dim=-1)
    assert (d <= 0.5 + 1e-5).all()


def test_ball_query는_반경_안이_비면_최근접점을_준다():
    """이웃이 하나도 없으면 최근접점으로 채운다 — 반경 밖이라도 그렇다.

    빈 그룹을 만들면 SA의 max pool이 정의되지 않는다. 대신 이 경우 상대좌표가 커져
    특징이 뭉개지는 것을 감수한다 — 원 구현과 같은 절충이다.
    """
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]])
    far = torch.tensor([[[50.0, 0.0, 0.0]]])
    idx = ball_query(xyz, far, radius=1.0, k=2)
    assert idx.unique().numel() == 1                    # 전부 같은 최근접점으로 패딩


def test_ball_query_첫_이웃은_자기_자신이다():
    """centroid가 xyz의 부분집합이면 거리 0인 자기 자신이 가장 가깝다."""
    xyz = torch.randn(1, 64, 3)
    idx = ball_query(xyz, xyz[:, :8], radius=10.0, k=4)
    assert torch.equal(idx[0, :, 0], torch.arange(8))


def test_knn은_자기_자신을_가장_가까운_이웃으로_준다():
    feat = torch.randn(1, 32, 8)
    idx = knn(feat, k=4)                                # (1,32,4)
    assert torch.equal(idx[..., 0], torch.arange(32).unsqueeze(0))


def test_knn은_k가_N보다_크면_N으로_줄인다():
    idx = knn(torch.randn(1, 5, 4), k=20)
    assert idx.shape[-1] == 5


def test_knn은_다른_점집합_사이도_찾는다():
    """FeaturePropagation의 보간은 질의점과 참조점이 서로 다르다."""
    ref = torch.randn(2, 40, 3)
    query = torch.randn(2, 10, 3)
    idx = knn(ref, k=3, query=query)
    assert idx.shape == (2, 10, 3)
    d = (index_points(ref, idx) - query.unsqueeze(2)).norm(dim=-1)
    assert (d.diff(dim=-1) >= -1e-5).all()              # 가까운 순으로 정렬돼 있다


def test_index_points는_배치별로_모은다():
    pts = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    idx = torch.tensor([[4, 0], [1, 3]])
    out = index_points(pts, idx)
    assert out.shape == (2, 2, 3)
    torch.testing.assert_close(out[0, 0], pts[0, 4])
    torch.testing.assert_close(out[1, 1], pts[1, 3])


def test_index_points는_4차원_인덱스도_받는다():
    pts = torch.randn(2, 16, 3)
    idx = torch.randint(0, 16, (2, 4, 5))
    assert index_points(pts, idx).shape == (2, 4, 5, 3)


def test_연산들은_기울기를_통과시킨다():
    """grouping이 gather로 구현돼야 한다 — 인덱스 경로에서 기울기가 끊기면 안 된다."""
    xyz = torch.randn(1, 32, 3, requires_grad=True)
    out = index_points(xyz, knn(xyz.detach(), k=4)).sum()
    out.backward()
    assert xyz.grad is not None and xyz.grad.abs().sum() > 0


def test_centroid_앵커_fps는_점_순서에_불변이다():
    """세그멘테이션 백본의 순열 불변성이 여기에 달려 있다 — 시작점이 기하로만 정해진다."""
    xyz = torch.randn(2, 128, 3)
    perm = torch.randperm(128)
    base = index_points(xyz, farthest_point_sample(xyz, 16, anchor="centroid"))
    shuffled = index_points(xyz[:, perm],
                            farthest_point_sample(xyz[:, perm], 16, anchor="centroid"))
    torch.testing.assert_close(shuffled, base)


def test_first_앵커는_0번_점에서_시작한다():
    idx = farthest_point_sample(torch.randn(2, 32, 3), 4)
    assert (idx[:, 0] == 0).all()


def test_모르는_앵커는_거부한다():
    import pytest
    with pytest.raises(ValueError, match="anchor"):
        farthest_point_sample(torch.randn(1, 8, 3), 2, anchor="random")


def test_중복_좌표에서도_서로_다른_인덱스를_준다():
    """블록 데이터셋은 점 수를 맞추려 점을 복제한다 — 흔한 입력이다."""
    p = torch.randn(1, 5, 3)
    xyz = torch.cat([p, p], dim=1)
    for anchor in ("first", "centroid"):
        idx = farthest_point_sample(xyz, 8, anchor=anchor)
        assert len(set(idx[0].tolist())) == 8, anchor


def test_centroid_앵커는_등거리_동점에서도_불변이다():
    """축 정렬 구조가 지배적인 실내 점군은 등거리 동점이 흔하다.

    argmax는 동점을 최소 인덱스로 깨므로, 좌표 사전순으로 깨지 않으면 여기서 무너진다.
    """
    cube = torch.tensor([[[x, y, z] for x in (-1.0, 1.0)
                          for y in (-1.0, 1.0) for z in (-1.0, 1.0)]])
    for _ in range(5):
        perm = torch.randperm(8)
        base = index_points(cube, farthest_point_sample(cube, 4, anchor="centroid"))
        shuffled = index_points(cube[:, perm],
                                farthest_point_sample(cube[:, perm], 4, anchor="centroid"))
        torch.testing.assert_close(shuffled.sort(dim=1).values, base.sort(dim=1).values)


def test_격자_점군에서도_centroid_앵커가_불변이다():
    grid = torch.stack(torch.meshgrid(torch.arange(4.0), torch.arange(4.0),
                                      torch.arange(2.0), indexing="ij"), dim=-1)
    grid = grid.reshape(1, -1, 3)
    perm = torch.randperm(grid.shape[1])
    base = index_points(grid, farthest_point_sample(grid, 6, anchor="centroid"))
    shuffled = index_points(grid[:, perm],
                            farthest_point_sample(grid[:, perm], 6, anchor="centroid"))
    torch.testing.assert_close(shuffled.sort(dim=1).values, base.sort(dim=1).values)


def test_큰_좌표에서도_자기_자신이_첫_이웃이다():
    """mm 단위 좌표는 1e4 규모가 된다. cdist의 행렬곱 경로는 이 스케일에서 무너진다 —
    실측에서 오프셋 1000, 2048점 중 8789개가 자기 자신을 첫 이웃으로 갖지 못했다."""
    torch.manual_seed(0)
    for offset in (0.0, 1_000.0, 10_000.0):
        xyz = torch.randn(1, 512, 3) + offset
        idx = knn(xyz, k=3)
        assert torch.equal(idx[0, :, 0], torch.arange(512)), offset


def test_ball_query도_큰_좌표에서_경계_판정이_흔들리지_않는다():
    xyz = torch.randn(1, 512, 3) + 10_000.0
    idx = ball_query(xyz, xyz[:, :8], radius=1e-3, k=4)
    assert torch.equal(idx[0, :, 0], torch.arange(8))   # 자기 자신이 반경 안에 있다
