import pytest

torch = pytest.importorskip("torch")

from pcseg.models.pointnet_seg import PointNetSeg


def test_pointnet_seg_forward_shape():
    m = PointNetSeg(num_classes=10, input_transform=False)
    m.train()
    out = m(torch.randn(2, 256, 3))   # (B,N,3), batch>=2로 BN 안전
    assert out.shape == (2, 256, 10)

def test_pointnet_seg_backward_runs():
    m = PointNetSeg(num_classes=10, input_transform=False)
    out = m(torch.randn(2, 128, 3))
    out.sum().backward()  # 그래디언트 흐름 확인


from pcseg.models.dgcnn_seg import DGCNNSeg


def test_dgcnn_seg_forward_shape():
    m = DGCNNSeg(num_classes=10, k=8)   # 작은 k로 스모크
    m.train()
    out = m(torch.randn(2, 128, 3))
    assert out.shape == (2, 128, 10)

def test_dgcnn_seg_backward_runs():
    m = DGCNNSeg(num_classes=10, k=8)
    m(torch.randn(2, 64, 3)).sum().backward()

def test_dgcnn_seg_handles_n_less_than_k():
    m = DGCNNSeg(num_classes=5, k=16); m.train()
    out = m(torch.randn(2, 8, 3))   # N=8 < k=16 → knn이 N으로 줄여야 함
    assert out.shape == (2, 8, 5)


# --- 입력 채널 확장 (S3DIS 9채널) ------------------------------------------

from pcseg.models import MODEL_REGISTRY, build_model

_SMALL = {  # CPU에서 도는 축소 구성
    "pointnet": {},
    "dgcnn": {"k": 4},
    "pointnet2": {"npoints": (16, 8, 4), "nsamples": (4, 4, 4)},
    "point_transformer": {"channels": (8, 16), "k": 4, "stride": 2},
}

_GEOM_OPS = ("knn", "farthest_point_sample", "ball_query")

# `ops.py`의 기하 연산을 쓰지 **않는** 백본과 그 이유. 목록에 없는 모델은 자동으로
# 아래 스파이 검사를 받는다 — 새 백본이 목록에 안 적혔다고 조용히 빠져나가지 못한다.
# 반대로 여기 이름을 올리려면 "왜 기하 연산을 안 쓰는가"를 적어야 한다.
_NO_OPS_MODELS = {
    "pointnet": "기하 이웃 연산이 없다 — 점별 공유 MLP + 전역 max pool뿐이다",
    "dgcnn": "ops.py 대신 자기 모듈의 knn을 쓴다 — 아래 전용 테스트가 첫 층을 대조한다",
}


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_nine_channel_forward_and_backward(name):
    """(B,N,9) → (B,N,13)이고 기울기가 9채널 전부로 흐른다."""
    m = build_model(name, num_classes=13, in_channels=9, **_SMALL[name])
    x = torch.randn(2, 64, 9, requires_grad=True)
    out = m(x)
    assert out.shape == (2, 64, 13)
    out.sum().backward()
    assert x.grad is not None
    # 좌표 외 채널에도 기울기가 흘러야 한다 — 안 흐르면 배선이 끊긴 것이다.
    assert x.grad[..., 3:].abs().sum() > 0


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_geometry_ops_receive_coordinates_only(name, monkeypatch):
    """기하 연산에 **실제로 좌표만** 넘어가는지 호출 인자로 직접 확인한다.

    "3:9 채널이 출력에 영향을 준다"는 대리 검사로는 부족하다 — kNN이 9채널 전부를
    봐도 그 단언은 초록이라, 막으려는 버그 계열에 대해 증거가 0이다.

    스파이는 `pcseg.models.ops`가 아니라 **모델 모듈의 이름**에 건다. 백본들이
    `from .ops import knn, ...`으로 이름을 자기 네임스페이스에 묶어 두므로 `ops`
    쪽만 갈아끼우면 호출이 한 번도 잡히지 않는다.

    `ops`의 기하 연산은 점 텐서를 **둘씩** 받는다 (`knn(points, k, query=...)`,
    `ball_query(xyz, centroids, ...)`). 첫 인자만 보면 질의 쪽으로 9채널이 새는
    버그가 통과하므로 텐서인 인자를 전부 검사한다.
    """
    if name in _NO_OPS_MODELS:
        pytest.skip(f"{name}: {_NO_OPS_MODELS[name]}")

    import importlib

    mod = importlib.import_module(MODEL_REGISTRY[name].__module__)
    seen: list[tuple[str, torch.Tensor]] = []

    def spy(fn_name, fn):
        def wrapped(*a, **kw):
            for arg in (*a, *kw.values()):
                if isinstance(arg, torch.Tensor):
                    seen.append((fn_name, arg))
            return fn(*a, **kw)
        return wrapped

    patched = [f for f in _GEOM_OPS if hasattr(mod, f)]
    assert patched, f"{name}은 _NO_OPS_MODELS에 없는데 ops 기하 연산을 import하지 않는다"
    for fn_name in patched:
        monkeypatch.setattr(mod, fn_name, spy(fn_name, getattr(mod, fn_name)))

    m = build_model(name, num_classes=13, in_channels=9, **_SMALL[name]).eval()
    x = torch.randn(1, 64, 9)
    with torch.no_grad():
        m(x)

    assert seen, "기하 연산이 한 번도 호출되지 않았다 — spy가 잘못 걸렸다"
    for fn_name, pts in seen:
        assert pts.size(-1) == 3, (
            f"{fn_name}이 {pts.size(-1)}채널 점 텐서를 받았다 — 좌표만 받아야 한다")


def test_dgcnn_first_layer_neighbors_come_from_coordinates(monkeypatch):
    """DGCNN은 ops를 쓰지 않으므로 첫 EdgeConv의 이웃 인덱스를 직접 대조한다.

    깊은 층이 특징 공간에서 이웃을 다시 구하는 것은 DGCNN의 설계(dynamic graph)라
    대조 대상이 아니다 — 첫 층만 본다.
    """
    import pcseg.models.dgcnn_seg as dg

    seen: list[torch.Tensor] = []
    real_knn = dg.knn

    def spy(x, k):
        seen.append(x)
        return real_knn(x, k)

    monkeypatch.setattr(dg, "knn", spy)

    m = build_model("dgcnn", num_classes=13, in_channels=9, k=4).eval()
    x = torch.randn(1, 64, 9)
    with torch.no_grad():
        m(x)

    assert seen, "kNN이 한 번도 호출되지 않았다 — spy가 잘못 걸렸다"
    xt = x.transpose(1, 2)
    # 첫 EdgeConv의 이웃은 좌표(0:3)에서 나와야 한다.
    torch.testing.assert_close(seen[0], xt[:, :3])


def test_dgcnn_knn_source_is_configurable(monkeypatch):
    """S3DIS 공식 구성은 방 정규화 좌표(6:9)로 이웃을 잡는다 — 어느 쪽이 맞는지는
    실측 대상이므로 config로 열어둔다."""
    import pcseg.models.dgcnn_seg as dg

    seen: list[torch.Tensor] = []
    real_knn = dg.knn

    def spy(x, k):
        seen.append(x)
        return real_knn(x, k)

    monkeypatch.setattr(dg, "knn", spy)

    m = build_model("dgcnn", num_classes=13, in_channels=9, k=4, knn_source=(6, 9))
    assert m.knn_source == (6, 9)
    x = torch.randn(2, 64, 9)
    assert m(x).shape == (2, 64, 13)
    torch.testing.assert_close(seen[0], x.transpose(1, 2)[:, 6:9])


def test_dgcnn_knn_source_out_of_range_raises():
    """in_channels 밖을 가리키는 knn_source는 조용히 넘어가지 않는다."""
    with pytest.raises(ValueError, match="knn_source"):
        build_model("dgcnn", num_classes=13, in_channels=3, k=4, knn_source=(6, 9))


def test_dgcnn_knn_source_wrong_length_raises():
    """3-튜플 knn_source는 뒤 원소가 조용히 버려지므로 생성자에서 막는다."""
    with pytest.raises(ValueError, match="knn_source"):
        build_model("dgcnn", num_classes=13, in_channels=9, k=4, knn_source=(0, 3, 6))


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_default_in_channels_is_three(name):
    """기본값에서 (B,N,3)이 그대로 돈다 — 좌표만 쓰는 3채널 경로."""
    m = build_model(name, num_classes=10, **_SMALL[name])
    assert m(torch.randn(2, 64, 3)).shape == (2, 64, 10)


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_input_width_mismatch_raises(name):
    """in_channels와 다른 폭의 입력은 조용히 통과하지 못한다.

    막으려는 것은 config 오타다 — `model_kwargs.in_channels`를 빠뜨리면 기본값 3으로
    모델이 서고, 그 상태로 9채널을 먹인 GPU 학습이 **정상 종료하면서** 낮은 mIoU를
    뱉는다. PointNet++가 특히 위험했다: `x[..., 3:]`을 생성자 값으로 분기해서 색상·방
    정규화 좌표를 소리 없이 버리고도 형상이 맞는 출력을 냈다. 네 백본 전부에 같은
    가드를 두어 실패 방식을 통일한다.
    """
    m = build_model(name, num_classes=13, **_SMALL[name])   # in_channels 기본값 3
    with pytest.raises(ValueError, match="in_channels"):
        m(torch.randn(2, 64, 9))


# --- 3채널 경로 골든 ---------------------------------------------------------

# 고정 시드로 만든 모델의 state_dict 요약과, 고정 입력 forward 출력의 요약 통계.
# `in_channels` 확장이 3채널 경로를 건드리지 않았다는 주장을 테스트 안에 박아둔다.
#
# 두 축 모두 **요약 통계 + 허용오차**다. 바이트 해시는 쓰지 않는다 — CPU 초기화가
# 아키텍처(darwin/arm64 vs windows·linux/x86)에 따라 마지막 비트에서 갈려, 배선이
# 동일해도 해시가 달라진다. 대신 텐서 키·shape는 해시로 **정확히** 고정하므로 배선이
# 바뀌면(층 수·채널 폭·파라미터 추가) 부동소수 오차와 무관하게 잡힌다.
#
# 값은 `in_channels` 확장 **이전** 코드로 뽑았다. 재생성으로 빨간
# 테스트를 넘기지 않는다 — 여기가 어긋나면 그게 곧 3채널 경로 회귀다.
_THREE_CH_GOLDEN = {
    "dgcnn": {"shape": "ff8be8ca9788657f", "n": 38, "numel": 1084304,
              "sum": 4091.183133, "abs_sum": 25588.144366,
              "forward": (-9.389334, 56.182610, -0.012004, 0.009085)},
    "point_transformer": {"shape": "7829d9e3d41e19aa", "n": 151, "numel": 4771,
                          "sum": 341.400291, "abs_sum": 965.994474,
                          "forward": (-29.145340, 315.706848, 0.481972, 0.152053)},
    "pointnet": {"shape": "417a3aa04b7e5f54", "n": 44, "numel": 844496,
                 "sum": 4094.746459, "abs_sum": 22224.503389,
                 "forward": (-15.082907, 44.327492, 0.006476, 0.052274)},
    "pointnet2": {"shape": "07126e2742731486", "n": 114, "numel": 800730,
                  "sum": 6141.694091, "abs_sum": 29582.228770,
                  "forward": (-34.528751, 58.406517, -0.101355, -0.043556)},
}


def _seeded_model(name: str):
    torch.manual_seed(20260817)
    return build_model(name, num_classes=10, **_SMALL[name]).eval()


def _state_dict_summary(model) -> dict:
    """텐서 키·shape는 해시로 정확히, 값은 배정밀도 합으로 요약한다."""
    import hashlib

    items = sorted(model.state_dict().items())
    h = hashlib.sha256()
    for key, value in items:
        h.update(f"{key}:{tuple(value.shape)}|".encode())
    return {
        "shape": h.hexdigest()[:16],
        "n": len(items),
        "numel": sum(v.numel() for _, v in items),
        "sum": sum(float(v.detach().double().sum()) for _, v in items),
        "abs_sum": sum(float(v.detach().double().abs().sum()) for _, v in items),
    }


def _forward_stats(model) -> tuple[float, ...]:
    torch.manual_seed(4242)
    x = torch.randn(2, 64, 3)
    with torch.no_grad():
        out = model(x)
    return (out.sum().item(), out.abs().sum().item(),
            out[0, 0, 0].item(), out[1, 63, 9].item())


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_three_channel_path_matches_golden(name):
    """3채널 경로가 in_channels 확장 이전과 같은 가중치·같은 출력을 낸다."""
    golden = _THREE_CH_GOLDEN[name]
    model = _seeded_model(name)
    summary = _state_dict_summary(model)
    for key in ("shape", "n", "numel"):     # 배선은 정확히 일치해야 한다
        assert summary[key] == golden[key], key
    torch.testing.assert_close(             # 값은 초기화 오차만큼 허용한다
        (summary["sum"], summary["abs_sum"]), (golden["sum"], golden["abs_sum"]),
        rtol=1e-6, atol=1e-4)
    torch.testing.assert_close(
        _forward_stats(model), golden["forward"], rtol=1e-4, atol=1e-4)
