"""모델 레지스트리 계약 — config 한 줄로 백본이 갈리므로 오타는 소리 내야 한다."""
import pytest
import torch

from pcseg.models import MODEL_REGISTRY, build_model


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_등록된_모델은_계약_시그니처를_지킨다(name):
    model = build_model(name, num_classes=10).eval()
    out = model(torch.randn(2, 256, 3))
    assert out.shape == (2, 256, 10)


def test_모르는_모델명은_에러와_후보목록을_준다():
    with pytest.raises(KeyError) as e:
        build_model("pointnetplus", num_classes=10)
    assert "pointnet" in str(e.value)  # 가능한 값이 메시지에 들어 있다
