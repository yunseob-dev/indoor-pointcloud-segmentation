"""모델 레지스트리. 모든 백본은 forward (B,N,in_channels) → (B,N,num_classes)를
지키며, x[..., :3]은 항상 좌표다."""
from __future__ import annotations

from torch import nn

from .dgcnn_seg import DGCNNSeg
from .point_transformer_seg import PointTransformerSeg
from .pointnet2_seg import PointNet2Seg
from .pointnet_seg import PointNetSeg

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "pointnet": PointNetSeg,
    "pointnet2": PointNet2Seg,
    "dgcnn": DGCNNSeg,
    "point_transformer": PointTransformerSeg,
}


def build_model(name: str, num_classes: int, **kwargs) -> nn.Module:
    """config의 model 키로 백본을 만든다.

    오타를 조용히 기본 모델로 떨어뜨리지 않는다 — 그러면 실험 기록이 오염된다.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"알 수 없는 모델: {name!r}. 가능한 값: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)
