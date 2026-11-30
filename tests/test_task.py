import pytest

torch = pytest.importorskip("torch")

from pcseg.train.task import SegmentationTask


def test_collate_batches_points_and_labels():
    s = [{"points": torch.randn(16, 3), "labels": torch.randint(0, 5, (16,))} for _ in range(3)]
    b = SegmentationTask(num_classes=5).collate(s)
    assert b["points"].shape == (3, 16, 3) and b["labels"].shape == (3, 16)

def test_loss_is_scalar_and_positive():
    t = SegmentationTask(num_classes=5)
    logits = torch.randn(2, 16, 5)
    batch = {"labels": torch.randint(0, 5, (2, 16))}
    loss = t.compute_loss(logits, batch)
    assert loss.ndim == 0 and loss.item() > 0

def test_miou_perfect_prediction_is_one():
    t = SegmentationTask(num_classes=4)
    labels = torch.randint(0, 4, (2, 32))
    logits = torch.nn.functional.one_hot(labels, 4).float() * 10  # 완벽 예측
    t.reset(); t.update_metrics(logits, {"labels": labels})
    assert abs(t.summarize()["mIoU"] - 1.0) < 1e-6

def test_ignore_index_excluded():
    t = SegmentationTask(num_classes=4, ignore_index=255)
    labels = torch.full((1, 8), 255); labels[0, :4] = 1
    logits = torch.zeros(1, 8, 4); logits[..., 1] = 10  # 전부 클래스1 예측
    t.reset(); t.update_metrics(logits, {"labels": labels})
    # 무시라벨 제외 → 클래스1 완벽, 나머지 클래스는 등장 안 함
    assert t.summarize()["acc"] == 1.0

def test_weighted_loss_moves_weight_to_logits_device():
    # class_weights가 있어도 logits와 device가 맞아 크래시하지 않음 (CPU 기준)
    t = SegmentationTask(num_classes=3, class_weights=[1.0, 2.0, 0.5])
    logits = torch.randn(2, 8, 3)
    loss = t.compute_loss(logits, {"labels": torch.randint(0, 3, (2, 8))})
    assert loss.ndim == 0 and loss.item() > 0
