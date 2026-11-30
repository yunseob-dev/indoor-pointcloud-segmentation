import sys

import pytest


class _FakeRun:
    def __init__(self):
        self.logged = []
        self.finished = False

    def log(self, payload, step=None):
        self.logged.append((step, payload))

    def finish(self):
        self.finished = True


class _FakeWandb:
    def __init__(self):
        self.init_calls = []
        self.run = _FakeRun()

    def init(self, project, name, config):
        self.init_calls.append({"project": project, "name": name, "config": config})
        return self.run


@pytest.fixture
def fake_wandb(monkeypatch):
    fake = _FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


def test_log_epoch_sends_metrics_and_per_class_iou(fake_wandb):
    from pcseg.contracts.classes import S3DIS_SCHEMA
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="pcseg", name="run1", config={"num_classes": 13},
                         class_names=S3DIS_SCHEMA.names)
    assert fake_wandb.init_calls == [
        {"project": "pcseg", "name": "run1", "config": {"num_classes": 13}}
    ]

    task = SegmentationTask(num_classes=13)  # 이름 개수와 같아야 한다
    task.inter = [4] + [0] * 12
    task.union = [8] + [0] * 12  # class 1~12는 union=0 → 스킵되어야 함

    logger.log_epoch(3, {"train_loss": 0.2, "mIoU": 0.5}, task=task)

    step, payload = fake_wandb.run.logged[0]
    assert step == 3
    assert payload["train_loss"] == 0.2
    assert payload["mIoU"] == 0.5
    assert payload["iou/ceiling"] == pytest.approx(0.5)  # 라벨 0 = ceiling
    assert not any(k.startswith("iou/") and k != "iou/ceiling" for k in payload)


def test_logs_13_class_names(fake_wandb):
    """13클래스에서 죽지 않고, 주입한 이름을 그대로 쓴다."""
    from pcseg.contracts.classes import S3DIS_SCHEMA
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="p", name="n", config={},
                         class_names=S3DIS_SCHEMA.names)
    task = SegmentationTask(num_classes=13)
    task.inter = [1] * 13
    task.union = [2] * 13

    logger.log_epoch(1, {"mIoU": 0.1}, task=task)

    _, payload = fake_wandb.run.logged[0]
    assert payload["iou/clutter"] == pytest.approx(0.5)  # 라벨 12 = 마지막 클래스
    assert payload["iou/ceiling"] == pytest.approx(0.5)  # 라벨 0
    assert sum(k.startswith("iou/") for k in payload) == 13


def test_class_names_omitted_falls_back_to_index(fake_wandb):
    """이름을 안 주면 죽는 대신 class_{c}로 적는다 — 곡선은 남아야 한다."""
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="p", name="n", config={})
    task = SegmentationTask(num_classes=2)
    task.inter = [1, 1]
    task.union = [4, 2]

    logger.log_epoch(0, {}, task=task)

    _, payload = fake_wandb.run.logged[0]
    assert payload["iou/class_0"] == pytest.approx(0.25)
    assert payload["iou/class_1"] == pytest.approx(0.5)


def test_empty_class_names_falls_back_to_index(fake_wandb):
    """빈 시퀀스는 None과 같은 취급 — 길이 검사에 걸리지 않고 class_{c}로 적는다."""
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="p", name="n", config={}, class_names=[])
    task = SegmentationTask(num_classes=2)
    task.inter = [1, 1]
    task.union = [2, 2]

    logger.log_epoch(0, {}, task=task)

    _, payload = fake_wandb.run.logged[0]
    assert payload["iou/class_0"] == pytest.approx(0.5)
    assert payload["iou/class_1"] == pytest.approx(0.5)


def test_short_class_names_raises_instead_of_mislabeling(fake_wandb):
    """다른 데이터셋의 10개 이름을 13클래스 task에 넘기면 거짓 라벨이 남는다 —
    조용히 넘어가지 않고 첫 에폭에서 죽어야 한다."""
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="p", name="n", config={},
                         class_names=[f"c{i}" for i in range(10)])
    task = SegmentationTask(num_classes=13)
    task.inter = [1] * 13
    task.union = [2] * 13

    with pytest.raises(ValueError, match="class_names"):
        logger.log_epoch(0, {"mIoU": 0.1}, task=task)

    assert fake_wandb.run.logged == []  # 거짓 라벨이 달린 곡선을 남기지 않는다


def test_long_class_names_also_raises(fake_wandb):
    """이름이 남아도는 반대 방향도 배선 실수이므로 똑같이 막는다."""
    from pcseg.contracts.classes import S3DIS_SCHEMA
    from pcseg.train.task import SegmentationTask
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="p", name="n", config={},
                         class_names=S3DIS_SCHEMA.names)
    task = SegmentationTask(num_classes=10)
    task.inter = [1] * 10
    task.union = [2] * 10

    with pytest.raises(ValueError, match="class_names"):
        logger.log_epoch(0, {}, task=task)


def test_finish_calls_run_finish(fake_wandb):
    from pcseg.train.wandb_logger import WandbLogger

    logger = WandbLogger(project="pcseg", name="run1", config={})
    logger.finish()
    assert fake_wandb.run.finished is True
