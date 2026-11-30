import pytest

torch = pytest.importorskip("torch")

import numpy as np
from torch.utils.data import DataLoader

from pcseg.data.base import PointBlockDataset
from pcseg.models.pointnet_seg import PointNetSeg
from pcseg.train.task import SegmentationTask
from pcseg.train.trainer import Trainer


class _TinyDataset(PointBlockDataset):
    """x 부호로 라벨이 갈리는 2클래스 블록들 — 학습 가능한 규칙이라 오버핏이 보인다."""

    def __init__(self, num_blocks: int = 2, num_points: int = 256, seed: int = 0):
        super().__init__(num_points=num_points, augment=False, seed=seed)
        rng = np.random.default_rng(seed)
        self._x = rng.uniform(-1, 1, size=(num_blocks, num_points, 3)).astype(np.float32)

    def __len__(self) -> int:
        return len(self._x)

    def load_block(self, index: int, rng: np.random.Generator):
        x = self._x[index]
        return x, (x[:, 0] > 0).astype(np.int64)


def test_overfit_loss_decreases(tmp_path):
    torch.manual_seed(0)
    ds = _TinyDataset()
    task = SegmentationTask(num_classes=2)
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=lambda b: task.collate(b))
    model = PointNetSeg(num_classes=2, input_transform=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Trainer(model, task, opt, cfg={"train": {"epochs": 1}}, device="cpu")  # 생성만 확인

    def _epoch_loss():
        model.train(); tot = n = 0
        for batch in loader:
            opt.zero_grad(); out = model(batch["points"])
            loss = task.compute_loss(out, batch); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        return tot / n
    first = _epoch_loss()
    for _ in range(15):
        last = _epoch_loss()
    assert last < first * 0.8  # 오버핏이면 loss가 명확히 감소

class _FakeLogger:
    def __init__(self):
        self.calls = []

    def log_epoch(self, epoch, metrics, task=None):
        self.calls.append((epoch, dict(metrics), task))

    def save_checkpoint(self, model, metrics):
        pass


def test_fit_fans_out_to_multiple_loggers(tmp_path):
    ds = _TinyDataset()
    task = SegmentationTask(num_classes=2)
    loader = DataLoader(ds, batch_size=2, collate_fn=lambda b: task.collate(b))
    model = PointNetSeg(num_classes=2, input_transform=False)
    log_a, log_b = _FakeLogger(), _FakeLogger()
    tr = Trainer(model, task, torch.optim.Adam(model.parameters()),
                 cfg={"train": {"epochs": 1}}, device="cpu", loggers=[log_a, log_b])
    tr.fit(loader, loader)
    assert len(log_a.calls) == 1 and len(log_b.calls) == 1
    epoch, metrics, passed_task = log_a.calls[0]
    assert epoch == 1
    assert "mIoU" in metrics
    assert passed_task is task


def _fixed_batches(n_batches: int) -> list[dict]:
    """배치 수를 직접 정하는 로더 대용. 에폭 단위와 배치 단위를 구분하려면 배치가
    둘 이상이어야 한다."""
    torch.manual_seed(0)
    return [{"points": torch.randn(2, 64, 3), "labels": torch.zeros(2, 64, dtype=torch.long)}
            for _ in range(n_batches)]


def test_fit_steps_scheduler_once_per_epoch():
    """스케줄러는 배치마다가 아니라 에폭마다 step된다 — 배치마다면 lr이 즉시 0으로 간다."""
    task = SegmentationTask(num_classes=2)
    loader = _fixed_batches(3)
    model = PointNetSeg(num_classes=2, input_transform=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3)
    tr = Trainer(model, task, opt, cfg={"train": {"epochs": 3}}, device="cpu")
    tr.fit(loader)  # 스케줄러 없이는 step이 없다
    assert sched.last_epoch == 0
    tr.fit(loader, scheduler=sched)
    assert sched.last_epoch == 3  # 배치 단위로 밟았다면 3배치 × 3에폭 = 9였을 것


def test_fit_without_scheduler_keeps_lr_constant():
    """스케줄러를 안 주면(기본 None) lr이 그대로다."""
    task = SegmentationTask(num_classes=2)
    model = PointNetSeg(num_classes=2, input_transform=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr = Trainer(model, task, opt, cfg={"train": {"epochs": 2}}, device="cpu")
    tr.fit(_fixed_batches(2))
    assert opt.param_groups[0]["lr"] == 1e-3


def test_evaluate_returns_metrics(tmp_path):
    ds = _TinyDataset()
    task = SegmentationTask(num_classes=2)
    loader = DataLoader(ds, batch_size=2, collate_fn=lambda b: task.collate(b))
    model = PointNetSeg(num_classes=2, input_transform=False)
    tr = Trainer(model, task, torch.optim.Adam(model.parameters()),
                 cfg={"train": {"epochs": 1}}, device="cpu")
    m = tr.evaluate(loader)
    assert "mIoU" in m and "acc" in m


def test_fit_reports_epoch_progress_and_duration(tmp_path, capsys):
    """에폭마다 진행 줄을 찍고 소요 시간을 지표에 넣는다.

    이게 없으면 30에폭짜리 런이 몇 시간 동안 콘솔에 한 글자도 안 찍는다 —
    로그 파일만 보고 있으면 죽었는지 도는지 구분이 안 된다. `epoch_sec`은
    비교표의 wall-clock 열이 지금 어디에도 안 남는 문제를 같이 메운다
    (`RunLogger`가 metrics의 키를 그대로 CSV 열로 쓴다).
    """
    ds = _TinyDataset()
    task = SegmentationTask(num_classes=2)
    loader = DataLoader(ds, batch_size=2, collate_fn=lambda b: task.collate(b))
    model = PointNetSeg(num_classes=2, input_transform=False)
    log = _FakeLogger()
    tr = Trainer(model, task, torch.optim.Adam(model.parameters()),
                 cfg={"train": {"epochs": 2}}, device="cpu", loggers=[log])
    tr.fit(loader, loader)

    _, metrics, _ = log.calls[0]
    assert metrics["epoch_sec"] >= 0.0          # 로거에도 흘러가야 CSV 열이 된다

    lines = [ln for ln in capsys.readouterr().out.splitlines() if "epoch" in ln]
    assert len(lines) == 2                      # 에폭마다 한 줄
    assert "2/2" in lines[1]                    # 남은 에폭 수를 눈으로 셀 수 있어야 한다
    assert "epoch_sec" in lines[0]
