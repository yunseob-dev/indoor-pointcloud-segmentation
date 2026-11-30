"""task-무관 학습/평가 루프 (순수 PyTorch). seg: out=(B,N,C)."""
from __future__ import annotations

import time

import torch


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Trainer:
    def __init__(self, model, task, optimizer, cfg, device=None, loggers=None):
        self.device = device or default_device()
        self.model = model.to(self.device)
        self.task = task
        self.opt = optimizer
        self.cfg = cfg
        self.loggers = loggers or []

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

    def fit(self, train_loader, val_loader=None, scheduler=None):
        """에폭 루프를 돈다.

        Args:
            scheduler: torch lr 스케줄러. 에폭 끝마다 ``step()``된다. 기본 None이면
                상수 lr이라 기존 경로는 무회귀다. 스케줄러를 고르는 것은 조립
                지점(`scripts/train_seg.py`)의 일이고, 여기는 옵티마이저 부속을 하나
                더 받을 뿐이다 — `train/`은 여전히 데이터 소스를 모른다.
        """
        epochs = self.cfg["train"]["epochs"]
        for epoch in range(1, epochs + 1):
            t0 = time.monotonic()
            self.model.train()
            tot, n = 0.0, 0
            for batch in train_loader:
                batch = self._to_device(batch)
                self.opt.zero_grad()
                loss = self.task.compute_loss(self.model(batch["points"]), batch)
                loss.backward(); self.opt.step()
                tot += loss.item(); n += 1
            if scheduler is not None:
                scheduler.step()
            metrics = {"train_loss": tot / n if n else 0.0}
            if val_loader is not None:
                metrics.update(self.evaluate(val_loader))
            # 지표에 넣어두면 CSV 열과 wandb 지표로 그대로 따라 들어간다 — 비교표의
            # wall-clock 열이 지금 어느 산출물에도 안 남아 있다.
            metrics["epoch_sec"] = round(time.monotonic() - t0, 1)
            # 에폭 단위가 이 루프의 유일한 출력이다. 이게 없으면 30에폭짜리 런이
            # 몇 시간 동안 콘솔에 한 글자도 안 찍어서 죽었는지 도는지 알 수 없다.
            # tqdm을 쓰지 않는 이유는 `\r`이 tee된 로그 파일을 쓰레기로 만들기
            # 때문이다. `flush`는 출력이 파이프로 갈 때 버퍼에 갇히지 않게 한다.
            print(f"epoch {epoch:>3}/{epochs}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()),
                  flush=True)
            for logger in self.loggers:
                logger.log_epoch(epoch, metrics, task=self.task)
                logger.save_checkpoint(self.model, metrics)

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        self.model.eval(); self.task.reset()
        for batch in loader:
            batch = self._to_device(batch)
            self.task.update_metrics(self.model(batch["points"]), batch)
        return self.task.summarize()
