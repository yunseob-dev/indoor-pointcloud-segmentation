"""로컬 run 디렉토리 persistence (config·metrics·best). wandb 온라인 로깅은 wandb_logger.py."""
from __future__ import annotations

import csv
from pathlib import Path

import torch
import yaml


class RunLogger:
    def __init__(self, run_dir: str | Path, monitor: str = "mIoU", mode: str = "max",
                 config: dict | None = None):
        """``config``를 주면 ``<run_dir>/config.yaml``로 남긴다.

        수치만 남고 레시피가 안 남으면 "이 mIoU는 어느 설정이 냈나"에 답할 수 없다.
        스케줄러·시드처럼 키 이름을 틀리면 조용히 기본값으로 떨어지는 항목이 있어서
        더 그렇다.
        """
        self.dir = Path(run_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.monitor, self.mode = monitor, mode
        self.best = float("-inf") if mode == "max" else float("inf")
        self._csv = self.dir / "metrics.csv"
        if config is not None:
            (self.dir / "config.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                encoding="utf-8")

    def log_epoch(self, epoch: int, metrics: dict, task=None) -> None:
        row = {"epoch": epoch, **metrics}
        write_header = not self._csv.exists()
        with self._csv.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)

    def save_checkpoint(self, model, metrics: dict) -> None:
        torch.save(model.state_dict(), self.dir / "last.pt")
        val = metrics.get(self.monitor)
        if val is None:
            return
        better = val > self.best if self.mode == "max" else val < self.best
        if better:
            self.best = val
            torch.save(model.state_dict(), self.dir / "best.pt")
