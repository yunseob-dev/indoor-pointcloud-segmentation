from pcseg.train.run_logger import RunLogger


def test_log_epoch_accepts_and_ignores_task_arg(tmp_path):
    logger = RunLogger(tmp_path)
    logger.log_epoch(1, {"train_loss": 0.5, "mIoU": 0.1}, task=object())
    rows = (tmp_path / "metrics.csv").read_text().splitlines()
    assert len(rows) == 2  # header + 1 row
    assert "task" not in rows[0]  # task는 CSV 컬럼에 안 들어감
