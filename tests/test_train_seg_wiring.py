"""`scripts/train_seg.py`의 config 배선 검증.

여기서 지키려는 것은 학습 품질이 아니라 **조용히 틀린 학습을 막는 방어선**이다.
스키마 불일치·채널 불일치는 학습을 죽이지 않는다 — 완주하고 그럴듯한 mIoU까지 뱉는다.
그래서 각 교차 검증이 학습 시작 전에 실제로 터지는지를 테스트로 붙잡아 둔다.
"""
from __future__ import annotations

import ast
import csv
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")

import yaml

from pcseg.contracts.classes import get_schema
from pcseg.train.task import SegmentationTask
from scripts import train_seg
from tests.fixtures.s3dis import write_s3dis

#: 스모크 학습을 CPU 몇 초 안에 끝내기 위한 최소 구성. 실제 config와 다른 것은 크기뿐이다.
_S3DIS_CFG = {
    "model": "pointnet",
    "num_classes": 13,
    "dataset": "s3dis",
    "class_schema": "s3dis",
    "model_kwargs": {"in_channels": 9},
    "train": {"epochs": 1, "lr": 0.001, "batch_size": 2, "seed": 0, "scheduler": "cosine"},
    "data": {"num_points": 8, "test_area": 5},
}


def _write_cfg(tmp_path, cfg, name="cfg.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(p)


def _s3dis_root(tmp_path):
    root = tmp_path / "s3dis"
    write_s3dis(root, num_points=8, blocks_per_file=4, areas=(1, 5))
    return str(root)



def _run(tmp_path, cfg, data, extra=()):
    return train_seg.main(["--config", _write_cfg(tmp_path, cfg), "--data", data,
                           "--out", str(tmp_path / "run"), *extra])


def test_s3dis_run_completes_and_prints_s3dis_class_names(tmp_path, capsys):
    _run(tmp_path, _S3DIS_CFG, _s3dis_root(tmp_path))
    out = capsys.readouterr().out
    assert "IoU[ceiling]" in out          # S3DIS 클래스 이름으로 찍혀야 한다
    assert "best mIoU = " in out          # 비교는 best 에폭으로 한다
    # 비교는 클래스별 IoU도 보므로, best 에폭의 클래스별 표도 나와야 한다.
    assert "last epoch:" in out and "best epoch:" in out
    assert "s3dis split: test_area=5" in out
    assert out.rstrip().endswith("done")








def test_num_classes_mismatch_raises_before_training(tmp_path):
    cfg = {**_S3DIS_CFG, "num_classes": 10}
    with pytest.raises(ValueError, match="13클래스인데 num_classes=10"):
        _run(tmp_path, cfg, _s3dis_root(tmp_path))




def test_missing_in_channels_raises(tmp_path):
    """`in_channels`를 빠뜨린 config를 백본보다 먼저, config 키를 짚어 세운다."""
    cfg = {**_S3DIS_CFG}
    cfg.pop("model_kwargs")
    with pytest.raises(ValueError, match=r"in_channels=3인데 데이터셋 채널은 9"):
        _run(tmp_path, cfg, _s3dis_root(tmp_path))




def test_unknown_dataset_raises(tmp_path):
    cfg = {**_S3DIS_CFG, "dataset": "scannet"}
    with pytest.raises(KeyError, match="알 수 없는 dataset"):
        _run(tmp_path, cfg, _s3dis_root(tmp_path))


def test_unknown_class_schema_raises(tmp_path):
    cfg = {**_S3DIS_CFG, "class_schema": "s3dsi"}
    with pytest.raises(ValueError, match="알 수 없는 클래스 스키마"):
        _run(tmp_path, cfg, _s3dis_root(tmp_path))


def test_unknown_scheduler_raises(tmp_path):
    cfg = {**_S3DIS_CFG, "train": {**_S3DIS_CFG["train"], "scheduler": "step"}}
    with pytest.raises(KeyError, match="알 수 없는 scheduler"):
        _run(tmp_path, cfg, _s3dis_root(tmp_path))




def _read_metrics(run_dir):
    with (run_dir / "metrics.csv").open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def test_best_epoch_table_comes_from_the_reloaded_best_pt(tmp_path, capsys):
    """`best epoch:` 표가 **되읽은 best.pt**의 것임을 붙잡아 둔다.

    epochs=1이거나 best가 마침 마지막 에폭이면 best.pt와 메모리 위 가중치가 필연적으로
    같아서, 되읽기를 통째로 지워도 출력이 변하지 않는다 — 그 상태로는 아무것도 검증하지
    못한다. 그래서 lr을 키워 에폭 간 지표가 실제로 움직이게 하고(lr=0.01이면 2에폭에서
    최고점을 찍고 떨어진다. lr=0.05는 플랫폼에 따라 마지막 에폭이 최고가 되기도 했다), best가 마지막 에폭이
    **아닌** 것을 먼저 확인한 뒤 표를 대조한다.

    s3dis 검증 로더는 증강도 재샘플링도 셔플도 없어 결정적이라, 같은 가중치면 값이
    정확히 같아야 한다. 이 대조 하나가 되읽기·체크포인트 선택·`task` 리셋을 동시에
    붙잡는다 — best mIoU와 마지막 에폭 클래스별 IoU를 섞어 판정하는 사고를 막는다.
    """
    cfg = {**_S3DIS_CFG,
           "train": {**_S3DIS_CFG["train"], "epochs": 4, "lr": 0.01}}
    returned = _run(tmp_path, cfg, _s3dis_root(tmp_path))
    rows = _read_metrics(tmp_path / "run")
    best_row = max(rows, key=lambda r: r["mIoU"])
    # 이 전제가 깨지면 아래 대조는 통과하되 아무것도 검증하지 못한다 — 조용히 힘을
    # 잃느니 여기서 시끄럽게 죽는 편이 낫다.
    #
    # **값**으로 비교한다. 객체 동일성(`best_row is not rows[-1]`)으로는 퇴화 케이스를
    # 못 잡는다 — 모든 에폭의 mIoU가 같으면 `max`가 rows[0]을 돌려주므로 `is not`은
    # 참이 되지만, best.pt와 마지막 가중치가 같은 수치를 내므로 되읽기를 지워도 대조가
    # 통과한다. lr을 낮추면 실제로 그 상태가 재현된다.
    assert best_row["mIoU"] != rows[-1]["mIoU"], (
        "best와 마지막 에폭의 mIoU가 같다 — 되읽기를 검증하지 못한다. "
        "lr/epochs를 지표가 실제로 움직이는 값으로 올릴 것.")

    out = capsys.readouterr().out
    printed_best = float(re.search(r"best mIoU = ([\d.]+)", out).group(1))
    last = ast.literal_eval(re.search(r"last epoch: (\{.*\})", out).group(1))
    table = ast.literal_eval(re.search(r"best epoch: (\{.*\})", out).group(1))
    assert printed_best == pytest.approx(best_row["mIoU"], abs=5e-5)
    assert table["mIoU"] == pytest.approx(best_row["mIoU"], abs=5e-9)
    assert last["mIoU"] == pytest.approx(rows[-1]["mIoU"], abs=5e-9)
    # 드라이버가 stdout을 긁지 않아도 되도록 main이 best 에폭 지표를 돌려준다.
    assert returned == table


def test_run_dir_keeps_the_config(tmp_path):
    """수치만 남고 레시피가 안 남으면 "이건 어느 설정이었나"에 답할 수 없다."""
    _run(tmp_path, _S3DIS_CFG, _s3dis_root(tmp_path))
    saved = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text(encoding="utf-8"))
    assert saved == _S3DIS_CFG


def test_recipe_line_shows_resolved_values(tmp_path, capsys):
    """`schedular:` 같은 오타는 조용히 상수 lr로 떨어진다 — 찍히는 값은 config가 아니라
    실제로 쓰인 값이어야 그 사실이 드러난다."""
    cfg = {**_S3DIS_CFG, "train": {k: v for k, v in _S3DIS_CFG["train"].items()
                                   if k != "scheduler"}}
    _run(tmp_path, cfg, _s3dis_root(tmp_path))
    line = next(ln for ln in capsys.readouterr().out.splitlines()
                if ln.startswith("recipe: "))
    assert "scheduler=None" in line
    assert "num_workers=0" in line and "seed=0" in line and "batch_size=2" in line
    assert "model=pointnet" in line and "in_channels=9" in line and "test_area=5" in line


def test_class_with_no_points_is_printed_as_na(capsys):
    """union이 0인 클래스도 줄이 나와야 한다 — "이 분할에 없던 클래스"와
    "IoU가 0인 클래스"는 정반대를 뜻하는데, 줄이 빠지면 둘을 구분할 수 없다."""
    task = SegmentationTask(num_classes=13)
    task.reset()
    task.inter[0], task.union[0] = 1, 2      # 값이 있는 클래스
    train_seg._print_class_iou(get_schema("s3dis"), task)
    out = capsys.readouterr().out
    assert "IoU[ceiling] = 0.5000" in out
    assert out.count("n/a (union 0)") == 12   # 나머지 12줄이 통째로 사라지지 않는다


def test_s3dis_configs_differ_only_in_model():
    """4종 비교가 이 실험의 산출물이라, `model` 밖의 필드가 하나라도 갈리면 비교가
    조용히 무효가 된다. 사람 눈이 아니라 여기서 잡는다 — 실행 직전 4개 파일을 급히
    고치는 순간이 가장 위험하다."""
    root = Path(train_seg.__file__).resolve().parents[1] / "configs"
    loaded = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8"))
              for p in sorted(root.glob("s3dis_*.yaml"))}
    assert {c.pop("model") for c in loaded.values()} == {
        "pointnet", "pointnet2", "dgcnn", "point_transformer"}
    first = next(iter(loaded.values()))
    for name, cfg in loaded.items():
        assert cfg == first, f"{name}이 나머지와 다르다 — 4종 비교가 무효가 된다"


def test_cosine_scheduler_is_built_from_recipe():
    """cfg가 아니라 `resolve_recipe`의 산출물을 받는다 — 찍히는 값과 실제로 만들어지는
    스케줄러가 같은 출처여야 한다."""
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    sched = train_seg.build_scheduler(opt, {"scheduler": "cosine", "epochs": 50})
    assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert sched.T_max == 50
    assert train_seg.build_scheduler(opt, {"scheduler": None, "epochs": 50}) is None


def test_scheduler_typo_shows_up_in_the_printed_recipe():
    """`schedular: cosine` 오타는 상수 lr로 조용히 완주한다 — 상수 lr의 에폭 간 진동이
    모델 간 차이보다 클 수 있으므로, 최소한 레시피 줄에 `scheduler=None`이 찍혀 사후에 알아챌 수
    있어야 한다. 찍히는 값과 도는 값이 같은 출처인지도 함께 본다."""
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    # 정상 키를 빼고 오타 키를 넣는다 — 둘이 공존하면 오타가 무해해져 아무것도 못 본다.
    train = {k: v for k, v in _S3DIS_CFG["train"].items() if k != "scheduler"}
    typo = train_seg.resolve_recipe({**_S3DIS_CFG, "train": {**train, "schedular": "cosine"}})
    assert typo["scheduler"] is None                      # 찍히는 값
    assert train_seg.build_scheduler(opt, typo) is None   # 실제로 도는 것
