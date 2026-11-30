"""세그멘테이션 학습 스크립트 (실행은 GPU; 로컬은 소형 config로 스모크만).

데이터셋·클래스 스키마·스케줄러 선택은 전부 여기(조립 지점)에 둔다. `train/`은 어떤
데이터를 먹는지 몰라야 한다는 것이 이 리포의 계층 원칙이다.

CLI 진입점을 `main()`으로 뽑아 둔 것은 아래 교차 검증들을 pytest로 직접 부를 수 있게
하려는 것이다. 이 검증들은 통과하면 아무 흔적도 남기지 않으므로, 실제로 터지는지를
테스트가 붙잡아 두지 않으면 조용히 사라져도 아무도 모른다.

검증마다 막는 것이 다르다. `dataset`×`class_schema` 불일치와 스키마×`num_classes`
불일치는 **학습을 죽이지 않는다** — 완주하고 남의 클래스 이름표를 단 그럴듯한 수치를
뱉는다. 반면 `in_channels` 불일치는 백본도 첫 배치에서 잡아주므로, 여기 있는 이유는
유일한 방어선이어서가 아니라 더 일찍·더 정확한 곳(config 한 줄)을 가리키기 위해서다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from pcseg.contracts.classes import get_schema
from pcseg.data.s3dis import S3disDataset
from pcseg.models import build_model
from pcseg.train.run_logger import RunLogger
from pcseg.train.task import SegmentationTask
from pcseg.train.trainer import Trainer

#: config의 `dataset` 키가 가질 수 있는 값.
DATASET_KINDS = ("s3dis",)
#: config의 `train.scheduler` 키가 가질 수 있는 값(`None`은 상수 lr).
SCHEDULERS = ("cosine",)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True,
                    help="S3DIS 전처리본(indoor3d_sem_seg_hdf5_data) 루트. 분할은 data.test_area가 정한다.")
    ap.add_argument("--out", default="runs/seg")
    ap.add_argument("--wandb", action="store_true",
                    help="wandb 로깅을 켠다(config의 wandb.enabled와 OR). 4종 비교 config는 "
                         "model만 달라야 해서, 켜자고 config 4개를 고치지 않게 하려는 플래그다.")
    return ap.parse_args(argv)


def resolve_recipe(cfg: dict) -> dict:
    """config에서 **실제로 쓰이는** 값들을 한 곳에서 푼다.

    `train.seed`·`train.batch_size`·`train.scheduler`·`train.num_workers`는 키 이름을
    틀려도 조용히 기본값으로 떨어진다. `train: {schedular: cosine}`은 상수 lr로 3시간을
    완주하는데, 상수 lr의 에폭 간 진동은 모델 간 차이보다 클 수 있다. 그래서 이
    함수가 푼 값을 학습 전에 그대로 찍고 `RunLogger`가 config를 run 디렉터리에 남긴다 —
    "이 수치는 어느 레시피가 냈나"를 기억이 아니라 산출물로 답할 수 있어야 한다.

    **여기서 푼 값은 여기서만 푼다.** `build_scheduler`·`build_data`·`check_channels`·
    `main`이 전부 이 사전에서 읽는다 — 어느 한 곳이 `cfg["train"].get(...)`을 다시 풀면
    기본값 리터럴이 두 벌이 되고, 한쪽만 바뀌는 날 찍히는 레시피와 실제로 도는 설정이
    갈린다. 그때 기록은 거짓말을 하는데, 거짓말인 줄 알 방법이 없다.

    예외는 `check_dataset_and_schema`뿐이다 — 그것은 config 자체가 성립하는지 보는
    검증이라 원본 cfg를 읽는 것이 맞다.
    """
    t = cfg["train"]
    kind = cfg.get("dataset", "s3dis")
    r = {
        "model": cfg["model"],
        "dataset": kind,
        "class_schema": cfg.get("class_schema", "s3dis"),
        "num_classes": cfg["num_classes"],
        "in_channels": int((cfg.get("model_kwargs") or {}).get("in_channels", 3)),
        "epochs": t["epochs"],
        "lr": t["lr"],
        "batch_size": t.get("batch_size", 4),
        "seed": int(t.get("seed", 0)),
        "scheduler": t.get("scheduler"),
        "num_workers": int(t.get("num_workers", 0)),
        "num_points": cfg["data"]["num_points"],
    }
    if kind == "s3dis":
        r["test_area"] = int(cfg["data"].get("test_area", 5))
    return r


def build_scheduler(opt, recipe: dict):
    """`recipe["scheduler"]`로 lr 스케줄러를 고른다. 값이 없으면 상수 lr이다.

    cfg가 아니라 recipe를 받는다 — 여기서 `cfg["train"].get("scheduler")`를 다시 풀면
    찍히는 값과 만들어지는 스케줄러가 갈릴 수 있고, 그러면 기록이 거짓말을 한다.

    상수 lr은 에폭 간 진동이 커서 마지막 에폭 수치가 우연에 좌우된다 — 실측에서
    한 에폭 사이에 mIoU가 25% 흔들린 적이 있다.
    """
    name = recipe["scheduler"]
    if name is None:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=recipe["epochs"])
    raise KeyError(f"알 수 없는 scheduler: {name!r}. 가능한 값: {list(SCHEDULERS)} 또는 없음")


def build_data(cfg: dict, data_dir: str, task: SegmentationTask, seed: int):
    """config의 `dataset` 키로 학습/검증 로더를 만든다.

    경로를 `argparse.Namespace`가 아니라 문자열로 받는다 — config 4개를 도는
    드라이버가 부를 물건이고, 그때 CLI 흉내를 내려고 Namespace를 만들어야 할 이유가 없다.

    Returns:
        ``(ds, val_ds, loader, val_loader)``.
    """
    kind = cfg.get("dataset", "s3dis")
    if kind not in DATASET_KINDS:
        # main()의 check_dataset_and_schema가 먼저 걸러내지만, 이 함수를 따로 부르는
        # 경로에서도 조용히 넘어가지 않게 남겨 둔다.
        raise KeyError(f"알 수 없는 dataset: {kind!r}. 가능한 값: {list(DATASET_KINDS)}")
    # 값은 resolve_recipe로만 읽는다 — 찍히는 레시피와 실제로 쓰는 값이 갈리면 안 된다.
    r = resolve_recipe(cfg)
    bs = r["batch_size"]
    # h5 랜덤 리드가 에폭당 2만 번이라 로딩을 학습 프로세스에서 동기로 하면 I/O에 묶인다.
    nw = r["num_workers"]
    # 워커를 쓸 때만 붙는 옵션들. `num_workers=0`이면 persistent_workers는 예외다.
    #   persistent_workers: 없으면 에폭마다 워커가 죽고 다시 뜬다(h5 핸들 재오픈 포함).
    #     30에폭 × 로더 2개면 60번이다.
    #   pin_memory: 페이지 고정 버퍼에서 복사해 H2D 전송이 비동기가 된다.
    lw = {"num_workers": nw, "pin_memory": True, "persistent_workers": True} if nw else {}
    if kind == "s3dis":
        area = r["test_area"]
        # 어느 Area를 뺐는지는 판정의 전제인데 stdout의 블록 수만으로는 알 수 없다.
        print(f"s3dis split: test_area={area}")
        ds = S3disDataset(data_dir, "train", test_area=area,
                          num_points=r["num_points"], seed=seed)
        # 파일별 블록 수를 찍는다 — 사전순/숫자순이 갈리는 정렬 사고는 총합이 같아
        # 개수 검증을 통과하므로, 사람이 눈으로 대조할 수 있는 곳이 하나 있어야 한다.
        print(f"s3dis files: {ds.file_order}")
        val_ds = S3disDataset(data_dir, "val", test_area=area,
                              num_points=r["num_points"], seed=seed)
        loader = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=task.collate,
                            generator=torch.Generator().manual_seed(seed), **lw)
        val_loader = DataLoader(val_ds, batch_size=bs, collate_fn=task.collate,
                                **lw)
    return ds, val_ds, loader, val_loader


def check_channels(recipe: dict, ds) -> None:
    """`model_kwargs.in_channels`가 데이터셋이 실제로 내보내는 채널 수와 같은지 본다.

    백본들도 `forward`에서 채널을 대조하므로 이것이 유일한 방어선은 아니다. 여기 두는
    이유는 **더 일찍, 더 정확한 곳을 가리켜서** 죽기 위해서다 — 백본은 텐서 shape를
    말하지만 고쳐야 할 것은 config의 `model_kwargs.in_channels` 한 줄이다. 데이터를
    다 읽은 뒤 첫 배치에서 죽는 것과 config를 읽자마자 죽는 것의 차이이기도 하다.
    """
    want, got = recipe["in_channels"], ds.channels
    if want != got:
        raise ValueError(
            f"model_kwargs.in_channels={want}인데 데이터셋 채널은 {got}다. "
            f"dataset {recipe['dataset']!r}에는 in_channels={got}를 쓸 것.")


def check_dataset_and_schema(cfg: dict) -> None:
    """`dataset` 값 자체와, 그것이 `class_schema`와 같은 데이터를 가리키는지를 본다.

    둘을 따로만 검사하면 데이터셋과 다른 클래스 스키마를 고른 조합이 모든 검사를
    통과한다. 라벨이 남의 이름표를 달고 찍히고, 없는 클래스가 mIoU 분모에 들어가
    수치까지 낮아진다 — 학습은 완주하고 어디에도 흔적이 남지 않는다.

    지금은 데이터셋과 스키마가 1:1이라 이름이 같아야 한다. 한 스키마를 여러 데이터셋이
    공유하게 되면 여기에 대응표를 두면 된다.
    """
    kind = cfg.get("dataset", "s3dis")
    if kind not in DATASET_KINDS:
        raise KeyError(f"알 수 없는 dataset: {kind!r}. 가능한 값: {list(DATASET_KINDS)}")
    key = cfg.get("class_schema", "s3dis")
    if kind != key:
        raise ValueError(
            f"dataset {kind!r}과 class_schema {key!r}가 다르다 — "
            f"다른 데이터셋의 클래스 이름으로 결과가 찍힌다. class_schema: {kind}로 둘 것.")


def _print_class_iou(schema, task) -> None:
    """직전 `evaluate`가 남긴 클래스별 IoU를 찍는다 — mIoU 한 숫자로는 희소 클래스
    실패가 가려진다. 이름은 스키마에서 받는다(라벨 정수를 이름으로 바꾸는 곳이
    두 군데가 되면 한쪽만 갱신되며 어긋난다).

    union이 0인 클래스도 `n/a`로 한 줄 찍는다. "IoU가 정확히 0인 클래스"를 셀 때 줄이
    없는 것과 0인 것은 정반대를 뜻한다 — 빠진 줄은 "그 클래스가 이 분할에 아예
    없었다"이지 "못 맞혔다"가 아니다.
    """
    for c in range(task.num_classes):
        if task.union[c]:
            print(f"  IoU[{schema.name(c)}] = {task.inter[c] / task.union[c]:.4f}"
                  f"  (union {task.union[c]} points)")
        else:
            print(f"  IoU[{schema.name(c)}] = n/a (union 0)")


def main(argv: list[str] | None = None) -> dict:
    """학습을 돌리고 **best 에폭 지표**를 돌려준다.

    반환값이 있는 것은 config 4개를 도는 비교표를 만들기 때문이다 — 드라이버가
    stdout을 긁어 숫자를 되찾는 일이 없어야 한다.
    """
    a = parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    # 레시피를 가장 먼저 푼다. 아래 모든 단계가 cfg가 아니라 이 사전에서 값을 읽어야
    # 찍히는 레시피와 실제로 도는 설정이 갈리지 않는다.
    recipe = resolve_recipe(cfg)

    # 순서가 중요하다 — 스키마 이름 자체가 오타면 "알 수 없는 스키마"가 더 정확한
    # 진단이다. 조합 검사를 먼저 돌리면 오타를 "둘이 다르다"로 보고해 엉뚱한 쪽을
    # 고치게 만든다.
    schema = get_schema(recipe["class_schema"])
    check_dataset_and_schema(cfg)
    if len(schema) != recipe["num_classes"]:
        # 스키마와 클래스 수가 어긋나면 학습은 완주하고 IoU 라벨만 밀린다.
        raise ValueError(
            f"class_schema {schema.key!r}는 {len(schema)}클래스인데 "
            f"num_classes={recipe['num_classes']}다.")

    # 시드 고정. 다만 DGCNN 경로는 시드를 고정해도 프로세스 간 재현되지 않는다
    # (GPU 비결정 연산) — 실행 간 편차를 실측하기 전에는 단일 실행 수치를 신뢰하지 말 것.
    seed = recipe["seed"]
    torch.manual_seed(seed)

    # 어떤 레시피가 이 수치를 냈는지는 산출물로 답해야 한다 — 키 오타는 조용히
    # 기본값으로 떨어지고 stdout에도 metrics.csv에도 흔적이 없다.
    print("recipe: " + " ".join(f"{k}={v}" for k, v in recipe.items()))

    task = SegmentationTask(num_classes=recipe["num_classes"],
                            class_weights=cfg.get("class_weights"))
    ds, val_ds, loader, val_loader = build_data(cfg, a.data, task, seed)
    check_channels(recipe, ds)
    print(f"blocks: train={len(ds)} val={len(val_ds)}")

    # 모델별 하이퍼파라미터를 config에서 연다. 없으면 생성자 기본값(= 논문 구성)이다 —
    # 기본값이 곧 학습 설정이면 공개 수치와의 대조가 코드 수정 없이는 불가능해진다.
    model = build_model(recipe["model"], recipe["num_classes"],
                        **(cfg.get("model_kwargs") or {}))
    opt = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
    sched = build_scheduler(opt, recipe)

    # config를 run 디렉터리에 그대로 남긴다 — 3시간짜리 run 4개를 순차로 돌고 나면
    # "어느 게 cosine이었나"는 기억이 아니라 산출물로 답해야 한다.
    run_logger = RunLogger(a.out, config=cfg)
    loggers = [run_logger]
    wcfg = cfg.get("wandb", {})
    # config의 enabled와 --wandb의 OR. 비교 config 4종은 model만 달라야 해서 켜자고
    # 파일 4개를 고치는 일이 없어야 한다.
    wandb_logger = None
    if wcfg.get("enabled", False) or a.wandb:
        from pcseg.train.wandb_logger import WandbLogger
        wandb_logger = WandbLogger(
            project=wcfg.get("project", "pcseg"),
            name=wcfg.get("name", Path(a.out).name),
            config=cfg,
            class_names=schema.names,
        )
        loggers.append(wandb_logger)
    trainer = Trainer(model, task, opt, cfg, loggers=loggers)
    try:
        trainer.fit(loader, val_loader, scheduler=sched)
    finally:
        # finish()를 try 밖에 두면 log_epoch의 예외(예: class_names 길이 불일치)가
        # 이 줄을 건너뛰어 wandb run이 "crashed" 상태로 남는다. 인스턴스를 직접 잡는다 —
        # loggers[-1]은 로거가 하나 더 붙는 날 말없이 엉뚱한 것을 가리킨다.
        if wandb_logger is not None:
            wandb_logger.finish()

    # 비교에는 best 에폭 mIoU를 쓴다 — 마지막 에폭과 best가 크게 벌어질 수 있다.
    # RunLogger가 best.pt를 고를 때 쓴 값 그대로다.
    if run_logger.best > float("-inf"):
        print(f"best {run_logger.monitor} = {run_logger.best:.4f}")
    # 마지막 에폭 상태의 클래스별 IoU — mIoU 한 숫자로는 희소 클래스 실패가 가려진다.
    metrics = trainer.evaluate(val_loader)
    print("last epoch:", metrics)
    _print_class_iou(schema, task)
    # 모델 비교는 **클래스별** IoU도 보는데 best 에폭의 클래스별 값은 metrics.csv에도
    # 없다. best.pt를 되읽어 한 번 더 평가한다 — 이게 없으면
    # best mIoU와 마지막 에폭 클래스별 IoU를 섞어 판정하게 된다.
    best_ckpt = Path(a.out) / "best.pt"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=trainer.device))
        metrics = trainer.evaluate(val_loader)
        print("best epoch:", metrics)
        _print_class_iou(schema, task)
    print("done")
    return metrics


if __name__ == "__main__":
    main()
