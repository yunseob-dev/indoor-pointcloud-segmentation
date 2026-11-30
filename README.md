# pointcloud-seg

포인트클라우드 시맨틱 세그멘테이션 백본 4종을 순수 PyTorch로 구현하고, S3DIS Area5에서
**같은 조건으로** 학습해 비교한 저장소입니다.

![정답과 Point Transformer 예측 — S3DIS Area 5 office_1](docs/images/rotation.gif)

| 모델 | 논문 | 구현 |
|---|---|---|
| PointNet | Qi et al., CVPR 2017 | `src/pcseg/models/pointnet_seg.py` |
| PointNet++ | Qi et al., NeurIPS 2017 | `src/pcseg/models/pointnet2_seg.py` |
| DGCNN | Wang et al., TOG 2019 | `src/pcseg/models/dgcnn_seg.py` |
| Point Transformer | Zhao et al., ICCV 2021 | `src/pcseg/models/point_transformer_seg.py` |

- CUDA 확장(`pointops`, `torch-cluster`)에 의존하지 않습니다. FPS·kNN·ball query는
  `src/pcseg/models/ops.py`에 순수 PyTorch로 있어 CPU에서도 전부 돕니다.
- 네 백본은 같은 계약을 지킵니다: `forward (B, N, in_channels) → (B, N, num_classes)`,
  앞 3채널은 항상 좌표입니다.
- config 4개는 `model` 키 하나만 다르고, 테스트(`test_s3dis_configs_differ_only_in_model`)가
  이를 강제합니다.

## 결과 — S3DIS Area5 (best 에폭)

| 모델 | mIoU | OA | 에폭당 | 파라미터 | 참고 공개치 |
|---|---|---|---|---|---|
| PointNet | 0.4410 | 0.8351 | 68 s | 841,549 | ~0.41 |
| DGCNN | 0.5097 | 0.8656 | 168 s | 1,081,741 | ~0.48 |
| PointNet++ | 0.5168 | 0.8524 | 485 s | 795,341 | ~0.53 |
| Point Transformer | **0.5836** | **0.8880** | 918 s | 3,965,005 | 0.704 |

RTX 4090, 30에폭, Adam lr 0.001 + cosine, batch 16, 블록당 4,096점, 9채널 입력.
참고 공개치는 목표가 아닙니다. 아키텍처를 줄인 부분과 입력 파이프라인 차이는
[`docs/RESULTS.md`](docs/RESULTS.md)에 있습니다.

![에폭별 검증 mIoU](docs/images/miou_curves.png)

바닥·천장은 PointNet도 이미 0.9 이상을 맞히고, 아키텍처 개선은 문·의자·소파처럼 지역
기하를 봐야 구분되는 클래스에서 나옵니다. beam은 모든 모델에서 거의 0입니다(균등 가중
손실에서 가장 희소한 클래스).

![클래스별 IoU](docs/images/class_iou.png)

학습에 쓰지 않은 Area 5의 방 하나(office_1)를 네 모델로 예측한 결과입니다. 천장은 방 안이
보이도록 숨겼습니다. 천장에 매달린 조명(정답은 clutter, 회색)을 앞의 세 모델은 ceiling(하늘색)으로
칠하고, 오른쪽 위의 문(주황색)은 Point Transformer만 제대로 잡습니다.

![입력 · 정답 · 모델별 예측 — S3DIS Area 5 office_1](docs/images/predictions.png)

관찰과 해석은 [`docs/RESULTS.md`](docs/RESULTS.md)에, 런별
`config.yaml`·`metrics.csv`·`train.log`는 [`results/s3dis_area5/`](results/s3dis_area5/)에 있습니다.
그래프는 `scripts/plot_results.py`로, 예측 이미지와 GIF는 학습한 체크포인트로
`scripts/render_predictions.py`를 돌려 다시 만들 수 있습니다(체크포인트는 저장소에 넣지 않았습니다).

```bash
uv run --extra viz python scripts/plot_results.py
```

```bash
uv run --extra viz python scripts/render_predictions.py --room Area_5_office_1 --ckpt "runs/s3dis_{model}/best.pt" --gif docs/images/rotation.gif
```

## 설치

Python 3.11 이상, [uv](https://docs.astral.sh/uv/) 기준입니다.

```bash
uv sync --extra dev
```

## 사용법

S3DIS 전처리본(`indoor3d_sem_seg_hdf5_data`, 1.68 GB)을 받습니다. 첫 취득 때 SHA-256을
`sha256.json`에 기록하고, 이후 실행에서 달라지면 멈춥니다.

```bash
uv run python scripts/fetch_s3dis.py --out datas/s3dis
```

모델 하나를 학습합니다.

```bash
uv run python scripts/train_seg.py --config configs/s3dis_pointnet.yaml --data datas/s3dis --out runs/s3dis_pointnet
```

4종을 순서대로 학습합니다. 시작 전에 큐의 config를 전부 검증하고, 이미 결과가 있는 런은
`--force` 없이는 덮어쓰지 않습니다.

```bash
uv run python scripts/run_queue.py configs/queue/s3dis_area5.yaml
```

테스트는 CPU에서 몇 초 안에 끝납니다. 실제 S3DIS 대신 합성 HDF5 픽스처를 씁니다.

```bash
uv run --extra dev pytest -q
```

## 구조

```
src/pcseg/
  contracts/classes.py   클래스 이름·색상 스키마 (S3DIS 13클래스)
  data/base.py           블록 데이터셋 공통 골격 (증강·입력 검증)
  data/s3dis.py          S3DIS HDF5 전처리본 직독, Area 단위 분할
  models/                백본 4종 + 공통 블록·기하 연산
  train/                 학습 루프, 손실·mIoU, CSV/wandb 로거
scripts/                 데이터 취득, 학습, 학습 큐 러너
configs/                 모델별 config, 4종 비교 큐
results/s3dis_area5/     실험 산출물
```

## 데이터셋

S3DIS는 이 저장소에 포함되어 있지 않습니다. 사용하려면 S3DIS 배포 조건을 따라야 합니다.

> I. Armeni, O. Sener, A. Zamir, H. Jiang, I. Brilakis, M. Fischer, S. Savarese.
> *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.
