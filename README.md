# pointcloud-seg

포인트클라우드 시맨틱 세그멘테이션 백본 4종을 순수 PyTorch로 구현하고,
S3DIS Area 5에서 동일 조건으로 학습·비교한 저장소.

![정답과 Point Transformer 예측 — S3DIS Area 5 office_1](docs/images/rotation.gif)

| 모델 | 논문 | 구현 |
|---|---|---|
| PointNet | Qi et al., CVPR 2017 | `src/pcseg/models/pointnet_seg.py` |
| PointNet++ | Qi et al., NeurIPS 2017 | `src/pcseg/models/pointnet2_seg.py` |
| DGCNN | Wang et al., TOG 2019 | `src/pcseg/models/dgcnn_seg.py` |
| Point Transformer | Zhao et al., ICCV 2021 | `src/pcseg/models/point_transformer_seg.py` |

- **CUDA 확장 없음** — `pointops`, `torch-cluster` 미사용. FPS·kNN·ball query를 순수 PyTorch로 구현(`src/pcseg/models/ops.py`)하여 CPU에서도 동작
- **동일한 인터페이스** — `forward(B, N, in_channels) → (B, N, num_classes)`, 앞 3채널은 항상 좌표
- **config 차이는 `model` 키 하나뿐** — 테스트(`test_s3dis_configs_differ_only_in_model`)로 강제

## 결과 — S3DIS Area 5 (best epoch)

| 모델 | mIoU | OA | 에폭당 시간 | 파라미터 수 | 참고 공개치 |
|---|---|---|---|---|---|
| PointNet | 0.4410 | 0.8351 | 68 s | 841,549 | ~0.41 |
| DGCNN | 0.5097 | 0.8656 | 168 s | 1,081,741 | ~0.48 |
| PointNet++ | 0.5168 | 0.8524 | 485 s | 795,341 | ~0.53 |
| Point Transformer | **0.5836** | **0.8880** | 918 s | 3,965,005 | 0.704 |

- **환경**: RTX 4090, 30 epoch, Adam lr 0.001 + cosine, batch 16
- **입력**: 블록당 4,096점, 9채널 (xyz + rgb + 정규화 좌표)
- 참고 공개치는 재현 목표가 아님 — 아키텍처 축소·파이프라인 차이는 [`docs/REPORT.md`](docs/REPORT.md) 참조

![에폭별 검증 mIoU](docs/images/miou_curves.png)

- 바닥·천장은 PointNet만으로도 IoU 0.9 이상
- 문·의자·소파 등 지역 기하 의존 클래스에서 아키텍처 간 차이가 두드러짐
- beam은 전 모델 IoU ≈ 0 (균등 가중 손실에서 가장 희소한 클래스)

![클래스별 IoU](docs/images/class_iou.png)

학습에 사용하지 않은 Area 5의 `office_1` 방을 네 모델로 예측한 결과 (천장은 가시성을 위해 제거):

- 천장에 매달린 조명(정답: clutter) → 앞 세 모델은 ceiling으로 오분류, Point Transformer만 정답
- 오른쪽 위 문(door) → Point Transformer만 정확히 검출

![입력 · 정답 · 모델별 예측 — S3DIS Area 5 office_1](docs/images/predictions.png)

연구 질문·실험 설계·논의·한계를 담은 보고서는 [`docs/REPORT.md`](docs/REPORT.md),
런별 `config.yaml`·`metrics.csv`·`train.log`는 [`results/s3dis_area5/`](results/s3dis_area5/)에 있음.

그래프와 예측 이미지는 아래 스크립트로 재생성 가능 (체크포인트는 저장소에 미포함):

```bash
uv run --extra viz python scripts/plot_results.py
```

```bash
uv run --extra viz python scripts/render_predictions.py --room Area_5_office_1 --ckpt "runs/s3dis_{model}/best.pt" --gif docs/images/rotation.gif
```

## 설치

Python 3.11+, [uv](https://docs.astral.sh/uv/) 기준.

```bash
uv sync --extra dev
```

## 사용법

**1. 데이터 취득** — S3DIS 전처리본(`indoor3d_sem_seg_hdf5_data`, 1.68 GB) 다운로드.
첫 실행 시 SHA-256을 `sha256.json`에 기록하고, 이후 불일치 시 중단.

```bash
uv run python scripts/fetch_s3dis.py --out datas/s3dis
```

**2. 단일 모델 학습**

```bash
uv run python scripts/train_seg.py --config configs/s3dis_pointnet.yaml --data datas/s3dis --out runs/s3dis_pointnet
```

**3. 4종 순차 학습** — 시작 전 config 검증, 기존 결과가 있으면 `--force` 없이 건너뜀.

```bash
uv run python scripts/run_queue.py configs/queue/s3dis_area5.yaml
```

**4. 테스트** — CPU에서 수 초 내 완료. 실제 S3DIS 대신 합성 HDF5 픽스처 사용.

```bash
uv run --extra dev pytest -q
```

## 구조

```
src/pcseg/
  contracts/classes.py   클래스 이름·색상 스키마 (S3DIS 13클래스)
  data/base.py           블록 데이터셋 공통 골격 (증강·입력 검증)
  data/s3dis.py          S3DIS HDF5 전처리본 직독, Area 단위 분할
  models/                백본 4종 + 공통 기하 연산 (FPS, kNN, ball query)
  train/                 학습 루프, 손실·mIoU, CSV/wandb 로거
scripts/                 데이터 취득, 학습, 큐 러너, 시각화
configs/                 모델별 config, 4종 비교 큐
results/s3dis_area5/     실험 산출물 (config, metrics, log)
```

## 데이터셋

S3DIS는 이 저장소에 포함되어 있지 않음. 사용 시 원저작자의 배포 조건을 따를 것.

> I. Armeni, O. Sener, A. Zamir, H. Jiang, I. Brilakis, M. Fischer, S. Savarese.
> *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.
