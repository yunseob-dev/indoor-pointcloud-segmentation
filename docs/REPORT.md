# 동일 조건에서 본 포인트클라우드 세그멘테이션 백본 4종 비교 — S3DIS Area 5

## 요약

- **목적**: PointNet, DGCNN, PointNet++, Point Transformer를 같은 데이터·레시피·하드웨어로 학습해 성능 차이가 어디서 오는지 분석
- **방법**: 4종을 순수 PyTorch로 구현, S3DIS Area 5 hold-out에서 30 epoch 학습. config는 `model` 키 하나만 다름
- **주요 결과**
  - mIoU: PointNet 0.441 < DGCNN 0.510 < PointNet++ 0.517 < Point Transformer 0.584 — 논문 발표 순서와 일치
  - 성능 향상은 대부분 가구·문 등 지역 기하 의존 클래스에서 발생 (가구 평균 IoU +0.224, 대형 평면 +0.028)
  - 가장 희소한 beam은 모델이 좋아질수록 오히려 IoU 감소 (0.003 → 0.000)
- **결론**: 성능을 가르는 것은 모델 용량보다 지역 구조를 보는 귀납 편향. 희소 클래스는 아키텍처가 아니라 손실 설계로 풀어야 할 문제

---

## 1. 서론

### 1.1 배경

- 포인트클라우드 시맨틱 세그멘테이션은 점마다 클래스를 예측하는 과제
- 2017년 이후 PointNet → PointNet++ / DGCNN → Point Transformer로 백본이 발전
- 그러나 논문별 공개 수치는 서로 다른 학습 레시피·입력 파이프라인·증강에서 나와, **아키텍처 자체의 기여**를 분리해 보기 어려움

### 1.2 연구 질문

| | 질문 |
|---|---|
| **RQ1** | 같은 조건에서 학습하면 4종의 성능 순위가 논문 발표 순서를 따르는가? |
| **RQ2** | 성능 향상은 어떤 클래스에서 나오는가? |
| **RQ3** | 정확도 향상에 드는 계산 비용은 얼마인가? |
| **RQ4** | 아키텍처 개선으로 해결되지 않는 문제는 무엇인가? |

### 1.3 부차 목적 — 구현 검증

- 4종 모두 직접 구현했으므로, 비교에 앞서 구현이 정상인지 판정해야 함
- 판정 기준(§3.5)은 **결과를 보기 전에 정했고, 결과를 본 뒤 수정하지 않음**

---

## 2. 비교 대상 모델

| 모델 | 핵심 아이디어 | 지역 구조를 보는 방식 |
|---|---|---|
| PointNet (Qi et al., 2017) | 점별 MLP + 전역 max pooling | 없음 (전역 특징만 사용) |
| PointNet++ (Qi et al., 2017) | 계층적 Set Abstraction | 유클리드 공간 ball query 그룹핑 |
| DGCNN (Wang et al., 2019) | EdgeConv, 층마다 그래프 재구성 | 특징 공간 kNN |
| Point Transformer (Zhao et al., 2021) | 지역 벡터 self-attention | kNN 이웃 내 attention |

- PointNet ↔ PointNet++: "지역 구조를 보느냐"만 다른 대조군 쌍
- PointNet++ ↔ DGCNN: 지역성을 **좌표 공간**에서 보느냐 **특징 공간**에서 보느냐의 대조

---

## 3. 실험 설계

### 3.1 데이터

- **데이터셋**: S3DIS 전처리본 `indoor3d_sem_seg_hdf5_data`
  - 건물 3동을 스캔한 6개 Area, 방 272개, 13클래스
  - 방을 1 m × 1 m 블록으로 자르고 블록당 4,096점 샘플링
- **입력 채널 (9)**: 블록 로컬 XYZ + RGB + 방 크기로 정규화한 좌표
- **분할**: Area 5 hold-out (S3DIS 표준 프로토콜)

| | Area | 방 | 블록 |
|---|---|---|---|
| 학습 | 1, 2, 3, 4, 6 | 204 | 16,733 |
| 평가 | 5 | 68 | 6,852 |

- **클래스 (13)**
  - 구조물: ceiling, floor, wall, beam, column, window, door
  - 가구·기타: table, chair, sofa, bookcase, board, clutter

### 3.2 모델 구현

- **순수 PyTorch**: CUDA 확장(`pointops`, `torch-cluster`) 없이 FPS·kNN·ball query 구현
- **공통 인터페이스**: `forward(B, N, 9) → (B, N, 13)`
- **논문 대비 축소한 부분** (같은 GPU에서 4종 모두 30 epoch을 돌리기 위함)

| 모델 | 논문 구성과 다른 점 | 파라미터 수 |
|---|---|---|
| PointNet | conv 한 층 적음, T-Net 제거 | 841,549 |
| DGCNN | EdgeConv가 단일 conv (공식 semseg는 2층) | 1,081,741 |
| PointNet++ | Set Abstraction 3단 (공식 4단), 마지막 FP skip은 좌표 3채널 | 795,341 |
| Point Transformer | 인코더 4단계, 시작 채널 32, k=16 (논문 5단계) | 3,965,005 |

### 3.3 학습 프로토콜

4종 모두 아래 조건이 동일하며, 테스트(`test_s3dis_configs_differ_only_in_model`)로 강제함.

| 항목 | 값 |
|---|---|
| epochs | 30 |
| optimizer | Adam, lr 0.001 |
| scheduler | Cosine annealing (T_max = 30) |
| batch size | 16 |
| 손실 | 점별 cross-entropy, 클래스 가중치 없음(균등) |
| 증강 | 없음 |
| seed | 0 |
| 하드웨어 | RTX 4090, PyTorch 2.6.0 + CUDA 12.4 |

- **튜닝하지 않음**: 레시피 자체가 비교 변수가 되지 않도록 모델별 조정 없이 고정
- **증강을 끈 이유**: 정규화 좌표 채널(6~8)이 좌표에서 파생된 값이라, XYZ만 회전하면 두 좌표가 서로 어긋남
- **cosine 스케줄을 쓴 이유**: 상수 lr에서는 에폭 간 mIoU 진동(최대 25%)이 모델 간 차이보다 컸음

### 3.4 평가 지표

- **mIoU**: Area 5 전체 블록의 점을 누적해 클래스별 IoU를 구한 뒤 13클래스 평균
- **OA**: 전체 점 정확도
- **보고 기준**: best epoch (괄호로 last epoch도 병기)
- 블록 단위 평가이며, 방 단위 재조립이나 다중 예측 투표는 하지 않음

### 3.5 사전 판정 기준

- 공개 수치와의 **절대 대조는 쓰지 않음** — 레시피·아키텍처가 공개 구성과 달라 미달을 버그로 오판할 위험
- 대신 구현이 정상이라면 반드시 넘어야 할 **상대 기준**을 사전에 정의
- 판정 대상은 PointNet·DGCNN (Point Transformer는 입력 파이프라인이 공개 구성과 달라 제외)

| 기준 | 내용 | 등급 |
|---|---|---|
| **P1** | mIoU ≥ 0.35, ceiling·floor·wall IoU 각 ≥ 0.7 | 필수 |
| **P2** | IoU가 정확히 0인 클래스 ≤ 2개 | 필수 |
| **P3** | best mIoU 순서가 PointNet < DGCNN < PointNet++ < Point Transformer | 참고 |

---

## 4. 결과

### 4.1 전체 성능

| 모델 | best mIoU (epoch) | last mIoU | OA | 에폭당 시간 | 총 학습 시간 |
|---|---|---|---|---|---|
| PointNet | 0.4410 (22) | 0.4398 | 0.8351 | 68 s | 34분 |
| DGCNN | 0.5097 (23) | 0.5028 | 0.8656 | 168 s | 1.4 h |
| PointNet++ | 0.5168 (13) | 0.5161 | 0.8524 | 485 s | 4.0 h |
| Point Transformer | **0.5836** (17) | **0.5798** | **0.8880** | 918 s | 7.6 h |

- 4종 모두 30 epoch 완주 (총 13.7시간, 실패 0건)
- best와 last의 차이는 0.0007~0.0069로 작음 — best epoch 선택 효과는 제한적

### 4.2 학습 곡선

![에폭별 검증 mIoU](images/miou_curves.png)

| epoch | PointNet | DGCNN | PointNet++ | Point Transformer |
|---|---|---|---|---|
| 1 | 0.3321 | 0.3998 | 0.3792 | 0.4327 |
| 5 | 0.3743 | 0.4493 | 0.4409 | 0.5312 |
| 10 | 0.4155 | 0.4689 | 0.4932 | 0.5606 |
| 20 | 0.4198 | 0.4936 | 0.5103 | 0.5798 |
| 30 | 0.4398 | 0.5028 | 0.5161 | 0.5799 |

- 4종 모두 20~30 epoch에서 수렴
- PointNet 최하위·Point Transformer 최상위는 1 epoch부터 유지. DGCNN과 PointNet++는 10 epoch 전후에 역전
- Point Transformer는 5 epoch(0.531)에 이미 다른 세 모델의 best를 넘어섬

### 4.3 클래스별 IoU

![클래스별 IoU](images/class_iou.png)

| 클래스 | PointNet | DGCNN | PointNet++ | Point Transformer |
|---|---|---|---|---|
| ceiling | 0.9086 | 0.9178 | 0.9055 | **0.9338** |
| floor | 0.9745 | **0.9788** | 0.9711 | 0.9737 |
| wall | 0.7266 | 0.7685 | 0.7341 | **0.7853** |
| beam | **0.0029** | 0.0003 | 0.0000 | 0.0000 |
| column | 0.0722 | 0.0883 | **0.1210** | 0.1085 |
| window | 0.4950 | 0.5224 | 0.4941 | **0.5510** |
| door | 0.0752 | 0.2795 | 0.2333 | **0.5106** |
| table | 0.6114 | 0.6863 | 0.6708 | **0.7797** |
| chair | 0.5421 | 0.7069 | 0.7306 | **0.8375** |
| sofa | 0.0454 | 0.2065 | 0.2993 | **0.3729** |
| bookcase | 0.4646 | 0.5595 | 0.5633 | **0.6087** |
| board | 0.3938 | 0.4170 | 0.5260 | **0.5792** |
| clutter | 0.4206 | 0.4944 | 0.4696 | **0.5456** |

클래스 그룹별 평균 IoU:

| 그룹 | PointNet | DGCNN | PointNet++ | Point Transformer | Δ (PT − PN) |
|---|---|---|---|---|---|
| 대형 평면 (ceiling, floor, wall) | 0.870 | 0.888 | 0.870 | 0.898 | +0.028 |
| 구조 세부 (beam, column, window, door) | 0.161 | 0.223 | 0.212 | 0.293 | +0.131 |
| 가구 (table, chair, sofa, bookcase, board) | 0.412 | 0.515 | 0.558 | 0.636 | **+0.224** |

### 4.4 정성 결과

학습에 사용하지 않은 Area 5의 `office_1` 방 예측 (천장은 가시성을 위해 제거):

![입력 · 정답 · 모델별 예측](images/predictions.png)

| 모델 | 이 방의 점 정확도 |
|---|---|
| PointNet | 0.788 |
| DGCNN | 0.860 |
| PointNet++ | 0.823 |
| Point Transformer | 0.923 |

- 천장에 매달린 조명(정답: clutter) → 앞 세 모델은 ceiling으로 오분류, Point Transformer만 정답
- 오른쪽 위 문(door) → Point Transformer만 형태대로 분할
- 방 하나에 대한 예시이며, 일반화된 결론의 근거는 §4.1~4.3의 정량 결과

### 4.5 사전 판정 결과

| 기준 | PointNet | DGCNN | 판정 |
|---|---|---|---|
| P1: mIoU ≥ 0.35 | 0.4410 | 0.5097 | **통과** |
| P1: ceiling / floor / wall ≥ 0.7 | 0.909 / 0.975 / 0.727 | 0.918 / 0.979 / 0.769 | **통과** |
| P2: IoU = 0인 클래스 ≤ 2 | 0개 | 0개 | **통과** |
| P3: 세대 순서 보존 | — | — | **성립** (DGCNN·PointNet++ 순서는 유보, §6) |

→ 구현은 정상으로 판정. 이하 논의는 이 구현을 전제로 함.

---

## 5. 논의

### 5.1 RQ1 — 순위는 논문 발표 순서를 따르는가?

- **따른다**: PointNet < DGCNN < PointNet++ < Point Transformer
- 아키텍처를 축소하고 레시피를 통일해도 논문이 주장한 개선 방향이 유지됨
- **단, DGCNN과 PointNet++는 사실상 동률** (차이 0.0071)
  - 단일 seed라 실행 간 편차를 모름 → 두 모델의 순서는 확정할 수 없음
  - 나머지 격차(0.069, 0.067)는 이 정도 편차로 뒤집히기 어려운 크기

### 5.2 RQ2 — 성능 향상은 어디서 오는가?

- **지역 구조가 결정적**
  - PointNet → PointNet++: mIoU **+0.076**, 파라미터는 오히려 감소 (842K → 795K)
  - 두 모델의 차이는 지역 그룹핑 유무뿐 → 성능을 만든 것은 용량이 아니라 귀납 편향
- **지역성의 구현 방식은 결과에 큰 차이를 만들지 않음**
  - 좌표 공간 그룹핑(PointNet++) 0.517 vs 특징 공간 kNN(DGCNN) 0.510
- **향상은 클래스에 따라 고르지 않음**
  - 대형 평면: PointNet이 이미 0.87 → 이후 모델의 추가 이득 +0.03에 그침
  - 가구: +0.22, door: +0.44 (0.075 → 0.511)
  - 해석: 바닥·천장·벽은 높이와 전역 위치만으로 구분 가능 → 전역 특징으로 충분. 의자·문은 주변 형상을 봐야 구분 가능 → 지역 구조 모델링이 필요
- **door의 큰 개선에 대한 해석**: 문은 벽과 거의 같은 평면에 있어 국소 기하만으로는 경계가 모호함. 이웃 간 관계를 가중하는 attention이 이 구분에 유리했던 것으로 보임 (본 실험에서 원인을 분리 검증하지는 않음)

### 5.3 RQ3 — 비용 대비 효율

| 비교 | mIoU 증가 | 시간 배율 | 파라미터 배율 |
|---|---|---|---|
| PointNet → DGCNN | +0.069 (+16%) | 2.5× | 1.3× |
| PointNet → PointNet++ | +0.076 (+17%) | 7.1× | 0.9× |
| PointNet → Point Transformer | +0.143 (+32%) | 13.5× | 4.7× |

- 비용 대비 효율은 **DGCNN이 가장 좋음** — PointNet++와 비슷한 성능을 1/3 시간에 달성
- Point Transformer는 절대 성능 최고지만 한계 비용이 큼
- **주의**: PointNet++와 Point Transformer의 시간에는 파이썬 루프 FPS 구현이 크게 기여 → CUDA 커널 기반 구현에서는 배율이 작아질 것

### 5.4 RQ4 — 아키텍처로 해결되지 않는 문제

- **beam은 모델이 좋아질수록 IoU가 떨어짐**: 0.0029 → 0.0003 → 0.0000 → 0.0000
  - beam은 평가셋 union 8만~19만 점으로 가장 희소한 클래스
  - 균등 가중 cross-entropy에서는 이 클래스를 통째로 포기해도 손실이 거의 늘지 않음
  - 잘 학습되는 모델일수록 그 최적해에 더 정확히 수렴
- **column(최고 0.121), sofa(최고 0.373)도 모든 모델에서 약함**
  - 공통점: 희소하거나 wall과 기하가 유사 (S3DIS의 기둥은 대부분 벽에 붙어 있음)
- → 표현력의 문제가 아니라 **손실 설계와 클래스 불균형의 문제**. 클래스 가중치, focal loss, 희소 클래스 샘플링으로 다뤄야 함

### 5.5 공개 수치와의 격차

| 모델 | 본 실험 | 공개치 | 차이 |
|---|---|---|---|
| PointNet | 0.441 | ~0.41 | +0.03 |
| DGCNN | 0.510 | ~0.48 | +0.03 |
| PointNet++ | 0.517 | ~0.53 | −0.01 |
| Point Transformer | 0.584 | 0.704 | −0.12 |

- 앞의 세 모델은 공개치 ±0.03 이내 — 축소 구현임에도 비슷한 수준
  - 일부가 오히려 높은 것은 학습 레시피(30 epoch cosine)가 공개 레시피와 다르기 때문
- Point Transformer의 −0.12는 **입력 파이프라인 차이**로 설명됨
  - 공개치: 방 전체를 0.04 m 그리드로 샘플링한 입력
  - 본 실험: 1 m 블록 4,096점 → 블록 경계에서 잘린 문맥은 attention으로도 복구 불가
  - 즉, Point Transformer의 장점인 넓은 수용 영역이 블록 입력에서 제한됨

### 5.6 부수 발견 — 데이터 로딩 병목

- 초기 실행에서 GPU 사용률 1~25%, 데이터 로더 워커 4개는 CPU 98%
  - 원인: 샘플마다 HDF5 랜덤 읽기 (에폭당 약 23,600회)
- `num_workers` 4 → 12, `persistent_workers`·`pin_memory` 활성화 → PointNet 에폭 **167.5 s → 62.9 s (2.7배)**
- 무거운 모델은 이득 없음 — 에폭 시간은 로딩과 연산 중 큰 쪽이 결정
- 가벼운 모델의 학습 시간 비교는 데이터 파이프라인 설정에 민감하다는 점을 시사

---

## 6. 한계

| 한계 | 영향 |
|---|---|
| **단일 seed** | 실행 간 편차 미측정 → DGCNN·PointNet++ 순위(차이 0.007) 확정 불가 |
| **별도 검증셋 없음** | Area 5로 best epoch을 골라 평가셋 정보가 선택에 쓰임. best–last 차이가 ≤ 0.007이라 영향은 작으나, last 기준도 함께 보고함 |
| **단일 fold** | 6-fold 교차 검증이 아닌 Area 5 hold-out만 수행 |
| **축소 아키텍처** | 논문 원 구성의 성능과 직접 비교 불가. 특히 Point Transformer는 축소 폭이 큼 |
| **블록 단위 입력·평가** | 블록 경계 문맥 손실, 방 단위 투표 없음 → 넓은 문맥을 쓰는 모델에 불리 |
| **증강·클래스 가중치 없음** | 희소 클래스 성능이 과소평가됨. 레시피 효과는 분리했지만 각 모델의 최선 성능은 아님 |
| **시간 측정** | 파이썬 FPS 구현과 WSL2 환경 기준 → 다른 구현·환경의 비용비와 다를 수 있음 |

---

## 7. 향후 과제

- **다중 seed (3~5회)**: 평균 ± 표준편차로 보고해 DGCNN·PointNet++ 순위 확정
- **손실 설계 실험**: 클래스 가중치, focal loss로 beam·column·sofa 개선 여부 확인 (RQ4 검증)
- **방 단위 입력**: 그리드 샘플링 + 슬라이딩 윈도 투표로 Point Transformer 격차 재측정
- **증강 재설계**: 정규화 좌표 채널을 회전 후 재계산해 좌표 일관성을 유지하는 증강 도입
- **CUDA FPS 커널**: 아키텍처 고유 비용과 구현 비용을 분리한 효율 비교

---

## 8. 결론

- 같은 조건에서 학습한 4종 백본의 순위는 논문 발표 순서를 따름 (**RQ1**)
- 성능을 가르는 핵심은 모델 용량이 아니라 **지역 구조를 보는 귀납 편향**이며, 그 이득은 가구·문처럼 지역 기하가 중요한 클래스에 집중됨 (**RQ2**)
- 비용 대비 효율은 DGCNN이 가장 좋고, Point Transformer는 최고 성능을 13배 시간에 얻음 (**RQ3**)
- 희소 클래스(beam)는 아키텍처가 좋아질수록 오히려 나빠지며, 이는 **손실 설계로 풀어야 할 문제** (**RQ4**)

---

## 참고문헌

1. C. R. Qi, H. Su, K. Mo, L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation.* CVPR 2017.
2. C. R. Qi, L. Yi, H. Su, L. J. Guibas. *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017.
3. Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, J. M. Solomon. *Dynamic Graph CNN for Learning on Point Clouds.* ACM TOG 2019.
4. H. Zhao, L. Jiang, J. Jia, P. Torr, V. Koltun. *Point Transformer.* ICCV 2021.
5. I. Armeni, O. Sener, A. Zamir, H. Jiang, I. Brilakis, M. Fischer, S. Savarese. *3D Semantic Parsing of Large-Scale Indoor Spaces.* CVPR 2016.

## 부록 — 재현

- 런별 `config.yaml`·`metrics.csv`·`train.log`: [`results/s3dis_area5/`](../results/s3dis_area5/)
- 학습: `uv run python scripts/run_queue.py configs/queue/s3dis_area5.yaml`
- 그래프: `uv run --extra viz python scripts/plot_results.py`
- 예측 이미지: `uv run --extra viz python scripts/render_predictions.py --ckpt "runs/s3dis_{model}/best.pt"`
