"""wandb 온라인 로깅. RunLogger와 나란히 Trainer.loggers에 넣어 쓴다."""
from __future__ import annotations

from collections.abc import Sequence


class WandbLogger:
    def __init__(self, project: str, name: str, config: dict,
                 class_names: Sequence[str] | None = None):
        """wandb run을 연다.

        Args:
            project: wandb 프로젝트 이름.
            name: wandb run 이름.
            config: run에 붙일 하이퍼파라미터 딕셔너리.
            class_names: 라벨 순서대로의 클래스 이름. None(또는 빈 시퀀스)이면
                ``class_{c}``로 적는다. 값을 주면 길이가 ``task.num_classes``와
                정확히 같아야 하며, 다르면 첫 에폭에서 ValueError로 죽는다.
                train/은 어떤 데이터셋인지 몰라야 하므로 이름을 밖에서 받는다.
        """
        import wandb  # 미설치면 여기서 ImportError 전파 — 조용한 폴백 없음
        self._names = tuple(class_names) if class_names is not None else ()
        self._run = wandb.init(project=project, name=name, config=config)

    def log_epoch(self, epoch: int, metrics: dict, task=None) -> None:
        payload = dict(metrics)
        if task is not None:
            if self._names and len(self._names) != task.num_classes:
                # 이름 개수가 안 맞으면 곡선 절반이 엉뚱한 클래스 이름을 달고 남는다.
                # 이름 없는(class_0) 로그보다 이름이 틀린 로그가 더 나쁘고, 이건
                # 데이터 이상이 아니라 호출부 배선 실수라 첫 에폭에서 바로 세운다.
                raise ValueError(
                    f"class_names 길이({len(self._names)})가 "
                    f"task.num_classes({task.num_classes})와 다릅니다 — "
                    "다른 데이터셋의 클래스 이름을 넘긴 것은 아닌지 확인하세요."
                )
            for c in range(task.num_classes):
                if task.union[c]:
                    # 이름을 아예 안 준 경우에만 인덱스로 적는다 — 로깅이 학습을
                    # 죽이면 안 되니 곡선은 남긴다. (contracts.classes의
                    # ClassSchema.name()은 범위 밖 라벨을 UNKNOWN(c)로 적지만,
                    # train/은 contracts를 import하지 않는 계층 규칙이라 재사용하지 않는다.)
                    key = self._names[c] if c < len(self._names) else f"class_{c}"
                    payload[f"iou/{key}"] = task.inter[c] / task.union[c]
        self._run.log(payload, step=epoch)

    def save_checkpoint(self, model, metrics: dict) -> None:
        pass  # 체크포인트는 RunLogger가 로컬에 저장; wandb는 곡선만 담당

    def finish(self) -> None:
        self._run.finish()
