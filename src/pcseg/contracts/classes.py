"""라벨 정수 ↔ 이름·색상 대응. 데이터셋마다 클래스 집합이 다르므로 값으로 다룬다.

S3DIS는 13클래스다. 학습 스크립트가 클래스 이름을 하드코딩하면 데이터셋을 바꿀 때마다
깨지므로, 이 모듈이 그 대응을 한 곳에 모은다. 로직이 없는 순수 데이터라 최하층 ``contracts``에 둔다.
"""
from __future__ import annotations

from dataclasses import dataclass

_UNKNOWN_COLOR = "#000000"


@dataclass(frozen=True)
class ClassSchema:
    """한 데이터셋의 클래스 집합. 인덱스가 곧 라벨 정수다.

    Attributes:
        key: config에서 이 스키마를 고르는 이름(예: ``"s3dis"``).
        names: 라벨 순서대로의 클래스 이름.
        colors: 시각화용 hex 색상. ``names``와 길이가 같아야 한다.
    """

    key: str
    names: tuple[str, ...]
    colors: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.names) != len(self.colors):
            raise ValueError(
                f"{self.key}: names {len(self.names)}개와 colors {len(self.colors)}개가 다르다")

    def __len__(self) -> int:
        return len(self.names)

    def name(self, label: int) -> str:
        """범위 밖 라벨에서 예외를 던지지 않는다 — 시각화가 이상 데이터에서 죽으면
        진단 도구로서 쓸모가 없다.

        따라서 이 메서드는 라벨 범위의 방어선이 아니다. 방어선은 데이터셋 쪽에 있다 —
        ``S3disDataset``은 ``__init__``의 ``_probe``에서 라벨 상·하한을 검증해 학습 전에 멈춘다.
        """
        if 0 <= label < len(self.names):
            return self.names[label]
        return f"UNKNOWN({label})"

    def color(self, label: int) -> str:
        """:meth:`name`과 같은 정책 — 범위 밖 라벨은 예외 대신 검정으로 칠한다.
        예외로 바꾸지 말 것: 시각화가 이상 데이터를 그리다 죽으면 안 된다.
        정상 클래스는 검정을 쓰지 않으므로 검정 자체가 이상 신호다."""
        if 0 <= label < len(self.colors):
            return self.colors[label]
        return _UNKNOWN_COLOR


# S3DIS 표준 13클래스. 순서는 indoor3d_sem_seg_hdf5_data의 라벨 정수 순이다.
S3DIS_SCHEMA = ClassSchema(
    key="s3dis",
    names=("ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"),
    colors=("#9edae5", "#c49c94", "#c7c7c7", "#8c564b", "#c44e52", "#1f77b4",
            "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#e377c2", "#bcbd22",
            "#7f7f7f"),
)

SCHEMA_REGISTRY: dict[str, ClassSchema] = {
    S3DIS_SCHEMA.key: S3DIS_SCHEMA,
}


def get_schema(key: str) -> ClassSchema:
    """config의 스키마 이름으로 스키마를 찾는다.

    ``SCHEMA_REGISTRY[key]``를 직접 쓰면 오타에서 맨 ``KeyError``만 나와 config의
    어느 값이 틀렸는지 알 수 없다. 여기서 유효한 키를 함께 알려준다.

    Raises:
        ValueError: ``key``가 등록되지 않은 이름일 때.
    """
    try:
        return SCHEMA_REGISTRY[key]
    except KeyError:
        valid = ", ".join(sorted(SCHEMA_REGISTRY))
        raise ValueError(f"알 수 없는 클래스 스키마 {key!r} — 가능한 값: {valid}") from None
