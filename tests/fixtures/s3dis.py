"""S3DIS 전처리본(indoor3d_sem_seg_hdf5_data)을 축소 모방한 합성 픽스처.

실제 파일은 1.7 GB라 테스트에 쓸 수 없다. 여기서는 구조를 같게 만든다 —
파일당 (B, num_points, 9) data + (B, num_points) label, 블록 순서와 1:1 대응하는
room_filelist.txt, 그리고 **파일 순서의 정본인 all_files.txt**.

이 픽스처의 일은 실제 배포본보다 **까다로운 쪽으로** 닮는 것이다. 여기가 실제보다
쉬우면 Area 분할 버그가 테스트를 통과하고, 학습은 정상 종료하면서 검증 블록이 섞인
mIoU를 낸다 — 조용히 틀린 수치가 나오는 것이 이 하네스가 막으려는 바로 그 실패다.

기본 파일 수가 12개인 것은 우연이 아니다. 파일이 10개 미만이면 사전순과 숫자순이
같아져 정렬 버그가 테스트를 그대로 통과한다 — 실제 배포본은 24개이고
`ply_data_all_10.h5`가 `ply_data_all_2.h5`보다 앞서므로, 그 상황을 재현하려면
두 자리 수가 나와야 한다.

실제 배포본과 마찬가지로 h5는 하위 디렉터리(`indoor3d_sem_seg_hdf5_data/`)에 둔다.

**`num_points` 기본값 8은 의도적으로 실제(4096)와 다르다.** 테스트를 가볍게 하려는
것이며, `S3disDataset`은 설정된 `num_points`를 h5의 실제 점 수와 대조하므로 이
픽스처를 쓰는 테스트는 같은 값(기본 8)을 데이터셋에도 넘겨야 한다. 4096 검증 경로를
보려면 `write_s3dis(..., num_points=4096)`가 아니라 데이터셋 쪽에 4096을 넘겨
`ValueError`가 나는지 본다.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

SUBDIR = "indoor3d_sem_seg_hdf5_data"

#: 실제 배포본의 방 이름은 제각각이다. 전부 같은 이름을 쓰면 방 기준 로직이 검증되지
#: 않으므로, 결정적으로 순환시켜 여러 이름을 만든다.
ROOM_NAMES = (
    "conferenceRoom_1", "hallway_3", "office_12", "storage_2",
    "WC_1", "openspace_1", "lounge_2", "pantry_1",
)

AreaSpec = int | tuple[int, ...]


def _block_areas(spec: AreaSpec, blocks_per_file: int) -> list[int]:
    """파일 하나의 블록별 Area 번호를 만든다. 튜플이면 한 파일 안에서 Area가 갈린다."""
    if isinstance(spec, int):
        return [spec] * blocks_per_file
    if len(spec) > blocks_per_file:
        raise ValueError(
            f"한 파일에 Area {len(spec)}개를 담으려면 blocks_per_file이 그 이상이어야 한다 "
            f"(현재 {blocks_per_file}). 블록 없는 Area가 조용히 생기는 것을 막는다.")
    return [spec[j * len(spec) // blocks_per_file] for j in range(blocks_per_file)]


def write_s3dis(root: Path, *, num_points: int = 8, blocks_per_file: int = 3,
                areas: tuple[AreaSpec, ...] = tuple(range(1, 13)),
                num_classes: int = 13, nested: bool = True,
                all_files_prefix: str = "data/") -> Path:
    """`areas[i]`에 해당하는 블록을 담은 h5를 `ply_data_all_{i}.h5`로 쓴다.

    Args:
        root: 쓸 최상위 디렉터리.
        num_points: 블록당 점 수. 기본 8은 실제(4096)와 다르며, 같은 값을
            `S3disDataset`에도 넘겨야 한다(모듈 docstring 참조).
        blocks_per_file: 파일당 블록 수.
        areas: 파일별 Area 지정. 원소가 `int`면 그 파일의 모든 블록이 한 Area에
            속하고(기본값의 1:1 대응), 튜플이면 그 파일 안에서 블록이 나열 순서대로
            여러 Area에 걸친다. **실제 배포본은 한 파일에 여러 방·여러 Area의 블록을
            섞어 담고 한 Area가 여러 파일에 흩어진다.** Area 분할은 블록 단위로
            판정하므로, "파일의 첫 방이 맞으면 파일 전체를 가져간다" 같은 파일 단위
            버그는 경계를 넘는 파일이 있어야만 드러난다.
        num_classes: 라벨 값의 상한(배타).
        nested: True면 `root/indoor3d_sem_seg_hdf5_data/` 아래에 쓴다(실제와 동일).
        all_files_prefix: `all_files.txt` 각 줄에 붙일 접두사. **기본값 `"data/"`가
            실제 배포본의 형식**이다 — 실제 파일은 `data/indoor3d_sem_seg_hdf5_data/
            ply_data_all_0.h5`처럼 적혀 있어, 압축 해제 루트에 그대로 이어붙이면
            존재하지 않는 경로가 된다. 어댑터는 줄에서 파일 이름만 뽑아 써야 하며,
            픽스처가 접두사 없는 형식만 만들면 그 방어가 검증되지 않는다. 접두사 없는
            형식을 함께 보고 싶은 테스트는 `""`를 넘긴다.

    Returns:
        h5와 텍스트 목록이 실제로 놓인 디렉터리(`nested`면 `root/SUBDIR`).

    Raises:
        ValueError: 한 파일에 담으라고 지정한 Area 수가 `blocks_per_file`보다 클 때.
    """
    root = Path(root)
    data_dir = root / SUBDIR if nested else root
    data_dir.mkdir(parents=True, exist_ok=True)

    rooms: list[str] = []
    names: list[str] = []
    for i, spec in enumerate(areas):
        rng = np.random.default_rng(i)
        data = rng.random((blocks_per_file, num_points, 9)).astype(np.float32)
        label = rng.integers(0, num_classes, (blocks_per_file, num_points)).astype(np.uint8)
        name = f"ply_data_all_{i}.h5"
        with h5py.File(data_dir / name, "w") as f:
            f.create_dataset("data", data=data)
            f.create_dataset("label", data=label)
        rel = f"{SUBDIR}/{name}" if nested else name
        names.append(all_files_prefix + rel)
        for area in _block_areas(spec, blocks_per_file):
            rooms.append(f"Area_{area}_{ROOM_NAMES[len(rooms) % len(ROOM_NAMES)]}")

    (data_dir / "room_filelist.txt").write_text("\n".join(rooms) + "\n", encoding="utf-8")
    (data_dir / "all_files.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return data_dir
