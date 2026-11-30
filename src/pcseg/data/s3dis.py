"""S3DIS 전처리본(indoor3d_sem_seg_hdf5_data) 어댑터 — Area 홀드아웃 프로토콜.

전처리본은 이미 4096점 블록으로 잘려 있고 9채널
``(x, y, z, r, g, b, x_norm, y_norm, z_norm)``을 담는다. 이것이 공개 수치가 쓰는 표준
입력이므로 여기서 다시 정규화하거나 재샘플링하지 않는다 — 우리가 손대는 순간 그
수치와 대조할 수 없게 된다.

``room_filelist.txt``가 블록 순서와 1:1로 방 이름(``Area_5_office_1``)을 적어 두며,
Area 번호가 곧 학습/검증 분할이다.

**파일 순서는 ``all_files.txt``가 정한다.** 디렉터리를 사전순으로 훑으면 안 된다 —
파일명이 ``ply_data_all_0.h5``~``ply_data_all_23.h5``라 사전순은
``0, 1, 10, 11, …, 19, 2, 20, …``으로 숫자순이 아니고, ``room_filelist.txt``의 줄
순서와 어긋나 Area 분할이 조용히 오염된다. 학습은 정상 완주하고 mIoU도 그럴듯하게
나오므로 판정이 무효가 된 사실이 드러나지 않는다. 추측 정렬로 폴백하지 않고 멈춘다.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pcseg.contracts.classes import S3DIS_SCHEMA
from pcseg.data.base import PointBlockDataset

_AREA_RE = re.compile(r"^Area_(\d+)_")
ROOM_FILELIST = "room_filelist.txt"
ALL_FILES = "all_files.txt"
NUM_CHANNELS = 9


def _find_one(root: Path, name: str) -> Path:
    """루트 아래 어디든 있는 파일 하나를 찾는다.

    ``fetch_s3dis.py``가 zip 최상위 디렉터리를 그대로 풀기 때문에 실제 경로는
    ``<root>/indoor3d_sem_seg_hdf5_data/`` 아래다. 루트 직속만 보면 못 찾는다.

    후보가 둘 이상이면 고르지 않고 멈춘다. 부분 재다운로드나 중단된 ``fetch_s3dis.py``,
    같은 루트에 남은 예전 사본이면 사전순 첫 번째가 조용히 뽑히는데, 어느 사본을 읽었는지
    결과 문서 어디에도 남지 않는다.
    """
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(
            f"{root} 아래에서 {name}을 찾지 못했다. "
            "fetch_s3dis.py로 전처리본을 받고 압축을 풀었는지 확인할 것.")
    if len(hits) > 1:
        found = "\n  ".join(str(h) for h in hits)
        raise ValueError(
            f"{root} 아래에 {name}이 {len(hits)}개 있다 — 어느 전처리본을 쓸지 정할 수 없다.\n"
            f"  {found}\n"
            "전처리본을 하나만 남기고 나머지를 지울 것.")
    return hits[0]


def read_block_index(root: Path) -> tuple[list[Path], list[str]]:
    """``(h5 파일 목록, 블록별 방 이름)``을 정본 순서로 읽는다.

    학습 프로토콜(test_area)을 모르는 순수 조회라 시각화 앱도 그대로 쓴다 — 분할
    로직이 두 곳에 복제되지 않게 하려는 것이다.

    두 메타데이터 파일은 **같은 디렉터리에서만** 읽는다. 각자 따로 찾으면 블록은 A
    사본에서, Area 라벨은 B 사본에서 올 수 있고 두 사본의 블록 수가 같으면 아래 블록 수
    검사도 통과한다 — 분할이 조용히 어긋난 채 학습이 완주하는 최악의 경로다.
    """
    all_files = _find_one(root, ALL_FILES)
    base = all_files.parent
    files: list[Path] = []
    for line in all_files.read_text(encoding="utf-8").split():
        # all_files.txt는 배포본에 따라 "indoor3d_sem_seg_hdf5_data/x.h5" 또는
        # "data/indoor3d_sem_seg_hdf5_data/x.h5" 형태다 — 파일명만 신뢰한다.
        p = base / Path(line).name
        if not p.exists():
            raise FileNotFoundError(f"{ALL_FILES}가 가리키는 {p}가 없다.")
        files.append(p)
    room_path = base / ROOM_FILELIST
    if not room_path.exists():
        raise FileNotFoundError(
            f"{ALL_FILES}와 같은 디렉터리에 {ROOM_FILELIST}가 없다: {room_path}. "
            "전처리본이 완전히 풀렸는지 확인할 것 — 다른 디렉터리의 사본을 대신 쓰지 않는다.")
    rooms = room_path.read_text(encoding="utf-8").split()
    return files, rooms


def area_of(room: str) -> int:
    """``"Area_5_office_1"`` → ``5``. 방 이름에서 Area 번호를 읽는다.

    문자열을 잘라 쓰지 않는다 — ``room.split("_")[1]``은 이름이 깨져 있어도 그럴듯한
    값을 만들어 내거나 엉뚱한 곳에서 ``int()``로 터진다. 여기서 이름을 못 읽으면 멈춘다.
    """
    m = _AREA_RE.match(room)
    if not m:
        raise ValueError(f"{ROOM_FILELIST}의 방 이름에서 Area를 못 읽었다: {room!r}")
    return int(m.group(1))


def _num_blocks(path: Path) -> int:
    """h5 파일의 블록 수. shape만 읽으므로 배열을 메모리에 올리지 않는다."""
    import h5py

    with h5py.File(path, "r") as f:
        return int(f["data"].shape[0])


def expand_blocks(
    root: Path,
    block_count: Callable[[Path], int] = _num_blocks,
) -> tuple[list[tuple[Path, int]], list[str]]:
    """``([(h5 경로, 파일 내 블록 인덱스), ...], 블록별 방 이름)``을 정본 순서로 만든다.

    ``all_files.txt``가 정한 파일 순서대로 각 파일의 블록을 펼친 것이 곧
    ``room_filelist.txt``가 전제하는 전역 블록 순서다. **블록↔방 대응 규칙은 여기
    한 곳에만 둔다** — 학습(`S3disDataset`)과 시각화 앱이 각자 펼치면 둘이 어긋나도
    앱은 학습이 쓰지 않는 대응을 그럴듯하게 보여준다.

    Args:
        root: 전처리본이 풀린 디렉터리.
        block_count: 파일별 블록 수를 구하는 함수. 기본은 shape만 읽는다. 학습 경로는
            점 수·채널 수·라벨 범위까지 검증하는 자기 함수를, 앱은 캐시된 함수를 넘긴다.

    Raises:
        ValueError: 블록 수와 ``room_filelist.txt`` 줄 수가 다를 때.
    """
    files, rooms = read_block_index(root)
    counts = [block_count(f) for f in files]
    index: list[tuple[Path, int]] = []
    for f, n in zip(files, counts, strict=True):
        index += [(f, i) for i in range(n)]
    if len(index) != len(rooms):
        per_file = [(f.name, n) for f, n in zip(files, counts, strict=True)]
        raise ValueError(
            f"블록 수 {len(index)}와 {ROOM_FILELIST} 줄 수 {len(rooms)}가 다르다. "
            f"전처리본이 우리 가정과 다른 구성이다. 파일별 블록 수: {per_file}")
    return index, rooms


class S3disDataset(PointBlockDataset):
    """Args:
        root: ``fetch_s3dis.py --out``이 푼 디렉터리. ``*.h5``와 ``room_filelist.txt``가
            있어야 한다.
        split: ``"train"``(test_area 제외 전부) 또는 ``"val"``(test_area만).
        test_area: 검증으로 뺄 Area 번호. 공개 수치는 5를 쓴다.
        num_points: 블록당 점 수. 전처리본과 다르면 즉시 멈춘다.
        augment: False만 받는다. 6:9 채널이 좌표에서 파생된 정규화 좌표라, 좌표만
            회전시키면 둘이 어긋난다. 표준 프로토콜 재현이 목적이므로 레시피에 손대지
            않는다 — True면 즉시 멈춘다.
    """

    def __init__(self, root: str | Path, split: str, test_area: int = 5,
                 num_points: int = 4096, augment: bool = False, seed: int = 0):
        super().__init__(num_points=num_points, augment=augment, seed=seed)
        if split not in ("train", "val"):
            raise ValueError(f"split은 'train' 또는 'val'이어야 한다: {split!r}")
        if augment:
            # YAML 키 하나로 표준 레시피가 깨지는데 학습은 그럴듯한 수치까지 내고 끝난다.
            raise ValueError(
                f"augment={augment!r}는 S3DIS 전처리본에 쓸 수 없다. 6:9 채널은 좌표에서 "
                "파생된 방 기준 정규화 좌표라 앞 3채널만 회전시키면 두 좌표가 어긋난다. "
                "표준 프로토콜 재현이 목적이므로 augment: false로 둘 것.")
        self.root = Path(root)
        self.split = split
        self.test_area = test_area

        # 블록을 펼치는 규칙은 expand_blocks 한 곳에 있다(앱과 공유). 여기서는 블록 수를
        # 세는 김에 점 수·채널 수·라벨 범위까지 검증하는 _probe를 끼워 넣는다.
        # h5 핸들은 여기서 열지 않는다: DataLoader가 fork하면 부모의 핸들이 워커에서
        # 깨진다. 워커별로 첫 load_block 때 연다.
        self.file_order: list[tuple[str, int]] = []

        def probe(path: Path) -> int:
            n = self._probe(path, num_points)
            self.file_order.append((path.name, n))
            return n

        index, all_rooms = expand_blocks(self.root, probe)

        keep = [i for i, room in enumerate(all_rooms)
                if (area_of(room) == test_area) == (split == "val")]
        self.blocks = [index[i] for i in keep]
        self.room_ids = [all_rooms[i] for i in keep]
        if not self.blocks:
            # val이 비면 홀드아웃 없는 학습이, train이 비면 학습 데이터 없는 학습이 된다.
            # 둘 다 끝까지 완주하고 수치를 뱉으므로 여기서 멈춘다.
            present = sorted({area_of(r) for r in all_rooms})
            raise ValueError(
                f"test_area={test_area}, split={split!r}의 분할이 비어 있다. "
                f"전처리본에 있는 Area: {present}. "
                "설정(data.test_area)의 오타이거나 전처리본이 우리 가정과 다른 구성이다.")
        self._handles: dict[Path, object] = {}

    @property
    def channels(self) -> int:
        """입력 채널 수. `train_seg.py`가 `model_kwargs.in_channels`와 대조한다."""
        return NUM_CHANNELS

    def _probe(self, path: Path, num_points: int) -> int:
        """블록 수를 세면서 점 수·채널 수·라벨 범위를 검증한다.

        조용히 재샘플링하면 표준 프로토콜이 아니게 되는데 그 사실이 결과 문서 어디에도
        남지 않는다. 학습 시작 전에 멈추는 편이 낫다.
        """
        import h5py

        with h5py.File(path, "r") as f:
            b, n, c = f["data"].shape
            if n != num_points:
                raise ValueError(
                    f"{path.name}: 블록당 {n}점인데 num_points={num_points}다. "
                    "전처리본은 4096점 고정이며 재샘플링하지 않는다.")
            if c != NUM_CHANNELS:
                raise ValueError(f"{path.name}: 채널이 {NUM_CHANNELS}가 아니라 {c}다.")
            label = f["label"][...]
            hi = int(label.max())
            if hi >= len(S3DIS_SCHEMA):
                raise ValueError(
                    f"{path.name}: 라벨 최대값 {hi}가 클래스 수 {len(S3DIS_SCHEMA)}를 넘는다.")
            # 부호 있는 무시 라벨(-1)을 담은 변종 배포본은 상한 검사만으론 통과하고,
            # 한참 뒤 손실 함수 안에서 device-side assert로 터진다.
            lo = int(label.min())
            if lo < 0:
                raise ValueError(
                    f"{path.name}: 라벨 최소값 {lo}가 음수다. 무시 라벨을 쓰는 변종 "
                    "전처리본이며 표준 프로토콜(0~12)과 다르다.")
        return b

    def _file(self, path: Path):
        """워커별 지연 오픈. fork된 워커가 부모의 핸들을 물려받으면 안 된다."""
        import h5py

        h = self._handles.get(path)
        if h is None:
            h = self._handles[path] = h5py.File(path, "r")
        return h

    def __len__(self) -> int:
        return len(self.blocks)

    def load_block(self, index: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """전처리된 블록을 그대로 읽는다. ``rng``는 쓰지 않는다 — 이 경로에는 샘플링도
        증강도 없다(전처리본이 이미 4096점으로 잘려 있고 증강은 ``__init__``이 막는다).
        """
        path, i = self.blocks[index]
        f = self._file(path)
        # h5py는 on-disk dtype을 그대로 준다 — label은 uint8이라 int64 캐스팅이 필수다.
        x = np.asarray(f["data"][i], dtype=np.float32)      # (num_points, 9)
        lb = np.asarray(f["label"][i], dtype=np.int64)      # (num_points,)
        return x, lb

    def __getstate__(self):
        # 열린 h5 핸들은 pickle되지 않는다 — 워커 spawn 시 걸린다.
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state
