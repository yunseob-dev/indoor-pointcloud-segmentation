"""S3DIS 합성 픽스처 자체를 검증한다.

이 픽스처는 나중에 `S3disDataset`의 Area 분할을 검증하는 유일한 근거가 된다.
픽스처가 실제 배포본보다 **쉬우면** 분할 버그가 테스트를 통과하고, 학습은 정상
종료하면서 조용히 오염된 mIoU를 낸다. 그래서 픽스처가 지키기로 한 성질
(사전순≠기록순, 줄 수 대응, Area 혼재)을 산문이 아니라 테스트로 못 박는다.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from tests.fixtures.s3dis import SUBDIR, write_s3dis


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_default_areas_break_lexicographic_order(tmp_path):
    """기본 `areas`에서 사전순과 기록순이 실제로 갈린다 — 이 픽스처의 존재 이유다."""
    data_dir = write_s3dis(tmp_path)
    names = [line.split("/")[-1] for line in _lines(data_dir / "all_files.txt")]

    assert len(names) == 12
    assert sorted(names) != names
    # 두 자리 수가 있어야 갈린다: ply_data_all_10.h5 < ply_data_all_2.h5
    assert sorted(names).index("ply_data_all_10.h5") < sorted(names).index("ply_data_all_2.h5")


def test_all_files_uses_real_archive_prefix(tmp_path):
    """기본 형식은 실제 배포본과 같은 `data/{SUBDIR}/{name}`이다 (루트 기준 상대경로가 아니다)."""
    data_dir = write_s3dis(tmp_path)
    lines = _lines(data_dir / "all_files.txt")

    assert lines[0] == f"data/{SUBDIR}/ply_data_all_0.h5"
    assert not (tmp_path / lines[0]).exists()  # 그대로 이어붙이면 실패하는 형식


def test_all_files_prefix_can_be_dropped(tmp_path):
    """`all_files_prefix=""`로 접두사 없는 형식도 만들 수 있다 (양쪽 파라미터라이즈용)."""
    data_dir = write_s3dis(tmp_path, all_files_prefix="")
    lines = _lines(data_dir / "all_files.txt")

    assert lines[0] == f"{SUBDIR}/ply_data_all_0.h5"
    assert (tmp_path / lines[0]).exists()


def test_all_files_order_matches_write_order(tmp_path):
    """all_files.txt의 줄 순서는 기록 순서(파일 인덱스 순)와 같다."""
    data_dir = write_s3dis(tmp_path)
    names = [line.split("/")[-1] for line in _lines(data_dir / "all_files.txt")]

    assert names == [f"ply_data_all_{i}.h5" for i in range(12)]
    assert {p.name for p in data_dir.glob("*.h5")} == set(names)


def test_room_filelist_line_count_matches_total_blocks(tmp_path):
    """room_filelist.txt는 블록마다 한 줄 — 파일 수 × 파일당 블록 수와 같아야 한다."""
    data_dir = write_s3dis(tmp_path, blocks_per_file=4)

    assert len(_lines(data_dir / "room_filelist.txt")) == 12 * 4


def test_h5_contents_have_expected_shapes_and_dtypes(tmp_path):
    """h5는 실제 배포본과 같은 키·랭크·dtype을 가진다 (점 수만 축소)."""
    data_dir = write_s3dis(tmp_path, num_points=8, blocks_per_file=3)

    with h5py.File(data_dir / "ply_data_all_0.h5", "r") as f:
        data = f["data"][:]
        label = f["label"][:]

    assert data.shape == (3, 8, 9)
    assert data.dtype == np.float32
    assert label.shape == (3, 8)
    assert label.dtype == np.uint8
    assert label.max() < 13


def test_nested_places_files_under_subdir(tmp_path):
    """nested=True면 하위 디렉터리에, False면 루트에 쓴다."""
    data_dir = write_s3dis(tmp_path)
    assert data_dir == tmp_path / SUBDIR
    assert (tmp_path / SUBDIR / "ply_data_all_0.h5").exists()
    assert not (tmp_path / "ply_data_all_0.h5").exists()


def test_flat_layout_writes_at_root(tmp_path):
    data_dir = write_s3dis(tmp_path, nested=False)
    assert data_dir == tmp_path
    assert (tmp_path / "ply_data_all_0.h5").exists()
    assert not (tmp_path / SUBDIR).exists()
    assert _lines(tmp_path / "all_files.txt")[0] == "data/ply_data_all_0.h5"


def test_file_can_straddle_two_areas(tmp_path):
    """한 파일이 Area 경계를 넘는 경우 — 실제 배포본이 그렇고, 분할 버그가 숨는 자리다."""
    data_dir = write_s3dis(tmp_path, areas=(1, (4, 5), 6), blocks_per_file=4)
    rooms = _lines(data_dir / "room_filelist.txt")

    assert len(rooms) == 3 * 4
    areas_of_block = [int(r.split("_")[1]) for r in rooms]
    # 파일 0 → Area 1, 파일 1 → Area 4·5 혼재, 파일 2 → Area 6
    assert areas_of_block[0:4] == [1, 1, 1, 1]
    assert areas_of_block[4:8] == [4, 4, 5, 5]
    assert areas_of_block[8:12] == [6, 6, 6, 6]


def test_straddling_more_areas_than_blocks_raises(tmp_path):
    """블록보다 Area가 많으면 조용히 누락되는 대신 멈춘다."""
    with pytest.raises(ValueError, match="blocks_per_file"):
        write_s3dis(tmp_path, areas=((1, 2, 3),), blocks_per_file=2)


def test_room_names_vary(tmp_path):
    """방 이름이 전부 같으면 방 기준 로직이 검증되지 않는다 — 결정적으로 여러 이름을 쓴다."""
    data_dir = write_s3dis(tmp_path)
    rooms = _lines(data_dir / "room_filelist.txt")
    suffixes = {r.split("_", 2)[2] for r in rooms}

    assert len(suffixes) > 1
    assert rooms == _lines(write_s3dis(tmp_path / "again") / "room_filelist.txt")
