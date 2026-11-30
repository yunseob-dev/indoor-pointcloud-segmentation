"""`S3disDataset` — Area 홀드아웃 분할과 전처리본 계약 검증.

이 파일의 핵심은 정렬 회귀 게이트다. 파일 순서가 어긋나면 학습은 정상 완주하고
mIoU도 그럴듯하게 나오지만 검증 블록이 학습에 새어 판정이 무효가 된다.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")

from pcseg.data.s3dis import S3disDataset
from tests.fixtures.s3dis import SUBDIR, write_s3dis


def _areas(room_ids):
    """방 이름 목록에서 Area 번호 집합을 뽑는다."""
    return {int(r.split("_")[1]) for r in room_ids}


def test_area_split_is_disjoint_and_complete(tmp_path):
    write_s3dis(tmp_path, blocks_per_file=3)          # Area 1~12, 파일당 3블록
    tr = S3disDataset(tmp_path, "train", test_area=5, num_points=8)
    va = S3disDataset(tmp_path, "val", test_area=5, num_points=8)
    assert len(va) == 3 and len(tr) == 33             # 12파일 × 3 = 36
    assert _areas(va.room_ids) == {5}
    assert 5 not in _areas(tr.room_ids)                # 누수 없음


@pytest.mark.parametrize("area", [2, 3, 10, 11])
def test_block_order_follows_all_files_not_lexicographic(tmp_path, area):
    """정렬 회귀 게이트.

    사전순은 `_0,_1,_10,_11,_2,…`라 두 자리 수 파일에서 숫자순과 갈린다. 12파일
    픽스처에서 두 순서가 실제로 갈리는 것은 Area 3 이상이며(Area 1·2는 두 순서에서
    같은 자리라 게이트로 기능하지 못한다), Area 3·10·11에서 `sorted(rglob(...))`
    구현은 반드시 빨개진다.
    """
    import h5py

    write_s3dis(tmp_path, blocks_per_file=3)
    ds = S3disDataset(tmp_path, "val", test_area=area, num_points=8)
    assert _areas(ds.room_ids) == {area}
    # areas=(1..12)이므로 Area N은 파일 인덱스 N-1이다.
    want_file = tmp_path / SUBDIR / f"ply_data_all_{area - 1}.h5"
    with h5py.File(want_file) as f:
        want = f["data"][0]
    np.testing.assert_array_equal(ds[0]["points"].numpy(), want)


def test_area_split_is_per_block_not_per_file(tmp_path):
    """한 파일이 두 Area에 걸칠 때도 블록 단위로 갈라야 한다.

    실제 배포본은 한 파일에 여러 Area의 블록을 섞어 담는다. "파일의 첫 방이 맞으면
    파일 전체를 가져간다" 같은 파일 단위 버그는 경계를 넘는 파일에서만 드러난다.
    """
    import h5py

    # ply_data_all_2.h5의 4블록이 Area 3,3,5,5로 갈린다.
    write_s3dis(tmp_path, blocks_per_file=4, areas=(1, 2, (3, 5), 6))
    va = S3disDataset(tmp_path, "val", test_area=5, num_points=8)
    tr = S3disDataset(tmp_path, "train", test_area=5, num_points=8)

    assert len(va) == 2 and len(tr) == 14              # 파일 단위 버그면 4/12가 된다
    assert _areas(va.room_ids) == {5}
    assert _areas(tr.room_ids) == {1, 2, 3, 6}          # 경계 파일의 Area 3은 학습에 남는다

    with h5py.File(tmp_path / SUBDIR / "ply_data_all_2.h5") as f:
        want = f["data"][2:4]
    np.testing.assert_array_equal(va[0]["points"].numpy(), want[0])
    np.testing.assert_array_equal(va[1]["points"].numpy(), want[1])


def test_missing_all_files_raises(tmp_path):
    """추측 정렬로 폴백하지 않는다 — 조용히 어긋난 분할보다 멈추는 편이 낫다."""
    write_s3dis(tmp_path, num_points=8)
    (tmp_path / SUBDIR / "all_files.txt").unlink()
    with pytest.raises(FileNotFoundError, match="all_files.txt"):
        S3disDataset(tmp_path, "train", num_points=8)


def test_finds_data_in_nested_directory(tmp_path):
    """fetch_s3dis.py가 zip 최상위 디렉터리째 풀기 때문에 실제 파일은 한 단계 아래다."""
    write_s3dis(tmp_path, num_points=8, nested=True)
    assert len(S3disDataset(tmp_path, "train", test_area=5, num_points=8)) == 33


def test_sample_contract_is_nine_channels(tmp_path):
    write_s3dis(tmp_path, num_points=8)
    s = S3disDataset(tmp_path, "val", test_area=5, num_points=8)[0]
    assert s["points"].shape == (8, 9) and s["points"].dtype == torch.float32
    assert s["labels"].shape == (8,) and s["labels"].dtype == torch.int64


def test_channels_property_is_exposed(tmp_path):
    """train_seg.py가 model_kwargs.in_channels와 대조하는 데 쓴다."""
    write_s3dis(tmp_path, num_points=8)
    assert S3disDataset(tmp_path, "val", test_area=5, num_points=8).channels == 9


def test_num_points_mismatch_raises(tmp_path):
    write_s3dis(tmp_path, num_points=8)
    with pytest.raises(ValueError, match="4096"):
        S3disDataset(tmp_path, "val", test_area=5, num_points=4096)


def test_label_out_of_range_raises(tmp_path):
    import h5py

    write_s3dis(tmp_path, num_points=8)
    with h5py.File(tmp_path / SUBDIR / "ply_data_all_0.h5", "r+") as f:
        f["label"][0, 0] = 99
    with pytest.raises(ValueError, match="라벨"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)


def test_no_augment_returns_raw_channels(tmp_path):
    import h5py

    write_s3dis(tmp_path, num_points=8)
    with h5py.File(tmp_path / SUBDIR / "ply_data_all_4.h5") as f:   # Area_5
        want = f["data"][0]
    got = S3disDataset(tmp_path, "val", test_area=5, num_points=8,
                       augment=False)[0]["points"].numpy()
    np.testing.assert_array_equal(got, want)


def test_block_count_mismatch_raises(tmp_path):
    """room_filelist 줄 수와 블록 수가 어긋나면 멈춘다."""
    write_s3dis(tmp_path, num_points=8)
    p = tmp_path / SUBDIR / "room_filelist.txt"
    p.write_text(p.read_text(encoding="utf-8") + "Area_1_office_1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="블록 수"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)


def test_missing_room_filelist_raises(tmp_path):
    write_s3dis(tmp_path, num_points=8)
    (tmp_path / SUBDIR / "room_filelist.txt").unlink()
    with pytest.raises(FileNotFoundError):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)


def test_duplicate_extractions_raise(tmp_path):
    """루트 아래 전처리본이 둘이면 사전순 첫 번째를 조용히 고르지 않는다.

    부분 재다운로드나 중단된 `fetch_s3dis.py`가 남긴 예전 사본이 같은 루트에 있으면
    어느 쪽을 읽었는지 결과 문서에 남지 않는다. 지울 대상을 알려주고 멈춘다.
    """
    import shutil

    write_s3dis(tmp_path / "aaa", num_points=8)
    shutil.copytree(tmp_path / "aaa", tmp_path / "zzz")
    with pytest.raises(ValueError, match="all_files.txt"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)


def test_split_brain_metadata_raises(tmp_path):
    """블록은 A에서, Area 라벨은 B에서 오는 조합을 거부한다.

    두 사본의 블록 수가 같으면 블록 수 검사도 통과해 버린다 — 분할이 조용히 어긋난 채
    학습이 완주하는 최악의 경로다. `room_filelist.txt`는 `all_files.txt`와 같은
    디렉터리에서만 읽는다.
    """
    write_s3dis(tmp_path / "aaa", num_points=8)
    (tmp_path / "zzz").mkdir()
    (tmp_path / "aaa" / SUBDIR / "room_filelist.txt").rename(
        tmp_path / "zzz" / "room_filelist.txt")
    with pytest.raises(FileNotFoundError, match="room_filelist.txt"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)


@pytest.mark.parametrize("split", ["train", "val"])
def test_empty_split_raises(tmp_path, split):
    """분할이 비면 멈춘다. test_area 오타가 홀드아웃 없는 학습으로 완주하면 안 된다."""
    # Area 1~12뿐인 픽스처에서 test_area=99면 val이 비고, test_area=5·areas=(5,)면
    # train이 빈다 — 둘 다 판정이 성립하지 않는 구성이다.
    if split == "val":
        write_s3dis(tmp_path, num_points=8)
        test_area = 99
    else:
        write_s3dis(tmp_path, num_points=8, areas=(5, 5))
        test_area = 5
    with pytest.raises(ValueError, match="99|Area"):
        S3disDataset(tmp_path, split, test_area=test_area, num_points=8)


def test_empty_split_message_lists_present_areas(tmp_path):
    """오류 메시지가 실제로 존재하는 Area를 알려줘야 진단이 된다."""
    write_s3dis(tmp_path, num_points=8, areas=(1, 2, 3))
    with pytest.raises(ValueError) as e:
        S3disDataset(tmp_path, "val", test_area=99, num_points=8)
    assert "99" in str(e.value)
    assert "[1, 2, 3]" in str(e.value)


def test_augment_is_rejected(tmp_path):
    """9채널 중 6:9는 좌표에서 파생된 값이라 좌표만 회전시키면 둘이 어긋난다."""
    write_s3dis(tmp_path, num_points=8)
    with pytest.raises(ValueError, match="augment"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8, augment=True)


def test_negative_label_raises(tmp_path):
    """부호 있는 무시 라벨(-1)을 담은 변종 배포본은 손실 함수의 device assert로 터진다."""
    import h5py

    write_s3dis(tmp_path, num_points=8)
    p = tmp_path / SUBDIR / "ply_data_all_0.h5"
    with h5py.File(p, "r+") as f:
        lb = np.asarray(f["label"][...], dtype=np.int8)
        lb[0, 0] = -1
        del f["label"]
        f.create_dataset("label", data=lb)
    with pytest.raises(ValueError, match="라벨"):
        S3disDataset(tmp_path, "train", test_area=5, num_points=8)
