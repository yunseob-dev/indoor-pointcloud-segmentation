"""S3DIS 취득 스크립트 계약 — 해시 검증 분기만 본다. 네트워크는 타지 않는다.

미러가 조용히 바뀌면 원인 불명의 수치 변동이 생긴다. 그래서 첫 취득 때 SHA-256을
기록하고 이후에는 대조한다 — 이 파일은 그 대조 논리만 검증한다.
"""
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from fetch_s3dis import ARTIFACTS, ensure_file, extract, load_hashes, main, save_hashes


def _fake_downloader(payload: bytes):
    """URL을 받아 파일에 payload를 쓰는 가짜 다운로더. 호출 횟수를 센다.

    크기 대조(check_size)는 기본으로 켜져 있으므로, 크기를 보는 테스트가 아니면
    `check_size=False`로 끄고 쓴다.
    """
    calls = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    return download, calls


def test_처음_받으면_해시를_계산해_기록한다(tmp_path):
    download, calls = _fake_downloader(b"s3dis")
    ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)

    assert len(calls) == 1
    assert load_hashes(tmp_path)[ARTIFACTS[0].name] == hashlib.sha256(b"s3dis").hexdigest()


def test_기록과_일치하면_다시_받지_않는다(tmp_path):
    download, calls = _fake_downloader(b"s3dis")
    ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)
    ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)

    assert len(calls) == 1  # 두 번째는 스킵


def test_기록과_다르면_ValueError로_멈춘다(tmp_path):
    download, _ = _fake_downloader(b"s3dis")
    ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)

    # 미러가 바뀌었거나 파일이 손상된 상황.
    (tmp_path / ARTIFACTS[0].name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)


def test_해시_기록은_사람이_읽는_JSON이다(tmp_path):
    save_hashes(tmp_path, {"a.zip": "0" * 64})
    text = (tmp_path / "sha256.json").read_text(encoding="utf-8")
    assert json.loads(text) == {"a.zip": "0" * 64}


def test_기록_파일이_없으면_빈_사전이다(tmp_path):
    assert load_hashes(tmp_path) == {}


def test_전처리본이_기본_대상이고_원본은_선택이다():
    """1.68 GB 전처리본만 기본으로 받는다 — 원본 4.4 GB는 --raw일 때만."""
    assert ARTIFACTS[0].name == "indoor3d_sem_seg_hdf5_data.zip"
    assert ARTIFACTS[0].optional is False
    assert any(a.optional for a in ARTIFACTS)


def test_기대_크기는_아직_실측되지_않은_상수다():
    """미러가 알려준 값을 그대로 적어둔 것뿐이다 — 실제 다운로드로 확인한 적이 없다.

    첫 취득에서 이 값이 틀린 것으로 드러나면 상수를 고치고 이 테스트도 함께 고친다.
    지금 이 단언이 지키는 것은 "크기 검증에 쓸 상수가 존재한다"는 것뿐이다.
    """
    assert ARTIFACTS[0].size > 0


def test_크기가_다르면_받다_끊긴_것으로_보고_거부한다(tmp_path):
    download, _ = _fake_downloader(b"too short")
    with pytest.raises(ValueError, match="크기"):
        ensure_file(ARTIFACTS[0], tmp_path, download=download)


def test_크기가_맞으면_통과하고_해시를_기록한다(tmp_path):
    """크기 대조는 기본으로 켜져 있다 — 사용자가 플래그를 기억해야 방어되면 안 된다."""
    payload = b"x" * 32
    small = replace(ARTIFACTS[0], size=len(payload))
    download, _ = _fake_downloader(payload)
    ensure_file(small, tmp_path, download=download)
    assert load_hashes(tmp_path)[small.name] == hashlib.sha256(payload).hexdigest()


def test_크기가_어긋나면_잘린_파일을_지운다(tmp_path):
    """남겨두면 다음 실행이 그 잘린 파일의 해시를 정답으로 굳힌다."""
    download, _ = _fake_downloader(b"too short")
    with pytest.raises(ValueError, match="크기"):
        ensure_file(ARTIFACTS[0], tmp_path, download=download)
    assert not (tmp_path / ARTIFACTS[0].name).exists()


def test_accept_new_hash면_기록을_갱신한다(tmp_path):
    """미러 변경을 사람이 확인한 뒤의 유일한 탈출구다."""
    download, _ = _fake_downloader(b"s3dis")
    ensure_file(ARTIFACTS[0], tmp_path, download=download, check_size=False)
    (tmp_path / ARTIFACTS[0].name).write_bytes(b"new mirror")

    ensure_file(ARTIFACTS[0], tmp_path, download=download,
                check_size=False, accept_new_hash=True)
    assert load_hashes(tmp_path)[ARTIFACTS[0].name] == hashlib.sha256(b"new mirror").hexdigest()


def _make_zip(path: Path, inner: str = "data/a.txt") -> Path:
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(inner, "hello")
    return path


def test_압축을_풀고_마커를_남긴다(tmp_path):
    z = _make_zip(tmp_path / "pack.zip")
    extract(z, tmp_path / "out")
    assert (tmp_path / "out" / "data" / "a.txt").read_text() == "hello"
    assert (tmp_path / "out" / ".pack.extracted").exists()


def test_마커가_있으면_다시_풀지_않는다(tmp_path):
    """zip 이름과 최상위 디렉터리 이름이 다르면 이름 추측으로는 스킵 판정이 안 된다."""
    z = _make_zip(tmp_path / "pack.zip")
    out = tmp_path / "out"
    extract(z, out)
    (out / "data" / "a.txt").write_text("edited")
    extract(z, out)
    assert (out / "data" / "a.txt").read_text() == "edited"   # 덮어쓰지 않았다


def test_main은_실패를_종료코드_1로_바꾼다(tmp_path, monkeypatch):
    """1.7 GB 다운로드 도중 raw traceback을 뱉지 않는다.

    다운로더는 monkeypatch로 막는다 — `ensure_file`이 호출 시점에 모듈 속성을 읽으므로
    이 테스트가 실제 네트워크를 타는 일은 없다.
    """
    def boom(url, dest, timeout=60.0):
        raise OSError("미러 응답 없음")

    monkeypatch.setattr("fetch_s3dis._urlretrieve", boom)
    assert main(["--out", str(tmp_path)]) == 1


def test_다운로더를_주지_않아도_네트워크를_타지_않는다(tmp_path, monkeypatch):
    """기본 인자에 함수를 박아두면 monkeypatch가 무력화된다 — 그 회귀를 막는다."""
    seen = []
    monkeypatch.setattr("fetch_s3dis._urlretrieve",
                        lambda url, dest, timeout=60.0: seen.append(url))
    # 메시지는 OS·로캘에 따라 다르다(POSIX "No such file" vs Windows
    # "[WinError 2] 지정된 파일을 찾을 수 없습니다"). 예외 종류로만 묶는다.
    with pytest.raises(FileNotFoundError):
        ensure_file(ARTIFACTS[0], tmp_path)      # 가짜 다운로더가 파일을 안 만든다
    assert seen == [ARTIFACTS[0].url]
