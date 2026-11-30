"""S3DIS 데이터셋 취득 — HuggingFace 미러에서 받고 SHA-256으로 고정한다.

기본은 전처리본(`indoor3d_sem_seg_hdf5_data.zip`)만 받는다. 이 zip 안의 4096점 블록이
공개 수치(Area5 mIoU)와 비교 가능한 표준 프로토콜이며, 원본 정렬본은 `--raw`로만 받는다.

**왜 해시를 기록하는가.** 미러가 조용히 바뀌면 학습 수치가 원인 불명으로 흔들리고,
그때는 모델을 의심하게 된다. 첫 취득에서 계산해 `sha256.json`에 적고 이후 실행에서
대조해, 달라지면 학습을 시작하기 전에 `ValueError`로 멈춘다.

원 배포처 `shapenet.cs.stanford.edu`는 응답하지 않으므로 폴백으로 두지 않는다
(2026-08-16 확인).

사용:
    uv run python scripts/fetch_s3dis.py --out datas/s3dis
    uv run python scripts/fetch_s3dis.py --out datas/s3dis --raw
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("fetch_s3dis")

BASE_URL = "https://huggingface.co/datasets/cminst/S3DIS/resolve/main/"
HASH_FILE = "sha256.json"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Artifact:
    """받을 파일 하나. size는 2026-08-16에 HTTP HEAD로 확인한 값이다."""

    name: str
    size: int
    optional: bool

    @property
    def url(self) -> str:
        return BASE_URL + self.name


ARTIFACTS = (
    Artifact("indoor3d_sem_seg_hdf5_data.zip", 1_679_781_976, optional=False),
    Artifact("Stanford3dDataset_v1.2_Aligned_Version.zip", 4_394_701_719, optional=True),
)


def sha256_of(path: Path) -> str:
    """파일의 SHA-256을 스트리밍으로 계산한다 (1.7 GB를 메모리에 올리지 않는다)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_hashes(out_dir: Path) -> dict[str, str]:
    """기록된 해시를 읽는다. 기록이 없으면 빈 사전 — 첫 취득이라는 뜻이다."""
    path = Path(out_dir) / HASH_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_hashes(out_dir: Path, hashes: dict[str, str]) -> None:
    """해시 기록을 사람이 읽는 JSON으로 쓴다 — 리뷰에서 눈으로 대조할 수 있어야 한다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / HASH_FILE).write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _urlretrieve(url: str, dest: Path, timeout: float = 60.0) -> None:
    """진행률을 로그로 남기며 내려받는다. 임시 파일에 받고 **완전할 때만** 옮긴다.

    조기 종료된 스트림을 완성본으로 승격하지 않는다 — 그러면 잘린 파일의 해시가 정답으로
    기록되고, 이후 실행이 영원히 "일치"로 스킵한다. Content-Length를 주지 않는 미러
    (CDN chunked 응답)에서는 길이를 대조할 수 없으므로 누적 바이트만 로그로 남긴다.

    Raises:
        OSError: 받은 크기가 Content-Length와 다를 때. 부분 파일은 지운다.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("다운로드 시작: %s", url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res, open(tmp, "wb") as f:
            total = int(res.headers.get("Content-Length", 0))
            done = 0
            step = max(total // 20, _CHUNK)
            next_mark = step
            while chunk := res.read(_CHUNK):
                f.write(chunk)
                done += len(chunk)
                if done >= next_mark:
                    if total:
                        log.info("  %.1f%% (%d / %d bytes)", 100 * done / total, done, total)
                    else:
                        log.info("  %d bytes (전체 크기 미상)", done)
                    next_mark += step
        if total and done != total:
            raise OSError(f"다운로드가 중간에 끊겼다: {done} / {total} bytes")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)


def ensure_file(art: Artifact, out_dir: Path, *,
                download: Callable[[str, Path], None] | None = None,
                check_size: bool = True, accept_new_hash: bool = False) -> Path:
    """파일이 기록된 해시와 일치하도록 보장한다.

    Args:
        art: 받을 대상.
        out_dir: 저장 디렉터리. 해시 기록도 여기 둔다.
        download: `(url, dest)`를 받는 다운로더. None이면 호출 시점에 모듈의
            `_urlretrieve`를 쓴다 — 기본 인자로 함수를 박아두면 monkeypatch가 먹지 않아
            테스트가 실수로 진짜 네트워크를 탄다.
        check_size: 내려받은 크기가 기대값과 같은지 본다. 받다 끊긴 파일을 성공으로
            넘기지 않으려는 것이다. 미러가 재압축해 크기만 달라졌다고 판단되면
            `--no-check-size`로 끈다.
        accept_new_hash: True면 불일치를 오류로 보지 않고 새 해시로 기록을 갱신한다.
            미러가 바뀐 것을 사람이 확인한 뒤에만 쓴다.

    Returns:
        받아둔 파일 경로.

    Raises:
        ValueError: 기록된 해시와 다를 때(미러 변경 또는 손상), 또는 크기가 어긋날 때.
    """
    download = _urlretrieve if download is None else download
    out_dir = Path(out_dir)
    dest = out_dir / art.name
    hashes = load_hashes(out_dir)
    known = hashes.get(art.name)

    if dest.exists() and known:
        digest = sha256_of(dest)
        if digest == known:
            log.info("스킵 (해시 일치): %s", art.name)
            return dest
        if not accept_new_hash:
            raise ValueError(
                f"{art.name}: SHA-256 불일치 — 기록 {known}, 실제 {digest}. "
                "미러가 바뀌었거나 파일이 손상됐다. 손상이면 파일을 지우고 다시 받고, "
                "미러 변경을 확인했으면 --accept-new-hash로 기록을 갱신할 것.")
        log.warning("해시 갱신(사용자 승인): %s  %s → %s", art.name, known, digest)
        hashes[art.name] = digest
        save_hashes(out_dir, hashes)
        return dest

    if not dest.exists():
        download(art.url, dest)

    if check_size and dest.stat().st_size != art.size:
        actual = dest.stat().st_size
        # 잘린 파일을 남겨두면 다음 실행이 그 해시를 정답으로 굳힌다.
        dest.unlink()
        raise ValueError(
            f"{art.name}: 크기 불일치 — 기대 {art.size}, 실제 {actual}. "
            "받다 끊겼을 가능성이 크다. 파일을 지웠으니 다시 실행할 것.")

    digest = sha256_of(dest)
    if known and digest != known and not accept_new_hash:
        raise ValueError(
            f"{art.name}: SHA-256 불일치 — 기록 {known}, 실제 {digest}.")
    hashes[art.name] = digest
    save_hashes(out_dir, hashes)
    log.info("해시 기록: %s = %s", art.name, digest)
    return dest


def extract(zip_path: Path, out_dir: Path) -> None:
    """zip을 푼다. 완료 마커가 있으면 건너뛴다.

    풀린 디렉터리 이름을 zip 이름에서 추측하지 않는다 — 미러가 다른 최상위 이름을 쓰면
    매 실행마다 1.7 GB를 다시 푸는 데다, 추측이 맞는지 확인할 방법도 없다.
    """
    out_dir = Path(out_dir)
    marker = out_dir / f".{zip_path.stem}.extracted"
    if marker.exists():
        log.info("스킵 (이미 풀려 있음): %s", zip_path.name)
        return
    log.info("압축 해제: %s → %s", zip_path.name, out_dir)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    marker.write_text(zip_path.name + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """인자를 파싱해 취득·해제를 돌린다. 예외를 종료 코드와 메시지로 바꾼다."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="datas/s3dis", help="저장 디렉터리.")
    ap.add_argument("--raw", action="store_true",
                    help="원본 정렬본(4.4 GB)도 함께 받는다. 기본은 전처리본만.")
    ap.add_argument("--no-extract", action="store_true", help="압축을 풀지 않는다.")
    ap.add_argument("--no-check-size", action="store_true",
                    help="내려받은 크기 대조를 끈다. 미러가 재압축한 경우에만 쓴다.")
    ap.add_argument("--accept-new-hash", action="store_true",
                    help="해시 불일치를 오류로 보지 않고 기록을 갱신한다. "
                         "미러가 바뀐 것을 직접 확인한 뒤에만 쓸 것.")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    try:
        for art in ARTIFACTS:
            if art.optional and not a.raw:
                continue
            path = ensure_file(art, out, check_size=not a.no_check_size,
                               accept_new_hash=a.accept_new_hash)
            if not a.no_extract:
                extract(path, out)
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        log.error("실패: %s", e)
        return 1
    log.info("완료 → %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
