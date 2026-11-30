"""학습 큐 러너 — 큐 YAML에 적힌 학습을 순서대로 돌린다.

큐 파일은 "무엇을 어떤 순서로 돌릴지"만 갖는다. 학습 설정은 각 런의 config가
SSOT이고 러너는 그 경로를 넘기기만 한다 — 큐가 레시피를 덮어쓸 수 있으면
"어느 파일이 이겼나"라는 실패 모드가 한 겹 더 생긴다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

TRAIN_SCRIPT = Path(__file__).with_name("train_seg.py")

# 최상위 키 화이트리스트. `wnadb: true` 오타는 예외 없이 기본값으로 떨어져
# 큐 하나(약 18.8시간)를 조용히 날린다 — 모르는 키는 시작 전에 거부한다.
QUEUE_KEYS = frozenset({"data", "out_root", "wandb", "runs"})


def build_command(config: str, data: str, out: Path, use_wandb: bool) -> list[str]:
    """`train_seg.py` 호출 명령을 만든다.

    `-u`는 필수다 — 출력을 파이프로 받으면 기본이 블록 버퍼링이라 몇 시간짜리
    학습의 진행 상황이 실시간으로 안 보인다.
    """
    cmd = [sys.executable, "-u", str(TRAIN_SCRIPT),
           "--config", config, "--data", data, "--out", str(out)]
    if use_wandb:
        cmd.append("--wandb")
    return cmd


class QueueError(Exception):
    """큐 파일이 잘못됐다 — 한 건도 시작하지 않고 멈춘다."""


def validate(q: dict, force: bool) -> None:
    """큐 전체를 **시작 전에** 검사하고, 문제를 모아서 한 번에 올린다.

    3번째 런의 config 오타를 12시간 뒤에 알게 되는 것이 이 함수가 막는 것이다.
    문제를 발견 즉시 올리지 않고 모으는 것은, 고칠 것이 셋이면 세 번 돌리는 대신
    한 번에 보여주기 위해서다.
    """
    errs: list[str] = []
    unknown = [k for k in q if k not in QUEUE_KEYS]
    if unknown:
        errs.append(f"모르는 최상위 키가 있다: {', '.join(repr(k) for k in unknown)} "
                    f"— 쓸 수 있는 키는 {', '.join(sorted(QUEUE_KEYS))}")

    data = q.get("data")
    if not data:
        errs.append("큐 파일에 `data`가 없다")
    elif not isinstance(data, (str, Path)):
        errs.append(f"`data`가 문자열이 아니다: {data!r} — 따옴표로 감싼다")
    elif not Path(data).is_dir():
        errs.append(f"데이터 디렉터리가 없다: {data}")

    runs = q.get("runs") or []
    if not runs:
        errs.append("`runs`가 비어 있다 — 아무것도 안 하고 성공으로 끝나는 것이 최악이다")

    root = q.get("out_root", "runs")
    if not isinstance(root, (str, Path)):
        errs.append(f"`out_root`가 문자열이 아니다: {root!r} — 따옴표로 감싼다")
        root = "runs"
    out_root = Path(root)
    seen: set[str] = set()
    for i, r in enumerate(runs):
        if not isinstance(r, dict):
            errs.append(f"runs[{i}]가 매핑이 아니다: {r!r}")
            continue
        name = r.get("name")
        if not name:
            errs.append(f"runs[{i}]에 `name`이 없다")
            continue
        if not isinstance(name, str):
            # YAML이 `name: 2026`을 int로 파싱한다. 모호함은 해석하지 않고 거부한다.
            errs.append(f"runs[{i}]의 `name`이 문자열이 아니다: {name!r} — 따옴표로 감싼다")
            continue
        if name in seen:
            errs.append(f"{name}: 이름이 중복이다 — 뒤 런이 앞 런의 train.log를 덮는다")
        seen.add(name)
        # out_root/name을 그대로 이어붙이므로 런 디렉터리가 의도 밖 위치에 생긴다.
        if "/" in name or "\\" in name or ".." in name or name == ".":
            errs.append(f"{name}: `name`에 경로 구분자나 `.`/`..`를 쓸 수 없다")
        cfg = r.get("config")
        if not cfg:
            errs.append(f"{name}: `config`가 없다")
        elif not isinstance(cfg, str):
            errs.append(f"{name}: `config`가 문자열이 아니다: {cfg!r} — 따옴표로 감싼다")
        elif not Path(cfg).is_file():
            errs.append(f"{name}: config 파일이 없다: {cfg}")
        # RunLogger가 metrics.csv를 append로 연다 — 재실행하면 두 런의 에폭 행이
        # 한 파일에 조용히 섞이고, 그 CSV가 모델 비교에 쓰인다.
        if not force and (out_root / name / "metrics.csv").exists():
            errs.append(f"{name}: 이미 돌았던 run이다 "
                        f"({out_root / name}/metrics.csv). 지우거나 --force를 준다")
    if errs:
        raise QueueError("\n".join("- " + e for e in errs))


def run_one(cmd: list[str], log_path: Path) -> int:
    """한 런을 돌리고 종료 코드를 돌려준다. 출력은 콘솔과 로그 파일에 동시에 쓴다.

    `tee`가 필요한 이유는 판정에 쓰는 클래스별 IoU 표가 **콘솔에만** 찍히고
    metrics.csv에 남지 않기 때문이다 — 로그 파일이 유일한 보존 수단이다.

    로그 파일도 라인 버퍼링(`buffering=1`)으로 연다 — 기본 8KB 블록 버퍼면
    `tail -f`로 몇 시간 동안 빈 파일을 보게 되고, 러너가 SIGKILL/OOM으로 죽으면
    그 8KB 꼬리가 통째로 사라진다. 인코딩은 양쪽 다 명시한다 — 로케일에 맡기면
    한글이 섞인 로그에서 `UnicodeDecodeError`로 런이 죽는다.
    """
    with log_path.open("w", encoding="utf-8", buffering=1) as log, \
         subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          bufsize=1) as proc:
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="큐 YAML에 적힌 학습을 순서대로 돌린다.")
    ap.add_argument("queue", help="큐 YAML 경로")
    ap.add_argument("--force", action="store_true",
                    help="이미 돌았던 run 디렉터리에 덮어쓴다. metrics.csv가 이어 붙는다.")
    a = ap.parse_args(argv)

    # 설정 오류는 여기서 끝낸다 — 학습을 한 건도 시작하지 않는다.
    try:
        q = yaml.safe_load(Path(a.queue).read_text(encoding="utf-8"))
        if not isinstance(q, dict):
            raise QueueError(f"큐 파일이 매핑이 아니다: {a.queue}")
        validate(q, a.force)
    except (OSError, yaml.YAMLError, QueueError) as e:
        print(f"큐를 시작할 수 없다:\n{e}", file=sys.stderr)
        return 2

    out_root = Path(q.get("out_root", "runs"))
    use_wandb = bool(q.get("wandb", False))
    print(f"큐 {a.queue} — 런 {len(q['runs'])}건")

    results: list[tuple[str, int, float]] = []
    for r in q["runs"]:
        out = out_root / r["name"]
        print(f"\n=== {r['name']} ===")
        t0 = time.monotonic()
        try:
            out.mkdir(parents=True, exist_ok=True)
            code = run_one(build_command(r["config"], q["data"], out, use_wandb),
                           out / "train.log")
        except OSError as e:
            # 로그 파일 생성 실패(디스크 참 등)로 큐 전체가 죽으면 앞 런들의
            # 요약까지 같이 사라진다 — 그 런만 실패로 적고 계속 간다.
            print(f"{r['name']}: 런을 시작하지 못했다 — {e}", file=sys.stderr)
            results.append((r["name"], 1, time.monotonic() - t0))
            continue
        except KeyboardInterrupt:
            print("\n사용자가 중단했다 — 남은 런은 돌리지 않는다.", file=sys.stderr)
            results.append((r["name"], 130, time.monotonic() - t0))
            break
        results.append((r["name"], code, time.monotonic() - t0))

    print("\n=== queue done ===")
    for name, code, secs in results:
        label = "OK  " if code == 0 else "FAIL"
        tail = "" if code == 0 else f" (exit {code})"
        print(f"{label}  {name:<36} {secs:>7.0f}s{tail}")
    return 1 if any(code for _, code, _ in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
