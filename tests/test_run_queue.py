"""`scripts/run_queue.py`의 큐 검증과 명령 조립 검증.

실제 학습은 돌리지 않는다 — subprocess 호출부는 모킹한다. 단, `run_one` 본체는
아래 두 테스트에서 실제 subprocess로 돌려본다 — 나머지 테스트는 전부 이 함수를
스텁으로 갈아끼우기 때문에, tee·종료 코드 전달이 실제로 도는지는 여기서만 본다.
"""
import sys
from pathlib import Path

import pytest
import yaml

from scripts import run_queue


def test_builds_command_per_run(tmp_path):
    cmd = run_queue.build_command("configs/a.yaml", "datas/s3dis",
                                  tmp_path / "runs" / "r1", use_wandb=False)
    assert cmd[0] == sys.executable
    assert "-u" in cmd                      # 파이프에서 블록 버퍼링을 막는다
    assert cmd[cmd.index("--config") + 1] == "configs/a.yaml"
    assert cmd[cmd.index("--data") + 1] == "datas/s3dis"
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "runs" / "r1")
    assert "--wandb" not in cmd
    assert Path(cmd[cmd.index("-u") + 1]).name == "train_seg.py"


def test_wandb_flag_propagates(tmp_path):
    cmd = run_queue.build_command("c.yaml", "d", tmp_path / "r", use_wandb=True)
    assert "--wandb" in cmd


def _queue(tmp_path, **over):
    """검증을 통과하는 최소 큐 + 실재하는 config/data."""
    (tmp_path / "datas").mkdir(exist_ok=True)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model: pointnet\n", encoding="utf-8")
    q = {"data": str(tmp_path / "datas"), "out_root": str(tmp_path / "runs"),
         "runs": [{"name": "r1", "config": str(cfg)}]}
    q.update(over)
    return q


def test_missing_config_fails_before_any_run(tmp_path):
    q = _queue(tmp_path)
    q["runs"].append({"name": "r2", "config": str(tmp_path / "없다.yaml")})
    with pytest.raises(run_queue.QueueError) as e:
        run_queue.validate(q, force=False)
    assert "r2" in str(e.value)


def test_duplicate_name_rejected(tmp_path):
    q = _queue(tmp_path)
    q["runs"].append(dict(q["runs"][0]))
    with pytest.raises(run_queue.QueueError, match="중복"):
        run_queue.validate(q, force=False)


def test_name_with_path_separator_rejected(tmp_path):
    q = _queue(tmp_path)
    q["runs"][0]["name"] = "../탈출"
    with pytest.raises(run_queue.QueueError):
        run_queue.validate(q, force=False)


def test_existing_metrics_csv_rejected(tmp_path):
    q = _queue(tmp_path)
    done = Path(q["out_root"]) / "r1"
    done.mkdir(parents=True)
    (done / "metrics.csv").write_text("epoch\n", encoding="utf-8")
    with pytest.raises(run_queue.QueueError, match="force"):
        run_queue.validate(q, force=False)
    run_queue.validate(q, force=True)      # --force면 통과한다


def test_empty_runs_rejected(tmp_path):
    with pytest.raises(run_queue.QueueError):
        run_queue.validate(_queue(tmp_path, runs=[]), force=False)


def test_failed_run_does_not_stop_queue(tmp_path, monkeypatch, capsys):
    """한 런이 실패해도 큐는 계속 간다 — 설계가 '4종 전부 돌린다'이기 때문이다."""
    q = _queue(tmp_path)
    q["runs"].append({"name": "r2", "config": q["runs"][0]["config"]})
    qfile = tmp_path / "q.yaml"
    qfile.write_text(yaml.safe_dump(q, allow_unicode=True), encoding="utf-8")

    called = []

    def fake_run_one(cmd, log_path):
        called.append((cmd, log_path))
        return 1 if len(called) == 1 else 0     # 첫 런만 실패

    monkeypatch.setattr(run_queue, "run_one", fake_run_one)
    code = run_queue.main([str(qfile)])

    assert len(called) == 2                     # 첫 런이 죽어도 둘째가 돈다
    assert code == 1                            # 실패가 있으면 러너도 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "OK" in out


def _opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_queue_fields_wired_into_command_and_exit_0(tmp_path, monkeypatch):
    """큐의 config/data/wandb가 실제 명령까지 배선되고, 전부 성공하면 종료 코드가 0이다.

    `build_command`는 단위로 검증되지만 `main`이 그 자리에 무엇을 넣는지는 여기서만
    지킨다. 0/1/2는 tmux 래퍼와 후속 스크립트가 보는 대외 계약이다.
    """
    q = _queue(tmp_path, wandb=True)
    qfile = tmp_path / "q.yaml"
    qfile.write_text(yaml.safe_dump(q, allow_unicode=True), encoding="utf-8")

    called = []
    monkeypatch.setattr(run_queue, "run_one",
                        lambda cmd, log_path: (called.append(cmd), 0)[1])
    assert run_queue.main([str(qfile)]) == 0

    cmd = called[0]
    assert _opt(cmd, "--config") == q["runs"][0]["config"]
    assert _opt(cmd, "--data") == q["data"]
    assert _opt(cmd, "--out") == str(Path(q["out_root"]) / "r1")
    assert "--wandb" in cmd


def test_validate_collects_all_problems(tmp_path):
    """검증은 첫 문제에서 멈추지 않고 모아서 올린다 — 고칠 것이 셋이면 한 번에 보여준다."""
    q = _queue(tmp_path)
    q["runs"].append({"name": "r2", "config": str(tmp_path / "없다.yaml")})
    q["runs"].append({"name": "r3"})
    with pytest.raises(run_queue.QueueError) as e:
        run_queue.validate(q, force=False)
    msg = str(e.value)
    assert "r2" in msg and "r3" in msg


def test_non_string_name_rejected(tmp_path, monkeypatch):
    """`name: 2026`처럼 int로 파싱되는 값은 트레이스백이 아니라 검증 에러로 잡는다."""
    qfile = tmp_path / "q.yaml"
    qfile.write_text(f"data: {tmp_path}\nruns:\n  - name: 2026\n    config: c.yaml\n",
                     encoding="utf-8")
    monkeypatch.setattr(run_queue, "run_one",
                        lambda *a: pytest.fail("검증 실패인데 학습을 시작했다"))
    assert run_queue.main([str(qfile)]) == 2


def test_bad_queue_file_exits_2(tmp_path, monkeypatch):
    """설정 오류는 학습 실패(1)와 다른 코드로 끝난다 — 한 건도 시작하지 않는다."""
    monkeypatch.setattr(run_queue, "run_one",
                        lambda *a: pytest.fail("검증 실패인데 학습을 시작했다"))
    assert run_queue.main([str(tmp_path / "없다.yaml")]) == 2


def test_run_one_returns_child_exit_code(tmp_path):
    """`run_one`은 자식 프로세스의 종료 코드를 그대로 돌려준다.

    큐 러너의 성공/실패 판정(main의 `if any(code for ...)`)이 이 값에 의존한다 —
    코드가 뭉개지면 실패한 런이 OK로 보고된다.
    """
    cmd = [sys.executable, "-c", "import sys; sys.exit(3)"]
    code = run_queue.run_one(cmd, tmp_path / "train.log")
    assert code == 3


def test_run_one_tees_stdout_and_stderr_to_log(tmp_path, capsys):
    """자식의 stdout/stderr(합침)이 콘솔과 로그 파일 양쪽에 다 남는다.

    판정에 쓰는 클래스별 IoU 표는 콘솔에만 찍히고 metrics.csv에는 없다 — 로그
    파일이 유일한 보존 수단이라 tee가 핵심 기능이다. 한글을 섞은 것은 부모·자식
    양쪽에 명시한 UTF-8로 tee가 도는지 — 로케일에 기대지 않는지 — 보기 위해서다.
    """
    log_path = tmp_path / "train.log"
    cmd = [sys.executable, "-c",
           "import sys; print('본문 출력'); print('오류 출력', file=sys.stderr)"]
    code = run_queue.run_one(cmd, log_path)

    assert code == 0
    out = capsys.readouterr().out
    assert "본문 출력" in out
    assert "오류 출력" in out          # stderr=STDOUT으로 합쳐져 콘솔에도 찍힌다

    logged = log_path.read_text(encoding="utf-8")
    assert "본문 출력" in logged
    assert "오류 출력" in logged


def test_non_dict_run_entry_rejected(tmp_path, monkeypatch):
    """`runs:`에 dict가 아닌 원소를 적으면 트레이스백이 아니라 검증 에러로 잡힌다."""
    qfile = tmp_path / "q.yaml"
    qfile.write_text("data: .\nruns:\n  - 그냥문자열\n", encoding="utf-8")
    monkeypatch.setattr(run_queue, "run_one",
                        lambda *a: pytest.fail("검증 실패인데 학습을 시작했다"))
    assert run_queue.main([str(qfile)]) == 2


def test_non_string_top_level_paths_rejected(tmp_path, monkeypatch):
    """`data: 2026`처럼 int로 파싱되는 최상위 경로는 트레이스백이 아니라 종료 코드 2다."""
    qfile = tmp_path / "q.yaml"
    qfile.write_text("data: 2026\nout_root: 5\nruns:\n  - name: r1\n    config: c.yaml\n",
                     encoding="utf-8")
    monkeypatch.setattr(run_queue, "run_one",
                        lambda *a: pytest.fail("검증 실패인데 학습을 시작했다"))
    assert run_queue.main([str(qfile)]) == 2


def test_unknown_top_level_key_rejected(tmp_path):
    """`wnadb: true` 같은 최상위 오타는 18.8시간을 조용히 날린다 — 이름을 찍어 거부한다."""
    q = _queue(tmp_path, wnadb=True)
    with pytest.raises(run_queue.QueueError, match="wnadb"):
        run_queue.validate(q, force=False)


def test_dot_name_rejected(tmp_path):
    """`name: "."`이면 런 디렉터리가 out_root 자신이 된다."""
    q = _queue(tmp_path)
    q["runs"][0]["name"] = "."
    with pytest.raises(run_queue.QueueError):
        run_queue.validate(q, force=False)


def test_force_flag_reaches_validate(tmp_path, monkeypatch):
    """`--force` 배선이 끊기면 재실행 가드를 못 푼다 — main을 통해 validate까지 닿는지 본다."""
    q = _queue(tmp_path)
    done = Path(q["out_root"]) / "r1"
    done.mkdir(parents=True)
    (done / "metrics.csv").write_text("epoch\n", encoding="utf-8")
    qfile = tmp_path / "q.yaml"
    qfile.write_text(yaml.safe_dump(q, allow_unicode=True), encoding="utf-8")

    called = []
    monkeypatch.setattr(run_queue, "run_one",
                        lambda cmd, log_path: (called.append(cmd), 0)[1])

    assert run_queue.main([str(qfile)]) == 2
    assert not called
    assert run_queue.main([str(qfile), "--force"]) == 0
    assert len(called) == 1
